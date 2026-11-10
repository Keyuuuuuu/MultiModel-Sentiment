"""Read source-pinned historical CPU resource counters, never scientific arrays.

System available-memory changes are confounded by other applications and OS
cache. These records cannot authorize a smaller admission threshold.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import statistics

ROOT=Path(__file__).resolve().parents[2]
HEADER_PIN='995a915a9407c39f409994695b4efa2aa830e8c5e77f5dbfe1e066bf8081ded4'
PRODUCER_PIN='173c32494a522bc071b140989ff9b11d49fca7eebcf14940e2e6b0c6bf661232'
READER_PIN='73d63317d820b748a9118e1530b53c460bee01e5e648ed013cdc8312d236290a'
MAX_BYTES=8*1024*1024
GIB=1024**3

def require(value,message):
    if not value:raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')

def regular(path,limit=MAX_BYTES):
    path=Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<=limit,'Bounded regular metadata required')
    return path

def read(path):
    def pairs(items):
        result={}
        for key,value in items:
            require(key not in result,'Duplicate metadata key')
            result[key]=value
        return result
    return json.loads(regular(path).read_text('utf-8'),object_pairs_hook=pairs)

def relative(value):
    require(isinstance(value,str) and value and ':' not in value and '\\' not in value,'Closed relative path required')
    p=PurePosixPath(value)
    require(not p.is_absolute() and '..' not in p.parts and str(p)==value,'Closed relative path required')
    return value

def valid_int(value):return type(value) is int and value>=0

def analyze_counters(admission,process,observations):
    """Describe existing sampled and lifetime peak counters; never fill gaps."""
    require(process.get('status')=='completed' and process.get('exit_code')==0
            and process.get('worker_spawned') is True and process.get('worker_reaped') is True,
            'Completed and reaped worker evidence required')
    pid=process['worker_pid'];job=process['job']
    require(job.get('assigned_pid')==pid and job.get('configured_process_commit_limit_bytes')==2684354560,
            'Same exact-PID declared memory Job required')
    duration=process.get('elapsed_seconds')
    require(type(duration) in (int,float) and math.isfinite(duration) and duration>0,'Finite supervision duration required')
    records=process.get('memory_observations',[])
    require(isinstance(records,list) and records,'Process observations required')
    for row in records:
        require(row.get('pid')==pid,'Mixed process identities refused')
    known=[v for v in records if v.get('status')=='observed']
    def maximum(key):
        values=[v[key] for v in known if valid_int(v.get(key))]
        return max(values) if values else None
    elapsed=[];physical=[];commit=[];unknown_physical=unknown_commit=unknown_process=0
    start=admission['snapshot']
    for key,target in [('physical_available_bytes',physical),('system_commit_headroom_bytes',commit)]:
        if valid_int(start.get(key)):target.append((0.,start[key]))
    for row in observations:
        t=row.get('elapsed_seconds')
        require(type(t) in (int,float) and math.isfinite(t) and 0<=t<=duration+1,'Finite observation time required')
        require(not elapsed or t>=elapsed[-1],'Monotonic observation times required')
        elapsed.append(t)
        resource=row.get('resources',{});sample=row.get('process',{})
        require(sample.get('pid')==pid,'Mixed sampled process identity refused')
        if sample.get('status')!='observed':unknown_process+=1
        if valid_int(resource.get('physical_available_bytes')):physical.append((t,resource['physical_available_bytes']))
        else:unknown_physical+=1
        if valid_int(resource.get('system_commit_headroom_bytes')):commit.append((t,resource['system_commit_headroom_bytes']))
        else:unknown_commit+=1
    require(elapsed,'Resource observation timeline required')
    boundaries=[0.,*elapsed,duration]
    require(boundaries[-1]>=boundaries[-2],'Final process duration precedes resource observations')
    gaps=[b-a for a,b in zip(boundaries,boundaries[1:])]
    initial=start.get('physical_available_bytes') if valid_int(start.get('physical_available_bytes')) else None
    minimum=min(physical,key=lambda x:x[1]) if physical else (None,None)
    peak_commit=job.get('peak_process_commit_bytes')
    require(valid_int(peak_commit) and 0<peak_commit<=2684354560,'Valid observed Job lifetime peak required')
    return dict(worker_pid=pid,elapsed_seconds=duration,
        declared_process_commit_limit_bytes=2684354560,job_lifetime_peak_process_commit_bytes=peak_commit,
        job_lifetime_peak_job_commit_bytes=job.get('peak_job_commit_bytes'),
        observed_lifetime_peak_working_set_bytes=maximum('peak_working_set_bytes'),
        maximum_sampled_working_set_bytes=maximum('working_set_bytes'),
        observed_lifetime_peak_private_commit_bytes=maximum('peak_private_commit_bytes'),
        initial_available_physical_bytes=initial,minimum_observed_available_physical_bytes=minimum[1],
        minimum_observed_available_physical_at_elapsed_seconds=minimum[0],
        observed_available_physical_decrease_bytes=None if initial is None or minimum[1] is None else initial-minimum[1],
        minimum_observed_system_commit_headroom_bytes=min((v for _,v in commit),default=None),
        process_observations=len(records),unavailable_process_observations=sum(v.get('status')!='observed' for v in records),
        timeline_observations=len(observations),unknown_timeline_physical_observations=unknown_physical,
        unknown_timeline_commit_observations=unknown_commit,unknown_timeline_process_observations=unknown_process,
        largest_observation_gap_seconds=max(gaps),median_observation_gap_seconds=statistics.median(gaps),
        final_unobserved_gap_seconds=duration-elapsed[-1],
        global_memory_delta_is_worker_allocation=False,peaks_are_finite_past_observations_not_future_bounds=True)

def collect_cpu_memory_evidence(batch_directory,directory,*,expected_event_prefix_sha256,
        expected_batch_header_sha256=HEADER_PIN,expected_registered_count=14):
    batch,directory=Path(batch_directory).resolve(),Path(directory).resolve()
    require(not directory.exists(),'New immutable output directory required')
    require(sha(batch/'batch_header.json')==expected_batch_header_sha256==HEADER_PIN,'Frozen batch-header pin differs')
    header=read(batch/'batch_header.json')
    require(header['model_source_sha256']['analysis/interpretability/execute_endpoint_cohort_case.py']==PRODUCER_PIN
        and header['model_source_sha256']['analysis/interpretability/endpoint_cohort_case_readback.py']==READER_PIN,
        'Fixed producer and accepted case-reader sources required')
    event_raw=regular(batch/'events.jsonl',4*1024*1024).read_bytes()
    require(hashlib.sha256(event_raw).hexdigest()==expected_event_prefix_sha256 and event_raw.endswith(b'\n'),
            'Pinned complete event prefix required')
    events=[];previous=None
    for line in event_raw.splitlines():
        e=json.loads(line);pin=e.pop('event_sha256')
        require(e['previous_event_sha256']==previous and hashlib.sha256(canonical(e)).hexdigest()==pin,'Event hash chain differs')
        e['event_sha256']=pin;events.append(e);previous=pin
    registered=[e for e in events if e['kind']=='case_registered']
    require(len(registered)==expected_registered_count and len({e['case_id'] for e in registered})==len(registered),
            'Exact unique registered case count required')
    result=[];inputs=[];copied=[]
    for number,event in enumerate(registered,1):
        case=batch/relative(event['case_path']);vpath=batch/relative(event['verdict_path'])
        require(sha(vpath)==event['verdict_sha256'] and sha(case/'manifest.json')==event['case_manifest_sha256'],
                'Accepted external verdict or case manifest pin differs')
        verdict=read(vpath);manifest=read(case/'manifest.json')['files']
        require(verdict['status']=='passed' and verdict['case_id']==event['case_id']
            and verdict['manifest_sha256']==event['case_manifest_sha256']
            and verdict['producer_source_sha256']==PRODUCER_PIN and verdict['actual_trained_parent_bound'] is True,
            'Source-pinned accepted real-case verdict required')
        loaded={};members=['request.json','case_report.json','supervision/admission.json','supervision/process_receipt.json','supervision/resource_observations.jsonl']
        for rel in members:
            p=regular(case/rel);item=manifest[rel]
            require(p.stat().st_size==item['bytes'] and sha(p)==item['sha256'],'Selected original metadata bytes differ')
            if rel.endswith('.jsonl'):
                raw=p.read_bytes();require(raw.endswith(b'\n'),'Complete resource lines required')
                loaded[rel]=[json.loads(x) for x in raw.splitlines()]
            else:loaded[rel]=read(p)
            copied.append((f'input_metadata/{number:02d}/{rel}',p.read_bytes()))
        process=loaded['supervision/process_receipt.json'];request=loaded['request.json'];report=loaded['case_report.json']
        require(sha(case/'request.json')==verdict['request_sha256']==process['request_sha256'],'Original request link differs')
        counters=analyze_counters(loaded['supervision/admission.json'],process,loaded['supervision/resource_observations.jsonl'])
        result.append(dict(case_id=event['case_id'],sample_id=verdict['sample_id'],status=verdict['endpoint_status'],
            valid_samples=report['valid_samples'],sample_rate=report['sample_rate'],
            actual_forwards=verdict['actual_model_forwards'],actual_backwards=verdict['actual_input_backward_calls'],
            python_executable_sha256=request['python_executable_sha256'],**counters))
        inputs.append(dict(case_id=event['case_id'],case_manifest_sha256=event['case_manifest_sha256'],
            verdict_sha256=event['verdict_sha256'],request_sha256=verdict['request_sha256'],
            metadata_sha256={r:manifest[r]['sha256'] for r in members}))
        copied.extend([(f'input_metadata/{number:02d}/case_manifest.json',(case/'manifest.json').read_bytes()),
                       (f'input_metadata/{number:02d}/accepted_verdict.json',vpath.read_bytes())])
    def extrema(key):
        values=[r[key] for r in result if type(r.get(key)) in (int,float)]
        return dict(minimum=min(values),maximum=max(values)) if values else dict(minimum=None,maximum=None)
    aggregate={key:extrema(key) for key in ['job_lifetime_peak_process_commit_bytes','observed_lifetime_peak_working_set_bytes',
        'maximum_sampled_working_set_bytes','initial_available_physical_bytes','minimum_observed_available_physical_bytes',
        'observed_available_physical_decrease_bytes','minimum_observed_system_commit_headroom_bytes','largest_observation_gap_seconds']}
    report=dict(schema_version=1,work_package='CPU_MEMORY_EVIDENCE_001',source_sha256=sha(__file__),
        status='historical_source_bound_counter_description_only',accepted_cases=len(result),
        excludes_prior_engineering_first_case=True,executed_model_or_scientific_reader_calls=0,
        input_event_prefix_sha256=expected_event_prefix_sha256,batch_header_sha256=HEADER_PIN,
        cases=result,aggregate=aggregate,input_bindings=inputs,
        declared_policy=dict(minimum_available_physical_bytes=3758096384,process_commit_limit_bytes=2684354560,
            physical_reserve_bytes=1073741824,emergency_available_physical_bytes=536870912),
        current_admission_authorized=False,resource_policy_changed=False,
        new_python_environment_resource_bound_or_numerical_equivalence_established=False,
        limitations=['Global available RAM includes other apps, supervisor and OS cache; delta is not process allocation.',
            'Working-set lifetime peak is resident memory; Job processcommit is a different measure.',
            'Sampled available-memory minima omit intervals between probes; sampling gaps are reported.',
            'Old Python exe stratum has observations, new17 stratum has no model evidence.',
            'Observed peaks are not formal worst-case bounds and do not authorize lowering the frozen3.5GiB gate.'])
    directory.mkdir(parents=True)
    def dump(name,value):
        with (directory/name).open('x',encoding='utf-8') as stream:json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')
    dump('memory_evidence.json',report)
    for rel,content in copied:
        target=directory/rel;target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as stream:stream.write(content)
    (directory/'event_prefix.jsonl').write_bytes(event_raw)
    with (directory/'case_memory.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
    lines=['# 已接受CPU case的历史资源证据','',
        '仅消费14个已接受真实case的小metadata，未读数组、权重、原媒体或运行模型/旧reader。工程首例不计入本表。',
        '','| 样本 | 终态 | Job峰值commit GiB | 生命周期峰值工作集 GiB | 初始可用物理 GiB | 最低观测物理 GiB | 最大观测间隔 秒 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in result:
        val=lambda k:'unknown' if r[k] is None else f'{r[k]/GIB:.4f}'
        lines.append(f"| {r['sample_id']} | {r['status']} | {val('job_lifetime_peak_process_commit_bytes')} | {val('observed_lifetime_peak_working_set_bytes')} | {val('initial_available_physical_bytes')} | {val('minimum_observed_available_physical_bytes')} | {r['largest_observation_gap_seconds']:.3f} |")
    lines+=['','系统可用RAM变化受其他应用/OS cache影响，不可归因于此worker。commit与工作集不能互换，历史峰值不是未来上界。新Python17没有模型证据；当前3.5GiB起始/2.5GiB cap/1GiB reserve/512MiB emergency均保持。',
        '','候选下一步：独立精确saved-tensor落盘codec与非模型tensor合同；只有保留dtype/shape/stride/storage_offset/alias与原位版本语义、无强引用泄漏、有限磁盘/PID所有权后，才考虑新执行变体。不能据codec或历史counter宣称真实大模型等价或节省内存。']
    (directory/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    files={p.relative_to(directory).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(directory.rglob('*')) if p.is_file()}
    dump('manifest.json',dict(schema_version=1,files=files))
    for rel,item in files.items():require(sha(directory/rel)==item['sha256'],'New metadata delivery readback differs')
    return dict(report=report,manifest_sha256=sha(directory/'manifest.json'),directory=str(directory),files=len(files))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch-directory',required=True);p.add_argument('--output-directory',required=True);p.add_argument('--expected-events-sha256',required=True)
    a=p.parse_args();r=collect_cpu_memory_evidence(a.batch_directory,a.output_directory,expected_event_prefix_sha256=a.expected_events_sha256)
    print(json.dumps(dict(manifest_sha256=r['manifest_sha256'],files=r['files'],aggregate=r['report']['aggregate'])))

if __name__=='__main__':main()
