"""Prove one controller pre-loop rejection and the still-unstarted q17 revision.

Stdlib only. This writes an independent evidence directory, never requests,
events, cases or shared state. Historical session fields are not silently
promoted to observations of the executing process image.
"""
import ast
from datetime import datetime, timezone
import hashlib
from importlib.machinery import PathFinder
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import sys

ROOT=Path(__file__).resolve().parents[2]
ENTRY='analysis/interpretability/resume_endpoint_cohort_train_v3.py'
ENTRY_PIN='7b2e8537482907e50dd6a08c742df83b35f8d58b652a7e7334104b3abdfee187'
HEADER_PIN='995a915a9407c39f409994695b4efa2aa830e8c5e77f5dbfe1e066bf8081ded4'
PREFIX_PIN='496865165eeaabd6fd93a2ff9e9f557a69d5cf107f2b274407af6c605d3c54aa'
DEFER_PIN='83cead6179a2f4e00e9d68161b5a4657fdcd67f86a4701cca5ca203344731b6d'
REQUEST_PIN='fb8c82e39a1c03d2de982d04a314115771bdfbc5b3a37112f1f4e51eef22b101'
FAILURE_PIN='87e5dbf110d7b642db3b8a7541b59bb4984cb786ca0bd43b6047d6bd0130a227'
SESSION_PIN='af92ff8fb1ae79a210b9ce560b33dd11bbc6c5ddb590e4fa8b5459888431d06a'
OLD_PYTHON_PIN='17e6b9d2e702b43fd88154d9df419d32eab10728151f81d921bf32684ffd459e'
NEW_PYTHON_PIN='6226f0233b9cb842eee9bbd13af80ac23abc62ecca67004419f8a445ade1830b'
CASE_ID='fold0:train:Ses03F_script01_3_M041:sad'
FAILED_SESSION='continuation_v3/sessions/session_0007'
ERROR='Current runtime must match the newly frozen execution environment'
EVENT_KIND='execution_environment_revision_registered_unstarted'
PATCH_FIELDS=['case_directory','python_executable_sha256']

def require(value,message):
    if not value:raise ValueError(message)
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text('utf-8'))
def write(path,value):
    with Path(path).open('xb') as stream:stream.write(canonical(value)+b'\n')
def relative(value):
    require(isinstance(value,str) and value and ':' not in value and '\\' not in value,'Closed relative member required')
    p=PurePosixPath(value)
    require(not p.is_absolute() and '..' not in p.parts and str(p)==value,'Closed relative member required')
    return value
def small(path,maximum=1048576):
    path=Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<=maximum,'Bounded regular evidence required')
    before=path.stat();raw=path.read_bytes();after=path.stat()
    require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Evidence changed during read')
    return raw
def member(directory,name):
    relative(name);directory=Path(directory);path=directory/name
    require(path.resolve().is_relative_to(directory.resolve()),'Proof member escapes directory')
    current=path
    while current!=directory.parent:
        require(not current.is_symlink(),'Linked proof member or parent refused')
        if current==directory:break
        current=current.parent
    return path

def events55(raw):
    require(isinstance(raw,bytes) and len(raw)<=4*1024*1024 and raw.endswith(b'\n')
        and hashlib.sha256(raw).hexdigest()==PREFIX_PIN,'Exact external55-event prefix required')
    events=[];previous=None
    for i,line in enumerate(raw.splitlines(),1):
        e=json.loads(line);digest=e.pop('event_sha256')
        require(type(e.get('event_id')) is int and e['event_id']==i and e.get('previous_event_sha256')==previous
            and hashlib.sha256(canonical(e)).hexdigest()==digest,'Event chain/order differs')
        e['event_sha256']=digest;events.append(e);previous=digest
    require(len(events)==55 and events[-1]['event_sha256']==DEFER_PIN,'Exact latest deferred event required')
    last=events[-1]
    require(last['kind']=='admission_deferred' and last['case_id']==CASE_ID and last['request_sha256']==REQUEST_PIN
        and last['process_receipt_path']=='a/17/02/process_receipt.json'
        and last['decision']['proven_no_start'] is True,'Original q17 deferred identity differs')
    history=[e for e in events if e.get('case_id')==CASE_ID]
    require([e['kind'] for e in history]==['case_dispatch_registered','admission_deferred']*2,'Only two q17 zero-start admissions allowed')
    require([e['admission_path'] for e in history if e['kind']=='case_dispatch_registered']==['a/17/01','a/17/02'],
        'Original q17 admission directories differ')
    require(len([e for e in events if e['kind']=='case_registered'])==16,'16 earlier accepted registrations must be preserved')
    return events

def guard_order(text):
    tree=ast.parse(text);funcs={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    prepare,main=funcs['prepare_identity_rebind'],funcs['main']
    guards=[n for n in ast.walk(prepare) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='require'
        and len(n.args)==2 and isinstance(n.args[1],ast.Constant) and n.args[1].value==ERROR]
    require(len(guards)==1,'Unique current-runtime guard required')
    guard=guards[0]
    expected=ast.parse("old.sha(sys._base_executable)==NEW_PYTHON_PIN==proof['new_python_executable_sha256']",mode='eval').body
    require(ast.dump(guard.args[0],include_attributes=False)==ast.dump(expected,include_attributes=False),'Exact runtime guard predicate differs')
    calls=[n for n in ast.walk(main) if isinstance(n,ast.Call)]
    prepares=[n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='prepare_identity_rebind']
    loops=[n for n in ast.walk(main) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='row']
    starts=[n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='run_bounded_cohort_case']
    require(len(prepares)==len(loops)==len(starts)==1,'One fixed prepare/case-loop/worker call required')
    pre,loop,start=prepares[0],loops[0],starts[0]
    require(pre.lineno<loop.lineno<start.lineno<=loop.end_lineno,'Runtime guard call must precede the entire case loop')
    enclosing=[n for n in ast.walk(main) if isinstance(n,ast.Try) and n.body
        and isinstance(n.body[0],ast.Expr) and n.body[0].value is pre]
    require(len(enclosing)==1,'Prepare must be the first statement in the guarded controller body')
    forbidden={'Popen','run_bounded_cohort_case','write','append_event','mkdir'}
    earlier=[n for n in ast.walk(prepare) if isinstance(n,ast.Call) and n.lineno<guard.lineno
        and ((isinstance(n.func,ast.Attribute) and n.func.attr in forbidden)
             or (isinstance(n.func,ast.Name) and n.func.id in forbidden))]
    require(not earlier,'No spawning or mutation calls may precede this guard')
    return dict(runtime_guard_line=guard.lineno,prepare_call_line=pre.lineno,first_case_loop_line=loop.lineno,
        worker_call_line=start.lineno,guard_error=ERROR,pre_loop_exception_proves_no_new_worker_dispatch=True,
        general_whole_program_formal_theorem=False)

def rebound_request(original,batch_directory):
    require(original.get('python_executable_sha256')==OLD_PYTHON_PIN and original.get('sample_id')=='Ses03F_script01_3_M041'
        and original.get('partition')=='train' and original.get('target_class')=='sad' and original.get('target_index')==3,
        'Only the exact still-unstarted q17 may be rebound')
    candidate=json.loads(canonical(original))
    path_type=PureWindowsPath if '\\' in original['case_directory'] else PurePosixPath
    candidate['case_directory']=str(path_type(str(batch_directory))/'r'/'17r2')
    candidate['python_executable_sha256']=NEW_PYTHON_PIN
    changed=sorted(k for k in set(original)|set(candidate) if canonical(original.get(k))!=canonical(candidate.get(k)))
    require(changed==PATCH_FIELDS,'Only two request fields may change')
    return candidate

def validate_observation(value):
    expected=dict(original_raw_directory_exists=True,original_raw_files=[],original_publication_exists=False,
        original_reader_exists=False,batch_lease_exists=False,shared_CPU_lease_exists=False,
        rebound_request_exists=False,rebound_raw_directory_exists=False,rebound_admissions_exist=False,
        prior_admission_Job_stdout_stderr_files=[])
    require(isinstance(value,dict) and all(k in value and type(value[k]) is type(v) and value[k]==v for k,v in expected.items()),
        'Only exact empty-raw/no-publication/no-Job/no-new-rebound observations prove q17 unstarted')

def validate_session(failure,report,order):
    trace=failure.get('traceback','')
    require(failure.get('model_will_not_be_retried') is True and trace.endswith('ValueError: '+ERROR+'\n')
        and f'line {order["prepare_call_line"]}, in main' in trace
        and f'line {order["runtime_guard_line"]}, in prepare_identity_rebind' in trace,'Actual failed trace must bind this pre-loop guard')
    require(report.get('stop_reason')=='controller_exception_stop' and type(report.get('new_model_workers')) is int
        and report['new_model_workers']==0 and report.get('previous_measurement_publications')==0
        and report.get('all_owned_children_reaped') is True and report.get('supervisor_model_or_weight_loads')==0
        and report.get('execution_python_sha256')==OLD_PYTHON_PIN and report.get('numeric_environment_equivalence_verified') is False
        and report.get('validation_execution_authorized') is False,'Failed session zero-dispatch fields differ')

def _validate(directory):
    d=Path(directory)
    require(sha(d/'inputs/batch_header.json')==HEADER_PIN and sha(d/'inputs/original_request.json')==REQUEST_PIN,'Original header/request pin differs')
    header,request=read(d/'inputs/batch_header.json'),read(d/'inputs/original_request.json')
    require(len(request['source_sha256'])==31 and request['source_sha256']==header['model_source_sha256']
        and request['python_executable_sha256']==OLD_PYTHON_PIN,'Original31 model sources/environment differ')
    require(sha(d/'inputs/controller_v3.py.txt')==ENTRY_PIN,'Exact V3 source required')
    order=guard_order((d/'inputs/controller_v3.py.txt').read_text('utf-8'))
    events=events55((d/'inputs/events_prefix55.jsonl').read_bytes())
    require(sha(d/'inputs/controller_failure.json')==FAILURE_PIN and sha(d/'inputs/session_report.json')==SESSION_PIN,'Actual failed session bytes differ')
    validate_session(read(d/'inputs/controller_failure.json'),read(d/'inputs/session_report.json'),order)
    validate_observation(read(d/'inputs/filesystem_observation.json'))
    for number in [1,2]:
        path=d/f'inputs/prior_admission_{number:02d}_receipt.json';receipt=read(path)
        require(receipt.get('worker_spawned') is False and receipt.get('worker_reaped') is True
            and type(receipt.get('actual_model_calls')) is int and receipt['actual_model_calls']==0
            and receipt.get('request_sha256')==REQUEST_PIN,'Each original q17 admission must be proven zero-start')
        event=[e for e in events if e.get('case_id')==CASE_ID and e.get('kind')=='admission_deferred'
            and e['process_receipt_path']==f'a/17/{number:02d}/process_receipt.json']
        require(len(event)==1 and event[0]['process_receipt_sha256']==sha(path),'Prior admission/event byte binding differs')
    sources=read(d/'inputs/source_snapshots.json')
    require(set(sources['model'])==set(request['source_sha256']),'All31 frozen sources required')
    for source_name,item in sources['model'].items():
        snapshot=member(d,item['snapshot_path'])
        require(item['sha256']==request['source_sha256'][source_name] and sha(snapshot)==item['sha256'],
            'Model snapshot source differs: '+source_name)
    control=read(d/'inputs/continuation_v3_header.json')
    for source_name,item in sources['controller'].items():
        snapshot=member(d,item['snapshot_path'])
        require(item['sha256']==control['source_sha256'][source_name] and sha(snapshot)==item['sha256'],
            'Controller snapshot source differs: '+source_name)
    require(set(sources['controller'])==set(control['source_sha256']) and control['source_sha256'][ENTRY]==ENTRY_PIN,'Original V3 closure differs')
    probe=read(d/'inputs/current_runtime_probe.json')
    require(probe['old_python_executable_sha256']==OLD_PYTHON_PIN and probe['new_python_executable_sha256']==NEW_PYTHON_PIN
        and probe['samefile'] is True and probe['executable_bytes']==107312 and probe['version_info']==[3,12,14]
        and probe['heavy_modules_imported']==[] and probe['package_import_performed'] is False
        and probe['numeric_environment_equivalence_verified'] is False
        and probe['failed_session_actual_process_image_sha256'] is None
        and probe['runtime_replacement_cause_identified'] is False,'Observed current base-file identity must match the one new environment')
    path_type=PureWindowsPath if '\\' in request['case_directory'] else PurePosixPath
    candidate=rebound_request(request,path_type(request['case_directory']).parent.parent)
    require(read(d/'inputs/rebound_request_proposal.json')==candidate,'Two-field pure request proposal differs')
    return header,request,probe,order,candidate

def build_runtime_revision_v4(batch_directory,directory,*,expected_event_prefix_sha256,expected_request_sha256):
    batch,d=Path(batch_directory).resolve(),Path(directory).resolve()
    require(not d.exists() and d==batch/'runtime_revision_v4_R1'
        and d.is_relative_to((ROOT/'artifacts/interpretability').resolve()),'One new independent runtime_revision_v4_R1 proof directory required')
    require(expected_event_prefix_sha256==PREFIX_PIN and expected_request_sha256==REQUEST_PIN
        and sha(batch/'events.jsonl')==PREFIX_PIN,'Fixed55-event external prefix required before any new transition')
    require(sha(batch/'batch_header.json')==HEADER_PIN and sha(batch/'q/17.json')==REQUEST_PIN,'Original q17/header changed')
    request=read(batch/'q/17.json');header=read(batch/'batch_header.json')
    events55((batch/'events.jsonl').read_bytes())
    require(sha(ROOT/ENTRY)==ENTRY_PIN,'Reviewed live V3 source differs')
    session=batch/FAILED_SESSION
    require(sha(session/'controller_failure.json')==FAILURE_PIN and sha(session/'session_report.json')==SESSION_PIN,'Fixed session0007 failure required')
    exe=Path(request['python_executable']);current=Path(getattr(sys,'_base_executable',sys.executable));before=exe.stat()
    require(exe.is_file() and not exe.is_symlink() and os.path.samefile(exe,current)
        and sha(exe)==NEW_PYTHON_PIN and list(sys.version_info[:3])==[3,12,14],'Observed new current base executable required')
    site=ROOT/'.venv/Lib/site-packages';specs={}
    for name in ['numpy','torch']:
        spec=PathFinder.find_spec(name,[str(site)])
        require(spec is not None and spec.origin is not None and Path(spec.origin).resolve()==(site/name/'__init__.py').resolve(),
            'Controlled venv spec-only package origin required')
        specs[name]=spec.origin
    probe=dict(observed_at=datetime.now(timezone.utc).isoformat(),python_executable=str(exe),version=sys.version,
        version_info=list(sys.version_info[:3]),old_python_executable_sha256=OLD_PYTHON_PIN,new_python_executable_sha256=NEW_PYTHON_PIN,
        samefile=True,executable_bytes=before.st_size,executable_mtime_ns=before.st_mtime_ns,
        package_origins=specs,package_import_performed=False,heavy_modules_imported=sorted(set(sys.modules)&{'numpy','torch','transformers'}),
        measurement_scope='current base-executable FILE bytes; not failed-session process-image observation',
        failed_session_actual_process_image_sha256=None,numeric_environment_equivalence_verified=False,runtime_replacement_cause_identified=False)
    observation=dict(observed_at=probe['observed_at'],original_raw_directory_exists=(batch/'r/17').is_dir(),
        original_raw_files=[p.name for p in (batch/'r/17').iterdir()],original_publication_exists=(batch/'p/17').exists(),
        original_reader_exists=(batch/'v/17').exists(),batch_lease_exists=(batch/'batch_active.lock').exists(),
        shared_CPU_lease_exists=(ROOT/'artifacts/interpretability/ENDPOINT_COHORT_CPU_SCOPE_001_20261105/active_worker.lock').exists(),
        rebound_request_exists=(batch/'q/17r2.json').exists(),rebound_raw_directory_exists=(batch/'r/17r2').exists(),
        rebound_admissions_exist=(batch/'a/17r2').exists(),prior_admission_Job_stdout_stderr_files=[str(p.relative_to(batch))
            for name in ['OS_job_assigned_before_handshake.json','stdout.log','stderr.log'] for p in (batch/'a/17').glob('*/'+name)])
    validate_observation(observation)
    selected={'inputs/batch_header.json':batch/'batch_header.json','inputs/original_request.json':batch/'q/17.json',
        'inputs/events_prefix55.jsonl':batch/'events.jsonl','inputs/controller_v3.py.txt':ROOT/ENTRY,
        'inputs/continuation_v3_header.json':batch/'continuation_v3/header_R1.json',
        'inputs/controller_failure.json':session/'controller_failure.json','inputs/session_report.json':session/'session_report.json'}
    for number in [1,2]:selected[f'inputs/prior_admission_{number:02d}_receipt.json']=batch/f'a/17/{number:02d}/process_receipt.json'
    source_records={'model':{},'controller':{}}
    for role,pins,archive in [('model',header['model_source_sha256'],batch/'source_before_batch'),
                              ('controller',read(batch/'continuation_v3/header_R1.json')['source_sha256'],batch/'continuation_v3/source_before_execution')]:
        for i,(relative,pin) in enumerate(sorted(pins.items()),1):
            require(sha(ROOT/relative)==pin and sha(archive/relative)==pin,'Live/frozen source differs: '+relative)
            dest=f'inputs/{role}_source_{i:02d}.txt';selected[dest]=ROOT/relative
            source_records[role][relative]=dict(snapshot_path=dest,sha256=pin)
    d.mkdir(parents=True);(d/'inputs').mkdir()
    for dest,path in selected.items():
        with (d/dest).open('xb') as stream:stream.write(small(path,4*1024*1024))
    write(d/'inputs/source_snapshots.json',source_records);write(d/'inputs/filesystem_observation.json',observation)
    write(d/'inputs/current_runtime_probe.json',probe)
    write(d/'inputs/rebound_request_proposal.json',rebound_request(request,batch))
    header,request,probe,order,candidate=_validate(d)
    require(sha(batch/'events.jsonl')==PREFIX_PIN and sha(batch/'q/17.json')==REQUEST_PIN
        and sha(exe)==NEW_PYTHON_PIN and exe.stat().st_mtime_ns==before.st_mtime_ns,'External inputs changed while observing')
    proof=dict(schema_version=1,status='proven_pre_loop_runtime_rejection_and_unstarted_q17_revision',
        event_kind=EVENT_KIND,case_id=CASE_ID,event_prefix_count=55,event_prefix_sha256=PREFIX_PIN,
        original_deferred_event_sha256=DEFER_PIN,original_request_path='q/17.json',original_request_sha256=REQUEST_PIN,
        source_snapshot_header_sha256=HEADER_PIN,original_batch_header_sha256=HEADER_PIN,source_model_sha256=request['source_sha256'],
        old_python_executable_sha256=OLD_PYTHON_PIN,new_python_executable_sha256=NEW_PYTHON_PIN,
        rebound_request_path='q/17r2.json',rebound_case_directory='r/17r2',
        rebound_request_sha256=hashlib.sha256(canonical(candidate)+b'\n').hexdigest(),
        proposed_rebound_request_sha256=hashlib.sha256(canonical(candidate)+b'\n').hexdigest(),allowed_changed_fields=PATCH_FIELDS,
        failed_controller_source_sha256=ENTRY_PIN,failed_session_relative_path=FAILED_SESSION,
        failed_session_controller_failure_sha256=FAILURE_PIN,failed_session_report_sha256=SESSION_PIN,
        failed_session_declared_execution_python_sha256=OLD_PYTHON_PIN,
        failed_session_execution_python_sha256_is_actual_observation=False,failed_session_actual_process_image_sha256=None,
        failed_session_SHA_semantics='declared configured pin, not observed runtime/process image',
        current_new_identity_measurement='current base-executable file bytes, after failure',
        control_flow=order,proven_no_start=True,original_q17_was_never_model_spawned=True,
        model_worker_spawns_by_proof=0,model_calls_by_proof=0,historical_results_preserved=True,
        earlier_registered_model_cases=16,numeric_environment_equivalence_verified=False,runtime_replacement_cause_identified=False,
        new_request_written=False,new_event_written=False,old_request_event_or_failed_session_modified=False,
        research_or_model_execution_authorized_by_this_proof=False,builder_source_sha256=sha(__file__))
    write(d/'proof.json',proof)
    with (d/'verifier_source.py.txt').open('xb') as stream:stream.write(Path(__file__).read_bytes())
    files={p.relative_to(d).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(d.rglob('*')) if p.is_file()}
    write(d/'manifest.json',dict(schema_version=1,files=files))
    return verify_runtime_revision_v4(d,expected_manifest_sha256=sha(d/'manifest.json'))

def verify_runtime_revision_v4(directory,*,expected_manifest_sha256):
    d=Path(directory);require(sha(d/'manifest.json')==expected_manifest_sha256,'External runtime-revision manifest pin differs')
    files=read(d/'manifest.json')['files'];require(1<=len(files)<=128,'Finite revision evidence inventory required')
    require({p.relative_to(d).as_posix() for p in d.rglob('*') if p.is_file()}==set(files)|{'manifest.json'},'Closed revision evidence inventory required')
    total=0
    for name,item in files.items():
        path=member(d,name);raw=small(path,4*1024*1024);total+=len(raw)
        require(len(raw)==item['bytes'] and hashlib.sha256(raw).hexdigest()==item['sha256'],'Revision evidence bytes differ: '+name)
    require(total<=16*1024*1024,'Revision proof metadata total exceeds bound')
    header,request,probe,order,candidate=_validate(d);proof=read(d/'proof.json')
    exact=dict(schema_version=1,status='proven_pre_loop_runtime_rejection_and_unstarted_q17_revision',event_kind=EVENT_KIND,
        case_id=CASE_ID,event_prefix_count=55,event_prefix_sha256=PREFIX_PIN,original_deferred_event_sha256=DEFER_PIN,
        original_request_path='q/17.json',original_request_sha256=REQUEST_PIN,source_snapshot_header_sha256=HEADER_PIN,
        original_batch_header_sha256=HEADER_PIN,source_model_sha256=request['source_sha256'],
        old_python_executable_sha256=OLD_PYTHON_PIN,new_python_executable_sha256=NEW_PYTHON_PIN,
        rebound_request_path='q/17r2.json',rebound_case_directory='r/17r2',
        rebound_request_sha256=hashlib.sha256(canonical(candidate)+b'\n').hexdigest(),
        proposed_rebound_request_sha256=hashlib.sha256(canonical(candidate)+b'\n').hexdigest(),allowed_changed_fields=PATCH_FIELDS,
        failed_controller_source_sha256=ENTRY_PIN,failed_session_relative_path=FAILED_SESSION,
        failed_session_controller_failure_sha256=FAILURE_PIN,failed_session_report_sha256=SESSION_PIN,
        failed_session_declared_execution_python_sha256=OLD_PYTHON_PIN,
        failed_session_execution_python_sha256_is_actual_observation=False,failed_session_actual_process_image_sha256=None,
        control_flow=order,proven_no_start=True,original_q17_was_never_model_spawned=True,
        model_worker_spawns_by_proof=0,model_calls_by_proof=0,historical_results_preserved=True,earlier_registered_model_cases=16,
        numeric_environment_equivalence_verified=False,runtime_replacement_cause_identified=False,
        new_request_written=False,new_event_written=False,old_request_event_or_failed_session_modified=False,
        research_or_model_execution_authorized_by_this_proof=False)
    require(all(k in proof and canonical(proof[k])==canonical(v) for k,v in exact.items()),'Exact one-transition proof bindings differ')
    require(sha(d/'verifier_source.py.txt')==proof['builder_source_sha256']==sha(__file__),'Reviewed verifier source differs')
    return dict(proof=proof,report=proof,directory=str(d),manifest_sha256=expected_manifest_sha256,source_sha256=sha(__file__))
