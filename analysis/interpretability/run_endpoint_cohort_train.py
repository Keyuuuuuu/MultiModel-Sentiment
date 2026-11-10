"""Finite serial controller for the fixed remaining23 train cases, no val.

The supervisor stays free of Torch. Every model and array-reader child has a
separate exact-PID Job, deadline and immutable receipts. Never rerun a spawned
case automatically; pre-spawn resource deferral stops this invocation.
"""
from datetime import datetime, timezone
import ast
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'artifacts/interpretability/ENDPOINT_COHORT_TRAIN_EXECUTION_001_20261105'
PLAN_DIRECTORY=ROOT/'artifacts/interpretability/ENDPOINT_COHORT_BATCH_PLAN_001_20261105/registration_R2'
PLAN_PIN='e38a2ee38d109836d4e42e46ba4025c4bf25ca9496a8c191e5d70e6e09be64ec'
POLICY_PATH=ROOT/'configs/interpretability_endpoint_cohort_case_cpu_v1.json'
POLICY_PIN='04933b3dee70754abc23388afc77c30609a65c2485047bdf0007843e4a419172'
ENGINEERING=ROOT/'artifacts/interpretability/COHORT_ENGINEERING_PHASE_B_001_20261105/execution_R1/case'
PRODUCER='analysis/interpretability/execute_endpoint_cohort_case.py'
BOOTSTRAP='analysis/interpretability/endpoint_cohort_readback_worker.py'
READER='analysis/interpretability/endpoint_cohort_case_readback.py'
APPROVED_SOURCE_PINS={
 PRODUCER:'173c32494a522bc071b140989ff9b11d49fca7eebcf14940e2e6b0c6bf661232',
 READER:'73d63317d820b748a9118e1530b53c460bee01e5e648ed013cdc8312d236290a',
 'analysis/interpretability/endpoint_cohort_case_cpu_scope.py':'19da01bf977d1d568799dbf7a6d4e390db774f87a254d8611f1aa7b4f8775c0a',
 'analysis/interpretability/endpoint_cohort_batch_plan.py':'e3ef071e146fe47d7b4e9aa89d46d1680bb8a8a2b95833ec0f4687d58d41d9ff'}

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))
def canonical(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
def write(p,v):
 with Path(p).open('xb') as f:f.write(canonical(v)+b'\n')
def utc():return datetime.now(timezone.utc).isoformat()

def model_source_paths():
 tree=ast.parse((ROOT/PRODUCER).read_text('utf-8'))
 return ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign)
  and any(isinstance(t,ast.Name) and t.id=='SOURCE_PATHS' for t in n.targets)))

def load_events():
 p=RUN/'events.jsonl'
 if not p.exists():return []
 result=[];previous=None;registered=set()
 for raw in p.read_bytes().splitlines():
  event=json.loads(raw);digest=event.pop('event_sha256')
  assert event['previous_event_sha256']==previous and hashlib.sha256(canonical(event)).hexdigest()==digest
  event['event_sha256']=digest;result.append(event);previous=digest
  if event['kind']=='case_registered':
   if event['case_id'] in registered:raise ValueError('Duplicate case registration requires diagnosis')
   registered.add(event['case_id'])
 return result

def append_event(kind,**fields):
 events=load_events();e=dict(event_id=len(events)+1,at=utc(),kind=kind,
  previous_event_sha256=events[-1]['event_sha256'] if events else None,**fields)
 e['event_sha256']=hashlib.sha256(canonical(e)).hexdigest()
 with (RUN/'events.jsonl').open('ab') as f:f.write(canonical(e)+b'\n');f.flush();os.fsync(f.fileno())
 return e

def source_unchanged(header):
 for name,pin in APPROVED_SOURCE_PINS.items():
  if sha(ROOT/name)!=pin:raise ValueError('Reviewed source differs: '+name)
 for name,pin in header['all_source_sha256'].items():
  if sha(ROOT/name)!=pin:raise ValueError('Frozen batch source changed: '+name)
  if sha(RUN/'source_before_batch'/name)!=pin:raise ValueError('Frozen batch source snapshot missing or changed: '+name)
 if sha(POLICY_PATH)!=POLICY_PIN or sha(PLAN_DIRECTORY/'manifest.json')!=PLAN_PIN:
  raise ValueError('Frozen policy/ordered plan changed')

def readback(request_path,case,case_pin,directory,header):
 from analysis.interpretability.endpoint_cohort_cpu_scope import probe,WORKER_ENV
 from analysis.interpretability.windows_memory_job import WindowsMemoryJob,observe_owned_process_memory
 directory.mkdir();rp=header['execution_policy']['readback_resource_policy'];snapshot=probe(directory)
 needed={'physical_available_bytes':rp['minimum_available_physical_bytes'],
  'system_commit_headroom_bytes':rp['minimum_system_commit_headroom_bytes']}
 if any(type(snapshot.get(k)) is not int or snapshot[k]<v for k,v in needed.items()):
  write(directory/'deferred.json',dict(snapshot=snapshot,worker_spawned=False,model_calls=0))
  raise RuntimeError('Array readback resource deferred; preserve already measured case without rerun')
 output=directory/'verdict.json'
 req=dict(kind='endpoint_cohort_array_readback',case_directory=str(case),case_manifest_sha256=case_pin,
  case_request_sha256=sha(request_path),queue_path=header['common']['queue_path'],
  registration_directory=header['common']['registration_directory'],cohort_directory=header['common']['cohort_directory'],
  output_verdict=str(output),maximum_process_commit_bytes=rp['maximum_process_commit_bytes'],
  maximum_worker_seconds=rp['maximum_worker_seconds'],source_sha256=header['all_source_sha256'])
 path=directory/'request.json';write(path,req);nonce=secrets.token_hex(32)
 env=dict(os.environ,**WORKER_ENV,ENDPOINT_ARRAY_READBACK_NONCE=nonce)
 env['PYTHONPATH']=os.pathsep.join(map(str,[ROOT,ROOT/'src',ROOT/'.venv/Lib/site-packages']))
 for key in ['PYTHONHOME','PYTHONINSPECT','PYTHONSTARTUP']:env.pop(key,None)
 child=None;memory=[];started=time.monotonic();reason=None;final=None;error=None;assigned=False
 with WindowsMemoryJob(rp['maximum_process_commit_bytes']) as job,(directory/'stdout.log').open('xb') as out,(directory/'stderr.log').open('xb') as err:
  try:
   child=subprocess.Popen([sys._base_executable,'-S','-u',str(ROOT/BOOTSTRAP),'--worker',str(path)],cwd=ROOT,
    env=env,stdin=subprocess.PIPE,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
   job.assign(child)
   assigned=True
   h=dict(kind=req['kind'],request_sha256=sha(path),worker_pid=child.pid,supervisor_pid=os.getpid(),nonce=nonce,
    maximum_process_commit_bytes=rp['maximum_process_commit_bytes'])
   write(directory/'OS_job_before_import.json',dict(handshake=h,job=job.observation()))
   child.stdin.write(canonical(h)+b'\n');child.stdin.flush();child.stdin.close()
   while child.poll() is None:
    memory.append(observe_owned_process_memory(child));now=probe(directory)
    if time.monotonic()-started>=rp['maximum_worker_seconds']:reason='reader_hard_deadline'
    if type(now.get('physical_available_bytes')) is not int or now['physical_available_bytes']<rp['emergency_available_physical_bytes']:
     reason='reader_physical_resource_floor'
    if reason:final=job.observation();job.close();break
    time.sleep(.1)
   child.wait(timeout=5)
   if job.handle is not None:final=job.observation()
  except BaseException as caught:
   error=type(caught).__name__+': '+str(caught);reason=reason or 'reader_supervision_exception'
  finally:
   if child is not None and child.poll() is None:
    if job.handle is not None:final=job.observation();job.close()
    if not assigned:child.kill()
    child.wait(timeout=5)
 write(directory/'process_receipt.json',dict(status='completed' if child is not None and child.returncode==0 and reason is None else 'failed',
  worker_pid=None if child is None else child.pid,worker_spawned=child is not None,
  worker_reaped=child is None or child.poll() is not None,exit_code=None if child is None else child.returncode,
  reason=reason,error=error,job=final,
  elapsed_seconds=time.monotonic()-started,memory=memory,model_or_weight_loads=0,model_calls=0))
 if child is None or child.returncode!=0 or reason is not None or not output.is_file():raise RuntimeError('Pure array reader did not produce a verified verdict')
 verdict=read(output)
 if verdict['status']!='passed':raise ValueError('Only actual reader passed verdict may register an outcome')
 return verdict,output

def main():
 sys.path.insert(0,str(ROOT))
 from analysis.interpretability.endpoint_cohort_case_cpu_scope import run_bounded_cohort_case
 from analysis.interpretability.endpoint_cohort_batch_plan import verify_endpoint_cohort_batch_plan,endpoint_cohort_coverage_gate,classify_endpoint_batch_outcome
 if 'torch' in sys.modules or 'transformers' in sys.modules:raise RuntimeError('Batch controller must remain free of heavy model packages')
 for name,pin in APPROVED_SOURCE_PINS.items():
  if sha(ROOT/name)!=pin:raise ValueError('Reviewed source differs before batch creation: '+name)
 if sha(POLICY_PATH)!=POLICY_PIN:raise ValueError('Fixed finite execution policy required')
 plan=verify_endpoint_cohort_batch_plan(PLAN_DIRECTORY,expected_manifest_sha256=PLAN_PIN)['plan']
 rows=plan['remaining_train'];assert len(rows)==23 and all(x['partition']=='train' for x in rows)
 RUN.mkdir(exist_ok=True)
 policy=read(POLICY_PATH);paths=model_source_paths()
 extra=[BOOTSTRAP,'analysis/interpretability/run_endpoint_cohort_train.py','analysis/interpretability/endpoint_cohort_batch_plan.py']
 header_path=RUN/'batch_header.json'
 if not header_path.exists():
  prior_case=ROOT/'artifacts/interpretability/COHORT_ENGINEERING_PHASE_A_001_20261105/execution_R1/case'
  if sha(prior_case/'manifest.json')!='08d1da6a32d580aaad9bf27bcd4b9ce4bedb08c19d3bcab832a99b45f679a313':
   raise ValueError('Fixed engineering request source manifest differs')
  if sha(prior_case/'request.json')!=read(prior_case/'manifest.json')['files']['request.json']['sha256']:
   raise ValueError('Fixed original parent request bytes differ')
  previous=read(prior_case/'request.json')
  header=dict(schema_version=1,created_at=utc(),batch_plan_manifest_sha256=PLAN_PIN,execution_policy_sha256=POLICY_PIN,
   execution_policy=policy,model_source_sha256={n:sha(ROOT/n) for n in paths},
   all_source_sha256={n:sha(ROOT/n) for n in sorted(set(paths+extra))},
   common={k:previous[k] for k in ['binding','parent_files','manifest','splits','queue_path','queue_sha256',
    'registration_directory','registration_sha256','cohort_directory','method_policy_sha256']},
   original_cohort_manifest_sha256='6ac3edddb5ddeeb496b69ad44cce61bb8a97cc0114701b821272916f770721bf',
   engineering_case_directory=str(ENGINEERING),classes=['ang','hap','neu','sad'],partition='train',
   validation_execution_authorized=False)
  write(header_path,header)
  for name,pin in header['all_source_sha256'].items():
   dest=RUN/'source_before_batch'/name;dest.parent.mkdir(parents=True,exist_ok=True)
   with dest.open('xb') as f:f.write((ROOT/name).read_bytes())
   if sha(dest)!=pin:raise ValueError('Batch source snapshot differs')
 else:header=read(header_path)
 source_unchanged(header)
 lease=dict(supervisor_pid=os.getpid(),nonce=secrets.token_hex(32),header_sha256=sha(header_path),at=utc())
 lock=RUN/'batch_active.lock'
 try:
  with lock.open('xb') as f:f.write(canonical(lease)+b'\n')
 except FileExistsError:
  print(json.dumps(dict(status='deferred_existing_batch_lease',no_new_dispatch=True)));return
 sessions=RUN/'sessions';sessions.mkdir(exist_ok=True);session=sessions/f'session_{len(list(sessions.iterdir()))+1:04d}';session.mkdir()
 started=time.monotonic();stop_reason=None;all_children_reaped=True
 try:
  events=load_events();registered=[];terminals={e['case_id']:e for e in events if e['kind']=='case_registered'}
  if any(e['kind'] in ['case_execution_failed','case_readback_failed','case_stopped_for_drift'] for e in events):
   raise RuntimeError('An executed case failed or drifted; preserve diagnostics and require new reviewed repair scope')
  for row in rows:
   if row['case_id'] in terminals:
    e=terminals[row['case_id']];vpath=RUN/e['verdict_path'];assert sha(vpath)==e['verdict_sha256']
    assert sha(RUN/e['case_path']/'manifest.json')==e['case_manifest_sha256']
    registered.append(e['registered_verdict']);continue
   if time.monotonic()-started>policy['batch']['maximum_controller_seconds']-policy['batch']['minimum_remaining_seconds_before_new_case']:
    stop_reason='finite_controller_boundary_before_dispatch';break
   source_unchanged(header)
   root=RUN/'cases'/f"{row['prospective_execution_order']:02d}_{row['sample_id']}";root.mkdir(parents=True,exist_ok=True)
   case=root/'case';request_path=root/'request.json'
   if not request_path.exists():
    case.mkdir()
    req=dict(schema_version=1,phase_id='frozen_endpoint_cohort_case',sample_id=row['sample_id'],partition='train',
     target_index=row['fixed_target_index'],target_class=row['fixed_target_class'],classes=header['classes'],
     frozen_record_sha256=row['frozen_cohort_record_sha256'],case_directory=str(case),
     execution_policy_sha256=POLICY_PIN,resource_policy=policy['resource_policy'],
     original_cohort_manifest_sha256=header['original_cohort_manifest_sha256'],engineering_case_directory=str(ENGINEERING),
     producer_entrypoint=PRODUCER,python_executable=sys._base_executable,python_executable_sha256=sha(sys._base_executable),
     source_sha256=header['model_source_sha256'],**header['common'])
    write(request_path,req)
   else:
    history=[e for e in load_events() if e.get('case_id')==row['case_id']]
    if not history or history[-1]['kind']!='admission_deferred' or list(case.iterdir()):
     raise RuntimeError('No proof of the latest unchanged unstarted request; never repeat a spawned case')
    last=history[-1];receipt_path=RUN/last['process_receipt_path'];receipt=read(receipt_path)
    assert sha(receipt_path)==last['process_receipt_sha256']
    assert receipt['worker_spawned'] is False and receipt['worker_reaped'] is True and receipt['actual_model_calls']==0
    assert last['request_sha256']==sha(request_path) and last['decision']['same_request_unstarted_continuation_allowed'] is True
    prior_admission=receipt_path.parent
    assert not (prior_admission/'OS_job_assigned_before_handshake.json').exists()
    assert not (prior_admission/'stdout.log').exists() and not (prior_admission/'stderr.log').exists()
    assert not any((root/'admissions').glob('*/OS_job_assigned_before_handshake.json'))
    if (datetime.now(timezone.utc)-datetime.fromisoformat(last['at'])).total_seconds()<300:
     stop_reason='unstarted_admission_cooldown';break
   request=read(request_path)
   expected=dict(sample_id=row['sample_id'],partition='train',target_index=row['fixed_target_index'],
    target_class=row['fixed_target_class'],frozen_record_sha256=row['frozen_cohort_record_sha256'],
    source_sha256=header['model_source_sha256'],case_directory=str(case),execution_policy_sha256=POLICY_PIN,
    resource_policy=policy['resource_policy'],producer_entrypoint=PRODUCER,**header['common'])
   if any(canonical(request.get(k))!=canonical(v) for k,v in expected.items()):
    raise ValueError('Unstarted request differs from the frozen row, parent or batch source')
   admissions=root/'admissions';admissions.mkdir(exist_ok=True);adm=admissions/f"admission_{len(list(admissions.iterdir()))+1:04d}"
   append_event('case_dispatch_registered',case_id=row['case_id'],sample_id=row['sample_id'],request_sha256=sha(request_path),
    admission_path=adm.relative_to(RUN).as_posix(),source_snapshot_header_sha256=sha(header_path))
   try:
    receipt=run_bounded_cohort_case(request_path,adm,expected_request_sha256=sha(request_path))
   except BaseException as error:
    receipt_path=adm/'process_receipt.json';partial=read(receipt_path) if receipt_path.is_file() else {}
    all_children_reaped=partial.get('worker_reaped') is True
    append_event('case_execution_failed',case_id=row['case_id'],request_sha256=sha(request_path),
     process_receipt_path=receipt_path.relative_to(RUN).as_posix(),
     process_receipt_sha256=sha(receipt_path) if receipt_path.is_file() else None,
     worker_spawned=partial.get('worker_spawned'),worker_reaped=partial.get('worker_reaped'),
     error=type(error).__name__+': '+str(error),scientific_effects=None)
    stop_reason='supervision_exception_start_state_requires_diagnosis';break
   if not receipt.get('worker_spawned',False):
    witnesses=len(list(case.glob('actual_after_*.json')));job=(adm/'OS_job_assigned_before_handshake.json').exists()
    decision=classify_endpoint_batch_outcome(receipt['status'],worker_spawned=False,actual_model_forwards=0,
     actual_input_backwards=0,os_job_assigned=job,case_witness_count=witnesses)
    if not decision['same_request_unstarted_continuation_allowed']:raise RuntimeError('Unknown admission start state')
    append_event('admission_deferred',case_id=row['case_id'],request_sha256=sha(request_path),
     process_receipt_path=(adm/'process_receipt.json').relative_to(RUN).as_posix(),
     process_receipt_sha256=sha(adm/'process_receipt.json'),decision=decision)
    stop_reason='pre_spawn_resource_or_lease_defer';break
   if receipt['status']!='completed':
    all_children_reaped=receipt.get('worker_reaped') is True
    append_event('case_execution_failed',case_id=row['case_id'],process_receipt_path=(adm/'process_receipt.json').relative_to(RUN).as_posix(),
     request_sha256=sha(request_path),worker_spawned=True,scientific_effects=None)
    stop_reason='worker_or_supervision_failure_requires_diagnosis';break
   if receipt['worker_reaped'] is not True:raise RuntimeError('Reaping required before actual case publication')
   shutil.copyfile(request_path,case/'request.json');shutil.copytree(adm,case/'supervision')
   for name,pin in header['model_source_sha256'].items():
    source=RUN/'source_before_batch'/name;dest=case/'source_before_execution'/name;dest.parent.mkdir(parents=True,exist_ok=True)
    if sha(source)!=pin:raise ValueError('Frozen source snapshot drift before publication')
    with dest.open('xb') as f:f.write(source.read_bytes())
   files={p.relative_to(case).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(case.rglob('*')) if p.is_file()}
   write(case/'manifest.json',dict(schema_version=1,files=files));case_pin=sha(case/'manifest.json')
   try:
    verdict,vpath=readback(request_path,case,case_pin,root/'readback',header)
    expected_verdict=dict(case_id=row['case_id'],sample_id=row['sample_id'],partition='train',
     target_index=row['fixed_target_index'],target_class=row['fixed_target_class'],manifest_sha256=case_pin,
     request_sha256=sha(request_path),producer_source_sha256=APPROVED_SOURCE_PINS[PRODUCER],
     source_sha256=header['model_source_sha256'],queue_sha256=header['common']['queue_sha256'],
     method_policy_sha256=header['common']['method_policy_sha256'])
    if any(canonical(verdict.get(k))!=canonical(v) for k,v in expected_verdict.items()):
     raise ValueError('Actual reader verdict differs from this exact frozen train case and request')
   except BaseException as error:
    reader_receipt=root/'readback/process_receipt.json'
    reader_state=read(reader_receipt) if reader_receipt.is_file() else {}
    all_children_reaped=reader_state.get('worker_reaped') is True or (root/'readback/deferred.json').is_file()
    append_event('case_readback_failed',case_id=row['case_id'],case_manifest_sha256=case_pin,case_path=case.relative_to(RUN).as_posix(),
     error=type(error).__name__+': '+str(error),worker_spawned=True,scientific_effects=None)
    stop_reason='measured_case_pending_readback_repair_no_model_retry';break
   status=verdict['endpoint_status'];r=read(case/'case_report.json')
   decision=classify_endpoint_batch_outcome(status,worker_spawned=True,actual_model_forwards=r['actual_model_forwards'],
    actual_input_backwards=r['actual_input_backward_calls'],os_job_assigned=True,case_witness_count=len(list(case.glob('actual_after_*.json'))))
   reg=dict(case_id=row['case_id'],status=status,case_manifest_sha256=case_pin,
    reader_source_sha256=header['model_source_sha256'][READER],reader_verdict_sha256=sha(vpath),
    queue_sha256=header['common']['queue_sha256'],method_policy_sha256=header['common']['method_policy_sha256'])
   event=append_event('case_registered',case_id=row['case_id'],sample_id=row['sample_id'],status=status,
    case_manifest_sha256=case_pin,case_path=case.relative_to(RUN).as_posix(),verdict_path=vpath.relative_to(RUN).as_posix(),
    verdict_sha256=sha(vpath),registered_verdict=reg,decision=decision)
   registered.append(reg);gate=endpoint_cohort_coverage_gate(plan,registered)
   progress=dict(at=utc(),registered_new_train=len(registered),complete_train_including_engineering=gate['complete_train_count'],
    gate=gate,last_case=row['sample_id'],last_status=status,validation_execution_authorized=False)
   write(session/f"progress_{len(registered):02d}.json",progress)
   print(json.dumps(progress),flush=True)
   if decision['stop_batch']:
    append_event('case_stopped_for_drift',case_id=row['case_id'],status=status,case_manifest_sha256=case_pin)
    stop_reason='scientific_drift_stop';break
  gate=endpoint_cohort_coverage_gate(plan,registered)
  write(session/'session_report.json',dict(at=utc(),stop_reason=stop_reason,registered_new_train=len(registered),coverage=gate,
   elapsed_seconds=time.monotonic()-started,validation_execution_authorized=False,all_owned_children_reaped=all_children_reaped,
   model_weight_loads_in_supervisor=0,source_header_sha256=sha(header_path)))
  print(json.dumps(dict(status='train_batch_invocation_finished',stop_reason=stop_reason,coverage=gate)),flush=True)
 finally:
  if lock.is_file() and lock.read_bytes()==canonical(lease)+b'\n':lock.unlink()

if __name__=='__main__':main()
