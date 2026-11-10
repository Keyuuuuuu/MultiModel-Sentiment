"""Publish the already measured case without inference, then remaining train.

Only storage layout and controller crash evidence change. The original19/1
producer, reader, sources, method and resource policies remain exact.
"""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import secrets
import sys
import time
import traceback

from . import run_endpoint_cohort_train as old

ROOT=old.ROOT
RUN=old.RUN
CONTROL=RUN/'continuation_v2'
POLICY=ROOT/'configs/interpretability_endpoint_cohort_continuation_v2.json'
ENTRY='analysis/interpretability/resume_endpoint_cohort_train_v2.py'
PUBLISHER='analysis/interpretability/endpoint_cohort_case_publication.py'
LEGACY_ID='fold0:train:Ses04F_impro07_M043:hap'

def require(value,message):
 if not value:raise ValueError(message)

def layout(row):
 n=f"{row['prospective_execution_order']:02d}"
 if row['case_id']==LEGACY_ID:
  root=RUN/'cases/01_Ses04F_impro07_M043'
  return dict(request=root/'request.json',raw=root/'case',admissions=root/'admissions',pub=RUN/'p'/n,reader=RUN/'v'/n)
 return dict(request=RUN/'q'/f'{n}.json',raw=RUN/'r'/n,admissions=RUN/'a'/n,pub=RUN/'p'/n,reader=RUN/'v'/n)

def own_sources():
 return {n:old.sha(ROOT/n) for n in [ENTRY,PUBLISHER,'configs/interpretability_endpoint_cohort_continuation_v2.json']}

def unchanged(header,control):
 old.source_unchanged(header)
 require(own_sources()==control['source_sha256'],'Continuation/publisher source changed')
 for name,pin in control['source_sha256'].items():
  require(old.sha(CONTROL/'source_before_execution'/name)==pin,'Continuation source snapshot differs')

def validate_request(request,row,where,header):
 expected=dict(sample_id=row['sample_id'],partition='train',target_index=row['fixed_target_index'],
  target_class=row['fixed_target_class'],frozen_record_sha256=row['frozen_cohort_record_sha256'],
  source_sha256=header['model_source_sha256'],case_directory=str(where['raw']),execution_policy_sha256=old.POLICY_PIN,
  resource_policy=header['execution_policy']['resource_policy'],producer_entrypoint=old.PRODUCER,**header['common'])
 require(all(old.canonical(request.get(k))==old.canonical(v) for k,v in expected.items()),'Frozen request/row/source differs')

def no_start_continuation(history,where):
 require(history and history[-1]['kind']=='admission_deferred','Latest evidence is not proven unstarted')
 last=history[-1];path=RUN/last['process_receipt_path'];receipt=old.read(path)
 require(old.sha(path)==last['process_receipt_sha256'] and receipt['worker_spawned'] is False
  and receipt['worker_reaped'] is True and receipt['actual_model_calls']==0,'No-start receipt differs')
 require(old.sha(where['request'])==last['request_sha256'] and last['decision']['proven_no_start'] is True,
  'Unstarted request or exact no-start decision differs')
 require(not list(where['raw'].iterdir()),'Unstarted raw case must be empty')
 require(not any(where['admissions'].glob('*/OS_job_assigned_before_handshake.json'))
  and not any(where['admissions'].glob('*/stdout.log')) and not any(where['admissions'].glob('*/stderr.log')),
  'Any previous worker/Job/log prevents model continuation')
 return (datetime.now(timezone.utc)-datetime.fromisoformat(last['at'])).total_seconds()>=300

def preflight(where,header):
 require(not where['pub'].exists(),'Existing publication needs explicit repair, never overwrite')
 for name in header['model_source_sha256']:
  target=where['pub']/'source_before_execution'/name
  require(len(str(target.absolute()))<=240,'Normal publication path must stay within240 characters')

def publish_and_register(row,where,admission,header,control):
 from .endpoint_cohort_case_publication import publish_measured_cohort_case
 preflight(where,header)
 request_pin=old.sha(where['request'])
 result=publish_measured_cohort_case(where['raw'],where['pub'],where['request'],admission,RUN/'source_before_batch',
  expected_request_sha256=request_pin,expected_model_sources=header['model_source_sha256'])
 CONTROL.joinpath('publication_receipts').mkdir(exist_ok=True)
 receipt_path=CONTROL/'publication_receipts'/f"{row['prospective_execution_order']:02d}.json"
 old.write(receipt_path,result)
 case_pin=old.sha(where['pub']/'manifest.json')
 unchanged(header,control)
 where['reader'].parent.mkdir(exist_ok=True)
 verdict,path=old.readback(where['request'],where['pub'],case_pin,where['reader'],header)
 expected=dict(case_id=row['case_id'],sample_id=row['sample_id'],partition='train',target_index=row['fixed_target_index'],
  target_class=row['fixed_target_class'],manifest_sha256=case_pin,request_sha256=request_pin,
  producer_source_sha256=old.APPROVED_SOURCE_PINS[old.PRODUCER],source_sha256=header['model_source_sha256'],
  queue_sha256=header['common']['queue_sha256'],method_policy_sha256=header['common']['method_policy_sha256'])
 require(verdict['status']=='passed' and all(old.canonical(verdict.get(k))==old.canonical(v) for k,v in expected.items()),
  'Actual reader verdict must match this exact measured case')
 from .endpoint_cohort_batch_plan import classify_endpoint_batch_outcome
 decision=classify_endpoint_batch_outcome(verdict['endpoint_status'],worker_spawned=True,
  actual_model_forwards=verdict['actual_model_forwards'],actual_input_backwards=verdict['actual_input_backward_calls'],
  os_job_assigned=True,case_witness_count=len(list(where['pub'].glob('actual_after_*.json'))))
 reg=dict(case_id=row['case_id'],status=verdict['endpoint_status'],case_manifest_sha256=case_pin,
  reader_source_sha256=header['model_source_sha256'][old.READER],reader_verdict_sha256=old.sha(path),
  queue_sha256=header['common']['queue_sha256'],method_policy_sha256=header['common']['method_policy_sha256'])
 old.append_event('case_registered',case_id=row['case_id'],sample_id=row['sample_id'],status=verdict['endpoint_status'],
  case_manifest_sha256=case_pin,case_path=where['pub'].relative_to(RUN).as_posix(),
  verdict_path=path.relative_to(RUN).as_posix(),verdict_sha256=old.sha(path),registered_verdict=reg,decision=decision,
  publication_receipt_path=receipt_path.relative_to(RUN).as_posix(),publication_receipt_sha256=old.sha(receipt_path),
  continuation_header_sha256=old.sha(CONTROL/'header_R1.json'))
 return reg,decision

def main():
 from .endpoint_cohort_case_cpu_scope import run_bounded_cohort_case
 from .endpoint_cohort_batch_plan import verify_endpoint_cohort_batch_plan,endpoint_cohort_coverage_gate,classify_endpoint_batch_outcome
 require('torch' not in sys.modules and 'transformers' not in sys.modules,'Supervisor must remain Torch-free')
 policy=old.read(POLICY);header=old.read(RUN/'batch_header.json')
 require(old.sha(RUN/'batch_header.json')==policy['original_batch_header_sha256'],'Original batch header differs')
 require(old.sha(old.POLICY_PATH)==policy['original_execution_policy_sha256']==old.POLICY_PIN,'Original policy differs')
 require(policy['maximum_new_model_workers']==22 and policy['maximum_controller_seconds']==3500
  and policy['minimum_remaining_seconds_before_new_model_case']==240 and policy['validation_execution_authorized'] is False,
  'Fixed finite train-only continuation required')
 plan=verify_endpoint_cohort_batch_plan(old.PLAN_DIRECTORY,expected_manifest_sha256=old.PLAN_PIN)['plan']
 rows=plan['remaining_train'];require(len(rows)==23 and all(r['partition']=='train' for r in rows),'Original23 train only')
 CONTROL.mkdir(exist_ok=True);control_path=CONTROL/'header_R1.json'
 if not control_path.exists():
  control=dict(schema_version=1,created_at=old.utc(),source_sha256=own_sources(),
   original_batch_header_sha256=old.sha(RUN/'batch_header.json'),policy=policy,validation_execution_authorized=False)
  old.write(control_path,control)
  for name,pin in control['source_sha256'].items():
   target=CONTROL/'source_before_execution'/name;target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('xb') as f:f.write((ROOT/name).read_bytes())
 else:control=old.read(control_path)
 unchanged(header,control)
 lease=dict(supervisor_pid=os.getpid(),nonce=secrets.token_hex(32),header_sha256=old.sha(control_path),at=old.utc())
 lock=RUN/'batch_active.lock'
 try:
  with lock.open('xb') as f:f.write(old.canonical(lease)+b'\n')
 except FileExistsError:
  print(json.dumps(dict(status='deferred_existing_batch_lease',new_dispatch=False)),flush=True);return
 sessions=CONTROL/'sessions';sessions.mkdir(exist_ok=True)
 session=sessions/f"session_{len(list(sessions.iterdir()))+1:04d}";session.mkdir()
 started=time.monotonic();spawned=0;repaired=0;registered=[];reason=None;reaped=True
 try:
  events=old.load_events()
  require(not any(e['kind'] in ['case_execution_failed','case_readback_failed','case_stopped_for_drift'] for e in events),
   'Previous execution/readback/drift failure requires a separately reviewed repair')
  terminal={e['case_id']:e for e in events if e['kind']=='case_registered'}
  for row in rows:
   case_id=row['case_id'];where=layout(row)
   if case_id in terminal:
    e=terminal[case_id];require(old.sha(RUN/e['verdict_path'])==e['verdict_sha256']
     and old.sha(RUN/e['case_path']/'manifest.json')==e['case_manifest_sha256'],'Registered saved verdict/case pin differs')
    registered.append(e['registered_verdict']);continue
   unchanged(header,control);preflight(where,header)
   history=[e for e in old.load_events() if e.get('case_id')==case_id]
   admission=None
   if history and history[-1]['kind']=='case_dispatch_registered':
    admission=RUN/history[-1]['admission_path'];receipt=old.read(admission/'process_receipt.json')
    require(receipt['status']=='completed' and receipt['worker_spawned'] is True and receipt['worker_reaped'] is True
     and receipt['exit_code']==0 and receipt['request_sha256']==old.sha(where['request']),
     'Pending dispatched case is measured/reaped or cannot continue; never model retry')
    validate_request(old.read(where['request']),row,where,header);repaired+=1
   else:
    if time.monotonic()-started>3500-240 or spawned>=22:reason='finite_boundary_before_new_model_dispatch';break
    if where['request'].exists():
     validate_request(old.read(where['request']),row,where,header)
     if not no_start_continuation(history,where):reason='proven_unstarted_admission_cooldown';break
    else:
     require(not history and not where['raw'].exists(),'Fresh request cannot overwrite any earlier execution')
     where['raw'].mkdir(parents=True);where['request'].parent.mkdir(exist_ok=True)
     request=dict(schema_version=1,phase_id='frozen_endpoint_cohort_case',sample_id=row['sample_id'],partition='train',
      target_index=row['fixed_target_index'],target_class=row['fixed_target_class'],classes=header['classes'],
      frozen_record_sha256=row['frozen_cohort_record_sha256'],case_directory=str(where['raw']),
      execution_policy_sha256=old.POLICY_PIN,resource_policy=header['execution_policy']['resource_policy'],
      original_cohort_manifest_sha256=header['original_cohort_manifest_sha256'],engineering_case_directory=str(old.ENGINEERING),
      producer_entrypoint=old.PRODUCER,python_executable=sys._base_executable,python_executable_sha256=old.sha(sys._base_executable),
      source_sha256=header['model_source_sha256'],**header['common'])
     old.write(where['request'],request)
    where['admissions'].mkdir(parents=True,exist_ok=True)
    admission=where['admissions']/f"{len(list(where['admissions'].iterdir()))+1:02d}"
    old.append_event('case_dispatch_registered',case_id=case_id,sample_id=row['sample_id'],request_sha256=old.sha(where['request']),
     admission_path=admission.relative_to(RUN).as_posix(),source_snapshot_header_sha256=old.sha(RUN/'batch_header.json'),
     continuation_header_sha256=old.sha(control_path))
    try:receipt=run_bounded_cohort_case(where['request'],admission,expected_request_sha256=old.sha(where['request']))
    except BaseException as error:
     rp=admission/'process_receipt.json';r=old.read(rp) if rp.is_file() else {};reaped=r.get('worker_reaped') is True
     old.append_event('case_execution_failed',case_id=case_id,request_sha256=old.sha(where['request']),
      process_receipt_path=rp.relative_to(RUN).as_posix(),worker_spawned=r.get('worker_spawned'),
      error=type(error).__name__+': '+str(error),scientific_effects=None)
     reason='scope_exception_stop';break
    if receipt['worker_spawned'] is False:
     decision=classify_endpoint_batch_outcome(receipt['status'],worker_spawned=False,actual_model_forwards=0,
      actual_input_backwards=0,os_job_assigned=(admission/'OS_job_assigned_before_handshake.json').exists(),
      case_witness_count=len(list(where['raw'].glob('actual_after_*.json'))))
     require(decision['proven_no_start'],'Unknown start status cannot continue')
     old.append_event('admission_deferred',case_id=case_id,request_sha256=old.sha(where['request']),
      process_receipt_path=(admission/'process_receipt.json').relative_to(RUN).as_posix(),
      process_receipt_sha256=old.sha(admission/'process_receipt.json'),decision=decision)
     reason='pre_spawn_resource_or_lease_defer';break
    spawned+=1;reaped=receipt.get('worker_reaped') is True
    if receipt['status']!='completed' or not reaped:
     old.append_event('case_execution_failed',case_id=case_id,request_sha256=old.sha(where['request']),
      process_receipt_path=(admission/'process_receipt.json').relative_to(RUN).as_posix(),worker_spawned=True,scientific_effects=None)
     reason='model_worker_failure_stop';break
   try:reg,decision=publish_and_register(row,where,admission,header,control)
   except BaseException:
    if where['reader'].exists():
     reader_receipt=where['reader']/'process_receipt.json'
     reader_state=old.read(reader_receipt) if reader_receipt.is_file() else {}
     reaped=reader_state.get('worker_reaped') is True or (where['reader']/'deferred.json').is_file()
    old.write(session/'publication_or_readback_failure.json',dict(case_id=case_id,request_sha256=old.sha(where['request']),
     traceback=traceback.format_exc(),model_will_not_be_retried=True,scientific_effects=None))
    reason='measured_case_publication_or_readback_repair_required';break
   registered.append(reg);gate=endpoint_cohort_coverage_gate(plan,registered)
   progress=dict(at=old.utc(),case_id=case_id,status=reg['status'],complete_train=gate['complete_train_count'],
    registered_remaining=len(registered),new_model_workers=spawned,previous_measurement_publications=repaired,
    coverage_gate_passed=gate['coverage_gate_passed'],validation_execution_authorized=False)
   old.write(session/f"progress_{len(registered):02d}.json",progress);print(json.dumps(progress),flush=True)
   if decision['stop_batch']:
    old.append_event('case_stopped_for_drift',case_id=case_id,status=reg['status'],case_manifest_sha256=reg['case_manifest_sha256'])
    reason='actual_drift_stop';break
 except BaseException:
  reason='controller_exception_stop'
  old.write(session/'controller_failure.json',dict(traceback=traceback.format_exc(),model_will_not_be_retried=True))
  raise
 finally:
  try:
   final_registered=[e['registered_verdict'] for e in old.load_events() if e['kind']=='case_registered']
   gate=endpoint_cohort_coverage_gate(plan,final_registered)
   report=dict(at=old.utc(),stop_reason=reason,elapsed_seconds=time.monotonic()-started,new_model_workers=spawned,
    previous_measurement_publications=repaired,coverage=gate,all_owned_children_reaped=reaped,
    supervisor_model_or_weight_loads=0,validation_execution_authorized=False)
   old.write(session/'session_report.json',report);print(json.dumps(dict(status='continuation_finished',**report)),flush=True)
  finally:
   if lock.is_file() and lock.read_bytes()==old.canonical(lease)+b'\n':lock.unlink()

if __name__=='__main__':main()
