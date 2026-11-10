"""Register a new environment only for a proved unstarted remaining request.

Preserve case15's historical failure/resolution and every registered result.
Only q17, already proved unstarted, may receive the new interpreter identity.
The original19/1 model source, parent, method and resource limits stay exact;
interpreter bytes are a separately reported environment, never equivalence.
"""
from datetime import datetime,timezone
import hashlib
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
CONTROL=RUN/'continuation_v4'
POLICY=ROOT/'configs/interpretability_endpoint_cohort_continuation_v4.json'
ENTRY='analysis/interpretability/resume_endpoint_cohort_train_v4.py'
PUBLISHER='analysis/interpretability/endpoint_cohort_case_publication.py'
LEGACY_ID='fold0:train:Ses04F_impro07_M043:hap'

RESOLVER='analysis/interpretability/endpoint_cohort_python_identity_resolution.py'
RESOLVER_PIN='9936916cdfdc75dfbab5231cb02c8edd1511e33f5239a95804495ca430d80315'
REBOUND_ID='fold0:train:Ses03F_script01_3_M011:hap'
PROOF_DIRECTORY=RUN/'identity_resolution_R1'
PROOF_PIN='446ad2ac0b93728547c71754dd4a191211d492beea3925fabc8ac390ba1893d0'
FAILED_EVENT='f347d904e79673e501922de95af36af11281771bc9d70629c73d1c8dcb03e03e'
HISTORICAL_PYTHON_PIN='17e6b9d2e702b43fd88154d9df419d32eab10728151f81d921bf32684ffd459e'
NEW_PYTHON_PIN='6226f0233b9cb842eee9bbd13af80ac23abc62ecca67004419f8a445ade1830b'
REVISION_VERIFIER='analysis/interpretability/endpoint_cohort_runtime_revision_v4.py'
REVISION_VERIFIER_PIN='e52a5c8cbdd0a6f505a50402ffa5bab7d50280d7f74853b42421af07a5e85fad'
REVISION_DIRECTORY=RUN/'runtime_revision_v4_R1'
REVISION_PIN='ae1dbbd76a8eb413a24872794a2bd67f61bbc3f55f5a49f560412b38225d3a35'
REVISION_CASE_ID='fold0:train:Ses03F_script01_3_M041:sad'
REVISION_KIND='execution_environment_revision_registered_unstarted'
LAST_DEFERRED_EVENT='83cead6179a2f4e00e9d68161b5a4657fdcd67f86a4701cca5ca203344731b6d'
ORIGINAL_REQUEST_PIN='fb8c82e39a1c03d2de982d04a314115771bdfbc5b3a37112f1f4e51eef22b101'

def expected_controller_policy():
 return dict(schema_version=1,policy_id='FROZEN_TRAIN_PROVEN_UNSTARTED_RUNTIME_REVISION_V4',
  original_batch_header_sha256='995a915a9407c39f409994695b4efa2aa830e8c5e77f5dbfe1e066bf8081ded4',
  original_execution_policy_sha256=old.POLICY_PIN,original_model_producer_sha256=old.APPROVED_SOURCE_PINS[old.PRODUCER],
  original_case_reader_sha256=old.APPROVED_SOURCE_PINS[old.READER],maximum_controller_seconds=1800,
  minimum_remaining_seconds_before_new_model_case=240,maximum_new_model_workers=7,
  maximum_normal_publication_path_characters=240,minimum_unstarted_admission_continuation_seconds=300,
  measured_case_publication_has_zero_model_calls=True,preserve_original_raw_case_request_source_and_all_arrays=True,
  short_layout=dict(requests='q',raw_cases='r',publications='p',admissions='a',readbacks='v'),
  case_failure_stops_new_dispatch=True,unknown_or_spawned_case_is_never_model_retried=True,
  validation_execution_authorized=False,GPU_training_remote_download_or_paid_action=False,
  historical_python_executable_sha256=HISTORICAL_PYTHON_PIN,python_executable_sha256=NEW_PYTHON_PIN,
  resolution_proof_manifest_sha256=PROOF_PIN,runtime_revision_proof_manifest_sha256=REVISION_PIN,
  runtime_revision_event_kind=REVISION_KIND,only_existing_request_allowed_to_rebind='q/17.json',rebound_request='q/17r2.json',
  numeric_environment_equivalence_verified=False,report_execution_environments_separately=True)

def validate_controller_policy(policy):
 require(isinstance(policy,dict) and old.canonical(policy)==old.canonical(expected_controller_policy()),
  'Exact finite train-only V4 controller policy required')
 return policy

def rebound_request(original):
 require(original.get('python_executable_sha256')==HISTORICAL_PYTHON_PIN,'Only original pinned17 request may be rebound')
 result=dict(original);result['case_directory']=str(RUN/'r/17r2');result['python_executable_sha256']=NEW_PYTHON_PIN
 return result

def verify_historical_identity_rebind(header):
 from .endpoint_cohort_python_identity_resolution import verify_python_identity_resolution
 require(old.sha(ROOT/RESOLVER)==RESOLVER_PIN,'Pinned zero-start verifier differs')
 proof=verify_python_identity_resolution(PROOF_DIRECTORY,expected_manifest_sha256=PROOF_PIN)['proof']
 require(proof['proven_no_start'] is True and proof['failed_event_sha256']==FAILED_EVENT
  and proof['model_worker_spawns_by_proof']==0 and proof['model_calls_by_proof']==0
  and proof['numeric_environment_equivalence_verified'] is False,'Exact pre-Popen no-start proof required')
 require(HISTORICAL_PYTHON_PIN==proof['new_python_executable_sha256'],
  'Original historical17 environment pin differs')
 original=RUN/'q/15.json';request=old.read(original)
 require(old.sha(original)==proof['failed_request_sha256'] and request['source_sha256']==header['model_source_sha256'],
  'Original unstarted source request differs')
 expected=dict(request);expected['case_directory']=str(RUN/'r/15r2');expected['python_executable_sha256']=HISTORICAL_PYTHON_PIN
 target=RUN/'q/15r2.json';raw=RUN/'r/15r2'
 require(target.is_file() and raw.is_dir() and old.canonical(old.read(target))==old.canonical(expected),
  'Completed historical rebound request must be preserved, never created or rewritten byV4')
 events=old.load_events();resolved=[e for e in events if e['kind']=='pre_spawn_failure_resolved_no_start']
 expected_resolution=dict(case_id=REBOUND_ID,failed_event_sha256=FAILED_EVENT,
  failed_request_sha256=proof['failed_request_sha256'],proof_path=PROOF_DIRECTORY.relative_to(RUN).as_posix(),
  proof_manifest_sha256=PROOF_PIN,old_python_executable_sha256=proof['old_python_executable_sha256'],
  new_python_executable_sha256=HISTORICAL_PYTHON_PIN,rebound_request_path='q/15r2.json',
  rebound_request_sha256=old.sha(target),proven_no_start=True,
  original_unknown_start_event_unchanged=True,numeric_environment_equivalence_verified=False)
 require(len(resolved)==1 and all(old.canonical(resolved[0].get(k))==old.canonical(v) for k,v in expected_resolution.items()),
  'Existing historical resolution must match its exact proof and request')
 return proof

def revision_fields(proof,rebound_pin):
 expected=dict(case_id=REVISION_CASE_ID,original_request_path='q/17.json',original_request_sha256=ORIGINAL_REQUEST_PIN,
  original_deferred_event_sha256=LAST_DEFERRED_EVENT,proof_path=REVISION_DIRECTORY.relative_to(RUN).as_posix(),
  proof_manifest_sha256=REVISION_PIN,old_python_executable_sha256=HISTORICAL_PYTHON_PIN,
  new_python_executable_sha256=NEW_PYTHON_PIN,rebound_request_path='q/17r2.json',rebound_request_sha256=rebound_pin,
  rebound_case_directory='r/17r2',source_snapshot_header_sha256=proof['original_batch_header_sha256'],
  proven_no_start=True,historical_results_preserved=True,numeric_environment_equivalence_verified=False)
 return expected

def prepare_runtime_revision(header):
 from .endpoint_cohort_runtime_revision_v4 import verify_runtime_revision_v4
 require(old.sha(ROOT/REVISION_VERIFIER)==REVISION_VERIFIER_PIN,'New runtime-proof verifier differs')
 proof=verify_runtime_revision_v4(REVISION_DIRECTORY,expected_manifest_sha256=REVISION_PIN)['proof']
 require(proof['case_id']==REVISION_CASE_ID and proof['original_request_path']=='q/17.json'
  and proof['original_request_sha256']==ORIGINAL_REQUEST_PIN
  and proof['original_deferred_event_sha256']==LAST_DEFERRED_EVENT
  and proof['old_python_executable_sha256']==HISTORICAL_PYTHON_PIN
  and proof['new_python_executable_sha256']==NEW_PYTHON_PIN
  and proof['rebound_request_path']=='q/17r2.json' and proof['rebound_case_directory']=='r/17r2'
  and proof['proven_no_start'] is True and proof['historical_results_preserved'] is True
  and proof['numeric_environment_equivalence_verified'] is False
  and type(proof['model_worker_spawns_by_proof']) is int and proof['model_worker_spawns_by_proof']==0
  and type(proof['model_calls_by_proof']) is int and proof['model_calls_by_proof']==0
  and proof['source_model_sha256']==header['model_source_sha256']
  and proof['original_batch_header_sha256']==old.sha(RUN/'batch_header.json'),
  'New proof must bind this one unstarted request and the unchanged scientific sources')
 require(old.sha(sys._base_executable)==NEW_PYTHON_PIN,'Current observed runtime differs from V4 pin')
 original=RUN/'q/17.json';request=old.read(original)
 require(old.sha(original)==ORIGINAL_REQUEST_PIN and request['source_sha256']==header['model_source_sha256'],
  'Original unstarted q17 request differs')
 expected=rebound_request(request)
 expected_pin=hashlib.sha256(old.canonical(expected)+b'\n').hexdigest()
 require(proof['rebound_request_sha256']==expected_pin,'Proof must bind exact canonical rebound request bytes')
 target=RUN/'q/17r2.json';raw=RUN/'r/17r2';events=old.load_events()
 revisions=[e for e in events if e['kind']==REVISION_KIND]
 if revisions:
  require(target.is_file() and raw.is_dir() and old.sha(target)==expected_pin
   and old.canonical(old.read(target))==old.canonical(expected),
   'Existing immutable V4 request differs')
  fields=revision_fields(proof,old.sha(target))
  require(len(revisions)==1 and all(old.canonical(revisions[0].get(k))==old.canonical(v) for k,v in fields.items()),
   'Existing runtime transition must match the same proof and request')
 else:
  require(events[-1]['kind']=='admission_deferred' and events[-1]['event_sha256']==LAST_DEFERRED_EVENT
   and events[-1]['request_sha256']==ORIGINAL_REQUEST_PIN,'First revision must follow original exact defer event55')
  require(not target.exists() and not raw.exists() and not (RUN/'a/17r2').exists()
   and not (RUN/'p/17').exists() and not (RUN/'v/17').exists(),
   'Any prior rebound output or publication requires diagnosis; never overwrite')
  require((datetime.now(timezone.utc)-datetime.fromisoformat(events[-1]['at'])).total_seconds()>=300,
   'Original unstarted defer cooldown is preserved')
  raw.mkdir(parents=True);old.write(target,expected)
  old.append_event(REVISION_KIND,**revision_fields(proof,old.sha(target)))
 return proof

def no_unresolved_failures(events):
 resolutions=[e for e in events if e['kind']=='pre_spawn_failure_resolved_no_start']
 require(len(resolutions)==1 and resolutions[0]['failed_event_sha256']==FAILED_EVENT,'One exact no-start resolution required')
 for e in events:
  if e['kind'] in ['case_execution_failed','case_readback_failed','case_stopped_for_drift']:
   require(e['kind']=='case_execution_failed' and e['event_sha256']==FAILED_EVENT,
    'Other failed/unknown/drift cases remain blocked and can never model retry')


def require(value,message):
 if not value:raise ValueError(message)

def layout(row):
 n=f"{row['prospective_execution_order']:02d}"
 if row['case_id']==REVISION_CASE_ID:
  return dict(request=RUN/'q/17r2.json',raw=RUN/'r/17r2',admissions=RUN/'a/17r2',pub=RUN/'p/17',reader=RUN/'v/17')
 if row['case_id']==REBOUND_ID:
  return dict(request=RUN/'q/15r2.json',raw=RUN/'r/15r2',admissions=RUN/'a/15r2',pub=RUN/'p/15',reader=RUN/'v/15')
 if row['case_id']==LEGACY_ID:
  root=RUN/'cases/01_Ses04F_impro07_M043'
  return dict(request=root/'request.json',raw=root/'case',admissions=root/'admissions',pub=RUN/'p'/n,reader=RUN/'v'/n)
 return dict(request=RUN/'q'/f'{n}.json',raw=RUN/'r'/n,admissions=RUN/'a'/n,pub=RUN/'p'/n,reader=RUN/'v'/n)

def own_sources():
 return {n:old.sha(ROOT/n) for n in [ENTRY,PUBLISHER,RESOLVER,REVISION_VERIFIER,'configs/interpretability_endpoint_cohort_continuation_v4.json']}

def unchanged(header,control):
 old.source_unchanged(header)
 require(old.sha(sys._base_executable)==NEW_PYTHON_PIN,'Observed runtime bytes changed before V4 dispatch')
 require(old.sha(REVISION_DIRECTORY/'manifest.json')==REVISION_PIN
  and old.sha(PROOF_DIRECTORY/'manifest.json')==PROOF_PIN,'Pinned runtime proof manifest changed before dispatch')
 require(own_sources()==control['source_sha256'],'Continuation/publisher source changed')
 for name,pin in control['source_sha256'].items():
  require(old.sha(CONTROL/'source_before_execution'/name)==pin,'Continuation source snapshot differs')

def validate_request(request,row,where,header):
 expected=dict(schema_version=1,phase_id='frozen_endpoint_cohort_case',sample_id=row['sample_id'],partition='train',target_index=row['fixed_target_index'],
  target_class=row['fixed_target_class'],frozen_record_sha256=row['frozen_cohort_record_sha256'],
  source_sha256=header['model_source_sha256'],case_directory=str(where['raw']),execution_policy_sha256=old.POLICY_PIN,
  resource_policy=header['execution_policy']['resource_policy'],producer_entrypoint=old.PRODUCER,
  python_executable=sys._base_executable,python_executable_sha256=NEW_PYTHON_PIN,
  classes=header['classes'],original_cohort_manifest_sha256=header['original_cohort_manifest_sha256'],
  engineering_case_directory=str(old.ENGINEERING),**header['common'])
 require(old.canonical(request)==old.canonical(expected),'Frozen request/row/source differs')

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
 policy=validate_controller_policy(old.read(POLICY));header=old.read(RUN/'batch_header.json')
 require(old.sha(RUN/'batch_header.json')==policy['original_batch_header_sha256'],'Original batch header differs')
 require(old.sha(old.POLICY_PATH)==policy['original_execution_policy_sha256']==old.POLICY_PIN,'Original policy differs')
 require(type(policy['maximum_new_model_workers']) is int and policy['maximum_new_model_workers']==7 and policy['maximum_controller_seconds']==1800
  and policy['minimum_remaining_seconds_before_new_model_case']==240 and policy['validation_execution_authorized'] is False,
  'Fixed finite train-only continuation required')
 require(policy['python_executable_sha256']==NEW_PYTHON_PIN and policy['resolution_proof_manifest_sha256']==PROOF_PIN
  and policy['runtime_revision_proof_manifest_sha256']==REVISION_PIN
  and policy['numeric_environment_equivalence_verified'] is False and policy['report_execution_environments_separately'] is True,
  'Exact runtime revision and separate-environment reporting policy required')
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
 observed_python_at_start=old.sha(sys._base_executable)
 try:
  verify_historical_identity_rebind(header)
  prepare_runtime_revision(header)
  events=old.load_events();no_unresolved_failures(events)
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
    if time.monotonic()-started>1800-240 or spawned>=7:reason='finite_boundary_before_new_model_dispatch';break
    if where['request'].exists():
     validate_request(old.read(where['request']),row,where,header)
     if history and history[-1]['kind']=='pre_spawn_failure_resolved_no_start':
      require(case_id==REBOUND_ID and history[-1]['rebound_request_sha256']==old.sha(where['request'])
       and not list(where['raw'].iterdir()) and not where['admissions'].exists(),'Only the proven fresh rebound request may dispatch')
     elif history and history[-1]['kind']==REVISION_KIND:
      require(case_id==REVISION_CASE_ID and history[-1]['rebound_request_sha256']==old.sha(where['request'])
       and not list(where['raw'].iterdir()) and not where['admissions'].exists(),
       'Only the newly proven unstarted q17 revision may dispatch')
     elif not no_start_continuation(history,where):reason='proven_unstarted_admission_cooldown';break
    else:
     require(not history and not where['raw'].exists(),'Fresh request cannot overwrite any earlier execution')
     where['raw'].mkdir(parents=True);where['request'].parent.mkdir(exist_ok=True)
     request=dict(schema_version=1,phase_id='frozen_endpoint_cohort_case',sample_id=row['sample_id'],partition='train',
      target_index=row['fixed_target_index'],target_class=row['fixed_target_class'],classes=header['classes'],
      frozen_record_sha256=row['frozen_cohort_record_sha256'],case_directory=str(where['raw']),
      execution_policy_sha256=old.POLICY_PIN,resource_policy=header['execution_policy']['resource_policy'],
      original_cohort_manifest_sha256=header['original_cohort_manifest_sha256'],engineering_case_directory=str(old.ENGINEERING),
      producer_entrypoint=old.PRODUCER,python_executable=sys._base_executable,python_executable_sha256=NEW_PYTHON_PIN,
      source_sha256=header['model_source_sha256'],**header['common'])
     old.write(where['request'],request)
    where['admissions'].mkdir(parents=True,exist_ok=True)
    admission=where['admissions']/f"{len(list(where['admissions'].iterdir()))+1:02d}"
    old.append_event('case_dispatch_registered',case_id=case_id,sample_id=row['sample_id'],request_sha256=old.sha(where['request']),
     admission_path=admission.relative_to(RUN).as_posix(),source_snapshot_header_sha256=old.sha(RUN/'batch_header.json'),
     continuation_header_sha256=old.sha(control_path),request_path=where['request'].relative_to(RUN).as_posix(),
     python_executable_sha256=old.read(where['request'])['python_executable_sha256'])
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
    declared_execution_python_sha256=NEW_PYTHON_PIN,observed_execution_python_sha256_at_start=observed_python_at_start,
    observed_execution_python_sha256_at_close=old.sha(sys._base_executable),numeric_environment_equivalence_verified=False,
    supervisor_model_or_weight_loads=0,validation_execution_authorized=False)
   old.write(session/'session_report.json',report);print(json.dumps(dict(status='continuation_finished',**report)),flush=True)
  finally:
   if lock.is_file() and lock.read_bytes()==old.canonical(lease)+b'\n':lock.unlink()

if __name__=='__main__':main()
