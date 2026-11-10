"""Freeze and recheck a strict train-metadata gate before any val model call.

The accepted train-reader registrations are the trust boundary. This module
never re-runs a model/reader, opens case arrays or promotes arithmetic flags.
"""
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath

ROOT=Path(__file__).resolve().parents[2]
HEADER_PIN='995a915a9407c39f409994695b4efa2aa830e8c5e77f5dbfe1e066bf8081ded4'
SUMMARY_PIN='d6478669cf8bf012142e81b770ffddaaa3dff99141756c7442a9e4132fe31839'
PLAN_PIN='e38a2ee38d109836d4e42e46ba4025c4bf25ca9496a8c191e5d70e6e09be64ec'
PLAN=ROOT/'artifacts/interpretability/ENDPOINT_COHORT_BATCH_PLAN_001_20261105/registration_R2'
QUEUE=ROOT/'artifacts/interpretability/ENDPOINT_COHORT_PROTOCOL_001_20261105/source_bound_queue_R1.json'
QUEUE_PIN='265b00fc32a3f3b31c3fa84cbb5737f75d9c0115c01ce27152419f23f8bfd303'
COHORT_PIN='833fc039f97449501f04fb7c379286a502b936651ff1128b54d0604c51fc173d'
SOURCE_PINS={
 'analysis/interpretability/endpoint_cohort_batch_summary_v2.py':SUMMARY_PIN,
 'analysis/interpretability/endpoint_cohort_statistics.py':'8fbf646a16d02804dec4d87d9721376d262ff124772eaee763da80edf9d43d36',
 'analysis/interpretability/pilot_statistics.py':'7d8aa0886b9cdc1fbc48f4a6771cc5a0250e6da3ccec7fbf638add6238e051c6',
 'analysis/interpretability/endpoint_cohort_batch_plan.py':'e3ef071e146fe47d7b4e9aa89d46d1680bb8a8a2b95833ec0f4687d58d41d9ff'}

def _require(value,message):
 if not value:raise ValueError(message)
def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')
def _read(path):
 p=Path(path);_require(p.is_file() and not p.is_symlink() and p.stat().st_size<=4*1024*1024,'Bounded regular val-gate metadata required')
 def pairs(items):
  result={}
  for key,value in items:
   _require(key not in result,'Duplicate val-gate metadata field');result[key]=value
  return result
 result=json.loads(p.read_text('utf-8'),object_pairs_hook=pairs);_canonical(result);return result
def _write(path,value):
 with Path(path).open('x',encoding='utf-8') as f:f.write(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def _relative(name):
 _require(isinstance(name,str) and name and '\\' not in name and ':' not in name,'Closed val-gate member path required')
 p=PurePosixPath(name);_require(not p.is_absolute() and '..' not in p.parts and str(p)==name,'Closed val-gate member path required')
 return name
def _inventory(directory,pin):
 directory=Path(directory);_require(directory.is_dir() and not directory.is_symlink() and _sha(directory/'manifest.json')==pin,'External val-gate/summary manifest pin differs')
 files=_read(directory/'manifest.json')['files'];_require(isinstance(files,dict) and 1<=len(files)<=256,'Finite val-gate inventory required')
 actual=set();total=0
 for p in directory.rglob('*'):
  _require(not p.is_symlink(),'Linked val-gate evidence refused')
  if p.is_file():actual.add(p.relative_to(directory).as_posix())
 _require(actual==set(files)|{'manifest.json'},'Closed val-gate/summary inventory differs')
 for name,item in files.items():
  _relative(name);p=directory/name
  _require(p.resolve().is_relative_to(directory.resolve()) and set(item)=={'bytes','sha256'}
   and type(item['bytes']) is int and 0<=item['bytes']<=4*1024*1024 and p.stat().st_size==item['bytes']
   and _sha(p)==item['sha256'],'Val-gate/summary bytes differ')
  total+=item['bytes']
 _require(total<=64*1024*1024,'Finite val-gate metadata budget exceeded');return files

def _sources():
 for name,pin in SOURCE_PINS.items():_require(_sha(ROOT/name)==pin,'Pinned train gate arithmetic/consumer source differs: '+name)

def describe_frozen_train_attainability(roster,outcomes):
 """Optimistic finite-roster bounds, not authentication or a model proof."""
 _require(isinstance(roster,list) and len(roster)==24 and len({r['case_id'] for r in roster})==24
  and all(r['partition']=='train' for r in roster),'Original24 unique train roster required')
 speakers=sorted({r['speaker'] for r in roster});classes=['ang','hap','neu','sad']
 _require(len(speakers)==6 and all(len([r for r in roster if r['speaker']==s])==4
  and {r['fixed_target_class'] for r in roster if r['speaker']==s}==set(classes) for s in speakers),
  'Four original true classes per frozen train speaker required')
 ids={r['case_id'] for r in roster};known={r['case_id']:r['status'] for r in outcomes}
 _require(len(known)==len(outcomes) and set(known)<=ids and all(status in
  {'complete','excluded_quality_gate','excluded_no_positive_support','excluded_insufficient_complete_blocks',
   'execution_failure','reference_drift','identity_clone_drift','media_binding_failure','parent_protocol_or_source_drift'}
  for status in known.values()),'Unique original accepted terminal train outcomes required')
 def bound(rows,minimum):
  complete=[r['case_id'] for r in rows if known.get(r['case_id'])=='complete']
  terminal_noncomplete=[r['case_id'] for r in rows if r['case_id'] in known and known[r['case_id']]!='complete']
  unprocessed=[r['case_id'] for r in rows if r['case_id'] not in known]
  maximum=len(complete)+len(unprocessed)
  return dict(required_complete=minimum,complete_count=len(complete),terminal_noncomplete_count=len(terminal_noncomplete),
   not_yet_registered_count=len(unprocessed),optimistic_maximum_complete=maximum,
   impossible_under_frozen_roster=maximum<minimum,complete_case_ids=complete,
   terminal_noncomplete_case_ids=terminal_noncomplete,not_yet_registered_case_ids=unprocessed)
 by_speaker={s:bound([r for r in roster if r['speaker']==s],3) for s in speakers}
 by_class={c:bound([r for r in roster if r['fixed_target_class']==c],4) for c in classes}
 total=bound(roster,20)
 return dict(total=total,per_speaker=by_speaker,per_target_class=by_class,
  gate_is_unattainable=total['impossible_under_frozen_roster'] or any(v['impossible_under_frozen_roster'] for v in list(by_speaker.values())+list(by_class.values())),
  optimistic_pending_assumption='every_not_yet_registered_case_may_still_complete',
  terminal_cases_replaced_or_retried=False,provided_outcome_authenticity=False,
  scope='finite_frozen_roster_count_bound_not_network_or_attribution_formal_proof')

def _train_snapshot(directory,pin):
 _sources();files=_inventory(directory,pin);directory=Path(directory)
 from . import endpoint_cohort_batch_summary_v2 as summary
 from .endpoint_cohort_batch_plan import verify_endpoint_cohort_batch_plan,endpoint_cohort_coverage_gate
 report=_read(directory/'summary.json')
 _require(report.get('source_sha256')==SUMMARY_PIN and report.get('validation_execution_authorized') is False
  and report.get('ranking_IG_faithfulness_or_AV_certificate') is False,'Accepted strict train summary consumer/scope differs')
 raw_header=(directory/'batch_header_snapshot.json').read_bytes();header=json.loads(raw_header)
 _require(hashlib.sha256(raw_header).hexdigest()==HEADER_PIN==report['outer']['batch_header_sha256'],'Original trained-parent/header pin differs')
 binding=header['common']['binding']
 _require(binding['run_id']=='IEMO4_A000_b0dda52caf23_f0_s2026'
  and binding['checkpoint_sha256']=='6ccbcdbab94da1ffc51623805c6e5e7638a35774fdfcc4a546dbf348d6ddcd07'
  and binding['fold']==0 and binding['seed']==2026 and binding['classes']==['ang','hap','neu','sad'],
  'Fixed original trained parent/class/fold differs')
 _require(header['model_source_sha256'][summary.PRODUCER]==summary.PRODUCER_PIN
  and header['model_source_sha256'][summary.READER]==summary.READER_PIN
  and _sha(summary.COHORT)==COHORT_PIN and _sha(QUEUE)==QUEUE_PIN,'Original cohort/queue/strict train source differs')
 raw=(directory/'events_snapshot.jsonl').read_bytes();event_pin=hashlib.sha256(raw).hexdigest()
 events=summary.parse_endpoint_batch_events(raw,expected_sha256=report['outer']['event_snapshot_sha256'])
 _require(len(events)==report['outer']['event_count'] and event_pin==report['outer']['event_snapshot_sha256'],'Frozen train event prefix differs')
 records=report['outer']['registered_verdict_snapshots'];by_event={r['source_event_sha256']:r for r in records}
 _require(len(by_event)==len(records),'Duplicate registered train snapshot event')
 def load(event):
  record=by_event[event['event_sha256']];name=_relative(record['path']);p=directory/name
  _require(name in files and p.stat().st_size==record['bytes'] and _sha(p)==record['sha256']==event['verdict_sha256'],
   'Original accepted train-verdict snapshot differs')
  return _read(p),record['sha256']
 cases=_read(summary.COHORT)['cases'];engineering,engineering_binding=summary._engineering(summary.ENGINEERING_SUMMARY)
 collected=summary._collect(cases,engineering,engineering_binding,events,header,load)
 _require(len(records)==len([e for e in events if e['kind']=='case_registered']),'Every frozen registered verdict must be consumed exactly once')
 body=summary.statistics.summarize_endpoint_cohort(cases,collected['outcomes'],policy_path=summary.POLICY,
  legacy_policy_path=summary.LEGACY_POLICY,expected_policy_sha256=summary.METHOD_PIN)
 _require(_canonical(body)==_canonical(report['statistics']) and body['authenticity_verified'] is False,
  'Frozen train descriptive recomputation differs or arithmetic authenticity was promoted')
 plan=verify_endpoint_cohort_batch_plan(PLAN,expected_manifest_sha256=PLAN_PIN)['plan']
 registrations=[e['registered_verdict'] for e in events if e['kind']=='case_registered']
 gate=endpoint_cohort_coverage_gate(plan,registrations)
 attainability=describe_frozen_train_attainability(plan['training_roster'],collected['outcomes'])
 queue=_read(QUEUE);rows=queue['cases']
 val=sorted([r for r in rows if r['partition']=='val'],key=lambda r:r['selection_sha256'])
 _require(len(val)==8 and {r['speaker'] for r in val}=={'Ses02F','Ses02M'}
  and {r['fixed_target_class'] for r in val}=={'ang','hap','neu','sad'}
  and len({r['case_id'] for r in val})==8,'Original eight val rows/targets differ')
 proof=dict(schema_version=1,train_summary_manifest_sha256=pin,train_header_sha256=HEADER_PIN,
  train_events_sha256=event_pin,train_summary_source_sha256=SUMMARY_PIN,strict_train_reader_source_sha256=summary.READER_PIN,
  original_cohort_json_sha256=COHORT_PIN,original_queue_sha256=QUEUE_PIN,original_batch_plan_manifest_sha256=PLAN_PIN,
  parent_checkpoint_sha256=binding['checkpoint_sha256'],parent_run_id=binding['run_id'],
  gate_result=gate,attainability=attainability,validation_execution_admitted=gate['coverage_gate_passed'] is True,
  provided_arithmetic_authenticity_promoted=False,model_or_case_array_media_weight_reads=False,
  val_case_ids=[r['case_id'] for r in val])
 return dict(proof=proof,gate_result=gate,val_queue_rows=val,validation_execution_admitted=proof['validation_execution_admitted'])

def freeze_endpoint_cohort_val_gate(train_summary_directory,directory,*,expected_train_summary_manifest_sha256):
 """Freeze an actual train metadata prefix; a failed gate stays failed."""
 train_summary_directory=Path(train_summary_directory);directory=Path(directory)
 _require(not directory.exists(),'New independent val-gate directory required')
 result=_train_snapshot(train_summary_directory,expected_train_summary_manifest_sha256)
 files=_inventory(train_summary_directory,expected_train_summary_manifest_sha256)
 directory.mkdir(parents=True)
 for name in list(files)+['manifest.json']:
  target=directory/'train_summary'/name;target.parent.mkdir(parents=True,exist_ok=True)
  raw=(train_summary_directory/name).read_bytes()
  with target.open('xb') as f:f.write(raw)
  _require(target.read_bytes()==raw,'Val-gate train snapshot copy differs')
 _write(directory/'gate_report.json',result['proof'])
 inventory={p.relative_to(directory).as_posix():dict(bytes=p.stat().st_size,sha256=_sha(p)) for p in sorted(directory.rglob('*')) if p.is_file()}
 _write(directory/'manifest.json',dict(schema_version=1,files=inventory))
 return verify_endpoint_cohort_val_gate(directory,expected_manifest_sha256=_sha(directory/'manifest.json'))

def verify_endpoint_cohort_val_gate(directory,*,expected_manifest_sha256):
 """Recheck strict accepted train sources and the unchanged original gate."""
 directory=Path(directory);_inventory(directory,expected_manifest_sha256)
 saved=_read(directory/'gate_report.json')
 result=_train_snapshot(directory/'train_summary',saved['train_summary_manifest_sha256'])
 _require(_canonical(saved)==_canonical(result['proof']),'Frozen val-gate proof differs from accepted train metadata')
 return dict(**result,manifest_sha256=expected_manifest_sha256,gate_source_sha256=_sha(__file__))

def require_admitted_endpoint_val_gate(directory,*,expected_manifest_sha256,sample_id,target_index,target_class):
 result=verify_endpoint_cohort_val_gate(directory,expected_manifest_sha256=expected_manifest_sha256)
 _require(result['validation_execution_admitted'] is True,'Frozen original train coverage gate has not admitted val execution')
 matches=[r for r in result['val_queue_rows'] if r['sample_id']==sample_id]
 _require(len(matches)==1 and type(target_index) is int and target_index==matches[0]['fixed_target_index']
  and target_class==matches[0]['fixed_target_class'],'Original frozen val true-class target required')
 return result
