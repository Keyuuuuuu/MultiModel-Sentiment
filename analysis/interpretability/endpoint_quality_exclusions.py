"""Extract accepted quality-exclusion JSON only, without replaying any reader."""
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

ROOT=Path(__file__).resolve().parents[2]
SNAPSHOT=ROOT/'artifacts/interpretability/COHORT_TRAIN_PROGRESS_001_20261105/snapshot_R3'
SNAPSHOT_PIN='1740675f158101d1f2272226cebd65583e8ba4000e5f59fbe6024916364ac513'
BATCH=ROOT/'artifacts/interpretability/ENDPOINT_COHORT_TRAIN_EXECUTION_001_20261105'
READER_PIN='73d63317d820b748a9118e1530b53c460bee01e5e648ed013cdc8312d236290a'

def _require(value,message):
 if not value:raise ValueError(message)
def _canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
def _sha(raw):return hashlib.sha256(raw).hexdigest()
def _relative(name):
 _require(isinstance(name,str) and name and '\\' not in name and ':' not in name,'Closed metadata member required')
 rel=PurePosixPath(name);_require(not rel.is_absolute() and '..' not in rel.parts,'Closed metadata member required');return name
def _bytes(path):
 path=Path(path);_require(path.is_file() and not path.is_symlink() and path.stat().st_size<=4*1024*1024,'Bounded regular metadata required')
 return path.read_bytes()
def _json(raw):
 def pairs(items):
  result={}
  for key,value in items:
   _require(key not in result,'Duplicate metadata field');result[key]=value
  return result
 value=json.loads(raw,object_pairs_hook=pairs);_canonical(value);return value
def _manifest(directory,pin):
 raw=_bytes(directory/'manifest.json');_require(_sha(raw)==pin,'Accepted external manifest pin differs')
 value=_json(raw);_require(isinstance(value.get('files'),dict),'Accepted manifest member map required');return value,raw
def _member(directory,manifest,name):
 _relative(name);item=manifest['files'][name];raw=_bytes(directory/name)
 _require(type(item['bytes']) is int and len(raw)==item['bytes'] and _sha(raw)==item['sha256'],'Consumed original JSON bytes differ')
 return _json(raw),raw

def extract_assessment_diagnostics(numerical):
 """Only .00003/.00001 assessments and their stability can reject a case."""
 _require(numerical.get('diagnostic_step_affects_acceptance') is False,'Diagnostic step must not affect admission')
 pairs=numerical['pairs'];assessment=[];diagnostic=[]
 for pair in pairs:
  h=pair['h_decimal'];role=pair['role']
  _require(type(pair['direction_index']) is int and pair['direction_index'] in [0,1],'Fixed two directions required')
  if role=='diagnostic_only':_require(h=='0.0001','Only frozen .0001 diagnostic point permitted');diagnostic.append(pair)
  else:_require(role=='assessment' and h in ['0.00003','0.00001'],'Only frozen two assessment scales permitted');assessment.append(pair)
 _require(len(diagnostic)==2 and len(assessment)==4 and
  {(p['direction_index'],p['h_decimal']) for p in assessment}=={(d,h) for d in [0,1] for h in ['0.00003','0.00001']},
  'Exactly four assessment pairs required')
 directions=numerical['directions']
 _require(len(directions)==2 and {d['direction_index'] for d in directions}=={0,1}
  and all(d['last_two_h']==['0.00003','0.00001'] for d in directions),'Exact assessment stability directions required')
 failures=[]
 for p in assessment:
  _require(all(type(p[k]) in (int,float) and math.isfinite(p[k]) for k in
   ['effective_gradient_dot','finite_difference_FP64','absolute_error','absolute_error_limit']), 'Finite saved assessment values required')
  if p['numerical_agreement'] is False:failures.append(dict(kind='assessment_agreement',direction_index=p['direction_index'],h_decimal=p['h_decimal'],
   observed=p['absolute_error'],limit=p['absolute_error_limit']))
  if p['resolved_above_declared_floor'] is False:failures.append(dict(kind='assessment_resolution',direction_index=p['direction_index'],h_decimal=p['h_decimal'],
   effective_gradient_dot=p['effective_gradient_dot'],finite_difference_FP64=p['finite_difference_FP64'],required_resolved=True))
 for d in directions:
  if d['stable'] is False:failures.append(dict(kind='assessment_scale_stability',direction_index=d['direction_index'],
   h_decimal='.00003_vs_.00001',observed=d['FD_difference'],limit=d['stability_limit']))
 return dict(assessment_pairs=assessment,directions=directions,failures=failures,
  diagnostic_pairs_recorded=len(diagnostic),diagnostic_failures_are_exclusion_reasons=False)

def extract_quality_exclusions(directory):
 directory=Path(directory);_require(not directory.exists(),'New independent exclusion output required')
 snapshot_manifest,snapshot_raw=_manifest(SNAPSHOT,SNAPSHOT_PIN)
 summary,summary_raw=_member(SNAPSHOT,snapshot_manifest,'summary.json')
 events_raw=_bytes(SNAPSHOT/'events_snapshot.jsonl');event_item=snapshot_manifest['files']['events_snapshot.jsonl']
 _require(len(events_raw)==event_item['bytes'] and _sha(events_raw)==event_item['sha256']==summary['outer']['event_snapshot_sha256'],
  'Frozen accepted event bytes differ')
 events=[];previous=None
 for index,line in enumerate(events_raw.splitlines(),1):
  event=_json(line);pin=event.pop('event_sha256');_require(event['event_id']==index and event['previous_event_sha256']==previous
   and _sha(_canonical(event))==pin,'Frozen event chain differs');event['event_sha256']=pin;events.append(event);previous=pin
 roster=[r for r in summary['statistics']['case_rows'] if r['status']=='excluded_quality_gate']
 _require(len(roster)==3,'This accepted frozen prefix must have exactly three quality exclusions')
 by_event={r['source_event_sha256']:r for r in summary['outer']['registered_verdict_snapshots']}
 copies={'source_snapshot/snapshot_manifest.json':snapshot_raw,'source_snapshot/summary.json':summary_raw,
  'source_snapshot/events_snapshot.jsonl':events_raw};rows=[];assessment_rows=[];source_links=[]
 for row in roster:
  selected=[e for e in events if e['kind']=='case_registered' and e['case_id']==row['case_id']]
  _require(len(selected)==1,'Exactly one accepted registration per excluded case required');event=selected[0]
  _require(event['registered_verdict']['reader_source_sha256']==READER_PIN and event['status']=='excluded_quality_gate','Accepted strict reader exclusion required')
  record=by_event[event['event_sha256']];verdict,verdict_raw=_member(SNAPSHOT,snapshot_manifest,record['path'])
  _require(_sha(verdict_raw)==record['sha256']==event['verdict_sha256'],'Accepted verdict byte link differs')
  case=BATCH/_relative(event['case_path']);manifest,manifest_raw=_manifest(case,event['case_manifest_sha256'])
  case_report,case_raw=_member(case,manifest,'case_report.json')
  quality,quality_raw=_member(case,manifest,'quality/report.json')
  quality_manifest,quality_manifest_raw=_member(case,manifest,'quality/manifest.json')
  _require(_sha(quality_manifest_raw)==case_report['quality_manifest_sha256'] and
   quality_manifest['files']['report.json']['sha256']==_sha(quality_raw),'Nested accepted quality-report manifest differs')
  _require(all(v['case_id']==row['case_id'] and v['target_class']==row['target_class'] for v in [verdict,case_report,quality]),'Case/true-class metadata differs')
  _require(verdict['status']=='passed' and verdict['endpoint_status']==case_report['endpoint_status']=='excluded_quality_gate'
   and verdict['actual_model_forwards']==case_report['actual_model_forwards']==14
   and verdict['actual_input_backward_calls']==case_report['actual_input_backward_calls']==1
   and verdict['controls_executed'] is case_report['controls_executed'] is False
   and verdict['effects'] is case_report['effects'] is None,'Actual exclusion call/effect declaration differs')
  numerical=quality['numerical_results'];_require(_canonical(numerical)==_canonical(case_report['local_quality'])
   and numerical['numerically_supported_under_policy'] is False,'Accepted case/quality numerical record differs')
  details=extract_assessment_diagnostics(numerical);_require(details['failures'],'Quality exclusion must have assessment/stability reasons')
  flags={k:v for k,v in quality.items() if k.endswith('_authenticated') or k in ['ranking_eligible','full_gradient_certificate','explanation_faithfulness_verified']}
  item=dict(case_id=row['case_id'],sample_id=case_report['sample_id'],target_class=row['target_class'],target_index=case_report['target_index'],
   speaker=row['speaker'],session=row['session'],partition='train',status='excluded_quality_gate',
   actual_model_forwards=14,actual_input_backward_calls=1,controls_executed=False,effects=None,
   admission_status=numerical['admission_status'],numerical_status=numerical['status'],
   all_assessment_pairs_resolved=numerical['all_last_two_pairs_resolved'],original_quality_source_flags=flags,
   **details)
  rows.append(item)
  for p in details['assessment_pairs']:
   d=next(d for d in details['directions'] if d['direction_index']==p['direction_index'])
   assessment_rows.append(dict(case_id=row['case_id'],target_class=row['target_class'],speaker=row['speaker'],
    actual_model_forwards=14,actual_input_backward_calls=1,controls_executed=False,
    direction_index=p['direction_index'],h_decimal=p['h_decimal'],role='assessment',
    effective_gradient_dot=p['effective_gradient_dot'],finite_difference_FP64=p['finite_difference_FP64'],
    absolute_error=p['absolute_error'],absolute_error_limit=p['absolute_error_limit'],agreement=p['numerical_agreement'],
    resolved=p['resolved_above_declared_floor'],FD_step_difference=d['FD_difference'],stability_limit=d['stability_limit'],stable=d['stable']))
  prefix='source_snapshot/'+case_report['sample_id']+'/'
  for name,raw in [('accepted_verdict.json',verdict_raw),('published_manifest.json',manifest_raw),('case_report.json',case_raw),
   ('quality_report.json',quality_raw),('quality_manifest.json',quality_manifest_raw)]:copies[prefix+name]=raw
  source_links.append(dict(case_id=row['case_id'],case_manifest_sha256=event['case_manifest_sha256'],event_sha256=event['event_sha256'],
   accepted_verdict_sha256=event['verdict_sha256'],case_report_sha256=_sha(case_raw),quality_report_sha256=_sha(quality_raw),
   quality_manifest_sha256=_sha(quality_manifest_raw),published_case_path=event['case_path']))
 directory.mkdir(parents=True)
 for name,raw in copies.items():
  p=directory/name;p.parent.mkdir(parents=True,exist_ok=True)
  with p.open('xb') as f:f.write(raw)
  _require(p.read_bytes()==raw,'Copied consumed metadata bytes differ')
 result=dict(schema_version=1,status='three_source_linked_quality_exclusions_extracted',snapshot_manifest_sha256=SNAPSHOT_PIN,
  snapshot_events_sha256=_sha(events_raw),source_links=source_links,cases=rows,
  all_excluded_effects_null=True,diagnostic_h_0p0001_used_as_exclusion_reason=False,
  source_flags_preserved=True,model_or_actual_reader_or_NPZ_media_weight_reads=0,
  scientific_scope='two_fixed_local_directions_two_assessment_scales_only_not_global_gradient_failure_or_causal_mechanism',
  source_sha256=_sha(Path(__file__).read_bytes()))
 def dump(name,value):
  with (directory/name).open('x',encoding='utf-8') as f:f.write(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
 dump('exclusions.json',result)
 with (directory/'assessment_pairs.csv').open('x',encoding='utf-8',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(assessment_rows[0]));writer.writeheader();writer.writerows(assessment_rows)
 text='# 三条局部数值质量排除\n\n来源为已接受snapshot_R3；每例实际14次前向/1次输入反向，controls=False，所有干预效果null。只提取小JSON，未重跑模型、原数组或actualreader。\n\n'
 text+='| 样本／真类 | 说话人 | assessment不一致 | 尺度不稳定 | 分辨门槛 |\n|---|---|---:|---:|---|\n'
 for r in rows:
  text+=f"| {r['sample_id']} / {r['target_class']} | {r['speaker']} | {sum(f['kind']=='assessment_agreement' for f in r['failures'])} | {sum(f['kind']=='assessment_scale_stability' for f in r['failures'])} | {'均通过' if r['all_assessment_pairs_resolved'] else '未全通过'} |\n"
 text+='\n实际未通过的数值（方向从0编号；CSV保留全部12个assessment）：\n\n'
 for r in rows:
  for failure in r['failures']:
   if 'observed' in failure:text+=f"- {r['sample_id']}，direction{failure['direction_index']}，h={failure['h_decimal']}，{failure['kind']}：{failure['observed']:.12g} > {failure['limit']:.12g}。\n"
 text+='\n1e-4只作诊断，未参与排除理由。原quality报告的provided/authenticated等False旗标原样保留；接受的独立reader来源另行链接。上述失败仅限预声明两方向/两评估尺度，不能推为整梯度全局错误、解释普遍无效或任何机制因果；不补零、不替换样本、不改变原门槛。\n'
 (directory/'README.md').write_text(text,encoding='utf-8')
 files={p.relative_to(directory).as_posix():dict(bytes=p.stat().st_size,sha256=_sha(p.read_bytes())) for p in sorted(directory.rglob('*')) if p.is_file()}
 dump('manifest.json',dict(schema_version=1,files=files))
 for name,item in files.items():
  raw=_bytes(directory/name);_require(len(raw)==item['bytes'] and _sha(raw)==item['sha256'],'Extracted bundle readback differs')
 return dict(directory=str(directory),manifest_sha256=_sha((directory/'manifest.json').read_bytes()),cases=len(rows),assessment_pairs=len(assessment_rows),files=len(files))

if __name__=='__main__':
 print(json.dumps(extract_quality_exclusions(ROOT/'artifacts/interpretability/QUALITY_EXCLUSIONS_001_20261105')))
