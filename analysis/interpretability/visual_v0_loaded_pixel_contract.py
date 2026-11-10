"""Pure plan/producer-receipt contracts for a same-loaded fixed-logit pixel probe.

A single-reference pipeline plan is bound ONLY for zero-call file preflight.
Only this NEW profile declares 1 mmap load/1 meta branch/2 scores/1 input B.
No metadata check authenticates training, derivatives, numerical quality or OS.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path

from .visual_v0_pipeline_contract import ANALYSIS, canonical_pipeline_json, validate_visual_v0_pipeline_plan, pipeline_plan_sha256
from .visual_v0_parent_contract import _portable_path
from .visual_v0_loaded_parent_contract import SOURCE_NAMES as OLD_SOURCES, _checkpoint, _guard
from .visual_v0_control_comparison_contract import GUARD_NAMES

WORK_PACKAGE='VISUAL-V0-SAME-LOADED-FIXED-CLASS-PIXEL-001'
PROFILE_ID='VISUAL_V0_SAME_LOADED_PIXEL_2F1B_CPU_V1'
SUCCESS_STATUS='producer_reports_same_loaded_fixed_logit_pixel_candidate_not_numeric_quality_or_parent_authenticated'
FAILURE_STATUS='failed_incomplete_same_loaded_pixel_candidate'
SOURCE_NAMES=tuple(OLD_SOURCES)+('analysis/interpretability/visual_v0_loaded_pixel_contract.py',
    'analysis/interpretability/visual_v0_loaded_pixel_execution.py','analysis/interpretability/visual_v0_pixel_probe.py',
    'analysis/interpretability/visual_v0_pixel_contract.py')
LIMITS=dict(cooperative_worker_seconds=90,maximum_worker_seconds=120,maximum_process_commit_bytes=2*1024**3,
    maximum_output_bytes=64*1024**2)
PLAN_FIELDS={'schema_version','work_package','plan_id','evidence_origin','sample','file_preflight_plan','target',
    'analysis','method','outputs','resource','scope'}
COUNTS=dict(loader_dispatch_attempts=1,checkpoint_loads=1,meta_constructions=1,pixel_probe_dispatch_attempts=1,
    forward_attempts=2,forward_attempts_known_lower_bound=2,input_backward_calls=1,
    input_backward_calls_known_lower_bound=1,completed_probe_count=1)
BINDINGS=('plan_file_sha256','plan_semantic_sha256','file_preflight_plan_file_sha256','file_preflight_plan_semantic_sha256',
    'preflight_manifest_sha256','preflight_report_sha256','materializer_report_sha256','parent_spec_file_sha256','parent_spec_semantic_sha256')
BASE_FIELDS={'schema_version','work_package','status','probe_id','sample','target','analysis','method','checkpoint',
    'loaded_guard','before_call_guard','after_call_guard','outer_global_guard','probe_record','reported_counts','source_sha256','scope'}|set(BINDINGS)
SUCCESS_FIELDS=BASE_FIELDS|{'elapsed_seconds','max_seconds'}
FAILURE_FIELDS=BASE_FIELDS|{'phase','error_type','error','error_summary_truncated','unknown_counts_present','partial_outputs_preserved','same_request_automatic_retry_allowed'}
RECORD_FIELDS={'probe_id','manifest_sha256','probe_sha256','source_sha256','state_before_sha256','state_after_sha256',
    'buffers_before_sha256','buffers_after_sha256','input_records_sha256','exact_forward_gate_accepted'}


def require(ok,message):
    if not ok:raise ValueError(message)


def canonical_loaded_pixel_json(value):return canonical_pipeline_json(value)
def _hex(value):return type(value) is str and len(value)==64 and all(c in '0123456789abcdef' for c in value)
def _identifier(value):return _portable_path(value) and '/' not in value
def _same(a,b,message):require(canonical_loaded_pixel_json(a)==canonical_loaded_pixel_json(b),message)


def method():
    return dict(input_kind='raw_frames',target_quantity='initial_label_logit',candidate='signed_gradient_times_normalized_input',
        ordinary_differentiable_gate='exact_logits_probabilities_bytes_and_argmax_before_input_backward',
        maximum_ordinary_scores=1,maximum_differentiable_scores=1,maximum_input_derivatives=1,
        bypass_only_frozen_encode_frames_no_grad=True,named_layer_capture_promised=False,
        finite_difference_or_IG_or_ranking_quality_assessed=False)


def scope_flags():
    return dict(plan_or_receipt_consistency_only=True,file_preflight_is_zero_calls_not_pixel_authorization=True,
        same_loaded_model_and_guard_chain_are_producer_declarations=True,all_buffer_guard_includes_nonpersistent_positions197=True,
        named_layer_activations_captured=False,FD_or_IG_or_full_gradient_quality_verified=False,
        gradient_is_model_derivative_independently_verified=False,trained_parent_bound=False,
        actual_parent_classes_authenticated=False,original_media_or_prepared_RGB_authenticated=False,
        real_visual_numeric_admission=False,source_ROI_identity_verified=False,physical_or_global_AV_verified=False,
        resource_admitted=False,OS_scope_independently_authenticated=False,execution_authorized=False,
        historical_BF16_probabilities_reproduced=False,old_V1_failures_reassessed=False)


def resource(limits):
    require(type(limits) is dict,'Explicit finite limits required')
    _same(limits,LIMITS,'This independent 2F1B attempt has fixed90/120,2GiB,64MiB limits')
    return dict(profile_id=PROFILE_ID,maximum_checkpoint_loads=1,maximum_meta_branch_constructions=1,
        maximum_model_forwards=2,maximum_input_backward_calls=1,maximum_torch_threads=1,maximum_torch_interop_threads=1,**LIMITS)


def build_loaded_pixel_plan(*,plan_id,evidence_origin,sample_id,partition,label_index,file_preflight_plan,probe_id,resource_limits):
    require(_identifier(plan_id) and _identifier(sample_id) and _identifier(probe_id),'Bounded explicit new plan/sample/probe IDs required')
    require(evidence_origin in ('synthetic_fixture','provided_evidence_unverified') and partition in ('train','val')
        and type(label_index) is int and 0<=label_index<4,'Fixed initial four-class train/val label required')
    require(type(file_preflight_plan) is dict and set(file_preflight_plan)=={'path','bytes','sha256'}
        and _portable_path(file_preflight_plan['path']) and type(file_preflight_plan['bytes']) is int
        and 0<file_preflight_plan['bytes']<=128*1024 and _hex(file_preflight_plan['sha256']),
        'External raw file binding for a separate zero-call preflight plan required')
    return dict(schema_version=1,work_package=WORK_PACKAGE,plan_id=plan_id,evidence_origin=evidence_origin,
        sample=dict(sample_id=sample_id,partition=partition,label_index=label_index),
        file_preflight_plan=dict(file_preflight_plan,usage='file_preflight_only_zero_calls'),
        target=dict(index=label_index,name=['ang','hap','neu','sad'][label_index],selector='initial_input_label_not_variant_argmax'),
        analysis=dict(ANALYSIS),method=method(),outputs=dict(probe_id=probe_id),resource=resource(resource_limits),scope=scope_flags())


def validate_loaded_pixel_plan(value):
    require(type(value) is dict and set(value)==PLAN_FIELDS,'Exact new pixel plan fields required')
    sample=value['sample'];require(type(sample) is dict and set(sample)=={'sample_id','partition','label_index'},'Exact sample fields required')
    f=value['file_preflight_plan'];require(type(f) is dict and set(f)=={'path','bytes','sha256','usage'}
        and f['usage']=='file_preflight_only_zero_calls','Old single-reference plan may only be used for zero-call file evidence')
    require(type(value['outputs']) is dict and set(value['outputs'])=={'probe_id'},'Only a new pixel probe output is declared')
    expected=build_loaded_pixel_plan(plan_id=value['plan_id'],evidence_origin=value['evidence_origin'],**sample,
        file_preflight_plan={k:f[k] for k in ('path','bytes','sha256')},probe_id=value['outputs']['probe_id'],
        resource_limits={k:value['resource'][k] for k in LIMITS})
    _same(value,expected,'Pixel plan fixed counts, target, method or false qualifications changed')
    return json.loads(canonical_loaded_pixel_json(expected))


def loaded_pixel_plan_sha256(plan):return hashlib.sha256(canonical_loaded_pixel_json(validate_loaded_pixel_plan(plan))).hexdigest()


def join_file_preflight_plan(pixel_plan,file_plan):
    p=validate_loaded_pixel_plan(pixel_plan);f=validate_visual_v0_pipeline_plan(file_plan)
    require(f['mode']=='single_reference' and f['bindings']['control_plan'] is None,'Only single-reference file evidence is accepted, never execute it')
    _same(f['sample'],p['sample'],'Preflight and pixel fixed sample/label differ')
    require(f['evidence_origin']==p['evidence_origin'],'Unverified origin mapping differs')
    _same(f['analysis'],p['analysis'],'Analysis precision/eager view differs')
    raw=canonical_pipeline_json(f)+b'\n';fixed=p['file_preflight_plan']
    require(fixed['bytes']==len(raw) and fixed['sha256']==hashlib.sha256(raw).hexdigest(),'External preflight file pin differs')
    return f


def load_loaded_pixel_plan(path,*,expected_sha256):
    require(_hex(expected_sha256),'External new pixel plan file SHA required');path=Path(path).absolute()
    def identity(s):return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns
    require(path.is_file() and not path.is_symlink() and not any(p.is_symlink() or bool(getattr(p,'is_junction',lambda:False)()) for p in path.parents)
        and 0<path.stat().st_size<=128*1024,'Bounded regular unlinked pixel plan required')
    before=identity(path.stat())
    with path.open('rb') as stream:
        opened=identity(os.fstat(stream.fileno()));require(opened[:4]==before[:4],'Plan changed before open')
        raw=stream.read(128*1024+1);require(identity(os.fstat(stream.fileno()))==opened,'Plan stream changed')
    require(identity(path.stat())==before and hashlib.sha256(raw).hexdigest()==expected_sha256,'External plan bytes/identity differ')
    def pairs(rows):
        out={}
        for k,v in rows:require(k not in out,'Duplicate pixel plan keys refused');out[k]=v
        return out
    def bad(_):raise ValueError('Nonfinite plan refused')
    value=validate_loaded_pixel_plan(json.loads(raw,object_pairs_hook=pairs,parse_constant=bad))
    require(raw==canonical_loaded_pixel_json(value)+b'\n','Canonical pixel plan with exactly one LF required')
    return value


def _counts(value,success):
    require(type(value) is dict and set(value)==set(COUNTS),'Exact nullable pixel execution counts required')
    maxima=dict(COUNTS)
    for k,v in value.items():
        nullable=k in ('checkpoint_loads','meta_constructions','forward_attempts','input_backward_calls')
        require((nullable and v is None) or (type(v) is int and 0<=v<=maxima[k]),'Counts are exact bounded integers or explicit unknown')
    if success:_same(value,COUNTS,'Successful pixel candidate must report exactly1load1meta2F1B')
    require(value['forward_attempts'] is None or value['forward_attempts_known_lower_bound']<=value['forward_attempts'],'Forward lower bound exceeds known count')
    require(value['input_backward_calls'] is None or value['input_backward_calls_known_lower_bound']<=value['input_backward_calls'],'Backward lower bound exceeds known count')
    if value['loader_dispatch_attempts']==0:require(value['checkpoint_loads']==value['meta_constructions']==0,'No loader dispatch cannot report unknown or native work')
    if value['pixel_probe_dispatch_attempts']==0:
        require(value['forward_attempts']==value['forward_attempts_known_lower_bound']==value['input_backward_calls']==value['input_backward_calls_known_lower_bound']==value['completed_probe_count']==0,
            'No probe dispatch must preserve exact zero F/B')


def _validate_receipt(value,plan,success):
    p=validate_loaded_pixel_plan(plan)
    require(type(value) is dict and set(value)==(SUCCESS_FIELDS if success else FAILURE_FIELDS),'Exact pixel receipt fields required')
    require(type(value['schema_version']) is int and value['schema_version']==1 and value['work_package']==WORK_PACKAGE
        and value['status']==(SUCCESS_STATUS if success else FAILURE_STATUS),'Fixed pixel receipt identity/status required')
    for key,expected in [('probe_id',p['outputs']['probe_id']),('sample',p['sample']),('target',p['target']),('analysis',p['analysis']),('method',method()),('scope',scope_flags())]:
        _same(value[key],expected,'Pixel receipt frozen plan context differs: '+key)
    expected_file=hashlib.sha256(canonical_loaded_pixel_json(p)+b'\n').hexdigest()
    require(value['plan_file_sha256']==expected_file and value['plan_semantic_sha256']==loaded_pixel_plan_sha256(p)
        and value['file_preflight_plan_file_sha256']==p['file_preflight_plan']['sha256'],'Pixel raw/semantic or preflight external hash differs')
    for key in BINDINGS:
        require((not success and value[key] is None and key not in ('plan_file_sha256','plan_semantic_sha256','file_preflight_plan_file_sha256')) or _hex(value[key]),'Required binding hash missing or malformed')
    _counts(value['reported_counts'],success)
    _checkpoint(value['checkpoint'],success=success)
    for key in ('loaded_guard','before_call_guard','after_call_guard'):_guard(value[key],nullable=not success)
    globals=value['outer_global_guard']
    if success or globals is not None:
        require(type(globals) is dict and set(globals)=={'before','after'},'Exact outer guard snapshots required')
        for snapshot in globals.values():
            require((not success and snapshot is None) or (type(snapshot) is dict and set(snapshot)==set(GUARD_NAMES)
                and all(_hex(v) for v in snapshot.values())),'Ten complete global guard SHA fields required')
    record=value['probe_record']
    if success or record is not None:
        require(type(record) is dict and set(record)==RECORD_FIELDS and record['probe_id']==p['outputs']['probe_id']
            and all(_hex(record[k]) for k in RECORD_FIELDS-{'probe_id','input_records_sha256','exact_forward_gate_accepted'}),
            'Exact saved pixel probe binding/state record required')
        require(type(record['input_records_sha256']) is dict and set(record['input_records_sha256'])=={'frames','frame_mask','frame_times_s','labels'}
            and all(_hex(v) for v in record['input_records_sha256'].values()) and type(record['exact_forward_gate_accepted']) is bool,'Fixed original batch and gate declaration required')
    require(type(value['source_sha256']) is dict and set(value['source_sha256'])==set(SOURCE_NAMES)
        and all(_hex(v) for v in value['source_sha256'].values()),'Exact runtime project source closure required')
    if success:
        require(value['loaded_guard']==value['before_call_guard']==value['after_call_guard'],'Same loaded object/state/buffers must survive the probe')
        require(globals['before']==globals['after'],'Outer model/batch/flags/grads/hooks/RNG changed')
        expected=value['loaded_guard']
        require(globals['before']['state_sha256']==expected['state_sha256'] and globals['before']['buffers_sha256']==expected['buffers_sha256'],
            'Outer state/all-buffer guard differs from the loaded model')
        require(record['exact_forward_gate_accepted'] is True
            and record['source_sha256']==value['source_sha256']['analysis/interpretability/visual_v0_pixel_probe.py']
            and all(record[k]==expected['state_sha256'] for k in ('state_before_sha256','state_after_sha256'))
            and all(record[k]==expected['buffers_sha256'] for k in ('buffers_before_sha256','buffers_after_sha256')),
            'Pixel child gate/state/allbuffers do not bind the same loaded object')
        require(type(value['elapsed_seconds']) in (int,float) and math.isfinite(value['elapsed_seconds'])
            and type(value['max_seconds']) in (int,float) and math.isfinite(value['max_seconds'])
            and 0<=value['elapsed_seconds']<=value['max_seconds']<=LIMITS['cooperative_worker_seconds'],'Finite cooperative elapsed bound required')
    else:
        require(type(value['phase']) is str and value['phase'] and type(value['error_type']) is str and value['error_type']
            and type(value['error']) is str and len(value['error'])<=4096 and type(value['error_summary_truncated']) is bool and value['partial_outputs_preserved'] is True
            and value['same_request_automatic_retry_allowed'] is False,'Failed attempt must preserve evidence and forbid automatic retry')
        require(value['unknown_counts_present'] is any(v is None for v in value['reported_counts'].values()),'Failure unknown-count flag differs')
    return json.loads(canonical_loaded_pixel_json(value))


def build_loaded_pixel_receipt(*,plan,**fields):
    p=validate_loaded_pixel_plan(plan)
    value=dict(schema_version=1,work_package=WORK_PACKAGE,status=SUCCESS_STATUS,probe_id=p['outputs']['probe_id'],
        sample=p['sample'],target=p['target'],analysis=p['analysis'],method=method(),scope=scope_flags(),
        plan_semantic_sha256=loaded_pixel_plan_sha256(p),file_preflight_plan_file_sha256=p['file_preflight_plan']['sha256'],**fields)
    return _validate_receipt(value,p,True)


def validate_loaded_pixel_receipt(value,plan):return _validate_receipt(value,plan,True)


def build_loaded_pixel_failure(*,plan,phase,error_type,error,**fields):
    p=validate_loaded_pixel_plan(plan)
    require(type(error) is str,'Plain error summary required')
    value=dict(schema_version=1,work_package=WORK_PACKAGE,status=FAILURE_STATUS,probe_id=p['outputs']['probe_id'],sample=p['sample'],
        target=p['target'],analysis=p['analysis'],method=method(),scope=scope_flags(),plan_semantic_sha256=loaded_pixel_plan_sha256(p),
        file_preflight_plan_file_sha256=p['file_preflight_plan']['sha256'],phase=phase,error_type=error_type,error=error[:4096],error_summary_truncated=len(error)>4096,
        unknown_counts_present=any(v is None for v in fields['reported_counts'].values()),partial_outputs_preserved=True,
        same_request_automatic_retry_allowed=False,**fields)
    return _validate_receipt(value,p,False)


def validate_loaded_pixel_failure(value,plan):return _validate_receipt(value,plan,False)
