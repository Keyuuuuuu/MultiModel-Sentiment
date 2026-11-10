"""Read one sealed real endpoint case and export it without any model execution."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .trace_recorder import sha,canonical

PROTOCOL='iemocap_full4_audio_only_3train_1val_1test_v1'
CLASSES=['ang','hap','neu','sad']
ORDER=['original','identity','target_zero','low_zero','random_zero']
PRODUCER_KEY='artifacts/interpretability/REAL_ENDPOINT_CONTROLS_001_20261105/run_actual_endpoint_controls_R1.py'
PRODUCER_SHA='5cdb8109d5ceef946a2bc1f6e6f26638ee1f0c8103949c363b6a00ca021a4338'
MODEL_SHA='f8a30473570a67039c47f4a70978d2ba93106f02e135e8f38935d942d8cd0952'
CHECKPOINT_SHA='6ccbcdbab94da1ffc51623805c6e5e7638a35774fdfcc4a546dbf348d6ddcd07'
MAX_FILE=8*1024*1024

def _read(p):
    p=Path(p)
    if p.stat().st_size>MAX_FILE:raise ValueError('Bounded saved metadata required')
    def unique(items):
        result={}
        for k,v in items:
            if k in result:raise ValueError('Duplicate metadata field')
            result[k]=v
        return result
    return json.loads(p.read_text('utf-8'),object_pairs_hook=unique)

def _hex(value):return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)

def _inventory(directory,expected):
    directory=Path(directory)
    if not _hex(expected) or sha(directory/'manifest.json')!=expected:raise ValueError('Externally selected real case manifest differs')
    inventory=_read(directory/'manifest.json')['files']
    if not isinstance(inventory,dict) or not inventory:raise ValueError('Closed saved case inventory required')
    if {p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file()}!=set(inventory)|{'manifest.json'}:
        raise ValueError('Unlisted or missing real case evidence')
    root=directory.resolve();total=0
    for relative,item in inventory.items():
        rel=Path(relative);p=directory/rel
        if (rel.is_absolute() or '..' in rel.parts or not p.resolve().is_relative_to(root)
                or any(q.is_symlink() for q in [p]+list(p.parents) if q!=directory.parent)):
            raise ValueError('Linked or redirected real case evidence refused')
        size=p.stat().st_size;total+=size
        if size>MAX_FILE or total>64*1024*1024 or size!=item['bytes'] or sha(p)!=item['sha256']:
            raise ValueError('Saved real case bytes differ or exceed finite bound')
    return inventory

def _fixed_report(report):
    binding=report.get('parent_binding',{})
    if (report.get('schema_version')!=1 or report.get('work_package')!='IEMOCAP-ENDPOINT-CONTROLS-001'
            or report.get('status')!='actual_real_endpoint_controls_complete' or report.get('sample_id')!='Ses03F_impro01_F002'
            or report.get('partition')!='train' or type(report.get('fold')) is not int or report['fold']!=0
            or report.get('classes')!=CLASSES or type(report.get('fixed_target_index')) is not int or report['fixed_target_index']!=2
            or report.get('fixed_target_class')!='neu' or report.get('condition_order')!=ORDER
            or report.get('actual_model_forwards')!=5 or report.get('actual_input_backward_calls')!=0
            or report.get('device')!='cpu' or report.get('precision')!='fp32' or report.get('sample_rate')!=16000
            or report.get('valid_samples')!=29680 or report.get('model_type')!='AudioBranch' or report.get('model_source_sha256')!=MODEL_SHA
            or report.get('execution_backend_profile')!='cpu_math_sdpa_mkldnn_disabled_v1'
            or binding.get('checkpoint_sha256')!=CHECKPOINT_SHA or binding.get('dataset')!='iemocap'
            or binding.get('classes')!=CLASSES or binding.get('protocol')!=PROTOCOL or binding.get('fold')!=0
            or binding.get('seed')!=2026 or binding.get('synthetic') is not False
            or report.get('parent_run_id')!=binding.get('run_id')):
        raise ValueError('Exact fixed real A000 endpoint-case scope required')
    required=['actual_trained_parent_bound','parent_identity_verified','same_sample_original_audio_verified',
        'all_five_endpoints_captured','backend_profile_restored','role_plan_sealed_before_controls_calls','local_numerical_check_passed','local_quality_is_exploratory']
    if any(report.get(k) is not True for k in required):raise ValueError('Complete real source/actual endpoint verdict required')
    forbidden=['full_coordinate_ranking_certified','IG_or_power8_qualification','cohort_real_member_verified','explanation_faithfulness_verified',
        'eligible_as_paired_AV_parent','AV_alignment_verified','target_speaker_ROI_verified','fit_test_training_GPU_or_paid_action']
    if any(report.get(k) is not False for k in forbidden):raise ValueError('Endpoint case cannot promote unrelated research scope')

def verify_real_endpoint_case(directory,*,expected_manifest_sha256):
    """Saved execution readback only; never reopen a current checkpoint or run a model."""
    directory=Path(directory);inventory=_inventory(directory,expected_manifest_sha256)
    report=_read(directory/'report.json');_fixed_report(report)
    process=_read(directory/'supervision/process_receipt_R1.json')
    request=_read(directory/'supervision/predeclared_endpoint_request_R1.json');policy=request['policy']
    if (process.get('status')!='completed' or process.get('exit_code')!=0 or process.get('worker_reaped') is not True
            or process.get('termination_reason') is not None or report['request_sha256']!=sha(directory/'supervision/predeclared_endpoint_request_R1.json')
            or process['plan_sha256']!=report['request_sha256'] or request['case_id']!=report['case_id']
            or request['binding']!=report['parent_binding'] or request['source_sha256'].get(PRODUCER_KEY)!=PRODUCER_SHA
            or request['source_sha256'].get('src/avemotion/models.py')!=MODEL_SHA
            or policy.get('condition_order')!=ORDER or policy.get('maximum_model_forwards')!=5
            or policy.get('maximum_input_backward_calls')!=0 or policy.get('explanation_faithfulness_claim') is not False
            or policy.get('positive_target_effect_or_superiority_required_for_execution_success') is not False):
        raise ValueError('Exact frozen real producer and completed finite worker required')
    for name,digest in request['source_sha256'].items():
        if sha(directory/'source_before_execution'/name)!=digest:raise ValueError('Frozen real producer dependency differs')
    job=process['job'];limit=job['configured_process_commit_limit_bytes']
    if (limit!=request['resolved_memory_budget']['process_commit_bytes'] or not 2*1024**3<=limit<=2684354560
            or job.get('kill_on_close') is not True or job.get('maximum_active_processes')!=1):raise ValueError('Finite CPU memory contract differs')
    handshake=_read(directory/'supervision/OS_job_assigned_before_handshake_R1.json')
    if handshake['worker_pid']!=process['worker_pid'] or handshake['plan_sha256']!=process['plan_sha256']:
        raise ValueError('Actual memory-job PID/request identity differs')
    # Import heavyweight tensor readers only after externally pinned provenance gates.
    from .endpoint_control_execution import verify_endpoint_window_controls,_arrays
    from .endpoint_window_plan import verify_endpoint_window_plan
    from .local_gradient_refinement import verify_directional_gradient_quality
    from .capture_iemocap_audio import verify_iemocap_audio
    windows=verify_endpoint_window_plan(directory/'window_plan',expected_manifest_sha256=report['window_plan_manifest_sha256'])
    core=verify_endpoint_window_controls(directory/'controls',expected_manifest_sha256=report['controls_manifest_sha256'],window_plan_directory=directory/'window_plan')
    if (core['report']['status']!='complete' or core['report']['total_forward_count']!=5 or not core['report']['identity_exact']
            or core['report']['effects']!=report['effects'] or core['report']['model_state_before']!=report['model_state_before']
            or core['report']['model_state_after']!=report['model_state_after']):raise ValueError('Actual core/outer results differ')
    grad=_read(directory/'source_gradient/report.json');gs=_read(directory/'source_gradient_summary.json')
    if (sha(directory/'source_gradient/manifest.json')!=report['source_gradient_manifest_sha256'] or gs['gradient_report']!=grad
            or grad['status']!='complete' or not grad['gradient_generated'] or grad['gradient_backward_count']!=1
            or gs['actual_trained_parent_bound'] is not True or gs['checkpoint_sha256']!=CHECKPOINT_SHA
            or gs['sample_id']!=report['sample_id'] or gs['fixed_target_index']!=2
            or grad['model_state_before']!=report['model_state_before'] or grad['model_state_after']!=report['model_state_after']):
        raise ValueError('Actual saved fixed-target gradient differs from current endpoint parent')
    gin=_arrays(directory/'source_gradient/inputs.npz',{'audio','audio_mask','labels','reference_logits'})
    gout=_arrays(directory/'source_gradient/probe_arrays.npz',{'reference_logits','differentiable_logits','reference_probabilities',
        'differentiable_probabilities','raw_input_gradient','masked_input_gradient','gradient_x_input'})
    if (gin['labels'].tolist()!=[2] or gin['audio'].tobytes()!=windows['inputs']['x'].tobytes()
            or gin['audio_mask'].tobytes()!=windows['inputs']['mask'].tobytes()
            or gout['raw_input_gradient'].tobytes()!=windows['inputs']['raw_gradient'].tobytes()
            or gout['gradient_x_input'].tobytes()!=windows['inputs']['gxi'].tobytes()):raise ValueError('Actual gradient input/gxi/window source mismatch')
    quality=verify_directional_gradient_quality(directory/'source_local_quality')
    qexec=_read(directory/'source_local_quality_execution.json');qp=_read(directory/'source_local_quality_process.json')
    qin=_arrays(directory/'source_local_quality/plan_evidence/inputs.npz',{'x','raw_gradient','mask'})
    if (sha(directory/'source_local_quality/manifest.json')!=report['source_local_quality_manifest_sha256']
            or qexec['quality_report']!=quality or qexec['actual_trained_parent_bound'] is not True or qp['status']!='completed' or qp['worker_reaped'] is not True
            or qexec['gradient_manifest_sha256']!=report['source_gradient_manifest_sha256']
            or qexec['model_state_before']!=report['model_state_before'] or qexec['model_state_after']!=report['model_state_after']
            or quality['numerical_results']['numerically_supported_under_policy'] is not True
            or quality.get('study_scope')!='exploratory_after_V1_scale_failure' or quality.get('V1_policy_promoted') is not False
            or any(qin[k].tobytes()!=windows['inputs'][k].tobytes() for k in qin)):
        raise ValueError('Actual same-gradient exploratory numerical source differs')
    backends=[_read(directory/name) for name in ['backend_profile_execution.json','source_gradient_backend_profile.json','source_local_quality_backend_profile.json']]
    if any(b.get('restored') is not True or b['before']!=b['after'] or b['active']!=backends[0]['active'] for b in backends):
        raise ValueError('Exact gradient/quality/endpoint CPU execution settings differ')
    native=verify_iemocap_audio(directory/'source_native_reference')
    if (sha(directory/'source_native_reference/manifest.json')!=report['source_native_reference_manifest_sha256']
            or native['adapter_report']['parent_binding']!=report['parent_binding']
            or native['adapter_report']['sample_id']!=report['sample_id']
            or native['tensors']['input/audio'].numpy().tobytes()!=gin['audio'].tobytes()):raise ValueError('Original real source reference differs')
    before=report['observed_before'];after=report['observed_after']
    if len(before)!=5 or len(after)!=5:raise ValueError('Five actual before/after observations required')
    for i,item in enumerate(core['conditions']):
        b=_read(directory/f'actual_before_{i+1:02d}.json');a=_read(directory/f'actual_after_{i+1:02d}.json')
        if (b!=before[i] or a!=after[i] or b['index']!=i or b['condition']!=ORDER[i] or a['condition']!=ORDER[i]
                or b['input_tensor_sha256']!=windows['plan']['conditions'][i]['input_tensor_sha256']
                or item['condition']!=ORDER[i] or b['labels']!=[2] or b['input_requires_grad'] is not True):
            raise ValueError('Actual condition/input/call chronology differs')
        for key in ['logits','sequence','mask']:
            if hashlib.sha256(item['tensors'][key].tobytes()).hexdigest()!=a[key+'_sha256']:
                raise ValueError('Actual observed tensor differs from saved endpoint')
    if hashlib.sha256(core['conditions'][0]['tensors']['audio'].tobytes()).hexdigest()!=report['normalized_input_sha256']:
        raise ValueError('Original model input identity differs')
    # A second manifest read detects changes during an otherwise model-free read.
    if sha(directory/'manifest.json')!=expected_manifest_sha256:raise ValueError('Case changed while reading')
    return dict(case_id=report['case_id'],case_manifest_sha256=expected_manifest_sha256,report=report,
        conditions=core['conditions'],window_plan=windows,local_quality=quality,gradient_report=grad,
        native_reference=native,verification_scope='complete_saved_execution_not_current_checkpoint_reload',
        new_model_calls=0,weights_reopened=False)

def _display_numbers(value):
    if isinstance(value,float):
        if not math.isfinite(value):raise ValueError('Finite display data required')
        return float(format(value,'.7g'))
    if isinstance(value,list):return [_display_numbers(x) for x in value]
    if isinstance(value,dict):return {k:_display_numbers(v) for k,v in value.items()}
    return value

def _compact_display_payload(payload):
    """Intern only the separately recomputed identity after exact display equality."""
    result=json.loads(json.dumps(payload,ensure_ascii=False,allow_nan=False))
    original,identity=result['conditions'][:2]
    if original['condition']!='original' or identity['condition']!='identity':raise ValueError('Fixed original/identity order required')
    fields=['audio_data_uri','waveform','times_s','index_ranges','sequence','modules']
    for key in fields:
        if canonical(original[key])!=canonical(identity[key]):raise ValueError('Identity display data differs; cannot intern')
        del identity[key]
    identity['display_reference']='verified_original_identity_only'
    result['display_identity_reuse']='only_recomputed_identity_after_exact_all_tensor_and_display_equality'
    return _display_numbers(result)

def export_real_endpoint_controls_view(directory,*,expected_manifest_sha256,original_audio_path,output):
    from .endpoint_control_payload import payload_from_verified_endpoint_case
    from .power8_replay_original_audio import verify_original_audio_crop
    case=verify_real_endpoint_case(directory,expected_manifest_sha256=expected_manifest_sha256)
    attachment=verify_original_audio_crop(case['native_reference']['trace']['context'],original_audio_path=original_audio_path,
        valid_samples=case['report']['valid_samples'])
    payload=payload_from_verified_endpoint_case(case,attachment)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    cache=output.with_suffix('.payload_full.json')
    with cache.open('xb') as f:f.write(canonical(payload)+b'\n')
    payload=_compact_display_payload(payload)
    payload['display_number_encoding']='seven_significant_digits_raw_arrays_preserved'
    template=Path(__file__).with_name('endpoint_control_viewer.html');text=template.read_text('utf-8')
    if text.count('__ENDPOINT_CONTROLS_PAYLOAD__')!=1:raise ValueError('Exactly one intact endpoint viewer marker required')
    encoded=json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    for old,new in [('&','\\u0026'),('<','\\u003c'),('>','\\u003e'),('\u2028','\\u2028'),('\u2029','\\u2029')]:encoded=encoded.replace(old,new)
    init="const root=document.getElementById('endpoint-control-replay'),data=JSON.parse(document.getElementById('ecr-payload').textContent),el=id=>root.querySelector('#'+id),audio=el('ecr-player');"
    if text.count(init)!=1:raise ValueError('One exact viewer payload initialization required')
    expansion="\n  if(data.conditions[1]?.display_reference==='verified_original_identity_only'){for(const key of ['audio_data_uri','waveform','times_s','index_ranges','sequence','modules'])data.conditions[1][key]=data.conditions[0][key];}"
    text=text.replace(init,init+expansion,1)
    raw=text.replace('__ENDPOINT_CONTROLS_PAYLOAD__',encoded).encode('utf-8')
    if len(raw)>=1000000:raise ValueError('Inline real endpoint view must remain below 1MB')
    if sha(Path(directory)/'manifest.json')!=expected_manifest_sha256:raise ValueError('Source case changed during export')
    with output.open('xb') as f:f.write(raw)
    if output.read_bytes()!=raw:raise ValueError('Endpoint HTML byte readback differs')
    return dict(output=str(output.resolve()),bytes=len(raw),sha256=sha(output),case_manifest_sha256=expected_manifest_sha256,
        source_sha256=sha(__file__),template_sha256=sha(template),actual_real_case=True,model_calls=0,weights_reopened=False,
        unrounded_payload_cache_path=str(cache.resolve()),unrounded_payload_cache_sha256=sha(cache),
        recomputed_identity_display_interned=True,
        original_source_audio_sha256=attachment['source_audio_sha256'],all_five_endpoints_captured=True,
        explanation_faithfulness_verified=False,formal_method_proven=False,AV_alignment_verified=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',required=True);p.add_argument('--expected-manifest-sha256',required=True)
    p.add_argument('--original-audio',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    print(json.dumps(export_real_endpoint_controls_view(a.case,expected_manifest_sha256=a.expected_manifest_sha256,
        original_audio_path=a.original_audio,output=a.output),ensure_ascii=False))
