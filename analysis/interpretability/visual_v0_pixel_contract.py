"""Strict metadata contract for an unverified V0 fixed-target pixel probe.

Schema and byte consistency do not establish that saved gradients are model
derivatives, that a trained parent ran, or that numerical/ranking quality passed.
"""
from __future__ import annotations
import hashlib
import json
import math
import re

CLASSES=['ang','hap','neu','sad']
MAX_FRAMES=16
MAX_TENSOR_BYTES=32*1024*1024
MAX_SECONDS=120
WORK_PACKAGE='VISUAL-V0-PIXEL-GRADIENT-PROBE-001'
TENSOR_NAMES=(
    'input/frames','input/frame_mask','input/frame_times_s','input/labels',
    'reference/logits','differentiable/logits',
    'reference/probabilities','differentiable/probabilities',
    'gradient/frames','attribution/signed_gradient_times_input')
DTYPE_BYTES={'torch.float32':4,'torch.bool':1,'torch.int64':8}
RECORD_FIELDS={'name','key','dtype','shape','bytes','sha256'}
CONTEXT_FIELDS={'sample_id','origin','partition','frame_mask','frame_times_s',
    'prepared_duration_s','input_kind','target_index','target_class'}
STATE_GUARD_FIELDS={
    'state_before_sha256','state_after_sha256','buffers_before_sha256','buffers_after_sha256',
    'parameter_gradients_before_sha256','parameter_gradients_after_sha256',
    'requires_grad_before_sha256','requires_grad_after_sha256',
    'rng_preserved','training_flags_restored','backbone_frozen_before','backbone_frozen_after'}
TRACE_FIELDS={
    'schema_version','work_package','trace_id','context','branch','variant','classes',
    'precision','device','records','total_tensor_bytes','elapsed_seconds','max_seconds',
    'deadline_kind','source_sha256','state_guards','scope','model_forward_calls',
    'input_backward_calls','forward_equivalence'}

def _require(value,message):
    if not value:raise ValueError(message)

def _hash(value):return type(value) is str and re.fullmatch(r'[0-9a-f]{64}',value) is not None
def _finite(value):return type(value) in (int,float) and math.isfinite(value)
def _identifier(value):return type(value) is str and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',value) is not None
def canonical_json(value):return json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')

def pixel_scope_flags():
    return dict(
        supplied_model_pixel_gradient_probe_only=True,input_kind='raw_frames',
        saved_gradient_and_GxI_computed_claim=True,
        gradient_target_quantity='fixed_target_logit',
        attribution_method='signed_gradient_times_normalized_input',
        baseline='zero_after_CLIP_normalization_channel_means_not_neutral_face',
        actual_model_execution_authenticated=False,actual_parent_classes_verified=False,
        real_parent_bound=False,protocol_or_media_or_prepared_RGB_authenticated=False,
        source_ROI_identity_verified=False,physical_or_global_AV_verified=False,
        gradient_is_model_derivative_verified=False,gradient_numerical_quality_verified=False,
        ranking_or_IG_qualification=False,faithful_explanation_verified=False,
        execution_authorized=False,eligible_as_paired_AV_parent=False,fit_or_test_performed=False,
        time_coordinate='prepared_crop_relative_seconds_only',
        spatial_coordinate='224x224_prepared_model_input_pixels_not_original_camera_pixels',
        endian='little',byte_and_time_limits_are_not_model_resource_admission=True,
        zero_in_normalized_input_is_not_physical_neutral_face_or_modality_absence=True)

def forward_equivalence_flags():
    return dict(policy_id='VISUAL_V0_ORDINARY_DIFFERENTIABLE_EXACT_FP32_V1',
        logits_byte_equal=True,probabilities_byte_equal=True,identical_argmax=True,
        gradient_after_gate_only=True)

def expected_pixel_tensor_shapes(frame_mask):
    _require(type(frame_mask) is list and len(frame_mask)==1 and type(frame_mask[0]) is list
        and 1<=len(frame_mask[0])<=MAX_FRAMES and all(type(v) is bool for v in frame_mask[0])
        and any(frame_mask[0]),'One sample with one to16 boolean frame mask entries required')
    t=len(frame_mask[0]);pixel=[1,t,3,224,224]
    return {'input/frames':pixel,'input/frame_mask':[1,t],'input/frame_times_s':[1,t],
        'input/labels':[1],'reference/logits':[1,4],'differentiable/logits':[1,4],
        'reference/probabilities':[1,4],'differentiable/probabilities':[1,4],
        'gradient/frames':pixel,'attribution/signed_gradient_times_input':pixel}

def make_pixel_tensor_record(name,shape,dtype,raw_sha256):
    _require(type(name) is str and name in TENSOR_NAMES,'Unknown mandatory pixel tensor')
    _require(type(shape) is list and 1<=len(shape)<=5
        and all(type(n) is int and 1<=n<=65536 for n in shape),'Positive bounded tensor dimensions required')
    expected='torch.bool' if name=='input/frame_mask' else 'torch.int64' if name=='input/labels' else 'torch.float32'
    _require(type(dtype) is str and dtype==expected,'Pixel tensor dtype differs from its fixed role')
    _require(_hash(raw_sha256),'Explicit lowercase raw SHA256 required')
    size=math.prod(shape)*DTYPE_BYTES[dtype]
    _require(0<size<=MAX_TENSOR_BYTES,'Pixel tensor exceeds32MiB')
    return dict(name=name,key=f'tensors/tensor_{TENSOR_NAMES.index(name):04d}.bin',
        dtype=dtype,shape=list(shape),bytes=size,sha256=raw_sha256)

def finalize_pixel_descriptor(*,trace_id,sample_id,origin,partition,frame_mask,frame_times_s,
        prepared_duration_s,target_index,records,source_sha256,elapsed_seconds,max_seconds,state_guards):
    _require(partition in ('train','val'),'Visual pixel probe refuses test')
    _require(_identifier(trace_id) and _identifier(sample_id),'Bounded explicit trace and sample identifiers required')
    _require(origin in ('synthetic_fixture','provided_model_unverified'),'Pixel probe cannot grant trained-parent provenance')
    shapes=expected_pixel_tensor_shapes(frame_mask);t=len(frame_mask[0])
    _require(type(frame_times_s) is list and len(frame_times_s)==1 and type(frame_times_s[0]) is list
        and len(frame_times_s[0])==t and all(_finite(v) for v in frame_times_s[0]),'Aligned finite nested frame times required')
    _require(_finite(prepared_duration_s) and 0<prepared_duration_s<=30,'Prepared duration must be positive and at most30 seconds')
    valid=[v for v,keep in zip(frame_times_s[0],frame_mask[0]) if keep]
    _require(all(0<=v<=prepared_duration_s for v in valid) and all(a<=b for a,b in zip(valid,valid[1:])),
        'Valid times must be ordered inside prepared crop; duplicate times are retained')
    _require(type(target_index) is int and 0<=target_index<4,'One fixed planned target index0..3 required')
    _require(_hash(source_sha256),'Capture source SHA required')
    _require(_finite(elapsed_seconds) and _finite(max_seconds) and 0<=elapsed_seconds<=max_seconds<=MAX_SECONDS
        and max_seconds>0,'Finite cooperative elapsed/deadline bound required')
    _require(type(state_guards) is dict and set(state_guards)==STATE_GUARD_FIELDS,'Exact12 state guard fields required')
    pairs=[('state_before_sha256','state_after_sha256'),('buffers_before_sha256','buffers_after_sha256'),
        ('parameter_gradients_before_sha256','parameter_gradients_after_sha256'),('requires_grad_before_sha256','requires_grad_after_sha256')]
    _require(all(_hash(state_guards[a]) and _hash(state_guards[b]) and state_guards[a]==state_guards[b] for a,b in pairs)
        and all(state_guards[k] is True for k in ['rng_preserved','training_flags_restored','backbone_frozen_before','backbone_frozen_after']),
        'Tensor state/buffer/parameter gradients/requires_grad and flags must be declared unchanged')
    _require(type(records) is list and len(records)==len(TENSOR_NAMES),'Exactly10 pixel tensor records required')
    by_name={}
    for record in records:
        _require(type(record) is dict and set(record)==RECORD_FIELDS,'Exact tensor record fields required')
        name=record['name'];_require(type(name) is str and name in shapes and name not in by_name,'Duplicate or unknown pixel tensor name')
        expected=make_pixel_tensor_record(name,record['shape'],record['dtype'],record['sha256'])
        _require(canonical_json(record)==canonical_json(expected) and record['shape']==shapes[name],
            'Pixel tensor role/shape/path/bytes differ')
        by_name[name]=expected
    ordered=[by_name[name] for name in TENSOR_NAMES];total=sum(r['bytes'] for r in ordered)
    _require(total<=MAX_TENSOR_BYTES,'Combined pixel tensors exceed32MiB')
    return dict(schema_version=1,work_package=WORK_PACKAGE,trace_id=trace_id,
        context=dict(sample_id=sample_id,origin=origin,partition=partition,
            frame_mask=[list(frame_mask[0])],frame_times_s=[list(frame_times_s[0])],
            prepared_duration_s=prepared_duration_s,input_kind='raw_frames',target_index=target_index,target_class=CLASSES[target_index]),
        branch='visual',variant='v0',classes=list(CLASSES),precision='fp32',device='cpu',records=ordered,
        total_tensor_bytes=total,elapsed_seconds=elapsed_seconds,max_seconds=max_seconds,
        deadline_kind='cooperative_checks_only_not_native_operator_interrupt',source_sha256=source_sha256,
        state_guards=json.loads(canonical_json(state_guards)),scope=pixel_scope_flags(),
        model_forward_calls=2,input_backward_calls=1,forward_equivalence=forward_equivalence_flags())

def validate_pixel_descriptor(probe):
    _require(type(probe) is dict and set(probe)==TRACE_FIELDS,'Exact pixel probe descriptor fields required')
    context=probe['context'];_require(type(context) is dict and set(context)==CONTEXT_FIELDS
        and context['input_kind']=='raw_frames','Exact raw-frame pixel context required')
    expected=finalize_pixel_descriptor(trace_id=probe['trace_id'],sample_id=context['sample_id'],origin=context['origin'],
        partition=context['partition'],frame_mask=context['frame_mask'],frame_times_s=context['frame_times_s'],
        prepared_duration_s=context['prepared_duration_s'],target_index=context['target_index'],records=probe['records'],
        source_sha256=probe['source_sha256'],elapsed_seconds=probe['elapsed_seconds'],max_seconds=probe['max_seconds'],
        state_guards=probe['state_guards'])
    _require(canonical_json(probe)==canonical_json(expected),'Pixel descriptor fixed scope, counts, target class or order differs')
    return expected

def manifest_for_pixel_probe(probe,probe_bytes):
    probe=validate_pixel_descriptor(probe)
    _require(type(probe_bytes) is bytes and probe_bytes==canonical_json(probe)+b'\n','Canonical pixel descriptor with one trailing newline required')
    files={'probe.json':dict(bytes=len(probe_bytes),sha256=hashlib.sha256(probe_bytes).hexdigest())}
    for record in probe['records']:files[record['key']]=dict(bytes=record['bytes'],sha256=record['sha256'])
    return dict(schema_version=1,files=files)
