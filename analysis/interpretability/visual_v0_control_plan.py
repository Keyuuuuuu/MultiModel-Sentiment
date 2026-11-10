"""Pure metadata plan for six manual V0 model-input intervention conditions.

The four edits form a frame-set x image-box 2x2 design with equal support.
An additional unchanged clone is reserved for a future actual-forward identity
gate. Nothing here authenticates a parent/media/ROI or authorizes model work.
"""
import hashlib
import json
import math
import re
import struct

CONDITIONS=('original','identity_clone','target','temporal_control','spatial_control','joint_control')
CLASSES=('ang','hap','neu','sad')
INPUT_FIELDS={'plan_id','sample_id','partition','origin','label_index','frame_mask','frame_times_s',
    'prepared_duration_s','input_frames_sha256','target_frames','control_frames',
    'target_box_xyxy','control_box_xyxy'}

def _require(condition,message):
    if not condition:raise ValueError(message)

def canonical_control_json(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')

def _identifier(value):
    return type(value) is str and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',value) is not None

def _number(value):
    return type(value) in (int,float) and math.isfinite(value)

def _box(value):
    _require(type(value) is list and len(value)==4 and all(type(v) is int for v in value),
        'Four integer half-open prepared-image xyxy coordinates required')
    x0,y0,x1,y1=value
    _require(0<=x0<x1<=224 and 0<=y0<y1<=224,'Nonempty box inside prepared224 image required')
    return list(value)

def _frames(value,mask):
    _require(type(value) is list and 1<=len(value)<=16 and all(type(v) is int and 0<=v<len(mask) for v in value),
        'Explicit nonempty valid prepared-frame indices required')
    _require(value==sorted(set(value)) and all(mask[v] for v in value),
        'Frame indices must be unique, ordered and mask-valid')
    return list(value)

def scope_flags():
    return dict(plan_only=True,manual_selection_not_attribution_ranked=True,
        coordinate='prepared_224_model_input_half_open_xyxy',
        timeline='prepared_frame_sample_times_not_frame_support_intervals',
        actual_model_forwards_computed=False,identity_forward_gate_passed=False,
        actual_target_matched_effects_computed=False,actual_parent_classes_verified=False,
        trained_parent_bound=False,original_media_or_visual_RGB_authenticated=False,
        numeric_quality_or_resource_admission=False,full_gradient_IG_or_faithfulness_certificate=False,
        source_ROI_identity_verified=False,physical_or_global_AV_verified=False,
        equal_physical_duration_claimed=False,neutral_face_or_physical_media_edit_claimed=False,
        execution_authorized=False,fit_or_test_performed=False)

def build_visual_v0_control_plan(*,plan_id,sample_id,partition,origin,label_index,frame_mask,frame_times_s,
        prepared_duration_s,input_frames_sha256,target_frames,control_frames,target_box_xyxy,control_box_xyxy):
    """Bind manual equal-support edits to one original input SHA and label.

    Frame mask, timestamps, IDs, labels and denominator are never edited. The
    all-channel fill is positive FP32 zero in normalized model-input coordinates,
    not a claim about physical neutral faces, original ROI or source-camera RGB.
    """
    _require(partition in ('train','val'),'Manual visual controls refuse test')
    _require(origin in ('synthetic_fixture','provided_model_unverified'),'No direct trained-parent promotion')
    _require(_identifier(plan_id) and _identifier(sample_id),'Bounded explicit plan/sample identity required')
    _require(type(label_index) is int and 0<=label_index<4,'Fixed initial input label index0..3 required')
    _require(type(input_frames_sha256) is str and re.fullmatch('[0-9a-f]{64}',input_frames_sha256) is not None,
        'External original normalized FP32 frame-bytes SHA required')
    _require(type(frame_mask) is list and 1<=len(frame_mask)<=16 and all(type(v) is bool for v in frame_mask),
        'One to16 explicit boolean mask entries required')
    _require(sum(frame_mask)>=2,'At least two valid frames needed for disjoint temporal controls')
    _require(_number(prepared_duration_s) and 0<prepared_duration_s<=30,'Positive prepared duration at most30 seconds required')
    _require(type(frame_times_s) is list and len(frame_times_s)==len(frame_mask) and all(_number(v) for v in frame_times_s),
        'Finite aligned prepared-frame timestamps required')
    times=[]
    for value in frame_times_s:
        try:rounded=struct.unpack('<f',struct.pack('<f',value))[0]
        except (OverflowError,struct.error) as error:raise ValueError('Exact finite FP32 timestamps required') from error
        _require(math.isfinite(rounded) and rounded==value,'Timestamps must be actual FP32 values, not rounded display decimals')
        times.append(float(value))
    valid_times=[value for value,keep in zip(times,frame_mask) if keep]
    _require(all(0<=v<=prepared_duration_s for v in valid_times) and valid_times==sorted(valid_times),
        'Mask-valid timestamps must be ordered inside prepared duration')
    selected=_frames(target_frames,frame_mask);control=_frames(control_frames,frame_mask)
    _require(len(selected)==len(control) and not set(selected).intersection(control),
        'Equal-count disjoint valid-frame sets required')
    target=_box(target_box_xyxy);matched=_box(control_box_xyxy)
    width,height=target[2]-target[0],target[3]-target[1]
    _require((width,height)==(matched[2]-matched[0],matched[3]-matched[1]),
        'Spatial control must preserve width and height, not only area')
    _require(target[2]<=matched[0] or matched[2]<=target[0] or target[3]<=matched[1] or matched[3]<=target[1],
        'Spatial target and control boxes must not overlap')
    inputs=dict(plan_id=plan_id,sample_id=sample_id,partition=partition,origin=origin,label_index=label_index,
        frame_mask=list(frame_mask),frame_times_s=times,prepared_duration_s=float(prepared_duration_s),
        input_frames_sha256=input_frames_sha256,target_frames=selected,control_frames=control,
        target_box_xyxy=target,control_box_xyxy=matched)
    selections=[([],None),([],None),(selected,target),(control,target),(selected,matched),(control,matched)]
    rows=[]
    for name,(indices,box) in zip(CONDITIONS,selections):
        pixels=0 if box is None else len(indices)*(box[2]-box[0])*(box[3]-box[1])
        rows.append(dict(name=name,frame_indices=list(indices),box_xyxy=None if box is None else list(box),
            requested_support_spatial_pixels=pixels,requested_support_scalars=3*pixels))
    return dict(schema_version=1,work_package='VISUAL-V0-MODEL-INPUT-CONTROLS-001',inputs=inputs,
        input_metadata_sha256=hashlib.sha256(canonical_control_json(inputs)).hexdigest(),
        frame_shape=[1,len(frame_mask),3,224,224],dtype='little_endian_FP32',classes=list(CLASSES),
        fixed_target=dict(index=label_index,name=CLASSES[label_index],selector='initial_input_label_not_variant_argmax'),
        replacement=dict(kind='positive_zero_in_normalized_model_input',little_endian_FP32_hex='00000000',
            physical_neutral_face_claim=False,original_RGB_edit_claim=False),conditions=rows,
        matching=dict(edited_condition_count=4,valid_frame_count=len(selected),box_width=width,box_height=height,
            requested_support_spatial_pixels=len(selected)*width*height,requested_support_scalars=3*len(selected)*width*height,
            pairwise_disjoint_support=True,physical_duration_matched=False,
            what_is_matched='valid_frame_count_and_same_box_dimensions_all_three_channels',
            actual_changed_scalar_count_matched=False),
        future_execution_contract=dict(ordinary_eval_forward_count=6,input_backward_count=0,
            unchanged_ids_mask_times_label_and_model_state_required=True,
            original_clone_all_logits_probabilities_and_named_layers_exact_bytes_equal_before_effects=True,
            each_condition_records_own_named_layers=True,external_new_resource_scope_required=True,
            no_reuse_of_synthetic_directional_14F1B_profile=True,
            no_v0_temporal_module_or_time_causal_mechanism_claim=True),scope=scope_flags())

def validate_visual_v0_control_plan(plan):
    _require(type(plan) is dict and type(plan.get('inputs')) is dict and set(plan['inputs'])==INPUT_FIELDS,
        'Exact declared visual plan input fields required')
    try:expected=build_visual_v0_control_plan(**plan['inputs'])
    except TypeError as error:raise ValueError('Invalid visual control plan fields') from error
    _require(canonical_control_json(plan)==canonical_control_json(expected),'Visual plan metadata, selections, fixed target or scope changed')
    return expected

def canonical_plan_sha256(plan):
    return hashlib.sha256(canonical_control_json(validate_visual_v0_control_plan(plan))).hexdigest()
