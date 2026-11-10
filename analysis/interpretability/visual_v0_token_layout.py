"""Declared V0 raw-frame hook indices to prepared-frame/model-pixel coordinates.

This is a bounded metadata converter. It reads no tensor, image, checkpoint or
model; well-formed indices do not authenticate a trained parent or a source
video. CLS/pooled tokens and whole-clip class outputs are never local patches.
"""
from __future__ import annotations
import hashlib
import json
import math

LAYOUT_ID='IEMOCAP_V001_V0_RAW_FRAME_HOOK_LAYOUT_V1'
CLASSES=['ang','hap','neu','sad']
ENCODER='backbone.vision_model.encoder.layers.0'
POOLED='backbone.vision_model.post_layernorm'
CLASSIFIER='classifier'
IMAGE_SIZE=224
PATCH_SIZE=16
GRID_SIZE=14
HIDDEN_SIZE=768
TOKEN_COUNT=197
MAX_BATCH=2
MAX_FRAMES=32

def _require(value,message):
    if not value:raise ValueError(message)

def _number(value):
    return type(value) in (int,float) and math.isfinite(value)

def _canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')

def _scope():
    return dict(metadata_geometry_only=True,model_or_tensor_or_media_read=False,
        actual_capture_verified=False,actual_parent_classes_verified=False,
        source_bytes_authenticated=False,real_parent_bound=False,execution_authorized=False,
        fixed_target_attribution=False,source_ROI_identity_verified=False,
        physical_or_global_AV_verified=False,
        time_coordinate='prepared_crop_relative_seconds_only',
        spatial_coordinate='224x224_prepared_model_input_pixels_not_original_camera_pixels')

def _inputs(sample_ids,frame_mask,frame_times_s,prepared_duration_s,hook_name,hook_shape,input_kind):
    _require(input_kind=='raw_frames','Only declared raw-frame captures have CLIP hook coordinates; feature cache/preview refused')
    _require(type(sample_ids) is list and 1<=len(sample_ids)<=MAX_BATCH
        and all(type(s) is str and 1<=len(s)<=128 for s in sample_ids)
        and len(set(sample_ids))==len(sample_ids),'One or two unique explicit sample IDs required')
    b=len(sample_ids)
    _require(type(frame_mask) is list and len(frame_mask)==b and all(type(r) is list for r in frame_mask),
        'Rectangular batch/time boolean mask required')
    t=len(frame_mask[0]);_require(1<=t<=MAX_FRAMES,'At most32 declared prepared frames per sample')
    _require(all(len(r)==t and all(type(v) is bool for v in r) and any(r) for r in frame_mask),
        'Boolean mask must match shape and retain a valid frame for each sample')
    _require(type(frame_times_s) is list and len(frame_times_s)==b
        and all(type(r) is list and len(r)==t and all(_number(v) for v in r) for r in frame_times_s),
        'All declared frame times, including padding, must be finite and match the mask')
    _require(type(prepared_duration_s) is list and len(prepared_duration_s)==b
        and all(_number(v) and v>0 for v in prepared_duration_s),'Explicit positive prepared crop durations required')
    for mask,times,duration in zip(frame_mask,frame_times_s,prepared_duration_s):
        valid=[v for v,keep in zip(times,mask) if keep]
        _require(all(0<=v<=duration for v in valid) and all(x<=y for x,y in zip(valid,valid[1:])),
            'Valid-frame times must be ordered inside the prepared crop; duplicate times are retained')
    _require(hook_name in (ENCODER,POOLED,CLASSIFIER),'Only explicit V0 hooks supported; no temporal/cache-only hook')
    _require(type(hook_shape) is list and all(type(v) is int and v>0 for v in hook_shape),
        'Explicit positive integer hook shape required')
    valid=sum(sum(r) for r in frame_mask)
    expected={ENCODER:[valid,TOKEN_COUNT,HIDDEN_SIZE],POOLED:[valid,HIDDEN_SIZE],CLASSIFIER:[b,4]}[hook_name]
    _require(hook_shape==expected,'Hook shape differs from declared V0 raw-frame/CLS/class axes')
    return dict(sample_ids=list(sample_ids),frame_mask=[list(r) for r in frame_mask],
        frame_times_s=[list(r) for r in frame_times_s],prepared_duration_s=list(prepared_duration_s),
        hook_name=hook_name,hook_shape=list(hook_shape),input_kind=input_kind)

def build_visual_v0_token_layout(*,sample_ids,frame_mask,frame_times_s,prepared_duration_s,
        hook_name,hook_shape,input_kind):
    """Check declared shapes and enumerate the exact frames[mask] row order.

    Inputs are declarations, not evidence that a model ran. This deliberately
    has no protocol-ID, parent-loading, CUDA, network or scientific-reader API.
    """
    inputs=_inputs(sample_ids,frame_mask,frame_times_s,prepared_duration_s,hook_name,hook_shape,input_kind)
    rows=[]
    for b,(sample,mask,times) in enumerate(zip(sample_ids,frame_mask,frame_times_s)):
        for t,keep in enumerate(mask):
            if keep:rows.append(dict(flat_valid_frame_index=len(rows),sample_index=b,
                sample_id=sample,prepared_frame_index=t,prepared_frame_time_s=times[t]))
    whole=hook_name==CLASSIFIER
    axes=['sample','planned_class'] if whole else ['flat_valid_frame','token','channel'] if hook_name==ENCODER else ['flat_valid_frame','channel']
    body=dict(schema_version=1,layout_id=LAYOUT_ID,inputs=inputs,
        input_metadata_sha256=hashlib.sha256(_canonical(inputs)).hexdigest(),
        layout_convention='VisualBranch.encode_frames: frames[bool_mask] uses batch,time row-major order',
        flattened_valid_frames=rows,hook_axes=axes,
        hook_selector=[0] if hook_name==ENCODER else [],
        CLS_and_patch_tokens_separate=hook_name==ENCODER,
        grid_rows=GRID_SIZE if hook_name==ENCODER else None,
        grid_columns=GRID_SIZE if hook_name==ENCODER else None,
        patch_token_order='row_major_after_CLS' if hook_name==ENCODER else None,
        planned_class_order=list(CLASSES) if whole else None,
        hook_spatial_scope='whole_clip' if whole else 'contextual_patch_tokens_within_one_frame' if hook_name==ENCODER else 'whole_frame_CLS_pooling',
        automatic_original_video_or_ROI_coordinate_conversion=False,scope=_scope())
    return body

def _validated_layout(layout):
    _require(type(layout) is dict and type(layout.get('inputs')) is dict,'Declared layout object required')
    try:expected=build_visual_v0_token_layout(**layout['inputs'])
    except (KeyError,TypeError) as error:raise ValueError('Invalid layout input fields') from error
    _require(layout==expected,'Layout was modified or has incompatible/extra provenance fields')
    return expected

def model_patch_for_token(token_index):
    """Return model-input half-open geometry, with no source-camera mapping."""
    _require(type(token_index) is int and 0<=token_index<TOKEN_COUNT,'Token index must be integer0..196')
    if token_index==0:
        return dict(token_index=0,token_kind='CLS_whole_frame',patch_row=None,patch_column=None,
            model_pixel_box_xyxy=None,local_spatial_patch=False,attribution=False)
    row,column=divmod(token_index-1,GRID_SIZE)
    return dict(token_index=token_index,token_kind='contextual_patch_token',patch_row=row,patch_column=column,
        model_pixel_box_xyxy=[column*PATCH_SIZE,row*PATCH_SIZE,(column+1)*PATCH_SIZE,(row+1)*PATCH_SIZE],
        pixel_box_convention='half_open_xyxy_in_prepared_224_image',
        local_spatial_patch=True,attribution=False,
        token_receptive_field_is_not_limited_to_patch=True)

def locate_visual_v0_hook_element(layout,indices):
    """Locate one declared hook element; never turn its value into attribution."""
    layout=_validated_layout(layout);inputs=layout['inputs'];shape=inputs['hook_shape']
    _require(type(indices) is list and len(indices)==len(shape)
        and all(type(v) is int and 0<=v<size for v,size in zip(indices,shape)),
        'Hook indices must match all declared axes without negative/bool indices')
    hook=inputs['hook_name']
    result=dict(layout_id=LAYOUT_ID,hook_name=hook,hook_indices=list(indices),scope=_scope())
    if hook==CLASSIFIER:
        b,c=indices
        result.update(sample_index=b,sample_id=inputs['sample_ids'][b],planned_class_index=c,
            planned_class_name=CLASSES[c],prepared_frame_index=None,prepared_frame_time_s=None,
            patch=None,temporal_scope='whole_prepared_clip',spatial_scope='whole_prepared_clip')
    else:
        result.update(layout['flattened_valid_frames'][indices[0]])
        result.update(channel_index=indices[-1],temporal_scope='this_prepared_frame_only_not_physical_AV_alignment')
        if hook==ENCODER:
            result.update(patch=model_patch_for_token(indices[1]),spatial_scope='contextual_token_not_local_causal_evidence')
        else:
            result.update(patch=None,spatial_scope='whole_frame_CLS_pooling_not_spatial_patch')
    return result
