"""Five manually reviewed legacy preview contexts -> diagnostic native envelope.

Preview decode counters remain counters. No coded timestamp is assigned to a
preview; source-native candidates require an independent audited frame proof.
"""
import json
import math
from fractions import Fraction
import numpy as np
from iemocap_preview_geometry import canonical_sha256, project_manual_tile_box, _fixed, _sha, sha256

PROTOCOL='iemocap_manual_preview_head_envelope_diagnostic_v1'
IDENTITY_KEYS={'dataset','dialog_id','speaker','camera','source_AVI_sha256','clock_file_sha256','camera_binding_sha256','source_split_sha256','preview_spatial_index_sha256'}
MARGIN=8
GRID=8
MAX_SIDE=224

class PreviewEnvelopeError(ValueError):
    def __init__(self,reason,details=None):
        super().__init__(reason)
        self.reason=reason
        self.details=details or {}


def _identity(identity):
    if not isinstance(identity,dict) or set(identity)!=IDENTITY_KEYS or identity.get('dataset')!='IEMOCAP' or identity.get('camera') not in ('left','right'):
        raise PreviewEnvelopeError('explicit_source_identity_required')
    if not all(isinstance(x,str) and x for x in identity.values()):raise PreviewEnvelopeError('missing_identity')
    for k,v in identity.items():
        if k.endswith('sha256'):_sha(v)


def build_preview_envelope(anchors,*,identity,expected_manual_bundle_sha256):
    _identity(identity)
    if not isinstance(anchors,list) or len(anchors)!=5 or canonical_sha256(anchors)!=_sha(expected_manual_bundle_sha256):
        raise PreviewEnvelopeError('five_fixed_manual_preview_records_required')
    counts=[];refs=[];boxes=[];others=[]
    for a in anchors:
        if a.get('identity')!=identity or a.get('development_partition')!='fold0_train' or a.get('manual_target_head_context_reviewed') is not True or a.get('manual_other_visible_heads_reviewed') is not True or a.get('source_target_head_clipped_by_camera') is not False:
            raise PreviewEnvelopeError('manual_train_source_review_required')
        ref=a['reference'];rh=a['reference_sha256'];_fixed(ref,rh)
        if (ref['dialog_id'],ref['camera'],ref['source']['sha256'],ref['camera_binding_sha256'])!=(identity['dialog_id'],identity['camera'],identity['source_AVI_sha256'],identity['camera_binding_sha256']):
            raise PreviewEnvelopeError('preview_source_differs')
        if a.get('coded_ordinal') is not None or a.get('source_AVI_time') is not None:
            raise PreviewEnvelopeError('preview_must_not_claim_a_coded_clock')
        _sha(a['camera_tile_RGB_sha256'])
        b=project_manual_tile_box(a['manual_preview_tile_head_xyxy'],reference=ref,expected_reference_sha256=rh)['conservative_native_camera_xyxy']
        intruders=a.get('manual_non_target_head_boxes_xyxy')
        if not isinstance(intruders,list) or len(intruders)>8:raise PreviewEnvelopeError('bounded_other_head_annotations_required')
        mapped=[project_manual_tile_box(x,reference=ref,expected_reference_sha256=rh)['conservative_native_camera_xyxy'] for x in intruders]
        counts.append(ref['producer_decode_count']);boxes.append(b);others.append(mapped)
        refs.append(dict(reference_sha256=rh,producer_decode_count=counts[-1],coded_ordinal=None,source_AVI_time=None,camera_tile_RGB_sha256=a['camera_tile_RGB_sha256'],manual_preview_tile_head_xyxy=a['manual_preview_tile_head_xyxy'],conservative_native_head_xyxy=b,manual_non_target_head_boxes_xyxy=intruders,conservative_native_other_heads_xyxy=mapped))
    if counts!=sorted(set(counts)):raise PreviewEnvelopeError('five_distinct_source_previews_required')
    union=[min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)]
    side=math.ceil((max(union[2]-union[0],union[3]-union[1])+2*MARGIN)/GRID)*GRID
    if not 48<=side<=MAX_SIDE:raise PreviewEnvelopeError('spatial_span_exceeds_fixed_policy',dict(union=union,required_side=side))
    x=max(0,min(360-side,math.floor((union[0]+union[2]-side)/2)));y=max(0,min(240-side,math.floor((union[1]+union[3]-side)/2)));box=[x,y,x+side,y+side]
    if not all(x+MARGIN<=b[0] and y+MARGIN<=b[1] and b[2]+MARGIN<=x+side and b[3]+MARGIN<=y+side for b in boxes):
        raise PreviewEnvelopeError('camera_edge_prevents_margin',dict(candidate=box,union=union))
    collisions=[]
    for count,bs in zip(counts,others):
        for b in bs:
            if min(box[2],b[2])>max(box[0],b[0]) and min(box[3],b[3])>max(box[1],b[1]):collisions.append(dict(producer_decode_count=count,other_head_native_xyxy=b))
    if collisions:raise PreviewEnvelopeError('other_visible_head_intersects_fixed_envelope',dict(candidate=box,collisions=collisions,union=union))
    return dict(protocol=PROTOCOL,identity=identity.copy(),manual_bundle_sha256=expected_manual_bundle_sha256,preview_anchor_refs=refs,native_context_union_xyxy=union,candidate_native_envelope_xyxy=box,margin_px=MARGIN,grid_px=GRID,maximum_side_px=MAX_SIDE,source_preview_geometry_reviewed=True,preview_coded_time_mapping_verified=False,unreviewed_original_frames_head_extent_verified=False,whole_dialog_coverage_verified=False,AV_origin_verified=False,AV_alignment_verified=False,target_ROI_verified=False,training_ready=False,dispatch_allowed=False)


def crop_original_candidate(rgb,*,source,plan,expected_plan_sha256):
    if canonical_sha256(plan)!=_sha(expected_plan_sha256) or plan.get('protocol')!=PROTOCOL:
        raise PreviewEnvelopeError('external_fixed_plan_differs')
    identity=source.get('identity');_identity(identity)
    if identity!=plan['identity']:raise PreviewEnvelopeError('original_source_identity_differs')
    if not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.shape!=(240,360,3) or sha256(rgb.tobytes())!=source.get('source_camera_RGB_sha256'):
        raise PreviewEnvelopeError('original_camera_pixels_differ')
    n=source.get('ordinal');time=source.get('source_AVI_time')
    if type(n)!=int or not 0<=n<=20000 or not isinstance(time,str):raise PreviewEnvelopeError('audited_original_frame_required')
    try:t=Fraction(time)
    except (ValueError,ZeroDivisionError) as error:raise PreviewEnvelopeError('audited_original_rational_clock_required') from error
    if t<0:raise PreviewEnvelopeError('negative_original_clock')
    x1,y1,x2,y2=plan['candidate_native_envelope_xyxy']
    if not (0<=x1<x2<=360 and 0<=y1<y2<=240 and x2-x1==y2-y1 and 48<=x2-x1<=MAX_SIDE):raise PreviewEnvelopeError('invalid_fixed_native_bounds')
    crop=np.ascontiguousarray(rgb[y1:y2,x1:x2])
    return crop,dict(protocol=PROTOCOL,fixed_plan_sha256=expected_plan_sha256,identity=identity.copy(),ordinal=n,source_AVI_time=str(t),source_camera_RGB_sha256=source['source_camera_RGB_sha256'],candidate_native_envelope_xyxy=[x1,y1,x2,y2],crop_RGB_sha256=sha256(crop.tobytes()),preview_frame_correspondence_claimed=False,this_original_frame_head_extent_manually_verified=False,whole_dialog_coverage_verified=False,AV_origin_verified=False,AV_alignment_verified=False,target_ROI_verified=False,training_ready=False,dispatch_allowed=False)