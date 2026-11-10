"""Source-bound manual dialog-camera head envelope, diagnostic candidates only.

Five predetermined original images define a spatial envelope. This never certifies
unreviewed frames, estimates AV origin, identifies people, or dispatches training.
"""
from fractions import Fraction
import hashlib,math,json
import numpy as np

PROTOCOL='iemocap_manual_dialog_head_envelope_diagnostic_v1'
IDENTITY_KEYS=('dataset','dialog_id','speaker','camera','source_AVI_sha256','clock_file_sha256','source_split_sha256','camera_binding_sha256')
ANCHOR_FRACTIONS=(Fraction(1,20),Fraction(1,4),Fraction(1,2),Fraction(3,4),Fraction(19,20))
MARGIN=8
GRID=8
MAX_SIDE=224

class HeadEnvelopeError(ValueError):pass

def rgb_sha(a):return hashlib.sha256(a.tobytes(order='C')).hexdigest()
def _identity(identity):
    if not isinstance(identity,dict) or set(identity)!=set(IDENTITY_KEYS) or identity['dataset']!='IEMOCAP' or identity['camera'] not in ['left','right']:
        raise HeadEnvelopeError('Explicit IEMOCAP dialog-camera identity required')
    for key in IDENTITY_KEYS:
        value=identity[key]
        if not isinstance(value,str) or not value:raise HeadEnvelopeError('Missing source identity')
        if key.endswith('sha256') and (len(value)!=64 or any(c not in '0123456789abcdef' for c in value)):raise HeadEnvelopeError('Exact source SHA256 required')

def build_reviewed_envelope(anchors,*,identity,original_image_count):
    _identity(identity)
    if type(original_image_count)!=int or not 20<=original_image_count<=20000 or not isinstance(anchors,list) or len(anchors)!=5:
        raise HeadEnvelopeError('Bounded original source and five predetermined anchors required')
    expected=[int((original_image_count-1)*x) for x in ANCHOR_FRACTIONS];boxes=[];refs=[]
    for row,ordinal in zip(anchors,expected):
        if row.get('identity')!=identity or type(row.get('ordinal'))!=int or row.get('ordinal')!=ordinal:raise HeadEnvelopeError('Anchor source identity or predetermined ordinal differs')
        if row.get('development_partition')!='fold0_train' or row.get('manual_source_head_context_reviewed') is not True or row.get('other_person_inside_annotated_context') is not False or row.get('source_head_clipped_by_camera') is not False:
            raise HeadEnvelopeError('Explicit source head context review required')
        a=row.get('camera_RGB')
        if not isinstance(a,np.ndarray) or a.dtype!=np.uint8 or a.shape!=(240,360,3) or rgb_sha(a)!=row.get('source_camera_RGB_sha256'):
            raise HeadEnvelopeError('Original native camera image bytes differ')
        box=row.get('manual_head_context_xyxy')
        if not isinstance(box,list) or len(box)!=4 or any(type(v)!=int for v in box):raise HeadEnvelopeError('Manual integer context bounds required')
        x1,y1,x2,y2=box
        if not (0<=x1<x2<=360 and 0<=y1<y2<=240):raise HeadEnvelopeError('Manual context outside camera')
        try:t=Fraction(row['source_AVI_time'])
        except (KeyError,ValueError,ZeroDivisionError,TypeError) as e:raise HeadEnvelopeError('Original rational clock required') from e
        if t<0:raise HeadEnvelopeError('Negative source clock')
        boxes.append(box);refs.append(dict(ordinal=ordinal,source_AVI_time=str(t),source_camera_RGB_sha256=rgb_sha(a),manual_head_context_xyxy=box.copy()))
    union=[min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)]
    side=int(math.ceil((max(union[2]-union[0],union[3]-union[1])+2*MARGIN)/GRID)*GRID)
    if not 48<=side<=MAX_SIDE:raise HeadEnvelopeError('Reviewed spatial span exceeds finite envelope policy; no clipping or limit relaxation')
    x1=max(0,min(360-side,math.floor((union[0]+union[2]-side)/2)));y1=max(0,min(240-side,math.floor((union[1]+union[3]-side)/2)));envelope=[x1,y1,x1+side,y1+side]
    if not all(x1+MARGIN<=b[0] and y1+MARGIN<=b[1] and b[2]+MARGIN<=x1+side and b[3]+MARGIN<=y1+side for b in boxes):
        raise HeadEnvelopeError('Source edge prevents required reviewed margin; no fabricated padding')
    return dict(protocol=PROTOCOL,identity=identity.copy(),original_image_count=original_image_count,anchor_policy_fractions=[str(x) for x in ANCHOR_FRACTIONS],anchor_refs=refs,manual_context_union_xyxy=union,candidate_envelope_xyxy=envelope,spatial_margin_px=MARGIN,spatial_grid_px=GRID,maximum_side_px=MAX_SIDE,reviewed_source_anchors_only=True,unreviewed_frame_head_extent_verified=False,whole_dialog_coverage_verified=False,AV_origin_verified=False,AV_alignment_verified=False,target_ROI_verified=False,training_ready=False,dispatch_allowed=False)

def plan_sha256(plan):
    return hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode('utf-8')).hexdigest()

def crop_envelope_candidate(frame,*,source,plan,expected_plan_sha256):
    actual_plan_sha256=plan_sha256(plan)
    if not isinstance(expected_plan_sha256,str) or actual_plan_sha256!=expected_plan_sha256:
        raise HeadEnvelopeError('Envelope differs from externally fixed plan fingerprint')
    _identity(source.get('identity'))
    if plan.get('protocol')!=PROTOCOL or source['identity']!=plan.get('identity'):raise HeadEnvelopeError('Candidate source differs from fixed envelope')
    if not isinstance(frame,np.ndarray) or frame.dtype!=np.uint8 or frame.shape!=(240,360,3) or rgb_sha(frame)!=source.get('source_camera_RGB_sha256'):raise HeadEnvelopeError('Native source camera RGB differs')
    n=source.get('ordinal')
    if type(n)!=int or not 0<=n<plan['original_image_count']:raise HeadEnvelopeError('Original source ordinal outside dialog')
    try:t=Fraction(source['source_AVI_time'])
    except (KeyError,ValueError,ZeroDivisionError,TypeError) as e:raise HeadEnvelopeError('Original rational time required') from e
    if t<0:raise HeadEnvelopeError('Invalid source time')
    box=plan.get('candidate_envelope_xyxy')
    if not isinstance(box,list) or len(box)!=4 or any(type(x)!=int for x in box):raise HeadEnvelopeError('Invalid fixed envelope')
    x1,y1,x2,y2=box
    if not 0<=x1<x2<=360 or not 0<=y1<y2<=240 or x2-x1!=y2-y1 or not 48<=x2-x1<=MAX_SIDE:raise HeadEnvelopeError('Invalid fixed envelope bounds')
    anchors=[x for x in plan['anchor_refs'] if x['ordinal']==n]
    reviewed=bool(anchors) and anchors[0]['source_camera_RGB_sha256']==rgb_sha(frame) and anchors[0]['source_AVI_time']==str(t)
    if anchors and not reviewed:raise HeadEnvelopeError('Reviewed anchor image or clock changed')
    crop=np.ascontiguousarray(frame[y1:y2,x1:x2])
    return crop,dict(protocol=PROTOCOL,fixed_plan_sha256=actual_plan_sha256,identity=source['identity'].copy(),ordinal=n,source_AVI_time=str(t),source_camera_RGB_sha256=rgb_sha(frame),candidate_envelope_xyxy=box.copy(),crop_RGB_sha256=rgb_sha(crop),this_frame_is_reviewed_anchor=reviewed,this_unreviewed_frame_head_extent_verified=False,whole_dialog_coverage_verified=False,AV_origin_verified=False,AV_alignment_verified=False,target_ROI_verified=False,training_ready=False,dispatch_allowed=False)