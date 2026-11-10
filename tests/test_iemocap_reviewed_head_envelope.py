import sys
from pathlib import Path
from fractions import Fraction
import copy
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import iemocap_reviewed_head_envelope as m

def case():
    ids=dict(dataset='IEMOCAP',dialog_id='fixture_train',speaker='Ses04F',camera='left',source_AVI_sha256='a'*64,clock_file_sha256='b'*64,source_split_sha256='c'*64,camera_binding_sha256='d'*64)
    image=np.arange(240*360*3,dtype=np.uint8).reshape(240,360,3);anchors=[]
    for i,f in enumerate(m.ANCHOR_FRACTIONS):
        n=int(999*f);anchors.append(dict(identity=ids.copy(),ordinal=n,source_AVI_time=str(Fraction(n)*Fraction(100,2997)),camera_RGB=image.copy(),source_camera_RGB_sha256=m.rgb_sha(image),manual_head_context_xyxy=[170-i,30+i,240+i,110+i],development_partition='fold0_train',manual_source_head_context_reviewed=True,other_person_inside_annotated_context=False,source_head_clipped_by_camera=False))
    return ids,image,anchors

def build():
    ids,image,anchors=case();return ids,image,anchors,m.build_reviewed_envelope(anchors,identity=ids,original_image_count=1000)

def test_envelope_contains_all_anchors_and_exact_native_crop():
    ids,image,anchors,p=build();x1,y1,x2,y2=p['candidate_envelope_xyxy'];assert x2-x1==y2-y1
    assert all(x1+8<=a['manual_head_context_xyxy'][0] and y1+8<=a['manual_head_context_xyxy'][1] and a['manual_head_context_xyxy'][2]+8<=x2 and a['manual_head_context_xyxy'][3]+8<=y2 for a in anchors)
    a=anchors[0];crop,r=m.crop_envelope_candidate(image,source={k:a[k] for k in ['identity','ordinal','source_AVI_time','source_camera_RGB_sha256']},plan=p,expected_plan_sha256=m.plan_sha256(p))
    assert np.array_equal(crop,image[y1:y2,x1:x2]) and r['this_frame_is_reviewed_anchor'] and not r['training_ready'] and not p['dispatch_allowed']

def test_unreviewed_frame_is_not_silently_certified():
    ids,image,anchors,p=build();crop,r=m.crop_envelope_candidate(image,source=dict(identity=ids,ordinal=101,source_AVI_time='10100/2997',source_camera_RGB_sha256=m.rgb_sha(image)),plan=p,expected_plan_sha256=m.plan_sha256(p))
    assert not r['this_frame_is_reviewed_anchor'] and not r['this_unreviewed_frame_head_extent_verified'] and not r['target_ROI_verified']

@pytest.mark.parametrize('change',['identity','ordinal','pixels','unreviewed','test_partition','other_person','source_clipped','bounds','count','missing_time'])
def test_invalid_source_or_manual_evidence_rejected(change):
    ids,image,a=case();count=1000
    if change=='identity':a[2]['identity']['speaker']='Ses04M'
    elif change=='ordinal':a[2]['ordinal']+=1
    elif change=='pixels':a[2]['camera_RGB'][0,0,0]^=1
    elif change=='unreviewed':a[2]['manual_source_head_context_reviewed']=False
    elif change=='test_partition':a[2]['development_partition']='fold0_test'
    elif change=='other_person':a[2]['other_person_inside_annotated_context']=True
    elif change=='source_clipped':a[2]['source_head_clipped_by_camera']=True
    elif change=='bounds':a[2]['manual_head_context_xyxy']=[-1,20,70,100]
    elif change=='count':count=True
    elif change=='missing_time':del a[2]['source_AVI_time']
    with pytest.raises(m.HeadEnvelopeError):m.build_reviewed_envelope(a,identity=ids,original_image_count=count)

@pytest.mark.parametrize('kind',['too_wide','edge_margin'])
def test_envelope_does_not_clip_or_relax_for_bad_span(kind):
    ids,image,a=case()
    if kind=='too_wide':a[0]['manual_head_context_xyxy']=[10,10,50,90];a[-1]['manual_head_context_xyxy']=[280,90,350,180]
    else:a[0]['manual_head_context_xyxy']=[0,30,50,110]
    with pytest.raises(m.HeadEnvelopeError):m.build_reviewed_envelope(a,identity=ids,original_image_count=1000)

@pytest.mark.parametrize('kind',['identity','pixels','ordinal','time','plan_bounds'])
def test_candidate_cannot_change_source_or_geometry(kind):
    ids,image,a,p=build();fixed_sha=m.plan_sha256(p);source={k:a[0][k] for k in ['identity','ordinal','source_AVI_time','source_camera_RGB_sha256']};source['identity']=source['identity'].copy()
    if kind=='identity':source['identity']['camera']='right'
    elif kind=='pixels':image=image.copy();image[0,0,0]^=1
    elif kind=='ordinal':source['ordinal']=True
    elif kind=='time':source['source_AVI_time']='-1'
    elif kind=='plan_bounds':p['candidate_envelope_xyxy']=[160,40,264,144]
    with pytest.raises(m.HeadEnvelopeError):m.crop_envelope_candidate(image,source=source,plan=p,expected_plan_sha256=fixed_sha)

def test_plan_fingerprint_ignores_dictionary_order_and_requires_original_plan():
    ids,image,a,p=build();fixed=m.plan_sha256(p);reordered=dict(reversed(list(p.items())));assert m.plan_sha256(reordered)==fixed
    changed=copy.deepcopy(p);changed['spatial_margin_px']=9
    with pytest.raises(m.HeadEnvelopeError):m.crop_envelope_candidate(image,source={k:a[0][k] for k in ['identity','ordinal','source_AVI_time','source_camera_RGB_sha256']},plan=changed,expected_plan_sha256=fixed)
