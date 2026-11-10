import importlib.util
from pathlib import Path
from fractions import Fraction
import copy
import numpy as np
import cv2
import pytest
s=importlib.util.spec_from_file_location('head_context_tracking',Path(__file__).resolve().parents[1]/'scripts/iemocap_head_context_tracking.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def case(n=12,step=.45):
    rng=np.random.default_rng(11);first=np.zeros((240,360,3),np.uint8);first[40:136,150:246]=rng.integers(0,256,(96,96,3),dtype=np.uint8)
    frames=np.stack([cv2.warpAffine(first,np.float32([[1,0,step*i],[0,1,0]]),(360,240),flags=cv2.INTER_LINEAR) for i in range(n)])
    ids=dict(sample_id='fixture_train',speaker='Ses03X',camera='right',source_AVI_sha256='a'*64,clock_file_sha256='b'*64,source_split_sha256='c'*64)
    ref=dict(**ids,method_development_partition='fold0_train',reference_frame_ordinal=100,reference_frame_RGB_sha256=m.rgb_sha(frames[0]),manual_head_context_xyxy=[150,40,246,136],source_contact_sheet_visually_reviewed=True)
    return frames,dict(ordinals=list(range(100,100+n)),times=[str(Fraction(100+i)*Fraction(100,2997)) for i in range(n)],reference=ref,identity=ids)

def test_known_translation_and_approval_flags():
    f,k=case();r=m.track_head_context(f,**k)
    assert r['first_failure'] is None and r['processed_frames']==12
    assert abs(r['frames'][-1]['candidate_head_context_xyxy'][0]-(150+.45*11))<=1
    assert all(r[x] is False for x in ['target_ROI_verified','AV_alignment_verified','training_ready','dispatch_allowed','synthetic_image_or_held_rectangle_fallback'])
    assert r['all_input_frame_RGB_sha256']==[m.rgb_sha(x) for x in f]

def test_textureless_reference_stops_without_fake_box():
    f,k=case();f[:]=0;k['reference']['reference_frame_RGB_sha256']=m.rgb_sha(f[0]);r=m.track_head_context(f,**k)
    assert r['first_failure']['reason']=='insufficient_initial_head_context_features' and r['frames'][0]['candidate_head_context_xyxy'] is None and r['unprocessed_frames']==11

def test_lost_middle_frame_stops_and_never_holds_or_reseeds():
    f,k=case();f[4]=0;r=m.track_head_context(f,**k)
    assert r['first_failure'] is not None and r['frames'][-1]['candidate_head_context_xyxy'] is None
    assert r['unprocessed_frames']>0 and not r['synthetic_image_or_held_rectangle_fallback']

@pytest.mark.parametrize('key',m.IDENTITY_KEYS)
def test_source_and_speaker_camera_identity_mismatch_rejected(key):
    f,k=case();k['reference'][key]='different'
    with pytest.raises(m.HeadReferenceError):m.track_head_context(f,**k)

@pytest.mark.parametrize('kind',['first_pixels','ordinal_gap','float_ordinal','rational_grid','test_partition','unreviewed','box_outside','non_square','float_pixels','count_bound'])
def test_invalid_provenance_or_bounded_inputs_rejected(kind):
    f,k=case()
    if kind=='first_pixels':f[0,70,170,0]^=1
    elif kind=='ordinal_gap':k['ordinals'][3]+=1
    elif kind=='float_ordinal':k['ordinals'][0]=100.
    elif kind=='rational_grid':k['times'][3]='1/30'
    elif kind=='test_partition':k['reference']['method_development_partition']='fold0_test'
    elif kind=='unreviewed':k['reference']['source_contact_sheet_visually_reviewed']=False
    elif kind=='box_outside':k['reference']['manual_head_context_xyxy']=[-1,0,95,96]
    elif kind=='non_square':k['reference']['manual_head_context_xyxy']=[150,40,246,135]
    elif kind=='float_pixels':f=f.astype(np.float32)
    elif kind=='count_bound':f=np.repeat(f[:1],301,axis=0)
    with pytest.raises(m.HeadReferenceError):m.track_head_context(f,**k)

def test_limit_larger_cumulative_motion_is_explicit_failure():
    f,k=case(n=28,step=1.2);r=m.track_head_context(f,**k)
    assert r['first_failure']['reason']=='cumulative_translation_requires_reference_review'
    assert r['frames'][-1]['candidate_head_context_xyxy'] is None