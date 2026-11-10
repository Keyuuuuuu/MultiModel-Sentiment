import importlib.util,sys
from pathlib import Path
from fractions import Fraction
import numpy as np
import cv2
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import iemocap_head_context_stream as m
import iemocap_head_context_tracking as old

def case(n=24):
    rng=np.random.default_rng(81);first=np.zeros((240,360,3),np.uint8);first[40:136,150:246]=rng.integers(0,256,(96,96,3),dtype=np.uint8)
    frames=[cv2.warpAffine(first,np.float32([[1,0,.25*i],[0,1,0]]),(360,240)) for i in range(n)]
    ids=dict(sample_id='fixture_train',speaker='Ses03X',camera='right',source_AVI_sha256='a'*64,clock_file_sha256='b'*64,source_split_sha256='c'*64)
    ref=dict(**ids,method_development_partition='fold0_train',reference_frame_ordinal=100,reference_frame_RGB_sha256=old.rgb_sha(first),manual_head_context_xyxy=[150,40,246,136],source_contact_sheet_visually_reviewed=True)
    return frames,ids,ref

def make(n=24):
    frames,ids,ref=case(n);return frames,ids,ref,m.HeadContextStream(reference=ref,identity=ids,max_frames=n,max_seconds=30)

def push(s,f,ids,i):return s.push(f,ordinal=100+i,source_time=Fraction(100+i)*m.TICK,identity=ids)

def test_frozen_prototype_rows_exact_across_unaligned_blocks():
    frames,ids,ref,s=make();rows=[]
    for i,f in enumerate(frames):
        if i in [0,7,11,20]:
            r=s.begin_block([0,7,11,20].index(i));assert r['predictive_state_before_sha256']==r['predictive_state_after_sha256'] and not r['predictive_state_reset']
        rows.append(push(s,f,ids,i))
    expected=old.track_head_context(np.stack(frames),ordinals=list(range(100,124)),times=[str(Fraction(100+i)*m.TICK) for i in range(24)],reference=ref,identity=ids)
    assert rows==expected['frames'];summary=s.finish();assert summary['block_count']==4 and not summary['training_ready'] and not summary['dispatch_allowed']

def test_retained_arrays_are_bounded_for_thousand_frames():
    frames,ids,ref=case(2);s=m.HeadContextStream(reference=ref,identity=ids,max_frames=1000,max_seconds=30)
    for i in range(1000):
        if i%64==0:s.begin_block(i//64)
        assert push(s,frames[0],ids,i)['candidate_head_context_xyxy'] is not None
    r=s.finish();assert r['frame_count']==1000 and r['maximum_retained_array_bytes']<=87056 and not r['RGB_history_retained'] and not r['rows_history_retained']

def test_quality_failure_stops_and_does_not_reseed_or_hold():
    f,ids,ref,s=make();s.begin_block(0);push(s,f[0],ids,0);r=push(s,np.zeros_like(f[0]),ids,1)
    assert r['candidate_head_context_xyxy'] is None and s.stopped
    with pytest.raises(m.HeadStreamError):push(s,f[2],ids,2)
    with pytest.raises(m.HeadStreamError):s.begin_block(1)
    assert not s.finish()['synthetic_or_held_rectangle_fallback']

@pytest.mark.parametrize('change',['sample_id','speaker','camera','source_AVI_sha256','clock_file_sha256','source_split_sha256'])
def test_identity_change_at_boundary_is_rejected(change):
    f,ids,ref,s=make();s.begin_block(0);push(s,f[0],ids,0);s.begin_block(1);bad=ids.copy();bad[change]='different'
    with pytest.raises(m.HeadStreamError):s.push(f[1],ordinal=101,source_time=Fraction(101)*m.TICK,identity=bad)
    assert s.stopped and s.frame_count==1

@pytest.mark.parametrize('kind',['gap','replay','clock','pixels','float_pixels','wrong_shape','missing_block','block_replay','block_gap'])
def test_no_source_clock_or_first_frame_reset(kind):
    f,ids,ref,s=make()
    if kind=='missing_block':
        with pytest.raises(m.HeadStreamError):push(s,f[0],ids,0)
        return
    s.begin_block(0)
    if kind=='pixels':
        bad=f[0].copy();bad[70,170,0]^=1
        with pytest.raises(m.HeadStreamError):push(s,bad,ids,0)
        return
    push(s,f[0],ids,0)
    if kind.startswith('block_'):
        with pytest.raises(m.HeadStreamError):s.begin_block(0 if kind=='block_replay' else 2)
        return
    s.begin_block(1);ordinal=102 if kind=='gap' else (100 if kind=='replay' else 101);t='1/30' if kind=='clock' else Fraction(ordinal)*m.TICK;image=f[1].astype(np.float32) if kind=='float_pixels' else (f[1][:100] if kind=='wrong_shape' else f[1])
    with pytest.raises(m.HeadStreamError):s.push(image,ordinal=ordinal,source_time=t,identity=ids)

@pytest.mark.parametrize('key,value',[('max_frames',True),('max_frames',1),('max_frames',20001),('max_seconds',True),('max_seconds',0),('max_seconds',float('inf'))])
def test_finite_constructor_budgets(key,value):
    f,ids,ref=case();k=dict(max_frames=24,max_seconds=30);k[key]=value
    with pytest.raises(m.HeadStreamError):m.HeadContextStream(reference=ref,identity=ids,**k)

def test_frame_budget_stops_without_additional_image():
    f,ids,ref,s=make(2);s.begin_block(0);push(s,f[0],ids,0);push(s,f[1],ids,1)
    with pytest.raises(m.HeadStreamError):push(s,f[1],ids,2)
    assert s.frame_count==2 and s.first_failure['reason']=='finite_frame_budget_exhausted'

def test_real_deadline_guard_without_wait(monkeypatch):
    f,ids,ref=case();clock=[1.];monkeypatch.setattr(m.time,'monotonic',lambda:clock[0]);s=m.HeadContextStream(reference=ref,identity=ids,max_frames=24,max_seconds=1);s.begin_block(0);push(s,f[0],ids,0);clock[0]=3.
    with pytest.raises(m.HeadStreamError):push(s,f[1],ids,1)
    assert s.first_failure['reason']=='finite_time_budget_exhausted'

def test_block_capacity_is_finite_and_no_reset():
    f,ids,ref=case(2);s=m.HeadContextStream(reference=ref,identity=ids,max_frames=200,max_seconds=30);s.begin_block(0)
    for i in range(128):push(s,f[0],ids,i)
    with pytest.raises(m.HeadStreamError):push(s,f[0],ids,128)
    assert s.frame_count==128

@pytest.mark.parametrize('kind',['unreviewed','test_partition','bad_box'])
def test_constructor_reference_guard(kind):
    f,ids,ref=case()
    if kind=='unreviewed':ref['source_contact_sheet_visually_reviewed']=False
    if kind=='test_partition':ref['method_development_partition']='fold0_test'
    if kind=='bad_box':ref['manual_head_context_xyxy']=[-1,0,95,96]
    with pytest.raises(m.HeadStreamError):m.HeadContextStream(reference=ref,identity=ids,max_frames=24,max_seconds=30)