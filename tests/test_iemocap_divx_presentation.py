"""Header and provenance guards for the independent DivX timeline audit."""
import hashlib
import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('divx_timeline',Path(__file__).resolve().parents[1]/'scripts/iemocap_divx_presentation.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def pack(bits):
    bits += '0' * (-len(bits)%8)
    return int(bits,2).to_bytes(len(bits)//8,'big')


def number(value,bits):return f'{value:0{bits}b}'


def vol(*,version=2,resolution=30,shape=0,width=96,height=64,identifier=True,vbv=False):
    bits='0'+number(17,8)+str(int(identifier))
    if identifier:bits+=number(version,4)+'000'
    bits+='0001'  # square aspect
    bits+='1'+'01'+'0'+str(int(vbv))
    if vbv:bits+='0'*15+'1'+'0'*15+'1'+'0'*15+'1'+'0'*3+'0'*11+'1'+'0'*15+'1'
    bits+=number(shape,2)+'1'+number(resolution,16)+'1'+'0'
    bits+='1'+number(width,13)+'1'+number(height,13)+'1'
    return pack(bits)


def vop(kind,increment,*,modulo=0,coded=True,resolution=30):
    return m.START+b'\xb6'+pack(number(kind-1,2)+'1'*modulo+'0'+'1'+number(increment,max(1,(resolution-1).bit_length()))+'1'+str(int(coded)))


def state():
    s=m.VOPClock();s.feed(m.START+b'\x20'+vol());return s


@pytest.mark.parametrize('version,identifier,vbv',[(1,True,False),(2,True,False),(1,False,False),(2,True,True)])
def test_vol_timing_variants(version,identifier,vbv):
    r=m.parse_vol(vol(version=version,identifier=identifier,vbv=vbv))
    assert (r['version'],r['resolution'],r['increment_bits'],r['width'],r['height'])==(version,30,5,96,64)


@pytest.mark.parametrize('bad',[b'',b'\x00',vol(shape=1),vol(resolution=0),vol(width=0),vol(height=0)])
def test_invalid_or_truncated_vol_rejected(bad):
    with pytest.raises(m.HeaderError):m.parse_vol(bad)


def test_marker_bit_is_required():
    b=m.Bits(b'\0')
    with pytest.raises(m.HeaderError,match='marker'):b.marker()


def test_packed_B_and_uncoded_repeat_clock_across_second():
    s=state();s.feed(vop(1,0),1);s.feed(vop(2,28),2)
    s.feed(vop(2,0,modulo=1)+vop(3,29),3)
    s.feed(vop(2,0,coded=False),4)
    s.feed(vop(2,2)+vop(3,1),5)
    assert [r['clock'] for r in s.coded]==[0,28,30,29,32,31]
    assert s.uncoded==1
    assert [(r['packet_number'],r['byte_offset']) for r in s.coded[-2:]]==[(5,0),(5,len(vop(2,2)))]


def test_gop_time_code_applies_to_next_nonB():
    s=state();s.feed(m.START+b'\xb3'+pack(number(0,5)+number(2,6)+'1'+number(3,6)+'00'))
    s.feed(vop(1,0),1);assert s.coded[0]['clock']==123*30


def test_changing_vol_rejected():
    s=state()
    with pytest.raises(m.HeaderError,match='Changing'):s.feed(m.START+b'\x20'+vol(resolution=31))


@pytest.mark.parametrize('payload',[vop(4,0),vop(2,31),vop(2,0,modulo=61)])
def test_unsupported_vop_fails_closed(payload):
    with pytest.raises(m.HeaderError):state().feed(payload,1)


def test_vop_without_vol_rejected():
    with pytest.raises(m.HeaderError,match='before'):m.VOPClock().feed(vop(1,0))


def evidence():
    coded=[dict(clock=0,picture_type=1,packet_number=1,byte_offset=4),dict(clock=2000,picture_type=2,packet_number=3,byte_offset=0),dict(clock=1000,picture_type=3,packet_number=3,byte_offset=50)]
    frames=[dict(pts=1,dts=2,picture_type=1,corrupt=False),dict(pts=4,dts=3,picture_type=3,corrupt=False),dict(pts=3,dts=None,picture_type=2,corrupt=False)]
    return coded,frames


def test_relative_container_clock_preserves_original_B_pts_and_both_scales():
    coded,frames=evidence();r=m.match_presentation(coded,frames,3,'100/2997',30000)
    assert [f['decoder_original_pts'] for f in r['frames']]==[1,4,3]
    assert [f['coded_VOP_clock'] for f in r['frames']]==[0,1000,2000]
    assert r['codec_frame_period']=='1/30' and r['relative_AVI_frame_period']=='100/2997'
    assert r['frames'][2]['relative_AVI_time_numerator']==200
    assert all(r[k] is False for k in ['AV_origin_verified','AV_alignment_verified','target_speaker_ROI_verified','training_ready'])


@pytest.mark.parametrize('change',['missing_frame','extra_frame','duplicate_clock','nonzero_origin','clock_gap','wrong_type','corrupt','unverified_corruption'])
def test_presentation_proof_rejects_missing_or_inconsistent_evidence(change):
    coded,frames=evidence()
    if change=='missing_frame':frames.pop()
    elif change=='extra_frame':frames.append(frames[0])
    elif change=='duplicate_clock':coded[1]['clock']=1000
    elif change=='nonzero_origin':
        for c in coded:c['clock']+=1000
    elif change=='clock_gap':coded[1]['clock']=3000
    elif change=='wrong_type':frames[1]['picture_type']=2
    elif change=='corrupt':frames[0]['corrupt']=True
    else:frames[0].pop('corrupt')
    with pytest.raises(m.HeaderError):m.match_presentation(coded,frames,3,'100/2997',30000)


@pytest.mark.parametrize('which',['size','hash'])
def test_source_identity_checked_before_decoder_import(which):
    raw=b'unchanged source'
    with pytest.raises(m.HeaderError,match='size|SHA'):
        m.audit_packed_avi(raw,expected_bytes=len(raw)+(which=='size'),expected_sha256='0'*64 if which=='hash' else hashlib.sha256(raw).hexdigest())


def records(*items):return [dict(coded=c,picture_type=t,clock=k) for c,t,k in items]


def test_exact_packet_accounting_with_initial_control_and_terminal_pair():
    a=m.PackedAccounting();a.feed(records((True,1,0)),1);a.feed([],2)
    a.feed(records((True,2,2000),(True,3,1000)),3)
    assert a.expected_images(3)==3
    assert a.pending_reference_clock==2000
    a.feed(records((False,2,2000)),4)
    assert a.expected_images(4)==3
    assert a.pending_reference_clock is None
    assert a.pairs==a.uncoded_placeholders==1


@pytest.mark.parametrize('bad',[
    records((False,2,3000)),records((True,2,2000)),records((False,3,2000)),[]])
def test_pending_pair_requires_exact_matching_uncoded_source_placeholder(bad):
    a=m.PackedAccounting();a.feed(records((True,2,2000),(True,3,1000)),3)
    with pytest.raises(m.HeaderError):a.feed(bad,4)


@pytest.mark.parametrize('bad',[
    records((False,2,1000)),records((True,3,1000)),
    records((True,2,1000),(True,3,2000))])
def test_unexplained_packed_source_records_fail_closed(bad):
    with pytest.raises(m.HeaderError):m.PackedAccounting().feed(bad,3)


def test_fully_decoded_images_need_not_equal_AVI_packet_slots():
    coded,frames=evidence()
    # Four source packet slots: I,7f,P+B,N-VOP -> three coded images.
    a=m.PackedAccounting();a.feed(records((True,1,0)),1);a.feed([],2)
    a.feed(records((True,2,2000),(True,3,1000)),3);a.feed(records((False,2,2000)),4)
    expected=a.expected_images(4)
    r=m.match_presentation(coded,frames,expected,'100/2997',30000)
    assert len(r['frames'])==3 and not r['training_ready']
