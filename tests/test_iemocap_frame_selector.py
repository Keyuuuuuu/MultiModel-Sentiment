import gzip,hashlib,importlib.util,json
from pathlib import Path
from fractions import Fraction
import pytest
s=importlib.util.spec_from_file_location('frame_selector',Path(__file__).resolve().parents[1]/'scripts/iemocap_frame_selector.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def timeline():
 frames=[dict(decoded_ordinal=i,relative_AVI_time_numerator=i,relative_AVI_time_denominator=10,coded_VOP_clock=i*1000,decoder_original_pts=(i+2 if i%2 else i)) for i in range(100)]
 value=dict(member='original.avi',source_sha256='a'*64,frames=frames)
 return value

def read(value=None):
 value=value or timeline();payload=gzip.compress(json.dumps(value).encode())
 return m.read_timeline(payload,expected_sha256=hashlib.sha256(payload).hexdigest(),expected_source_sha256='a'*64,expected_member='original.avi')

def choose(clock,**extra):
 args=dict(annotation_start=1,annotation_duration=4,audio_duration=4,max_seconds=3,count=16,video_offset_hypothesis=0);args.update(extra)
 return m.select_center_window(clock,**args)


def test_center_selection_uses_audited_display_times_not_original_pts():
 c=read();r=choose(c)
 assert r['audio_start_s']=='1/2' and r['video_start_s']=='3/2' and r['duration_s']=='3'
 assert all(Fraction('1.5')<=Fraction(x['source_time'])<Fraction('4.5') for x in r['source_images'])
 assert len(r['source_images'])==16 and not r['AV_alignment_verified'] and not r['training_ready']


def test_explicit_offset_changes_video_only():
 c=read();a=choose(c);b=choose(c,video_offset_hypothesis='0.2')
 assert a['audio_start_s']==b['audio_start_s'] and b['video_start_s']=='17/10'
 assert b['source_images'][0]['ordinal']-a['source_images'][0]['ordinal']==2


def test_short_clip_references_existing_images_with_recorded_repetitions():
 r=choose(read(),annotation_duration='.2',audio_duration='.2')
 assert r['unique_source_images']==2 and len(r['source_images'])==16


@pytest.mark.parametrize('key,value',[('annotation_start',-1),('annotation_duration',0),('audio_duration',0),('count',0),('count',True),('max_seconds','nan'),('video_offset_hypothesis','inf'),('annotation_start',9)])
def test_invalid_or_outside_source_window_rejected(key,value):
 with pytest.raises(m.SelectionError):choose(read(),**{key:value})


@pytest.mark.parametrize('change',['sha','source','member','ordinal','nonmonotonic','denominator','variable_period'])
def test_clock_identity_and_rational_provenance_required(change):
 v=timeline()
 if change=='source':v['source_sha256']='b'*64
 elif change=='member':v['member']='other.avi'
 elif change=='ordinal':v['frames'][5]['decoded_ordinal']=6
 elif change=='nonmonotonic':v['frames'][5]['relative_AVI_time_numerator']=3
 elif change=='denominator':v['frames'][5]['relative_AVI_time_denominator']=0
 elif change=='variable_period':v['frames'][-1]['relative_AVI_time_numerator']=100
 payload=gzip.compress(json.dumps(v).encode());digest=hashlib.sha256(payload).hexdigest()
 with pytest.raises(m.SelectionError):m.read_timeline(payload,expected_sha256='0'*64 if change=='sha' else digest,expected_source_sha256='a'*64,expected_member='original.avi')
