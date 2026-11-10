from pathlib import Path
import io,wave,hashlib,importlib.util
import numpy as np
import pytest
s=importlib.util.spec_from_file_location('audio_only',Path(__file__).resolve().parents[1]/'scripts/prepare_iemocap_audio_only.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def fixture(seconds=4,channels=1,rate=16000):
 b=io.BytesIO()
 with wave.open(b,'wb') as w:
  w.setnchannels(channels);w.setsampwidth(2);w.setframerate(rate)
  w.writeframes(np.arange(round(seconds*rate)*channels,dtype=np.int16).tobytes())
 raw=b.getvalue();name='IEMOCAP_full_release/Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F000.wav'
 r=dict(sample_id='Ses01F_impro01_F000',audio_member=name,duration_s=seconds)
 e=dict(path=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
 return raw,r,e


def test_actual_center_source_samples_and_no_fake_visual_input(tmp_path):
 raw,r,e=fixture();out=m.prepare_audio_bytes(raw,r,e,tmp_path,'/original/audio')
 with np.load(tmp_path/(r['sample_id']+'.npz'),allow_pickle=False) as z:
  expected=np.arange(64000,dtype=np.int16).astype(np.float32)[8000:56000]/32768.
  assert np.array_equal(z['audio'],expected) and set(z.files)=={'audio','sample_rate','metadata_json'}
 assert out['preparation']['first_source_sample']==8000 and not out['eligible_as_paired_AV_parent']


@pytest.mark.parametrize('failure',['sha','path','size','id','duration'])
def test_source_or_protocol_conflict_refused(tmp_path,failure):
 raw,r,e=fixture()
 if failure=='sha':e['sha256']='0'*64
 elif failure=='path':r['audio_member']='other.wav'
 elif failure=='size':e['bytes']+=1
 elif failure=='id':r['sample_id']='../bad'
 else:r['duration_s']=5
 with pytest.raises(ValueError):m.prepare_audio_bytes(raw,r,e,tmp_path,'/original/audio')
 assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('channels,rate',[(2,16000),(1,8000)])
def test_no_channel_mixing_or_implicit_resampling(tmp_path,channels,rate):
 raw,r,e=fixture(channels=channels,rate=rate)
 with pytest.raises(ValueError):m.prepare_audio_bytes(raw,r,e,tmp_path,'/original/audio')


def test_short_source_keeps_real_samples_and_frozen_destination(tmp_path):
 raw,r,e=fixture(seconds=.3);a=m.prepare_audio_bytes(raw,r,e,tmp_path,'/original/audio')
 assert a['preparation']['first_source_sample']==0
 with pytest.raises(FileExistsError):m.prepare_audio_bytes(raw,r,e,tmp_path,'/original/audio')


def test_too_short_source_is_explicit_failure(tmp_path):
 raw,r,e=fixture(seconds=.05)
 with pytest.raises(ValueError):m.prepare_audio_bytes(raw,r,e,tmp_path,'/original/audio')


@pytest.mark.parametrize('sid',['Ses01F_../../escape_F000','Ses01F_bad\\path_F000','Ses01F_bad.name_F000'])
def test_qualified_prefix_cannot_escape_output_directory(tmp_path,sid):
 raw,r,e=fixture();r['sample_id']=sid
 with pytest.raises(ValueError):m.prepare_audio_bytes(raw,r,e,tmp_path,'/original/audio')
 assert not list(tmp_path.iterdir())


def test_audio_member_basename_must_match_original_sample_ID(tmp_path):
 raw,r,e=fixture();r['sample_id']='Ses01F_impro01_F001'
 with pytest.raises(ValueError):m.prepare_audio_bytes(raw,r,e,tmp_path,'/original/audio')
