import importlib.util
from pathlib import Path
import copy,hashlib,json
import pytest
s=importlib.util.spec_from_file_location('camera_binding',Path(__file__).resolve().parents[1]/'scripts/iemocap_camera_binding.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def fixtures(prefix='F',suffix='M'):
 d=f'Ses05{prefix}_script02_1';speaker='Ses05'+suffix
 sample=dict(sample_id=d+'_'+suffix+'000',dataset='iemocap',dialog_id=d,speaker=speaker,session='Session5',label=1,label_name='hap')
 r=dict(dialog_id=d,mocap_wearer_dataset_speaker='Ses05'+prefix,observed_mocap_camera='left',camera_identity_mapping_verified=True,reviewed_source_previews=[{}]*5,speaker_to_camera={'Ses05'+prefix:'left','Ses05'+('M' if prefix=='F' else 'F'):'right'})
 return sample,r

@pytest.mark.parametrize('prefix,suffix,expected',[('F','F','left'),('F','M','right'),('M','F','right'),('M','M','left')])
def test_sentence_speaker_not_dialog_wearer_selects_camera(prefix,suffix,expected):
 sample,r=fixtures(prefix,suffix);assert m.camera_for_sample(sample,r)==expected

@pytest.mark.parametrize('field,value',[('speaker','Ses05F'),('session','Session4'),('dataset','cremad'),('sample_id','Ses05F_script02_1_MXX0'),('dialog_id','Ses05M_other')])
def test_raw_identity_conflicts_rejected(field,value):
 sample,r=fixtures();sample[field]=value
 with pytest.raises(m.CameraEvidenceError):m.camera_for_sample(sample,r)

@pytest.mark.parametrize('field,value',[('camera_identity_mapping_verified',False),('observed_mocap_camera','right'),('mocap_wearer_dataset_speaker','Ses05M'),('reviewed_source_previews',[{}]*4)])
def test_insufficient_identity_review_is_not_accepted(field,value):
 sample,r=fixtures();r[field]=value
 with pytest.raises(m.CameraEvidenceError):m.camera_for_sample(sample,r)


def proof():
 return dict(dialog='Ses05F_script02_1',uncorrupt=True,source_sha256='a'*64,decoded_images=5,right_Y_min=16,right_Y_max=16,right_camera_all_frames_exactly_black=False),{'Ses05F_script02_1':dict(source_sha256='a'*64,decoded_images=5)}


def test_black_luma_proof_preserves_stricter_YUV_failure():
 r,v=proof();x=m.verified_black_dialogs([r],v)[r['dialog']]
 assert x['camera']=='right' and not x['all_YUV_channels_constant_black_verified']

@pytest.mark.parametrize('field,value',[('uncorrupt',False),('source_sha256','b'*64),('decoded_images',4),('right_Y_min',15),('right_Y_max',17)])
def test_missing_full_source_pixel_proof_rejected(field,value):
 r,v=proof();r[field]=value
 with pytest.raises(m.CameraEvidenceError):m.verified_black_dialogs([r],v)


def test_inventory_retains_missing_target_as_exclusion_candidate():
 a,r=fixtures('F','F');b,_=fixtures('F','M');scan,v=proof()
 result=m.build_camera_inventory([a,b],dict(reviews=[r],missing_camera_preview_dialogs=[a['dialog_id']]),[scan],v)
 assert result['raw_samples_preserved']==2 and result['camera_unavailable_samples']==1
 assert result['samples'][0]['target_camera_available_in_reviewed_source']
 assert not result['samples'][1]['target_camera_available_in_reviewed_source']
 assert not result['common_cohort_locked'] and not result['training_ready']


def test_preview_black_observation_alone_cannot_remove_sample():
 sample,r=fixtures()
 with pytest.raises(m.CameraEvidenceError):m.build_camera_inventory([sample],dict(reviews=[r],missing_camera_preview_dialogs=[sample['dialog_id']]),[],{})


def test_duplicate_sample_rejected():
 sample,r=fixtures();scan,v=proof()
 with pytest.raises(m.CameraEvidenceError):m.build_camera_inventory([sample,sample],dict(reviews=[r],missing_camera_preview_dialogs=[sample['dialog_id']]),[scan],v)


def test_evidence_hash_checked_before_decoding():
 b=b'{"reviews": []}'
 assert m.read_bound_json(b,hashlib.sha256(b).hexdigest())==dict(reviews=[])
 with pytest.raises(m.CameraEvidenceError):m.read_bound_json(b,'0'*64)
