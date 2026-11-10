"""Standalone loader tests; transforms only, no model/fit/test evaluation."""
from pathlib import Path
import copy,hashlib,json,sys
import numpy as np
import pytest,torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src')]
import avemotion_lossless_dataset as loader
from avemotion_lossless_frames import pack_frames,FORMAT
from avemotion.datasets import EmotionDataset,collate_batch

@pytest.fixture
def prepared(tmp_path):
    yy,xx=np.indices((224,224))
    frames=np.stack([np.stack([(xx+50*i)%256,(yy+7*i)%256,np.full_like(xx,20+i*40)],axis=-1).astype(np.uint8) for i in range(3)])
    audio=np.linspace(-.7,.5,6400,dtype=np.float32)
    times=np.asarray([0,.1,.2],dtype=np.float32);mask=np.asarray([True,True,True])
    metadata=dict(sample_id='SYNTH_IO_ONLY',diagnostic_only=False,label=2,fixture=True)
    fields=dict(audio=audio,sample_rate=np.asarray(16000),frame_mask=mask,frame_times_s=times,
        metadata_json=np.asarray(json.dumps(metadata)),**pack_frames(frames))
    target=tmp_path/'synthetic_png.npz';np.savez_compressed(target,**fields)
    legacy=tmp_path/'synthetic_rgb.npz';np.savez_compressed(legacy,audio=audio,sample_rate=16000,frames=frames,frame_mask=mask,frame_times_s=times)
    row=dict(sample_id='SYNTH_IO_ONLY',label=2,prepared_path=str(target),prepared_bytes=target.stat().st_size,
        prepared_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),prepared_storage_format=FORMAT,preparation=metadata)
    def save(value):
        np.savez_compressed(target,**value);row.update(prepared_bytes=target.stat().st_size,prepared_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    return row,fields,legacy,save

@pytest.mark.parametrize('modality',['audio','visual'])
@pytest.mark.parametrize('training',[False,True])
def test_exact_inputs_match_immutable_legacy_loader_for_both_modalities_and_seeded_flip(prepared,modality,training):
    row,fields,legacy,save=prepared
    ref=dict(row,prepared_path=str(legacy))
    for seed in [0,1,2026]:
        torch.manual_seed(seed);old=EmotionDataset([ref],modality,training)[0]
        torch.manual_seed(seed);new=loader.LosslessEmotionDataset([row],modality,training)[0]
        assert set(old)==set(new)
        for key in old:
            if isinstance(old[key],torch.Tensor):assert torch.equal(old[key],new[key])
            else:assert old[key]==new[key]
        assert torch.equal(collate_batch([old,old])['labels'],collate_batch([new,new])['labels'])

@pytest.mark.parametrize('kind',['missing','unknown','legacy','diagnostic'])
def test_candidate_legacy_or_unlisted_fields_do_not_become_production_data(prepared,kind):
    row,fields,legacy,save=prepared;fields=dict(fields)
    if kind=='missing':fields.pop('frame_png_offsets')
    elif kind=='unknown':fields['unexpected']=np.asarray([1])
    elif kind=='legacy':
        row.update(prepared_path=str(legacy),prepared_bytes=legacy.stat().st_size,prepared_sha256=hashlib.sha256(legacy.read_bytes()).hexdigest())
    else:
        fields={('candidate_audio' if k=='audio' else k):v for k,v in fields.items()}
    if kind!='legacy':save(fields)
    with pytest.raises(ValueError):loader.LosslessEmotionDataset([row],'visual')[0]

@pytest.mark.parametrize('kind',['rate_bool','rate','meta_id','meta_diagnostic','meta_row','mask_dtype','mask_all_false','times_nan','times_order','times_negative','audio_nan','audio_dtype','PNG_byte'])
def test_changed_schema_or_source_metadata_is_rejected_even_with_matching_transport_SHA(prepared,kind):
    row,fields,legacy,save=prepared;fields={k:v.copy() for k,v in fields.items()};modality='audio' if kind.startswith('audio') else 'visual'
    if kind=='rate_bool':fields['sample_rate']=np.asarray(True)
    elif kind=='rate':fields['sample_rate']=np.asarray(8000)
    elif kind.startswith('meta'):
        meta=json.loads(str(fields['metadata_json'].item()))
        if kind=='meta_id':meta['sample_id']='SOME_OTHER_RECORD'
        elif kind=='meta_diagnostic':meta['diagnostic_only']=True
        else:meta['fixture']='changed'
        fields['metadata_json']=np.asarray(json.dumps(meta))
    elif kind=='mask_dtype':fields['frame_mask']=fields['frame_mask'].astype(np.uint8)
    elif kind=='mask_all_false':fields['frame_mask'][:]=False
    elif kind=='times_nan':fields['frame_times_s'][0]=np.nan
    elif kind=='times_order':fields['frame_times_s'][1]=-1
    elif kind=='times_negative':fields['frame_times_s']-=1
    elif kind=='audio_nan':fields['audio'][0]=np.nan
    elif kind=='audio_dtype':fields['audio']=fields['audio'].astype(np.float64)
    else:fields['frame_png_bytes'][40]^=1
    save(fields)
    with pytest.raises((ValueError,loader.FrameBankError)):loader.LosslessEmotionDataset([row],modality)[0]

@pytest.mark.parametrize('kind',['hash','size','diagnostic','format','file_bound'])
def test_explicit_stable_manifest_hash_size_and_format_required(prepared,kind,monkeypatch):
    row,fields,legacy,save=prepared
    if kind=='hash':row['prepared_sha256']='f'*64
    elif kind=='size':row['prepared_bytes']+=1
    elif kind=='diagnostic':row['diagnostic_only']=True
    elif kind=='format':row['prepared_storage_format']='legacy'
    else:monkeypatch.setattr(loader,'MAX_NPZ_BYTES',100)
    with pytest.raises(ValueError):loader.LosslessEmotionDataset([row],'visual')[0]

def test_bounded_NPY_expansion_checked_before_numpy_load(prepared,monkeypatch):
    row,fields,legacy,save=prepared;monkeypatch.setattr(loader,'MAX_MEMBER_BYTES',128)
    monkeypatch.setattr(loader.np,'load',lambda *a,**k:pytest.fail('No NPY allocation before declared member bound'))
    with pytest.raises(ValueError):loader.LosslessEmotionDataset([row],'visual')[0]

def test_loader_does_not_mutate_source_bytes_or_arrays(prepared):
    row,fields,legacy,save=prepared;raw=Path(row['prepared_path']).read_bytes();before={k:v.copy() for k,v in fields.items()}
    loader.LosslessEmotionDataset([row],'audio')[0];loader.LosslessEmotionDataset([row],'visual',True)[0]
    assert Path(row['prepared_path']).read_bytes()==raw
    for key in fields:assert np.array_equal(fields[key],before[key])

def test_real_diagnostic_candidate_is_rejected_without_renaming_its_fields_or_marking_ready():
    path=ROOT/'control_web/.local/iemocap_lossless_storage_probe_20261104R1/Ses01F_impro01_F000_scale1_diagnostic_pngbank.npz'
    if not path.is_file():
        pytest.skip('The optional local IEMOCAP diagnostic fixture is absent')
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    row=dict(sample_id='Ses01F_impro01_F000',label=0,prepared_path=str(path),prepared_bytes=path.stat().st_size,
        prepared_sha256=before,prepared_storage_format=FORMAT)
    with pytest.raises(ValueError):loader.LosslessEmotionDataset([row],'visual')[0]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before

def test_forged_huge_NPY_shape_is_rejected_before_allocation(prepared,monkeypatch):
    import io,zipfile
    row,fields,legacy,save=prepared;target=Path(row['prepared_path'])
    with zipfile.ZipFile(target) as z:contents={name:z.read(name) for name in z.namelist()}
    header=io.BytesIO()
    np.lib.format.write_array_header_1_0(header,dict(descr=np.dtype(np.float32).str,fortran_order=False,shape=(10**14,)))
    contents['audio.npy']=header.getvalue()
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,content in contents.items():z.writestr(name,content)
    row.update(prepared_bytes=target.stat().st_size,prepared_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    monkeypatch.setattr(loader.np,'load',lambda *a,**k:pytest.fail('No array allocation for forged NPY shape'))
    with pytest.raises(ValueError,match='before any array allocation'):
        loader.LosslessEmotionDataset([row],'visual')[0]
