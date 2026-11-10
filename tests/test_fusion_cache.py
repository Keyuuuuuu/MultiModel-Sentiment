import copy
import json

import numpy as np
import pytest
import torch

from avemotion.fusion_cache import (CachedFusionDataset, collate_fusion, initialize_cache,
                                   seal_index, validate_contract, write_sample)
from avemotion.learned_fusion import LearnedFusion


def contract():
    return dict(schema_version=1,fold=0,partition='train',seed=2026,manifest_sha256='1'*64,
        split_sha256='2'*64,audio_parent=dict(experiment_id='C010',run_id='R20261019-1234abcd',
        checkpoint_sha256='3'*64,archive_manifest_sha256='4'*64),
        visual_parent=dict(experiment_id='V004',run_id='R20261019-5678abcd',checkpoint_sha256='5'*64,
        archive_manifest_sha256='6'*64),audio_dim=8,visual_dim=6,dtype='float16',
        preprocessing='reviewed_v2_eval_no_augmentation_frozen_parents',locked_selection_sha256=None)


def sample(directory,cfg,sid='1001_DFA_ANG_XX',length=5):
    rng=np.random.default_rng(1)
    return write_sample(directory,cfg,sid,0,rng.normal(size=(length,8)),np.arange(length)*.02,
                        rng.normal(size=(3,6)),np.arange(3)*.1)


def test_shared_cache_preserves_ids_masks_and_model_outputs(tmp_path):
    cfg=contract();first=sample(tmp_path,cfg);second=sample(tmp_path,cfg,'1002_DFA_ANG_XX',3)
    ids=[first['sample_id'],second['sample_id']]
    seal_index(tmp_path,cfg,[first,second],ids)
    dataset=CachedFusionDataset(tmp_path,cfg,ids);batch=collate_fusion([dataset[0],dataset[1]])
    assert batch['audio_mask'].sum(1).tolist()==[5,3]
    assert set(batch['ids'])==set(ids)
    torch.set_num_threads(1)
    for family in ('concat','gated','cross_attention'):
        model=LearnedFusion(family,audio_dim=8,visual_dim=6,dim=8,heads=2).eval()
        assert torch.isfinite(model(batch)['logits']).all()
    # Restarting extraction of identical frozen-parent output is idempotent.
    assert sample(tmp_path,cfg)==first


@pytest.mark.parametrize('fault',['parent','precision','partition','nonfinite','label','identity','payload','missing_id','duplicate_id'])
def test_changed_cache_or_evidence_is_rejected(tmp_path,fault):
    cfg=contract();r=sample(tmp_path,cfg);ids=[r['sample_id']]
    if fault in {'parent','precision','partition'}:
        changed=copy.deepcopy(cfg)
        if fault=='parent':changed['audio_parent']['checkpoint_sha256']='a'*64
        elif fault=='precision':changed['dtype']='float32'
        else:changed['partition']='val'
        with pytest.raises(ValueError):initialize_cache(tmp_path,changed)
    elif fault in {'nonfinite','label','identity'}:
        a=np.ones((2,8));label=0;sid=ids[0]
        if fault=='nonfinite':a[0,0]=np.nan
        elif fault=='label':label=6
        else:sid='../outside'
        with pytest.raises(ValueError):write_sample(tmp_path,cfg,sid,label,a,[0.,.1],np.ones((2,6)),[0.,.1])
    else:
        if fault=='payload':(tmp_path/r['file']).write_bytes(b'changed')
        elif fault=='missing_id':ids.append('missing')
        else:ids.append(ids[0])
        with pytest.raises(ValueError):seal_index(tmp_path,cfg,[r],ids)


def test_test_cache_needs_previously_locked_selection_receipt():
    cfg=contract();cfg['partition']='test'
    with pytest.raises(ValueError):validate_contract(cfg)
    cfg['locked_selection_sha256']='7'*64;validate_contract(cfg)


def test_old_cache_is_not_overwritten_by_changed_features(tmp_path):
    cfg=contract();r=sample(tmp_path,cfg);before=(tmp_path/r['file']).read_bytes()
    with pytest.raises(ValueError):
        write_sample(tmp_path,cfg,r['sample_id'],0,np.ones((5,8)),np.arange(5)*.02,np.ones((3,6)),np.arange(3)*.1)
    assert (tmp_path/r['file']).read_bytes()==before


def test_post_seal_payload_tampering_is_detected(tmp_path):
    cfg=contract();r=sample(tmp_path,cfg);seal_index(tmp_path,cfg,[r],[r['sample_id']])
    dataset=CachedFusionDataset(tmp_path,cfg,[r['sample_id']]);(tmp_path/r['file']).write_bytes(b'changed')
    with pytest.raises(ValueError):dataset[0]


def test_failed_unpublished_temporary_preserved_without_blocking_retry(tmp_path,monkeypatch):
    cfg=contract();actual=np.savez
    def failed(stream,**arrays):
        stream.write(b'interrupted payload');raise OSError('synthetic disk interruption')
    monkeypatch.setattr(np,'savez',failed)
    with pytest.raises(OSError):sample(tmp_path,cfg)
    old=list(tmp_path.glob('*.staged'));assert len(old)==1 and not list(tmp_path.glob('*.npz'))
    before=old[0].read_bytes();monkeypatch.setattr(np,'savez',actual)
    r=sample(tmp_path,cfg)
    assert (tmp_path/r['file']).is_file() and old[0].read_bytes()==before


def test_identical_parallel_publication_never_overwrites_a_sample(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    cfg=contract();initialize_cache(tmp_path,cfg)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(lambda _:sample(tmp_path,cfg),range(2)))
    assert results[0]==results[1] and len(list(tmp_path.glob('*.npz')))==1
