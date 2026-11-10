import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import CLIPVisionConfig, CLIPVisionModel, WavLMConfig, WavLMModel

import avemotion.frozen_features as features
from avemotion.fusion_cache import CachedFusionDataset, collate_fusion
from avemotion.models import build_model
from avemotion.train import load_protocol
from test_training import synthetic_cohort

ROOT = Path(__file__).parents[1]


def tiny_factory(cfg, classes):
    if cfg['branch']=='audio':
        backbone=WavLMModel(WavLMConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=3,
            num_attention_heads=2,conv_dim=(8,8),conv_kernel=(10,3),conv_stride=(10,4),
            num_conv_pos_embeddings=8,num_conv_pos_embedding_groups=2,feat_extract_norm='layer',
            do_stable_layer_norm=True,apply_spec_augment=False,num_buckets=16,max_bucket_distance=32))
    else:
        backbone=CLIPVisionModel(CLIPVisionConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=2,
            num_attention_heads=2,image_size=224,patch_size=112))
    return build_model(cfg,classes,backbone=backbone)


@pytest.fixture
def registered(tmp_path):
    torch.set_num_threads(1);torch.manual_seed(2026)
    source=tmp_path/'source';source.mkdir()
    _,manifest,splits=synthetic_cohort(source)
    plan=dict(campaign_id='synthetic_campaign',seed=2026,policy_sha256='a'*64,
        manifest_sha256=features.digest_file(manifest),split_sha256=features.digest_file(splits),
        candidate_config_sha256={'configs/concat.json':'b'*64,'configs/gated.json':'c'*64},
        screening_runs=[dict(fold=f,experiment_id=e,config_sha256=h) for f in (0,2) for e,h in [('AV004','b'*64),('AV005','c'*64)]],
        parent_bindings=[])
    for fold in (0,1,2):
        _,_,part=load_protocol(manifest,splits,fold)
        pair=dict(fold=fold,sample_ids_sha256={k:features.ids_digest(part[k]) for k in ('train','val','test')},
            sample_counts={k:len(part[k]) for k in ('train','val','test')})
        for branch,eid,config_name in [('audio','C010','crema_c010_a0_ft2.json'),('visual','V004','crema_v004_temporal_ft2.json')]:
            cfg=features.read(ROOT/'configs'/config_name)
            cfg['model'].update(temporal_dim=16,temporal_heads=2,temporal_layers=1)
            cfg['training']['precision']='fp32'
            model=tiny_factory(cfg['model'],6)
            folder=tmp_path/eid/f'fold{fold}';(folder/'fit').mkdir(parents=True)
            features.write_json(folder/'fit/config.json',cfg)
            meta=dict(config=cfg,fold=fold,classes=features.CLASSES,
                manifest_sha256=plan['manifest_sha256'],split_sha256=plan['split_sha256'])
            torch.save(dict(state_dict=model.state_dict(),metadata=meta,epoch=1),folder/'fit/best.pt')
            pair[branch]=dict(experiment_id=eid,fold=fold,run_id=f'R20261019-{fold+1:08x}',output_dir=str(folder),
                checkpoint_sha256=features.digest_file(folder/'fit/best.pt'),
                config_sha256=features.digest_file(folder/'fit/config.json'),archive_manifest_sha256='d'*64)
        plan['parent_bindings'].append(pair)
    return plan,manifest,splits


def invoke(registered,out,**kw):
    plan,manifest,splits=registered
    args=dict(fold=0,partition='train',directory=out,device='cpu',precision='fp32',dtype='float16',
        batch_size=4,workers=0,dimensions=(16,16),max_seconds=60,model_factory=tiny_factory)
    args.update(kw)
    return features.extract(plan,manifest,splits,**args)


@pytest.mark.parametrize('partition,dtype',[('train','float16'),('val','float32')])
def test_real_tiny_hf_parents_cache_without_test_media_or_weight_updates(tmp_path,registered,partition,dtype):
    plan,manifest,splits=registered
    by_id,_,parts=load_protocol(manifest,splits,0)
    for sid in parts['test']:Path(by_id[sid]['prepared_path']).unlink()
    out=tmp_path/'cache';result=invoke(registered,out,partition=partition,dtype=dtype)
    assert result['samples']==len(parts[partition]) and not result['test_scores_computed']
    assert result['all_samples_online_cache_equivalent']
    contract=features.read(out/'contract.json');dataset=CachedFusionDataset(out,contract,parts[partition])
    batch=collate_fusion([dataset[0],dataset[1]])
    assert batch['audio_sequence'].shape[-1]==16 and batch['visual_sequence'].shape[-1]==16
    assert batch['audio_mask'].any(1).all() and batch['visual_mask'].any(1).all()
    for branch in ('audio','visual'):
        p=plan['parent_bindings'][0][branch]
        assert features.digest_file(Path(p['output_dir'])/'fit/best.pt')==p['checkpoint_sha256']
    assert len(list((out/'attempts').glob('*/run.log')))==1
    # Fully accepted cache is reusable even when all original media disappears.
    for sid in parts[partition]:Path(by_id[sid]['prepared_path']).unlink()
    again=invoke(registered,out,partition=partition,dtype=dtype,model_factory=lambda *a:pytest.fail('should not load parents'))
    assert again==result


def test_loaded_partial_training_parents_are_entirely_eval_and_frozen(registered):
    plan,_,_=registered
    for branch in ('audio','visual'):
        model=features.load_frozen_parent(plan['parent_bindings'][0][branch],plan,0,branch,torch.device('cpu'),tiny_factory)
        assert not any(m.training for m in model.modules())
        assert not any(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize('fault',['weight','config','fold','branch'])
def test_parent_identity_drift_is_rejected_before_feature_use(tmp_path,registered,fault):
    plan,_,_=registered;p=copy.deepcopy(plan['parent_bindings'][0]['audio'])
    if fault=='weight':
        with (Path(p['output_dir'])/'fit/best.pt').open('ab') as stream:stream.write(b'changed')
    elif fault=='config':features.write_json(Path(p['output_dir'])/'fit/config.json',{})
    elif fault=='fold':p['fold']=2
    else:p['experiment_id']='V004'
    with pytest.raises(ValueError):features.load_frozen_parent(p,plan,0,'audio',torch.device('cpu'),tiny_factory)


@pytest.mark.parametrize('fold,partition',[(0,'test'),(1,'train'),(1,'val')])
def test_test_and_confirmation_features_require_locked_validation_winner(tmp_path,registered,fold,partition):
    with pytest.raises(ValueError,match='locked validation selection'):
        invoke(registered,tmp_path/'denied',fold=fold,partition=partition)
    assert not (tmp_path/'denied').exists()


def lock(plan,path,**changes):
    body=dict(action='promote_fixed_candidate',selection_uses='validation_only',campaign_id=plan['campaign_id'],
        policy_sha256=plan['policy_sha256'],winner='AV005',candidate_config_sha256='c'*64,
        campaign_plan_content_sha256=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest())
    body.update(changes);features.write_json(path,body);return path


def test_locked_confirmation_extraction_computes_no_new_test_score(tmp_path,registered):
    selection=lock(registered[0],tmp_path/'selection.json')
    result=invoke(registered,tmp_path/'test-cache',partition='test',selection=selection)
    assert result['partition']=='test' and not result['test_scores_computed']
    assert features.read(tmp_path/'test-cache/contract.json')['locked_selection_sha256']==features.digest_file(selection)


@pytest.mark.parametrize('changes',[{'selection_uses':'test'},{'winner':'AV099'},
    {'candidate_config_sha256':'b'*64},{'campaign_plan_content_sha256':'f'*64}])
def test_forged_selection_cannot_unlock_test(tmp_path,registered,changes):
    selection=lock(registered[0],tmp_path/'bad-selection.json',**changes)
    with pytest.raises(ValueError):invoke(registered,tmp_path/'denied',partition='test',selection=selection)
    assert not (tmp_path/'denied').exists()


def test_interrupted_cache_reuses_only_verified_receipts_and_preserves_failure(tmp_path,registered,monkeypatch):
    actual=features.write_sample;calls=0
    def interrupted(*a,**kw):
        nonlocal calls
        calls+=1
        if calls==3:raise RuntimeError('synthetic disk interruption')
        return actual(*a,**kw)
    monkeypatch.setattr(features,'write_sample',interrupted)
    out=tmp_path/'cache'
    with pytest.raises(RuntimeError,match='disk interruption'):invoke(registered,out)
    assert not (out/'index.json').exists() and not (out/'extraction_receipt.json').exists()
    prior=[json.loads(line) for line in (out/'samples.jsonl').read_text().splitlines()]
    assert len(prior)==2
    saved={r['file']:(out/r['file']).read_bytes() for r in prior}
    by_id,_,_=load_protocol(registered[1],registered[2],0)
    for r in prior:Path(by_id[r['sample_id']]['prepared_path']).unlink()
    monkeypatch.setattr(features,'write_sample',actual)
    result=invoke(registered,out)
    assert result['samples']==18
    assert all((out/name).read_bytes()==payload for name,payload in saved.items())
    statuses=[features.read(p) for p in (out/'attempts').glob('*/status.json')]
    assert sorted(s['status'] for s in statuses)==['complete','failed']
    assert next(s for s in statuses if s['status']=='complete')['resumed_samples']==2


def test_false_equivalence_receipt_cannot_be_reused(tmp_path,registered):
    out=tmp_path/'cache';invoke(registered,out)
    rows=[json.loads(line) for line in (out/'samples.jsonl').read_text().splitlines()]
    rows[0]['equivalence']['audio_logit_max_abs']=1.
    (out/'samples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError,match='equivalence proof'):invoke(registered,out)


def test_false_completion_count_is_not_accepted(tmp_path,registered):
    out=tmp_path/'cache';invoke(registered,out)
    receipt=features.read(out/'extraction_receipt.json');receipt['samples']=1
    features.write_json(out/'extraction_receipt.json',receipt)
    with pytest.raises(ValueError,match='receipt changed'):invoke(registered,out)


def test_train_only_real_tiny_probe_preserves_rng_and_never_opens_test(tmp_path,registered):
    plan,manifest,splits=registered;by_id,_,part=load_protocol(manifest,splits,0)
    for sid in part['test']:Path(by_id[sid]['prepared_path']).unlink()
    before=torch.random.get_rng_state().clone()
    out=tmp_path/'probe'
    report=features.probe_extraction(plan,manifest,splits,0,out,device='cpu',precision='fp32',
        candidates=((2,0),(4,0)),sample_limit=12,max_seconds=60,model_factory=tiny_factory)
    assert report['status']=='complete' and report['partition']=='train'
    assert report['samples']==12 and report['selected']['batch_size'] in (2,4)
    assert not report['test_media_read'] and not report['test_scores_computed']
    assert torch.equal(before,torch.random.get_rng_state())
    assert not list(out.glob('**/*.pt')) and not list(out.glob('**/*.npz'))
    with pytest.raises(FileExistsError):
        features.probe_extraction(plan,manifest,splits,0,out,device='cpu',precision='fp32',model_factory=tiny_factory)


def test_probe_deadline_keeps_failure_without_selecting_unmeasured_shape(tmp_path,registered):
    plan,manifest,splits=registered;out=tmp_path/'short'
    with pytest.raises(RuntimeError,match='No bounded'):
        features.probe_extraction(plan,manifest,splits,0,out,device='cpu',precision='fp32',
            max_seconds=1e-6,model_factory=tiny_factory)
    report=features.read(out/'probe.json')
    assert report['status']=='failed' and report['selected'] is None


def test_probe_never_hides_online_cache_equivalence_failure(tmp_path,registered,monkeypatch):
    def bad(*args,**kw):raise RuntimeError('Online/quantized-cache equivalence failure')
    monkeypatch.setattr(features,'encode_batch',bad)
    plan,manifest,splits=registered;out=tmp_path/'bad'
    with pytest.raises(RuntimeError,match='equivalence'):
        features.probe_extraction(plan,manifest,splits,0,out,device='cpu',precision='fp32',
            candidates=((2,0),),model_factory=tiny_factory)
    assert features.read(out/'probe.json')['status']=='failed'


def test_safe_shape_selection_prefers_small_without_material_speedup():
    def row(size,speed,memory=10):
        return dict(status='ok',batch_size=size,workers=0,total_cuda_bytes=100,peak_reserved_bytes=memory,samples_per_second=speed)
    assert features.select_inference_execution([row(4,100),row(8,104),row(16,200,90)])['batch_size']==4
    assert features.select_inference_execution([row(4,100),row(8,106)])['batch_size']==8


@pytest.mark.parametrize('kwargs',[{'sample_limit':97},{'max_seconds':241},{'candidates':((4,0),(4,0))}])
def test_probe_rejects_unbounded_requests_before_creating_output(tmp_path,registered,kwargs):
    plan,manifest,splits=registered;out=tmp_path/'invalid'
    with pytest.raises(ValueError):features.probe_extraction(plan,manifest,splits,0,out,**kwargs)
    assert not out.exists()
