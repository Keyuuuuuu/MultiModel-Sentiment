"""CPU synthetic acceptance; no real media, cloud, network or SER results."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from avemotion import fusion_training as ft
from avemotion.frozen_features import ids_digest, make_contract, write_json, digest_file
from avemotion.fusion_cache import write_sample, seal_index
from avemotion.fusion_recovery import FusionRecovery, atomic_torch_save
from avemotion.manifest import write_manifest
from avemotion.metrics import classification_metrics
from avemotion.splits import make_splits
from avemotion.train import load_protocol


@pytest.fixture(autouse=True)
def small_cpu(): torch.set_num_threads(1)


@pytest.fixture
def campaign(tmp_path):
    records=[]
    for g in range(5):
        for label,name in enumerate(ft.CLASSES):
            records.append(dict(sample_id=f'synthetic_{g}_{label}',dataset='crema',label=label,label_name=name,
                speaker=f'actor{g}',session=f'actor{g}',group_id=f'actor{g}',
                prepared_path=str(tmp_path/'no_media_exists.npz'),prepared_sha256='e'*64))
    manifest=tmp_path/'manifest.jsonl';splits=tmp_path/'splits.json'
    write_manifest(manifest,records);write_json(splits,make_splits(records,digest_file(manifest)))
    config=dict(schema_version=1,experiment_id='AV004',dataset='CREMA-D',seed=2026,protocol='P-C-AV-5-Q2',
        campaign_id='synthetic_fusion_acceptance',
        model=dict(family='concat',audio_dim=8,visual_dim=6,dim=8,heads=2,dropout=.2,num_classes=6),
        training=dict(epochs=4,patience=4,batch_size=4,accumulation_steps=2,num_workers=0,
            learning_rate=.003,weight_decay=.001,warmup_fraction=.1,label_smoothing=.1,
            gradient_clip=1.,precision='fp32',selection_metric='uar'))
    config_path=tmp_path/'config.json';write_json(config_path,config)
    _,_,parts=load_protocol(manifest,splits,0)
    pair=dict(fold=0,sample_ids_sha256={p:ids_digest(parts[p]) for p in ('train','val','test')},
        sample_counts={p:len(parts[p]) for p in ('train','val','test')})
    for branch,eid in (('audio','C010'),('visual','V004')):
        pair[branch]=dict(experiment_id=eid,run_id='R20261019-12345678',fold=0,checkpoint_sha256='a'*64,
                          archive_manifest_sha256='b'*64,config_sha256='c'*64)
    runs=[dict(id=f'R20261019-{i:08x}',fold=0,experiment_id='AV004',seed=2026,
        stage='screening_train_val_only',config_sha256=digest_file(config_path),test_enabled=False,
        output_dir=str(tmp_path/'runs'/f'R20261019-{i:08x}')) for i in (1,2)]
    plan=dict(campaign_id=config['campaign_id'],policy_sha256='f'*64,seed=2026,
        manifest_sha256=digest_file(manifest),split_sha256=digest_file(splits),
        parent_bindings=[pair],candidate_config_sha256={'config.json':digest_file(config_path)},screening_runs=runs)
    plan_path=tmp_path/'plan.json';write_json(plan_path,plan)
    for p in ('train','val'): make_cache(tmp_path/p,plan,pair,records,parts[p],p)
    return dict(root=tmp_path,manifest=manifest,splits=splits,config=config,config_path=config_path,
                plan=plan,plan_path=plan_path,parts=parts,records=records)


def make_cache(directory,plan,pair,records,ids,part,selected=None,wrong_label=False):
    directory.mkdir(exist_ok=True);expected={r['sample_id']:r for r in records}; rng=np.random.default_rng(91)
    contract=make_contract(plan,pair,part,'float16',(8,6),selected)
    receipts=[]
    for sid in ids:
        r=expected[sid];na=5+r['label']%3;nv=2+r['label']%2
        receipts.append(write_sample(directory,contract,sid,(r['label']+1)%6 if wrong_label else r['label'],
            rng.normal(size=(na,8)).astype('float32'),np.arange(na,dtype='float32')*.02,
            rng.normal(size=(nv,6)).astype('float32'),np.arange(nv,dtype='float32')*.1))
    seal_index(directory,contract,receipts,ids)
    write_json(directory/'extraction_policy.json',dict(evidence_kind='synthetic_fixture_only_not_real_parent_equivalence'))
    write_json(directory/'extraction_receipt.json',dict(status='complete',fold=pair['fold'],partition=part,samples=len(ids),
        all_samples_online_cache_equivalent=True,test_scores_computed=False,
        contract_sha256=digest_file(directory/'contract.json'),index_sha256=digest_file(directory/'index.json'),
        extraction_policy_sha256=digest_file(directory/'extraction_policy.json')))


def configure_family(c,family):
    c['config']['model']['family']=family;write_json(c['config_path'],c['config'])
    h=digest_file(c['config_path']);c['plan']['candidate_config_sha256']={'config.json':h}
    for r in c['plan']['screening_runs']: r['config_sha256']=h
    write_json(c['plan_path'],c['plan'])


def fit(c,index=0,**kw):
    spec=c['plan']['screening_runs'][index]
    args=dict(plan_path=c['plan_path'],plan_sha256=digest_file(c['plan_path']),config_path=c['config_path'],
        run_id=spec['id'],manifest_path=c['manifest'],split_path=c['splits'],train_cache=c['root']/'train',
        val_cache=c['root']/'val',output_dir=Path(spec['output_dir'])/'fit',device='cpu',max_seconds=90,
        preload_limit_bytes=32*1024**2)
    args.update(kw)
    return ft.fit_cached_fusion(**args)


@pytest.mark.parametrize('family',['concat','gated','cross_attention'])
def test_complete_fit_has_all_epoch_logs_reports_and_no_test(campaign,family):
    c=campaign;configure_family(c,family);result=fit(c);out=Path(c['plan']['screening_runs'][0]['output_dir'])/'fit'
    assert result['fit_complete'] and result['test_evaluated'] is False and not (c['root']/'test').exists()
    rows=[json.loads(line) for line in (out/'epochs.jsonl').read_text().splitlines()]
    assert len(rows)==4 and result['best_epoch']==max(rows,key=lambda r:r['val']['uar'])['epoch']
    for row in rows:
        assert set(('loss','wa','uar','macro_f1')) <= row['train'].keys() & row['val'].keys()
        assert row['train']['samples']==18 and row['train']['optimizer_steps']==3 and row['train']['amp_skipped_steps']==0
    for name in ('run.log','epochs.csv','report.txt','learning_curves.png','learning_rate_curve.png',
                 'best.pt','last_resume.pt','metadata.json','source/avemotion/fusion_training.py',
                 'source/scripts/run_learned_fusion.py','protocol/manifest.jsonl',
                 'best_validation/predictions.json','best_validation/predictions.csv',
                 'best_validation/metrics.json','best_validation/confusion_matrix.png'):
        assert (out/name).stat().st_size > 0
    assert not list((out/'source').rglob('*.npz'))
    assert not list((out/'source').rglob('private'))
    assert 'no media augmentation' in (out/'report.txt').read_text()
    meta=ft.read(out/'metadata.json');assert len(meta['cache_receipts'])==2 and meta['parameters']['trainable']>0
    checkpoint=torch.load(out/'best.pt',weights_only=True);assert 'optimizer' not in checkpoint
    resume=torch.load(out/'last_resume.pt',weights_only=True);assert {'optimizer','scheduler','scaler','rng'} <= resume.keys()
    predictions=ft.read(out/'best_validation/predictions.json')
    calculated=classification_metrics([r['label'] for r in predictions],[r['prediction'] for r in predictions],6)
    for key in calculated:assert calculated[key]==ft.read(out/'best_validation/metrics.json')['metrics'][key]
    with pytest.raises(FileExistsError): fit(c)


def test_fit_never_requests_test_features(campaign,monkeypatch):
    real=ft.request_records;seen=[]
    def guard(*args,**kw):
        seen.append(args[4]);assert args[4] in {'train','val'}
        return real(*args,**kw)
    monkeypatch.setattr(ft,'request_records',guard);fit(campaign)
    assert seen==['train','val']


def assert_tree_equal(left,right):
    if torch.is_tensor(left):torch.testing.assert_close(left,right,rtol=0,atol=0)
    elif isinstance(left,dict):
        assert left.keys()==right.keys()
        for key in left:assert_tree_equal(left[key],right[key])
    elif isinstance(left,(tuple,list)):
        assert len(left)==len(right)
        for a,b in zip(left,right):assert_tree_equal(a,b)
    else:assert left==right


def child_registry(c,parent,resume,name='R20261019-00000003'):
    child=copy.deepcopy(parent);child.update(id=name,output_dir=str(c['root']/'runs'/name),retry_of=parent['id'],resume_sha256=digest_file(resume))
    registry=c['root']/(name+'_registry.json')
    write_json(registry,dict(campaign_id=c['plan']['campaign_id'],campaign_plan_sha256=digest_file(c['plan_path']),runs=[child]))
    return child,registry


@pytest.mark.parametrize('family',['concat','gated','cross_attention'])
def test_epoch_recovery_matches_continuous_weights_optimizer_schedule_and_rng(campaign,monkeypatch,family):
    c=campaign;configure_family(c,family);fit(c)
    reference=Path(c['plan']['screening_runs'][0]['output_dir'])/'fit'
    save=FusionRecovery.save
    def interrupted(self,path,state,run_id):
        save(self,path,state,run_id)
        if state['epoch']==1:raise RuntimeError('synthetic power interruption after complete epoch')
    monkeypatch.setattr(FusionRecovery,'save',interrupted)
    with pytest.raises(RuntimeError,match='synthetic power'):fit(c,index=1)
    parent=c['plan']['screening_runs'][1];parent_out=Path(parent['output_dir'])/'fit';resume=parent_out/'last_resume.pt'
    old_hashes={p.name:digest_file(p) for p in parent_out.iterdir() if p.is_file()}
    child,registry=child_registry(c,parent,resume)
    monkeypatch.setattr(FusionRecovery,'save',save)
    result=fit(c,run_id=child['id'],output_dir=Path(child['output_dir'])/'fit',
        run_registry=registry,registry_sha256=digest_file(registry),resume_from=resume)
    assert result['epochs_this_attempt']==3
    assert old_hashes=={p.name:digest_file(p) for p in parent_out.iterdir() if p.is_file()}
    restored=torch.load(Path(child['output_dir'])/'fit/last_resume.pt',weights_only=True)
    continuous=torch.load(reference/'last_resume.pt',weights_only=True)
    for key in ('state_dict','optimizer','scheduler','scaler','rng','identity'):
        assert_tree_equal(continuous[key],restored[key])
    for a,b in zip(continuous['training_state']['history'],restored['training_state']['history']):
        assert_tree_equal({k:v for k,v in a.items() if k!='seconds'},{k:v for k,v in b.items() if k!='seconds'})
    assert_tree_equal(continuous['training_state']['best_state'],restored['training_state']['best_state'])
    assert (Path(child['output_dir'])/'fit/resume_parent/run.log').stat().st_size>0


@pytest.mark.parametrize('fault',['plan','config','label','parent','receipt','memory'])
def test_protocol_cache_and_capacity_drift_rejected(campaign,fault):
    c=campaign;kw={}
    if fault=='plan':kw['plan_sha256']='0'*64
    elif fault=='config':
        c['config']['training']['learning_rate']*=2;write_json(c['config_path'],c['config'])
    elif fault=='label':
        alternate=c['root']/'bad_train'
        make_cache(alternate,c['plan'],c['plan']['parent_bindings'][0],c['records'],c['parts']['train'],'train',wrong_label=True)
        kw['train_cache']=alternate
    elif fault=='parent':
        contract=ft.read(c['root']/'train/contract.json');contract['audio_parent']['checkpoint_sha256']='0'*64
        write_json(c['root']/'train/contract.json',contract)
    elif fault=='receipt':
        receipt=ft.read(c['root']/'train/extraction_receipt.json');receipt['all_samples_online_cache_equivalent']=False
        write_json(c['root']/'train/extraction_receipt.json',receipt)
    elif fault=='memory':kw['preload_limit_bytes']=1
    with pytest.raises((ValueError,MemoryError)):fit(c,**kw)
    status=ft.read(Path(c['plan']['screening_runs'][0]['output_dir'])/'fit/run_status.json')
    assert status['status']=='failed'


def test_failed_atomic_save_preserves_last_complete_checkpoint(tmp_path,monkeypatch):
    path=tmp_path/'resume.pt';atomic_torch_save(path,dict(epoch=1));before=path.read_bytes()
    def failure(payload,stream):stream.write(b'incomplete');raise OSError('disk full')
    monkeypatch.setattr(torch,'save',failure)
    with pytest.raises(OSError,match='disk full'):atomic_torch_save(path,dict(epoch=2))
    assert path.read_bytes()==before and len(list(tmp_path.glob('*.staged')))==1


def test_resume_refuses_source_runtime_or_cache_drift(campaign):
    c=campaign;fit(c);parent=c['plan']['screening_runs'][0];resume=Path(parent['output_dir'])/'fit/last_resume.pt'
    payload=torch.load(resume,weights_only=True)
    payload['identity']['runtime']['source_sha256']['fusion_training.py']='0'*64
    altered=c['root']/'changed_resume.pt';atomic_torch_save(altered,payload)
    child,registry=child_registry(c,parent,altered)
    with pytest.raises(ValueError,match='source/runtime'):
        fit(c,run_id=child['id'],output_dir=Path(child['output_dir'])/'fit',run_registry=registry,
            registry_sha256=digest_file(registry),resume_from=altered)


def test_successful_recovery_is_auditable_under_original_screening_identity(campaign,monkeypatch):
    c=campaign;parent=c['plan']['screening_runs'][0];save=FusionRecovery.save
    def interrupt(self,path,state,run_id):
        save(self,path,state,run_id)
        if state['epoch']==1:raise RuntimeError('synthetic interruption')
    monkeypatch.setattr(FusionRecovery,'save',interrupt)
    with pytest.raises(RuntimeError):fit(c)
    resume=Path(parent['output_dir'])/'fit/last_resume.pt';child,registry=child_registry(c,parent,resume)
    monkeypatch.setattr(FusionRecovery,'save',save)
    fit(c,run_id=child['id'],output_dir=Path(child['output_dir'])/'fit',run_registry=registry,
        registry_sha256=digest_file(registry),resume_from=resume)
    from avemotion.research_runs import resolve_runs
    from avemotion.fusion_evidence import audit_fit
    mapped=resolve_runs(c['plan'],digest_file(c['plan_path']),registry,digest_file(registry))
    leaf=mapped[parent['id']]['spec']
    report=audit_fit(c['plan'],digest_file(c['plan_path']),leaf,Path(child['output_dir'])/'fit',c['manifest'],c['splits'])
    assert report['run_id']==child['id'] and report['fold']==parent['fold']
    assert mapped[parent['id']]['ancestry']==[parent['id'],child['id']]


def test_extra_screening_identity_without_interruption_is_rejected(campaign):
    c=campaign;child=copy.deepcopy(c['plan']['screening_runs'][0]);child.update(id='R20261019-00000003',output_dir=str(c['root']/'extra'))
    registry=c['root']/'extra_registry.json';write_json(registry,dict(campaign_id=c['plan']['campaign_id'],
        campaign_plan_sha256=digest_file(c['plan_path']),runs=[child]))
    with pytest.raises(ValueError,match='extra screening'):
        fit(c,run_id=child['id'],output_dir=Path(child['output_dir'])/'fit',run_registry=registry,registry_sha256=digest_file(registry))


def prepare_test(c):
    fit(c);fit_spec=c['plan']['screening_runs'][0];checkpoint=Path(fit_spec['output_dir'])/'fit/best.pt'
    selection=c['root']/'selection.json'
    write_json(selection,dict(action='promote_fixed_candidate',selection_uses='validation_only',
        campaign_id=c['plan']['campaign_id'],policy_sha256=c['plan']['policy_sha256'],
        campaign_plan_content_sha256=ft.content_sha(c['plan']),candidate_config_sha256=digest_file(c['config_path']),winner='AV004'))
    make_cache(c['root']/'test',c['plan'],c['plan']['parent_bindings'][0],c['records'],c['parts']['test'],'test',digest_file(selection))
    spec=copy.deepcopy(fit_spec);spec.update(id='R20261019-00000004',stage='confirmation_test',test_enabled=True,
        fit_run_id=fit_spec['id'],checkpoint_sha256=digest_file(checkpoint),output_dir=str(c['root']/'runs/R20261019-00000004'))
    registry=c['root']/'confirmation.json';write_json(registry,dict(campaign_id=c['plan']['campaign_id'],
        campaign_plan_sha256=digest_file(c['plan_path']),runs=[spec]))
    args=dict(plan_path=c['plan_path'],plan_sha256=digest_file(c['plan_path']),config_path=c['config_path'],
        run_id=spec['id'],manifest_path=c['manifest'],split_path=c['splits'],test_cache=c['root']/'test',
        checkpoint=checkpoint,checkpoint_sha256=digest_file(checkpoint),output_dir=Path(spec['output_dir'])/'test',
        selection=selection,run_registry=registry,registry_sha256=digest_file(registry),device='cpu')
    return args,spec


def test_locked_test_outputs_reports_and_cannot_be_repeated_in_another_run(campaign):
    c=campaign;args,spec=prepare_test(c);result=ft.evaluate_locked_fusion(**args)
    assert result['test_evaluated'] and result['metrics']['n']==6
    rows=ft.read(args['output_dir']/'predictions.json')
    recomputed=classification_metrics([r['label'] for r in rows],[r['prediction'] for r in rows],6)
    for key in recomputed:assert recomputed[key]==result['metrics'][key]
    for name in ('report.txt','confusion_matrix.png','predictions.csv','predictions.json','test_claim.json'):
        assert (args['output_dir']/name).stat().st_size>0
    spec.update(id='R20261019-00000005',output_dir=str(c['root']/'runs/R20261019-00000005'))
    write_json(args['run_registry'],dict(campaign_id=c['plan']['campaign_id'],campaign_plan_sha256=args['plan_sha256'],runs=[spec]))
    args.update(run_id=spec['id'],output_dir=Path(spec['output_dir'])/'test',registry_sha256=digest_file(args['run_registry']))
    with pytest.raises(FileExistsError):ft.evaluate_locked_fusion(**args)


@pytest.mark.parametrize('fault',['selection','winner','checkpoint','incomplete_fit','fit_id'])
def test_test_refuses_unlocked_or_different_checkpoint(campaign,fault):
    c=campaign;args,spec=prepare_test(c)
    if fault=='selection':args['selection']=None
    elif fault=='winner':
        lock=ft.read(args['selection']);lock['winner']='AV005';write_json(args['selection'],lock)
    elif fault=='checkpoint':args['checkpoint_sha256']='0'*64
    elif fault=='incomplete_fit':
        path=Path(args['checkpoint']).parent/'fit_summary.json';s=ft.read(path);s['fit_complete']=False;write_json(path,s)
    elif fault=='fit_id':
        spec['fit_run_id']='R20261019-00000002'
        write_json(args['run_registry'],dict(campaign_id=c['plan']['campaign_id'],campaign_plan_sha256=args['plan_sha256'],runs=[spec]))
        args['registry_sha256']=digest_file(args['run_registry'])
    with pytest.raises(ValueError):ft.evaluate_locked_fusion(**args)
    assert not list((c['root']/'test_claims').glob('*.json'))


def test_failed_test_keeps_claim_and_never_blindly_repeats_inference(campaign,monkeypatch):
    c=campaign;args,spec=prepare_test(c)
    def fail(*a,**kw):raise RuntimeError('synthetic test failure')
    monkeypatch.setattr(ft,'evaluate_model',fail)
    with pytest.raises(RuntimeError,match='synthetic test'):ft.evaluate_locked_fusion(**args)
    claim=next((c['root']/'test_claims').glob('*.json'))
    assert ft.read(claim)['status']=='failed_preserved_no_automatic_retest'
    spec.update(id='R20261019-00000005',output_dir=str(c['root']/'runs/R20261019-00000005'))
    write_json(args['run_registry'],dict(campaign_id=c['plan']['campaign_id'],campaign_plan_sha256=args['plan_sha256'],runs=[spec]))
    args.update(run_id=spec['id'],output_dir=Path(spec['output_dir'])/'test',registry_sha256=digest_file(args['run_registry']))
    with pytest.raises(FileExistsError):ft.evaluate_locked_fusion(**args)
