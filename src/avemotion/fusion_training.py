"""Registered cached-head fits and a separately locked, once-only test stage.

Fitting never loads test features or parent backbones. All cached sequences are
verified once, then bounded in host RAM to avoid per-batch NPZ hashing/decoding.
No power, SSH, automatic sweeps or cloud upload is performed by this module.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import time

import torch
from torch.utils.data import DataLoader, Dataset

from .frozen_features import CLASSES, digest_file, make_contract, read, request_records, write_json
from .fusion_cache import CachedFusionDataset, collate_fusion
from .fusion_recovery import FusionRecovery, atomic_torch_save
from .learned_fusion import FAMILIES, LearnedFusion
from .reporting import (record_run, snapshot_inputs, write_classification_report,
                        write_fit_report, write_predictions)
from .train import environment, evaluate_model, schedule, seed_everything, train_epoch
from .training_recovery import cpu_copy, preserve_parent_evidence


def content_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def locked_selection(plan, selection, config_sha, experiment_id):
    if selection is None:
        raise ValueError('Confirmation requires a locked validation-only decision')
    lock = read(selection)
    if (lock.get('action') != 'promote_fixed_candidate' or lock.get('selection_uses') != 'validation_only'
            or lock.get('campaign_id') != plan['campaign_id'] or lock.get('policy_sha256') != plan['policy_sha256']
            or lock.get('campaign_plan_content_sha256') != content_sha(plan)
            or lock.get('candidate_config_sha256') != config_sha or lock.get('winner') != experiment_id):
        raise ValueError('A different candidate/configuration/campaign was selected')
    return digest_file(selection)


def validate_config(config):
    t, m = config['training'], config['model']
    if (type(config.get('seed')) is not int or not config.get('dataset') or m['family'] not in FAMILIES
            or type(m.get('num_classes')) is not int or m['num_classes'] < 2
            or type(t.get('num_workers', 0)) is not int or t.get('num_workers', 0) < 0
            or t['selection_metric'] not in {'uar', 'macro_f1', 'wa'}):
        raise ValueError('Valid dataset, int seed, fusion family, num_classes>=2, num_workers>=0 and selection_metric required')
    for key in ('epochs','patience','batch_size','accumulation_steps'):
        if type(t[key]) is not int or t[key] < 1: raise ValueError('Invalid training count')
    for key in ('learning_rate','weight_decay','gradient_clip'):
        if not math.isfinite(t[key]) or t[key] < 0: raise ValueError('Invalid optimizer parameter')
    if (t['learning_rate'] <= 0 or t['gradient_clip'] <= 0 or not 0 <= t['warmup_fraction'] < 1
            or not 0 <= t['label_smoothing'] < 1 or t['precision'] not in {'fp32','bf16'}):
        raise ValueError('Invalid precision or optimization policy')


def registered_run(plan_path, plan_sha256, config_path, run_id, output_dir,
                   stage, run_registry=None, registry_sha256=None, selection=None):
    if digest_file(plan_path) != plan_sha256:
        raise ValueError('Immutable campaign plan SHA256 changed')
    plan = read(plan_path); config = read(config_path); cfg_sha = digest_file(config_path)
    validate_config(config)
    if (config['campaign_id'] != plan['campaign_id'] or config['seed'] != plan['seed']
            or cfg_sha not in plan['candidate_config_sha256'].values()):
        raise ValueError('Configuration is outside the pinned campaign')
    original = plan['screening_runs']; rows = list(original)
    if run_registry is not None:
        if registry_sha256 is None or digest_file(run_registry) != registry_sha256:
            raise ValueError('An exact append-only run-registry snapshot SHA256 is required')
        registry = read(run_registry)
        if registry['campaign_plan_sha256'] != plan_sha256 or registry['campaign_id'] != plan['campaign_id']:
            raise ValueError('New run registry belongs to another campaign')
        rows += registry['runs']
    if len({r['id'] for r in rows}) != len(rows): raise ValueError('Run identities cannot be reused')
    selected = [r for r in rows if r['id'] == run_id]
    if len(selected) != 1 or not re.fullmatch(r'R\d{8}-[0-9a-f]{8}', run_id):
        raise ValueError('Unique registered run identity required')
    spec = selected[0]
    if (spec['config_sha256'] != cfg_sha or spec['experiment_id'] != config['experiment_id']
            or spec['seed'] != config['seed'] or type(spec['fold']) is not int or spec['fold'] not in range(5)
            or {r['config_sha256'] for r in original if r['experiment_id']==config['experiment_id']} != {cfg_sha}):
        raise ValueError('Run/config/seed/fold differs from registration')
    if spec.get('retry_of'):
        parents = [r for r in rows if r['id']==spec['retry_of'] and r['id']!=run_id]
        if len(parents)!=1 or any(parents[0][k]!=spec[k] for k in ('config_sha256','fold','seed','stage')):
            raise ValueError('A retry must name a different registered run of the same recipe/fold')
    is_screening = spec['stage'] == 'screening_train_val_only'
    original_ids={r['id'] for r in original}
    if is_screening and run_id not in original_ids and not spec.get('retry_of'):
        raise ValueError('An extra screening run may only recover an explicitly interrupted attempt')
    expected = 'fit' if stage == 'fit' else 'test'
    if Path(output_dir).resolve() != (Path(spec['output_dir'])/expected).resolve():
        raise ValueError('Output must be the unique registered run/stage directory')
    if stage == 'fit':
        if spec['stage'] not in {'screening_train_val_only','confirmation_fit'} or spec.get('test_enabled') is not False:
            raise ValueError('Fit must remain train/val only')
        if is_screening and (selection is not None or spec['fold'] not in {r['fold'] for r in original}):
            raise ValueError('Screening has fixed folds and no test decision')
        if not is_screening and spec['fold'] in {r['fold'] for r in original} and not spec.get('retry_of'):
            raise ValueError('Confirmation must reuse the matching screening fit, not train it again')
    elif spec['stage'] != 'confirmation_test' or spec.get('test_enabled') is not True:
        raise ValueError('Test requires a separately registered confirmation run')
    selection_sha = None if is_screening else locked_selection(plan, selection, cfg_sha, spec['experiment_id'])
    return plan, config, spec, selection_sha


class MemoryFeatures(Dataset):
    def __init__(self, directory, plan, binding, records, partition, dimensions,
                 selection_sha, memory_limit):
        directory = Path(directory)
        contract = read(directory/'contract.json')
        wanted = make_contract(plan, binding, partition, contract['dtype'], dimensions, selection_sha)
        if contract != wanted: raise ValueError('Cached cohort/parents/preprocessing/selection differs')
        receipt = read(directory/'extraction_receipt.json')
        if (receipt.get('status') != 'complete' or receipt.get('fold') != binding['fold']
                or receipt.get('partition') != partition or receipt.get('samples') != len(records)
                or receipt.get('all_samples_online_cache_equivalent') is not True
                or receipt.get('test_scores_computed') is not False
                or receipt.get('index_sha256') != digest_file(directory/'index.json')
                or receipt.get('contract_sha256') != digest_file(directory/'contract.json')
                or receipt.get('extraction_policy_sha256') != digest_file(directory/'extraction_policy.json')):
            raise ValueError('Accepted complete parent-cache equivalence receipt required')
        dataset = CachedFusionDataset(directory, contract, [r['sample_id'] for r in records])
        expected = {r['sample_id']:r['label'] for r in records}
        self.rows, self.bytes = [], 0
        # Conservative disk-byte estimate prevents decoding a cache already too
        # large for this host allocation. Actual float32 tensor bytes are capped.
        if sum(r['bytes'] for r in dataset.records)*2 > memory_limit:
            raise MemoryError('Cache exceeds conservative host feature-memory allocation')
        for row in dataset:
            if row['label'] != expected[row['sample_id']]: raise ValueError('Cached label differs from reviewed manifest')
            self.bytes += sum(v.numel()*v.element_size() for v in row.values() if torch.is_tensor(v))
            if self.bytes > memory_limit: raise MemoryError('Decoded host features exceed allocation')
            self.rows.append(row)
        self.receipt = dict(partition=partition, samples=len(self.rows), decoded_float32_bytes=self.bytes,
            contract_sha256=digest_file(directory/'contract.json'), index_sha256=digest_file(directory/'index.json'),
            extraction_receipt_sha256=digest_file(directory/'extraction_receipt.json'),
            extraction_policy_sha256=digest_file(directory/'extraction_policy.json'),
            contract=contract, storage='verified once, immutable in host RAM during this fit')

    def __len__(self): return len(self.rows)
    def __getitem__(self, index): return self.rows[index]


def loader(dataset, config, shuffle, device):
    return DataLoader(dataset, batch_size=config['training']['batch_size'], shuffle=shuffle,
        num_workers=0, drop_last=False, collate_fn=collate_fusion,
        generator=torch.Generator().manual_seed(config['seed']), pin_memory=device.type=='cuda')


def public_snapshot(out, plan_path, config_path, manifest_path, split_path, registry=None, selection=None):
    snapshot_inputs(out, manifest_path, split_path)
    project = Path(__file__).resolve().parents[2]
    for relative in ('scripts/run_learned_fusion.py','scripts/cache_frozen_fusion_features.py',
                     'scripts/prepare_ser_research_campaign.py','scripts/collect_ser_research.py','configs/ser_research_campaign_v1.json',
                     'configs/ser_research_budget_v2.json','configs/ser_research_budget_v3.json','scripts/run_research_operation.py',
                     'scripts/archive_research_run.py','control_web/ops/research_campaign_remote.py'):
        path = project/relative
        if path.is_file():
            target = Path(out)/'source'/relative; target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path, target)
    for source, name in ((plan_path,'campaign_plan.json'),(config_path,'config.json'),
                         (registry,'run_registry.json'),(selection,'validation_selection.json')):
        if source is not None: shutil.copyfile(source,Path(out)/name)


def prediction_report(out, metrics, rows, fold, epoch, title):
    out = Path(out); out.mkdir(exist_ok=True)
    write_json(out/'metrics.json', dict(fold=fold, epoch=epoch, classes=CLASSES, metrics=metrics))
    write_json(out/'predictions.json', rows)
    write_predictions(out/'predictions.csv', rows, CLASSES)
    write_classification_report(out, metrics, CLASSES, title)


@record_run
def fit_cached_fusion(plan_path, plan_sha256, config_path, run_id, manifest_path, split_path,
                      train_cache, val_cache, output_dir, device='cpu', run_registry=None,
                      registry_sha256=None, selection=None, resume_from=None,
                      max_seconds=1800, preload_limit_bytes=16*1024**3):
    started = time.perf_counter()
    if not math.isfinite(max_seconds) or not 0 < max_seconds <= 19800 or preload_limit_bytes <= 0:
        raise ValueError('Finite fit deadline and host memory allocation required')
    plan, config, spec, selected_sha = registered_run(plan_path,plan_sha256,config_path,run_id,
        output_dir,'fit',run_registry,registry_sha256,selection)
    if bool(resume_from) != bool(spec.get('retry_of')):
        raise ValueError('Recovery needs a new identity and an explicit retry_of parent')
    if resume_from and digest_file(resume_from) != spec.get('resume_sha256'):
        raise ValueError('Recovery checkpoint SHA256 differs from the new run registration')
    out = Path(output_dir); public_snapshot(out,plan_path,config_path,manifest_path,split_path,run_registry,selection)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    device = torch.device(device); seed_everything(config['seed']); training = config['training']
    if device.type!='cuda' and training['precision']!='fp32': raise ValueError('CPU acceptance requires a separate registered fp32 config')
    dimensions = (config['model']['audio_dim'],config['model']['visual_dim'])
    cache_sets, receipts = [], []
    remaining_memory = preload_limit_bytes
    for partition, directory in (('train',train_cache),('val',val_cache)):
        records, binding, _ = request_records(plan,manifest_path,split_path,spec['fold'],partition,selection)
        dataset = MemoryFeatures(directory,plan,binding,records,partition,dimensions,None,remaining_memory)
        remaining_memory -= dataset.bytes; cache_sets.append(dataset); receipts.append(dataset.receipt)
    write_json(out/'cache_receipts.json', receipts)
    train_loader, val_loader = [loader(d,config,i==0,device) for i,d in enumerate(cache_sets)]
    model = LearnedFusion(**config['model']).to(device)
    env = environment()
    metadata = dict(config=config,config_sha256=digest_file(config_path),campaign_id=plan['campaign_id'],
        campaign_plan_sha256=plan_sha256,run_id=run_id,stage=spec['stage'],fold=spec['fold'],classes=CLASSES,
        manifest_sha256=plan['manifest_sha256'],split_sha256=plan['split_sha256'],
        parents={k:binding[k] for k in ('audio','visual')},cache_receipts=receipts,
        selection_sha256=selected_sha,environment=env,
        parameters=dict(total=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)),
        training_metric_mode='Online predictions during head optimization; fusion dropout active; frozen eval parent features; no media augmentation; smoothed CE',
        validation_metric_mode='eval mode; plain cross entropy; earliest strict val UAR maximum')
    write_json(out/'metadata.json',metadata); write_json(out/'environment.json',env)
    (out/'model.txt').write_text(str(model)+'\n',encoding='utf-8')
    print(json.dumps(dict(event='cached_fusion_fit',run_id=run_id,fold=spec['fold'],config=config,
                         parameters=metadata['parameters'],host_feature_bytes=preload_limit_bytes-remaining_memory)),flush=True)
    optimizer = torch.optim.AdamW(model.parameters(),lr=training['learning_rate'],weight_decay=training['weight_decay'])
    sched = schedule(optimizer,math.ceil(len(train_loader)/training['accumulation_steps'])*training['epochs'],training['warmup_fraction'])
    scaler = torch.amp.GradScaler('cuda',enabled=False)  # BF16/FP32 have no dynamic loss scaling.
    identity = {k:metadata[k] for k in ('config','campaign_plan_sha256','manifest_sha256','split_sha256','fold','classes','cache_receipts')}
    identity.update(runtime={k:env[k] for k in ('packages','cuda_runtime','gpu','source_sha256')},device_type=device.type)
    recovery = FusionRecovery(model,optimizer,sched,scaler,(train_loader,val_loader),identity,device)
    saved = dict(epoch=0,history=[],best=-math.inf,stale=0,best_epoch=-1,
                 best_val_metrics=None,best_val_rows=None,best_state=None)
    if resume_from:
        saved = recovery.restore(resume_from,spec['retry_of'])
        preserve_parent_evidence(out,resume_from)
        metadata['resume'] = dict(parent_run_id=spec['retry_of'],checkpoint_sha256=digest_file(resume_from),completed_epoch=saved['epoch'])
        write_json(out/'metadata.json',metadata)
        (out/'epochs.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in saved['history']),encoding='utf-8')
        recovery.save(out/'last_resume.pt',saved,run_id)
        atomic_torch_save(out/'best.pt',dict(state_dict=saved['best_state'],metadata=metadata,
            epoch=saved['best_epoch'],val_metrics=saved['best_val_metrics']))
        print(json.dumps(dict(event='epoch_boundary_restored',**metadata['resume'])),flush=True)
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
    paused = False
    for epoch in range(saved['epoch']+1,training['epochs']+1):
        if saved['stale'] >= training['patience']: break
        if time.perf_counter()-started >= max_seconds:
            if not saved['history']: raise TimeoutError('Fit allowance exhausted before first epoch')
            paused = True; break
        print(json.dumps(dict(event='epoch_start',epoch=epoch)),flush=True)
        tick = time.perf_counter()
        tm = train_epoch(model,train_loader,optimizer,sched,scaler,device,training)
        vm, vr = evaluate_model(model,val_loader,device,6,training['precision'])
        improved = vm['uar'] > saved['best']
        row = dict(epoch=epoch,train=tm,val=vm,seconds=time.perf_counter()-tick,
                   lr=[g['lr'] for g in optimizer.param_groups],selected=improved)
        saved['epoch']=epoch; saved['history'].append(row)
        with (out/'epochs.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n'); stream.flush(); os.fsync(stream.fileno())
        if improved:
            saved.update(best=vm['uar'],stale=0,best_epoch=epoch,best_val_metrics=vm,best_val_rows=vr,best_state=cpu_copy(model.state_dict()))
            atomic_torch_save(out/'best.pt',dict(state_dict=saved['best_state'],metadata=metadata,epoch=epoch,val_metrics=vm))
        else: saved['stale'] += 1
        recovery.save(out/'last_resume.pt',saved,run_id)
        print(json.dumps(dict(event='epoch_complete',**row,stale_epochs=saved['stale'],resume_saved=True)),flush=True)
    stop = 'time_allowance' if paused else ('early_stopping' if saved['stale']>=training['patience'] else 'max_epochs')
    result = dict(run_id=run_id,fold=spec['fold'],stage=spec['stage'],fit_complete=not paused,
        best_epoch=saved['best_epoch'],selection_metric='uar',best_validation_value=saved['best'],
        epochs_completed=saved['epoch'],epochs_this_attempt=saved['epoch']-metadata.get('resume',{}).get('completed_epoch',0),
        stop_reason=stop,stale_epochs=saved['stale'],test_evaluated=False,
        checkpoint_sha256=digest_file(out/'best.pt'),resume_sha256=digest_file(out/'last_resume.pt'),
        total_recorded_epoch_seconds=sum(r['seconds'] for r in saved['history']),attempt_seconds=time.perf_counter()-started,
        peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None)
    write_json(out/'fit_summary.json',result)
    write_fit_report(out,saved['history'],result)
    text = (out/'report.txt').read_text('utf-8').replace(
        'Training metrics use predictions collected during optimization with dropout/augmentation active.',
        'Training metrics use online head predictions with dropout active; fixed eval parent features; no media augmentation.')
    (out/'report.txt').write_text(text,encoding='utf-8')
    prediction_report(out/'best_validation',saved['best_val_metrics'],saved['best_val_rows'],
                      spec['fold'],saved['best_epoch'],f"Validation fold {spec['fold']}, epoch {saved['best_epoch']}")
    return result


@record_run
def evaluate_locked_fusion(plan_path, plan_sha256, config_path, run_id, manifest_path, split_path,
                           test_cache, checkpoint, checkpoint_sha256, output_dir, selection,
                           run_registry, registry_sha256, device='cpu', preload_limit_bytes=16*1024**3):
    plan, config, spec, selected_sha = registered_run(plan_path,plan_sha256,config_path,run_id,
        output_dir,'test',run_registry,registry_sha256,selection)
    if digest_file(checkpoint) != checkpoint_sha256 or spec.get('checkpoint_sha256') != checkpoint_sha256:
        raise ValueError('The single selected checkpoint differs from confirmation registration')
    payload = torch.load(checkpoint,map_location='cpu',weights_only=True); meta=payload['metadata']
    if (meta.get('config') != config or meta.get('fold') != spec['fold'] or meta.get('classes') != CLASSES
            or meta.get('manifest_sha256') != plan['manifest_sha256'] or meta.get('split_sha256') != plan['split_sha256']
            or meta.get('campaign_plan_sha256') != plan_sha256 or meta.get('run_id') != spec.get('fit_run_id')):
        raise ValueError('Selected head checkpoint metadata differs')
    fit_summary = read(Path(checkpoint).parent/'fit_summary.json')
    if fit_summary.get('fit_complete') is not True or fit_summary.get('checkpoint_sha256') != checkpoint_sha256:
        raise ValueError('An unfinished fit cannot enter test')
    out=Path(output_dir);public_snapshot(out,plan_path,config_path,manifest_path,split_path,run_registry,selection)
    records,binding,_ = request_records(plan,manifest_path,split_path,spec['fold'],'test',selection)
    if meta['parents'] != {k:binding[k] for k in ('audio','visual')}: raise ValueError('Confirmation parent identities differ')
    device=torch.device(device);os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');seed_everything(config['seed'])
    dataset = MemoryFeatures(test_cache,plan,binding,records,'test',
        (config['model']['audio_dim'],config['model']['visual_dim']),selected_sha,preload_limit_bytes)
    test_loader=loader(dataset,config,False,device)
    model=LearnedFusion(**config['model']).to(device);model.load_state_dict(payload['state_dict'],strict=True)
    # Key by method/protocol/fold, not the output path or serialization hash.
    # Re-serializing a checkpoint/decision cannot authorize a second test.
    key=content_sha(dict(plan=plan_sha256,config=spec['config_sha256'],fold=spec['fold'],partition='test'))
    claims=Path(plan_path).resolve().parent/'test_claims';claims.mkdir(exist_ok=True)
    claim_path=claims/(key+'.json')
    claim=dict(status='claimed_before_test_scoring',run_id=run_id,fit_run_id=spec['fit_run_id'],
        campaign_plan_sha256=plan_sha256,config_sha256=spec['config_sha256'],fold=spec['fold'],
        checkpoint_sha256=checkpoint_sha256,selection_sha256=selected_sha,
        claimed_at_utc=datetime.now(timezone.utc).isoformat(),output_dir=str(out.resolve()))
    with claim_path.open('x',encoding='utf-8') as stream:
        stream.write(json.dumps(claim,indent=2)+'\n');stream.flush();os.fsync(stream.fileno())
    write_json(out/'test_claim.json',claim)
    try:
        metrics,rows=evaluate_model(model,test_loader,device,6,config['training']['precision'])
        prediction_report(out,metrics,rows,spec['fold'],payload['epoch'],f"Locked test fold {spec['fold']}, selected epoch {payload['epoch']}")
        result=dict(run_id=run_id,fit_run_id=spec['fit_run_id'],fold=spec['fold'],seed=config['seed'],classes=CLASSES,
            selected_epoch=payload['epoch'],
            config=config,config_sha256=spec['config_sha256'],campaign_plan_sha256=plan_sha256,
            manifest_sha256=plan['manifest_sha256'],split_sha256=plan['split_sha256'],
            checkpoint_sha256=checkpoint_sha256,selection_sha256=selected_sha,metrics=metrics,
            cache_receipt=dataset.receipt,parents=meta['parents'],test_evaluated=True,
            evaluation_environment=environment(),evaluation_precision=config['training']['precision'])
        write_json(out/'metrics.json',result);write_json(out/'environment.json',result['evaluation_environment'])
        claim.update(status='completed',metrics_sha256=digest_file(out/'metrics.json'),predictions_sha256=digest_file(out/'predictions.csv'))
        write_json(claim_path,claim);write_json(out/'test_claim.json',claim)
        return result
    except BaseException as error:
        claim.update(status='failed_preserved_no_automatic_retest',error=f'{type(error).__name__}: {error}')
        write_json(claim_path,claim);write_json(out/'test_claim.json',claim)
        raise
