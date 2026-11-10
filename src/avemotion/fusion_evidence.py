"""Audit saved cached-fusion outputs and select from validation evidence only.

No model inference, feature payloads or test artifacts are used by screening collection.
Original numbers remain separate from metrics recomputed from saved predictions.
PNG structure/hash checks are explicitly not a human/agent visual review.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np
import torch

from .frozen_features import CLASSES, digest_file, ids_digest, read, request_records
from .fusion_training import content_sha, locked_selection
from .learned_fusion import LearnedFusion
from .metrics import classification_metrics
from .research_policy import select_validation
from .research_runs import resolve_runs


def _close(actual,wanted,label,tolerance=1e-8):
    if isinstance(wanted,(int,float,list)):
        a,b=np.asarray(actual),np.asarray(wanted)
        if a.shape!=b.shape or not np.isfinite(a).all() or not np.allclose(a,b,rtol=0,atol=tolerance):
            raise ValueError(f'Saved {label} differs from independent recomputation')
    elif actual!=wanted:raise ValueError(f'Saved {label} differs')


def predictions_from_csv(path):
    with Path(path).open(newline='',encoding='utf-8') as stream:
        reader=csv.DictReader(stream)
        if reader.fieldnames != ['sample_id','label','prediction',*[f'p_{c}' for c in CLASSES]]:
            raise ValueError('Prediction schema or class order changed')
        return [dict(sample_id=r['sample_id'],label=int(r['label']),prediction=int(r['prediction']),
                     probabilities=[float(r['p_'+c]) for c in CLASSES]) for r in reader]


def audit_predictions(csv_path,records,original,json_path=None):
    rows=predictions_from_csv(csv_path);expected={r['sample_id']:r['label'] for r in records}
    if len(rows)!=len(expected) or {r['sample_id'] for r in rows}!=set(expected):
        raise ValueError('Prediction IDs are duplicate, incomplete or from a different partition')
    if json_path is not None:
        if read(json_path)!=rows:raise ValueError('Prediction JSON and CSV disagree')
    for row in rows:
        p=np.asarray(row['probabilities'],dtype=np.float64)
        if (p.shape!=(6,) or not np.isfinite(p).all() or (p<0).any() or (p>1).any()
                or not np.isclose(p.sum(),1,rtol=0,atol=2e-6)
                or row['prediction']!=int(p.argmax()) or row['label']!=expected[row['sample_id']]):
            raise ValueError('Prediction probabilities/argmax/manifest labels disagree')
    recomputed=classification_metrics([r['label'] for r in rows],[r['prediction'] for r in rows],6)
    # Match FP32 plain CE to stored float32 softmax probabilities; not training's
    # label-smoothed loss. Underflow must be diagnosed, not silently clamped.
    true_prob=np.array([r['probabilities'][r['label']] for r in rows])
    if (true_prob<=0).any():raise ValueError('True-class softmax underflow prevents independent CE audit')
    recomputed['loss']=float(-np.log(true_prob).mean())
    for key in recomputed:_close(original[key],recomputed[key],key,1e-6 if key=='loss' else 1e-10)
    return dict(raw_metrics=original,recomputed_metrics=recomputed,samples=len(rows),
                sample_ids_sha256=ids_digest(expected),predictions_sha256=digest_file(csv_path),
                labels_probabilities_argmax_verified=True)


def png_receipt(path):
    path=Path(path)
    with path.open('rb') as stream:header=stream.read(24)
    if len(header)!=24 or header[:8]!=b'\x89PNG\r\n\x1a\n' or header[12:16]!=b'IHDR':
        raise ValueError('Missing or invalid PNG structure')
    width,height=struct.unpack('>II',header[16:24])
    if min(width,height)<100:raise ValueError('Unexpectedly small plot')
    return dict(file=str(path),bytes=path.stat().st_size,sha256=digest_file(path),width=width,height=height,
                structure_checked=True,actually_viewed=False)


def audit_fit(plan,plan_sha256,spec,directory,manifest,splits):
    out=Path(directory);config=read(out/'config.json');meta=read(out/'metadata.json');summary=read(out/'fit_summary.json')
    if digest_file(out/'config.json')!=spec['config_sha256'] or meta['config']!=config:
        raise ValueError('Saved config SHA256 or checkpoint metadata differs')
    if (meta['run_id']!=spec['id'] or meta['fold']!=spec['fold'] or meta['stage']!=spec['stage']
            or meta['classes']!=CLASSES or meta['campaign_plan_sha256']!=plan_sha256
            or meta['config_sha256']!=spec['config_sha256']
            or meta['manifest_sha256']!=plan['manifest_sha256'] or meta['split_sha256']!=plan['split_sha256']):
        raise ValueError('Saved training identity/protocol differs')
    if spec.get('retry_of') and (meta.get('resume',{}).get('parent_run_id')!=spec['retry_of']
            or meta['resume'].get('checkpoint_sha256')!=spec['resume_sha256']
            or not (out/'resume_parent/evidence_manifest.json').is_file()):
        raise ValueError('Recovered output lacks exact parent/checkpoint/evidence ancestry')
    if (summary.get('fit_complete') is not True or summary.get('test_evaluated') is not False
            or read(out/'run_status.json')['status']!='completed'):
        raise ValueError('Incomplete/failed fits cannot be used for promotion')
    train_records,binding,_=request_records(plan,manifest,splits,spec['fold'],'train')
    val_records,_,_=request_records(plan,manifest,splits,spec['fold'],'val')
    if meta['parents']!={k:binding[k] for k in ('audio','visual')}:raise ValueError('Saved parents differ')
    if digest_file(out/'protocol/manifest.jsonl')!=plan['manifest_sha256'] or digest_file(out/'protocol/splits.json')!=plan['split_sha256']:
        raise ValueError('Protocol source snapshot changed')
    for name,h in meta['environment']['source_sha256'].items():
        if Path(name).name!=name or digest_file(out/'source/avemotion'/name)!=h:
            raise ValueError('Training source snapshot changed')
    history=[json.loads(r) for r in (out/'epochs.jsonl').read_text('utf-8').splitlines()]
    t=config['training'];n=len(history);best=summary['best_epoch']
    if not 1<=n<=t['epochs'] or [r['epoch'] for r in history]!=list(range(1,n+1)) or n!=summary['epochs_completed']:
        raise ValueError('Incomplete or inconsistent epoch history')
    earliest=max(history,key=lambda r:r['val']['uar'])['epoch']
    if best!=earliest or summary['best_validation_value']!=history[best-1]['val']['uar']:
        raise ValueError('Best epoch is not the earliest strict validation UAR maximum')
    steps_per_epoch=math.ceil(math.ceil(len(train_records)/t['batch_size'])/t['accumulation_steps'])
    total=steps_per_epoch*t['epochs'];warmup=int(total*t['warmup_fraction']);steps=0;high=-math.inf;stale=0
    for row in history:
        for partition,records in (('train',train_records),('val',val_records)):
            m=row[partition];cm=np.asarray(m['confusion_matrix'])
            if cm.shape!=(6,6) or (cm<0).any() or not np.equal(cm,np.floor(cm)).all() or int(cm.sum())!=len(records):
                raise ValueError('Epoch confusion/sample counts are invalid')
            ys,ps=np.repeat(np.arange(6),cm.sum(1).astype(int)),[]
            for counts in cm:ps.extend(np.repeat(np.arange(6),counts.astype(int)).tolist())
            recomputed=classification_metrics(ys,ps,6)
            _close(m['support'],np.bincount([r['label'] for r in records],minlength=6).tolist(),'manifest class support',0)
            for key in recomputed:_close(m[key],recomputed[key],f'epoch {row["epoch"]} {partition} {key}',1e-10)
            if not math.isfinite(m['loss']) or m['loss']<0:raise ValueError('Invalid epoch loss')
        train=row['train']
        if (train['samples']!=len(train_records) or type(train['optimizer_steps']) is not int
                or type(train['amp_skipped_steps']) is not int or min(train['optimizer_steps'],train['amp_skipped_steps'])<0
                or train['optimizer_steps']+train['amp_skipped_steps']!=steps_per_epoch):
            raise ValueError('Optimizer step/AMP accounting differs')
        steps+=train['optimizer_steps']
        factor=(steps+1)/max(1,warmup) if steps<warmup else .5*(1+math.cos(math.pi*min(1,(steps-warmup)/max(1,total-warmup))))
        _close(row['lr'],[t['learning_rate']*factor],'learning rate',1e-12)
        improved=row['val']['uar']>high
        if row['selected']!=improved or not math.isfinite(row['seconds']) or row['seconds']<=0:
            raise ValueError('Selection marker or timing is invalid')
        if improved:high=row['val']['uar'];stale=0
        else:stale+=1
        if stale>=t['patience'] and row['epoch']!=n:raise ValueError('Training continued past early stopping')
    if (summary['stale_epochs']!=stale or summary['stop_reason']!=('early_stopping' if stale>=t['patience'] else 'max_epochs')
            or (stale<t['patience'] and n!=t['epochs'])):
        raise ValueError('Fit stop reason is inconsistent')
    _close(summary['total_recorded_epoch_seconds'],sum(r['seconds'] for r in history),'fit timing',1e-8)
    if digest_file(out/'best.pt')!=summary['checkpoint_sha256'] or digest_file(out/'last_resume.pt')!=summary['resume_sha256']:
        raise ValueError('Head/recovery checkpoint hash changed')
    checkpoint=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
    if checkpoint['epoch']!=best or checkpoint['val_metrics']!=history[best-1]['val'] or checkpoint['metadata']!=meta:
        raise ValueError('Best checkpoint identity/epoch/validation differs')
    # State dicts include physical-time frequency buffers. Count actual
    # parameters, never buffers, and strictly check the small head's schema.
    with torch.random.fork_rng(devices=[]):
        head=LearnedFusion(**config['model'])
    head.load_state_dict(checkpoint['state_dict'],strict=True)
    parameters=sum(p.numel() for p in head.parameters())
    if meta['parameters']['total']!=parameters or meta['parameters']['trainable']!=parameters:
        raise ValueError('Head parameter accounting differs')
    vm=read(out/'best_validation/metrics.json')
    if vm['metrics']!=history[best-1]['val'] or vm['epoch']!=best or vm['fold']!=spec['fold'] or vm['classes']!=CLASSES:
        raise ValueError('Best validation report differs from selected epoch')
    verified=audit_predictions(out/'best_validation/predictions.csv',val_records,vm['metrics'],out/'best_validation/predictions.json')
    plots=[png_receipt(out/p) for p in ('learning_curves.png','learning_rate_curve.png','best_validation/confusion_matrix.png')]
    protocol_sha=content_sha(dict(manifest=plan['manifest_sha256'],splits=plan['split_sha256']))
    row=dict(experiment_id=spec['experiment_id'],fold=spec['fold'],split='val',parameters=parameters,
        fit_seconds=sum(r['seconds'] for r in history),protocol_sha256=protocol_sha,
        validation_ids_sha256=binding['sample_ids_sha256']['val'],config_sha256=spec['config_sha256'],
        metrics={k:verified['recomputed_metrics'][k] for k in ('n','uar','wa','macro_f1')})
    return dict(run_id=spec['id'],fold=spec['fold'],epochs=n,best_epoch=best,
        raw_fit_summary=summary,validation=verified,selection_row=row,plots=plots,
        original_metrics_preserved=True,test_artifacts_read=False)


def audit_reference(plan,reference,directory,manifest,splits):
    out=Path(directory)
    if digest_file(out/'metrics.json')!=reference['metrics_sha256'] or digest_file(out/'predictions.csv')!=reference['prediction_sha256']:
        raise ValueError('Pinned AV003 validation reference changed')
    raw=read(out/'metrics.json');records,binding,_=request_records(plan,manifest,splits,reference['fold'],'val')
    if (raw['classes']!=CLASSES or raw['fold']!=reference['fold'] or raw['seed']!=plan['seed']
            or raw['config']['experiment_id']!='AV003' or raw['manifest_sha256']!=plan['manifest_sha256']
            or raw['split_sha256']!=plan['split_sha256']):
        raise ValueError('Reference validation protocol differs')
    checked=audit_predictions(out/'predictions.csv',records,raw['metrics'])
    for key,value in reference['metrics'].items():_close(raw['metrics'][key],value,'reference '+key,1e-12)
    return dict(experiment_id='AV003',fold=reference['fold'],split='val',
        metrics={k:checked['recomputed_metrics'][k] for k in ('n','uar','wa','macro_f1')},
        parameters=0,fit_seconds=0.,protocol_sha256=content_sha(dict(manifest=plan['manifest_sha256'],splits=plan['split_sha256'])),
        validation_ids_sha256=binding['sample_ids_sha256']['val'],config_sha256=content_sha(raw['config']))


def collect_screening(plan_path,plan_sha256,policy_path,manifest,splits,run_locations,reference_locations,
                      run_registry=None,registry_sha256=None):
    if digest_file(plan_path)!=plan_sha256:raise ValueError('Campaign plan SHA256 changed')
    plan=read(plan_path);specs=plan['screening_runs']
    if digest_file(policy_path)!=plan['policy_sha256']:raise ValueError('Registered promotion policy changed')
    policy=read(policy_path)
    if policy['campaign_id']!=plan['campaign_id']:raise ValueError('Promotion policy belongs to another campaign')
    p=policy['screening']['promotion']
    promotion={k:p[k] for k in ('min_mean_uar_gain','max_fold_uar_drop','max_mean_f1_drop')}
    if p['max_promoted_candidates']!=1:raise ValueError('Only one fixed candidate may enter confirmation')
    refs=plan.get('validation_references')
    if not isinstance(refs,list) or not refs:raise ValueError('Registered validation references are required')
    if set(run_locations)!={r['id'] for r in specs} or set(reference_locations)!={str(r['fold']) for r in refs}:
        raise ValueError('Every registered screening run and validation reference must be collected')
    effective=resolve_runs(plan,plan_sha256,run_registry,registry_sha256)
    reports=[]
    for root in specs:
        mapping=effective[root['id']]
        report=audit_fit(plan,plan_sha256,mapping['spec'],run_locations[root['id']],manifest,splits)
        report.update(screening_root_run_id=root['id'],attempt_ancestry=mapping['ancestry'])
        reports.append(report)
    references=[audit_reference(plan,r,reference_locations[str(r['fold'])],manifest,splits) for r in refs]
    decision=select_validation([r['selection_row'] for r in reports],references,
        sorted({r['experiment_id'] for r in specs}),folds=tuple(sorted({r['fold'] for r in specs})),**promotion)
    hashes={r['config_sha256'] for r in specs if r['experiment_id']==decision['winner']}
    decision.update(campaign_id=plan['campaign_id'],policy_sha256=plan['policy_sha256'],
        campaign_plan_sha256=plan_sha256,campaign_plan_content_sha256=content_sha(plan),
        candidate_config_sha256=next(iter(hashes)) if hashes else None,
        screening_reports=reports,reference_rows=references,actual_plot_review_pending=True)
    return decision


def audit_test(plan,plan_sha256,spec,directory,manifest,splits,selection):
    """Read an already completed independent test; never performs inference."""
    out=Path(directory);raw=read(out/'metrics.json');claim=read(out/'test_claim.json')
    config=read(out/'config.json')
    selected_sha=locked_selection(plan,selection,spec['config_sha256'],spec['experiment_id'])
    if (spec['stage']!='confirmation_test' or spec.get('test_enabled') is not True
            or raw['run_id']!=spec['id'] or raw['fit_run_id']!=spec['fit_run_id']
            or raw['fold']!=spec['fold'] or raw['seed']!=plan['seed'] or raw['classes']!=CLASSES
            or raw['config']!=config or digest_file(out/'config.json')!=spec['config_sha256']
            or raw['campaign_plan_sha256']!=plan_sha256 or raw['selection_sha256']!=selected_sha
            or raw['checkpoint_sha256']!=spec['checkpoint_sha256'] or raw['test_evaluated'] is not True
            or raw['manifest_sha256']!=plan['manifest_sha256'] or raw['split_sha256']!=plan['split_sha256']
            or type(raw['selected_epoch']) is not int or raw['selected_epoch']<1
            or read(out/'run_status.json')['status']!='completed'):
        raise ValueError('Saved independent test identity differs')
    if (claim['status']!='completed' or claim['run_id']!=spec['id']
            or claim['checkpoint_sha256']!=spec['checkpoint_sha256']
            or claim['metrics_sha256']!=digest_file(out/'metrics.json')
            or claim['predictions_sha256']!=digest_file(out/'predictions.csv')):
        raise ValueError('Once-only test claim is incomplete or inconsistent')
    records,binding,_=request_records(plan,manifest,splits,spec['fold'],'test',selection)
    if raw['parents']!={k:binding[k] for k in ('audio','visual')}:raise ValueError('Test parent identities differ')
    checked=audit_predictions(out/'predictions.csv',records,raw['metrics'],out/'predictions.json')
    return dict(run_id=spec['id'],fold=spec['fold'],selected_epoch=raw['selected_epoch'],
        test=checked,plots=[png_receipt(out/'confusion_matrix.png')],test_inference_repeated=False)
