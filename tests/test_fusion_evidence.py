import copy
import json
import math
from pathlib import Path

import pytest

from avemotion import fusion_evidence as ev
from avemotion import fusion_training as ft
from avemotion.frozen_features import digest_file,write_json
from avemotion.metrics import classification_metrics
from avemotion.train import load_protocol
from test_fusion_training import campaign,configure_family,fit,prepare_test,make_cache


@pytest.mark.parametrize('family',['concat','gated','cross_attention'])
def test_saved_fit_audit_recomputes_every_epoch_and_validation_without_test(campaign,monkeypatch,family):
    c=campaign;configure_family(c,family);fit(c);spec=c['plan']['screening_runs'][0];out=Path(spec['output_dir'])/'fit'
    def no_inference(*a,**kw):pytest.fail('Collector must not perform model inference')
    monkeypatch.setattr(ft,'evaluate_model',no_inference)
    report=ev.audit_fit(c['plan'],digest_file(c['plan_path']),spec,out,c['manifest'],c['splits'])
    assert report['epochs']==4 and not report['test_artifacts_read']
    assert len(report['plots'])==3 and not any(r['actually_viewed'] for r in report['plots'])
    assert report['selection_row']['metrics']['n']==6
    assert report['selection_row']['parameters']==ft.read(out/'metadata.json')['parameters']['trainable']


@pytest.mark.parametrize('fault',['epoch_metric','lr','selection','label','probability','checkpoint','source','png','partial'])
def test_saved_corruption_is_rejected_not_repaired_or_reinferred(campaign,fault):
    c=campaign;fit(c);spec=c['plan']['screening_runs'][0];out=Path(spec['output_dir'])/'fit'
    if fault in {'epoch_metric','lr','selection'}:
        path=out/'epochs.jsonl';rows=[json.loads(r) for r in path.read_text().splitlines()]
        if fault=='epoch_metric':rows[0]['train']['uar']+=.01
        elif fault=='lr':rows[0]['lr'][0]*=2
        else:rows[0]['selected']=False
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    elif fault in {'label','probability'}:
        rows=ft.read(out/'best_validation/predictions.json')
        if fault=='label':rows[0]['label']=(rows[0]['label']+1)%6
        else:rows[0]['probabilities'][0]=2.
        write_json(out/'best_validation/predictions.json',rows)
        ft.write_predictions(out/'best_validation/predictions.csv',rows,ft.CLASSES)
    elif fault=='checkpoint':
        with (out/'best.pt').open('ab') as stream:stream.write(b'changed')
    elif fault=='source':(out/'source/avemotion/fusion_training.py').write_text('changed',encoding='utf-8')
    elif fault=='png':(out/'learning_curves.png').write_bytes(b'not a PNG')
    elif fault=='partial':
        s=ft.read(out/'fit_summary.json');s['fit_complete']=False;write_json(out/'fit_summary.json',s)
    with pytest.raises((ValueError,RuntimeError)):
        ev.audit_fit(c['plan'],digest_file(c['plan_path']),spec,out,c['manifest'],c['splits'])


def test_independent_test_audit_reads_saved_predictions_without_repeating_test(campaign,monkeypatch):
    c=campaign;args,spec=prepare_test(c);ft.evaluate_locked_fusion(**args)
    monkeypatch.setattr(ft,'evaluate_model',lambda *a,**kw:pytest.fail('No second inference'))
    report=ev.audit_test(c['plan'],digest_file(c['plan_path']),spec,args['output_dir'],c['manifest'],c['splits'],args['selection'])
    assert report['test']['samples']==6 and report['test_inference_repeated'] is False
    assert report['plots'][0]['actually_viewed'] is False


def test_selection_requires_all_runs_and_pinned_policy_before_collection(campaign):
    c=campaign;policy=c['root']/'policy.json';write_json(policy,dict(campaign_id=c['plan']['campaign_id'],
        screening=dict(promotion=dict(min_mean_uar_gain=.005,max_fold_uar_drop=.01,max_mean_f1_drop=.005,max_promoted_candidates=1))))
    with pytest.raises(ValueError,match='policy changed'):
        ev.collect_screening(c['plan_path'],digest_file(c['plan_path']),policy,c['manifest'],c['splits'],{}, {})
    c['plan']['policy_sha256']=digest_file(policy);c['plan']['validation_references']=[dict(fold=0)]
    write_json(c['plan_path'],c['plan'])
    with pytest.raises(ValueError,match='Every registered'):
        ev.collect_screening(c['plan_path'],digest_file(c['plan_path']),policy,c['manifest'],c['splits'],{}, {})


def test_six_real_synthetic_fits_are_collected_and_select_one_without_any_test(campaign):
    c=campaign;policy=c['root']/'policy.json'
    write_json(policy,dict(campaign_id=c['plan']['campaign_id'],screening=dict(promotion=dict(
        min_mean_uar_gain=.005,max_fold_uar_drop=.01,max_mean_f1_drop=.005,max_promoted_candidates=1))))
    c['plan']['policy_sha256']=digest_file(policy)
    by_id,_,parts2=load_protocol(c['manifest'],c['splits'],2)
    pair2=copy.deepcopy(c['plan']['parent_bindings'][0]);pair2['fold']=2
    for branch in ('audio','visual'):pair2[branch]['fold']=2;pair2[branch]['run_id']='R20261019-12345679'
    pair2['sample_ids_sha256']={p:ev.ids_digest(parts2[p]) for p in ('train','val','test')}
    pair2['sample_counts']={p:len(parts2[p]) for p in ('train','val','test')}
    c['plan']['parent_bindings'].append(pair2)
    for p in ('train','val'):make_cache(c['root']/('fold2_'+p),c['plan'],pair2,c['records'],parts2[p],p)
    configs={};specs=[];references=[];reference_locations={}
    for i,family in enumerate(('concat','gated','cross_attention'),4):
        config=copy.deepcopy(c['config']);config['experiment_id']=f'AV00{i}'
        config['model']['family']=family;config['training'].update(epochs=2,patience=2)
        path=c['root']/(family+'.json');write_json(path,config);configs[str(path)]=digest_file(path)
        for fold in (0,2):
            rid=f'R20261019-{i*10+fold:08x}'
            specs.append(dict(id=rid,experiment_id=config['experiment_id'],fold=fold,seed=2026,
                stage='screening_train_val_only',test_enabled=False,config_sha256=digest_file(path),config=str(path),
                output_dir=str(c['root']/'runs'/rid)))
    c['plan']['candidate_config_sha256']=configs;c['plan']['screening_runs']=specs
    for fold,parts in ((0,c['parts']),(2,parts2)):
        directory=c['root']/f'reference_fold{fold}';directory.mkdir()
        rows=[]
        for sid in parts['val']:
            label=by_id[sid]['label'];prediction=(label+1)%6;p=[.04]*6;p[prediction]=.8
            rows.append(dict(sample_id=sid,label=label,prediction=prediction,probabilities=p))
        metrics=classification_metrics([r['label'] for r in rows],[r['prediction'] for r in rows],6)
        metrics['loss']=-math.log(.04)
        write_json(directory/'metrics.json',dict(fold=fold,seed=2026,classes=ft.CLASSES,metrics=metrics,
            config=dict(experiment_id='AV003',visual_weight=.4),manifest_sha256=c['plan']['manifest_sha256'],
            split_sha256=c['plan']['split_sha256']))
        ft.write_predictions(directory/'predictions.csv',rows,ft.CLASSES)
        references.append(dict(fold=fold,metrics_sha256=digest_file(directory/'metrics.json'),
            prediction_sha256=digest_file(directory/'predictions.csv'),metrics={k:metrics[k] for k in ('n','uar','wa','macro_f1')}))
        reference_locations[str(fold)]=str(directory)
    c['plan']['validation_references']=references;write_json(c['plan_path'],c['plan'])
    locations={}
    for spec in specs:
        out=Path(spec['output_dir'])/'fit';fold=spec['fold']
        fit(c,config_path=spec['config'],run_id=spec['id'],output_dir=out,
            train_cache=c['root']/('train' if fold==0 else 'fold2_train'),
            val_cache=c['root']/('val' if fold==0 else 'fold2_val'))
        locations[spec['id']]=str(out)
    result=ev.collect_screening(c['plan_path'],digest_file(c['plan_path']),policy,c['manifest'],c['splits'],locations,reference_locations)
    assert result['action']=='promote_fixed_candidate' and result['winner'] in {'AV004','AV005','AV006'}
    assert len(result['screening_reports'])==6 and result['test_evaluations_during_screening']==0
    assert result['candidate_config_sha256'] in configs.values()
    assert not (c['root']/'test').exists() and not (c['root']/'test_claims').exists()
    decision=c['root']/'decision.json';write_json(decision,result)
    selected_spec=next(s for s in specs if s['experiment_id']==result['winner'])
    assert ft.locked_selection(c['plan'],decision,selected_spec['config_sha256'],selected_spec['experiment_id'])==digest_file(decision)
