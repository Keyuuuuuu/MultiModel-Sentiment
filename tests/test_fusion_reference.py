"""Locked fusion uses aligned saved predictions; these synthetic scores are not results."""
import json
import numpy as np
import pytest
from test_training import synthetic_cohort
from avemotion.fusion_reference import evaluate_reference, load_predictions
from avemotion.reporting import write_predictions
from avemotion.train import load_protocol, sha256, write_json


def test_locked_reference_and_changed_recipe(tmp_path):
    _, manifest, splits = synthetic_cohort(tmp_path)
    by_id, split, part = load_protocol(manifest, splits, 0)
    classes = split['classes']
    config = dict(fold=0, seed=2026, visual_weight=.4,
                  manifest_sha256=sha256(manifest), split_sha256=sha256(splits), parents={})
    diagnostic = {'highest_validation_uar': {'visual_weight': .4, 'uar': 1.0}, 'inputs': {}}
    for branch, eid in [('audio','C009'),('visual','V001')]:
        base = tmp_path / branch
        config['parents'][branch] = dict(experiment_id=eid, relative_dir=branch, checkpoint_sha256=branch)
        for partition, location in [('val','fit/best_validation'),('test','test')]:
            (base/location).mkdir(parents=True,exist_ok=True)
            rows=[]
            for sid in reversed(part[partition]):
                label=by_id[sid]['label']
                # Deliberately wrong visual class; locked audio-majority mixture remains correct.
                prediction=label if branch=='audio' else (label+1)%6
                probabilities=np.full(6,.01); probabilities[prediction]=.95
                rows.append(dict(sample_id=sid,label=label,prediction=prediction,probabilities=probabilities.tolist()))
            write_predictions(base/location/'predictions.csv',rows,classes)
        write_json(base/'test/metrics.json',dict(fold=0,seed=2026,classes=classes,
                   checkpoint_sha256=branch,manifest_sha256=sha256(manifest),split_sha256=sha256(splits)))
        diagnostic['inputs'][eid]={'sha256':sha256(base/'fit/best_validation/predictions.csv')}
    d=tmp_path/'diagnostic.json'; write_json(d,diagnostic)
    config['validation_diagnostic_sha256']=sha256(d)
    result=evaluate_reference(config,tmp_path,manifest,splits,d,tmp_path/'output')
    assert result['test_result']['metrics']['uar']==1
    assert result['test_result']['test_used_for_weight_selection'] is False
    assert (tmp_path/'output/test/confusion_matrix.png').is_file()
    assert (tmp_path/'output/dependencies.json').is_file()
    with pytest.raises(FileExistsError):
        evaluate_reference(config,tmp_path,manifest,splits,d,tmp_path/'output')
    with pytest.raises(ValueError,match='weight differs'):
        evaluate_reference({**config,'visual_weight':.5},tmp_path,manifest,splits,d,tmp_path/'changed')


@pytest.mark.parametrize('issue',['duplicate','label','nan','argmax'])
def test_reject_invalid_parent_predictions(tmp_path,issue):
    rows=[dict(sample_id='one',label=0,prediction=0,probabilities=[.8,.2])]
    if issue=='duplicate':rows*=2
    if issue=='label':rows[0]['label']=1
    if issue=='nan':rows[0]['probabilities']=[float('nan'),.2]
    if issue=='argmax':rows[0]['prediction']=1
    path=tmp_path/'predictions.csv'; write_predictions(path,rows,['a','b'])
    with pytest.raises(ValueError):
        load_predictions(path,['a','b'],['one'],{'one':{'label':0}})
