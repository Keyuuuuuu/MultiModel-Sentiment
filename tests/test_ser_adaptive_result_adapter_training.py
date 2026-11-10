"""One real output-format integration using synthetic CPU-only tiny WavLM.
No official media, download, paid GPU or benchmark result.
"""
from pathlib import Path
import importlib.util
import json
import sys
import pytest

torch=pytest.importorskip('torch')
pytest.importorskip('transformers')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import ser_adaptive_result_adapter as adapter
from ser_adaptive_batch_planner import review_result
spec=importlib.util.spec_from_file_location('existing_tiny_training_helpers',ROOT/'tests/test_training.py')
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)


def test_actual_run_training_output_is_verified_and_synthetic_cannot_drive_promotion(tmp_path):
    torch.set_num_threads(1)
    data=tmp_path/'synthetic-data';data.mkdir()
    _,manifest,splits=helper.synthetic_cohort(data)
    config=json.loads((ROOT/'configs/crema_a0.json').read_text())
    config['evidence_kind']='synthetic_offline_smoke_only'
    config['model'].update(temporal_dim=16,temporal_heads=2,temporal_layers=1,dropout=0.)
    config['training'].update(precision='fp32',batch_size=4,accumulation_steps=2,epochs=1,patience=1)
    root=tmp_path/'fit'
    helper.runner.run_training(config,manifest,splits,0,root,model_factory=helper.tiny_factory,device='cpu')
    meta=json.loads((root/'metadata.json').read_text())
    sources={p.relative_to(root).as_posix():adapter.digest(p.read_bytes()) for p in (root/'source/avemotion').glob('*.py')}
    job=dict(schema_version=1,run_id='SYNTHETIC_RESULT_ADAPTER_ONLY',experiment_id='SYNTHETIC-NOT-BENCHMARK',
        config_experiment_name=config['experiment_name'],dataset='crema',protocol=meta['protocol'],classes=meta['classes'],
        fold=0,seed=config['seed'],partition='val',fit_only=True,test_enabled=False,training_entry='avemotion.train.run_training',
        manifest_sha256=meta['manifest_sha256'],split_sha256=meta['split_sha256'],config_sha256=adapter.digest((root/'config.json').read_bytes()),
        source_files=sources,source_sha256=adapter.digest(adapter.canonical(sources)))
    snapshot=adapter.freeze_fit(root,job);result=adapter.adapt_fit(root,job,snapshot)
    adapter.write_new(tmp_path/'job.json',job);adapter.write_new(tmp_path/'snapshot.json',snapshot)
    adapter.write_new(tmp_path/'adapter_result.json',result)
    assert result['metrics']['n']==6 and result['validation_artifacts_verified']
    assert result['evidence_kind']=='synthetic_offline_smoke_only' and not result['evidence_verified']
    assert not result['scientific_promotion_allowed'] and not result['checkpoint_bytes_verified_by_adapter']
    assert not (tmp_path/'test').exists() and not result['dispatch_allowed']
    assert review_result(result)['action']=='collect_missing_evidence'
    adapter.write_new(tmp_path/'integration_receipt.json',dict(actual_training_entry='avemotion.train.run_training',
        model='synthetic tiny WavLM random weights',device='cpu',epochs=1,test_called=False,
        dataset_benchmark=False,formal_training_started=False,adapter_validation_artifacts_verified=True,
        small_artifact_count=len(snapshot['files']),scientific_promotion_allowed=False))