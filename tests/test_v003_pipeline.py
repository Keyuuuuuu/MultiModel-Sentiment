"""Exercise the new cached linear configuration through fit and separate test."""
import json
from pathlib import Path

import torch

from avemotion import train as runner
from test_training import synthetic_cohort, tiny_factory


def test_v003_checkpoint_reconstructs_and_outputs_complete_reports(tmp_path):
    torch.set_num_threads(1)
    _, manifest, splits = synthetic_cohort(tmp_path)
    cfg = json.loads((Path(__file__).parents[1] / 'configs/crema_v003_linear_cached.json').read_text())
    cfg['training'].update(precision='fp32', epochs=1)
    fit_dir, test_dir = tmp_path / 'fit', tmp_path / 'test'
    fitted = runner.run_training(cfg, manifest, splits, 0, fit_dir, model_factory=tiny_factory)
    assert fitted['test_evaluated'] is False
    tested = runner.test_checkpoint(fit_dir / 'best.pt', manifest, splits, test_dir, model_factory=tiny_factory)
    assert tested['checkpoint_sha256'] == fitted['checkpoint_sha256']
    assert tested['config']['model']['classifier_hidden_dim'] == 0
    assert tested['metrics']['n'] == 6
    assert (fit_dir / 'visual_feature_cache_receipt.json').exists()
    assert (fit_dir / 'epochs.jsonl').exists()
    assert (test_dir / 'predictions.csv').exists()
    assert (test_dir / 'report.txt').exists()
    assert list(test_dir.glob('*.png'))
