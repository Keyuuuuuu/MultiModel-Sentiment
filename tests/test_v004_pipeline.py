import json
from pathlib import Path
import torch
from transformers import CLIPVisionConfig, CLIPVisionModel
from avemotion import train as runner
from avemotion.models import build_model
from test_training import synthetic_cohort


def factory(config, classes):
    return build_model(config, classes, CLIPVisionModel(CLIPVisionConfig(hidden_size=16, intermediate_size=32,
                       num_hidden_layers=3, num_attention_heads=2, image_size=224, patch_size=112)))


def test_v004_partial_finetuning_fit_and_independent_test(tmp_path):
    torch.set_num_threads(1)
    _, manifest, splits = synthetic_cohort(tmp_path)
    config = json.loads((Path(__file__).parents[1]/'configs/crema_v004_temporal_ft2.json').read_text())
    config['training'].update(precision='fp32', epochs=1)
    fitted = runner.run_training(config, manifest, splits, 0, tmp_path/'fit', model_factory=factory)
    assert not fitted['test_evaluated']
    assert not (tmp_path/'fit/visual_feature_cache_receipt.json').exists()
    tested = runner.test_checkpoint(tmp_path/'fit/best.pt', manifest, splits, tmp_path/'test', model_factory=factory)
    assert tested['checkpoint_sha256'] == fitted['checkpoint_sha256']
    assert tested['config']['model']['unfreeze_last_n'] == 2
    for file in ('epochs.csv','epochs.jsonl','report.txt','learning_curves.png','learning_rate_curve.png'):
        assert (tmp_path/'fit'/file).is_file()
    for file in ('metrics.json','predictions.csv','report.txt','confusion_matrix.png'):
        assert (tmp_path/'test'/file).is_file()
