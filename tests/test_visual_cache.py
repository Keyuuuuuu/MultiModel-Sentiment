"""Cache equivalence, gradients, augmentation and fit/test isolation with tiny HF models."""
import json
from pathlib import Path

import pytest
import torch

from avemotion import train as runner
from avemotion.datasets import EmotionDataset, collate_batch
from avemotion.models import build_model
from avemotion.visual_cache import build_visual_cache, collate_features
from test_models import model_config, tiny_visual, visual_batch
from test_training import synthetic_cohort, tiny_factory


@pytest.fixture(autouse=True)
def small_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(2026)


@pytest.mark.parametrize("variant", ["v0", "v1"])
def test_cached_logits_and_all_trainable_gradients_match_online(variant):
    model = build_model(model_config("visual", variant), 4, tiny_visual())
    raw = visual_batch()
    with torch.no_grad():
        features = model.encode_frames(raw)
    cached = {k: v for k, v in raw.items() if k != "frames"}
    cached["frame_features"] = features.detach().clone()
    cached["frame_features"][~raw["frame_mask"]] = float("nan")
    online_logits = model(raw)["logits"]
    online_logits.square().sum().backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
    model.zero_grad(set_to_none=True)
    cached_logits = model(cached)["logits"]
    cached_logits.square().sum().backward()
    torch.testing.assert_close(cached_logits, online_logits, rtol=0, atol=0)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            torch.testing.assert_close(parameter.grad, grads[name], rtol=0, atol=0)
        else:
            assert parameter.grad is None


def test_cache_preserves_rng_both_views_and_works_without_opening_media(tmp_path):
    records, _, _ = synthetic_cohort(tmp_path)
    records = records[:2]
    cfg = model_config("visual", "v1")
    model = tiny_factory(cfg, 6)
    raw = collate_batch([EmotionDataset(records, "visual")[i] for i in range(2)])
    rng = torch.random.get_rng_state().clone()
    dataset, receipt = build_visual_cache(model, records, torch.device("cpu"), "fp32", True, 2, 2026)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert receipt["views_per_sample"] == 2 and receipt["test_media_read"] is False
    assert receipt["online_cached_logit_max_abs_error_first_batch_each_view"] == 0
    for view in range(2):
        batch = dict(raw)
        if view:
            batch["frames"] = raw["frames"].flip(-1)
        with torch.no_grad():
            expected = model.encode_frames(batch)
        for i in range(2):
            torch.testing.assert_close(dataset.rows[i]["views"][view], expected[i], rtol=0, atol=0)
    for row in records:
        Path(row["prepared_path"]).unlink()
    assert collate_features([dataset[0], dataset[1]])["frame_features"].shape == (2, 2, 16)


@pytest.mark.parametrize('config_name', ['crema_v002_temporal_cached.json', 'crema_v003_linear_cached.json'])
def test_cached_fit_never_opens_test_and_writes_cache_proof(tmp_path, config_name):
    _, manifest, splits = synthetic_cohort(tmp_path)
    by_id, _, parts = runner.load_protocol(manifest, splits, 0)
    for sid in parts["test"]:
        Path(by_id[sid]["prepared_path"]).unlink()
    cfg = json.loads((Path(__file__).parents[1] / 'configs' / config_name).read_text())
    cfg["model"].update(temporal_dim=16, temporal_heads=2, dropout=0.0)
    cfg["training"].update(precision="fp32", epochs=1)
    out = tmp_path / "fit"
    result = runner.run_training(cfg, manifest, splits, 0, out, model_factory=tiny_factory)
    assert result["test_evaluated"] is False
    proof = json.loads((out / "visual_feature_cache_receipt.json").read_text())
    assert proof["train"]["samples"] == 18 and proof["val"]["samples"] == 6
    assert proof["train"]["views_per_sample"] == 2 and proof["val"]["views_per_sample"] == 1
    assert (out / "source/avemotion/visual_cache.py").is_file()
    checkpoint = torch.load(out / "best.pt", weights_only=True)
    assert "visual_feature_cache" in checkpoint["metadata"]


def test_unfrozen_backbone_rejects_cached_route_and_configuration():
    cfg = model_config("visual", "v1")
    cfg.update(freeze_backbone=False, unfreeze_last_n=1)
    model = build_model(cfg, 4, tiny_visual())
    with pytest.raises(ValueError, match="trainable backbone"):
        build_visual_cache(model, [], torch.device("cpu"), "fp32", True, 2, 2026)
    raw = visual_batch()
    raw["frame_features"] = torch.zeros(2, 3, 16)
    with pytest.raises(ValueError, match="completely frozen"):
        model(raw)
    config = json.loads((Path(__file__).parents[1] / "configs/crema_v002_temporal_cached.json").read_text())
    config["model"].update(freeze_backbone=False, unfreeze_last_n=2)
    with pytest.raises(ValueError, match="completely frozen"):
        runner.validate_config(config)
