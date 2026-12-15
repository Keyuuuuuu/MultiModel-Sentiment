"""Offline tests use tiny random HF backbones, never downloaded checkpoints."""
from copy import deepcopy

import pytest
import torch
from transformers import CLIPVisionConfig, CLIPVisionModel, WavLMConfig, WavLMModel

from avemotion.models import AttentiveStatsPool, build_model, masked_stats


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(23)
    torch.set_num_threads(1)


def tiny_audio():
    config = WavLMConfig(hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                         intermediate_size=32, conv_dim=(8, 8), conv_stride=(2, 2),
                         conv_kernel=(3, 3), num_conv_pos_embeddings=8,
                         num_conv_pos_embedding_groups=2, feat_extract_norm="layer",
                         do_stable_layer_norm=True, apply_spec_augment=False,
                         hidden_dropout=0.1, attention_dropout=0.1, layerdrop=0.1,
                         num_buckets=16, max_bucket_distance=32)
    return WavLMModel(config)


def tiny_visual():
    return CLIPVisionModel(CLIPVisionConfig(hidden_size=16, intermediate_size=32,
                                          num_hidden_layers=2, num_attention_heads=2,
                                          image_size=16, patch_size=8, attention_dropout=0.1))


def model_config(branch, variant):
    return {"branch": branch, "variant": variant, "temporal_dim": 16,
            "temporal_heads": 2, "temporal_layers": 1, "pooling_queries": 2,
            "dropout": 0.0, "freeze_backbone": variant != "a1",
            "unfreeze_last_n": 1 if variant == "a1" else 0}


def audio_batch():
    mask = torch.arange(80)[None] < torch.tensor([80, 52])[:, None]
    return {"audio": torch.randn(2, 80).masked_fill(~mask, 0), "audio_mask": mask}


def visual_batch():
    return {"frames": torch.randn(2, 3, 3, 16, 16),
            "frame_mask": torch.tensor([[True, True, True], [True, True, False]]),
            "frame_times_s": torch.tensor([[0.0, 0.2, 0.5], [0.0, 0.4, 0.0]])}


@pytest.mark.parametrize("branch,variant", [("audio", "a0"), ("audio", "a1"),
                                          ("visual", "v0"), ("visual", "v1")])
def test_forward_backward_freezing_and_groups(branch, variant):
    model = build_model(model_config(branch, variant), 4,
                        tiny_audio() if branch == "audio" else tiny_visual())
    model.train()
    batch = audio_batch() if branch == "audio" else visual_batch()
    output = model(batch)
    assert output["logits"].shape == (2, 4)
    assert output["sequence"].shape[:2] == output["mask"].shape
    assert (output["sequence"][~output["mask"]] == 0).all()
    torch.nn.functional.cross_entropy(output["logits"], torch.tensor([0, 3])).backward()
    assert not model.backbone.training
    for name, p in model.backbone.named_parameters():
        if not p.requires_grad:
            assert p.grad is None, name
    if variant == "a1":
        assert not model.backbone.encoder.layers[0].training
        assert model.backbone.encoder.layers[-1].training
        assert any(p.grad is not None for p in model.backbone.encoder.layers[-1].parameters())
    else:
        assert not any(p.requires_grad for p in model.backbone.parameters())
    if branch == "audio":
        assert model.layer_mix_logits.grad is not None
    groups = model.optimizer_groups(1e-5, 1e-4, 1e-3, 0.01)
    grouped = [id(p) for group in groups for p in group["params"]]
    assert len(grouped) == len(set(grouped))
    assert set(grouped) == {id(p) for p in model.parameters() if p.requires_grad}


@pytest.mark.parametrize("branch,variant", [("audio", "a0"), ("audio", "a1"),
                                          ("visual", "v0"), ("visual", "v1")])
def test_padding_does_not_change_predictions(branch, variant):
    model = build_model(model_config(branch, variant), 4,
                        tiny_audio() if branch == "audio" else tiny_visual()).eval()
    if branch == "audio":
        batch = audio_batch()
        single = {"audio": batch["audio"][1:2, :52], "audio_mask": batch["audio_mask"][1:2, :52]}
        batch["audio"][1, 52:] = float("nan")
    else:
        batch = visual_batch()
        single = {k: v[1:2, :2] for k, v in batch.items()}
        batch["frames"][1, 2] = float("nan")
        batch["frame_times_s"][1, 2] = float("nan")
    with torch.no_grad():
        expected = model(single)["logits"][0]
        actual = model(batch)["logits"][1]
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("branch", ["audio", "visual"])
def test_empty_masks_rejected(branch):
    model = build_model(model_config(branch, "a0" if branch == "audio" else "v0"), 4,
                        tiny_audio() if branch == "audio" else tiny_visual())
    batch = audio_batch() if branch == "audio" else visual_batch()
    batch["audio_mask" if branch == "audio" else "frame_mask"][0] = False
    with pytest.raises(ValueError, match="no valid"):
        model(batch)


def test_audio_holes_and_too_short_rejected():
    model = build_model(model_config("audio", "a0"), 4, tiny_audio())
    batch = audio_batch()
    batch["audio_mask"][0, 3] = False
    with pytest.raises(ValueError, match="contiguous"):
        model(batch)
    with pytest.raises(ValueError, match="shorter"):
        model({"audio": torch.ones(1, 2), "audio_mask": torch.ones(1, 2, dtype=torch.bool)})


def test_population_stats_and_attention_mask():
    values = torch.tensor([[[1.0, 2.0], [3.0, 6.0], [float("nan"), float("nan")]]])
    mask = torch.tensor([[True, True, False]])
    torch.testing.assert_close(masked_stats(values, mask), torch.tensor([[2.0, 4.0, 1.0, 2.0]]))
    pool = AttentiveStatsPool(2, queries=2)
    with torch.no_grad():
        pool.queries.zero_()
    torch.testing.assert_close(pool(values, mask), torch.tensor([[2.0, 4.0, 1.0, 2.0] * 2]))


def test_visual_partial_unfreeze_and_policy_errors():
    from avemotion.models import _clip_encoder_layers

    config = model_config("visual", "v1") | {"freeze_backbone": False, "unfreeze_last_n": 1}
    model = build_model(config, 4, tiny_visual()).train()
    layers = _clip_encoder_layers(model.backbone)
    assert not layers[0].training and layers[1].training
    model(visual_batch())["logits"].sum().backward()
    assert any(p.grad is not None for p in layers[1].parameters())
    with pytest.raises(ValueError, match="requires unfreeze"):
        build_model(config | {"freeze_backbone": True}, 4, tiny_visual())


@pytest.mark.parametrize("variant,frozen", [("a0", False), ("a1", True)])
def test_audio_topology_and_freezing_are_independent(variant, frozen):
    config = model_config("audio", variant) | {
        "freeze_backbone": frozen, "unfreeze_last_n": 0 if frozen else 1}
    model = build_model(config, 4, tiny_audio()).train()
    model(audio_batch())["logits"].square().sum().backward()
    assert model.backbone_frozen == frozen
    assert any(p.grad is not None for p in model.backbone.parameters()) == (not frozen)
    assert (hasattr(model, "temporal")) == (variant == "a1")


def test_checkpoint_revision_must_be_pinned_before_network_call():
    with pytest.raises(ValueError, match="commit SHA"):
        build_model({"branch": "visual", "revision": "main"}, 4)


def test_visual_default_classifier_preserves_legacy_state_dict():
    backbone = tiny_visual()
    config = model_config("visual", "v0")
    torch.manual_seed(71)
    default = build_model(config, 4, deepcopy(backbone))
    torch.manual_seed(71)
    explicit = build_model(config | {"classifier_hidden_dim": 512}, 4, deepcopy(backbone))
    assert [type(layer) for layer in default.classifier] == [
        torch.nn.Linear, torch.nn.LayerNorm, torch.nn.GELU, torch.nn.Dropout, torch.nn.Linear]
    assert default.classifier[0].in_features == 16
    assert default.classifier[0].out_features == 512
    assert default.classifier[4].in_features == 512
    assert default.state_dict().keys() == explicit.state_dict().keys()
    for name, value in default.state_dict().items():
        torch.testing.assert_close(value, explicit.state_dict()[name], atol=0, rtol=0)


def test_visual_linear_classifier_gradients_freezing_and_parameter_groups():
    config = model_config("visual", "v0") | {"classifier_hidden_dim": 0}
    model = build_model(config, 4, tiny_visual()).train()
    assert [type(layer) for layer in model.classifier] == [
        torch.nn.LayerNorm, torch.nn.Dropout, torch.nn.Linear]
    assert sum(p.numel() for p in model.classifier.parameters()) == 2 * 16 + 16 * 4 + 4
    output = model(visual_batch())
    torch.nn.functional.cross_entropy(output["logits"], torch.tensor([0, 3])).backward()
    assert model.backbone_frozen and not model.backbone.training
    assert not any(p.requires_grad or p.grad is not None for p in model.backbone.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.classifier.parameters())
    assert model.classifier[2].weight.grad.abs().sum() > 0
    groups = model.optimizer_groups(1e-5, 1e-4, 1e-3, 0.01)
    grouped = [id(p) for group in groups for p in group["params"]]
    assert len(grouped) == len(set(grouped))
    assert set(grouped) == {id(p) for p in model.classifier.parameters()}
    for group in groups:
        assert group["lr"] == 1e-4
        assert group["group_name"].startswith("head_")
        if group["weight_decay"]:
            assert {id(p) for p in group["params"]} == {id(model.classifier[2].weight)}
            assert group["weight_decay"] == 0.01


def test_visual_linear_cached_and_online_paths_are_equivalent():
    config = model_config("visual", "v0") | {"classifier_hidden_dim": 0}
    model = build_model(config, 4, tiny_visual()).eval()
    batch = visual_batch()
    batch["frames"][1, 2] = float("nan")
    with torch.no_grad():
        features = model.encode_frames(batch)
        cached = {"frame_features": features, "frame_mask": batch["frame_mask"]}
        online = model(batch)
        result = model(cached)
    torch.testing.assert_close(result["logits"], online["logits"], atol=0, rtol=0)
    assert (result["sequence"][~result["mask"]] == 0).all()
    model.train()
    model(cached)["logits"].square().sum().backward()
    assert model.classifier[2].weight.grad is not None
    assert all(p.grad is None for p in model.backbone.parameters())


@pytest.mark.parametrize("hidden_dim", [-1, 1.5, True, "0", None])
def test_visual_classifier_rejects_invalid_hidden_dimensions(hidden_dim):
    config = model_config("visual", "v0") | {"classifier_hidden_dim": hidden_dim}
    with pytest.raises(ValueError, match="classifier_hidden_dim"):
        build_model(config, 4, tiny_visual())


def test_visual_explicit_positive_hidden_dimension():
    config = model_config("visual", "v0") | {"classifier_hidden_dim": 32}
    model = build_model(config, 4, tiny_visual())
    assert model.classifier[0].out_features == 32
    assert model.classifier[4].in_features == 32
    assert model(visual_batch())["logits"].shape == (2, 4)
