import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from analysis.interpretability.trace_recorder import (
    capture_branch, verify_replay, replay_view, _raw, _decode, sha, canonical)
from analysis.interpretability.capture_registered import capture_registered
from test_frozen_features import tiny_factory, registered


@pytest.fixture
def setup_branch():
    torch.set_num_threads(1)
    def setup(branch="audio"):
        torch.manual_seed(2026)
        cfg = dict(branch=branch, variant="a0" if branch == "audio" else "v1",
                   freeze_backbone=True, unfreeze_last_n=0, temporal_dim=16,
                   temporal_heads=2, temporal_layers=1, dropout=0.2)
        model = tiny_factory(cfg, 6)
        ids = ["SYNTHETIC_ONLY_0", "SYNTHETIC_ONLY_1"]
        if branch == "audio":
            mask = torch.arange(1600)[None] < torch.tensor([1600, 1400])[:, None]
            batch = dict(ids=ids, labels=torch.tensor([0, 1]), audio=torch.randn(2, 1600), audio_mask=mask)
            durations = [0.1, 1400 / 16000]
        else:
            batch = dict(ids=ids, labels=torch.tensor([0, 1]), frames=torch.randn(2, 3, 3, 224, 224),
                         frame_mask=torch.tensor([[True, True, True], [True, False, True]]),
                         frame_times_s=torch.tensor([[0., .04, .08], [0., 0., .08]]))
            durations = [.1, .1]
        context = dict(trace_id="SYNTHETIC_TRACE", origin="synthetic_fixture", partition="train",
                       sample_ids=ids, windows=[dict(start_s=0., end_s=d, mode="full_clip") for d in durations])
        return model, batch, context
    return setup


@pytest.mark.parametrize("branch", ["audio", "visual"])
def test_actual_tiny_hf_forward_exact_replay_and_no_state_rng_or_flag_change(tmp_path, setup_branch, branch):
    model, batch, context = setup_branch(branch)
    model.train()
    flags = [m.training for m in model.modules()]
    state = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.random.get_rng_state().clone()
    out = capture_branch(model, batch, branch, context, tmp_path / "trace")
    assert torch.equal(rng, torch.random.get_rng_state())
    assert flags == [m.training for m in model.modules()]
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in state.items())
    assert not any(m._forward_hooks for m in model.modules())
    replay = verify_replay(tmp_path / "trace")
    for name, value in out["tensors"].items():
        assert torch.equal(value, replay["tensors"][name])
    view = replay_view(tmp_path / "trace", batch["ids"][1])
    assert len(view["sequence_rms"]) == int(out["tensors"]["output/mask"][1].sum())
    assert not view["activation_strength_is_contribution"]
    assert not view["module_has_time_mapping"]
    assert out["trace"]["future_context"] == "full_prepared_clip_available"
    if branch == "audio":
        assert out["trace"]["timing"]["receptive_field_samples"] == 30
        assert out["trace"]["timing"]["stride_samples"] == 40
    else:
        assert view["relative_anchor_times_s"] == pytest.approx([0., .08])


@pytest.mark.parametrize("fault", ["test", "ids", "window", "streaming", "origin", "mask", "time", "precision", "modules", "bytes"])
def test_rejects_scope_identity_time_and_resource_drift_without_published_trace(tmp_path, setup_branch, fault):
    branch = "visual" if fault == "time" else "audio"
    model, batch, context = setup_branch(branch)
    options = {}
    if fault == "test": context["partition"] = "test"
    if fault == "ids": context["sample_ids"] = ["OTHER", "OTHER2"]
    if fault == "window": context["windows"][0]["end_s"] = .2
    if fault == "streaming": context["windows"][0]["mode"] = "causal_stream"
    if fault == "origin": context["origin"] = "verified_registered_parent"
    if fault == "mask": batch["audio_mask"][0] = False
    if fault == "time": batch["frame_times_s"][0, 1] = -.3
    if fault == "precision": options["precision"] = "bf16"
    if fault == "modules": options["modules"] = [("classifier", []), ("MISSING", [])]
    if fault == "bytes": options["max_bytes"] = 64
    with pytest.raises((ValueError, AttributeError)):
        capture_branch(model, batch, branch, context, tmp_path / "bad", **options)
    assert not (tmp_path / "bad").exists()
    assert not any(m._forward_hooks for m in model.modules())


@pytest.mark.parametrize("fault", ["exception", "deadline", "nonfinite"])
def test_runtime_failure_removes_hooks_restores_flags_and_preserves_rng(tmp_path, setup_branch, fault, monkeypatch):
    model, batch, context = setup_branch()
    model.train()
    flags = [m.training for m in model.modules()]
    rng = torch.random.get_rng_state().clone()
    if fault == "exception":
        def fail(_):
            torch.rand(10)
            raise RuntimeError("fixture forward failed")
        monkeypatch.setattr(model, "forward", fail)
    elif fault == "nonfinite":
        batch["audio"][0, 0] = float("nan")
    elif fault == "deadline":
        import analysis.interpretability.trace_recorder as recorder
        clock = iter([0., 1.])
        monkeypatch.setattr(recorder.time, "monotonic", lambda: next(clock))
    with pytest.raises((RuntimeError, ValueError, TimeoutError)):
        capture_branch(model, batch, "audio", context, tmp_path / "bad",
                       max_seconds=.5 if fault == "deadline" else 120)
    assert flags == [m.training for m in model.modules()]
    assert torch.equal(rng, torch.random.get_rng_state())
    assert not any(m._forward_hooks for m in model.modules())
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.bool])
def test_exact_byte_codec_keeps_dtype_including_bfloat16(dtype):
    value = torch.tensor([[0, 1], [1, 0]], dtype=dtype)
    raw = _raw(value)
    restored = _decode(dict(dtype=str(dtype), shape=list(value.shape)), raw)
    assert restored.dtype == dtype and torch.equal(restored, value)


@pytest.mark.parametrize("file", ["trace.json", "tensors.npz"])
def test_replay_rejects_changed_bytes_and_capture_refuses_existing_directory(tmp_path, setup_branch, file):
    model, batch, context = setup_branch()
    directory = tmp_path / "trace"
    capture_branch(model, batch, "audio", context, directory)
    with pytest.raises(FileExistsError): capture_branch(model, batch, "audio", context, directory)
    with (directory / file).open("ab") as f: f.write(b"changed")
    with pytest.raises(ValueError): verify_replay(directory)


@pytest.mark.parametrize("branch", ["audio", "visual"])
def test_registered_adapter_uses_pinned_parent_and_only_selected_train_media(tmp_path, registered, branch):
    from avemotion.train import load_protocol
    plan, manifest, splits = registered
    by_id, _, parts = load_protocol(manifest, splits, 0)
    ids = parts["train"][:1]
    # Every other prepared file, including all test media, is absent.
    for sid, row in by_id.items():
        if sid not in ids: Path(row["prepared_path"]).unlink()
    original = sha(by_id[ids[0]]["prepared_path"])
    out = capture_registered(plan, manifest, splits, fold=0, partition="train", sample_ids=ids,
                             branch=branch, directory=tmp_path / "registered", model_factory=tiny_factory)
    assert out["trace"]["context"]["origin"] == "verified_synthetic_registered_parent"
    assert out["trace"]["parent_identity_verified"]
    assert out["trace"]["context"]["prepared_media"][0]["sha256"] == original
    assert not out["trace"]["fit_or_test_performed"]


def test_adapter_refuses_test_before_any_path_access(tmp_path):
    with pytest.raises(ValueError, match="before opening"):
        capture_registered({}, "MISSING", "MISSING", fold=0, partition="test", sample_ids=["x"],
                           branch="audio", directory=tmp_path / "bad")


@pytest.mark.parametrize("fault", ["checkpoint", "config", "protocol", "outside_partition", "prepared_media"])
def test_registered_identity_drift_refused_without_trace(tmp_path, registered, fault):
    from avemotion.train import load_protocol
    plan, manifest, splits = registered
    by_id, _, parts = load_protocol(manifest, splits, 0)
    ids = parts["train"][:1]
    if fault in {"checkpoint", "config"}:
        target = Path(plan["parent_bindings"][0]["audio"]["output_dir"]) / "fit" / ("best.pt" if fault == "checkpoint" else "config.json")
        with target.open("ab") as f: f.write(b"changed")
    elif fault == "protocol":
        with Path(manifest).open("ab") as f: f.write(b"changed")
    elif fault == "prepared_media":
        with Path(by_id[ids[0]]["prepared_path"]).open("ab") as f: f.write(b"changed")
    else: ids = parts["test"][:1]
    with pytest.raises(ValueError):
        capture_registered(plan, manifest, splits, fold=0, partition="train", sample_ids=ids,
                             branch="audio", directory=tmp_path / "bad", model_factory=tiny_factory)
    assert not (tmp_path / "bad").exists()


def test_replay_keeps_prepared_crop_offset_separate_from_relative_times(tmp_path, setup_branch):
    model, batch, context = setup_branch("visual")
    for window in context["windows"]:
        window["start_s"] += 2.0
        window["end_s"] += 2.0
    capture_branch(model, batch, "visual", context, tmp_path / "offset")
    view = replay_view(tmp_path / "offset", batch["ids"][0], "temporal")
    assert view["paired_clip_anchor_times_s"] == pytest.approx([2., 2.04, 2.08])
    assert view["selected_module"]["shape"] == [2, 3, 16]
    assert not view["module_has_time_mapping"]


def test_registered_preparation_cannot_reset_original_budget(tmp_path, registered, monkeypatch):
    from avemotion.train import load_protocol
    import analysis.interpretability.capture_registered as adapter
    plan, manifest, splits = registered
    _, _, parts = load_protocol(manifest, splits, 0)
    clock = iter([0., 121.])
    monkeypatch.setattr(adapter.time, "monotonic", lambda: next(clock))
    with pytest.raises(TimeoutError, match="preparation consumed"):
        capture_registered(plan, manifest, splits, fold=0, partition="train", sample_ids=parts["train"][:1],
                             branch="audio", directory=tmp_path / "bad", model_factory=tiny_factory)
    assert not (tmp_path / "bad").exists()
