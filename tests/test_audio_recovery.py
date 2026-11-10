"""Synthetic tiny WavLM interruption tests, never formal dataset scores."""
import json
from pathlib import Path

import pytest
import torch

from avemotion import train as runner
from avemotion.training_recovery import FrozenAudioRecovery
from test_training import synthetic_cohort, tiny_factory


def config():
    value = json.loads((Path(__file__).parents[1] / "configs/crema_a0.json").read_text())
    value["training"].update(precision="fp32", batch_size=4, accumulation_steps=2, epochs=4, patience=8)
    value["model"]["dropout"] = .2
    return value


def test_interrupted_resume_matches_uninterrupted_with_dropout_and_shuffle(tmp_path, monkeypatch):
    _, manifest, splits = synthetic_cohort(tmp_path)
    cfg = config()
    full = tmp_path / "continuous"
    runner.run_training(cfg, manifest, splits, 0, full, model_factory=tiny_factory, save_resume=True)
    train_epoch = runner.train_epoch
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("simulated power interruption before epoch3")
        return train_epoch(*args, **kwargs)

    monkeypatch.setattr(runner, "train_epoch", interrupted)
    parent = tmp_path / "interrupted"
    with pytest.raises(RuntimeError, match="simulated power"):
        runner.run_training(cfg, manifest, splits, 0, parent, model_factory=tiny_factory, save_resume=True)
    original_bytes = (parent / "last_resume.pt").read_bytes()
    monkeypatch.setattr(runner, "train_epoch", train_epoch)
    child = tmp_path / "resumed"
    fitted = runner.run_training(cfg, manifest, splits, 0, child, model_factory=tiny_factory,
                                save_resume=True, resume_from=parent / "last_resume.pt")
    assert fitted["epochs_completed"] == 4 and fitted["test_evaluated"] is False
    assert (parent / "last_resume.pt").read_bytes() == original_bytes
    for filename in ("best.pt", "last_resume.pt"):
        a, b = [torch.load(p / filename, weights_only=True) for p in (full, child)]
        key = "state_dict" if filename == "best.pt" else "mutable_state"
        for name in a[key]:
            torch.testing.assert_close(a[key][name], b[key][name], rtol=0, atol=0)
        if filename == "last_resume.pt":
            assert a["scheduler"] == b["scheduler"]
            assert a["optimizer"]["param_groups"] == b["optimizer"]["param_groups"]
            assert set(a["optimizer"]["state"]) == set(b["optimizer"]["state"])
            for index, states in a["optimizer"]["state"].items():
                for name, value in states.items():
                    other = b["optimizer"]["state"][index][name]
                    if torch.is_tensor(value): torch.testing.assert_close(value, other, rtol=0, atol=0)
                    else: assert value == other
            assert a["training_state"]["best_epoch"] == b["training_state"]["best_epoch"]
            for x, y in zip(a["training_state"]["history"], b["training_state"]["history"], strict=True):
                assert {k: v for k, v in x.items() if k != "seconds"} == {k: v for k, v in y.items() if k != "seconds"}
            assert not any(name.startswith("backbone.") for name in a[key])
            assert a["backbone_sha256"] == b["backbone_sha256"]
            assert torch.equal(a["rng"]["torch"], b["rng"]["torch"])
            assert a["rng"]["python"] == b["rng"]["python"]
            assert a["rng"]["numpy"] == b["rng"]["numpy"]
            for x, y in zip(a["rng"]["loaders"], b["rng"]["loaders"], strict=True):
                assert torch.equal(x, y)
    assert json.loads((parent / "run_status.json").read_text())["status"] == "failed"
    assert json.loads((child / "metadata.json").read_text())["resume"]["completed_epoch"] == 2
    assert (child / "resume_parent/run.log").read_bytes() == (parent / "run.log").read_bytes()
    assert b"simulated power interruption" in (child / "resume_parent/run.log").read_bytes()
    for name in ("epochs.csv", "report.txt", "learning_curves.png", "learning_rate_curve.png"):
        assert (child / name).stat().st_size > 0
    # Wrong learning identity and old best-only files cannot be called a resume.
    bad = config(); bad["seed"] = 2027
    with pytest.raises(ValueError, match="identity differs"):
        runner.run_training(bad, manifest, splits, 0, tmp_path / "wrong-seed", model_factory=tiny_factory,
                            save_resume=True, resume_from=parent / "last_resume.pt")
    with pytest.raises(ValueError, match="identity differs"):
        runner.run_training(cfg, manifest, splits, 0, tmp_path / "best-not-resume", model_factory=tiny_factory,
                            save_resume=True, resume_from=parent / "best.pt")


@pytest.mark.parametrize("change", [{"num_workers": 1}, {"persistent_workers": True, "num_workers": 2}])
def test_recovery_rejects_worker_rng_that_is_not_captured(tmp_path, change):
    cfg = config(); cfg["training"].update(change)
    with pytest.raises(ValueError, match="num_workers=0"):
        runner.run_training(cfg, "unused", "unused", 0, tmp_path / "out", save_resume=True)


def test_atomic_recovery_write_keeps_previous_checkpoint_on_failure(tmp_path, monkeypatch):
    _, manifest, splits = synthetic_cohort(tmp_path)
    cfg = config(); cfg["training"]["epochs"] = 1
    out = tmp_path / "fit"
    runner.run_training(cfg, manifest, splits, 0, out, model_factory=tiny_factory, save_resume=True)
    path = out / "last_resume.pt"; previous = path.read_bytes()
    saved = torch.load(path, weights_only=True)
    real_save = torch.save

    def broken_save(value, stream):
        stream.write(b"partial write")
        raise OSError("synthetic disk failure")

    monkeypatch.setattr(torch, "save", broken_save)
    # Exercise the actual atomic writer using the completed state from this run.
    fake = object.__new__(FrozenAudioRecovery)
    class Backbone:
        training = False
        def parameters(self): return []
    fake.model = type("Model", (), {"backbone": Backbone()})()
    fake.device = torch.device("cpu")
    fake.identity, fake.backbone_sha256 = saved["identity"], saved["backbone_sha256"]
    fake.mutable_state = lambda: saved["mutable_state"]
    stateful = lambda key: type("State", (), {"state_dict": lambda self: saved[key]})()
    fake.optimizer, fake.scheduler, fake.scaler = [stateful(k) for k in ("optimizer", "scheduler", "scaler")]
    fake.loaders = [type("Loader", (), {"generator": torch.Generator()})() for _ in range(2)]
    with pytest.raises(OSError, match="disk failure"):
        fake.save(path, saved["training_state"])
    assert path.read_bytes() == previous
    monkeypatch.setattr(torch, "save", real_save)
