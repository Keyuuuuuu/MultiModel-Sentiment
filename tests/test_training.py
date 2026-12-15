"""Offline end-to-end checks; synthetic outcomes are NOT emotion benchmarks."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from transformers import CLIPVisionConfig, CLIPVisionModel, WavLMConfig, WavLMModel

from avemotion import train as runner
from avemotion.aggregate import aggregate
from avemotion.manifest import CLASSES, write_manifest
from avemotion.metrics import classification_metrics
from avemotion.models import build_model
from avemotion.splits import make_splits


@pytest.fixture(autouse=True)
def small_cpu():
    torch.set_num_threads(1)


def synthetic_cohort(tmp_path):
    records = []
    rng = np.random.default_rng(55)
    for group in range(5):
        for label, name in enumerate(CLASSES["crema"]):
            sid = f"fake_{group}_{label}"
            path = tmp_path / f"{sid}.npz"
            np.savez_compressed(path, audio=rng.normal(0, .1, 1600 + label * 4).astype(np.float32),
                                sample_rate=np.int32(16000),
                                frames=rng.integers(0, 256, (2, 224, 224, 3), dtype=np.uint8),
                                frame_mask=np.ones(2, dtype=bool), frame_times_s=np.array([.02, .08], np.float32))
            records.append({"sample_id": sid, "dataset": "crema", "label": label, "label_name": name,
                            "speaker": f"actor{group}", "session": f"actor{group}", "group_id": f"actor{group}",
                            "prepared_path": str(path), "prepared_sha256": runner.sha256(path)})
    manifest = tmp_path / "manifest.jsonl"
    splits = tmp_path / "splits.json"
    write_manifest(manifest, records)
    runner.write_json(splits, make_splits(records, runner.sha256(manifest)))
    return records, manifest, splits


def tiny_factory(cfg, classes):
    if cfg["branch"] == "visual":
        backbone = CLIPVisionModel(CLIPVisionConfig(hidden_size=16, intermediate_size=32,
                                   num_hidden_layers=1, num_attention_heads=2, image_size=224, patch_size=112))
    else:
        backbone = WavLMModel(WavLMConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                              num_attention_heads=2, conv_dim=(8, 8), conv_kernel=(10, 3), conv_stride=(10, 4),
                              num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=2,
                              feat_extract_norm="layer", do_stable_layer_norm=True,
                              apply_spec_augment=False, num_buckets=16, max_bucket_distance=32))
    return build_model(cfg, classes, backbone=backbone)


@pytest.mark.parametrize("branch,name", [("audio", "a0"), ("visual", "v1")])
def test_fit_then_separate_test_uses_real_tiny_hf_models(tmp_path, branch, name):
    _, manifest, splits = synthetic_cohort(tmp_path)
    config = json.loads((Path(__file__).parents[1] / "configs" / f"crema_{name}.json").read_text())
    config["evidence_kind"] = "synthetic_offline_smoke_only"
    config["model"].update(temporal_dim=16, temporal_heads=2, temporal_layers=1, dropout=0.0)
    config["training"].update(precision="fp32", batch_size=4, accumulation_steps=2, epochs=2, patience=2)
    fitted = runner.run_training(config, manifest, splits, 0, tmp_path / "fit", model_factory=tiny_factory)
    assert fitted["test_evaluated"] is False
    assert not (tmp_path / "fit" / "predictions.csv").exists()
    result = runner.test_checkpoint(tmp_path / "fit" / "best.pt", manifest, splits,
                                     tmp_path / "test", model_factory=tiny_factory)
    assert result["metrics"]["n"] == 6
    assert result["metrics"]["support"] == [1] * 6
    assert (tmp_path / "test" / "predictions.csv").is_file()
    for name in ("run.log", "epochs.csv", "learning_curves.png", "learning_rate_curve.png", "report.txt"):
        assert (tmp_path / "fit" / name).stat().st_size > 0
    for name in ("run.log", "report.txt", "confusion_matrix.png", "metrics.json"):
        assert (tmp_path / "test" / name).stat().st_size > 0
    epoch = json.loads((tmp_path / "fit" / "epochs.jsonl").read_text().splitlines()[0])
    assert {"loss", "wa", "uar", "macro_f1"} <= epoch["train"].keys()
    with pytest.raises(FileExistsError):
        runner.run_training(config, manifest, splits, 0, tmp_path / "fit", model_factory=tiny_factory)


def test_manifest_and_prepared_tampering_are_rejected(tmp_path):
    records, manifest, splits = synthetic_cohort(tmp_path)
    with manifest.open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="Manifest changed"):
        runner.load_protocol(manifest, splits, 0)
    with open(records[0]["prepared_path"], "ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="Prepared data changed"):
        runner.check_prepared(records[:1])


def test_training_does_not_open_test_media(tmp_path, monkeypatch):
    records, manifest, splits = synthetic_cohort(tmp_path)
    by_id, _, parts = runner.load_protocol(manifest, splits, 0)
    for sid in parts["test"]:
        Path(by_id[sid]["prepared_path"]).unlink()
    config = json.loads((Path(__file__).parents[1] / "configs" / "crema_a0.json").read_text())
    config["training"].update(precision="fp32", batch_size=4, accumulation_steps=2, epochs=1)
    result = runner.run_training(config, manifest, splits, 0, tmp_path / "fit", model_factory=tiny_factory)
    assert result["test_evaluated"] is False


def test_accumulation_matches_full_batch_even_when_last_microbatch_short():
    class LinearModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 2)
        def forward(self, batch):
            return {"logits": self.linear(batch["x"])}
    torch.manual_seed(1)
    x, y = torch.randn(5, 3), torch.tensor([0, 1, 1, 0, 1])
    m1, m2 = LinearModel(), LinearModel()
    m2.load_state_dict(m1.state_dict())
    optimizer1, optimizer2 = torch.optim.SGD(m1.parameters(), .1), torch.optim.SGD(m2.parameters(), .1)
    batch = {"x": x, "labels": y, "ids": list(range(5))}
    micro = [{"x": x[i:i+2], "labels": y[i:i+2], "ids": list(range(i, min(i+2, 5)))} for i in range(0, 5, 2)]
    cfg = {"accumulation_steps": 3, "precision": "fp32", "label_smoothing": .1, "gradient_clip": 100.0}
    for model, opt, loader in ((m1, optimizer1, [batch]), (m2, optimizer2, micro)):
        runner.train_epoch(model, loader, opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1),
                           torch.amp.GradScaler("cuda", enabled=False), torch.device("cpu"), cfg)
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        torch.testing.assert_close(p1, p2)


def test_fixed_class_metrics():
    result = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], 2)
    assert result["uar"] == .75 and result["wa"] == .75
    assert result["macro_f1"] == pytest.approx((2/3 + .8) / 2)
    with pytest.raises(ValueError, match="Missing class"):
        classification_metrics([0, 0], [0, 1], 2)


def test_five_fold_aggregation_recomputes_predictions_and_rejects_mixed_runs(tmp_path):
    import csv
    records, manifest, splits = synthetic_cohort(tmp_path)
    split = json.loads(splits.read_text())
    by_id = {r["sample_id"]: r for r in records}
    directories = []
    for part in split["folds"]:
        directory = tmp_path / f"test{part['fold']}"
        directory.mkdir()
        directories.append(directory)
        labels = [by_id[sid]["label"] for sid in part["test"]]
        result = {"fold": part["fold"], "seed": 2026, "classes": split["classes"],
                  "manifest_sha256": runner.sha256(manifest), "split_sha256": runner.sha256(splits),
                  "config": {"synthetic": True}, "evaluation_precision": "fp32",
                  "metrics": classification_metrics(labels, labels, 6)}
        runner.write_json(directory / "metrics.json", result)
        with (directory / "predictions.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["sample_id", "label", "prediction"])
            writer.writerows((sid, y, y) for sid, y in zip(part["test"], labels))
    summary = aggregate(directories, manifest, splits)
    assert summary["pooled_out_of_fold"]["n"] == 30
    assert summary["fold_summary"]["uar"]["mean"] == 1.0
    assert summary["fold_summary"]["uar"]["std_ddof0"] == 0
    path = directories[0] / "metrics.json"
    altered = json.loads(path.read_text())
    altered["config"] = {"synthetic": True, "different_setting": True}
    runner.write_json(path, altered)
    with pytest.raises(ValueError, match="differing config"):
        aggregate(directories, manifest, splits)


def test_validate_config_allows_local_mae_dfer_and_pins_hf_models():
    cfg_mae = {
        "model": {
            "branch": "visual",
            "variant": "v3_mae_dfer",
            "backbone_type": "mae_dfer",
            "checkpoint_path": "/content/pretrained/mae_dfer_voxceleb2.pth",
        },
        "training": {
            "batch_size": 8,
            "accumulation_steps": 4,
            "epochs": 18,
            "patience": 5,
            "selection_metric": "uar",
            "label_smoothing": 0.1,
            "warmup_fraction": 0.1,
        },
    }
    runner.validate_config(cfg_mae)

    cfg_mae_missing = json.loads(json.dumps(cfg_mae))
    del cfg_mae_missing["model"]["checkpoint_path"]
    with pytest.raises(ValueError, match="checkpoint_path"):
        runner.validate_config(cfg_mae_missing)

    cfg_hf_bad = json.loads(json.dumps(cfg_mae))
    cfg_hf_bad["model"] = {"branch": "visual", "variant": "v2_marlin", "revision": "main"}
    with pytest.raises(ValueError, match="commit SHA"):
        runner.validate_config(cfg_hf_bad)

