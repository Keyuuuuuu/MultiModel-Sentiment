import json
import hashlib
from pathlib import Path

import numpy as np
import pytest

from avemotion.fixed_fusion import evaluate_fixed
from avemotion.reporting import write_predictions
from avemotion.train import load_protocol, sha256, write_json
from test_training import synthetic_cohort


def fixture(tmp_path):
    _, manifest, splits = synthetic_cohort(tmp_path)
    by_id, split, parts = load_protocol(manifest, splits, 0)
    cfg = json.loads((Path(__file__).parents[1] / "configs/crema_av002_fixed.json").read_text())
    cfg.update(manifest_sha256=sha256(manifest), split_sha256=sha256(splits))
    for branch, eid in [("audio", "C009"), ("visual", "V004")]:
        base = tmp_path / branch
        for partition, rel in [("val", "fit/best_validation"), ("test", "test")]:
            (base / rel).mkdir(parents=True)
            rows = []
            for sid in reversed(parts[partition]):
                label = by_id[sid]["label"]
                predicted = label if branch == "audio" else (label + 1) % 6
                p = np.full(6, .01); p[predicted] = .95
                rows.append(dict(sample_id=sid, label=label, prediction=predicted, probabilities=p.tolist()))
            write_predictions(base / rel / "predictions.csv", rows, split["classes"])
        write_json(base / "fit/fit_summary.json", dict(test_evaluated=False, best_epoch=2, checkpoint_sha256=branch))
        write_json(base / "fit/best_validation/metrics.json", dict(fold=0, epoch=2, classes=split["classes"]))
        write_json(base / "test/metrics.json", dict(fold=0, seed=2026, classes=split["classes"], checkpoint_sha256=branch,
                    manifest_sha256=sha256(manifest), split_sha256=sha256(splits)))
        write_json(base / "archive_receipt.json", dict(id=branch, experiment_id=eid, training_status="completed",
                    backup_status="verified", verification="sha256-roundtrip-all-files", verified_files=2,
                    archive_file_count=2, archive_manifest_sha256="synthetic-manifest"))
        files = [{"source_path": rel, "sha256": sha256(base / rel)} for rel in (
            "fit/fit_summary.json", "fit/best_validation/metrics.json", "fit/best_validation/predictions.csv",
            "test/metrics.json", "test/predictions.csv")]
        files.append({"source_path": "fit/best.pt", "sha256": branch})
        artifact = {"run_id": branch, "files": files}
        manifest_sha = hashlib.sha256(json.dumps(artifact, ensure_ascii=False, indent=2).encode()).hexdigest()
        receipt = json.loads((base / "archive_receipt.json").read_text())
        receipt["archive_manifest_sha256"] = manifest_sha
        write_json(base / "archive_receipt.json", receipt)
        write_json(base / "archive_plan_receipt.json", {"archive_plan": {"run_id": branch, "manifest_sha256": manifest_sha},
                   "artifact_manifest": artifact})
    return cfg, manifest, splits


def run(tmp_path, cfg, manifest, splits):
    return evaluate_fixed(cfg, 0, tmp_path / "audio", "audio", tmp_path / "visual", "visual",
                          manifest, splits, tmp_path / "output")


def test_fixed_recipe_aligns_ids_and_outputs_full_reports(tmp_path):
    cfg, manifest, splits = fixture(tmp_path)
    result = run(tmp_path, cfg, manifest, splits)
    assert result["test_result"]["metrics"]["uar"] == 1
    assert result["test_result"]["weight_search_performed"] is False
    for name in ("test/confusion_matrix.png", "test/per_class.csv", "test/predictions.csv", "report.txt", "dependencies.json", "run.log"):
        assert (tmp_path / "output" / name).is_file()
    with pytest.raises(FileExistsError): run(tmp_path, cfg, manifest, splits)


@pytest.mark.parametrize("case", ["weight", "parent_id", "unverified", "class_order", "fold", "best_epoch", "hash", "prediction_label"])
def test_fusion_rejects_recipe_and_parent_drift(tmp_path, case):
    cfg, manifest, splits = fixture(tmp_path)
    if case == "weight": cfg["visual_weight"] = .5
    elif case == "hash": cfg["manifest_sha256"] = "wrong"
    elif case == "prediction_label":
        p = tmp_path / "audio/test/predictions.csv";s = p.read_text(); lines=s.splitlines();cols=lines[1].split(',');cols[1]=str((int(cols[1])+1)%6);lines[1]=','.join(cols);p.write_text('\n'.join(lines)+'\n')
    else:
        rel = "archive_receipt.json" if case in ("parent_id", "unverified") else ("fit/best_validation/metrics.json" if case == "best_epoch" else "test/metrics.json")
        path = tmp_path / "visual" / rel; d = json.loads(path.read_text())
        if case == "parent_id": d["id"] = "other"
        elif case == "unverified": d["backup_status"] = "uploading"
        elif case == "class_order": d["classes"].reverse()
        elif case == "fold": d["fold"] = 1
        else: d["epoch"] = 3
        write_json(path, d)
    with pytest.raises(ValueError): run(tmp_path, cfg, manifest, splits)
    assert not (tmp_path / "output/metrics.json").exists()
