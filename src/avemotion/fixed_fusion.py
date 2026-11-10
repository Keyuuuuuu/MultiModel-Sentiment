"""Registered AV002/AV003 fixed 0.6 audio + 0.4 V004, no weight search."""
from pathlib import Path
import hashlib
import json

import numpy as np

from .fusion_reference import load_predictions
from .metrics import classification_metrics
from .reporting import record_run, snapshot_inputs, write_classification_report, write_predictions
from .train import environment, load_protocol, sha256, write_json


def validate_recipe(config, fold):
    recipes = {"AV002": "C009", "AV003": "C010"}
    eid = config.get("experiment_id")
    if eid not in recipes:
        raise ValueError("Unregistered fixed fusion recipe")
    expected = {"experiment_id": eid, "dataset": "CREMA-D", "protocol": "P-C-AV-5-Q2",
                "seed": 2026, "audio_experiment": recipes[eid], "visual_experiment": "V004",
                "visual_weight": 0.4, "selection": "fixed rule transferred from AV001; no new weight search"}
    if any(config.get(k) != v for k, v in expected.items()) or type(fold) is not int or fold not in range(5):
        raise ValueError("Fixed recipe/fold mismatch")
    if config.get("folds") != list(range(5)):
        raise ValueError("Fixed fusion must retain all five folds")


def bind_parent(base, expected_id, experiment, config, fold, classes, job_dir=None):
    """Bind to one exact completed, archived run before opening predictions."""
    base = Path(base)
    receipt_path = Path(job_dir) / "state.json" if job_dir else base / "archive_receipt.json"
    receipt = json.loads(receipt_path.read_text("utf-8"))
    if (receipt.get("id") != expected_id or receipt.get("experiment_id") != experiment
            or receipt.get("training_status") != "completed" or receipt.get("backup_status") != "verified"
            or receipt.get("verification") != "sha256-roundtrip-all-files"
            or receipt.get("verified_files", 0) != receipt.get("archive_file_count")
            or receipt.get("verified_files", 0) <= 0 or not receipt.get("archive_manifest_sha256")):
        raise ValueError("Fusion parent must be exact completed and verified run")
    if job_dir:
        plan = json.loads((Path(job_dir) / "archive_plan_v2.json").read_text("utf-8"))
        manifest_path = Path(plan["local_root"]) / "artifact_manifest.json"
        if sha256(manifest_path) != receipt["archive_manifest_sha256"]:
            raise ValueError("Parent archive manifest hash mismatch")
        artifact = json.loads(manifest_path.read_text("utf-8"))
    else:
        wrapper = json.loads((base / "archive_plan_receipt.json").read_text("utf-8"))
        plan, artifact = wrapper["archive_plan"], wrapper["artifact_manifest"]
        # artifact_archive.json_write uses this exact UTF-8 serialization (no newline).
        artifact_bytes = json.dumps(artifact, ensure_ascii=False, indent=2).encode("utf-8")
        if hashlib.sha256(artifact_bytes).hexdigest() != receipt["archive_manifest_sha256"]:
            raise ValueError("Collected parent manifest differs from original verified hash")
    if plan["run_id"] != expected_id or plan["manifest_sha256"] != receipt["archive_manifest_sha256"] or artifact["run_id"] != expected_id:
        raise ValueError("Parent archive identity differs")
    originals = {entry["source_path"]: entry for entry in artifact["files"]}
    for rel in ("fit/fit_summary.json", "fit/best_validation/metrics.json", "fit/best_validation/predictions.csv",
                "test/metrics.json", "test/predictions.csv"):
        if rel not in originals or sha256(base / rel) != originals[rel]["sha256"]:
            raise ValueError("Parent artifact differs from verified archive: " + rel)
    test = json.loads((base / "test/metrics.json").read_text("utf-8"))
    fit = json.loads((base / "fit/fit_summary.json").read_text("utf-8"))
    val = json.loads((base / "fit/best_validation/metrics.json").read_text("utf-8"))
    wanted = {"fold": fold, "seed": 2026, "classes": classes,
              "manifest_sha256": config["manifest_sha256"], "split_sha256": config["split_sha256"]}
    if (any(test.get(k) != v for k, v in wanted.items()) or fit.get("test_evaluated") is not False
            or test.get("checkpoint_sha256") != fit.get("checkpoint_sha256")
            or val.get("fold") != fold or val.get("classes") != classes
            or val.get("epoch") != fit.get("best_epoch")
            or originals.get("fit/best.pt", {}).get("sha256") != fit.get("checkpoint_sha256")):
        raise ValueError("Fusion parent checkpoint/protocol/class order mismatch")
    return {"run_id": expected_id, "experiment_id": experiment,
            "checkpoint_sha256": fit["checkpoint_sha256"], "archive_manifest_sha256": receipt["archive_manifest_sha256"],
            "archive_receipt_sha256": sha256(receipt_path),
            "prediction_sha256": {part: sha256(base / rel) for part, rel in (
                ("val", "fit/best_validation/predictions.csv"), ("test", "test/predictions.csv"))},
            "weights": "existing verified parent weights; no new checkpoint"}


@record_run
def evaluate_fixed(config, fold, audio_dir, audio_id, visual_dir, visual_id, manifest_path, split_path, output_dir,
                   audio_job=None, visual_job=None):
    validate_recipe(config, fold)
    if sha256(manifest_path) != config["manifest_sha256"] or sha256(split_path) != config["split_sha256"]:
        raise ValueError("AV002 fixed protocol hash mismatch")
    out = Path(output_dir)
    by_id, split, part = load_protocol(manifest_path, split_path, fold)
    classes = split["classes"]
    dependencies = {branch: bind_parent(base, rid, eid, config, fold, classes, job)
                    for branch, base, rid, eid, job in (("audio", audio_dir, audio_id, config["audio_experiment"], audio_job),
                                                       ("visual", visual_dir, visual_id, "V004", visual_job))}
    write_json(out / "config.json", {**config, "fold": fold})
    write_json(out / "dependencies.json", dependencies)
    snapshot_inputs(out, manifest_path, split_path)
    results = {}
    for partition, rel in (("val", "fit/best_validation/predictions.csv"), ("test", "test/predictions.csv")):
        inputs = []
        for branch, base in (("audio", audio_dir), ("visual", visual_dir)):
            path = Path(base) / rel
            if sha256(path) != dependencies[branch]["prediction_sha256"][partition]:
                raise ValueError("Parent predictions changed after binding")
            inputs.append(load_predictions(path, classes, part[partition], by_id))
        rows, losses = [], []
        for sid in sorted(part[partition]):
            probability = .6 * inputs[0][sid] + .4 * inputs[1][sid]
            label = by_id[sid]["label"]
            rows.append({"sample_id": sid, "label": label, "prediction": int(probability.argmax()),
                         "probabilities": probability.tolist()})
            losses.append(-np.log(max(float(probability[label]), 1e-12)))
        metric = classification_metrics([r["label"] for r in rows], [r["prediction"] for r in rows], len(classes))
        metric["loss"] = float(np.mean(losses))
        destination = out / ("validation" if partition == "val" else "test")
        write_classification_report(destination, metric, classes, f"{config['experiment_id']} fixed fusion fold {fold}: {partition}")
        write_predictions(destination / "predictions.csv", rows, classes)
        result = {"fold": fold, "seed": 2026, "classes": classes, "metrics": metric,
                  "config": config, "manifest_sha256": config["manifest_sha256"], "split_sha256": config["split_sha256"],
                  "test_used_for_weight_selection": False, "weight_search_performed": False,
                  "evaluation_precision": "saved-probabilities-fp64"}
        write_json(destination / "metrics.json", result)
        results[partition] = result
        print(json.dumps({"event": "fixed_fusion", "partition": partition, "fold": fold, "metrics": metric}), flush=True)
    write_json(out / "environment.json", environment())
    summary = {"experiment_id": config["experiment_id"], "fold": fold, "config": config, "validation": results["val"],
               "test_result": results["test"], "dependencies": dependencies, "epochs": "not applicable; no optimization",
               "checkpoint": "existing parents + fixed recipe", "purpose": "saved-prediction CPU evaluation"}
    write_json(out / "metrics.json", summary)
    (out / "report.txt").write_text(f"{config['experiment_id']} = 0.6 {config['audio_experiment']} + 0.4 V004. Fixed before this evaluation.\n"
        "No weight search, model inference, new epochs or checkpoint. All five folds must be reported.\n"
        "Exploratory evaluation; development exposure is documented.\n", encoding="utf-8")
    return summary
