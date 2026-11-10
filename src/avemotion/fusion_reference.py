"""Evaluate a locked probability fusion recipe from saved independent predictions.

No checkpoint is trained or re-evaluated, and no test metric selects a weight.
The parent checkpoints and validation-selection evidence are pinned in config.
"""
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from .metrics import classification_metrics
from .reporting import record_run, snapshot_inputs, write_classification_report, write_predictions
from .train import environment, load_protocol, sha256, write_json


def load_predictions(path, classes, expected_ids, by_id):
    with Path(path).open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = [r["sample_id"] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected_ids):
        raise ValueError("Predictions do not exactly cover the prescribed partition")
    result = {}
    for row in rows:
        sid = row["sample_id"]
        label, pred = int(row["label"]), int(row["prediction"])
        probabilities = np.array([float(row["p_" + c]) for c in classes], dtype=np.float64)
        if (label != by_id[sid]["label"] or not np.isfinite(probabilities).all()
                or (probabilities < 0).any() or (probabilities > 1).any()
                or abs(probabilities.sum() - 1) > 1e-5 or probabilities.argmax() != pred):
            raise ValueError("Prediction label/probability integrity failure")
        result[sid] = probabilities
    return result


@record_run
def evaluate_reference(config, parents_root, manifest_path, split_path, diagnostic_path, output_dir):
    out = Path(output_dir)
    write_json(out / "config.json", config)
    snapshot_inputs(out, manifest_path, split_path)
    by_id, split, part = load_protocol(manifest_path, split_path, config["fold"])
    if sha256(manifest_path) != config["manifest_sha256"] or sha256(split_path) != config["split_sha256"]:
        raise ValueError("Fusion protocol differs from its locked recipe")
    if sha256(diagnostic_path) != config["validation_diagnostic_sha256"]:
        raise ValueError("Validation weight-selection evidence changed")
    diagnostic = json.loads(Path(diagnostic_path).read_text(encoding="utf8"))
    weight = config["visual_weight"]
    if weight != diagnostic["highest_validation_uar"]["visual_weight"] or not 0 <= weight <= 1:
        raise ValueError("Fusion weight differs from the locked validation choice")
    classes = split["classes"]
    predictions, dependencies = {}, {}
    for branch, parent in config["parents"].items():
        base = Path(parents_root) / parent["relative_dir"]
        test = json.loads((base / "test/metrics.json").read_text())
        expected = {"fold": config["fold"], "seed": config["seed"], "classes": classes,
                    "checkpoint_sha256": parent["checkpoint_sha256"],
                    "manifest_sha256": config["manifest_sha256"], "split_sha256": config["split_sha256"]}
        if any(test[k] != v for k, v in expected.items()):
            raise ValueError("Parent checkpoint/protocol mismatch")
        val_path = base / "fit/best_validation/predictions.csv"
        if sha256(val_path) != diagnostic["inputs"][parent["experiment_id"]]["sha256"]:
            raise ValueError("Parent validation predictions differ from selection evidence")
        predictions[branch] = {}
        hashes = {}
        for partition, path in (("val", val_path), ("test", base / "test/predictions.csv")):
            predictions[branch][partition] = load_predictions(path, classes, part[partition], by_id)
            hashes[partition] = sha256(path)
        dependencies[branch] = {**parent, "prediction_sha256": hashes,
                                "weights": "Use the already verified parent checkpoint; this fusion has no new weights"}
    results = {}
    for partition in ("val", "test"):
        labels, predicted, rows, losses = [], [], [], []
        for sid in sorted(part[partition]):
            probabilities = ((1 - weight) * predictions["audio"][partition][sid]
                             + weight * predictions["visual"][partition][sid])
            label, pred = by_id[sid]["label"], int(probabilities.argmax())
            labels.append(label); predicted.append(pred)
            losses.append(-np.log(max(float(probabilities[label]), 1e-12)))
            rows.append({"sample_id": sid, "label": label, "prediction": pred,
                         "probabilities": probabilities.tolist()})
        metrics = classification_metrics(labels, predicted, len(classes))
        metrics["loss"] = float(np.mean(losses))
        if partition == "val" and abs(metrics["uar"] - diagnostic["highest_validation_uar"]["uar"]) > 1e-12:
            raise ValueError("Locked validation selection cannot be reproduced")
        destination = out / ("validation_selection" if partition == "val" else "test")
        write_classification_report(destination, metrics, classes, f"AV001 fixed probability fusion: {partition}")
        write_predictions(destination / "predictions.csv", rows, classes)
        result = {"fold": config["fold"], "seed": config["seed"], "classes": classes,
                  "manifest_sha256": config["manifest_sha256"], "split_sha256": config["split_sha256"],
                  "config": config, "metrics": metrics, "source": "saved parent predictions",
                  "test_used_for_weight_selection": False}
        write_json(destination / "metrics.json", result)
        results[partition] = result
        print(json.dumps({"event": "locked_fusion_evaluated", "partition": partition, "metrics": metrics}), flush=True)
    shutil.copyfile(diagnostic_path, out / "validation_weight_selection.json")
    write_json(out / "dependencies.json", dependencies)
    write_json(out / "environment.json", environment())
    summary = {"purpose": "fixed probability fusion evaluation, not a new trained backbone",
               "experiment_id": "AV001", "config": config, "validation": results["val"],
               "test_result": results["test"], "dependencies": dependencies,
               "epochs": "not applicable: no gradient optimization", "checkpoint": "parent checkpoints plus config recipe"}
    write_json(out / "metrics.json", summary)
    (out / "report.txt").write_text(
        "AV001: p = 0.6 * p_audio + 0.4 * p_visual.\n"
        "Weight locked from the saved validation grid before this test calculation.\n"
        "No new training epochs/checkpoint. Parent predictions are reused without model retesting.\n"
        "Validation was also used to choose parent checkpoints; report test and subsequent folds separately.\n",
        encoding="utf8")
    return summary
