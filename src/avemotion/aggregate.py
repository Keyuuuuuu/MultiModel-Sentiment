"""Aggregate exactly five disjoint outer test folds for ONE configuration/seed."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .manifest import read_manifest
from .metrics import classification_metrics
from .train import load_protocol, sha256, write_json


def aggregate(directories, manifest, splits):
    if len(directories) != 5:
        raise ValueError("Exactly five test directories are required")
    results = [json.loads((Path(d) / "metrics.json").read_text(encoding="utf-8")) for d in directories]
    if sorted(r["fold"] for r in results) != list(range(5)):
        raise ValueError("Need one result for each fold 0..4")
    reference = results[0]
    predictions, seen = [], set()
    for directory, result in zip(directories, results):
        for key in ("classes", "config", "seed", "manifest_sha256", "split_sha256", "evaluation_precision"):
            if result[key] != reference[key]:
                raise ValueError(f"Cannot aggregate differing {key}")
        if result["manifest_sha256"] != sha256(manifest) or result["split_sha256"] != sha256(splits):
            raise ValueError("Result protocol does not match supplied files")
        by_id, split, part = load_protocol(manifest, splits, result["fold"])
        with (Path(directory) / "predictions.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        ids = [r["sample_id"] for r in rows]
        if len(ids) != len(set(ids)) or set(ids) != set(part["test"]) or seen.intersection(ids):
            raise ValueError("Duplicate/missing/non-test sample predictions")
        for row in rows:
            if int(row["label"]) != by_id[row["sample_id"]]["label"]:
                raise ValueError("Prediction label differs from manifest")
        measured = classification_metrics([int(r["label"]) for r in rows],
                                           [int(r["prediction"]) for r in rows], len(split["classes"]))
        for key in ("wa", "uar", "macro_f1"):
            if not np.isclose(measured[key], result["metrics"][key], atol=1e-10):
                raise ValueError(f"Recorded fold metric {key} differs from predictions")
        seen.update(ids)
        predictions.extend(rows)
    if seen != {r["sample_id"] for r in read_manifest(manifest)}:
        raise ValueError("Out-of-fold predictions do not cover whole cohort")
    metrics = {}
    for key in ("wa", "uar", "macro_f1"):
        values = np.array([r["metrics"][key] for r in results])
        metrics[key] = {"mean": float(values.mean()), "std_ddof0": float(values.std(ddof=0)),
                        "std_ddof1": float(values.std(ddof=1)), "folds": {
                            str(r["fold"]): r["metrics"][key] for r in results}}
    return {"config": reference["config"], "manifest_sha256": reference["manifest_sha256"],
            "split_sha256": reference["split_sha256"], "fold_summary": metrics,
            "pooled_out_of_fold": classification_metrics([int(r["label"]) for r in predictions],
                                                           [int(r["prediction"]) for r in predictions],
                                                           len(reference["classes"])),
            "note": "Fold dispersion is not a confidence interval and not seed variance."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test-dirs", nargs=5, required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    out = Path(a.output)
    if out.exists():
        raise FileExistsError(out)
    result = aggregate(a.test_dirs, a.manifest, a.splits)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    print(json.dumps(result["fold_summary"], indent=2))


if __name__ == "__main__":
    main()
