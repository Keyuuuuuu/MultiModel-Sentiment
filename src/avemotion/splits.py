"""Five outer folds, each with an independent held-out validation group bucket."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random

from .manifest import CLASSES, read_manifest, sha256_file, validate_records


def validate_splits(records, split):
    validate_records(records)
    by_id = {row["sample_id"]: row for row in records}
    if split.get("schema_version") != 1 or split.get("classes") != CLASSES[records[0]["dataset"]]:
        raise ValueError("Split schema or classes mismatch")
    if len(split.get("folds", [])) != 5 or sorted(f["fold"] for f in split["folds"]) != list(range(5)):
        raise ValueError("Expected exactly folds 0..4")
    test_counts = Counter()
    for fold in split["folds"]:
        part_ids, part_groups, part_speakers, part_dialogs = [], [], [], []
        for name in ["train", "val", "test"]:
            ids = fold[name]
            if not ids or len(ids) != len(set(ids)) or not set(ids).issubset(by_id):
                raise ValueError(f"Invalid {name} IDs in fold {fold['fold']}")
            part_ids.append(set(ids))
            part_groups.append({by_id[i]["group_id"] for i in ids})
            part_speakers.append({by_id[i]["speaker"] for i in ids})
            part_dialogs.append({by_id[i].get("dialog_id", i) for i in ids})
            present = {by_id[i]["label"] for i in ids}
            if present != set(range(len(split["classes"]))):
                raise ValueError(f"Missing classes in fold {fold['fold']} {name}: {present}; inspect cohort, do not silently resample")
        for partition in [part_ids, part_groups, part_speakers, part_dialogs]:
            if any(partition[a] & partition[b] for a, b in [(0, 1), (0, 2), (1, 2)]):
                raise ValueError(f"Sample/group/speaker/dialog leakage in fold {fold['fold']}")
        if set.union(*part_ids) != set(by_id):
            raise ValueError(f"Cohort does not partition fully in fold {fold['fold']}")
        test_counts.update(fold["test"])
    if set(test_counts) != set(by_id) or set(test_counts.values()) != {1}:
        raise ValueError("Every sample must be tested exactly once across five folds")
    return split


def make_splits(records, manifest_sha256, seed=2026):
    validate_records(records)
    dataset = records[0]["dataset"]
    groups = sorted({r["group_id"] for r in records})
    if dataset == "iemocap":
        if groups != [f"Session{i}" for i in range(1, 6)]:
            raise ValueError("IEMOCAP Full4 protocol requires Session1..Session5")
        buckets = [[group] for group in groups]
        protocol = "iemocap_full4_3train_1val_1test_sessions_v1"
    else:
        if len(groups) < 5:
            raise ValueError("CREMA-D split needs at least five actors")
        random.Random(seed).shuffle(groups)
        buckets = [groups[i::5] for i in range(5)]
        protocol = "crema_intended_actor5_rotating_validation_v1"
    folds = []
    for index in range(5):
        test_groups, val_groups = set(buckets[index]), set(buckets[(index + 1) % 5])
        fold = {"fold": index, "train": [], "val": [], "test": []}
        for row in sorted(records, key=lambda r: r["sample_id"]):
            part = "test" if row["group_id"] in test_groups else "val" if row["group_id"] in val_groups else "train"
            fold[part].append(row["sample_id"])
        fold["group_assignments"] = {name: sorted({r["group_id"] for r in records if r["sample_id"] in set(fold[name])})
                                     for name in ["train", "val", "test"]}
        folds.append(fold)
    result = {"schema_version": 1, "manifest_sha256": manifest_sha256, "classes": CLASSES[dataset],
              "dataset": dataset, "protocol": protocol, "seed": seed,
              "selection_policy": "Choose checkpoint and hyperparameters using validation only; no test access during fit",
              "folds": folds}
    return validate_splits(records, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    records = read_manifest(args.manifest, require_prepared=True)
    result = make_splits(records, sha256_file(args.manifest), args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(result['folds'])} folds for {len(records)} paired samples: {output}")


if __name__ == "__main__":
    main()
