"""Freeze the archived B1 Fold 0 validation cohort and report available local inputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath


HERE = Path(__file__).resolve().parent
RELEASE = HERE.parents[1]
PROTOCOL = Path("results/CREMA-D/audio/C010/A0_WavLM-Large_ft2/seed2026/fold0/R20261018-45124e47/fit/protocol")
ARCHIVE_CSV = Path("results/CREMA-D/interpretability/full_val_f0_b1/sample_level_effects.csv")
SIX_REPLAY = Path("results/CREMA-D/interpretability/replay_f0_b1/real_replay_cases.json")
B1_RUN = Path("results/CREMA-D/multimodal/ckpt5_b1_dynamic_crema/fold0")
B2_RUN = Path("results/CREMA-D/multimodal/ckpt6_tdqpoe_mae_crema/fold0")
C010 = PROTOCOL.parent / "best.pt"
MAE = Path("results/B2_colab/visual_crema_v3_mae_dfer/fold0/fit/best.pt")
SEEDS = [2026, 2027, 2028, 2029, 2030]
OFFICIAL_COMMIT = "1658cd342dff90010aa843eaeebd53610a08b1dc"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def unique(rows):
    keys = [row["sample_id"] for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate sample IDs")
    return dict(zip(keys, rows, strict=True))


def official_relative(path, subdir, key, ext):
    source = PurePosixPath(path)
    if source.parent.name != subdir or source.name != key + ext:
        raise ValueError(f"Archived official source path disagrees for {key}: {path}")
    return f"{subdir}/{source.name}"


def freeze(repo):
    manifests = unique([json.loads(line) for line in (repo / PROTOCOL / "manifest.jsonl").read_text(encoding="utf-8-sig").splitlines() if line])
    split_info = read_json(repo / PROTOCOL / "splits.json")
    fold = next(fold for fold in split_info["folds"] if fold["fold"] == 0)
    classes = split_info["classes"]
    with (repo / ARCHIVE_CSV).open(encoding="utf-8-sig", newline="") as file:
        effects = unique(list(csv.DictReader(file)))
    parts = ("train", "val", "test")
    part_sets = [set(fold[key]) for key in parts]
    group_sets = [{manifests[k]["group_id"] for k in fold[key]} for key in parts]
    if [len(p) for p in part_sets] != [4368, 1460, 1535] or [len(g) for g in group_sets] != [54, 18, 19]:
        raise ValueError("Unexpected frozen B1 partition size")
    if any(a & b for sets in (part_sets, group_sets) for i, a in enumerate(sets) for b in sets[i + 1:]):
        raise ValueError("Partition overlap detected")
    if list(effects) != fold["val"] or set(effects) != part_sets[1]:
        raise ValueError("Archived results differ from Fold 0 val identity or order")
    replay = unique(read_json(repo / SIX_REPLAY)["cases"])
    if not set(replay) <= part_sets[1]:
        raise ValueError("Existing six not contained in frozen Fold 0 val")
    output = []
    for key in fold["val"]:
        m, e = manifests[key], effects[key]
        true = int(m["label"])
        if true != int(e["true_label"]) or classes[true] != e["true_name"] or m["label_name"] != e["true_name"]:
            raise ValueError(f"Archived label differs {key}")
        fixed = int(e["l_pred"])
        if not 0 <= fixed < len(classes):
            raise ValueError(f"Archived fixed class outside class order {key}")
        if "prepared_sha256" not in m or len(m["prepared_sha256"]) != 64:
            raise ValueError(f"Invalid historical prepared SHA {key}")
        row = {
            "sample_id": key, "speaker": m["group_id"], "true_label": true, "true_name": classes[true],
            "fixed_class": classes[fixed], "fixed_class_index": fixed,
            "historical_audio_class_index": int(e["audio_pred"]),
            "historical_window_witness": {k: float(e[k]) for k in ("top_rms", "match_rms", "match_rel_rms_diff")},
            "preparation": m["preparation"], "audio_samples": m["audio_samples"], "num_frames": m["num_frames"],
            "prepared_sha256": m["prepared_sha256"], "prepared_archive_path": m["prepared_path"],
            "source_audio_rel": official_relative(m["audio_path"], "AudioWAV", key, ".wav"),
            "source_video_rel": official_relative(m["video_path"], "VideoFlash", key, ".flv"),
        }
        if key in replay:
            old = replay[key]
            probabilities = old["interventions"]["clean"]["learnable_probs"]
            replay_argmax = max(range(len(classes)), key=probabilities.__getitem__)
            row["existing_six"] = {
                "fixed_class": classes[replay_argmax], "same_fixed_class": fixed == replay_argmax,
                "target_s": old["audio"]["top_chunk_s"], "control_s": old["audio"]["match_chunk_s"],
            }
        output.append(row)
    return classes, output


def availability(rows, release, additional_media, added_prepared):
    # This pass enumerates exact expected paths and reports existence only. Inference verifies file evidence.
    existing = Counter()
    available = []
    for row in rows:
        key = row["sample_id"]
        raw_candidates = [
            (release / "media" / (key + ".wav"), release / "media" / (key + ".flv")),
            (additional_media / (key + ".wav"), additional_media / (key + ".flv")),
            (additional_media / row["source_audio_rel"], additional_media / row["source_video_rel"]),
        ]
        audio = any(a.is_file() for a, _ in raw_candidates)
        video = any(v.is_file() for _, v in raw_candidates)
        paired = any(a.is_file() and v.is_file() for a, v in raw_candidates)
        local_prepared = (added_prepared / (key + ".npz")).is_file()
        existing["raw_audio"] += audio
        existing["raw_video"] += video
        existing["paired_raw"] += paired
        existing["historical_candidate_prepared"] += local_prepared
        if paired or local_prepared:
            available.append(key)
    return dict(existing), available


def path_receipt(repo, rel):
    path = repo / rel
    return {"path": rel.as_posix(), "exists": path.is_file(), **({"bytes": path.stat().st_size} if path.is_file() else {})}


def write(args):
    repo = args.repo.resolve()
    classes, rows = freeze(repo)
    manifest = args.out / "manifest.jsonl"
    args.out.mkdir(parents=True, exist_ok=True)
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows), encoding="utf-8")
    if unique([json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]) != unique(rows):
        raise ValueError("Manifest round-trip failed")
    source_files = [PROTOCOL / "manifest.jsonl", PROTOCOL / "splits.json", ARCHIVE_CSV, SIX_REPLAY]
    fit_summaries = [B1_RUN / "fit/fit_summary.json", C010.parent / "fit_summary.json", MAE.parent / "fit_summary.json", B2_RUN / "fit/fit_summary.json"]
    locations = [B1_RUN / "fit/best.pt", C010, MAE, B2_RUN / "fit/best.pt", B2_RUN / "oof_stage1_cache.pt"]
    for where, fit in zip(locations[:4], fit_summaries, strict=True):
        if where.parent != fit.parent:
            raise ValueError("Weights and run summaries must share fit directory")
    availability_counts, available_ids = availability(rows, args.release, args.media, args.prepared)
    tree_file = args.out / "source_tree.json"
    commit_file = args.out / "source_commit.json"
    tree_membership = None
    if tree_file.is_file() and commit_file.is_file():
        commit, tree = read_json(commit_file), read_json(tree_file)
        paths = {item["path"] for item in tree["tree"] if item["type"] == "blob"}
        if commit["sha"] != OFFICIAL_COMMIT or tree["sha"] != commit["tree"]["sha"] or tree["truncated"]:
            raise ValueError("Unexpected official tree identity")
        tree_membership = sum(r["source_audio_rel"] in paths and r["source_video_rel"] in paths for r in rows)
        if tree_membership != len(rows):
            raise ValueError("Some locked val media are not in the pinned official tree")
    evidence = {
        "schema_version": 1, "cohort": "CREMA-D original paired quality-v2 Fold 0 validation", "n": len(rows),
        "n_actors": len({r["speaker"] for r in rows}), "classes": classes,
        "true_class_counts": dict(sorted(Counter(r["true_name"] for r in rows).items())),
        "fixed_class_counts": dict(sorted(Counter(r["fixed_class"] for r in rows).items())),
        "archived_strict_rms_n": sum(r["historical_window_witness"]["match_rel_rms_diff"] <= .15 for r in rows),
        "freeze_manifest_sha256": sha256(manifest),
        "source_hashes": {p.as_posix(): sha256(repo / p) for p in source_files},
        "official_media": {"repository": "CheyneyComputerScience/CREMA-D", "revision": OFFICIAL_COMMIT,
                           "n_pair_ids_from_archived_preparation_manifest": len(rows), "n_pairs_in_pinned_git_tree": tree_membership,
                           "verified_current_bytes": "Each staged file requires separate pinned integrity verification."},
        "input_availability": {"counts_by_exact_local_path_existence": availability_counts,
                               "candidate_ids": available_ids,
                               "primary_prepared_candidate_dir": str(args.prepared),
                               "additional_media_dir": str(args.media),
                               "six_media_dir_checked": str(args.release / "media")},
        "checkpoint_files": [path_receipt(repo, p) for p in locations],
        "fit_metadata": {p.as_posix(): {"sha256": sha256(repo / p), "recorded_weight_sha256": read_json(repo / p).get("checkpoint_sha256")}
                         for p in fit_summaries if (repo / p).is_file()},
        "target_class_source": "Original B1 full-validation CSV l_pred, for every member; existing representative six use separate saved replay.",
        "target_window_source": "Unique pair satisfying full-validation B1 RMS witnesses; no gradient reranking is substituted inside archive-locked cohort.",
        "noise_seeds": SEEDS,
        "next_compute_minimum": {"audio_forwards": len(rows) * (1 + 2 + 2 * len(SEEDS)),
                                 "visual_forwards": len(rows), "fusion_forwards": len(rows) * (1 + 2 + 2 * len(SEEDS))},
    }
    (args.out / "readiness.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: evidence[k] for k in ("n", "n_actors", "archived_strict_rms_n", "input_availability", "next_compute_minimum")}, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path("I:/MultiModel-Sentiment"))
    p.add_argument("--release", type=Path, default=RELEASE)
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--media", type=Path, default=HERE / "source")
    p.add_argument("--prepared", type=Path, default=Path("I:/MultiModel-Sentiment/data/crema_npz_v1"))
    write(p.parse_args())


if __name__ == "__main__":
    main()
