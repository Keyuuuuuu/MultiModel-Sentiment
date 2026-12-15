"""Score the original visual-conflict draw on the re-encoded CREMA-D clean and 0 dB cohort."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from b2_five_fold_validation_stress import CPU, cib, score
from xai_iemocap_and_robustness import build_derangement_indices, classification_metrics

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/CREMA-D/robustness/b2_validation_0db_20261128"


def visual_donors(rows, labels):
    """Replay the draws preceding visual conflict in run_robustness_audit."""
    rng = np.random.default_rng(2026)
    for row in rows:
        rng.permutation(max(4, int(round(row["audio_samples"] / 4000))))
    for row in rows:
        frames = np.arange(row["num_frames"])
        if len(frames) > 1:
            rng.shuffle(frames)
    build_derangement_indices(labels, False, rng)
    return build_derangement_indices(labels, True, rng)


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def evaluate_fold(fold, run):
    out = run / f"fold{fold}"
    completed = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    clean = torch.load(out / "audio_clean.pt", map_location=CPU, weights_only=True)
    val = torch.load(ROOT / completed["frozen_cache"], map_location=CPU, weights_only=True, mmap=True)["val"]
    by_id = {sid: i for i, sid in enumerate(val["sample_ids"])}
    ids, labels = clean["sample_ids"], clean["labels"].numpy()
    ix = np.array([by_id[sid] for sid in ids])
    if set(ids) != set(by_id) or not np.array_equal(labels, val["labels"][ix]):
        raise ValueError("Visual/audio validation inputs or labels disagree")
    manifest = ROOT / Path(completed["audio_checkpoint"]).parent / "protocol/manifest.jsonl"
    records = {row["sample_id"]: row for line in manifest.read_text(encoding="utf-8").splitlines()
               if (row := json.loads(line))}
    rows = [records[sid] for sid in ids]
    donors = visual_donors(rows, labels)
    if np.any(labels == labels[donors]):
        raise ValueError("A visual donor has the same emotion as the target")
    head = cib._load_b1_fusion_adapter((ROOT / completed["frozen_cache"]).parent / "fit/best.pt", CPU)
    fmetrics = {}
    with (out / "paired_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["condition", "sample_id", "speaker", "label", "visual_donor_id", "visual_donor_label",
                         "audio_pred", "visual_pred", "fixed_poe_pred", "b2_pred"])
        for name in ("clean", "snr_0db", "visual_conflict"):
            use = donors if name == "visual_conflict" else np.arange(len(ids))
            branch = torch.load(out / "audio_snr_0db.pt", weights_only=True, map_location=CPU) if name == "snr_0db" else clean
            if branch["sample_ids"] != ids or not np.array_equal(branch["labels"], labels):
                raise ValueError("Audio condition changed the validation cohort/order")
            a, v = branch["logits_a"], val["logits_v"][ix[use]]
            metrics, probs = score(head, labels, a, branch["backbone_a"], v, val["backbone_v"][ix[use]])
            pred_a, pred_v = a.argmax(1).numpy(), v.argmax(1).numpy()
            pred_f, pred_b = (probs[key].argmax(1) for key in ("fixed_poe", "b2"))
            if name != "visual_conflict":
                with np.load(out / f"predictions_{name}.npz", allow_pickle=False) as first_pass:
                    for key in ("b2", "fixed_poe"):
                        np.testing.assert_array_equal(probs[key], first_pass[key])
            else:
                np.savez_compressed(out / "predictions_visual_conflict.npz", sample_ids=np.asarray(ids),
                                    visual_donor_ids=np.asarray(ids)[donors], labels=labels, **probs)
            for key, pred in (("audio_only", pred_a), ("visual_only", pred_v)):
                metrics[key] = classification_metrics(labels, pred, len(completed["classes"]))
            metrics["b2_correct_fixed_wrong"] = int(((pred_b == labels) & (pred_f != labels)).sum())
            metrics["fixed_correct_b2_wrong"] = int(((pred_b != labels) & (pred_f == labels)).sum())
            fmetrics[name] = metrics
            writer.writerows((name, sid, row["speaker"], labels[i], ids[use[i]], labels[use[i]],
                              pred_a[i], pred_v[i], pred_f[i], pred_b[i]) for i, (sid, row) in enumerate(zip(ids, rows)))
    result = dict(fold=fold, n=len(ids), condition_metrics=fmetrics, unique_donors=len(set(donors)),
                  donor_indices_sha256=hashlib.sha256(donors.astype("<i8").tobytes()).hexdigest(),
                  audio_argmax_disagreements_with_cached_clean=completed["conditions"]["clean"]["audio_argmax_disagreements_vs_stored_clean"])
    write_json(out / "paired_summary.json", result)
    return result


def summarize(folds, run):
    all_rows = []
    for fold in folds:
        for condition, metrics in fold["condition_metrics"].items():
            all_rows.append({"fold": fold["fold"], "n": fold["n"], "condition": condition,
                             **{m: metrics[m]["uar"] for m in ("b2", "fixed_poe", "audio_only", "visual_only")},
                             "delta_uar_pp": metrics["delta_uar_pp"]})
    with (run / "paired_fold_uar.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=all_rows[0])
        writer.writeheader()
        writer.writerows(all_rows)
    summary = {}
    for cond in ("clean", "snr_0db", "visual_conflict"):
        values = [row for row in all_rows if row["condition"] == cond]
        summary[cond] = {key: float(np.mean([r[key] for r in values]))
                         for key in ("b2", "fixed_poe", "audio_only", "visual_only", "delta_uar_pp")}
        summary[cond]["fold_delta_uar_pp"] = [r["delta_uar_pp"] for r in values]
    ids, speakers, positions = set(), set(), 0
    for fold in folds:
        with (run / f"fold{fold['fold']}/paired_predictions.csv").open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["condition"] == "clean":
                    positions += 1
                    ids.add(row["sample_id"])
                    speakers.add(row["speaker"])
    archived = ROOT / "results/TDQ_crema/crema_f0_tdqpoe_robustness/robustness_summary.json"
    original = json.loads(archived.read_text(encoding="utf-8"))
    comparisons = {}
    for name, ref in (("clean", original["conditions"]["clean"]),
                      ("snr_0db", original["noise_conditions"]["audio_snr_0db"]),
                      ("visual_conflict", original["conditions"]["av_mismatch_visual_conflict"])):
        ours = folds[0]["condition_metrics"][name]
        comparisons[name] = {m: 100 * (ours[m]["uar"] - ref[k]["uar"]) for m, k in (
            ("audio_only", "audio_only"), ("visual_only", "visual_only"), ("fixed_poe", "poe_fixed"), ("b2", "learnable_poe"))}
    write_json(run / "paired_summary.json", dict(dataset="CREMA-D", split="outer validation only", classes=original["classes"],
               fold_sizes=[r["n"] for r in folds], validation_positions=positions, unique_utterances=len(ids), unique_speakers=len(speakers),
               equal_fold_mean_uar=summary, fold0_replay_minus_historical_uar_pp=comparisons,
               audio_argmax_disagreements_with_cached_clean=[r["audio_argmax_disagreements_with_cached_clean"] for r in folds],
               test_evaluated=False, fine_tuned=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
    args = parser.parse_args()
    torch.set_num_threads(2)
    results = [evaluate_fold(fold, args.run) for fold in args.folds]
    if args.folds == list(range(5)):
        summarize(results, args.run)
