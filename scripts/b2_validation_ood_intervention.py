"""Within-checkpoint ablation of both branch OOD scores during validation inference."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from b2_five_fold_validation_stress import (
    CORPORA, CPU, OUT, ROOT, _baseline_probs_from_logits, cib, classification_metrics, file_hash,
)


DEST = OUT / "ood_intervention"
CONDITIONS = ("cached_clean", "visual_conflict", "waveform_clean", "audio_snr_0db")


def zero_scores(raw_a, raw_v, la, lv, pa, pv):
    return torch.zeros_like(pa), torch.zeros_like(pv)


def matching_order(data, val, path):
    positions = {uid: i for i, uid in enumerate(data["sample_ids"])}
    if len(positions) != len(data["sample_ids"]) or set(positions) != set(val["sample_ids"]):
        raise ValueError(f"Different validation IDs in {path}")
    return [positions[uid] for uid in val["sample_ids"]]


def load_audio(path, val):
    data = torch.load(path, map_location=CPU, weights_only=False)
    order = matching_order(data, val, path)
    if not torch.equal(torch.as_tensor(data["labels"])[order], val["labels"]):
        raise ValueError(f"Different validation labels in {path}")
    return data["logits_a"][order], data["backbone_a"][order]


@torch.inference_mode()
def run_condition(dataset, fold, condition, audio_bundle=None, visual_bundle=None, first_transfer=False):
    run_dir = ROOT / "results" / dataset / "multimodal" / CORPORA[dataset][0] / f"fold{fold}"
    cache_path = run_dir / "oof_stage1_cache.pt"
    head_path = run_dir / "fit/best.pt"
    cache = torch.load(cache_path, weights_only=False, map_location=CPU, mmap=True)
    val = cache["val"]
    ids, labels, classes = val["sample_ids"], val["labels"].numpy(), cache["classes"]
    if first_transfer:
        if dataset != "CREMA-D":
            raise ValueError("The first-transfer head archive is for CREMA-D")
        from crema_b2_archived_stress import SOURCES, load_original_head
        head_path = SOURCES / f"fold{fold}_best.pt"
        source_path = SOURCES / "dynamic_oof_fusion.py"
        model = load_original_head(fold).core
        destination = DEST / "first_transfer"
    else:
        source_path = ROOT / "src/avemotion/dynamic_oof_fusion.py"
        model = cib._load_b1_fusion_adapter(head_path, CPU).core
        destination = DEST
    model.eval()
    idx = {uid: i for i, uid in enumerate(ids)}
    donors = np.arange(len(ids))
    inputs = [cache_path, head_path, source_path]
    if condition == "visual_conflict":
        pairs_path = OUT / dataset / f"fold{fold}" / "conflict_offset_0.csv"
        inputs.append(pairs_path)
        with pairs_path.open(encoding="utf-8", newline="") as handle:
            pairs = list(csv.DictReader(handle))
        if [p["target_id"] for p in pairs] != ids:
            raise ValueError(f"Primary-draw target mismatch in {pairs_path}")
        donors = np.array([idx[p["donor_id"]] for p in pairs])
        if np.any(labels == labels[donors]):
            raise ValueError("Different-label conflict condition required")
    vl, vb = val["logits_v"][donors], val["backbone_v"][donors]
    if condition in ("waveform_clean", "audio_snr_0db"):
        if audio_bundle is None:
            raise ValueError(f"Provide an audio bundle for {condition}")
        inputs.append(audio_bundle)
        if visual_bundle is None:
            al, ab = load_audio(audio_bundle, val)
        else:
            manifest = audio_bundle.with_name("inputs.json")
            inputs.extend([visual_bundle, manifest])
            info = json.loads(manifest.read_text(encoding="utf-8"))
            label_map = {r["sample_id"]: r["label"] for r in info["rows"]}
            if info["classes"] != classes or any(label_map[uid] != labels[i] for i, uid in enumerate(ids)):
                raise ValueError("Waveform provenance labels do not match this fold")
            ad = torch.load(audio_bundle, map_location=CPU, weights_only=False)
            vd = torch.load(visual_bundle, map_location=CPU, weights_only=False)
            ai = matching_order(ad, val, audio_bundle)
            vi = matching_order(vd, val, visual_bundle)
            audio_key = "clean" if condition == "waveform_clean" else "noise"
            al, ab = ad[audio_key]["logits"][ai], ad[audio_key]["backbone"][ai]
            vl, vb = vd["clean"]["logits"][vi], vd["clean"]["backbone"][vi]
    else:
        if audio_bundle is not None or visual_bundle is not None:
            raise ValueError(f"Unexpected audio bundle for {condition}")
        al, ab = val["logits_a"], val["backbone_a"]
    batch = {"logits_a": al, "penult_a": ab, "logits_v": vl, "penult_v": vb}
    present = torch.ones(len(ids), dtype=torch.bool)
    full = model(batch, present_a=present, present_v=present)
    with patch.object(model, "_compute_ood_scores", side_effect=zero_scores):
        zero = model(batch, present_a=present, present_v=present)
    if torch.count_nonzero(zero["d_ood_a"]) or torch.count_nonzero(zero["d_ood_v"]):
        raise ValueError("Score intervention failed")
    if condition == "visual_conflict":
        original = {"logits_a": al, "penult_a": ab, "logits_v": val["logits_v"], "penult_v": val["backbone_v"]}
        clean = model(original, present_a=present, present_v=present)
        discrepancy = float((full["d_ood_v"] - clean["d_ood_v"][donors]).abs().max())
        if discrepancy > 1e-5:
            raise ValueError(f"Visual score differs for the same donor by {discrepancy}")
    else:
        discrepancy = None
    scores = {"b2": full["logits"].softmax(-1).numpy(), "b2_zero_scores": zero["logits"].softmax(-1).numpy(),
              "fixed_poe": _baseline_probs_from_logits(al, vl)[-1].numpy()}
    if any(not np.isfinite(probs).all() for probs in scores.values()):
        raise ValueError("Non-finite posterior")
    predictions = {name: p.argmax(1) for name, p in scores.items()}
    metrics = {name: classification_metrics(labels, p, len(classes)) for name, p in predictions.items()}
    print(f"{dataset} fold {fold} {condition}, original-minus-zero UAR "
          f"{100*(metrics['b2']['uar']-metrics['b2_zero_scores']['uar']):+.2f} pp", flush=True)
    dest = destination / dataset / f"fold{fold}"
    dest.mkdir(parents=True, exist_ok=True)
    csv_path = dest / f"{condition}.csv"
    fields = ["target_id", "target_speaker", "target_label", "donor_id", "donor_label",
              "d_ood_a", "d_ood_v", "s_trust_a", "s_trust_v"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields + list(predictions) + [f"{name}_p{k}" for name in scores for k in range(len(classes))])
        for i, j in enumerate(donors):
            writer.writerow([ids[i], val["speakers"][i], labels[i], ids[j], labels[j],
                             *(float(full[k][i].item()) for k in fields[5:9]),
                             *(p[i] for p in predictions.values()), *(v for p in scores.values() for v in p[i].tolist())])
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if [r["target_id"] for r in rows] != ids:
        raise ValueError("Target ID order changed")
    for name in predictions:
        reread = [int(r[name]) for r in rows]
        if classification_metrics(labels, reread, len(classes)) != metrics[name]:
            raise ValueError(f"Inconsistent {name} predictions in {csv_path}")
    primary_ref = None
    if condition in ("cached_clean", "visual_conflict"):
        key = "clean" if condition == "cached_clean" else "conflict_offset_0"
        primary_ref = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        primary_ref = primary_ref["datasets"][dataset]["folds"][fold]["conditions"][key]
        reference_names = ("fixed_poe",) if first_transfer else ("b2", "fixed_poe")
        if any(primary_ref[name] != metrics[name] for name in reference_names):
            raise ValueError("Original evaluation differs from primary study")
    metrics["delta_uar_original_minus_zero_pp"] = 100 * (metrics["b2"]["uar"] - metrics["b2_zero_scores"]["uar"])
    report = {"dataset": dataset, "fold": fold, "condition": condition, "classes": classes, "n": len(ids),
              "head_revision": "first_transfer" if first_transfer else "current",
              "inputs": {p.resolve().relative_to(ROOT).as_posix(): file_hash(p) for p in inputs},
              "rows_sha256": file_hash(csv_path), "protocol_sha256": file_hash(OUT / "ood_intervention_protocol.md"),
              "script_sha256": file_hash(Path(__file__)), "metrics": metrics,
              "nonzero_ood_audio": int((full["d_ood_a"] > 0).sum()), "nonzero_ood_visual": int((full["d_ood_v"] > 0).sum()),
              "flipped_predictions": int((predictions["b2"] != predictions["b2_zero_scores"]).sum()),
              "max_same_donor_visual_ood_abs_diff": discrepancy}
    if first_transfer:
        report["source_extension_protocol_sha256"] = file_hash(OUT / "ood_archive_protocol.md")
    if condition == "visual_conflict":
        report["predicted_donor_label"] = {name: int((pred == labels[donors]).sum()) for name, pred in predictions.items()}
    (dest / f"{condition}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def summarize(destination=DEST):
    cells = []
    for dataset in CORPORA:
        for condition in CONDITIONS:
            files = sorted((destination / dataset).glob(f"fold*/{condition}.json"))
            if not files:
                continue
            reports = [json.loads(f.read_text(encoding="utf-8")) for f in files]
            cell = {"dataset": dataset, "condition": condition, "folds": [r["fold"] for r in reports],
                    "n": sum(r["n"] for r in reports), "nonzero_ood_audio": sum(r["nonzero_ood_audio"] for r in reports),
                    "nonzero_ood_visual": sum(r["nonzero_ood_visual"] for r in reports),
                    "flipped_predictions": sum(r["flipped_predictions"] for r in reports)}
            if cell["folds"] == list(range(5)):
                cell["equal_fold_means"] = {name + "_uar": float(np.mean([r["metrics"][name]["uar"] for r in reports]))
                                            for name in ("b2", "b2_zero_scores", "fixed_poe")}
                cell["equal_fold_means"]["original_minus_zero_pp"] = float(
                    np.mean([r["metrics"]["delta_uar_original_minus_zero_pp"] for r in reports]))
            if condition == "visual_conflict":
                cell["predicted_donor_label"] = {k: sum(r["predicted_donor_label"][k] for r in reports)
                                                 for k in ("b2", "b2_zero_scores", "fixed_poe")}
                cell["max_same_donor_visual_ood_abs_diff"] = max(r["max_same_donor_visual_ood_abs_diff"] for r in reports)
            cells.append(cell)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "summary.json").write_text(json.dumps(cells, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=CORPORA)
    parser.add_argument("--fold", type=int, choices=range(5))
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--audio-bundle", type=Path)
    parser.add_argument("--visual-bundle", type=Path)
    parser.add_argument("--first-transfer", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not args.first_transfer and args.dataset is None and args.fold is None and args.condition is None and args.audio_bundle is None and args.visual_bundle is None:
        for dataset in CORPORA:
            for fold in range(5):
                for condition in CONDITIONS[:2]:
                    run_condition(dataset, fold, condition)
    elif args.dataset is None or args.fold is None or args.condition is None:
        parser.error("Specifying a run requires dataset, fold and condition")
    else:
        run_condition(args.dataset, args.fold, args.condition, args.audio_bundle, args.visual_bundle, args.first_transfer)
    summarize(DEST / "first_transfer" if args.first_transfer else DEST)


if __name__ == "__main__":
    main()
