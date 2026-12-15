"""Paired outer-validation replay of frozen B2 heads under visual label conflict."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from xai_iemocap_and_robustness import (
    _baseline_probs_from_logits,
    build_derangement_indices,
    cib,
    classification_metrics,
    eval_calibrated_poe,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/B2_FIVE_FOLD_VALIDATION_STRESS"
CORPORA = {
    "CREMA-D": ("ckpt6_tdqpoe_mae_crema", "TDQ_crema/crema_f0_tdqpoe_robustness"),
    "IEMOCAP": ("ckpt6_tdqpoe_mae_7s", "TDQ_iemo/iemo_f0_tdqpoe_robustness_aligned"),
}
CPU = torch.device("cpu")
OFFSETS = (0, 100, 200, 300, 400)
MODELS = ("b2", "fixed_poe")


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@torch.inference_mode()
def score(model, labels, logits_a, backbone_a, logits_v, backbone_v):
    """Apply the archived raw-audit fusion rules to identical branch inputs."""
    probs = {
        "b2": eval_calibrated_poe(
            model, logits_a, logits_v, backbone_a, backbone_v, CPU, (0.50, 0.85)
        )["probs"].numpy(),
        "fixed_poe": _baseline_probs_from_logits(logits_a, logits_v)[-1].numpy(),
    }
    metrics = {}
    for name, values in probs.items():
        if not np.isfinite(values).all() or not np.allclose(values.sum(1), 1, atol=1e-6):
            raise ValueError(f"Invalid probability vector from {name}")
        metrics[name] = classification_metrics(labels, values.argmax(1), values.shape[1])
    metrics["delta_uar_pp"] = 100 * (metrics["b2"]["uar"] - metrics["fixed_poe"]["uar"])
    return metrics, probs


def verify_export(path, source, metrics, n_classes):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_id = {uid: i for i, uid in enumerate(source["sample_ids"])}
    expected = np.asarray(source["labels"])
    if len(rows) != len(expected):
        raise ValueError("Validation row count differs")
    for i, row in enumerate(rows):
        j = by_id[row["donor_id"]]
        if (row["target_id"] != source["sample_ids"][i]
                or row["target_speaker"] != source["speakers"][i]
                or row["donor_speaker"] != source["speakers"][j]
                or int(row["target_label"]) != expected[i]
                or int(row["donor_label"]) != expected[j]):
            raise ValueError(f"Invalid target/donor row {i} in {path}")
    for name in MODELS:
        pred = np.asarray([int(r[name + "_pred"]) for r in rows])
        probs = np.array([[float(r[f"{name}_p{c}"]) for c in range(n_classes)] for r in rows])
        if not np.array_equal(pred, probs.argmax(1)):
            raise ValueError(f"Posterior/prediction mismatch in {path}")
        recalc = classification_metrics(expected, pred, n_classes)
        if recalc != metrics[name]:
            raise ValueError(f"Serialized metrics mismatch in {path}")


def export_rows(path, val, donors, probs):
    fields = ["target_id", "target_speaker", "target_label", "donor_id", "donor_speaker", "donor_label"]
    n_classes = probs["b2"].shape[1]
    for name in MODELS:
        fields += [f"{name}_pred"] + [f"{name}_p{c}" for c in range(n_classes)]
    ids, speakers, labels = val["sample_ids"], val["speakers"], val["labels"].tolist()
    pred = {name: values.argmax(1) for name, values in probs.items()}
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for i, j in enumerate(donors):
            row = [ids[i], speakers[i], labels[i], ids[j], speakers[j], labels[j]]
            for name in MODELS:
                row.extend([int(pred[name][i]), *probs[name][i].tolist()])
            writer.writerow(row)


def run_fold(dataset, route, fold):
    directory = ROOT / "results" / dataset / "multimodal" / route / f"fold{fold}"
    cache_path = directory / "oof_stage1_cache.pt"
    head_path = directory / "fit/best.pt"
    reference_path = directory / "val_comparison.json"
    cache = torch.load(cache_path, map_location=CPU, weights_only=False, mmap=True)
    head = cib._load_b1_fusion_adapter(head_path, CPU)
    if cache["fold"] != fold or head.embed_source != "backbone_embed":
        raise ValueError(f"Unexpected cache fold or input representation in {directory}")
    val = cache["val"]
    labels = val["labels"].numpy()
    classes = cache["classes"]
    ids, speakers = val["sample_ids"], val["speakers"]
    if len(set(ids)) != len(labels) or len(ids) != len(speakers):
        raise ValueError("Duplicated utterance ID or missing speaker")
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    dest = OUT / dataset / f"fold{fold}"
    dest.mkdir(parents=True, exist_ok=True)
    results = {
        "fold": fold, "classes": classes, "n": len(ids), "speakers": sorted(set(speakers)),
        "inputs": {str(p.relative_to(ROOT).as_posix()): file_hash(p)
                   for p in (cache_path, head_path, reference_path)},
        "cache_audio_checkpoint_metadata": cache["audio_ckpt"],
        "cache_visual_checkpoint_metadata": cache["visual_ckpt"],
        "manifest_sha256": cache["manifest_sha256"], "split_sha256": cache["split_sha256"],
        "conditions": {},
    }
    for offset in (None, *OFFSETS):
        seed = None if offset is None else 2026 + fold + offset
        if seed is None:
            donors = np.arange(len(ids))
            condition = "clean"
        else:
            donors = build_derangement_indices(labels, True, np.random.default_rng(seed))
            if (labels[donors] == labels).any():
                raise ValueError("Visual donor must have a different ground-truth label")
            condition = f"conflict_offset_{offset}"
        metrics, probabilities = score(
            head, labels, val["logits_a"], val["backbone_a"],
            val["logits_v"][donors], val["backbone_v"][donors],
        )
        if seed is None:
            for name, ref in zip(MODELS, ("DynamicQCalPoe", "PoE_fixed_060_040"), strict=True):
                if not np.isclose(metrics[name]["uar"], reference[ref]["uar"], rtol=0, atol=1e-10):
                    raise ValueError(f"Clean UAR in {directory}: {name} {metrics[name]['uar']} vs {reference[ref]['uar']}")
        csv_path = dest / (condition + ".csv")
        export_rows(csv_path, val, donors, probabilities)
        verify_export(csv_path, val, metrics, len(classes))
        results["conditions"][condition] = {
            "seed": seed, "unique_donors": int(len(set(donors))),
            "rows": csv_path.relative_to(OUT).as_posix(), "sha256": file_hash(csv_path), **metrics,
        }
    return results, set(ids), set(speakers)


def fold_mean(folds, key):
    entries = [fold["conditions"][key] for fold in folds]
    return {**{name + "_uar": float(np.mean([e[name]["uar"] for e in entries])) for name in MODELS},
            "delta_uar_pp": float(np.mean([e["delta_uar_pp"] for e in entries]))}


def main():
    torch.set_num_threads(2)
    report = {
        "protocol_sha256": file_hash(OUT / "protocol.md"),
        "script_sha256": file_hash(Path(__file__)),
        "torch_version": torch.__version__, "numpy_version": np.__version__, "datasets": {},
    }
    fold_rows = []
    for dataset, (route, archive_dir) in CORPORA.items():
        folds = []
        ids, speakers = set(), set()
        for i in range(5):
            fold, fold_ids, fold_speakers = run_fold(dataset, route, i)
            if ids.intersection(fold_ids) or speakers.intersection(fold_speakers):
                raise ValueError(f"Overlapping validation groups in {dataset} Fold {i}")
            ids.update(fold_ids)
            speakers.update(fold_speakers)
            folds.append(fold)
            for key, result in fold["conditions"].items():
                fold_rows.append([dataset, i, fold["n"], len(fold["speakers"]), key, result["seed"],
                                  result["b2"]["uar"], result["fixed_poe"]["uar"], result["delta_uar_pp"]])
        archive_path = ROOT / "results" / archive_dir / "robustness_summary.json"
        archive = json.loads(archive_path.read_text(encoding="utf-8"))
        historical = {}
        for group, key in (("conditions", "clean"), ("conditions", "av_mismatch_visual_conflict"),
                           ("noise_conditions", "audio_snr_0db")):
            c = archive[group][key]
            historical[key] = {"b2_uar": c["learnable_poe"]["uar"], "fixed_poe_uar": c["poe_fixed"]["uar"],
                               "delta_uar_pp": 100 * (c["learnable_poe"]["uar"] - c["poe_fixed"]["uar"])}
        means = {key: fold_mean(folds, key) for key in folds[0]["conditions"]}
        deltas = [means[f"conflict_offset_{x}"]["delta_uar_pp"] for x in OFFSETS]
        report["datasets"][dataset] = {
            "n_distinct_utterances": len(ids), "n_distinct_speakers": len(speakers),
            "folds": folds, "equal_fold_mean": means,
            "conflict_seed_schedule_delta_range_pp": [min(deltas), max(deltas)],
            "archived_raw_fold0": {"source": archive_path.relative_to(ROOT).as_posix(),
                                   "sha256": file_hash(archive_path), "conditions": historical},
        }
    with (OUT / "fold_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "fold", "n", "n_speakers", "condition", "seed",
                         "b2_uar", "fixed_poe_uar", "delta_uar_pp"])
        writer.writerows(fold_rows)
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
