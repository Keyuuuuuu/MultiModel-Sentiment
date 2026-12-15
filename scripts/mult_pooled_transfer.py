"""Refit the pooled-input MulT control on each source, then score frozen target predictions."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from avemotion.metrics import classification_metrics
from avemotion.train import sha256, write_json
from meld_and_crosscorpus_pipeline import (
    SHARED_CLASSES, adapt_target_split_domain, build_4class_split_from_cache,
)
from run_mult_pooled import fit_pooled, score_pooled


RESULTS = ROOT / "results"
SOURCES = {
    "CREMA-D": "CREMA-D/multimodal/ckpt6_tdqpoe_mae_crema/fold0/oof_stage1_cache.pt",
    "IEMOCAP": "IEMOCAP/multimodal/ckpt6_tdqpoe_mae_7s/fold0/oof_stage1_cache.pt",
}
TARGETS = {
    "CREMA-D_to_IEMOCAP": "MELD/cross_crema_to_iemo.pt",
    "CREMA-D_to_MELD": "MELD/cross_crema_to_meld.pt",
    "IEMOCAP_to_MELD": "MELD/cross_iemo_to_meld.pt",
}
REFERENCE = {
    "direct": "three_way_crosscorpus_pure_zeroshot_summary.json",
    "transductive": "three_way_crosscorpus_summary.json",
}
PARAMETERS = {"seed": 2026, "epochs": 35, "patience": 10, "batch_size": 128}


def load_cache(name):
    return torch.load(RESULTS / name, map_location="cpu", weights_only=False, mmap=True)


def ranks(scores):
    return {key: 1 + sum(other["uar"] > score["uar"] for other in scores.values())
            for key, score in scores.items()}


def verify_reference_predictions(split, reference):
    audio = split["logits_a"].softmax(-1).clamp_min(1e-12)
    video = split["logits_v"].softmax(-1).clamp_min(1e-12)
    candidates = {"Audio_Stage1": audio, "Visual_Stage1": video,
                  "Linear_060_040": 0.6 * audio + 0.4 * video,
                  "PoE_fixed_060_040": 0.6 * audio.log() + 0.4 * video.log()}
    for key, predictions in candidates.items():
        metrics = classification_metrics(split["labels"], predictions.argmax(-1), 4)
        if metrics["confusion_matrix"] != reference["models"][key]["confusion_matrix"]:
            raise ValueError(f"Target cache and {key} reference report disagree")


def write_predictions(directory, split, scores):
    p = np.asarray(scores["probabilities"])
    labels = np.asarray(split["labels"])
    predicted = np.asarray(scores["predictions"])
    ids = split["sample_ids"]
    if len(set(ids)) != len(labels) or p.shape != (len(ids), 4):
        raise ValueError("Inconsistent target identifiers or probability matrix")
    if not np.array_equal(p.argmax(axis=1), predicted) or not np.allclose(p.sum(axis=1), 1):
        raise ValueError("Invalid target probabilities")
    metrics = classification_metrics(labels, predicted, 4)
    if not np.isclose(metrics["uar"], scores["uar"], atol=1e-12, rtol=0):
        raise ValueError("Recomputed and reported UAR disagree")
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "speaker", "label", "prediction", *("p_" + c for c in SHARED_CLASSES)])
        for sample, speaker, y, yhat, prob in zip(ids, split["speakers"], labels, predicted, p, strict=True):
            writer.writerow([sample, speaker, int(y), int(yhat), *map(float, prob)])
    metrics["calibration"] = scores["calibration_metrics"]
    write_json(directory / "metrics.json", {"classes": SHARED_CLASSES, **metrics})
    with (directory / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["truth/prediction", *SHARED_CLASSES])
        for name, counts in zip(SHARED_CLASSES, metrics["confusion_matrix"], strict=True):
            writer.writerow([name, *counts])
    return metrics


def evaluate_targets(source_name, training, model, archives, out, summary):
    for direction, path in TARGETS.items():
        if direction.split("_to_")[0] != source_name:
            continue
        raw = load_cache(path)
        if raw["target_part"] != "test" or raw["classes"] != SHARED_CLASSES:
            raise ValueError(f"Invalid target partition or class order in {path}")
        target = build_4class_split_from_cache(raw["cross_eval"])
        for protocol, archive in archives.items():
            reference = archive["directions"][direction]
            split = (adapt_target_split_domain(target, training, prior_debias=True)
                     if protocol == "transductive" else target)
            if len(split["labels"]) != reference["n_target"]:
                raise ValueError(f"Invalid sample count for {protocol} {direction}")
            verify_reference_predictions(split, reference)
            scores = score_pooled(model, split, SHARED_CLASSES, device="cpu")
            new = write_predictions(out / protocol / direction, split, scores)
            previous = reference["models"]
            models = {name: metrics for name, metrics in previous.items() if name != "mult_b2"}
            models["mult_b2_pooled"] = new
            if len(models) != 10:
                raise ValueError("Ten-method reference benchmark expected")
            row = {
                "n_target": len(split["labels"]), "model_source": f"sources/{source_name}",
                "target_cache": path, "archived_mult_b2": previous["mult_b2"],
                "models": models, "rank_before": ranks(previous), "rank_after": ranks(models),
            }
            summary["protocols"][protocol][direction] = row
            print(f"{protocol} {direction}: MulT {new['uar']:.6f}, "
                  f"B2 rank {row['rank_after']['dynamic_qcal_poe']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "MULT_POOLED_001/cross")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    old = RESULTS / "TDQ_iemo/crosscorpus_3way"
    archives = {name: json.loads((old / path).read_text(encoding="utf-8"))
                for name, path in REFERENCE.items()}
    inputs = {str((RESULTS / path).relative_to(ROOT)): sha256(RESULTS / path)
              for path in (*SOURCES.values(), *TARGETS.values())}
    for path in (old / name for name in REFERENCE.values()):
        inputs[str(path.relative_to(ROOT))] = sha256(path)
    code = (
        "scripts/mult_pooled_transfer.py", "scripts/run_mult_pooled.py",
        "scripts/meld_and_crosscorpus_pipeline.py", "src/avemotion/b2_sota_baselines.py",
        "src/avemotion/dynamic_oof_fusion.py", "src/avemotion/metrics.py",
    )
    for name in code:
        destination = out / "code" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    plan = {
        "study": "MULT-POOLED-001 cross-corpus control", "classes": SHARED_CLASSES,
        "fold": 0, "feature_source": "backbone_embed", "projection": "pooled A and V at every stage",
        "selection": "source validation UAR, breaking ties within 1e-6 by lower NLL",
        "optimizer": {"name": "AdamW", "lr": 0.0005, "weight_decay": 0.05, "gradient_norm_cap": 2},
        "training": PARAMETERS, "corrupt_prob": 0.25, "device": "cpu", "intraop_threads": args.threads,
        "torch": str(torch.__version__), "python": platform.python_version(),
        "parameter_evidence": ["tmp/colab_meld3way_only.py", "scripts/meld_and_crosscorpus_pipeline.py",
                               "src/avemotion/b2_sota_baselines.py"],
        "reproduction_scope": "The archived transductive command specifies CUDA and leaves training "
        "arguments at their defaults. The direct JSON identifies its protocol but omits a launch "
        "command. Both new protocols use the same source-fitted CPU head and original documented defaults.",
        "fit_schedule": "One independent fit per source with seed reset; target labels used for scoring only.",
        "ranking": "Competition rank by decreasing unrounded UAR. Only the MulT entry is replaced.",
        "sources": SOURCES, "targets": TARGETS, "archive": REFERENCE, "sha256": inputs,
        "code_sha256": {name: sha256(out / "code" / name) for name in code},
    }
    write_json(out / "config.json", plan)
    summary = {"study": plan["study"], "classes": SHARED_CLASSES,
               "source_fits": {}, "protocols": {k: {} for k in REFERENCE}}
    for name, path in SOURCES.items():
        raw = load_cache(path)
        cache = {k: build_4class_split_from_cache(raw[k]) for k in ("oof_train", "val")}
        cache.update({"dataset": name, "fold": 0, "classes": SHARED_CLASSES,
                      "source_paths": [path], "manifest_sha256": raw.get("manifest_sha256"),
                      "split_sha256": raw.get("split_sha256")})
        train = cache["oof_train"]
        fit_dir = out / "sources" / name
        print(f"Fitting {name}: OOF n={len(train['labels'])}, validation n={len(cache['val']['labels'])}",
              flush=True)
        model, epoch = fit_pooled(cache, fit_dir, device="cpu", **PARAMETERS)
        summary["source_fits"][name] = {"best_epoch": int(epoch), "n_train": len(train["labels"]),
                                        "n_val": len(cache["val"]["labels"])}
        evaluate_targets(name, train, model, archives, out, summary)
    write_json(out / "summary.json", summary)


if __name__ == "__main__":
    main()
