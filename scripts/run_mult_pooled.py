"""MULT_POOLED_001. Fit a MulT-style head using pooled inputs in every partition."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avemotion.b2_sota_baselines import (
    _class_weights_from_labels, _extract_feature_batch, _seed_everything,
    build_b2_oof_model, evaluate_b2_split,
)
from avemotion.manifest import sha256_file
from avemotion.metrics import classification_metrics
from avemotion.reporting import logged_output, write_classification_report, write_predictions

ARCH = "mult_b2_pooled"
EMBED = "backbone_embed"
CORRUPT = 0.25
LR = 5e-4
DECAY = 0.05
CACHE_ROOTS = {
    "crema": ROOT / "results/CREMA-D/multimodal/ckpt6_tdqpoe_mae_crema",
    "iemocap": ROOT / "results/IEMOCAP/multimodal/ckpt6_tdqpoe_mae_7s",
}


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def pooled_split(split):
    # A few old test caches contain unused sequence tensors. Avoid transferring them.
    return {name: value for name, value in split.items() if name not in ("seq_a", "seq_v")}


def score_pooled(model, split, classes, device, output=None):
    metrics = evaluate_b2_split(
        model, pooled_split(split), len(classes), torch.device(device),
        embed_source=EMBED, return_probabilities=True,
    )
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        metrics_only = {k: v for k, v in metrics.items() if k not in ("predictions", "probabilities", "labels")}
        rows = (dict(sample_id=sid, label=y, prediction=p, probabilities=probs)
                for sid, y, p, probs in zip(split["sample_ids"], metrics["labels"], metrics["predictions"],
                                             metrics["probabilities"], strict=True))
        write_predictions(output / "predictions.csv", rows, list(range(len(classes))))
        write_classification_report(output, metrics_only, classes, "Locked pooled-input MulT-style predictions")
        save_json(output / "metrics.json", metrics_only)
    return metrics


def plot_epochs(output, rows, best_epoch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for ax, key in zip(axes.flat, ("loss", "uar", "wa", "macro_f1")):
        for split in ("train", "val"):
            label = split
            if key == "loss":
                label += " objective" if split == "train" else " NLL"
            ax.plot(epochs, [r[f"{split}_{key}"] for r in rows], label=label)
        ax.axvline(best_epoch, color="gray", ls="--")
        ax.set(xlabel="Epoch", ylabel=key.replace("_", " ").upper())
        ax.legend()
    axes.flat[4].plot(epochs, [r["learning_rate"] for r in rows])
    axes.flat[4].set(xlabel="Epoch", ylabel="Learning rate")
    axes.flat[5].set_visible(False)
    fig.savefig(output / "learning_curves.png", dpi=150)
    plt.close(fig)


def fit_pooled(cache, output, *, seed, epochs, device, patience=10, batch_size=128):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    classes = cache["classes"]
    train, val = pooled_split(cache["oof_train"]), pooled_split(cache["val"])
    adim, vdim = (train[f"backbone_{m}"].shape[-1] for m in ("a", "v"))
    config = {
        "experiment": "MULT_POOLED_001", "architecture": ARCH, "dataset": cache.get("dataset"),
        "fold": cache.get("fold"), "seed": seed, "classes": list(classes),
        "source": cache.get("source_paths"), "manifest_sha256": cache.get("manifest_sha256"),
        "split_sha256": cache.get("split_sha256"), "epochs": epochs, "patience": patience,
        "batch_size": batch_size, "lr": LR, "weight_decay": DECAY, "optimizer": "AdamW",
        "clip_grad_norm": 2.0, "corrupt_loss_weight": CORRUPT, "embed_source": EMBED,
        "audio_dim": adim, "visual_dim": vdim, "dim": 64, "tokens_per_pooled_input": 8,
        "layers": 2, "heads": 4, "dropout": 0.25, "aux_loss_weight": 0.15,
        "label_smoothing_clean": 0.05, "selection": "max validation UAR, then minimum NLL (UAR tolerance 1e-6)",
        "train_metrics": "clean forward during mini-batch optimization, with dropout; mean batch-size-weighted full augmented objective",
        "val_loss": "unweighted clean NLL", "torch": str(torch.__version__), "python": sys.version,
        "system": platform.platform(), "device": str(device), "threads": torch.get_num_threads(),
        "n_train": len(train["labels"]), "n_val": len(val["labels"]),
    }
    if torch.device(device).type == "cuda":
        config["gpu"] = torch.cuda.get_device_name(torch.device(device))
    with (output / "config.json").open("x", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    with logged_output(output / "training.log"):
        print(json.dumps(config, ensure_ascii=True), flush=True)
        _seed_everything(seed)
        dev = torch.device(device)
        model = build_b2_oof_model(ARCH, adim, vdim, len(classes)).to(dev)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
        weights = _class_weights_from_labels(train["labels"], len(classes)).to(dev)
        gen = torch.Generator().manual_seed(seed)
        best_uar, best_nll, best_epoch = -1.0, float("inf"), 0
        rows = []
        for epoch in range(1, epochs + 1):
            start_time = time.perf_counter()
            model.train()
            permutation = torch.randperm(len(train["labels"]), generator=gen)
            predictions = []
            loss_sum = 0.0
            for indices in permutation.split(batch_size):
                batch, labels = _extract_feature_batch(train, indices, device=dev, embed_source=EMBED)
                optimizer.zero_grad(set_to_none=True)
                out = model(batch)
                loss, _ = model.compute_loss(batch, labels, class_weights=weights, corrupt_prob=CORRUPT, clean_outputs=out)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                predictions.append(out["logits"].detach().argmax(-1).cpu())
                loss_sum += len(indices) * loss.detach().item()
            tr = classification_metrics(train["labels"][permutation], torch.cat(predictions), len(classes))
            va = evaluate_b2_split(model, val, len(classes), dev, embed_source=EMBED)
            uar, nll = va["uar"], va["calibration_metrics"]["nll"]
            selected = uar > best_uar + 1e-6 or (abs(uar-best_uar) <= 1e-6 and nll < best_nll)
            if selected:
                best_uar, best_nll, best_epoch = uar, nll, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save(dict(architecture=ARCH, state_dict=best_state, best_epoch=epoch,
                                audio_dim=adim, visual_dim=vdim, classes=list(classes)), output / "best.tmp")
                os.replace(output / "best.tmp", output / "best.pt")
            row = dict(epoch=epoch, train_loss=loss_sum / len(permutation), val_loss=nll,
                       learning_rate=optimizer.param_groups[0]["lr"], selected=selected,
                       best_epoch=best_epoch, seconds=round(time.perf_counter()-start_time, 4))
            for key in ("uar", "wa", "macro_f1"):
                row["train_" + key], row["val_" + key] = tr[key], va[key]
            rows.append(row)
            with (output / "epochs.csv").open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if epoch == 1:
                    writer.writeheader()
                writer.writerow(row)
            print(json.dumps(row), flush=True)
            if epoch - best_epoch >= patience:
                break
        best = torch.load(output / "best.pt", map_location=dev, weights_only=True)
        model.load_state_dict(best["state_dict"])
        model.eval()
        summary = dict(best_epoch=best_epoch, best_val_uar=best_uar, best_val_nll=best_nll,
                       epochs_run=epoch, early_stopped=epoch < epochs, best_sha256=sha256_file(output / "best.pt"))
        plot_epochs(output, rows, best_epoch)
        save_json(output / "fit_summary.json", summary)
        print(json.dumps(summary), flush=True)
    return model, best_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/MULT_POOLED_001/within")
    parser.add_argument("--datasets", nargs="+", choices=CACHE_ROOTS, default=list(CACHE_ROOTS))
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    for corpus in args.datasets:
        for fold in args.folds:
            base = CACHE_ROOTS[corpus] / f"fold{fold}"
            source = base / "oof_stage1_cache.pt"
            test = base / "test/test_stage1_cache.pt"
            cache = torch.load(source, weights_only=False, map_location="cpu")
            cache["source_paths"] = {
                "train_val": str(source.relative_to(ROOT)), "train_val_sha256": sha256_file(source),
                "test": str(test.relative_to(ROOT)),
            }
            for seed in args.seeds:
                dest = args.output / corpus / f"fold{fold}" / f"seed{seed}"
                if (dest / "run_summary.json").is_file():
                    continue
                with logged_output(dest / "run.log"):
                    model, epoch = fit_pooled(cache, dest, seed=seed, epochs=40, device=args.device)
                    # First access to the held-out rows follows checkpoint selection.
                    locked = torch.load(test, weights_only=False, map_location="cpu")
                    metrics = score_pooled(model, locked, cache["classes"], args.device, dest / "test")
                    result = {"dataset":corpus, "fold":fold, "seed":seed, "best_epoch":epoch,
                              "test_sha256":sha256_file(test), "uar":metrics["uar"],
                              "wa":metrics["wa"], "macro_f1":metrics["macro_f1"],
                              **{k:metrics["calibration_metrics"][k] for k in ("nll","brier","ece","aurc")}}
                    save_json(dest / "run_summary.json", result)
                    print(json.dumps(result), flush=True)
    if all((args.output / c / f"fold{f}" / f"seed{s}/run_summary.json").is_file()
           for c in CACHE_ROOTS for f in range(5) for s in (2026,2027,2028)):
        summary = {}
        for corpus in CACHE_ROOTS:
            runs = [json.loads(p.read_text()) for p in sorted((args.output / corpus).glob("fold*/seed*/run_summary.json"))]
            keys = ("uar", "wa", "macro_f1","nll","brier","ece","aurc")
            by_fold = [{k: float(np.mean([r[k] for r in runs if r["fold"] == f])) for k in keys} for f in range(5)]
            summary[corpus] = {"runs": runs, "fold_mean": by_fold,
                               "mean": {k:float(np.mean([r[k] for r in by_fold])) for k in keys},
                               "uar_sd_across_folds":float(np.std([r["uar"] for r in by_fold],ddof=1))}
        save_json(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
