"""Route B2 Colab experimental runner: MAE-DFER, 32-frame dense visual, and 3-seed SOTA benchmark.

Strictly preserves Zero-Test separation during visual backbone exploration and runs
paired bootstrap CI + McNemar hypothesis tests across all B1/B2 Stage-2 models.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from avemotion.b2_sota_baselines import (  # noqa: E402
    ABLATION_ARCHS,
    LEGACY_MULT_ARCH,
    POOLED_MULT_ARCH,
    benchmark_architectures,
    mcnemar_exact_test,
    paired_bootstrap_uar_ci,
    run_b2_oof_seed_benchmark,
)
from avemotion.train import run_training  # noqa: E402
from run_b1_marlin_pipeline import (  # noqa: E402
    _dataset_binding,
    _default_paths,
    _enable_fast_cuda_matmul,
    _make_marlin_visual_config,
    _resolve_num_workers,
)


def _make_b2_visual_config(
    *,
    dataset: str,
    variant: str,
    seed: int = 2026,
    unfreeze_last_n: int = 6,
    temporal_layers: int = 1,
    temporal_dim: int = 256,
    dropout: float = 0.30,
    batch_size: int = 8,
    accum_steps: int = 4,
    epochs: int = 18,
    patience: int = 5,
    num_workers: int = 4,
    backbone_lr: float = 2e-5,
    head_lr: float = 1.5e-4,
    weight_decay: float = 1e-2,
    precision: str = "bf16",
    clip_segments: int = 1,
    mae_dfer_root: str = "/content/MAE-DFER",
    mae_ckpt_path: str = "/content/pretrained/mae_dfer_voxceleb2.pth",
    local_files_only: bool = True,
) -> dict[str, Any]:
    if variant == "v2_marlin":
        cfg = _make_marlin_visual_config(
            dataset=dataset,
            seed=seed,
            unfreeze_last_n=unfreeze_last_n,
            temporal_layers=temporal_layers,
            temporal_dim=temporal_dim,
            dropout=dropout,
            batch_size=batch_size,
            accum_steps=accum_steps,
            epochs=epochs,
            patience=patience,
            num_workers=num_workers,
            backbone_lr=backbone_lr,
            head_lr=head_lr,
            weight_decay=weight_decay,
            precision=precision,
            local_files_only=local_files_only,
        )
        cfg["experiment_name"] = f"{dataset}_v2_marlin_ft{unfreeze_last_n}_seg{clip_segments}"
        cfg["model"]["clip_segments"] = int(clip_segments)
        return cfg

    if variant == "v3_mae_dfer":
        return {
            "schema_version": 1,
            "experiment_name": f"{dataset}_v3_mae_dfer_ft{unfreeze_last_n}_seg{clip_segments}",
            "dataset": dataset,
            "seed": int(seed),
            "model": {
                "branch": "visual",
                "variant": "v3_mae_dfer",
                "backbone_type": "mae_dfer",
                "pretrained_name": "sunlicai/MAE-DFER-voxceleb2",
                "mae_dfer_root": mae_dfer_root,
                "checkpoint_path": mae_ckpt_path,
                "mae_frames": 16,
                "mae_size": 160,
                "mae_depth": 16,
                "tubelet_size": 2,
                "attn_type": "local_global",
                "lg_region_size": [2, 5, 10],
                "lg_classify_token_type": "region",
                "embed_dim": 512,
                "clip_segments": int(clip_segments),
                "freeze_backbone": (int(unfreeze_last_n) == 0),
                "unfreeze_last_n": int(unfreeze_last_n),
                "temporal_dim": int(temporal_dim),
                "temporal_layers": int(temporal_layers),
                "temporal_heads": 4,
                "dropout": float(dropout),
                "classifier_hidden_dim": 256,
                "pixel_norm": "imagenet",
                "sample_rate": 16000,
                "local_files_only": bool(local_files_only),
            },
            "training": {
                "batch_size": int(batch_size),
                "accumulation_steps": int(accum_steps),
                "epochs": int(epochs),
                "patience": int(patience),
                "num_workers": int(num_workers),
                "prefetch_factor": 4 if int(num_workers) > 0 else 2,
                "persistent_workers": bool(num_workers > 0),
                "backbone_lr": float(backbone_lr),
                "head_lr": float(head_lr),
                "layer_mix_lr": 1e-3,
                "weight_decay": float(weight_decay),
                "warmup_fraction": 0.1,
                "label_smoothing": 0.1,
                "gradient_clip": 1.0,
                "precision": str(precision),
                "selection_metric": "uar",
            },
        }
    raise ValueError(f"Unsupported B2 visual variant: {variant}")


def cmd_train_visual_b2(args: argparse.Namespace) -> None:
    manifest, splits = _default_paths(args.dataset)
    if args.manifest:
        manifest = args.manifest
    if args.splits:
        splits = args.splits

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    _enable_fast_cuda_matmul(device)
    precision = "fp32" if device == "cpu" else args.precision
    workers = _resolve_num_workers(args.num_workers, device)

    cfg = _make_b2_visual_config(
        dataset=args.dataset,
        variant=args.variant,
        seed=args.seed,
        unfreeze_last_n=args.unfreeze_last_n,
        temporal_layers=args.temporal_layers,
        temporal_dim=args.temporal_dim,
        dropout=args.dropout,
        batch_size=args.batch_size,
        accum_steps=args.accum_steps,
        epochs=args.epochs,
        patience=args.patience,
        num_workers=workers,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
        precision=precision,
        clip_segments=args.clip_segments,
        mae_dfer_root=args.mae_dfer_root,
        mae_ckpt_path=args.mae_ckpt_path,
        local_files_only=not args.allow_hub_download,
    )

    fold_rows = []
    for fold in args.folds:
        fit_dir = out_root / f"fold{fold}" / "fit"
        fit_complete = (fit_dir / "best.pt").is_file() and (fit_dir / "fit_summary.json").is_file()
        if args.overwrite or not fit_complete:
            print(
                f"[b2-visual] Training {args.variant} dataset={args.dataset} fold={fold} "
                f"ft={args.unfreeze_last_n} seg={args.clip_segments} bs={args.batch_size}x{args.accum_steps}...",
                flush=True,
            )
            with _dataset_binding(args.dataset, crema_flip_aug=args.flip_aug):
                if fit_dir.exists():
                    shutil.rmtree(fit_dir)
                fit_res = run_training(cfg, manifest, splits, fold, fit_dir, device=device)
        else:
            fit_res = json.loads((fit_dir / "fit_summary.json").read_text(encoding="utf-8"))
        fold_rows.append(
            {
                "fold": fold,
                "val_uar": float(fit_res["best_validation_value"]),
                "best_epoch": int(fit_res["best_epoch"]),
                "test_evaluated": False,
            }
        )
        print(
            f"[b2-visual] Fold {fold} val_UAR={float(fit_res['best_validation_value']) * 100:.2f}% "
            f"(ep {fit_res['best_epoch']})",
            flush=True,
        )

    summary = {
        "experiment": cfg["experiment_name"],
        "dataset": args.dataset,
        "variant": args.variant,
        "clip_segments": args.clip_segments,
        "folds": fold_rows,
        "val_uar_mean": float(np.mean([r["val_uar"] for r in fold_rows])),
        "val_uar_std": float(np.std([r["val_uar"] for r in fold_rows], ddof=0)),
        "test_evaluated": False,
    }
    (out_root / "b2_visual_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[b2-visual] Val UAR mean={summary['val_uar_mean']*100:.2f}% +/- {summary['val_uar_std']*100:.2f}% "
        f"| test_evaluated=False",
        flush=True,
    )


def cmd_sota_benchmark(args: argparse.Namespace) -> None:
    cache_root = Path(args.cache_root)
    cache_paths = []
    for f in args.folds:
        p = cache_root / f"fold{f}" / "oof_stage1_cache.pt"
        if p.is_file():
            cache_paths.append((f, p))
    if not cache_paths:
        raise FileNotFoundError(f"No oof_stage1_cache.pt found for folds={args.folds} under {cache_root}")

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    seeds = tuple(int(s) for s in args.seeds)
    if getattr(args, "ablation_suite", False):
        archs = tuple(ABLATION_ARCHS)
    else:
        archs = benchmark_architectures(getattr(args, "mult_arch", POOLED_MULT_ARCH))

    t0 = time.perf_counter()
    per_fold = []
    any_test = False
    for fold, cp in cache_paths:
        print(f"[b2-sota] Running {len(seeds)}-seed benchmark (corrupt_prob={args.corrupt_prob}) on fold{fold} ({cp})...", flush=True)
        cache = torch.load(cp, map_location="cpu", weights_only=False)
        test_split = cache.get("test")
        if test_split is None:
            tc_p = cache_root / f"fold{fold}" / "test" / "test_stage1_cache.pt"
            if tc_p.is_file():
                test_split = torch.load(tc_p, map_location="cpu", weights_only=False)
        if test_split is not None:
            any_test = True

        res = run_b2_oof_seed_benchmark(
            cache,
            archs=archs,
            seeds=seeds,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            corrupt_prob=args.corrupt_prob,
            device=device,
            n_boot=args.n_boot,
            embed_source=args.embed_source,
            test_split=test_split,
        )
        per_fold.append(res)
        for arch in archs:
            a = res["architectures"][arch]
            te_str = f" | TEST UAR={a['test']['uar_mean']*100:.2f}%" if "test" in a else ""
            print(f"  fold{fold} {arch:20s}: VAL UAR={a['uar_mean']*100:.2f}% +/- {a['uar_std']*100:.2f}% (ECE={a['ece_mean']*100:.2f}% AURC={a['aurc_mean']*100:.2f}%){te_str}", flush=True)

    multi_fold: dict[str, Any] = {}
    for arch in archs:
        vals = [f["architectures"][arch]["uar_mean"] for f in per_fold]
        was = [f["architectures"][arch]["wa_mean"] for f in per_fold]
        f1s = [f["architectures"][arch]["f1_mean"] for f in per_fold]
        eces = [f["architectures"][arch]["ece_mean"] for f in per_fold]
        nlls = [f["architectures"][arch]["nll_mean"] for f in per_fold]
        briers = [f["architectures"][arch]["brier_mean"] for f in per_fold]
        aurcs = [f["architectures"][arch]["aurc_mean"] for f in per_fold]
        entry: dict[str, Any] = {
            "uar_mean": float(np.mean(vals)),
            "uar_std_across_folds": float(np.std(vals, ddof=1 if len(vals) > 1 else 0)),
            "wa_mean": float(np.mean(was)),
            "f1_mean": float(np.mean(f1s)),
            "ece_mean": float(np.mean(eces)),
            "nll_mean": float(np.mean(nlls)),
            "brier_mean": float(np.mean(briers)),
            "aurc_mean": float(np.mean(aurcs)),
            "per_fold_uars": [float(v) for v in vals],
        }
        if all("test" in f["architectures"][arch] for f in per_fold):
            t_vals = [f["architectures"][arch]["test"]["uar_mean"] for f in per_fold]
            t_was = [f["architectures"][arch]["test"]["wa_mean"] for f in per_fold]
            t_f1s = [f["architectures"][arch]["test"]["f1_mean"] for f in per_fold]
            t_eces = [f["architectures"][arch]["test"]["ece_mean"] for f in per_fold]
            t_nlls = [f["architectures"][arch]["test"]["nll_mean"] for f in per_fold]
            t_briers = [f["architectures"][arch]["test"]["brier_mean"] for f in per_fold]
            t_aurcs = [f["architectures"][arch]["test"]["aurc_mean"] for f in per_fold]
            entry["test"] = {
                "uar_mean": float(np.mean(t_vals)),
                "uar_std_across_folds": float(np.std(t_vals, ddof=1 if len(t_vals) > 1 else 0)),
                "wa_mean": float(np.mean(t_was)),
                "f1_mean": float(np.mean(t_f1s)),
                "ece_mean": float(np.mean(t_eces)),
                "nll_mean": float(np.mean(t_nlls)),
                "brier_mean": float(np.mean(t_briers)),
                "aurc_mean": float(np.mean(t_aurcs)),
                "per_fold_uars": [float(v) for v in t_vals],
            }
        multi_fold[arch] = entry

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "cache_root": str(cache_root),
        "folds_evaluated": [f for f, _ in cache_paths],
        "seeds": list(seeds),
        "corrupt_prob": args.corrupt_prob,
        "ablation_suite": bool(getattr(args, "ablation_suite", False)),
        "embed_source": args.embed_source,
        "elapsed_s": time.perf_counter() - t0,
        "multi_fold_summary": multi_fold,
        "per_fold": per_fold,
        "test_evaluated": any_test,
    }
    out_file = out_dir / "b2_sota_benchmark_summary.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[b2-sota] Multi-fold summary ({len(cache_paths)} folds, {len(seeds)} seeds) saved -> {out_file}", flush=True)
    for arch in archs:
        m = multi_fold[arch]
        te_s = f" | TEST UAR={m['test']['uar_mean']*100:.2f}% +/- {m['test']['uar_std_across_folds']*100:.2f}%" if "test" in m else ""
        print(f"  MEAN {arch:20s}: VAL UAR={m['uar_mean']*100:.2f}% +/- {m['uar_std_across_folds']*100:.2f}%{te_s}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    tv = sub.add_parser("train-visual-b2")
    tv.add_argument("--dataset", choices=["crema", "iemocap"], required=True)
    tv.add_argument("--variant", choices=["v3_mae_dfer", "v2_marlin"], required=True)
    tv.add_argument("--manifest", default="")
    tv.add_argument("--splits", default="")
    tv.add_argument("--folds", nargs="+", type=int, default=[0])
    tv.add_argument("--output-dir", required=True)
    tv.add_argument("--seed", type=int, default=2026)
    tv.add_argument("--clip-segments", type=int, default=1)
    tv.add_argument("--unfreeze-last-n", type=int, default=6)
    tv.add_argument("--temporal-layers", type=int, default=1)
    tv.add_argument("--temporal-dim", type=int, default=256)
    tv.add_argument("--dropout", type=float, default=0.30)
    tv.add_argument("--backbone-lr", type=float, default=2e-5)
    tv.add_argument("--head-lr", type=float, default=1.5e-4)
    tv.add_argument("--weight-decay", type=float, default=1e-2)
    tv.add_argument("--epochs", type=int, default=18)
    tv.add_argument("--patience", type=int, default=5)
    tv.add_argument("--batch-size", type=int, default=8)
    tv.add_argument("--accum-steps", type=int, default=4)
    tv.add_argument("--num-workers", type=int, default=4)
    tv.add_argument("--device", default="cuda")
    tv.add_argument("--precision", default="bf16")
    tv.add_argument("--flip-aug", action="store_true")
    tv.add_argument("--mae-dfer-root", default="/content/MAE-DFER")
    tv.add_argument("--mae-ckpt-path", default="/content/pretrained/mae_dfer_voxceleb2.pth")
    tv.add_argument("--allow-hub-download", action="store_true")
    tv.add_argument("--overwrite", action="store_true")

    sb = sub.add_parser("sota-benchmark")
    sb.add_argument("--cache-root", required=True)
    sb.add_argument("--output-dir", required=True)
    sb.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    sb.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    sb.add_argument("--embed-source", default="backbone_embed", choices=["penult", "backbone_embed"])
    sb.add_argument("--epochs", type=int, default=40)
    sb.add_argument("--patience", type=int, default=10)
    sb.add_argument("--batch-size", type=int, default=128)
    sb.add_argument("--corrupt-prob", type=float, default=0.25)
    sb.add_argument("--mult-arch", choices=[POOLED_MULT_ARCH, LEGACY_MULT_ARCH], default=POOLED_MULT_ARCH,
                    help="MulT input routing. Select mult_b2 to reproduce the historical automatic route.")
    sb.add_argument("--ablation-suite", action="store_true")
    sb.add_argument("--n-boot", type=int, default=1000)
    sb.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.cmd == "train-visual-b2":
        cmd_train_visual_b2(args)
    elif args.cmd == "sota-benchmark":
        cmd_sota_benchmark(args)


if __name__ == "__main__":
    main()
