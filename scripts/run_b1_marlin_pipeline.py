"""Route B1 pipeline: MARLIN Visual_Stage1 + Frozen Stage-1 Speaker-OOF Dynamic Quality/Alignment Fusion."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import gc
import glob
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any

if os.path.exists("/root/autodl-tmp/ser-cache/huggingface"):
    os.environ.setdefault("HF_HOME", "/root/autodl-tmp/ser-cache/huggingface")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import avemotion.datasets as _av_datasets  # noqa: E402
import avemotion.train as _av_train  # noqa: E402
from avemotion.dynamic_oof_fusion import build_stage2_oof_model, compute_calibration_metrics  # noqa: E402
from avemotion.joint_and_oof_fusion import make_inner_oof_folds  # noqa: E402
from avemotion.metrics import classification_metrics  # noqa: E402
from avemotion.models import build_model  # noqa: E402
from avemotion.train import (  # noqa: E402
    autocast_context,
    load_protocol,
    make_loader,
    run_training,
    seed_everything,
    seed_worker,
    sha256,
    test_checkpoint,
    to_device,
    write_json,
    write_predictions,
)
import iemocap_minimal_pipeline as imp  # noqa: E402


def _enable_fast_cuda_matmul(device_str: str) -> None:
    if str(device_str).startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def _resolve_num_workers(req_workers: int, device_str: str) -> int:
    if not str(device_str).startswith("cuda") or not torch.cuda.is_available():
        return 0
    return max(0, min(int(req_workers), max(2, os.cpu_count() or 4)))


def _compute_class_weights(labels: list[int], num_classes: int) -> Tensor:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    raw = counts.sum() / (float(num_classes) * np.maximum(counts, 1.0))
    raw = raw / max(1e-12, float(raw.mean()))
    return torch.tensor(raw, dtype=torch.float32)

MARLIN_REPO = "ControlNet/marlin_vit_base_ytf"
MARLIN_REVISION = "41551458719a9b8a0da70fe4deb163c12f3180ec"
WAVLM_REPO = "microsoft/wavlm-large"
WAVLM_REVISION = "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c"

CREMA_CLASSES = ["ang", "dis", "fea", "hap", "neu", "sad"]
IEMO_CLASSES = ["ang", "hap", "neu", "sad"]


class _CremaVisualFlipDataset(_av_datasets.EmotionDataset):
    """Clip-coherent horizontal flip augmentation matching IemoAVDataset during visual Stage-1 training."""

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = super().__getitem__(index)
        if self.training and self.modality == "visual" and random.random() < 0.5:
            item["frames"] = item["frames"].flip(-1).contiguous()
        return item


@contextmanager
def _dataset_binding(dataset: str, crema_flip_aug: bool = False):
    orig_ds = _av_datasets.EmotionDataset
    orig_train_ds = _av_train.EmotionDataset
    try:
        if dataset == "iemocap":
            imp._bind_iemo_dataset()
        elif crema_flip_aug:
            _av_datasets.EmotionDataset = _CremaVisualFlipDataset  # type: ignore[misc]
            _av_train.EmotionDataset = _CremaVisualFlipDataset  # type: ignore[misc]
        yield
    finally:
        _av_datasets.EmotionDataset = orig_ds  # type: ignore[misc]
        _av_train.EmotionDataset = orig_train_ds  # type: ignore[misc]


def _default_paths(dataset: str) -> tuple[str, str]:
    if dataset == "crema":
        local_m = ROOT / "data" / "crema_prepared_v2.jsonl"
        local_s = ROOT / "data" / "crema_splits_v2.json"
        if local_m.is_file() and local_s.is_file():
            return str(local_m), str(local_s)
        return (
            "/root/autodl-tmp/ser-projects/MultiModel-Sentiment/data/crema_prepared_v2.jsonl",
            "/root/autodl-tmp/ser-projects/MultiModel-Sentiment/data/crema_splits_v2.json",
        )
    if dataset == "iemocap":
        return (
            "/root/autodl-tmp/ser-data/IEMOCAP/av_minimal_7s_5492/manifest_av.jsonl",
            "/root/autodl-tmp/ser-data/IEMOCAP/av_minimal_7s_5492/splits_av.json",
        )
    raise ValueError(f"Unsupported dataset: {dataset}")


def _resolve_single_path(path_or_glob: str) -> Path:
    p = Path(path_or_glob)
    if p.is_file():
        return p
    matches = sorted(Path(m) for m in glob.glob(path_or_glob))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected 1 file for '{path_or_glob}', found {len(matches)}: {matches}")
    return matches[0]


def _make_marlin_visual_config(
    dataset: str,
    seed: int = 2026,
    unfreeze_last_n: int = 4,
    temporal_layers: int = 1,
    temporal_dim: int = 256,
    dropout: float = 0.30,
    batch_size: int = 16,
    accum_steps: int = 2,
    epochs: int = 20,
    patience: int = 6,
    num_workers: int = 4,
    backbone_lr: float = 5e-6,
    head_lr: float = 1e-4,
    weight_decay: float = 1e-2,
    precision: str = "bf16",
    local_files_only: bool = True,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment_name": f"{dataset}_v2_marlin_ft{unfreeze_last_n}",
        "dataset": dataset,
        "seed": int(seed),
        "model": {
            "branch": "visual",
            "variant": "v2_marlin",
            "pretrained_name": MARLIN_REPO,
            "revision": MARLIN_REVISION,
            "freeze_backbone": (int(unfreeze_last_n) == 0),
            "unfreeze_last_n": int(unfreeze_last_n),
            "temporal_dim": int(temporal_dim),
            "temporal_layers": int(temporal_layers),
            "temporal_heads": 4,
            "dropout": float(dropout),
            "classifier_hidden_dim": 256,
            "pixel_norm": "clip",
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


def _load_stage1_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ckpt.get("metadata", ckpt)
    cfg = dict(meta["config"])
    model_cfg = dict(cfg["model"])
    model_cfg["local_files_only"] = True
    classes = list(meta["classes"])
    model = build_model(model_cfg, len(classes))
    state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt["model_state_dict"]
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, meta


def _load_split_records(
    manifest: str | Path,
    splits: str | Path,
    fold: int,
    part: str,
) -> tuple[list[dict[str, Any]], list[str], str, str]:
    by_id, split, fold_spec = load_protocol(manifest, splits, fold)
    recs = [by_id[sid] for sid in fold_spec[part]]
    return recs, list(split["classes"]), sha256(manifest), sha256(splits)


def _label_id(raw_label: Any, classes: list[str]) -> int:
    if isinstance(raw_label, (int, np.integer)):
        return int(raw_label)
    return int(classes.index(str(raw_label)))


def _pool_sequence_to_k_segments(sequence: Tensor, mask: Tensor | None, k_seg: int = 8) -> Tensor:
    """Pool variable-length sequence (B, T, D) over valid positions into K=8 time-aligned segment tokens (B, K, D)."""
    bsz, t_len, dim = sequence.shape
    out = sequence.new_zeros((bsz, k_seg, dim))
    for i in range(bsz):
        if mask is not None:
            valid = sequence[i, mask[i].bool()]
        else:
            valid = sequence[i]
        nv = valid.shape[0]
        if nv == 0:
            continue
        if nv == k_seg:
            out[i] = valid
        elif nv > k_seg:
            edges = torch.linspace(0, nv, k_seg + 1, device=sequence.device).round().long()
            for s in range(k_seg):
                lo = int(edges[s].item())
                hi = max(lo + 1, int(edges[s + 1].item()))
                out[i, s] = valid[lo : min(nv, hi)].mean(dim=0)
        else:
            idx = torch.linspace(0, nv - 1, k_seg, device=sequence.device).round().long()
            out[i] = valid[idx]
    return out


@torch.inference_mode()
def extract_stage1_branch_split(
    model: nn.Module,
    records: list[dict[str, Any]],
    modality: str,
    dataset_name: str,
    device: torch.device,
    batch_size: int = 16,
    num_workers: int = 2,
    precision: str = "bf16",
    k_segments: int = 8,
) -> dict[str, Any]:
    """Run frozen eval forward on `records` to extract Stage-1 logits, penult, canonical backbone_embed, and K=8 seq."""
    if not records:
        raise ValueError("Empty records passed to extract_stage1_branch_split")
    cfg = {"batch_size": int(batch_size), "num_workers": int(num_workers), "prefetch_factor": 4 if int(num_workers) > 0 else 2, "persistent_workers": False}
    with _dataset_binding(dataset_name, crema_flip_aug=False):
        loader = make_loader(records, modality, cfg, training=False, seed=2026)
        logits_all, penult_all, bb_all, seq_all, labels_all, sids_all = [], [], [], [], [], []
        for raw in loader:
            batch = to_device(raw, device)
            with autocast_context(device, precision):
                out = model(batch)
            logits_all.append(out["logits"].float().cpu())
            penult_all.append(out["penult"].float().cpu())
            bb_embed = out.get("backbone_embed", out["penult"])
            bb_all.append(bb_embed.float().cpu())
            if "sequence" in out and out["sequence"].ndim == 3:
                seq_k = _pool_sequence_to_k_segments(out["sequence"].float(), out.get("mask"), k_seg=k_segments)
                seq_all.append(seq_k.cpu())
            labels_all.append(batch["labels"].long().cpu())
            sids_all.extend(list(raw["ids"]))

    rec_by_id = {r["sample_id"]: r for r in records}
    res_dict: dict[str, Any] = {
        "logits": torch.cat(logits_all, dim=0),
        "penult": torch.cat(penult_all, dim=0),
        "backbone_embed": torch.cat(bb_all, dim=0),
        "labels": torch.cat(labels_all, dim=0),
        "sample_ids": sids_all,
        "speakers": [str(rec_by_id[sid].get("speaker", rec_by_id[sid].get("group_id", ""))) for sid in sids_all],
    }
    if len(seq_all) == len(logits_all):
        res_dict["seq_k8"] = torch.cat(seq_all, dim=0)
    return res_dict


def _align_av_split(a_data: dict[str, Any], v_data: dict[str, Any]) -> dict[str, Any]:
    """Align extracted audio and visual dicts onto exact identical `sample_id` ordering."""
    if a_data["sample_ids"] != v_data["sample_ids"]:
        v_pos = {sid: idx for idx, sid in enumerate(v_data["sample_ids"])}
        perm = torch.tensor([v_pos[sid] for sid in a_data["sample_ids"]], dtype=torch.long)
        v_logits = v_data["logits"][perm]
        v_penult = v_data["penult"][perm]
        v_bb = v_data["backbone_embed"][perm]
        v_labels = v_data["labels"][perm]
        v_seq = v_data["seq_k8"][perm] if "seq_k8" in v_data else None
    else:
        v_logits = v_data["logits"]
        v_penult = v_data["penult"]
        v_bb = v_data["backbone_embed"]
        v_labels = v_data["labels"]
        v_seq = v_data.get("seq_k8")
    if not torch.equal(a_data["labels"], v_labels):
        raise ValueError("Label mismatch while aligning audio & visual split tensors")
    out: dict[str, Any] = {
        "sample_ids": list(a_data["sample_ids"]),
        "speakers": list(a_data["speakers"]),
        "labels": a_data["labels"].long(),
        "logits_a": a_data["logits"].float(),
        "penult_a": a_data["penult"].float(),
        "backbone_a": a_data["backbone_embed"].float(),
        "logits_v": v_logits.float(),
        "penult_v": v_penult.float(),
        "backbone_v": v_bb.float(),
    }
    if "seq_k8" in a_data and v_seq is not None:
        out["seq_a"] = a_data["seq_k8"].float()
        out["seq_v"] = v_seq.float()
    return out


def _recompute_split_refs(split_dict: dict[str, Any], num_classes: int) -> dict[str, Any]:
    y = split_dict["labels"].numpy()
    la = split_dict["logits_a"]
    lv = split_dict["logits_v"]
    pa = la.softmax(dim=-1).clamp(min=1e-12)
    pv = lv.softmax(dim=-1).clamp(min=1e-12)
    preds = {
        "Audio_Stage1": la.argmax(dim=-1).numpy(),
        "Visual_Stage1": lv.argmax(dim=-1).numpy(),
        "Linear_060_040": (0.6 * pa + 0.4 * pv).argmax(dim=-1).numpy(),
        "PoE_fixed_060_040": (0.6 * pa.log() + 0.4 * pv.log()).argmax(dim=-1).numpy(),
        "PoE_fixed_050_050": (0.5 * pa.log() + 0.5 * pv.log()).argmax(dim=-1).numpy(),
    }
    return {k: classification_metrics(y, p, num_classes) for k, p in preds.items()}


def cmd_train_marlin_visual(args: argparse.Namespace) -> None:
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

    cfg = _make_marlin_visual_config(
        dataset=args.dataset,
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
        local_files_only=not args.allow_hub_download,
    )

    fold_rows = []
    for fold in args.folds:
        fit_dir = out_root / f"fold{fold}" / "fit"
        fit_complete = (fit_dir / "best.pt").is_file() and (fit_dir / "fit_summary.json").is_file()
        if args.overwrite or not fit_complete:
            print(f"[b1-marlin] Training MARLIN Visual_Stage1 dataset={args.dataset} fold={fold} ft={args.unfreeze_last_n} bs={cfg['training']['batch_size']}x{cfg['training']['accumulation_steps']} w={workers}...", flush=True)
            with _dataset_binding(args.dataset, crema_flip_aug=args.flip_aug):
                while True:
                    if fit_dir.exists():
                        shutil.rmtree(fit_dir)
                    try:
                        fit_res = run_training(cfg, manifest, splits, fold, fit_dir, device=device)
                        break
                    except torch.cuda.OutOfMemoryError:
                        if cfg["training"]["batch_size"] <= 4:
                            raise
                        if fit_dir.exists():
                            shutil.rmtree(fit_dir)
                        gc.collect()
                        torch.cuda.empty_cache()
                        cfg["training"]["batch_size"] = max(4, cfg["training"]["batch_size"] // 2)
                        cfg["training"]["accumulation_steps"] *= 2
                        print(f"[b1-marlin] CUDA OOM backoff -> batch_size={cfg['training']['batch_size']}, accum={cfg['training']['accumulation_steps']}", flush=True)
        else:
            fit_res = json.loads((fit_dir / "fit_summary.json").read_text(encoding="utf-8"))
        row: dict[str, Any] = {
            "fold": fold,
            "best_epoch": fit_res["best_epoch"],
            "val_uar": fit_res["best_validation_value"],
        }
        if args.eval_test:
            test_dir = out_root / f"fold{fold}" / "test"
            test_complete = (test_dir / "metrics.json").is_file()
            if args.overwrite or not test_complete:
                if test_dir.exists():
                    shutil.rmtree(test_dir)
                print(f"[b1-marlin] Locked once-only test evaluation dataset={args.dataset} fold={fold}...", flush=True)
                with _dataset_binding(args.dataset, crema_flip_aug=False):
                    test_res = test_checkpoint(fit_dir / "best.pt", manifest, splits, test_dir, device=device)
            else:
                test_res = json.loads((test_dir / "metrics.json").read_text(encoding="utf-8"))
            row["test_uar"] = test_res["metrics"]["uar"]
            row["test_wa"] = test_res["metrics"]["wa"]
            row["test_macro_f1"] = test_res["metrics"]["macro_f1"]
        fold_rows.append(row)

    val_uars = [r["val_uar"] for r in fold_rows]
    summary: dict[str, Any] = {
        "dataset": args.dataset,
        "variant": "v2_marlin",
        "folds": list(args.folds),
        "config": cfg,
        "val_uar_mean": float(np.mean(val_uars)),
        "val_uar_std_ddof1": float(np.std(val_uars, ddof=1)) if len(val_uars) > 1 else 0.0,
        "test_evaluated": bool(args.eval_test),
        "per_fold": fold_rows,
    }
    if args.eval_test:
        tu = [r["test_uar"] for r in fold_rows]
        tw = [r["test_wa"] for r in fold_rows]
        tf = [r["test_macro_f1"] for r in fold_rows]
        summary.update(
            {
                "test_uar_mean": float(np.mean(tu)),
                "test_uar_std_ddof1": float(np.std(tu, ddof=1)) if len(tu) > 1 else 0.0,
                "test_wa_mean": float(np.mean(tw)),
                "test_macro_f1_mean": float(np.mean(tf)),
            }
        )
    write_json(out_root / "marlin_stage1_summary.json", summary)
    print(f"[b1-marlin] Val UAR mean={summary['val_uar_mean']*100:.2f}% | test_evaluated={summary['test_evaluated']}", flush=True)


def _train_inner_branch_fold(
    branch_cfg: dict[str, Any],
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    classes: list[str],
    dataset_name: str,
    modality: str,
    work_dir: Path,
    device: torch.device,
    crema_flip_aug: bool = False,
) -> dict[str, Any]:
    """Train one speaker-disjoint inner Stage-1 branch, extract inner-val tensors, and delete heavy .pt weights."""
    work_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(int(branch_cfg["seed"]))
    num_classes = len(classes)
    tcfg = branch_cfg["training"]
    mcfg = dict(branch_cfg["model"])
    precision = "fp32" if device.type == "cpu" else str(tcfg.get("precision", "bf16"))
    train_labels = [_label_id(r["label"], classes) for r in train_records]
    weights_t = _compute_class_weights(train_labels, num_classes).to(device)
    model = build_model(mcfg, num_classes).to(device)

    param_groups = model.optimizer_groups(
        tcfg["backbone_lr"],
        tcfg["head_lr"],
        tcfg.get("layer_mix_lr", tcfg["head_lr"]),
        tcfg["weight_decay"],
    )
    optimizer = torch.optim.AdamW(param_groups)

    with _dataset_binding(dataset_name, crema_flip_aug=(crema_flip_aug and modality == "visual")):
        train_loader = make_loader(train_records, modality, tcfg, training=True, seed=int(branch_cfg["seed"]))
        val_loader = make_loader(val_records, modality, tcfg, training=False, seed=int(branch_cfg["seed"]))

        updates_per_epoch = math.ceil(len(train_loader) / int(tcfg["accumulation_steps"]))
        total_steps = max(1, updates_per_epoch * int(tcfg["epochs"]))
        warmup = int(total_steps * float(tcfg.get("warmup_fraction", 0.1)))

        def _lr_factor(step_idx: int) -> float:
            if warmup and step_idx < warmup:
                return (step_idx + 1) / warmup
            progress = (step_idx - warmup) / max(1, total_steps - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_factor)
        scaler = torch.amp.GradScaler("cuda", enabled=(precision == "fp16"))

        best_score = -1.0
        best_state: dict[str, Tensor] | None = None
        best_epoch = 0
        no_improve = 0
        history = []

        for epoch in range(1, int(tcfg["epochs"]) + 1):
            t0 = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            accum = int(tcfg["accumulation_steps"])
            pending = 0
            loss_sum = 0.0
            seen = 0
            for idx, raw in enumerate(train_loader):
                batch = to_device(raw, device)
                with autocast_context(device, precision):
                    logits = model(batch)["logits"].float()
                    loss = nn.functional.cross_entropy(
                        logits,
                        batch["labels"],
                        weight=weights_t,
                        label_smoothing=float(tcfg.get("label_smoothing", 0.1)),
                        reduction="sum",
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite inner {modality} loss at epoch {epoch}")
                scaler.scale(loss).backward()
                n = len(raw["ids"])
                pending += n
                seen += n
                loss_sum += float(loss.detach().item())
                if (idx + 1) % accum == 0 or (idx + 1) == len(train_loader):
                    scaler.unscale_(optimizer)
                    for p in model.parameters():
                        if p.grad is not None:
                            p.grad.div_(pending)
                    nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("gradient_clip", 1.0)))
                    prev_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= prev_scale:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    pending = 0

            # Evaluate inner val
            model.eval()
            val_y, val_p = [], []
            with torch.inference_mode():
                for raw in val_loader:
                    batch = to_device(raw, device)
                    with autocast_context(device, precision):
                        v_lg = model(batch)["logits"].float()
                    val_y.extend(batch["labels"].cpu().tolist())
                    val_p.extend(v_lg.argmax(dim=-1).cpu().tolist())
            val_met = classification_metrics(val_y, val_p, num_classes)
            score = float(val_met["uar"])
            dt = time.perf_counter() - t0
            improved = score > best_score
            if improved:
                best_score = score
                best_epoch = epoch
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            history.append({"epoch": epoch, "train_loss": loss_sum / max(1, seen), "val_uar": score, "seconds": round(dt, 2), "improved": improved})
            print(json.dumps({"event": f"inner_{modality}", "epoch": epoch, "val_uar": round(score, 4), "best_epoch": best_epoch, "seconds": round(dt, 1)}), flush=True)
            if no_improve >= int(tcfg["patience"]):
                break

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    extracted = extract_stage1_branch_split(
        model,
        val_records,
        modality=modality,
        dataset_name=dataset_name,
        device=device,
        batch_size=max(8, int(tcfg["batch_size"])),
        num_workers=int(tcfg.get("num_workers", 0)),
        precision=precision,
    )
    extracted["best_epoch"] = int(best_epoch)
    extracted["best_val_uar"] = float(best_score)
    extracted["history"] = history
    write_json(work_dir / "inner_fit_summary.json", {"best_epoch": best_epoch, "best_val_uar": best_score, "history": history})
    del model, optimizer, scheduler, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return extracted


def cmd_extract_stage1_oof_cache(args: argparse.Namespace) -> None:
    """Build leak-free inner-OOF train cache + outer Stage-1 val cache (STRICT Zero-Test: never reads test)."""
    manifest, splits = _default_paths(args.dataset)
    if args.manifest:
        manifest = args.manifest
    if args.splits:
        splits = args.splits

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "oof_stage1_cache.pt"
    if cache_path.is_file() and not args.overwrite:
        print(f"[b1-cache] Reusing existing {cache_path}", flush=True)
        return

    # Strictly unpack only train and val splits; ignore test completely during OOF caching.
    train_records, classes, m_sha, s_sha = _load_split_records(manifest, splits, args.fold, "train")
    val_records, _, _, _ = _load_split_records(manifest, splits, args.fold, "val")
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    _enable_fast_cuda_matmul(device.type)
    precision = "fp32" if device.type == "cpu" else args.precision
    workers = _resolve_num_workers(args.num_workers, device.type)

    audio_ckpt_path = Path(args.audio_ckpt) if getattr(args, "reuse_audio_cache", None) else _resolve_single_path(args.audio_ckpt)
    visual_ckpt_path = _resolve_single_path(args.visual_ckpt)
    reuse_cache = torch.load(args.reuse_audio_cache, map_location="cpu", weights_only=False) if getattr(args, "reuse_audio_cache", None) else None
    if reuse_cache is not None:
        audio_model_outer, audio_ckpt = None, None
    else:
        audio_model_outer, audio_ckpt = _load_stage1_checkpoint(audio_ckpt_path, device)
    visual_model_outer, visual_ckpt = _load_stage1_checkpoint(visual_ckpt_path, device)

    # Outer Stage-1 validation extraction only
    if reuse_cache is not None:
        rv = reuse_cache["val"]
        val_a = {
            "sample_ids": list(rv["sample_ids"]),
            "speakers": list(rv["speakers"]),
            "labels": rv["labels"].long(),
            "logits": rv["logits_a"].float(),
            "penult": rv["penult_a"].float(),
            "backbone_embed": rv["backbone_a"].float(),
        }
        if "seq_a" in rv:
            val_a["seq_k8"] = rv["seq_a"].float()
    else:
        assert audio_model_outer is not None
        val_a = extract_stage1_branch_split(
            audio_model_outer, val_records, "audio", args.dataset, device,
            batch_size=args.eval_batch_size, num_workers=workers, precision=precision,
        )
    val_v = extract_stage1_branch_split(
        visual_model_outer, val_records, "visual", args.dataset, device,
        batch_size=args.eval_batch_size, num_workers=workers, precision=precision,
    )
    val_aligned = _align_av_split(val_a, val_v)
    val_refs = _recompute_split_refs(val_aligned, len(classes))
    print(
        f"[b1-cache] Fold {args.fold} outer Stage-1 VAL refs: Audio={val_refs['Audio_Stage1']['uar']*100:.2f}%, "
        f"Visual={val_refs['Visual_Stage1']['uar']*100:.2f}%, PoE60={val_refs['PoE_fixed_060_040']['uar']*100:.2f}%",
        flush=True,
    )
    del audio_model_outer, visual_model_outer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_records_int = [dict(r, label=_label_id(r["label"], classes)) for r in train_records]
    inner_folds = make_inner_oof_folds(train_records_int, num_inner_folds=args.inner_folds, seed=args.seed, group_key="speaker")
    write_json(out_dir / "inner_oof_splits.json", inner_folds)
    rec_by_id = {r["sample_id"]: r for r in train_records}

    # Build inner Stage-1 configs matching converged outer architectures
    if reuse_cache is None:
        assert audio_ckpt is not None
        outer_a_cfg = json.loads(json.dumps(audio_ckpt["config"]))
        outer_a_cfg["model"]["local_files_only"] = True
        outer_a_cfg["training"].update(
            {
                "batch_size": int(32 if (args.dataset == "crema" and args.inner_audio_batch_size == 16 and args.inner_audio_accum == 2 and device.type == "cuda") else args.inner_audio_batch_size),
                "accumulation_steps": int(1 if (args.dataset == "crema" and args.inner_audio_batch_size == 16 and args.inner_audio_accum == 2 and device.type == "cuda") else args.inner_audio_accum),
                "epochs": int(args.inner_audio_epochs),
                "patience": int(args.inner_audio_patience),
                "num_workers": workers,
                "prefetch_factor": 4 if workers > 0 else 2,
                "persistent_workers": bool(workers > 0),
                "precision": precision,
            }
        )
        if args.inner_audio_head_lr is not None:
            outer_a_cfg["training"]["head_lr"] = float(args.inner_audio_head_lr)
        if args.inner_audio_backbone_lr is not None:
            outer_a_cfg["training"]["backbone_lr"] = float(args.inner_audio_backbone_lr)
    else:
        outer_a_cfg = {}

    outer_v_cfg = json.loads(json.dumps(visual_ckpt["config"]))
    outer_v_cfg["model"]["local_files_only"] = True
    outer_v_cfg["training"].update(
        {
            "batch_size": int(args.inner_visual_batch_size),
            "accumulation_steps": int(args.inner_visual_accum),
            "epochs": int(args.inner_visual_epochs),
            "patience": int(args.inner_visual_patience),
            "num_workers": workers,
            "prefetch_factor": 4 if workers > 0 else 2,
            "persistent_workers": bool(workers > 0),
            "precision": precision,
        }
    )

    inner_dir = out_dir / "inner_oof_cache"
    inner_dir.mkdir(parents=True, exist_ok=True)
    oof_a_parts: list[dict[str, Any]] = []
    oof_v_parts: list[dict[str, Any]] = []

    if reuse_cache is not None:
        rtr = reuse_cache["oof_train"]
        merged_a_reuse: dict[str, Any] = {
            "sample_ids": list(rtr["sample_ids"]),
            "speakers": list(rtr["speakers"]),
            "labels": rtr["labels"].long(),
            "logits": rtr["logits_a"].float(),
            "penult": rtr["penult_a"].float(),
            "backbone_embed": rtr["backbone_a"].float(),
            "best_val_uar": float(np.mean(reuse_cache.get("inner_audio_uars", [0.0]))),
        }
        if "seq_a" in rtr:
            merged_a_reuse["seq_k8"] = rtr["seq_a"].float()
        oof_a_parts.append(merged_a_reuse)

    for inf in inner_folds:
        k = int(inf["inner_fold"])
        in_train = [rec_by_id[sid] for sid in inf["train"]]
        in_val = [rec_by_id[sid] for sid in inf["val"]]

        if reuse_cache is None:
            a_part_file = inner_dir / f"inner_{k}_audio.pt"
            if a_part_file.is_file() and not args.overwrite:
                pa_data = torch.load(a_part_file, map_location="cpu", weights_only=False)
            else:
                acfg = json.loads(json.dumps(outer_a_cfg))
                acfg["seed"] = int(args.seed) + 100 + k
                while True:
                    try:
                        pa_data = _train_inner_branch_fold(
                            acfg, in_train, in_val, classes, args.dataset, "audio", inner_dir / f"f{k}_audio", device,
                        )
                        break
                    except torch.cuda.OutOfMemoryError:
                        if acfg["training"]["batch_size"] <= 4:
                            raise
                        gc.collect()
                        torch.cuda.empty_cache()
                        acfg["training"]["batch_size"] = max(4, acfg["training"]["batch_size"] // 2)
                        acfg["training"]["accumulation_steps"] *= 2
                        print(f"[b1-cache] Audio OOM backoff -> batch_size={acfg['training']['batch_size']}, accum={acfg['training']['accumulation_steps']}", flush=True)
                torch.save(pa_data, a_part_file)
            oof_a_parts.append(pa_data)

        v_part_file = inner_dir / f"inner_{k}_visual.pt"
        if v_part_file.is_file() and not args.overwrite:
            pv_data = torch.load(v_part_file, map_location="cpu", weights_only=False)
        else:
            vcfg = json.loads(json.dumps(outer_v_cfg))
            vcfg["seed"] = int(args.seed) + 200 + k
            while True:
                try:
                    pv_data = _train_inner_branch_fold(
                        vcfg, in_train, in_val, classes, args.dataset, "visual", inner_dir / f"f{k}_visual", device,
                        crema_flip_aug=args.flip_aug,
                    )
                    break
                except torch.cuda.OutOfMemoryError:
                    if vcfg["training"]["batch_size"] <= 4:
                        raise
                    gc.collect()
                    torch.cuda.empty_cache()
                    vcfg["training"]["batch_size"] = max(4, vcfg["training"]["batch_size"] // 2)
                    vcfg["training"]["accumulation_steps"] *= 2
                    print(f"[b1-cache] Visual OOM backoff -> batch_size={vcfg['training']['batch_size']}, accum={vcfg['training']['accumulation_steps']}", flush=True)
            torch.save(pv_data, v_part_file)
        oof_v_parts.append(pv_data)

    merged_a: dict[str, Any] = {
        "sample_ids": [sid for p in oof_a_parts for sid in p["sample_ids"]],
        "speakers": [sp for p in oof_a_parts for sp in p["speakers"]],
        "labels": torch.cat([p["labels"] for p in oof_a_parts], dim=0),
        "logits": torch.cat([p["logits"] for p in oof_a_parts], dim=0),
        "penult": torch.cat([p["penult"] for p in oof_a_parts], dim=0),
        "backbone_embed": torch.cat([p["backbone_embed"] for p in oof_a_parts], dim=0),
    }
    if all("seq_k8" in p for p in oof_a_parts):
        merged_a["seq_k8"] = torch.cat([p["seq_k8"] for p in oof_a_parts], dim=0)
    merged_v: dict[str, Any] = {
        "sample_ids": [sid for p in oof_v_parts for sid in p["sample_ids"]],
        "speakers": [sp for p in oof_v_parts for sp in p["speakers"]],
        "labels": torch.cat([p["labels"] for p in oof_v_parts], dim=0),
        "logits": torch.cat([p["logits"] for p in oof_v_parts], dim=0),
        "penult": torch.cat([p["penult"] for p in oof_v_parts], dim=0),
        "backbone_embed": torch.cat([p["backbone_embed"] for p in oof_v_parts], dim=0),
    }
    if all("seq_k8" in p for p in oof_v_parts):
        merged_v["seq_k8"] = torch.cat([p["seq_k8"] for p in oof_v_parts], dim=0)
    oof_train_aligned = _align_av_split(merged_a, merged_v)
    if len(oof_train_aligned["sample_ids"]) != len(train_records):
        raise RuntimeError(f"OOF train count {len(oof_train_aligned['sample_ids'])} != train_records {len(train_records)}")

    oof_refs = _recompute_split_refs(oof_train_aligned, len(classes))
    print(
        f"[b1-cache] Fold {args.fold} OOF_TRAIN refs: Audio={oof_refs['Audio_Stage1']['uar']*100:.2f}%, "
        f"Visual={oof_refs['Visual_Stage1']['uar']*100:.2f}%, PoE60={oof_refs['PoE_fixed_060_040']['uar']*100:.2f}%",
        flush=True,
    )

    payload = {
        "dataset": args.dataset,
        "fold": int(args.fold),
        "classes": classes,
        "manifest": str(manifest),
        "splits": str(splits),
        "manifest_sha256": m_sha,
        "split_sha256": s_sha,
        "audio_ckpt": str(audio_ckpt_path),
        "visual_ckpt": str(visual_ckpt_path),
        "audio_bb_dim": int(oof_train_aligned["backbone_a"].shape[-1]),
        "visual_bb_dim": int(oof_train_aligned["backbone_v"].shape[-1]),
        "audio_penult_dim": int(oof_train_aligned["penult_a"].shape[-1]),
        "visual_penult_dim": int(oof_train_aligned["penult_v"].shape[-1]),
        "oof_train": oof_train_aligned,
        "val": val_aligned,
        "oof_train_refs": oof_refs,
        "val_refs": val_refs,
        "inner_audio_uars": [float(p["best_val_uar"]) for p in oof_a_parts],
        "inner_visual_uars": [float(p["best_val_uar"]) for p in oof_v_parts],
    }
    torch.save(payload, cache_path)
    write_json(
        out_dir / "oof_cache_summary.json",
        {
            "dataset": args.dataset,
            "fold": int(args.fold),
            "n_oof_train": len(oof_train_aligned["sample_ids"]),
            "n_val": len(val_aligned["sample_ids"]),
            "audio_ckpt": str(audio_ckpt_path),
            "visual_ckpt": str(visual_ckpt_path),
            "audio_bb_dim": payload["audio_bb_dim"],
            "visual_bb_dim": payload["visual_bb_dim"],
            "inner_audio_uars": payload["inner_audio_uars"],
            "inner_visual_uars": payload["inner_visual_uars"],
            "oof_train_refs": {k: {"uar": v["uar"], "wa": v["wa"]} for k, v in oof_refs.items()},
            "val_refs": {k: {"uar": v["uar"], "wa": v["wa"]} for k, v in val_refs.items()},
            "test_touched": False,
        },
    )


class _TensorFusionDataset(Dataset):
    def __init__(self, split_dict: dict[str, Any], embed_source: str = "backbone_embed") -> None:
        self.ids = list(split_dict["sample_ids"])
        self.labels = split_dict["labels"].long()
        self.la = split_dict["logits_a"].float()
        self.lv = split_dict["logits_v"].float()
        if embed_source == "backbone_embed":
            self.pa = split_dict["backbone_a"].float()
            self.pv = split_dict["backbone_v"].float()
        elif embed_source == "penult":
            self.pa = split_dict["penult_a"].float()
            self.pv = split_dict["penult_v"].float()
        else:
            raise ValueError(f"Unsupported embed_source={embed_source}")
        self.extra = {
            k: split_dict[k].float()
            for k in ("seq_a", "seq_v", "deg_logits_a", "deg_penult_a", "deg_logits_v", "deg_penult_v")
            if k in split_dict
        }

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row: dict[str, Any] = {
            "id": self.ids[idx],
            "label": self.labels[idx],
            "logits_a": self.la[idx],
            "penult_a": self.pa[idx],
            "logits_v": self.lv[idx],
            "penult_v": self.pv[idx],
        }
        for k, v in self.extra.items():
            row[k] = v[idx]
        return row


def _collate_tensor_fusion(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ids": [r["id"] for r in rows],
        "labels": torch.stack([r["label"] for r in rows], dim=0),
        "logits_a": torch.stack([r["logits_a"] for r in rows], dim=0),
        "penult_a": torch.stack([r["penult_a"] for r in rows], dim=0),
        "logits_v": torch.stack([r["logits_v"] for r in rows], dim=0),
        "penult_v": torch.stack([r["penult_v"] for r in rows], dim=0),
    }
    for k in ("seq_a", "seq_v", "deg_logits_a", "deg_penult_a", "deg_logits_v", "deg_penult_v"):
        if k in rows[0]:
            out[k] = torch.stack([r[k] for r in rows], dim=0)
    return out


def _batch_from_split(split_dict: dict[str, Any], embed_source: str) -> tuple[dict[str, Tensor], Tensor]:
    if embed_source == "backbone_embed":
        pa, pv = split_dict["backbone_a"].float(), split_dict["backbone_v"].float()
    else:
        pa, pv = split_dict["penult_a"].float(), split_dict["penult_v"].float()
    batch: dict[str, Tensor] = {
        "logits_a": split_dict["logits_a"].float(),
        "penult_a": pa,
        "logits_v": split_dict["logits_v"].float(),
        "penult_v": pv,
    }
    for k in ("seq_a", "seq_v", "deg_logits_a", "deg_penult_a", "deg_logits_v", "deg_penult_v"):
        if k in split_dict:
            batch[k] = split_dict[k].float()
    return batch, split_dict["labels"].long()


@torch.inference_mode()
def _eval_stage2_split(
    model: nn.Module,
    split_dict: dict[str, Any],
    embed_source: str,
    num_classes: int,
    device: torch.device,
    present_a: Tensor | None = None,
    present_v: Tensor | None = None,
    override_batch: dict[str, Tensor] | None = None,
) -> dict[str, Any]:
    model.eval()
    batch_cpu, labels_cpu = _batch_from_split(split_dict, embed_source)
    if override_batch is not None:
        batch_cpu = override_batch
    batch = {k: v.to(device) for k, v in batch_cpu.items()}
    pa_dev = present_a.to(device) if present_a is not None else None
    pv_dev = present_v.to(device) if present_v is not None else None
    out = model(batch, present_a=pa_dev, present_v=pv_dev)
    logits = out["logits"].float().cpu()
    probs = logits.softmax(dim=-1)
    preds = logits.argmax(dim=-1).numpy()
    y = labels_cpu.numpy()
    met = classification_metrics(y, preds, num_classes)
    ce = float(nn.functional.cross_entropy(logits, labels_cpu).item())
    met["loss"] = ce
    met["calibration_metrics"] = compute_calibration_metrics(probs.numpy(), y)

    comp: dict[str, Any] = {}
    if "anchor_logits" in out:
        anc = out["anchor_logits"].float().cpu()
        comp["Joint_Cal_Anchor"] = classification_metrics(y, anc.argmax(dim=-1).numpy(), num_classes)

    summary_cal: dict[str, Any] = dict(met["calibration_metrics"])
    if "wa" in out and "wv" in out:
        wa = out["wa"].float().cpu()
        wv = out["wv"].float().cpu()
        share = wa / (wa + wv).clamp(min=1e-8)
        summary_cal["wa_share_mean"] = float(share.mean().item())
        summary_cal["wa_share_std"] = float(share.std().item())
    if "ta" in out:
        summary_cal["T_a"] = float(out["ta"].float().mean().item())
        summary_cal["T_a_std"] = float(out["ta"].float().std().item())
    if "tv" in out:
        summary_cal["T_v"] = float(out["tv"].float().mean().item())
        summary_cal["T_v_std"] = float(out["tv"].float().std().item())
    if "ta" in out and "tv" in out:
        summary_cal["Tv_over_Ta"] = float((out["tv"].float() / out["ta"].float().clamp(min=1e-6)).mean().item())
    if "qa" in out and "qv" in out:
        summary_cal["qa_mean"] = float(out["qa"].float().mean().item())
        summary_cal["qv_mean"] = float(out["qv"].float().mean().item())
    if "s_av" in out:
        summary_cal["s_av_mean"] = float(out["s_av"].float().mean().item())

    return {
        "metrics": met,
        "logits": logits,
        "probs": probs,
        "preds": preds,
        "components": comp,
        "calibration": summary_cal,
    }


def _train_one_stage2_arch(
    arch: str,
    arch_kwargs: dict[str, Any],
    cache: dict[str, Any],
    embed_source: str,
    epochs: int,
    patience: int,
    batch_size: int,
    cal_lr: float,
    head_lr: float,
    weight_decay: float,
    corrupt_prob: float,
    use_class_weights: bool,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    seed_everything(seed)
    oof_train = cache["oof_train"]
    val = cache["val"]
    classes = list(cache["classes"])
    num_classes = len(classes)

    sample_batch, sample_labels = _batch_from_split(oof_train, embed_source)
    audio_dim = int(sample_batch["penult_a"].shape[-1])
    visual_dim = int(sample_batch["penult_v"].shape[-1])

    model = build_stage2_oof_model(arch, audio_dim=audio_dim, visual_dim=visual_dim, num_classes=num_classes, **arch_kwargs).to(device)
    if hasattr(model, "fit_manifold_stats"):
        model.fit_manifold_stats(
            {k: v.to(device) for k, v in sample_batch.items()},
            sample_labels.to(device),
        )
    if hasattr(model, "optimizer_groups"):
        groups = model.optimizer_groups(cal_lr=cal_lr, head_lr=head_lr, weight_decay=weight_decay)
    else:
        lr_use = cal_lr if arch == "static_cal_poe" else head_lr
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr_use, "weight_decay": weight_decay}]
    optimizer = torch.optim.AdamW(groups)

    ds_train = _TensorFusionDataset(oof_train, embed_source=embed_source)
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True, collate_fn=_collate_tensor_fusion, generator=gen)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs * len(train_loader)), eta_min=1e-6)
    cw = _compute_class_weights(oof_train["labels"].tolist(), num_classes).to(device) if use_class_weights else None

    best_uar = -1.0
    best_ce = float("inf")
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val_eval: dict[str, Any] | None = None
    no_improve = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        tr_y, tr_p = [], []
        for raw in train_loader:
            batch = {k: v.to(device) for k, v in raw.items() if k not in ("ids", "labels")}
            labels = raw["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, _ = model.compute_loss(batch, labels, class_weights=cw, corrupt_prob=corrupt_prob)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                logits_tr = model(batch)["logits"].float().cpu()
            n = int(labels.shape[0])
            loss_sum += float(loss.item()) * n
            seen += n
            tr_y.extend(raw["labels"].tolist())
            tr_p.extend(logits_tr.argmax(dim=-1).tolist())

        tr_met = classification_metrics(tr_y, tr_p, num_classes)
        tr_met["loss"] = loss_sum / max(1, seen)
        val_ev = _eval_stage2_split(model, val, embed_source, num_classes, device)
        val_uar = float(val_ev["metrics"]["uar"])
        val_ce = float(val_ev["metrics"]["loss"])
        improved = (val_uar > best_uar + 1e-6) or (abs(val_uar - best_uar) <= 1e-6 and val_ce < best_ce)
        if improved:
            best_uar = val_uar
            best_ce = val_ce
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_eval = val_ev
            no_improve = 0
        else:
            no_improve += 1

        history.append({"epoch": epoch, "train": tr_met, "val": val_ev["metrics"], "calibration": val_ev["calibration"]})
        if no_improve >= patience:
            break

    assert best_val_eval is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return {
        "arch": arch,
        "model": model,
        "state_dict": best_state,
        "arch_kwargs": arch_kwargs,
        "audio_dim": audio_dim,
        "visual_dim": visual_dim,
        "embed_source": embed_source,
        "best_epoch": best_epoch,
        "best_val_uar": best_uar,
        "best_val_eval": best_val_eval,
        "history": history,
    }


def _plot_stage2_curves(out_dir: Path, history: list[dict[str, Any]], best_epoch: int) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, key in zip(axes.flat, ("loss", "wa", "uar", "macro_f1")):
        ax.plot(epochs, [h["train"][key] for h in history], marker="o", label="oof_train")
        ax.plot(epochs, [h["val"][key] for h in history], marker="s", label="val")
        ax.axvline(best_epoch, linestyle="--", color="gray", label="selected")
        ax.set(xlabel="Epoch", ylabel=key, title=key.upper() if key != "loss" else "Loss (train total / val CE)")
        if key != "loss":
            ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(out_dir / "learning_curves.png", dpi=160)
    plt.close(fig)


def _run_val_stress_diagnostics(
    models_by_name: dict[str, dict[str, Any]],
    val_split: dict[str, Any],
    embed_source: str,
    num_classes: int,
    device: torch.device,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run synthetic stress checks ONLY on validation tensors (visual conflict, audio noise, missing fallback)."""
    batch_clean, y_t = _batch_from_split(val_split, embed_source)
    y = y_t.numpy()
    n = len(y)
    rng = np.random.default_rng(seed)

    # Opposite-class partner permutation for AV conflict
    by_lbl: dict[int, list[int]] = {}
    for idx, lbl in enumerate(y.tolist()):
        by_lbl.setdefault(lbl, []).append(idx)
    conflict_idx = np.zeros(n, dtype=np.int64)
    for i in range(n):
        cands = [j for lbl, idxs in by_lbl.items() if lbl != y[i] for j in idxs]
        conflict_idx[i] = int(rng.choice(cands)) if cands else (i + 1) % n
    perm_t = torch.from_numpy(conflict_idx)

    # Gaussian noise at 2.5 sigma in normalized feature/logit scale
    gen = torch.Generator().manual_seed(seed)
    v_noise_p = torch.randn(batch_clean["penult_v"].shape, generator=gen) * 2.5 * batch_clean["penult_v"].std(dim=0, keepdim=True).clamp(min=0.1)
    v_noise_l = torch.randn(batch_clean["logits_v"].shape, generator=gen) * 2.5 * batch_clean["logits_v"].std(dim=0, keepdim=True).clamp(min=0.2)
    a_noise_p = torch.randn(batch_clean["penult_a"].shape, generator=gen) * 2.5 * batch_clean["penult_a"].std(dim=0, keepdim=True).clamp(min=0.1)
    a_noise_l = torch.randn(batch_clean["logits_a"].shape, generator=gen) * 2.5 * batch_clean["logits_a"].std(dim=0, keepdim=True).clamp(min=0.2)

    scenarios: dict[str, tuple[dict[str, Tensor], Tensor | None, Tensor | None]] = {
        "clean": (batch_clean, None, None),
        "visual_conflict_swap": (
            {
                "logits_a": batch_clean["logits_a"],
                "penult_a": batch_clean["penult_a"],
                "logits_v": batch_clean["logits_v"][perm_t],
                "penult_v": batch_clean["penult_v"][perm_t],
            },
            None,
            None,
        ),
        "audio_conflict_swap": (
            {
                "logits_a": batch_clean["logits_a"][perm_t],
                "penult_a": batch_clean["penult_a"][perm_t],
                "logits_v": batch_clean["logits_v"],
                "penult_v": batch_clean["penult_v"],
            },
            None,
            None,
        ),
        "visual_heavy_noise": (
            {
                "logits_a": batch_clean["logits_a"],
                "penult_a": batch_clean["penult_a"],
                "logits_v": batch_clean["logits_v"] + v_noise_l,
                "penult_v": batch_clean["penult_v"] + v_noise_p,
            },
            None,
            None,
        ),
        "audio_heavy_noise": (
            {
                "logits_a": batch_clean["logits_a"] + a_noise_l,
                "penult_a": batch_clean["penult_a"] + a_noise_p,
                "logits_v": batch_clean["logits_v"],
                "penult_v": batch_clean["penult_v"],
            },
            None,
            None,
        ),
        "missing_visual_fallback": (
            {
                "logits_a": batch_clean["logits_a"],
                "penult_a": batch_clean["penult_a"],
                "logits_v": torch.zeros_like(batch_clean["logits_v"]),
                "penult_v": torch.zeros_like(batch_clean["penult_v"]),
            },
            torch.ones(n),
            torch.zeros(n),
        ),
        "missing_audio_fallback": (
            {
                "logits_a": torch.zeros_like(batch_clean["logits_a"]),
                "penult_a": torch.zeros_like(batch_clean["penult_a"]),
                "logits_v": batch_clean["logits_v"],
                "penult_v": batch_clean["penult_v"],
            },
            torch.zeros(n),
            torch.ones(n),
        ),
    }

    out: dict[str, Any] = {}
    for sname, (sbatch, pa_m, pv_m) in scenarios.items():
        pa_s = sbatch["logits_a"].softmax(dim=-1).clamp(min=1e-12)
        pv_s = sbatch["logits_v"].softmax(dim=-1).clamp(min=1e-12)
        lin_p = (0.6 * pa_s + 0.4 * pv_s).argmax(dim=-1).numpy() if pa_m is None and pv_m is None else (
            pa_s.argmax(dim=-1).numpy() if pv_m is not None and float(pv_m.max()) == 0.0 else pv_s.argmax(dim=-1).numpy()
        )
        poe_p = (0.6 * pa_s.log() + 0.4 * pv_s.log()).argmax(dim=-1).numpy() if pa_m is None and pv_m is None else lin_p
        s_row: dict[str, Any] = {
            "Linear_060_040": classification_metrics(y, lin_p, num_classes)["uar"],
            "PoE_fixed_060_040": classification_metrics(y, poe_p, num_classes)["uar"],
        }
        for mname, minfo in models_by_name.items():
            ev = _eval_stage2_split(
                minfo["model"], val_split, embed_source, num_classes, device,
                present_a=pa_m, present_v=pv_m, override_batch=sbatch,
            )
            s_row[mname] = ev["metrics"]["uar"]
        out[sname] = s_row
    return out


ARCH_DISPLAY = {
    "static_cal_poe": "StaticCalPoe",
    "tmc_oof": "TMC_OOF",
    "qmf_oof": "QMF_OOF",
    "dynamic_qcal_no_res": "DynamicQCal_NoRes",
    "dynamic_qcal_poe": "DynamicQCalPoe",
}


def cmd_train_stage2_oof(args: argparse.Namespace) -> None:
    """Train all frozen-Stage-1 OOF fusion architectures strictly on oof_train, selecting epochs on val."""
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    out_dir = Path(args.output)
    fit_dir = out_dir / "fit"
    base_dir = out_dir / "stage2_baselines_fit"
    fit_dir.mkdir(parents=True, exist_ok=True)
    base_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    classes = list(cache["classes"])
    num_classes = len(classes)
    arches = [a.strip() for a in args.arches.split(",") if a.strip()]

    results: dict[str, dict[str, Any]] = {}
    val_summary: dict[str, Any] = {k: {"uar": v["uar"], "wa": v["wa"], "macro_f1": v["macro_f1"]} for k, v in cache["val_refs"].items()}

    for a_idx, spec_name in enumerate(arches):
        real_arch = "dynamic_qcal_poe" if spec_name == "dynamic_qcal_no_res" else spec_name
        kwargs: dict[str, Any] = {}
        if real_arch == "dynamic_qcal_poe":
            kwargs = {
                "align_dim": args.align_dim,
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
                "class_specific_weights": args.class_specific_weights,
                "min_temp": args.min_temp,
                "max_temp": args.max_temp,
                "max_w_delta": args.max_w_delta,
                "max_t_delta": args.max_t_delta,
                "cm_max_delta": args.cm_max_delta,
                "use_residual": (spec_name != "dynamic_qcal_no_res"),
                "use_dynamic_temp": not args.no_dynamic_temp,
            }
        elif real_arch == "static_cal_poe":
            kwargs = {"class_specific_weights": args.class_specific_weights}

        res = _train_one_stage2_arch(
            arch=real_arch,
            arch_kwargs=kwargs,
            cache=cache,
            embed_source=args.embed_source,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            cal_lr=args.cal_lr,
            head_lr=args.head_lr,
            weight_decay=args.weight_decay,
            corrupt_prob=args.corrupt_prob,
            use_class_weights=not args.no_class_weights,
            device=device,
            seed=args.seed + a_idx,
        )
        disp = ARCH_DISPLAY.get(spec_name, spec_name)
        results[disp] = res
        val_met = res["best_val_eval"]["metrics"]
        val_summary[disp] = {
            "uar": val_met["uar"],
            "wa": val_met["wa"],
            "macro_f1": val_met["macro_f1"],
            "loss": val_met["loss"],
            "best_epoch": res["best_epoch"],
            "calibration": res["best_val_eval"]["calibration"],
        }
        ckpt_payload = {
            "spec_name": spec_name,
            "display_name": disp,
            "arch": real_arch,
            "config": res["arch_kwargs"],
            "embed_source": args.embed_source,
            "classes": classes,
            "audio_dim": res["audio_dim"],
            "visual_dim": res["visual_dim"],
            "num_classes": num_classes,
            "audio_ckpt": cache["audio_ckpt"],
            "visual_ckpt": cache["visual_ckpt"],
            "state_dict": res["state_dict"],
            "best_epoch": res["best_epoch"],
            "best_validation_uar": res["best_val_uar"],
            "best_calibration": res["best_val_eval"]["calibration"],
            "seed": args.seed + a_idx,
        }
        torch.save(ckpt_payload, base_dir / f"{spec_name}_best.pt")

        if spec_name == "dynamic_qcal_poe":
            torch.save(ckpt_payload, fit_dir / "best.pt")
            _plot_stage2_curves(fit_dir, res["history"], res["best_epoch"])
            with (fit_dir / "epochs.csv").open("w", encoding="utf-8", newline="") as f:
                cols = ["epoch", "train_loss", "train_uar", "train_wa", "val_loss", "val_uar", "val_wa", "val_macro_f1"]
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for h in res["history"]:
                    w.writerow(
                        {
                            "epoch": h["epoch"],
                            "train_loss": h["train"]["loss"],
                            "train_uar": h["train"]["uar"],
                            "train_wa": h["train"]["wa"],
                            "val_loss": h["val"]["loss"],
                            "val_uar": h["val"]["uar"],
                            "val_wa": h["val"]["wa"],
                            "val_macro_f1": h["val"]["macro_f1"],
                        }
                    )
            val_poe = cache["val_refs"]["PoE_fixed_060_040"]["uar"]
            val_lin = cache["val_refs"]["Linear_060_040"]["uar"]
            fit_summary = {
                "fold": int(cache["fold"]),
                "best_epoch": int(res["best_epoch"]),
                "best_validation_uar": float(res["best_val_uar"]),
                "epochs_completed": len(res["history"]),
                "test_evaluated": False,
                "cal_holdout_folds": len(cache["inner_audio_uars"]),
                "fit_train_samples": len(cache["oof_train"]["sample_ids"]),
                "checkpoint_sha256": sha256(fit_dir / "best.pt"),
                "best_calibration": res["best_val_eval"]["calibration"],
                "val_references": cache["val_refs"],
                "delta_vs_PoE_fixed_060_040_pp": round((res["best_val_uar"] - val_poe) * 100.0, 3),
                "delta_vs_Linear_060_040_pp": round((res["best_val_uar"] - val_lin) * 100.0, 3),
                "embed_source": args.embed_source,
            }
            write_json(fit_dir / "fit_summary.json", fit_summary)

    stress_val = _run_val_stress_diagnostics(results, cache["val"], args.embed_source, num_classes, device, seed=args.seed)
    write_json(out_dir / "val_comparison.json", val_summary)
    write_json(out_dir / "val_stress_diagnostics.json", stress_val)

    print(f"[b1-stage2] Fold {cache['fold']} VAL summary:", flush=True)
    for k, v in val_summary.items():
        print(f"  {k:20s}: UAR={v['uar']*100:.2f}% WA={v['wa']*100:.2f}%", flush=True)
    print("[b1-stage2] VAL stress (UAR %):", json.dumps({k: {m: round(x * 100.0, 2) for m, x in row.items()} for k, row in stress_val.items()}, ensure_ascii=False), flush=True)


def _save_confusion_png(cm: np.ndarray, classes: list[str], uar: float, path: Path, title: str) -> None:
    plt.style.use("default")
    cm_norm = cm.astype(np.float64) / np.clip(cm.sum(axis=1, keepdims=True), 1.0, None)
    fig, ax = plt.subplots(figsize=(6.0, 5.2), dpi=160)
    ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{title} (UAR={uar*100:.2f}%)")
    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm_norm[i, j] * 100.0
            ax.text(j, i, f"{val:.1f}%\n({int(cm[i, j])})", ha="center", va="center", color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def cmd_eval_test_once(args: argparse.Namespace) -> None:
    """Locked single-pass independent TEST evaluation for frozen Stage-1 + all locked Stage-2 models."""
    manifest, splits = _default_paths(args.dataset)
    if args.manifest:
        manifest = args.manifest
    if args.splits:
        splits = args.splits

    stage2_dir = Path(args.stage2_dir)
    out_dir = Path(args.output) if args.output else stage2_dir
    test_dir = out_dir / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    if (test_dir / "metrics.json").is_file() and not args.overwrite:
        print(f"[b1-test] Locked test already evaluated at {test_dir / 'metrics.json'}; pass --overwrite to re-run.", flush=True)
        return

    cache_val = torch.load(args.cache, map_location="cpu", weights_only=False)
    fold = int(cache_val["fold"])
    test_records, classes, m_sha, s_sha = _load_split_records(manifest, splits, fold, "test")
    num_classes = len(classes)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    _enable_fast_cuda_matmul(device.type)
    precision = "fp32" if device.type == "cpu" else args.precision
    workers = _resolve_num_workers(args.num_workers, device.type)

    audio_ckpt_path = _resolve_single_path(args.audio_ckpt or cache_val["audio_ckpt"])
    visual_ckpt_path = _resolve_single_path(args.visual_ckpt or cache_val["visual_ckpt"])

    test_cache_file = test_dir / "test_stage1_cache.pt"
    if test_cache_file.is_file() and not args.overwrite:
        test_aligned = torch.load(test_cache_file, map_location="cpu", weights_only=False)
    else:
        audio_model, _ = _load_stage1_checkpoint(audio_ckpt_path, device)
        visual_model, _ = _load_stage1_checkpoint(visual_ckpt_path, device)
        test_a = extract_stage1_branch_split(
            audio_model, test_records, "audio", args.dataset, device,
            batch_size=args.batch_size, num_workers=workers, precision=precision,
        )
        test_v = extract_stage1_branch_split(
            visual_model, test_records, "visual", args.dataset, device,
            batch_size=args.batch_size, num_workers=workers, precision=precision,
        )
        test_aligned = _align_av_split(test_a, test_v)
        torch.save(test_aligned, test_cache_file)
        del audio_model, visual_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    refs_test = _recompute_split_refs(test_aligned, num_classes)
    all_models_metrics: dict[str, Any] = dict(refs_test)

    base_dir = stage2_dir / "stage2_baselines_fit"
    baseline_preds: dict[str, np.ndarray] = {}
    for ckpt_file in sorted(base_dir.glob("*_best.pt")):
        ck = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        model = build_stage2_oof_model(
            ck["arch"], audio_dim=ck["audio_dim"], visual_dim=ck["visual_dim"], num_classes=ck["num_classes"], **ck["config"]
        ).to(device)
        model.load_state_dict(ck["state_dict"])
        ev = _eval_stage2_split(model, test_aligned, ck["embed_source"], num_classes, device)
        disp = ck.get("display_name", ck["spec_name"])
        all_models_metrics[disp] = ev["metrics"]
        baseline_preds[disp] = ev["preds"]

    # Primary locked DynamicQCalPoe checkpoint
    prim_ck = torch.load(stage2_dir / "fit" / "best.pt", map_location="cpu", weights_only=False)
    prim_model = build_stage2_oof_model(
        prim_ck["arch"],
        audio_dim=prim_ck["audio_dim"],
        visual_dim=prim_ck["visual_dim"],
        num_classes=prim_ck["num_classes"],
        **prim_ck["config"],
    ).to(device)
    prim_model.load_state_dict(prim_ck["state_dict"])
    prim_ev = _eval_stage2_split(prim_model, test_aligned, prim_ck["embed_source"], num_classes, device)
    all_models_metrics["DynamicQCalPoe"] = prim_ev["metrics"]

    y = test_aligned["labels"].numpy()
    sids = test_aligned["sample_ids"]
    pred_rows = [
        {"sample_id": sid, "label": int(yt), "prediction": int(yp), "probabilities": probs.tolist()}
        for sid, yt, yp, probs in zip(sids, y, prim_ev["preds"], prim_ev["probs"])
    ]
    write_predictions(test_dir / "predictions.csv", pred_rows, classes)

    cm_arr = np.asarray(prim_ev["metrics"]["confusion_matrix"], dtype=np.int64)
    _save_confusion_png(cm_arr, classes, prim_ev["metrics"]["uar"], test_dir / "confusion_matrix.png", f"{args.dataset} Fold {fold} DynamicQCalPoe")
    with (test_dir / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred", *classes])
        for cname, row in zip(classes, cm_arr.tolist()):
            w.writerow([cname, *row])

    cal_anchor_met = prim_ev["components"].get("Joint_Cal_Anchor", refs_test["PoE_fixed_060_040"])
    metrics_payload = {
        "dataset": args.dataset,
        "fold": fold,
        "classes": classes,
        "manifest_sha256": m_sha,
        "split_sha256": s_sha,
        "test_evaluated": True,
        "metrics": {
            **prim_ev["metrics"],
            "components": {
                "Joint_Full": prim_ev["metrics"],
                "Joint_Cal_Anchor": cal_anchor_met,
                "Joint_Audio_Aux": refs_test["Audio_Stage1"],
                "Joint_Visual_Aux": refs_test["Visual_Stage1"],
            },
            "calibration": prim_ev["calibration"],
        },
        "all_models_test": all_models_metrics,
    }
    write_json(test_dir / "metrics.json", metrics_payload)
    write_json(test_dir / "stage2_all_models_test.json", all_models_metrics)

    report_lines = [
        f"{args.dataset} Fold {fold} Locked Independent Test Report (N={len(y)})",
        f"Audio_Stage1     : UAR={refs_test['Audio_Stage1']['uar']*100:.2f}% | WA={refs_test['Audio_Stage1']['wa']*100:.2f}%",
        f"Visual_Stage1    : UAR={refs_test['Visual_Stage1']['uar']*100:.2f}% | WA={refs_test['Visual_Stage1']['wa']*100:.2f}%",
        f"Linear_060_040   : UAR={refs_test['Linear_060_040']['uar']*100:.2f}% | WA={refs_test['Linear_060_040']['wa']*100:.2f}%",
        f"PoE_fixed_060_040: UAR={refs_test['PoE_fixed_060_040']['uar']*100:.2f}% | WA={refs_test['PoE_fixed_060_040']['wa']*100:.2f}%",
        f"StaticCalPoe     : UAR={all_models_metrics.get('StaticCalPoe', {}).get('uar', 0)*100:.2f}%",
        f"TMC_OOF          : UAR={all_models_metrics.get('TMC_OOF', {}).get('uar', 0)*100:.2f}%",
        f"QMF_OOF          : UAR={all_models_metrics.get('QMF_OOF', {}).get('uar', 0)*100:.2f}%",
        f"DynamicQCal_NoRes: UAR={all_models_metrics.get('DynamicQCal_NoRes', {}).get('uar', 0)*100:.2f}%",
        f"DynamicQCalPoe   : UAR={prim_ev['metrics']['uar']*100:.2f}% | WA={prim_ev['metrics']['wa']*100:.2f}% | F1={prim_ev['metrics']['macro_f1']*100:.2f}%",
    ]
    (test_dir / "report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("\n".join(report_lines), flush=True)


def _exact_mcnemar(y_true: np.ndarray, pred_new: np.ndarray, pred_ref: np.ndarray) -> dict[str, Any]:
    c_new = pred_new == y_true
    c_ref = pred_ref == y_true
    b = int(np.sum(c_new & (~c_ref)))
    c = int(np.sum((~c_new) & c_ref))
    n_disc = b + c
    pval = float(binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    return {
        "n": int(len(y_true)),
        "b_new_right_ref_wrong": b,
        "c_new_wrong_ref_right": c,
        "net_correct_diff": b - c,
        "n_discordant": n_disc,
        "p_value": pval,
    }


def cmd_summarize_b1_5fold(args: argparse.Namespace) -> None:
    """Aggregate locked 5-fold Stage-1/Stage-2 comparisons + pooled exact McNemar for B1."""
    root = Path(args.root)
    folds = list(args.folds)
    all_keys: list[str] = []
    per_fold_rows: list[dict[str, Any]] = []
    pooled_y: list[np.ndarray] = []
    pooled_preds: dict[str, list[np.ndarray]] = {}
    classes: list[str] | None = None

    for fold in folds:
        test_dir = root / f"fold{fold}" / "test"
        fit_sum = json.loads((root / f"fold{fold}" / "fit" / "fit_summary.json").read_text(encoding="utf-8"))
        m_json = json.loads((test_dir / "metrics.json").read_text(encoding="utf-8"))
        if classes is None:
            classes = list(m_json["classes"])
        tc = torch.load(test_dir / "test_stage1_cache.pt", map_location="cpu", weights_only=False)
        y = tc["labels"].numpy()
        pooled_y.append(y)

        all_m = m_json["all_models_test"]
        if not all_keys:
            all_keys = list(all_m.keys())
            for k in all_keys:
                pooled_preds[k] = []

        # Collect predictions per model for exact pooled McNemar
        la = tc["logits_a"]
        lv = tc["logits_v"]
        pa = la.softmax(dim=-1).clamp(min=1e-12)
        pv = lv.softmax(dim=-1).clamp(min=1e-12)
        fold_preds: dict[str, np.ndarray] = {
            "Audio_Stage1": la.argmax(dim=-1).numpy(),
            "Visual_Stage1": lv.argmax(dim=-1).numpy(),
            "Linear_060_040": (0.6 * pa + 0.4 * pv).argmax(dim=-1).numpy(),
            "PoE_fixed_060_040": (0.6 * pa.log() + 0.4 * pv.log()).argmax(dim=-1).numpy(),
            "PoE_fixed_050_050": (0.5 * pa.log() + 0.5 * pv.log()).argmax(dim=-1).numpy(),
        }
        base_dir = root / f"fold{fold}" / "stage2_baselines_fit"
        device = torch.device("cpu")
        for ckpt_file in sorted(base_dir.glob("*_best.pt")):
            ck = torch.load(ckpt_file, map_location="cpu", weights_only=False)
            m = build_stage2_oof_model(ck["arch"], ck["audio_dim"], ck["visual_dim"], ck["num_classes"], **ck["config"])
            m.load_state_dict(ck["state_dict"])
            ev = _eval_stage2_split(m, tc, ck["embed_source"], ck["num_classes"], device)
            disp = ck.get("display_name", ck["spec_name"])
            fold_preds[disp] = ev["preds"]

        prim_ck = torch.load(root / f"fold{fold}" / "fit" / "best.pt", map_location="cpu", weights_only=False)
        pm = build_stage2_oof_model(prim_ck["arch"], prim_ck["audio_dim"], prim_ck["visual_dim"], prim_ck["num_classes"], **prim_ck["config"])
        pm.load_state_dict(prim_ck["state_dict"])
        fold_preds["DynamicQCalPoe"] = _eval_stage2_split(pm, tc, prim_ck["embed_source"], prim_ck["num_classes"], device)["preds"]

        for k in all_keys:
            if k in fold_preds:
                pooled_preds[k].append(fold_preds[k])

        per_fold_rows.append(
            {
                "fold": fold,
                "n_test": int(len(y)),
                "best_epoch": int(fit_sum["best_epoch"]),
                "val_uar": float(fit_sum["best_validation_uar"]),
                "calibration": fit_sum["best_calibration"],
                "test_uar": {k: float(all_m[k]["uar"]) for k in all_keys},
            }
        )

    assert classes is not None
    n_cls = len(classes)
    y_all = np.concatenate(pooled_y, axis=0)
    five_fold: dict[str, Any] = {}
    pooled_oof: dict[str, Any] = {}
    for k in all_keys:
        uars = np.array([r["test_uar"][k] for r in per_fold_rows], dtype=np.float64)
        five_fold[k] = {
            "uar_mean": float(uars.mean()),
            "uar_std_ddof1": float(uars.std(ddof=1)) if len(uars) > 1 else 0.0,
            "per_fold_uar": uars.tolist(),
        }
        if len(pooled_preds[k]) == len(folds):
            pooled_oof[k] = classification_metrics(y_all, np.concatenate(pooled_preds[k], axis=0), n_cls)

    mcnemar: dict[str, Any] = {}
    if "DynamicQCalPoe" in pooled_preds and len(pooled_preds["DynamicQCalPoe"]) == len(folds):
        p_dyn = np.concatenate(pooled_preds["DynamicQCalPoe"], axis=0)
        for ref in all_keys:
            if ref == "DynamicQCalPoe" or len(pooled_preds[ref]) != len(folds):
                continue
            mc = _exact_mcnemar(y_all, p_dyn, np.concatenate(pooled_preds[ref], axis=0))
            mc["delta_uar_5fold_pp"] = round((five_fold["DynamicQCalPoe"]["uar_mean"] - five_fold[ref]["uar_mean"]) * 100.0, 3)
            mc["delta_uar_pooled_pp"] = round((pooled_oof["DynamicQCalPoe"]["uar"] - pooled_oof[ref]["uar"]) * 100.0, 3)
            mcnemar[f"DynamicQCalPoe_vs_{ref}"] = mc

    out_dir = Path(args.out_dir) if args.out_dir else root / "summary_b1_5fold"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "root": str(root),
        "folds": folds,
        "classes": classes,
        "n_total_test": int(len(y_all)),
        "per_fold": per_fold_rows,
        "five_fold_summary": five_fold,
        "pooled_oof": pooled_oof,
        "mcnemar_exact_vs_DynamicQCalPoe": mcnemar,
    }
    write_json(out_dir / "b1_five_fold_summary.json", summary)

    md_lines = [
        f"# Route B1 5-Fold Locked Evaluation (`N = {len(y_all)}`)",
        "",
        "| Model | 5-Fold Test UAR ± SD (ddof=1) | Pooled OOF UAR | McNemar p (vs B1) |",
        "|---|---:|---:|---:|",
    ]
    for k in all_keys:
        s = five_fold[k]
        p_uar = f"{pooled_oof[k]['uar']*100:.2f}%" if k in pooled_oof else "—"
        mc_p = f"`{mcnemar[f'DynamicQCalPoe_vs_{k}']['p_value']:.3e}`" if f"DynamicQCalPoe_vs_{k}" in mcnemar else "—"
        md_lines.append(f"| `{k}` | **{s['uar_mean']*100:.2f}% ± {s['uar_std_ddof1']*100:.2f}%** | {p_uar} | {mc_p} |")
    (out_dir / "b1_five_fold_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines), flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_v = sub.add_parser("train-marlin-visual")
    sp_v.add_argument("--dataset", choices=["crema", "iemocap"], required=True)
    sp_v.add_argument("--manifest", default=None)
    sp_v.add_argument("--splits", default=None)
    sp_v.add_argument("--folds", nargs="+", type=int, default=[0])
    sp_v.add_argument("--output-dir", required=True)
    sp_v.add_argument("--seed", type=int, default=2026)
    sp_v.add_argument("--unfreeze-last-n", type=int, default=4)
    sp_v.add_argument("--temporal-layers", type=int, default=1)
    sp_v.add_argument("--temporal-dim", type=int, default=256)
    sp_v.add_argument("--dropout", type=float, default=0.30)
    sp_v.add_argument("--backbone-lr", type=float, default=5e-6)
    sp_v.add_argument("--head-lr", type=float, default=1e-4)
    sp_v.add_argument("--weight-decay", type=float, default=1e-2)
    sp_v.add_argument("--epochs", type=int, default=20)
    sp_v.add_argument("--patience", type=int, default=6)
    sp_v.add_argument("--batch-size", type=int, default=32)
    sp_v.add_argument("--accum-steps", type=int, default=1)
    sp_v.add_argument("--num-workers", type=int, default=8)
    sp_v.add_argument("--device", default="cuda")
    sp_v.add_argument("--precision", default="bf16")
    sp_v.add_argument("--flip-aug", action="store_true")
    sp_v.add_argument("--allow-hub-download", action="store_true")
    sp_v.add_argument("--eval-test", action="store_true")
    sp_v.add_argument("--overwrite", action="store_true")

    sp_c = sub.add_parser("extract-stage1-oof-cache")
    sp_c.add_argument("--dataset", choices=["crema", "iemocap"], required=True)
    sp_c.add_argument("--manifest", default=None)
    sp_c.add_argument("--splits", default=None)
    sp_c.add_argument("--fold", type=int, required=True)
    sp_c.add_argument("--audio-ckpt", required=True)
    sp_c.add_argument("--visual-ckpt", required=True)
    sp_c.add_argument("--output", required=True)
    sp_c.add_argument("--reuse-audio-cache", default=None)
    sp_c.add_argument("--inner-folds", type=int, default=3)
    sp_c.add_argument("--inner-audio-epochs", type=int, default=10)
    sp_c.add_argument("--inner-audio-patience", type=int, default=3)
    sp_c.add_argument("--inner-audio-batch-size", type=int, default=16)
    sp_c.add_argument("--inner-audio-accum", type=int, default=2)
    sp_c.add_argument("--inner-audio-head-lr", type=float, default=None)
    sp_c.add_argument("--inner-audio-backbone-lr", type=float, default=None)
    sp_c.add_argument("--inner-visual-epochs", type=int, default=12)
    sp_c.add_argument("--inner-visual-patience", type=int, default=4)
    sp_c.add_argument("--inner-visual-batch-size", type=int, default=32)
    sp_c.add_argument("--inner-visual-accum", type=int, default=1)
    sp_c.add_argument("--eval-batch-size", type=int, default=32)
    sp_c.add_argument("--num-workers", type=int, default=8)
    sp_c.add_argument("--flip-aug", action="store_true")
    sp_c.add_argument("--device", default="cuda")
    sp_c.add_argument("--precision", default="bf16")
    sp_c.add_argument("--seed", type=int, default=2026)
    sp_c.add_argument("--overwrite", action="store_true")

    sp_s2 = sub.add_parser("train-stage2-oof")
    sp_s2.add_argument("--cache", required=True)
    sp_s2.add_argument("--output", required=True)
    sp_s2.add_argument("--arches", default="static_cal_poe,tmc_oof,qmf_oof,dynamic_qcal_no_res,dynamic_qcal_poe")
    sp_s2.add_argument("--embed-source", choices=["backbone_embed", "penult"], default="backbone_embed")
    sp_s2.add_argument("--epochs", type=int, default=40)
    sp_s2.add_argument("--patience", type=int, default=10)
    sp_s2.add_argument("--batch-size", type=int, default=128)
    sp_s2.add_argument("--cal-lr", type=float, default=5e-4)
    sp_s2.add_argument("--head-lr", type=float, default=5e-4)
    sp_s2.add_argument("--weight-decay", type=float, default=5e-2)
    sp_s2.add_argument("--corrupt-prob", type=float, default=0.25)
    sp_s2.add_argument("--align-dim", type=int, default=64)
    sp_s2.add_argument("--hidden-dim", type=int, default=64)
    sp_s2.add_argument("--dropout", type=float, default=0.35)
    sp_s2.add_argument("--min-temp", type=float, default=0.90)
    sp_s2.add_argument("--max-temp", type=float, default=6.0)
    sp_s2.add_argument("--max-w-delta", type=float, default=0.6)
    sp_s2.add_argument("--max-t-delta", type=float, default=1.0)
    sp_s2.add_argument("--cm-max-delta", type=float, default=0.25)
    sp_s2.add_argument("--class-specific-weights", action="store_true")
    sp_s2.add_argument("--no-dynamic-temp", action="store_true")
    sp_s2.add_argument("--no-class-weights", action="store_true")
    sp_s2.add_argument("--device", default="cuda")
    sp_s2.add_argument("--seed", type=int, default=2026)

    sp_te = sub.add_parser("eval-test-once")
    sp_te.add_argument("--dataset", choices=["crema", "iemocap"], required=True)
    sp_te.add_argument("--manifest", default=None)
    sp_te.add_argument("--splits", default=None)
    sp_te.add_argument("--cache", required=True)
    sp_te.add_argument("--stage2-dir", required=True)
    sp_te.add_argument("--audio-ckpt", default=None)
    sp_te.add_argument("--visual-ckpt", default=None)
    sp_te.add_argument("--output", default=None)
    sp_te.add_argument("--batch-size", type=int, default=16)
    sp_te.add_argument("--num-workers", type=int, default=4)
    sp_te.add_argument("--device", default="cuda")
    sp_te.add_argument("--precision", default="bf16")
    sp_te.add_argument("--overwrite", action="store_true")

    sp_sum = sub.add_parser("summarize-b1-5fold")
    sp_sum.add_argument("--root", required=True)
    sp_sum.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    sp_sum.add_argument("--out-dir", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.cmd == "train-marlin-visual":
        cmd_train_marlin_visual(args)
    elif args.cmd == "extract-stage1-oof-cache":
        cmd_extract_stage1_oof_cache(args)
    elif args.cmd == "train-stage2-oof":
        cmd_train_stage2_oof(args)
    elif args.cmd == "eval-test-once":
        cmd_eval_test_once(args)
    elif args.cmd == "summarize-b1-5fold":
        cmd_summarize_b1_5fold(args)


if __name__ == "__main__":
    main()
