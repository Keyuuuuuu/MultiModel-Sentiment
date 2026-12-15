"""Checkpoint 1 runner: Mechanism B (End-to-End Co-Adaptive Joint PoE) & Mechanism A (Inner-4-Fold Speaker-OOF)."""
from __future__ import annotations

import os

os.environ.setdefault("HF_HOME", "/root/autodl-tmp/ser-cache/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from avemotion.datasets import EmotionDataset, collate_batch
from avemotion.joint_and_oof_fusion import (
    FrameAudioCrossPoeNet,
    JointCrossModalPoeNet,
    LogitInteractionPoeNet,
    NeutralCalibratedPoeHead,
    PairedEmotionDataset,
    apply_visual_grad_modulation,
    collate_paired_batch,
    compute_ogm_visual_coef,
    evaluate_joint_components,
    make_inner_oof_folds,
    sample_modality_presence,
)
from avemotion.manifest import CLASSES
from avemotion.metrics import classification_metrics
from avemotion.models import build_model
from avemotion.reporting import write_classification_report, write_predictions
from avemotion.train import (
    autocast_context,
    check_prepared,
    environment,
    evaluate_model,
    load_protocol,
    schedule,
    seed_everything,
    seed_worker,
    sha256,
    to_device,
    write_json,
)

WAVLM_NAME = "microsoft/wavlm-large"
WAVLM_REV = "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c"
CLIP_NAME = "openai/clip-vit-base-patch16"
CLIP_REV = "57c216476eefef5ab752ec549e440a49ae4ae5f3"


def default_audio_cfg(unfreeze_last_n: int = 12, local_files_only: bool = True) -> dict[str, Any]:
    return {
        "branch": "audio",
        "variant": "a0",
        "pretrained_name": WAVLM_NAME,
        "revision": WAVLM_REV,
        "freeze_backbone": unfreeze_last_n <= 0,
        "unfreeze_last_n": int(unfreeze_last_n),
        "dropout": 0.2,
        "sample_rate": 16000,
        "local_files_only": local_files_only,
    }


def default_visual_cfg(
    unfreeze_last_n: int = 2,
    temporal_dim: int = 256,
    temporal_layers: int = 1,
    temporal_heads: int = 4,
    local_files_only: bool = True,
) -> dict[str, Any]:
    return {
        "branch": "visual",
        "variant": "v1",
        "pretrained_name": CLIP_NAME,
        "revision": CLIP_REV,
        "freeze_backbone": unfreeze_last_n <= 0,
        "unfreeze_last_n": int(unfreeze_last_n),
        "temporal_dim": int(temporal_dim),
        "temporal_layers": int(temporal_layers),
        "temporal_heads": int(temporal_heads),
        "position_scale": 10.0,
        "dropout": 0.2,
        "sample_rate": 16000,
        "local_files_only": local_files_only,
    }


def _read_prediction_probs(csv_path: Path, sample_ids: list[str], classes: list[str]) -> np.ndarray:
    prob_cols = [f"p_{c}" for c in classes]
    by_id: dict[str, list[float]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            by_id[row["sample_id"]] = [float(row[col]) for col in prob_cols]
    missing = [sid for sid in sample_ids if sid not in by_id]
    if missing:
        raise ValueError(f"{csv_path} missing {len(missing)} sample IDs (e.g. {missing[:3]})")
    return np.asarray([by_id[sid] for sid in sample_ids], dtype=np.float64)


def compute_stage1_references(
    audio_csv: Path | None,
    visual_csv: Path | None,
    records: list[dict[str, Any]],
    classes: list[str],
) -> dict[str, Any] | None:
    if audio_csv is None or visual_csv is None or not audio_csv.is_file() or not visual_csv.is_file():
        return None
    sids = [r["sample_id"] for r in records]
    labels = np.asarray([int(r["label"]) for r in records], dtype=np.int64)
    pa = np.clip(_read_prediction_probs(audio_csv, sids, classes), 1e-12, 1.0)
    pv = np.clip(_read_prediction_probs(visual_csv, sids, classes), 1e-12, 1.0)
    pa /= pa.sum(axis=1, keepdims=True)
    pv /= pv.sum(axis=1, keepdims=True)

    refs = {
        "Audio_Stage1": pa.argmax(axis=1),
        "Visual_Stage1": pv.argmax(axis=1),
        "Linear_060_040": (0.6 * pa + 0.4 * pv).argmax(axis=1),
        "PoE_fixed_060_040": (0.6 * np.log(pa) + 0.4 * np.log(pv)).argmax(axis=1),
        "PoE_fixed_050_050": (0.5 * np.log(pa) + 0.5 * np.log(pv)).argmax(axis=1),
    }
    return {name: classification_metrics(labels, pred, len(classes)) for name, pred in refs.items()}


def _make_paired_loader(
    records: list[dict[str, Any]],
    training: bool,
    batch_size: int,
    seed: int,
    num_workers: int = 0,
    prefetch_factor: int = 2,
    max_audio_seconds: float | None = None,
    aug_config: dict[str, Any] | None = None,
) -> DataLoader:
    max_samples = None if max_audio_seconds is None else int(round(max_audio_seconds * 16000))
    ds = PairedEmotionDataset(records, training=training, max_audio_samples=max_samples, aug_config=aug_config)
    gen = torch.Generator().manual_seed(seed)
    opts = {"persistent_workers": num_workers > 0, "prefetch_factor": prefetch_factor} if num_workers > 0 else {}
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=training,
        num_workers=num_workers,
        collate_fn=collate_paired_batch,
        worker_init_fn=seed_worker,
        generator=gen,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        **opts,
    )


def _plot_joint_curves(out_dir: Path, history: list[dict[str, Any]], best_epoch: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, key in zip(axes.flat, ("loss", "wa", "uar", "macro_f1")):
        ax.plot(epochs, [row["train"][key] for row in history], marker="o", label="train")
        ax.plot(epochs, [row["val"][key] for row in history], marker="o", label="val")
        ax.axvline(best_epoch, linestyle="--", color="gray", label="selected epoch")
        ax.set(xlabel="Epoch", ylabel=key, title=key.upper() if key != "loss" else "Loss (train total / val CE)")
        if key != "loss":
            ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(out_dir / "learning_curves.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    axes[0].plot(epochs, [row["calibration"]["wa_share_mean"] for row in history], marker="o", label="wa_share_mean")
    axes[0].axhline(0.5, linestyle="--", color="gray", label="neutral init (0.5)")
    axes[0].set(xlabel="Epoch", ylabel="Audio share", title="Learned Audio Share (init=0.50)")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, [row["calibration"]["T_a"] for row in history], marker="o", label="T_a")
    axes[1].plot(epochs, [row["calibration"]["T_v"] for row in history], marker="s", label="T_v")
    axes[1].plot(epochs, [row["calibration"]["Tv_over_Ta"] for row in history], marker="^", label="T_v / T_a")
    axes[1].axhline(1.0, linestyle="--", color="gray", label="neutral init (1.0)")
    axes[1].set(xlabel="Epoch", ylabel="Temperature", title="Learned Temperatures (init=1.00)")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    axes[2].plot(epochs, [row["val"]["components"]["Joint_Full"]["uar"] for row in history], marker="o", label="Joint_Full")
    axes[2].plot(epochs, [row["val"]["components"]["Joint_Cal_Anchor"]["uar"] for row in history], marker="s", label="Joint_Cal_Anchor")
    axes[2].plot(epochs, [row["val"]["components"]["Joint_Aux_PoE_050_050"]["uar"] for row in history], marker="^", label="Aux_PoE_0.5")
    axes[2].plot(epochs, [row["val"]["components"]["Joint_Audio_Aux"]["uar"] for row in history], linestyle=":", label="Audio_Aux")
    axes[2].plot(epochs, [row["val"]["components"]["Joint_Visual_Aux"]["uar"] for row in history], linestyle=":", label="Visual_Aux")
    axes[2].axvline(best_epoch, linestyle="--", color="gray")
    axes[2].set(xlabel="Epoch", ylabel="Val UAR", title="Validation Component Decomposition")
    axes[2].set_ylim(0, 1)
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=8)
    fig.savefig(out_dir / "calibration_trajectory.png", dpi=160)
    plt.close(fig)


def _write_epoch_reports(out_dir: Path, history: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    keys = ("loss", "wa", "uar", "macro_f1")
    header = [
        "epoch",
        *[f"{part}_{k}" for part in ("train", "val") for k in keys],
        "val_cal_anchor_uar",
        "val_aux_poe50_uar",
        "val_audio_aux_uar",
        "val_visual_aux_uar",
        "wa_share_mean",
        "T_a",
        "T_v",
        "Tv_over_Ta",
        "ogm_coef_v_mean",
        "seconds",
        "selected",
    ]
    rows = []
    for row in history:
        comp = row["val"]["components"]
        cal = row["calibration"]
        rows.append(
            [
                row["epoch"],
                *[row[part][k] for part in ("train", "val") for k in keys],
                comp["Joint_Cal_Anchor"]["uar"],
                comp["Joint_Aux_PoE_050_050"]["uar"],
                comp["Joint_Audio_Aux"]["uar"],
                comp["Joint_Visual_Aux"]["uar"],
                cal["wa_share_mean"],
                cal["T_a"],
                cal["T_v"],
                cal["Tv_over_Ta"],
                row["train"].get("ogm_coef_v_mean", 1.0),
                row["seconds"],
                row["selected"],
            ]
        )
    with (out_dir / "epochs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    lines = [json.dumps(summary, indent=2, ensure_ascii=False), "\t".join(header)]
    lines.extend("\t".join(str(x) for x in r) for r in rows)
    (out_dir / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _enable_grad_ckpt_if_requested(model: JointCrossModalPoeNet, enabled: bool) -> None:
    if not enabled:
        return
    for branch in (model.audio_branch, model.visual_branch):
        if hasattr(branch.backbone, "gradient_checkpointing_enable"):
            try:
                branch.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                branch.backbone.gradient_checkpointing_enable()


def _compute_class_balance_weights(labels: list[int], num_classes: int, device: torch.device) -> torch.Tensor:
    counts = torch.bincount(torch.as_tensor(labels, dtype=torch.long), minlength=num_classes).float().clamp(min=1.0)
    inv = counts.sum() / (float(num_classes) * counts)
    inv = inv / inv.mean().clamp(min=1e-8)
    return inv.to(device=device, dtype=torch.float32)


def _calibration_reg_loss(
    logits: torch.Tensor,
    logits_a: torch.Tensor,
    logits_v: torch.Tensor,
    labels: torch.Tensor,
    cal: NeutralCalibratedPoeHead,
    class_weights: torch.Tensor | None,
    bias_reg: float = 25.0,
    gate_reg: float = 0.5,
    wsum_reg: float = 0.0,
    weight_l2_reg: float = 0.02,
    unimodal_nll_reg: float = 0.5,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Calibrator NLL anchored by unimodal temperature NLL, smooth weights, zero-centered bias, and PoE mass~2."""
    loss = F.cross_entropy(logits.float(), labels, weight=class_weights, label_smoothing=label_smoothing)
    if unimodal_nll_reg > 0.0:
        _, _, ta, tv = cal.effective_weights()
        la_nll = F.cross_entropy(logits_a.float() / ta, labels, weight=class_weights, label_smoothing=0.0)
        lv_nll = F.cross_entropy(logits_v.float() / tv, labels, weight=class_weights, label_smoothing=0.0)
        loss = loss + float(unimodal_nll_reg) * 0.5 * (la_nll + lv_nll)
    if bias_reg > 0.0:
        loss = loss + float(bias_reg) * cal.class_bias.square().mean()
    if gate_reg > 0.0 and cal.gate_proj is not None:
        loss = loss + float(gate_reg) * cal.gate_proj.weight.square().mean()
    if weight_l2_reg > 0.0:
        loss = loss + float(weight_l2_reg) * 0.5 * (cal.raw_sa.square().mean() + cal.raw_sv.square().mean())
    if wsum_reg > 0.0:
        wa, wv, _, _ = cal.effective_weights()
        loss = loss + float(wsum_reg) * ((wa + wv) - 2.0).square().mean()
    return loss


def _calibrate_on_holdout(
    model: JointCrossModalPoeNet,
    cal_loader: DataLoader,
    cal_opt: torch.optim.Optimizer,
    class_weights: torch.Tensor,
    device: torch.device,
    precision: str,
    steps: int = 16,
    mod_drop: float = 0.0,
    bias_reg: float = 25.0,
    gate_reg: float = 0.5,
    wsum_reg: float = 0.0,
    weight_l2_reg: float = 0.02,
    unimodal_nll_reg: float = 0.5,
    label_smoothing: float = 0.0,
) -> dict[str, Any]:
    """Update ONLY `model.fusion.calibrator` on strictly speaker-disjoint unseen holdout batches."""
    was_training = model.training
    model.eval()
    la_list, lv_list, y_list = [], [], []
    with torch.no_grad():
        for raw in cal_loader:
            b = to_device(raw, device)
            with autocast_context(device, precision):
                out_a = model.audio_branch({"audio": b["audio"], "audio_mask": b["audio_mask"]})
                out_v = model.visual_branch({"frames": b["frames"], "frame_mask": b["frame_mask"], "frame_times_s": b["frame_times_s"]})
            la_list.append(out_a["logits"].float())
            lv_list.append(out_v["logits"].float())
            y_list.append(b["labels"])
    la_all = torch.cat(la_list, dim=0)
    lv_all = torch.cat(lv_list, dim=0)
    y_all = torch.cat(y_list, dim=0)

    cal = model.fusion.calibrator
    for p in cal.parameters():
        p.requires_grad_(True)
    cal.train()
    bsz = la_all.shape[0]
    for _ in range(steps):
        pa, pv = sample_modality_presence(bsz, mod_drop, device) if mod_drop > 0.0 else (None, None)
        cal_opt.zero_grad(set_to_none=True)
        cout = cal(la_all, lv_all, present_a=pa, present_v=pv)
        loss = _calibration_reg_loss(
            cout["logits"],
            la_all,
            lv_all,
            y_all,
            cal,
            class_weights=class_weights,
            bias_reg=bias_reg,
            gate_reg=gate_reg,
            wsum_reg=wsum_reg,
            weight_l2_reg=weight_l2_reg,
            unimodal_nll_reg=unimodal_nll_reg,
            label_smoothing=label_smoothing,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(cal.parameters()), 1.0)
        cal_opt.step()
    cal_opt.zero_grad(set_to_none=True)

    summary = cal.calibration_summary()
    if was_training:
        model.train()
    return summary


def _train_joint_epoch(
    model: JointCrossModalPoeNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    sched: Any,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    cfg: dict[str, Any],
    log_every: int = 20,
    cal_holdout: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    if cal_holdout is not None:
        for p in model.fusion.calibrator.parameters():
            p.requires_grad_(False)
    visual_damping_params = model.visual_damping_parameters()

    total_loss, seen, pending, steps, skipped = 0.0, 0, 0, 0, 0
    labels_all, preds_all = [], []
    num_classes = None
    win_pa_sum, win_pv_sum = 0.0, 0.0
    coef_v_history: list[float] = []

    accum = int(cfg["accumulation_steps"])
    precision = cfg["precision"]
    ls = float(cfg["label_smoothing"])
    lambda_a = float(cfg["lambda_a"])
    lambda_v = float(cfg["lambda_v"])
    mod_drop = float(cfg["mod_drop_prob"])
    ogm_alpha = float(cfg["ogm_alpha"])
    ogm_min_coef = float(cfg["ogm_min_coef_v"])
    half_batch = max(1, len(loader) // 2)
    cal_half_done = False

    for idx, raw in enumerate(loader):
        batch = to_device(raw, device)
        bsz = len(raw["ids"])
        pa, pv = sample_modality_presence(bsz, mod_drop, device)

        with autocast_context(device, precision):
            out = model(batch, present_a=pa, present_v=pv)
            lj = out["logits"].float()
            la = out["logits_a"].float()
            lv = out["logits_v"].float()
            y = batch["labels"]
            loss_j = F.cross_entropy(lj, y, label_smoothing=ls, reduction="sum")
            loss_a = F.cross_entropy(la, y, label_smoothing=ls, reduction="sum")
            loss_v = F.cross_entropy(lv, y, label_smoothing=ls, reduction="sum")
            loss = loss_j + lambda_a * loss_a + lambda_v * loss_v

        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss in JointCrossModalPoeNet")

        num_classes = lj.shape[-1]
        labels_all.extend(y.detach().cpu().tolist())
        preds_all.extend(lj.detach().argmax(dim=-1).cpu().tolist())

        _, pv_prob, pa_prob = compute_ogm_visual_coef(la, lv, y, ogm_alpha=ogm_alpha, min_coef_v=ogm_min_coef)
        win_pa_sum += pa_prob * bsz
        win_pv_sum += pv_prob * bsz

        scaler.scale(loss).backward()
        pending += bsz
        seen += bsz
        total_loss += loss.detach().item()

        if (idx + 1) % accum == 0 or (idx + 1) == len(loader):
            scaler.unscale_(optimizer)
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.div_(pending)
            mean_pa = win_pa_sum / max(1, pending)
            mean_pv = win_pv_sum / max(1, pending)
            if ogm_alpha > 0.0 and mean_pv > mean_pa and mean_pa > 1e-6:
                coef_v = max(ogm_min_coef, 1.0 - math.tanh(ogm_alpha * (mean_pv / mean_pa - 1.0)))
            else:
                coef_v = 1.0
            coef_v_history.append(coef_v)
            apply_visual_grad_modulation(visual_damping_params, coef_v)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(cfg["gradient_clip"]),
                error_if_nonfinite=not scaler.is_enabled(),
            )
            prev_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= prev_scale:
                sched.step()
                steps += 1
            else:
                skipped += 1
            optimizer.zero_grad(set_to_none=True)
            pending, win_pa_sum, win_pv_sum = 0, 0.0, 0.0

        if (idx + 1) % log_every == 0 or (idx + 1) == len(loader):
            print(
                json.dumps(
                    {
                        "event": "train_progress",
                        "batch": idx + 1,
                        "batches": len(loader),
                        "samples": seen,
                        "running_loss": total_loss / max(1, seen),
                        "optimizer_steps": steps,
                        "amp_skipped_steps": skipped,
                        "ogm_coef_v_last": coef_v_history[-1] if coef_v_history else 1.0,
                    }
                ),
                flush=True,
            )

        if cal_holdout is not None and pending == 0:
            do_mid = bool(cal_holdout.get("mid_epoch", False)) and (idx + 1) >= half_batch and not cal_half_done
            do_end = (idx + 1) == len(loader)
            if do_mid or do_end:
                if do_mid:
                    cal_half_done = True
                _calibrate_on_holdout(
                    model,
                    cal_holdout["loader"],
                    cal_holdout["optimizer"],
                    cal_holdout["class_weights"],
                    device,
                    precision,
                    steps=int(cal_holdout.get("steps", 10)),
                    mod_drop=float(cal_holdout.get("mod_drop", 0.0)),
                    bias_reg=float(cal_holdout.get("bias_reg", 25.0)),
                    gate_reg=float(cal_holdout.get("gate_reg", 0.5)),
                    wsum_reg=float(cal_holdout.get("wsum_reg", 0.5)),
                    weight_l2_reg=float(cal_holdout.get("weight_l2_reg", 0.02)),
                    unimodal_nll_reg=float(cal_holdout.get("unimodal_nll_reg", 0.5)),
                    label_smoothing=float(cal_holdout.get("label_smoothing", 0.0)),
                )
                for p in model.fusion.calibrator.parameters():
                    p.requires_grad_(False)

    if cal_holdout is not None:
        for p in model.fusion.calibrator.parameters():
            p.requires_grad_(True)

    metrics = classification_metrics(labels_all, preds_all, num_classes)
    metrics.update(
        loss=total_loss / seen,
        samples=seen,
        optimizer_steps=steps,
        amp_skipped_steps=skipped,
        ogm_coef_v_mean=float(sum(coef_v_history) / max(1, len(coef_v_history))),
    )
    return metrics


def fit_joint_fold(
    config: dict[str, Any],
    manifest_path: str | Path,
    split_path: str | Path,
    fold: int,
    output_dir: str | Path,
    device: str = "cpu",
    audio_val_csv: str | Path | None = None,
    visual_val_csv: str | Path | None = None,
    init_audio_ckpt: str | Path | None = None,
    init_visual_ckpt: str | Path | None = None,
    model_factory: Callable[[dict[str, Any], int], JointCrossModalPoeNet] | None = None,
    overwrite: bool = False,
    cal_holdout_folds: int = 0,
    phase1_epochs: int = 0,
    cal_start_epoch: int = 1,
    cal_gate_bias_reg: float = 0.25,
    cal_gate_reg: float = 0.5,
    cal_wsum_reg: float = 0.5,
    cal_weight_l2_reg: float = 0.02,
    cal_unimodal_nll_reg: float = 0.5,
    cal_label_smoothing: float = 0.0,
    cal_mod_drop: float = 0.0,
    cal_steps: int = 10,
    init_calibrator_state: dict[str, torch.Tensor] | None = None,
    lock_calibrator: bool = False,
) -> dict[str, Any]:
    """Train Mechanism B (`JointCrossModalPoeNet`) strictly on train/val without touching test."""
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f"Output directory must be new/empty: {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", config)

    dev = torch.device(device)
    seed = int(config["seed"])
    seed_everything(seed)

    by_id, split, parts = load_protocol(manifest_path, split_path, fold)
    classes = split["classes"]
    train_records = [by_id[x] for x in parts["train"]]
    val_records = [by_id[x] for x in parts["val"]]
    check_prepared(train_records + val_records)

    tr = config["training"]
    if dev.type != "cuda" and tr["precision"] != "fp32":
        tr["precision"] = "fp32"

    cal_records: list[dict[str, Any]] = []
    if int(cal_holdout_folds) >= 2:
        hold_splits = make_inner_oof_folds(train_records, num_inner_folds=int(cal_holdout_folds), seed=seed)
        fit_records = [by_id[x] for x in hold_splits[0]["train"]]
        cal_records = [by_id[x] for x in hold_splits[0]["val"]]
    else:
        fit_records = train_records

    train_loader = _make_paired_loader(
        fit_records,
        training=True,
        batch_size=int(tr["batch_size"]),
        seed=seed,
        num_workers=int(tr.get("num_workers", 0)),
        prefetch_factor=int(tr.get("prefetch_factor", 2)),
        max_audio_seconds=tr.get("max_audio_seconds"),
        aug_config=tr.get("augmentation"),
    )
    full_train_loader = (
        _make_paired_loader(
            train_records,
            training=True,
            batch_size=int(tr["batch_size"]),
            seed=seed + 999,
            num_workers=int(tr.get("num_workers", 0)),
            prefetch_factor=int(tr.get("prefetch_factor", 2)),
            max_audio_seconds=tr.get("max_audio_seconds"),
            aug_config=tr.get("augmentation"),
        )
        if cal_records and int(phase1_epochs) > 0
        else train_loader
    )
    cal_loader = (
        _make_paired_loader(
            cal_records,
            training=False,
            batch_size=int(tr.get("eval_batch_size", tr["batch_size"] * 2)),
            seed=seed,
            num_workers=int(tr.get("num_workers", 0)),
            prefetch_factor=int(tr.get("prefetch_factor", 2)),
            max_audio_seconds=tr.get("max_audio_seconds"),
        )
        if cal_records
        else None
    )
    val_loader = _make_paired_loader(
        val_records,
        training=False,
        batch_size=int(tr.get("eval_batch_size", tr["batch_size"] * 2)),
        seed=seed,
        num_workers=int(tr.get("num_workers", 0)),
        prefetch_factor=int(tr.get("prefetch_factor", 2)),
        max_audio_seconds=tr.get("max_audio_seconds"),
    )

    if model_factory is None:
        m = config["fusion"]
        model = JointCrossModalPoeNet(
            audio_cfg=config["audio_model"],
            visual_cfg=config["visual_model"],
            num_classes=len(classes),
            fusion_dim=int(m["dim"]),
            fusion_heads=int(m["heads"]),
            fusion_layers=int(m["layers"]),
            fusion_dropout=float(m["dropout"]),
            cm_max_delta=float(m["cm_max_delta"]),
            use_sample_gate=bool(m["use_sample_gate"]),
            class_specific_weights=bool(m.get("class_specific_weights", True)),
        )
    else:
        model = model_factory(config, len(classes))

    if init_audio_ckpt or init_visual_ckpt:
        model.load_unimodal_warmstart(init_audio_ckpt, init_visual_ckpt)
    if init_calibrator_state is not None:
        model.fusion.calibrator.load_state_dict(init_calibrator_state, strict=True)
    _enable_grad_ckpt_if_requested(model, bool(tr.get("grad_checkpointing", False)))
    model.to(dev)

    metadata = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "fold": fold,
        "classes": classes,
        "manifest_sha256": sha256(manifest_path),
        "split_sha256": sha256(split_path),
        "train_samples": len(train_records),
        "val_samples": len(val_records),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in model.parameters()),
        "environment": environment(),
        "initial_calibration": model.fusion.calibrator.calibration_summary(),
    }
    write_json(out / "metadata.json", metadata)

    val_refs = compute_stage1_references(
        Path(audio_val_csv) if audio_val_csv else None,
        Path(visual_val_csv) if visual_val_csv else None,
        val_records,
        classes,
    )
    if val_refs is not None:
        write_json(out / "val_references.json", val_refs)

    groups = model.optimizer_groups(
        backbone_a_lr=float(tr["backbone_a_lr"]),
        backbone_v_lr=float(tr["backbone_v_lr"]),
        head_lr=float(tr["head_lr"]),
        cal_lr=float(tr["cal_lr"]),
        layer_mix_lr=float(tr["layer_mix_lr"]),
        weight_decay=float(tr["weight_decay"]),
    )
    cal_holdout_ctx = None
    if lock_calibrator:
        groups = [g for g in groups if g.get("group_name") != "calibration_no_decay"]
        for p in model.fusion.calibrator.parameters():
            p.requires_grad_(False)
    elif cal_loader is not None:
        groups = [g for g in groups if g.get("group_name") != "calibration_no_decay"]
        cal_params = [p for p in model.fusion.calibrator.parameters() if p.requires_grad]
        cal_opt = torch.optim.AdamW([{"params": cal_params, "lr": float(tr["cal_lr"]), "weight_decay": 0.0}])
        cal_cw = _compute_class_balance_weights([int(r["label"]) for r in cal_records], len(classes), dev)
        cal_holdout_ctx = {
            "loader": cal_loader,
            "optimizer": cal_opt,
            "class_weights": cal_cw,
            "steps": int(cal_steps),
            "bias_reg": float(cal_gate_bias_reg),
            "gate_reg": float(cal_gate_reg),
            "wsum_reg": float(cal_wsum_reg),
            "weight_l2_reg": float(cal_weight_l2_reg),
            "unimodal_nll_reg": float(cal_unimodal_nll_reg),
            "label_smoothing": float(cal_label_smoothing),
            "mod_drop": float(cal_mod_drop),
            "mid_epoch": False,
        }
    optimizer = torch.optim.AdamW(groups)
    accum = int(tr["accumulation_steps"])
    total_epochs = int(tr["epochs"])
    use_phase2 = cal_holdout_ctx is not None and int(phase1_epochs) > 0 and int(phase1_epochs) < total_epochs
    p1_epochs = int(phase1_epochs) if use_phase2 else total_epochs
    p2_epochs = (total_epochs - p1_epochs) if use_phase2 else 0
    total_steps = p1_epochs * math.ceil(len(train_loader) / accum) + p2_epochs * math.ceil(len(full_train_loader) / accum)
    sched = schedule(optimizer, total_steps, float(tr["warmup_fraction"]))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda" and tr["precision"] == "fp16")

    best, stale, best_epoch = -math.inf, 0, -1
    history, best_val_metrics, best_val_rows, best_cal = [], None, None, None
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    for epoch in range(1, total_epochs + 1):
        in_phase2 = use_phase2 and epoch > p1_epochs
        if (not use_phase2 or epoch > p1_epochs + 2) and stale >= int(tr["patience"]):
            break
        t0 = time.perf_counter()
        cal_frozen_epoch = lock_calibrator or in_phase2 or (cal_holdout_ctx is not None and epoch < int(cal_start_epoch))
        if cal_frozen_epoch:
            for p in model.fusion.calibrator.parameters():
                p.requires_grad_(False)
        active_loader = full_train_loader if in_phase2 else train_loader
        active_cal_ctx = None if (in_phase2 or epoch < int(cal_start_epoch)) else cal_holdout_ctx
        tm = _train_joint_epoch(
            model,
            active_loader,
            optimizer,
            sched,
            scaler,
            dev,
            tr,
            int(tr.get("log_every", 25)),
            cal_holdout=active_cal_ctx,
        )
        if cal_frozen_epoch and not lock_calibrator:
            for p in model.fusion.calibrator.parameters():
                p.requires_grad_(True)
        vm, vr = evaluate_joint_components(model, val_loader, dev, len(classes), tr["precision"])
        cal = model.fusion.calibrator.calibration_summary()
        improved = vm["uar"] > best
        row = {
            "epoch": epoch,
            "train": tm,
            "val": vm,
            "calibration": cal,
            "seconds": time.perf_counter() - t0,
            "selected": improved,
        }
        history.append(row)
        with (out / "epochs.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        print(
            json.dumps(
                {
                    "event": "epoch_complete",
                    "epoch": epoch,
                    "train_uar": round(tm["uar"], 4),
                    "val_joint_uar": round(vm["uar"], 4),
                    "val_cal_anchor_uar": round(vm["components"]["Joint_Cal_Anchor"]["uar"], 4),
                    "val_aux_poe50_uar": round(vm["components"]["Joint_Aux_PoE_050_050"]["uar"], 4),
                    "val_aux_poe60_uar": round(vm["components"]["Joint_Aux_PoE_060_040"]["uar"], 4),
                    "val_audio_aux_uar": round(vm["components"]["Joint_Audio_Aux"]["uar"], 4),
                    "val_visual_aux_uar": round(vm["components"]["Joint_Visual_Aux"]["uar"], 4),
                    "wa_share_mean": round(cal["wa_share_mean"], 4),
                    "T_a": round(cal["T_a"], 4),
                    "T_v": round(cal["T_v"], 4),
                    "Tv_over_Ta": round(cal["Tv_over_Ta"], 4),
                    "selected": improved,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if improved:
            best, stale, best_epoch = vm["uar"], 0, epoch
            best_val_metrics, best_val_rows, best_cal = vm, vr, cal
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "metadata": metadata,
                    "epoch": best_epoch,
                    "val_metrics": vm,
                    "calibration": cal,
                },
                out / "best.pt",
            )
        else:
            stale += 1

    summary = {
        "fold": fold,
        "best_epoch": best_epoch,
        "best_validation_uar": best,
        "epochs_completed": len(history),
        "test_evaluated": False,
        "cal_holdout_folds": int(cal_holdout_folds),
        "fit_train_samples": len(fit_records),
        "cal_train_samples": len(cal_records),
        "checkpoint_sha256": sha256(out / "best.pt"),
        "best_val_components": best_val_metrics["components"],
        "best_calibration": best_cal,
        "val_references": val_refs,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else None,
    }
    if val_refs is not None:
        summary["delta_vs_PoE_fixed_060_040_pp"] = round((best - val_refs["PoE_fixed_060_040"]["uar"]) * 100, 3)
        summary["delta_vs_Linear_060_040_pp"] = round((best - val_refs["Linear_060_040"]["uar"]) * 100, 3)

    write_json(out / "fit_summary.json", summary)
    _write_epoch_reports(out, history, summary)
    _plot_joint_curves(out, history, best_epoch)

    val_dir = out / "best_validation"
    write_classification_report(val_dir, best_val_metrics, classes, f"JointCrossModalPoeNet Val Fold {fold} (ep {best_epoch})")
    write_json(
        val_dir / "metrics.json",
        {"fold": fold, "epoch": best_epoch, "classes": classes, "metrics": best_val_metrics, "calibration": best_cal},
    )
    write_predictions(val_dir / "predictions.csv", best_val_rows, classes)
    return summary


def eval_joint_test_once(
    checkpoint_path: str | Path,
    manifest_path: str | Path,
    split_path: str | Path,
    output_dir: str | Path,
    device: str = "cpu",
    audio_test_csv: str | Path | None = None,
    visual_test_csv: str | Path | None = None,
    model_factory: Callable[[dict[str, Any], int], JointCrossModalPoeNet] | None = None,
) -> dict[str, Any]:
    """Evaluate a locked JointCrossModalPoeNet checkpoint strictly once on outer test fold."""
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Test output directory already exists: {out}")
    out.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    meta = ckpt["metadata"]
    cfg = meta["config"]
    fold = int(meta["fold"])
    by_id, split, parts = load_protocol(manifest_path, split_path, fold)
    if meta["manifest_sha256"] != sha256(manifest_path) or meta["split_sha256"] != sha256(split_path):
        raise ValueError("Manifest/split mismatch for checkpoint test evaluation")

    classes = split["classes"]
    test_records = [by_id[x] for x in parts["test"]]
    check_prepared(test_records)

    dev = torch.device(device)
    seed_everything(int(cfg["seed"]))
    tr = cfg["training"]
    precision = "fp32" if dev.type != "cuda" else tr["precision"]
    loader = _make_paired_loader(
        test_records,
        training=False,
        batch_size=int(tr.get("eval_batch_size", tr["batch_size"] * 2)),
        seed=int(cfg["seed"]),
        num_workers=int(tr.get("num_workers", 0)),
        max_audio_seconds=tr.get("max_audio_seconds"),
    )

    if model_factory is None:
        m = cfg["fusion"]
        model = JointCrossModalPoeNet(
            audio_cfg=cfg["audio_model"],
            visual_cfg=cfg["visual_model"],
            num_classes=len(classes),
            fusion_dim=int(m["dim"]),
            fusion_heads=int(m["heads"]),
            fusion_layers=int(m["layers"]),
            fusion_dropout=float(m["dropout"]),
            cm_max_delta=float(m["cm_max_delta"]),
            use_sample_gate=bool(m["use_sample_gate"]),
            class_specific_weights=bool(m.get("class_specific_weights", True)),
        )
    else:
        model = model_factory(cfg, len(classes))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(dev)

    metrics, rows = evaluate_joint_components(model, loader, dev, len(classes), precision)
    test_refs = compute_stage1_references(
        Path(audio_test_csv) if audio_test_csv else None,
        Path(visual_test_csv) if visual_test_csv else None,
        test_records,
        classes,
    )
    result = {
        "fold": fold,
        "selected_epoch": ckpt["epoch"],
        "checkpoint_sha256": sha256(checkpoint_path),
        "classes": classes,
        "metrics": metrics,
        "calibration": ckpt.get("calibration"),
        "test_references": test_refs,
    }
    if test_refs is not None:
        result["delta_vs_PoE_fixed_060_040_pp"] = round((metrics["uar"] - test_refs["PoE_fixed_060_040"]["uar"]) * 100, 3)
        result["delta_vs_Linear_060_040_pp"] = round((metrics["uar"] - test_refs["Linear_060_040"]["uar"]) * 100, 3)
    write_json(out / "metrics.json", result)
    write_predictions(out / "predictions.csv", rows, classes)
    write_classification_report(out, metrics, classes, f"JointCrossModalPoeNet Test Fold {fold} (ep {ckpt['epoch']})")
    return result


# ---------------------------------------------------------------------------
# Mechanism A: Inner-4-Fold Speaker-OOF Unbiased Sequence + Logit Extraction & Fusion
# ---------------------------------------------------------------------------


@torch.no_grad()
def _extract_branch_oof_outputs(
    model: torch.nn.Module,
    records: list[dict[str, Any]],
    branch: str,
    device: torch.device,
    batch_size: int,
    precision: str,
    seed: int,
) -> dict[str, Any]:
    ds = EmotionDataset(records, modality=branch, training=False)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_batch, generator=gen)
    model.eval()
    outputs: dict[str, Any] = {}
    for raw in loader:
        batch = to_device(raw, device)
        with autocast_context(device, precision):
            out = model(batch)
            if branch == "visual" and hasattr(model, "encode_frames"):
                seq_raw = model.encode_frames(batch)
            else:
                seq_raw = out["sequence"]
        seq = seq_raw.float().cpu()
        mask = out["mask"].cpu()
        logits = out["logits"].float().cpu()
        times = raw["frame_times_s"] if branch == "visual" else None
        for idx, sid in enumerate(raw["ids"]):
            valid_len = int(mask[idx].sum().item())
            item = {
                "logits": logits[idx].half(),
                "seq": seq[idx, :valid_len].half(),
            }
            if times is not None:
                item["times"] = times[idx, :valid_len].float()
            outputs[sid] = item
    return outputs


def _fit_inner_branch_simple(
    branch_cfg: dict[str, Any],
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    classes: list[str],
    training_cfg: dict[str, Any],
    device: torch.device,
    seed: int,
    branch_factory: Callable[[dict[str, Any], int], torch.nn.Module] | None = None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    seed_everything(seed)
    branch = branch_cfg["branch"]
    train_ds = EmotionDataset(train_records, modality=branch, training=True)
    val_ds = EmotionDataset(val_records, modality=branch, training=False)
    gen = torch.Generator().manual_seed(seed)
    nw = int(training_cfg.get("num_workers", 0))
    dl_extra: dict[str, Any] = {
        "num_workers": nw,
        "pin_memory": device.type == "cuda",
    }
    if nw > 0:
        dl_extra.update({"worker_init_fn": seed_worker, "persistent_workers": True, "prefetch_factor": 2})
    train_loader = DataLoader(train_ds, batch_size=training_cfg["batch_size"], shuffle=True, collate_fn=collate_batch, generator=gen, **dl_extra)
    val_loader = DataLoader(val_ds, batch_size=training_cfg["batch_size"] * 2, shuffle=False, collate_fn=collate_batch, generator=gen, **dl_extra)

    model = build_model(branch_cfg, len(classes)) if branch_factory is None else branch_factory(branch_cfg, len(classes))
    model.to(device)
    groups = model.optimizer_groups(
        backbone_lr=training_cfg["backbone_lr"],
        head_lr=training_cfg["head_lr"],
        layer_mix_lr=training_cfg["layer_mix_lr"],
        weight_decay=training_cfg["weight_decay"],
    )
    opt = torch.optim.AdamW(groups)
    total_steps = math.ceil(len(train_loader) / training_cfg["accumulation_steps"]) * training_cfg["epochs"]
    sched = schedule(opt, total_steps, training_cfg["warmup_fraction"])
    precision = "fp32" if device.type != "cuda" else training_cfg["precision"]
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and precision == "fp16")

    best_uar, stale, best_state = -math.inf, 0, None
    accum = int(training_cfg["accumulation_steps"])
    for ep in range(1, training_cfg["epochs"] + 1):
        if stale >= training_cfg["patience"]:
            break
        ep_t0 = time.perf_counter()
        model.train()
        opt.zero_grad(set_to_none=True)
        pending = 0
        for idx, raw in enumerate(train_loader):
            batch = to_device(raw, device)
            with autocast_context(device, precision):
                logits = model(batch)["logits"]
                loss = F.cross_entropy(logits.float(), batch["labels"], label_smoothing=training_cfg["label_smoothing"], reduction="sum")
            scaler.scale(loss).backward()
            pending += len(raw["ids"])
            if (idx + 1) % accum == 0 or (idx + 1) == len(train_loader):
                scaler.unscale_(opt)
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.div_(pending)
                torch.nn.utils.clip_grad_norm_(model.parameters(), training_cfg["gradient_clip"], error_if_nonfinite=not scaler.is_enabled())
                prev = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= prev:
                    sched.step()
                opt.zero_grad(set_to_none=True)
                pending = 0
        vm, _ = evaluate_model(model, val_loader, device, len(classes), precision)
        improved = vm["uar"] > best_uar
        print(
            json.dumps(
                {
                    "event": "inner_epoch",
                    "branch": branch,
                    "epoch": ep,
                    "val_uar": round(float(vm["uar"]), 4),
                    "seconds": round(time.perf_counter() - ep_t0, 2),
                    "improved": improved,
                }
            ),
            flush=True,
        )
        if improved:
            best_uar = vm["uar"]
            stale = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        else:
            stale += 1

    model.load_state_dict(best_state, strict=True)
    oof_out = _extract_branch_oof_outputs(model, val_records, branch, device, training_cfg["batch_size"] * 2, precision, seed)
    return model, {"best_val_uar": best_uar, "outputs": oof_out}


def _collate_oof_seq_items(items: list[dict[str, Any]]) -> dict[str, Any]:
    bsz = len(items)
    max_a = max(x["seq_a"].shape[0] for x in items)
    max_v = max(x["seq_v"].shape[0] for x in items)
    da = items[0]["seq_a"].shape[1]
    dv = items[0]["seq_v"].shape[1]
    seq_a = torch.zeros(bsz, max_a, da, dtype=torch.float32)
    mask_a = torch.zeros(bsz, max_a, dtype=torch.bool)
    times_a = torch.zeros(bsz, max_a, dtype=torch.float32)
    seq_v = torch.zeros(bsz, max_v, dv, dtype=torch.float32)
    mask_v = torch.zeros(bsz, max_v, dtype=torch.bool)
    times_v = torch.zeros(bsz, max_v, dtype=torch.float32)
    logits_a = torch.stack([x["logits_a"].float() for x in items])
    logits_v = torch.stack([x["logits_v"].float() for x in items])
    for i, x in enumerate(items):
        ta, tv = x["seq_a"].shape[0], x["seq_v"].shape[0]
        seq_a[i, :ta] = x["seq_a"].float()
        mask_a[i, :ta] = True
        times_a[i, :ta] = (torch.arange(ta, dtype=torch.float32) + 0.5) * 0.02
        seq_v[i, :tv] = x["seq_v"].float()
        mask_v[i, :tv] = True
        times_v[i, :tv] = x["times_v"].float()
    return {
        "ids": [x["sample_id"] for x in items],
        "labels": torch.tensor([x["label"] for x in items], dtype=torch.long),
        "seq_a": seq_a,
        "mask_a": mask_a,
        "times_a": times_a,
        "logits_a": logits_a,
        "seq_v": seq_v,
        "mask_v": mask_v,
        "times_v": times_v,
        "logits_v": logits_v,
    }


def _train_oof_fusion_stage(
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    classes: list[str],
    device: torch.device,
    out_dir: Path,
    seed: int = 2026,
    cal_only: bool = False,
    epochs: int = 40,
    patience: int = 10,
    batch_size: int = 64,
    head_lr: float = 3e-4,
    cal_lr: float = 8e-3,
    mod_drop_prob: float = 0.15,
    use_class_weights: bool = True,
    gate_bias_reg: float = 2e-2,
    logit_only: bool = False,
    fusion_dim: int = 64,
    fusion_layers: int = 1,
    dropout: float = 0.45,
    cm_max_delta: float = 0.6,
    weight_decay: float = 2e-2,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    gen = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(train_items, batch_size=batch_size, shuffle=True, collate_fn=_collate_oof_seq_items, generator=gen)
    va_loader = DataLoader(val_items, batch_size=batch_size, shuffle=False, collate_fn=_collate_oof_seq_items, generator=gen)

    da = train_items[0]["seq_a"].shape[1]
    dv = train_items[0]["seq_v"].shape[1]
    if logit_only:
        model = LogitInteractionPoeNet(
            num_classes=len(classes),
            hidden_dim=int(fusion_dim),
            dropout=float(dropout),
            cm_max_delta=float(cm_max_delta),
            use_sample_gate=True,
        ).to(device)
    else:
        model = FrameAudioCrossPoeNet(
            audio_dim=da,
            visual_dim=dv,
            num_classes=len(classes),
            fusion_dim=int(fusion_dim),
            fusion_heads=4,
            fusion_layers=1 if cal_only else int(fusion_layers),
            dropout=float(dropout),
            cm_max_delta=0.0 if cal_only else float(cm_max_delta),
            use_sample_gate=True,
        ).to(device)
    if cal_only and not logit_only:
        for p in model.fusion.parameters():
            p.requires_grad_(False)
        for p in model.fusion.calibrator.parameters():
            p.requires_grad_(True)

    cw = (
        _compute_class_balance_weights([int(x["label"]) for x in train_items], len(classes), device)
        if use_class_weights
        else None
    )
    opt = torch.optim.AdamW(model.optimizer_groups(head_lr=head_lr, cal_lr=cal_lr, weight_decay=weight_decay))
    sched = schedule(opt, len(tr_loader) * epochs, 0.1)

    best, stale, best_epoch = -math.inf, 0, -1
    best_vm, best_rows, best_cal = None, None, None
    history = []
    cal = model.fusion.calibrator
    for ep in range(1, epochs + 1):
        if stale >= patience:
            break
        model.train()
        loss_sum, seen = 0.0, 0
        for raw in tr_loader:
            b = to_device(raw, device)
            pa, pv = sample_modality_presence(len(raw["ids"]), mod_drop_prob, device)
            opt.zero_grad(set_to_none=True)
            out = model(b, present_a=pa, present_v=pv)
            loss = F.cross_entropy(out["logits"].float(), b["labels"], weight=cw, label_smoothing=0.05)
            if gate_bias_reg > 0.0:
                reg = cal.class_bias.square().mean()
                if cal.gate_proj is not None:
                    reg = reg + cal.gate_proj.weight.square().mean()
                loss = loss + gate_bias_reg * reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(raw["ids"])
            seen += len(raw["ids"])

        vm, rows = evaluate_joint_components(model, va_loader, device, len(classes), "fp32")
        cal_sum = model.fusion.calibrator.calibration_summary()
        improved = vm["uar"] > best
        history.append({"epoch": ep, "train_loss": loss_sum / seen, "val_uar": vm["uar"], "cal": cal_sum, "selected": improved})
        if improved:
            best, stale, best_epoch = vm["uar"], 0, ep
            best_vm, best_rows, best_cal = vm, rows, cal_sum
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "epoch": ep, "calibration": cal_sum}, out_dir / "best.pt")
        else:
            stale += 1

    write_json(out_dir / "fit_summary.json", {"best_epoch": best_epoch, "best_val_uar": best, "calibration": best_cal, "best_val_components": best_vm["components"], "history": history})
    write_classification_report(out_dir / "best_validation", best_vm, classes, f"OOF Stage2 Val (ep {best_epoch})")
    write_json(out_dir / "best_validation" / "metrics.json", {"epoch": best_epoch, "classes": classes, "metrics": best_vm, "calibration": best_cal})
    write_predictions(out_dir / "best_validation" / "predictions.csv", best_rows, classes)
    return {"best_epoch": best_epoch, "best_val_uar": best, "calibration": best_cal, "best_val_components": best_vm["components"]}


def run_inner_oof_fold(
    manifest_path: str | Path,
    split_path: str | Path,
    fold: int,
    output_dir: str | Path,
    device: str = "cpu",
    num_inner_folds: int = 4,
    audio_unfreeze: int = 8,
    visual_unfreeze: int = 2,
    epochs_inner: int = 12,
    patience_inner: int = 4,
    batch_size_inner: int = 8,
    accum_inner: int = 4,
    seed: int = 2026,
    outer_audio_ckpt: str | Path | None = None,
    outer_visual_ckpt: str | Path | None = None,
    branch_factory: Callable[[dict[str, Any], int], torch.nn.Module] | None = None,
    audio_backbone_lr: float = 1.5e-5,
    visual_backbone_lr: float = 5e-6,
    num_workers: int = 0,
    audio_val_csv: str | Path | None = None,
    visual_val_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Run Mechanism A: strictly speaker-disjoint inner-K-fold OOF extraction + unbiased Stage-2 fusion."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    by_id, split, parts = load_protocol(manifest_path, split_path, fold)
    classes = split["classes"]
    train_records = [by_id[x] for x in parts["train"]]
    val_records = [by_id[x] for x in parts["val"]]
    check_prepared(train_records + val_records)

    cache_pt = out / f"inner_{num_inner_folds}fold_oof_cache.pt"
    inner_splits = make_inner_oof_folds(train_records, num_inner_folds=num_inner_folds, seed=seed)
    write_json(out / "inner_oof_splits.json", inner_splits)

    audio_cfg = default_audio_cfg(unfreeze_last_n=audio_unfreeze, local_files_only=True)
    visual_cfg = default_visual_cfg(unfreeze_last_n=visual_unfreeze, local_files_only=True)
    a_train_cfg = {
        "batch_size": batch_size_inner,
        "accumulation_steps": accum_inner,
        "epochs": epochs_inner,
        "patience": patience_inner,
        "num_workers": num_workers,
        "backbone_lr": float(audio_backbone_lr),
        "head_lr": 1e-4,
        "layer_mix_lr": 1e-3,
        "weight_decay": 1e-3,
        "warmup_fraction": 0.1,
        "label_smoothing": 0.1,
        "gradient_clip": 1.0,
        "precision": "bf16" if dev.type == "cuda" else "fp32",
    }
    v_train_cfg = dict(a_train_cfg, backbone_lr=float(visual_backbone_lr))

    if cache_pt.is_file():
        payload = torch.load(cache_pt, map_location="cpu", weights_only=False)
        oof_train_items = payload["oof_train_items"]
        outer_val_items = payload["outer_val_items"]
        inner_stats = payload["inner_stats"]
    else:
        oof_audio: dict[str, Any] = {}
        oof_visual: dict[str, Any] = {}
        inner_stats = []
        precision = a_train_cfg["precision"]

        # Track ensemble of inner models on outer val only if outer ckpts aren't supplied.
        outer_val_logits_a = torch.zeros(len(val_records), len(classes))
        outer_val_logits_v = torch.zeros(len(val_records), len(classes))
        acc_seq_a: dict[str, torch.Tensor] = {}
        acc_seq_v: dict[str, torch.Tensor] = {}
        fallback_val_a: dict[str, Any] = {}
        fallback_val_v: dict[str, Any] = {}

        for sp in inner_splits:
            in_tr = [by_id[x] for x in sp["train"]]
            in_va = [by_id[x] for x in sp["val"]]
            k_idx = sp["inner_fold"]
            print(json.dumps({"event": "inner_oof_fold_start", "inner_fold": k_idx, "train_n": len(in_tr), "val_n": len(in_va)}), flush=True)
            m_a, res_a = _fit_inner_branch_simple(audio_cfg, in_tr, in_va, classes, a_train_cfg, dev, seed + k_idx, branch_factory)
            m_v, res_v = _fit_inner_branch_simple(visual_cfg, in_tr, in_va, classes, v_train_cfg, dev, seed + 100 + k_idx, branch_factory)
            oof_audio.update(res_a["outputs"])
            oof_visual.update(res_v["outputs"])
            inner_stats.append({"inner_fold": k_idx, "audio_val_uar": res_a["best_val_uar"], "visual_val_uar": res_v["best_val_uar"]})

            if outer_audio_ckpt is None or outer_visual_ckpt is None:
                val_a = _extract_branch_oof_outputs(m_a, val_records, "audio", dev, batch_size_inner * 2, precision, seed)
                val_v = _extract_branch_oof_outputs(m_v, val_records, "visual", dev, batch_size_inner * 2, precision, seed)
                for idx, vr in enumerate(val_records):
                    sid = vr["sample_id"]
                    outer_val_logits_a[idx] += val_a[sid]["logits"].float() / num_inner_folds
                    outer_val_logits_v[idx] += val_v[sid]["logits"].float() / num_inner_folds
                    if k_idx == 0:
                        acc_seq_a[sid] = val_a[sid]["seq"].float() / num_inner_folds
                        acc_seq_v[sid] = val_v[sid]["seq"].float() / num_inner_folds
                    else:
                        if acc_seq_a[sid].shape == val_a[sid]["seq"].shape:
                            acc_seq_a[sid] += val_a[sid]["seq"].float() / num_inner_folds
                        if acc_seq_v[sid].shape == val_v[sid]["seq"].shape:
                            acc_seq_v[sid] += val_v[sid]["seq"].float() / num_inner_folds
                if k_idx == 0:
                    fallback_val_a, fallback_val_v = val_a, val_v

        if outer_audio_ckpt is not None and outer_visual_ckpt is not None:
            m_outer_a = build_model(audio_cfg, len(classes)) if branch_factory is None else branch_factory(audio_cfg, len(classes))
            m_outer_a.load_state_dict(torch.load(outer_audio_ckpt, map_location="cpu", weights_only=True)["state_dict"], strict=True)
            m_outer_v = build_model(visual_cfg, len(classes)) if branch_factory is None else branch_factory(visual_cfg, len(classes))
            m_outer_v.load_state_dict(torch.load(outer_visual_ckpt, map_location="cpu", weights_only=True)["state_dict"], strict=True)
            m_outer_a.to(dev)
            m_outer_v.to(dev)
            val_a = _extract_branch_oof_outputs(m_outer_a, val_records, "audio", dev, batch_size_inner * 2, precision, seed)
            val_v = _extract_branch_oof_outputs(m_outer_v, val_records, "visual", dev, batch_size_inner * 2, precision, seed)
        else:
            val_a = {
                vr["sample_id"]: {"logits": outer_val_logits_a[idx], "seq": acc_seq_a.get(vr["sample_id"], fallback_val_a[vr["sample_id"]]["seq"].float()).half()}
                for idx, vr in enumerate(val_records)
            }
            val_v = {
                vr["sample_id"]: {"logits": outer_val_logits_v[idx], "seq": acc_seq_v.get(vr["sample_id"], fallback_val_v[vr["sample_id"]]["seq"].float()).half(), "times": fallback_val_v[vr["sample_id"]]["times"]}
                for idx, vr in enumerate(val_records)
            }

        oof_train_items = [
            {
                "sample_id": r["sample_id"],
                "label": int(r["label"]),
                "logits_a": oof_audio[r["sample_id"]]["logits"],
                "seq_a": oof_audio[r["sample_id"]]["seq"],
                "logits_v": oof_visual[r["sample_id"]]["logits"],
                "seq_v": oof_visual[r["sample_id"]]["seq"],
                "times_v": oof_visual[r["sample_id"]]["times"],
            }
            for r in train_records
        ]
        outer_val_items = [
            {
                "sample_id": r["sample_id"],
                "label": int(r["label"]),
                "logits_a": val_a[r["sample_id"]]["logits"],
                "seq_a": val_a[r["sample_id"]]["seq"],
                "logits_v": val_v[r["sample_id"]]["logits"],
                "seq_v": val_v[r["sample_id"]]["seq"],
                "times_v": val_v[r["sample_id"]]["times"],
            }
            for r in val_records
        ]
        torch.save({"oof_train_items": oof_train_items, "outer_val_items": outer_val_items, "inner_stats": inner_stats}, cache_pt)

    y_val = np.asarray([x["label"] for x in outer_val_items], dtype=np.int64)
    la_val = torch.stack([x["logits_a"].float() for x in outer_val_items])
    lv_val = torch.stack([x["logits_v"].float() for x in outer_val_items])
    pa_val = F.softmax(la_val, dim=-1).numpy()
    pv_val = F.softmax(lv_val, dim=-1).numpy()

    refs = {
        "OOF_Base_Audio_Val": classification_metrics(y_val, pa_val.argmax(axis=1), len(classes)),
        "OOF_Base_Visual_Val": classification_metrics(y_val, pv_val.argmax(axis=1), len(classes)),
        "OOF_Linear_060_040_Val": classification_metrics(y_val, (0.6 * pa_val + 0.4 * pv_val).argmax(axis=1), len(classes)),
        "OOF_PoE_Fixed_050_050_Val": classification_metrics(y_val, (0.5 * np.log(np.clip(pa_val, 1e-12, 1)) + 0.5 * np.log(np.clip(pv_val, 1e-12, 1))).argmax(axis=1), len(classes)),
        "OOF_PoE_Fixed_060_040_Val": classification_metrics(y_val, (0.6 * np.log(np.clip(pa_val, 1e-12, 1)) + 0.4 * np.log(np.clip(pv_val, 1e-12, 1))).argmax(axis=1), len(classes)),
        "OOF_PoE_Fixed_070_030_Val": classification_metrics(y_val, (0.7 * np.log(np.clip(pa_val, 1e-12, 1)) + 0.3 * np.log(np.clip(pv_val, 1e-12, 1))).argmax(axis=1), len(classes)),
    }
    stage1_refs = compute_stage1_references(
        Path(audio_val_csv) if audio_val_csv else None,
        Path(visual_val_csv) if visual_val_csv else None,
        val_records,
        classes,
    )

    a1_res = _train_oof_fusion_stage(oof_train_items, outer_val_items, classes, dev, out / "A1_oof_cal_poe", seed=seed, cal_only=True, epochs=60, patience=15)
    a2_res = _train_oof_fusion_stage(oof_train_items, outer_val_items, classes, dev, out / "A2_oof_cross_attn_poe", seed=seed, cal_only=False, epochs=35, patience=10, batch_size=32, head_lr=2e-4)

    summary = {
        "fold": fold,
        "num_inner_folds": num_inner_folds,
        "inner_stats": inner_stats,
        "val_references": {k: {"uar": v["uar"], "wa": v["wa"], "macro_f1": v["macro_f1"]} for k, v in refs.items()},
        "stage1_references": {k: {"uar": v["uar"], "wa": v["wa"], "macro_f1": v["macro_f1"]} for k, v in stage1_refs.items()} if stage1_refs else None,
        "A1_oof_cal_poe": a1_res,
        "A2_oof_cross_attn_poe": a2_res,
        "deltas_pp": {
            "A1_vs_OOF_PoE_060_040": round((a1_res["best_val_uar"] - refs["OOF_PoE_Fixed_060_040_Val"]["uar"]) * 100, 3),
            "A1_vs_OOF_Linear_060_040": round((a1_res["best_val_uar"] - refs["OOF_Linear_060_040_Val"]["uar"]) * 100, 3),
            "A2_vs_OOF_PoE_060_040": round((a2_res["best_val_uar"] - refs["OOF_PoE_Fixed_060_040_Val"]["uar"]) * 100, 3),
            "A2_vs_OOF_Linear_060_040": round((a2_res["best_val_uar"] - refs["OOF_Linear_060_040_Val"]["uar"]) * 100, 3),
        },
    }
    write_json(out / "oof_summary.json", summary)
    return summary


def run_oof_stage2_ablation(
    cache_pt: str | Path,
    manifest_path: str | Path,
    split_path: str | Path,
    fold: int,
    output_dir: str | Path,
    device: str = "cuda",
    seed: int = 2026,
    audio_val_csv: str | Path | None = None,
    visual_val_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Run regularized class-balanced Stage-2 ablations on existing OOF cache + transfer to Stage-1 val CSVs."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    by_id, split, parts = load_protocol(manifest_path, split_path, fold)
    classes = split["classes"]
    val_records = [by_id[x] for x in parts["val"]]

    payload = torch.load(cache_pt, map_location="cpu", weights_only=False)
    oof_train_items = payload["oof_train_items"]
    outer_val_items = payload["outer_val_items"]

    y_val = np.asarray([x["label"] for x in outer_val_items], dtype=np.int64)
    la_val = torch.stack([x["logits_a"].float() for x in outer_val_items])
    lv_val = torch.stack([x["logits_v"].float() for x in outer_val_items])
    pa_val = F.softmax(la_val, dim=-1).numpy()
    pv_val = F.softmax(lv_val, dim=-1).numpy()
    oof_refs = {
        "OOF_Base_Audio_Val": classification_metrics(y_val, pa_val.argmax(axis=1), len(classes)),
        "OOF_Base_Visual_Val": classification_metrics(y_val, pv_val.argmax(axis=1), len(classes)),
        "OOF_Linear_060_040_Val": classification_metrics(y_val, (0.6 * pa_val + 0.4 * pv_val).argmax(axis=1), len(classes)),
        "OOF_PoE_Fixed_050_050_Val": classification_metrics(y_val, (0.5 * np.log(np.clip(pa_val, 1e-12, 1)) + 0.5 * np.log(np.clip(pv_val, 1e-12, 1))).argmax(axis=1), len(classes)),
        "OOF_PoE_Fixed_060_040_Val": classification_metrics(y_val, (0.6 * np.log(np.clip(pa_val, 1e-12, 1)) + 0.4 * np.log(np.clip(pv_val, 1e-12, 1))).argmax(axis=1), len(classes)),
    }

    a1_bal = _train_oof_fusion_stage(
        oof_train_items,
        outer_val_items,
        classes,
        dev,
        out / "A1_cal_balanced",
        seed=seed,
        cal_only=True,
        epochs=60,
        patience=15,
        batch_size=64,
        cal_lr=8e-3,
        use_class_weights=True,
        gate_bias_reg=2e-2,
    )
    a2_reg = _train_oof_fusion_stage(
        oof_train_items,
        outer_val_items,
        classes,
        dev,
        out / "A2_cross_attn_reg",
        seed=seed,
        cal_only=False,
        logit_only=False,
        fusion_dim=64,
        fusion_layers=1,
        dropout=0.5,
        cm_max_delta=0.6,
        head_lr=5e-5,
        cal_lr=8e-3,
        weight_decay=5e-2,
        epochs=35,
        patience=10,
        batch_size=32,
        use_class_weights=True,
        gate_bias_reg=2e-2,
    )
    a3_inter = _train_oof_fusion_stage(
        oof_train_items,
        outer_val_items,
        classes,
        dev,
        out / "A3_logit_interaction",
        seed=seed,
        cal_only=False,
        logit_only=True,
        fusion_dim=32,
        dropout=0.4,
        cm_max_delta=0.6,
        head_lr=2e-4,
        cal_lr=8e-3,
        weight_decay=2e-2,
        epochs=45,
        patience=12,
        batch_size=64,
        use_class_weights=True,
        gate_bias_reg=2e-2,
    )

    stage1_refs = compute_stage1_references(
        Path(audio_val_csv) if audio_val_csv else None,
        Path(visual_val_csv) if visual_val_csv else None,
        val_records,
        classes,
    )
    stage1_transfer: dict[str, Any] | None = None
    if stage1_refs is not None and audio_val_csv and visual_val_csv:
        sids = [r["sample_id"] for r in val_records]
        s1_labels = np.asarray([int(r["label"]) for r in val_records], dtype=np.int64)
        s1_la = torch.from_numpy(np.log(np.clip(_read_prediction_probs(Path(audio_val_csv), sids, classes), 1e-12, 1.0))).float().to(dev)
        s1_lv = torch.from_numpy(np.log(np.clip(_read_prediction_probs(Path(visual_val_csv), sids, classes), 1e-12, 1.0))).float().to(dev)

        da = outer_val_items[0]["seq_a"].shape[1]
        dv = outer_val_items[0]["seq_v"].shape[1]
        with torch.no_grad():
            m1 = FrameAudioCrossPoeNet(audio_dim=da, visual_dim=dv, num_classes=len(classes), fusion_dim=64, fusion_heads=4, fusion_layers=1, dropout=0.45, cm_max_delta=0.0, use_sample_gate=True).to(dev)
            m1.load_state_dict(torch.load(out / "A1_cal_balanced" / "best.pt", map_location="cpu", weights_only=True)["state_dict"], strict=True)
            m1.eval()
            p1 = m1.fusion.calibrator(s1_la, s1_lv)["logits"].argmax(dim=-1).cpu().numpy()

            m3 = LogitInteractionPoeNet(num_classes=len(classes), hidden_dim=32, dropout=0.4, cm_max_delta=0.6, use_sample_gate=True).to(dev)
            m3.load_state_dict(torch.load(out / "A3_logit_interaction" / "best.pt", map_location="cpu", weights_only=True)["state_dict"], strict=True)
            m3.eval()
            out3 = m3({"logits_a": s1_la, "logits_v": s1_lv})
            p3_full = out3["logits"].argmax(dim=-1).cpu().numpy()
            p3_anch = out3["anchor_logits"].argmax(dim=-1).cpu().numpy()

        stage1_transfer = {
            "A1_cal_balanced_on_Stage1": classification_metrics(s1_labels, p1, len(classes)),
            "A3_anchor_on_Stage1": classification_metrics(s1_labels, p3_anch, len(classes)),
            "A3_logit_interaction_on_Stage1": classification_metrics(s1_labels, p3_full, len(classes)),
        }

    summary = {
        "fold": fold,
        "oof_references": {k: {"uar": v["uar"], "wa": v["wa"], "macro_f1": v["macro_f1"]} for k, v in oof_refs.items()},
        "stage1_references": {k: {"uar": v["uar"], "wa": v["wa"], "macro_f1": v["macro_f1"]} for k, v in stage1_refs.items()} if stage1_refs else None,
        "A1_cal_balanced": a1_bal,
        "A2_cross_attn_reg": a2_reg,
        "A3_logit_interaction": a3_inter,
        "stage1_transfer": stage1_transfer,
    }
    write_json(out / "stage2_ablation_summary.json", summary)
    return summary


@torch.no_grad()
def _extract_joint_logits(
    model: JointCrossModalPoeNet,
    records: list[dict[str, Any]],
    device: torch.device,
    batch_size: int,
    precision: str,
    num_workers: int,
    max_audio_seconds: float | None,
    seed: int,
) -> dict[str, dict[str, torch.Tensor]]:
    loader = _make_paired_loader(
        records,
        training=False,
        batch_size=batch_size,
        seed=seed,
        num_workers=num_workers,
        prefetch_factor=2,
        max_audio_seconds=max_audio_seconds,
    )
    model.eval()
    outputs: dict[str, dict[str, torch.Tensor]] = {}
    for raw in loader:
        b = to_device(raw, device)
        with autocast_context(device, precision):
            out = model(b)
        la = out["logits_a"].float().cpu()
        lv = out["logits_v"].float().cpu()
        lf = out["logits"].float().cpu()
        for i, sid in enumerate(raw["ids"]):
            outputs[sid] = {"logits_a": la[i], "logits_v": lv[i], "logits_full": lf[i]}
    return outputs


def _fit_coadaptive_inner_fold(
    cfg: dict[str, Any],
    in_tr: list[dict[str, Any]],
    in_va: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    classes: list[str],
    device: torch.device,
    epochs_inner: int,
    patience_inner: int,
    seed: int,
    model_factory: Callable[[dict[str, Any], int], JointCrossModalPoeNet] | None = None,
) -> dict[str, Any]:
    seed_everything(seed)
    tr = dict(cfg["training"])
    if device.type != "cuda" and tr["precision"] != "fp32":
        tr["precision"] = "fp32"
    m = cfg["fusion"]
    model = (
        JointCrossModalPoeNet(
            audio_cfg=cfg["audio_model"],
            visual_cfg=cfg["visual_model"],
            num_classes=len(classes),
            fusion_dim=int(m["dim"]),
            fusion_heads=int(m["heads"]),
            fusion_layers=int(m["layers"]),
            fusion_dropout=float(m["dropout"]),
            cm_max_delta=float(m["cm_max_delta"]),
            use_sample_gate=bool(m["use_sample_gate"]),
            class_specific_weights=bool(m.get("class_specific_weights", True)),
        )
        if model_factory is None
        else model_factory(cfg, len(classes))
    )
    _enable_grad_ckpt_if_requested(model, bool(tr.get("grad_checkpointing", False)))
    model.to(device)
    for p in model.fusion.calibrator.parameters():
        p.requires_grad_(False)

    groups = model.optimizer_groups(
        backbone_a_lr=float(tr["backbone_a_lr"]),
        backbone_v_lr=float(tr["backbone_v_lr"]),
        head_lr=float(tr["head_lr"]),
        cal_lr=float(tr["cal_lr"]),
        layer_mix_lr=float(tr["layer_mix_lr"]),
        weight_decay=float(tr["weight_decay"]),
    )
    groups = [g for g in groups if g.get("group_name") != "calibration_no_decay"]
    opt = torch.optim.AdamW(groups)
    train_loader = _make_paired_loader(
        in_tr,
        training=True,
        batch_size=int(tr["batch_size"]),
        seed=seed,
        num_workers=int(tr.get("num_workers", 0)),
        prefetch_factor=int(tr.get("prefetch_factor", 2)),
        max_audio_seconds=tr.get("max_audio_seconds"),
        aug_config=tr.get("augmentation"),
    )
    in_val_loader = _make_paired_loader(
        in_va,
        training=False,
        batch_size=int(tr.get("eval_batch_size", tr["batch_size"] * 2)),
        seed=seed,
        num_workers=int(tr.get("num_workers", 0)),
        prefetch_factor=int(tr.get("prefetch_factor", 2)),
        max_audio_seconds=tr.get("max_audio_seconds"),
    )
    total_steps = math.ceil(len(train_loader) / int(tr["accumulation_steps"])) * int(epochs_inner)
    sched = schedule(opt, total_steps, float(tr["warmup_fraction"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and tr["precision"] == "fp16")

    best_uar, stale, best_state = -math.inf, 0, None
    best_ep = 0
    for ep in range(1, int(epochs_inner) + 1):
        if stale >= int(patience_inner):
            break
        t0 = time.perf_counter()
        _train_joint_epoch(model, train_loader, opt, sched, scaler, device, tr, int(tr.get("log_every", 100)))
        vm, _ = evaluate_joint_components(model, in_val_loader, device, len(classes), tr["precision"])
        sel_uar = float(vm["components"]["Joint_Aux_PoE_050_050"]["uar"])
        improved = sel_uar > best_uar
        print(
            json.dumps(
                {
                    "event": "coadap_inner_epoch",
                    "epoch": ep,
                    "in_val_poe50_uar": round(sel_uar, 4),
                    "in_val_poe60_uar": round(float(vm["components"]["Joint_Aux_PoE_060_040"]["uar"]), 4),
                    "in_val_audio_uar": round(float(vm["components"]["Joint_Audio_Aux"]["uar"]), 4),
                    "in_val_visual_uar": round(float(vm["components"]["Joint_Visual_Aux"]["uar"]), 4),
                    "seconds": round(time.perf_counter() - t0, 2),
                    "improved": improved,
                }
            ),
            flush=True,
        )
        if improved:
            best_uar, stale, best_ep = sel_uar, 0, ep
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        else:
            stale += 1

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
    eval_bs = int(tr.get("eval_batch_size", tr["batch_size"] * 2))
    oof_out = _extract_joint_logits(model, in_va, device, eval_bs, tr["precision"], int(tr.get("num_workers", 0)), tr.get("max_audio_seconds"), seed)
    ens_out = _extract_joint_logits(model, val_records, device, eval_bs, tr["precision"], int(tr.get("num_workers", 0)), tr.get("max_audio_seconds"), seed)
    return {"best_epoch": best_ep, "best_in_val_poe50_uar": best_uar, "oof_outputs": oof_out, "ens_outputs": ens_out}


def _fit_oof_calibrator_no_val_leak(
    oof_items: list[dict[str, Any]],
    num_classes: int,
    device: torch.device,
    seed: int = 2026,
    epochs: int = 35,
    batch_size: int = 64,
    cal_lr: float = 1.5e-2,
    head_lr: float = 2e-4,
    bias_reg: float = 25.0,
    gate_reg: float = 0.5,
    wsum_reg: float = 0.0,
    weight_l2_reg: float = 0.02,
    unimodal_nll_reg: float = 0.5,
    label_smoothing: float = 0.0,
    mod_drop_prob: float = 0.0,
    class_specific_weights: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, Any], LogitInteractionPoeNet, dict[str, Any]]:
    """Fit calibrator and low-capacity LogitInteractionPoeNet strictly on OOF predictions without val leakage."""
    seed_everything(seed)
    la_all = torch.stack([x["logits_a"].float() for x in oof_items])
    lv_all = torch.stack([x["logits_v"].float() for x in oof_items])
    y_all = torch.tensor([int(x["label"]) for x in oof_items], dtype=torch.long)
    cw = _compute_class_balance_weights(y_all.tolist(), num_classes, device)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(la_all, lv_all, y_all), batch_size=batch_size, shuffle=True, generator=gen)

    # 1) Pure calibrated PoE head (`NeutralCalibratedPoeHead`) compatible directly with `JointCrossModalPoeNet`.
    cal_head = NeutralCalibratedPoeHead(num_classes=num_classes, use_sample_gate=True, class_specific_weights=class_specific_weights).to(device)
    opt_c = torch.optim.AdamW([{"params": list(cal_head.parameters()), "lr": cal_lr, "weight_decay": 0.0}])
    sched_c = schedule(opt_c, len(loader) * epochs, 0.1)
    cal_head.train()
    for _ in range(epochs):
        for la_b, lv_b, y_b in loader:
            la_b, lv_b, y_b = la_b.to(device), lv_b.to(device), y_b.to(device)
            pa, pv = sample_modality_presence(la_b.shape[0], mod_drop_prob, device) if mod_drop_prob > 0.0 else (None, None)
            opt_c.zero_grad(set_to_none=True)
            out = cal_head(la_b, lv_b, present_a=pa, present_v=pv)
            loss = _calibration_reg_loss(
                out["logits"],
                la_b,
                lv_b,
                y_b,
                cal_head,
                cw,
                bias_reg=bias_reg,
                gate_reg=gate_reg,
                wsum_reg=wsum_reg,
                weight_l2_reg=weight_l2_reg,
                unimodal_nll_reg=unimodal_nll_reg,
                label_smoothing=label_smoothing,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(cal_head.parameters()), 1.0)
            opt_c.step()
            sched_c.step()
    cal_head.eval()

    # 2) Speaker-ID-free LogitInteractionPoeNet (`calibrator + inter_mlp`).
    inter_net = LogitInteractionPoeNet(
        num_classes=num_classes,
        hidden_dim=32,
        dropout=0.4,
        cm_max_delta=0.6,
        use_sample_gate=True,
        class_specific_weights=class_specific_weights,
    ).to(device)
    opt_i = torch.optim.AdamW(inter_net.optimizer_groups(head_lr=head_lr, cal_lr=cal_lr, weight_decay=2e-2))
    sched_i = schedule(opt_i, len(loader) * epochs, 0.1)
    cal_i = inter_net.fusion.calibrator
    inter_net.train()
    for _ in range(epochs):
        for la_b, lv_b, y_b in loader:
            la_b, lv_b, y_b = la_b.to(device), lv_b.to(device), y_b.to(device)
            pa, pv = sample_modality_presence(la_b.shape[0], mod_drop_prob, device) if mod_drop_prob > 0.0 else (None, None)
            opt_i.zero_grad(set_to_none=True)
            out = inter_net({"logits_a": la_b, "logits_v": lv_b}, present_a=pa, present_v=pv)
            loss = _calibration_reg_loss(
                out["logits"],
                la_b,
                lv_b,
                y_b,
                cal_i,
                cw,
                bias_reg=bias_reg,
                gate_reg=gate_reg,
                wsum_reg=wsum_reg,
                weight_l2_reg=weight_l2_reg,
                unimodal_nll_reg=unimodal_nll_reg,
                label_smoothing=label_smoothing,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(inter_net.parameters(), 1.0)
            opt_i.step()
            sched_i.step()
    inter_net.eval()

    cal_state = {k: v.detach().cpu() for k, v in cal_head.state_dict().items()}
    return cal_state, cal_head.calibration_summary(), inter_net.cpu(), cal_i.calibration_summary()


def recheck_oof_cache(
    cache_pt: str | Path,
    manifest_path: str | Path,
    split_path: str | Path,
    fold: int,
    output_json: str | Path,
    device: str = "cpu",
    seed: int = 2026,
) -> dict[str, Any]:
    """Re-fit unbiased OOF calibrator strictly on cached train OOF logits and evaluate once on val ensemble/refs."""
    payload = torch.load(cache_pt, map_location="cpu", weights_only=False)
    _, split, _ = load_protocol(manifest_path, split_path, fold)
    classes = split["classes"]
    dev = torch.device(device)
    oof_train = payload["oof_train_items"]
    ens_val = payload["ens_val_items"] if "ens_val_items" in payload else payload["outer_val_items"]
    cal_state, cal_summary, inter_net, inter_cal_summary = _fit_oof_calibrator_no_val_leak(
        oof_train, len(classes), dev, seed=seed
    )
    y_val = np.asarray([int(x["label"]) for x in ens_val], dtype=np.int64)
    la_val = torch.stack([x["logits_a"].float() for x in ens_val])
    lv_val = torch.stack([x["logits_v"].float() for x in ens_val])
    pa_val = F.softmax(la_val, dim=-1).numpy()
    pv_val = F.softmax(lv_val, dim=-1).numpy()
    cal_eval = NeutralCalibratedPoeHead(num_classes=len(classes), use_sample_gate=True, class_specific_weights=True)
    cal_eval.load_state_dict(cal_state, strict=True)
    cal_eval.eval()
    inter_net.eval()
    with torch.no_grad():
        cal_logits = cal_eval(la_val, lv_val)["logits"].numpy()
        inter_logits = inter_net({"logits_a": la_val, "logits_v": lv_val})["logits"].numpy()
    res = {
        "cache_pt": str(cache_pt),
        "fold": fold,
        "cal_summary": cal_summary,
        "inter_cal_summary": inter_cal_summary,
        "val_metrics": {
            "Linear_060_040": classification_metrics(y_val, (0.6 * pa_val + 0.4 * pv_val).argmax(axis=1), len(classes)),
            "PoE_fixed_050_050": classification_metrics(y_val, (0.5 * np.log(np.clip(pa_val, 1e-12, 1)) + 0.5 * np.log(np.clip(pv_val, 1e-12, 1))).argmax(axis=1), len(classes)),
            "PoE_fixed_060_040": classification_metrics(y_val, (0.6 * np.log(np.clip(pa_val, 1e-12, 1)) + 0.4 * np.log(np.clip(pv_val, 1e-12, 1))).argmax(axis=1), len(classes)),
            "Clean_Cal_PoE": classification_metrics(y_val, cal_logits.argmax(axis=1), len(classes)),
            "Clean_LogitInter_PoE": classification_metrics(y_val, inter_logits.argmax(axis=1), len(classes)),
        },
        "variants": {},
    }
    for vname, vkwargs in (
        ("cls_reg015", {"class_specific_weights": True, "weight_l2_reg": 0.15}),
        ("cls_reg050", {"class_specific_weights": True, "weight_l2_reg": 0.50}),
        ("scalar_gate", {"class_specific_weights": False, "weight_l2_reg": 0.02}),
        ("scalar_unweighted", {"class_specific_weights": False, "weight_l2_reg": 0.02, "unimodal_nll_reg": 0.5}),
    ):
        vst, vsum, _, _ = _fit_oof_calibrator_no_val_leak(oof_train, len(classes), dev, seed=seed, **vkwargs)
        ve = NeutralCalibratedPoeHead(num_classes=len(classes), use_sample_gate=True, class_specific_weights=vkwargs["class_specific_weights"])
        ve.load_state_dict(vst, strict=True)
        ve.eval()
        with torch.no_grad():
            vl = ve(la_val, lv_val)["logits"].numpy()
        vm = classification_metrics(y_val, vl.argmax(axis=1), len(classes))
        res["variants"][vname] = {"uar": vm["uar"], "wa": vm["wa"], "macro_f1": vm["macro_f1"], "delta_vs_poe60_pp": round((vm["uar"] - res["val_metrics"]["PoE_fixed_060_040"]["uar"]) * 100, 3), "cal": vsum}
    res["cal_delta_vs_poe60_pp"] = round((res["val_metrics"]["Clean_Cal_PoE"]["uar"] - res["val_metrics"]["PoE_fixed_060_040"]["uar"]) * 100, 3)
    res["inter_delta_vs_poe60_pp"] = round((res["val_metrics"]["Clean_LogitInter_PoE"]["uar"] - res["val_metrics"]["PoE_fixed_060_040"]["uar"]) * 100, 3)
    out_p = Path(output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_p, res)
    return res


def run_coadaptive_oof_fold(
    config: dict[str, Any],
    manifest_path: str | Path,
    split_path: str | Path,
    fold: int,
    output_dir: str | Path,
    device: str = "cuda",
    num_inner_folds: int = 3,
    epochs_inner: int = 9,
    patience_inner: int = 4,
    audio_val_csv: str | Path | None = None,
    visual_val_csv: str | Path | None = None,
    model_factory: Callable[[dict[str, Any], int], JointCrossModalPoeNet] | None = None,
    overwrite: bool = False,
    cal_lr: float = 1.5e-2,
    cal_gate_bias_reg: float = 25.0,
    cal_gate_reg: float = 0.5,
    cal_wsum_reg: float = 0.0,
    cal_weight_l2_reg: float = 0.02,
    cal_unimodal_nll_reg: float = 0.5,
) -> dict[str, Any]:
    """Co-adaptive K-fold speaker/session OOF stacking + 100%-speaker Joint refinement with locked OOF calibrator."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    seed = int(config["seed"])
    by_id, split, parts = load_protocol(manifest_path, split_path, fold)
    classes = split["classes"]
    train_records = [by_id[x] for x in parts["train"]]
    val_records = [by_id[x] for x in parts["val"]]
    check_prepared(train_records + val_records)

    cache_pt = out / f"coadap_{num_inner_folds}fold_oof_cache.pt"
    if cache_pt.is_file() and not overwrite:
        payload = torch.load(cache_pt, map_location="cpu", weights_only=False)
        oof_train_items = payload["oof_train_items"]
        ens_val_items = payload["ens_val_items"]
        inner_stats = payload["inner_stats"]
    else:
        inner_splits = make_inner_oof_folds(train_records, num_inner_folds=num_inner_folds, seed=seed)
        write_json(out / "inner_oof_splits.json", inner_splits)
        oof_by_id: dict[str, dict[str, torch.Tensor]] = {}
        ens_la = torch.zeros(len(val_records), len(classes))
        ens_lv = torch.zeros(len(val_records), len(classes))
        ens_lf = torch.zeros(len(val_records), len(classes))
        inner_stats = []
        for sp in inner_splits:
            in_tr = [by_id[x] for x in sp["train"]]
            in_va = [by_id[x] for x in sp["val"]]
            k_idx = int(sp["inner_fold"])
            print(json.dumps({"event": "coadap_inner_fold_start", "inner_fold": k_idx, "train_n": len(in_tr), "val_n": len(in_va)}), flush=True)
            res_k = _fit_coadaptive_inner_fold(
                config, in_tr, in_va, val_records, classes, dev, epochs_inner, patience_inner, seed + k_idx, model_factory
            )
            oof_by_id.update(res_k["oof_outputs"])
            inner_stats.append({"inner_fold": k_idx, "best_epoch": res_k["best_epoch"], "in_val_poe50_uar": res_k["best_in_val_poe50_uar"]})
            for idx, vr in enumerate(val_records):
                sid = vr["sample_id"]
                ens_la[idx] += res_k["ens_outputs"][sid]["logits_a"] / float(num_inner_folds)
                ens_lv[idx] += res_k["ens_outputs"][sid]["logits_v"] / float(num_inner_folds)
                ens_lf[idx] += res_k["ens_outputs"][sid]["logits_full"] / float(num_inner_folds)

        oof_train_items = [
            {
                "sample_id": r["sample_id"],
                "label": int(r["label"]),
                "logits_a": oof_by_id[r["sample_id"]]["logits_a"],
                "logits_v": oof_by_id[r["sample_id"]]["logits_v"],
            }
            for r in train_records
        ]
        ens_val_items = [
            {
                "sample_id": vr["sample_id"],
                "label": int(vr["label"]),
                "logits_a": ens_la[idx],
                "logits_v": ens_lv[idx],
                "logits_full": ens_lf[idx],
            }
            for idx, vr in enumerate(val_records)
        ]
        torch.save({"oof_train_items": oof_train_items, "ens_val_items": ens_val_items, "inner_stats": inner_stats}, cache_pt)

    cls_spec = bool(config["fusion"].get("class_specific_weights", True))
    cal_state, cal_summary, inter_net, inter_cal_summary = _fit_oof_calibrator_no_val_leak(
        oof_train_items,
        len(classes),
        dev,
        seed=seed,
        cal_lr=cal_lr,
        bias_reg=cal_gate_bias_reg,
        gate_reg=cal_gate_reg,
        wsum_reg=cal_wsum_reg,
        weight_l2_reg=cal_weight_l2_reg,
        unimodal_nll_reg=cal_unimodal_nll_reg,
        class_specific_weights=cls_spec,
    )
    torch.save({"calibrator_state": cal_state, "calibrator_summary": cal_summary, "inter_state": inter_net.state_dict()}, out / "oof_calibrator.pt")

    y_val = np.asarray([x["label"] for x in ens_val_items], dtype=np.int64)
    la_val = torch.stack([x["logits_a"].float() for x in ens_val_items])
    lv_val = torch.stack([x["logits_v"].float() for x in ens_val_items])
    lf_val = torch.stack([x["logits_full"].float() for x in ens_val_items])
    pa_val = F.softmax(la_val, dim=-1).numpy()
    pv_val = F.softmax(lv_val, dim=-1).numpy()

    cal_eval = NeutralCalibratedPoeHead(num_classes=len(classes), use_sample_gate=True, class_specific_weights=cls_spec)
    cal_eval.load_state_dict(cal_state, strict=True)
    cal_eval.eval()
    inter_net.eval()
    with torch.no_grad():
        ens_cal_logits = cal_eval(la_val, lv_val)["logits"].numpy()
        ens_inter_out = inter_net({"logits_a": la_val, "logits_v": lv_val})
        ens_inter_logits = ens_inter_out["logits"].numpy()

    ens_metrics = {
        "CoAdap_Ens_Audio": classification_metrics(y_val, pa_val.argmax(axis=1), len(classes)),
        "CoAdap_Ens_Visual": classification_metrics(y_val, pv_val.argmax(axis=1), len(classes)),
        "CoAdap_Ens_Linear_060_040": classification_metrics(y_val, (0.6 * pa_val + 0.4 * pv_val).argmax(axis=1), len(classes)),
        "CoAdap_Ens_PoE_050_050": classification_metrics(y_val, (0.5 * np.log(np.clip(pa_val, 1e-12, 1)) + 0.5 * np.log(np.clip(pv_val, 1e-12, 1))).argmax(axis=1), len(classes)),
        "CoAdap_Ens_PoE_060_040": classification_metrics(y_val, (0.6 * np.log(np.clip(pa_val, 1e-12, 1)) + 0.4 * np.log(np.clip(pv_val, 1e-12, 1))).argmax(axis=1), len(classes)),
        "CoAdap_Ens_InnerFullMean": classification_metrics(y_val, lf_val.numpy().argmax(axis=1), len(classes)),
        "CoAdap_Ens_Cal_PoE": classification_metrics(y_val, ens_cal_logits.argmax(axis=1), len(classes)),
        "CoAdap_Ens_LogitInter": classification_metrics(y_val, ens_inter_logits.argmax(axis=1), len(classes)),
    }

    outer_fit_dir = out / "outer_fit"
    outer_summary = fit_joint_fold(
        config,
        manifest_path,
        split_path,
        fold,
        outer_fit_dir,
        device=device,
        audio_val_csv=audio_val_csv,
        visual_val_csv=visual_val_csv,
        model_factory=model_factory,
        overwrite=True if overwrite or outer_fit_dir.exists() else False,
        init_calibrator_state=cal_state,
        lock_calibrator=True,
    )

    summary = {
        "fold": fold,
        "num_inner_folds": num_inner_folds,
        "inner_stats": inner_stats,
        "oof_calibrator_summary": cal_summary,
        "oof_inter_calibrator_summary": inter_cal_summary,
        "ens_val_metrics": {k: {"uar": v["uar"], "wa": v["wa"], "macro_f1": v["macro_f1"]} for k, v in ens_metrics.items()},
        "outer_fit_summary": outer_summary,
    }
    write_json(out / "coadaptive_oof_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fit = sub.add_parser("train-joint", help="Train Mechanism B (JointCrossModalPoeNet) on train/val only")
    p_fit.add_argument("--manifest", required=True)
    p_fit.add_argument("--splits", required=True)
    p_fit.add_argument("--fold", type=int, default=0)
    p_fit.add_argument("--output", required=True)
    p_fit.add_argument("--device", default="cuda")
    p_fit.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    p_fit.add_argument("--epochs", type=int, default=12)
    p_fit.add_argument("--patience", type=int, default=4)
    p_fit.add_argument("--batch-size", type=int, default=4)
    p_fit.add_argument("--eval-batch-size", type=int, default=8)
    p_fit.add_argument("--accum-steps", type=int, default=8)
    p_fit.add_argument("--num-workers", type=int, default=4)
    p_fit.add_argument("--audio-unfreeze", type=int, default=12)
    p_fit.add_argument("--visual-unfreeze", type=int, default=2)
    p_fit.add_argument("--backbone-a-lr", type=float, default=2e-5)
    p_fit.add_argument("--backbone-v-lr", type=float, default=5e-6)
    p_fit.add_argument("--head-lr", type=float, default=2e-4)
    p_fit.add_argument("--cal-lr", type=float, default=2e-2)
    p_fit.add_argument("--weight-decay", type=float, default=1e-3)
    p_fit.add_argument("--fusion-dim", type=int, default=192)
    p_fit.add_argument("--fusion-heads", type=int, default=4)
    p_fit.add_argument("--fusion-layers", type=int, default=2)
    p_fit.add_argument("--fusion-dropout", type=float, default=0.2)
    p_fit.add_argument("--cm-max-delta", type=float, default=2.0)
    p_fit.add_argument("--lambda-a", type=float, default=0.35)
    p_fit.add_argument("--lambda-v", type=float, default=0.25)
    p_fit.add_argument("--mod-drop-prob", type=float, default=0.15)
    p_fit.add_argument("--ogm-alpha", type=float, default=0.8)
    p_fit.add_argument("--ogm-min-coef-v", type=float, default=0.2)
    p_fit.add_argument("--max-audio-seconds", type=float, default=None)
    p_fit.add_argument("--grad-ckpt", action="store_true")
    p_fit.add_argument("--audio-val-csv", default=None)
    p_fit.add_argument("--visual-val-csv", default=None)
    p_fit.add_argument("--init-audio-ckpt", default=None)
    p_fit.add_argument("--init-visual-ckpt", default=None)
    p_fit.add_argument("--cal-holdout-folds", type=int, default=0)
    p_fit.add_argument("--phase1-epochs", type=int, default=0)
    p_fit.add_argument("--cal-start-epoch", type=int, default=1)
    p_fit.add_argument("--cal-gate-bias-reg", type=float, default=0.25)
    p_fit.add_argument("--cal-gate-reg", type=float, default=0.5)
    p_fit.add_argument("--cal-wsum-reg", type=float, default=0.5)
    p_fit.add_argument("--cal-weight-l2-reg", type=float, default=0.02)
    p_fit.add_argument("--cal-unimodal-nll-reg", type=float, default=0.5)
    p_fit.add_argument("--cal-label-smoothing", type=float, default=0.0)
    p_fit.add_argument("--cal-mod-drop", type=float, default=0.0)
    p_fit.add_argument("--cal-steps", type=int, default=10)
    p_fit.add_argument("--no-class-specific-weights", action="store_true")
    p_fit.add_argument("--overwrite", action="store_true")
    p_fit.add_argument("--seed", type=int, default=2026)

    p_eval = sub.add_parser("eval-test-once", help="Evaluate locked JointCrossModalPoeNet checkpoint once on test")
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--manifest", required=True)
    p_eval.add_argument("--splits", required=True)
    p_eval.add_argument("--output", required=True)
    p_eval.add_argument("--device", default="cuda")
    p_eval.add_argument("--audio-test-csv", default=None)
    p_eval.add_argument("--visual-test-csv", default=None)

    p_oof = sub.add_parser("run-inner-oof", help="Train/eval Mechanism A (Inner-K-Fold Speaker-OOF)")
    p_oof.add_argument("--manifest", required=True)
    p_oof.add_argument("--splits", required=True)
    p_oof.add_argument("--fold", type=int, default=0)
    p_oof.add_argument("--output", required=True)
    p_oof.add_argument("--device", default="cuda")
    p_oof.add_argument("--inner-folds", type=int, default=4)
    p_oof.add_argument("--audio-unfreeze", type=int, default=8)
    p_oof.add_argument("--visual-unfreeze", type=int, default=2)
    p_oof.add_argument("--epochs-inner", type=int, default=12)
    p_oof.add_argument("--patience-inner", type=int, default=4)
    p_oof.add_argument("--batch-size-inner", type=int, default=8)
    p_oof.add_argument("--accum-inner", type=int, default=4)
    p_oof.add_argument("--num-workers", type=int, default=0)
    p_oof.add_argument("--audio-backbone-lr", type=float, default=1.5e-5)
    p_oof.add_argument("--visual-backbone-lr", type=float, default=5e-6)
    p_oof.add_argument("--outer-audio-ckpt", default=None)
    p_oof.add_argument("--outer-visual-ckpt", default=None)
    p_oof.add_argument("--audio-val-csv", default=None)
    p_oof.add_argument("--visual-val-csv", default=None)
    p_oof.add_argument("--seed", type=int, default=2026)

    p_s2 = sub.add_parser("run-stage2-ablation", help="Run regularized Stage-2 fusion ablations on existing OOF cache")
    p_s2.add_argument("--cache-pt", required=True)
    p_s2.add_argument("--manifest", required=True)
    p_s2.add_argument("--splits", required=True)
    p_s2.add_argument("--fold", type=int, default=0)
    p_s2.add_argument("--output", required=True)
    p_s2.add_argument("--device", default="cuda")
    p_s2.add_argument("--audio-val-csv", default=None)
    p_s2.add_argument("--visual-val-csv", default=None)
    p_s2.add_argument("--seed", type=int, default=2026)

    p_rc = sub.add_parser("recheck-oof-cache", help="Re-evaluate unbiased calibrator strictly on cached OOF predictions")
    p_rc.add_argument("--cache-pt", required=True)
    p_rc.add_argument("--manifest", required=True)
    p_rc.add_argument("--splits", required=True)
    p_rc.add_argument("--fold", type=int, default=0)
    p_rc.add_argument("--output-json", required=True)
    p_rc.add_argument("--device", default="cpu")
    p_rc.add_argument("--seed", type=int, default=2026)

    p_co = sub.add_parser("run-coadaptive-oof", help="K-fold co-adaptive speaker-OOF + 100%-data Joint refinement")
    p_co.add_argument("--manifest", required=True)
    p_co.add_argument("--splits", required=True)
    p_co.add_argument("--fold", type=int, default=0)
    p_co.add_argument("--output", required=True)
    p_co.add_argument("--device", default="cuda")
    p_co.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    p_co.add_argument("--inner-folds", type=int, default=3)
    p_co.add_argument("--epochs-inner", type=int, default=9)
    p_co.add_argument("--patience-inner", type=int, default=4)
    p_co.add_argument("--epochs-outer", type=int, default=11)
    p_co.add_argument("--patience-outer", type=int, default=5)
    p_co.add_argument("--batch-size", type=int, default=12)
    p_co.add_argument("--eval-batch-size", type=int, default=16)
    p_co.add_argument("--accum-steps", type=int, default=3)
    p_co.add_argument("--num-workers", type=int, default=4)
    p_co.add_argument("--audio-unfreeze", type=int, default=16)
    p_co.add_argument("--visual-unfreeze", type=int, default=2)
    p_co.add_argument("--backbone-a-lr", type=float, default=2.5e-5)
    p_co.add_argument("--backbone-v-lr", type=float, default=5e-6)
    p_co.add_argument("--head-lr", type=float, default=1e-4)
    p_co.add_argument("--weight-decay", type=float, default=1e-2)
    p_co.add_argument("--fusion-dim", type=int, default=96)
    p_co.add_argument("--fusion-heads", type=int, default=4)
    p_co.add_argument("--fusion-layers", type=int, default=1)
    p_co.add_argument("--fusion-dropout", type=float, default=0.45)
    p_co.add_argument("--cm-max-delta", type=float, default=0.6)
    p_co.add_argument("--lambda-a", type=float, default=0.50)
    p_co.add_argument("--lambda-v", type=float, default=0.25)
    p_co.add_argument("--mod-drop-prob", type=float, default=0.15)
    p_co.add_argument("--ogm-alpha", type=float, default=0.8)
    p_co.add_argument("--ogm-min-coef-v", type=float, default=0.2)
    p_co.add_argument("--max-audio-seconds", type=float, default=None)
    p_co.add_argument("--grad-ckpt", action="store_true")
    p_co.add_argument("--audio-val-csv", default=None)
    p_co.add_argument("--visual-val-csv", default=None)
    p_co.add_argument("--cal-lr", type=float, default=1.5e-2)
    p_co.add_argument("--cal-gate-bias-reg", type=float, default=25.0)
    p_co.add_argument("--cal-gate-reg", type=float, default=0.5)
    p_co.add_argument("--cal-wsum-reg", type=float, default=0.0)
    p_co.add_argument("--cal-weight-l2-reg", type=float, default=0.02)
    p_co.add_argument("--cal-unimodal-nll-reg", type=float, default=0.5)
    p_co.add_argument("--no-class-specific-weights", action="store_true")
    p_co.add_argument("--overwrite", action="store_true")
    p_co.add_argument("--seed", type=int, default=2026)

    args = parser.parse_args()
    if args.cmd == "train-joint":
        cfg = {
            "schema_version": 1,
            "experiment": "checkpoint1_joint_coadaptive_poe",
            "seed": args.seed,
            "audio_model": default_audio_cfg(unfreeze_last_n=args.audio_unfreeze, local_files_only=True),
            "visual_model": default_visual_cfg(unfreeze_last_n=args.visual_unfreeze, local_files_only=True),
            "fusion": {
                "dim": args.fusion_dim,
                "heads": args.fusion_heads,
                "layers": args.fusion_layers,
                "dropout": args.fusion_dropout,
                "cm_max_delta": args.cm_max_delta,
                "use_sample_gate": True,
                "class_specific_weights": not bool(args.no_class_specific_weights),
            },
            "training": {
                "batch_size": args.batch_size,
                "eval_batch_size": args.eval_batch_size,
                "accumulation_steps": args.accum_steps,
                "epochs": args.epochs,
                "patience": args.patience,
                "num_workers": args.num_workers,
                "prefetch_factor": 2,
                "backbone_a_lr": args.backbone_a_lr,
                "backbone_v_lr": args.backbone_v_lr,
                "head_lr": args.head_lr,
                "cal_lr": args.cal_lr,
                "layer_mix_lr": 1e-3,
                "weight_decay": args.weight_decay,
                "warmup_fraction": 0.1,
                "label_smoothing": 0.1,
                "gradient_clip": 1.0,
                "precision": args.precision,
                "lambda_a": args.lambda_a,
                "lambda_v": args.lambda_v,
                "mod_drop_prob": args.mod_drop_prob,
                "ogm_alpha": args.ogm_alpha,
                "ogm_min_coef_v": args.ogm_min_coef_v,
                "max_audio_seconds": args.max_audio_seconds,
                "grad_checkpointing": bool(args.grad_ckpt),
                "log_every": 50,
            },
        }
        res = fit_joint_fold(
            cfg,
            args.manifest,
            args.splits,
            args.fold,
            args.output,
            device=args.device,
            audio_val_csv=args.audio_val_csv,
            visual_val_csv=args.visual_val_csv,
            init_audio_ckpt=args.init_audio_ckpt,
            init_visual_ckpt=args.init_visual_ckpt,
            overwrite=args.overwrite,
            cal_holdout_folds=args.cal_holdout_folds,
            phase1_epochs=args.phase1_epochs,
            cal_start_epoch=args.cal_start_epoch,
            cal_gate_bias_reg=args.cal_gate_bias_reg,
            cal_gate_reg=args.cal_gate_reg,
            cal_wsum_reg=args.cal_wsum_reg,
            cal_weight_l2_reg=args.cal_weight_l2_reg,
            cal_unimodal_nll_reg=args.cal_unimodal_nll_reg,
            cal_label_smoothing=args.cal_label_smoothing,
            cal_mod_drop=args.cal_mod_drop,
            cal_steps=args.cal_steps,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "recheck-oof-cache":
        res = recheck_oof_cache(
            args.cache_pt,
            args.manifest,
            args.splits,
            args.fold,
            args.output_json,
            device=args.device,
            seed=args.seed,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "val_metrics"} | {"val_uar": {k: round(v["uar"], 4) for k, v in res["val_metrics"].items()}}, ensure_ascii=False, indent=2))
    elif args.cmd == "eval-test-once":
        res = eval_joint_test_once(
            args.checkpoint,
            args.manifest,
            args.splits,
            args.output,
            device=args.device,
            audio_test_csv=args.audio_test_csv,
            visual_test_csv=args.visual_test_csv,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "run-stage2-ablation":
        res = run_oof_stage2_ablation(
            args.cache_pt,
            args.manifest,
            args.splits,
            args.fold,
            args.output,
            device=args.device,
            seed=args.seed,
            audio_val_csv=args.audio_val_csv,
            visual_val_csv=args.visual_val_csv,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "run-coadaptive-oof":
        cfg = {
            "schema_version": 1,
            "experiment": "checkpoint1_coadaptive_oof_joint",
            "seed": args.seed,
            "audio_model": default_audio_cfg(unfreeze_last_n=args.audio_unfreeze, local_files_only=True),
            "visual_model": default_visual_cfg(unfreeze_last_n=args.visual_unfreeze, local_files_only=True),
            "fusion": {
                "dim": args.fusion_dim,
                "heads": args.fusion_heads,
                "layers": args.fusion_layers,
                "dropout": args.fusion_dropout,
                "cm_max_delta": args.cm_max_delta,
                "use_sample_gate": True,
                "class_specific_weights": not bool(args.no_class_specific_weights),
            },
            "training": {
                "batch_size": args.batch_size,
                "eval_batch_size": args.eval_batch_size,
                "accumulation_steps": args.accum_steps,
                "epochs": args.epochs_outer,
                "patience": args.patience_outer,
                "num_workers": args.num_workers,
                "prefetch_factor": 2,
                "backbone_a_lr": args.backbone_a_lr,
                "backbone_v_lr": args.backbone_v_lr,
                "head_lr": args.head_lr,
                "cal_lr": 1e-2,
                "layer_mix_lr": 1e-3,
                "weight_decay": args.weight_decay,
                "warmup_fraction": 0.1,
                "label_smoothing": 0.1,
                "gradient_clip": 1.0,
                "precision": args.precision,
                "lambda_a": args.lambda_a,
                "lambda_v": args.lambda_v,
                "mod_drop_prob": args.mod_drop_prob,
                "ogm_alpha": args.ogm_alpha,
                "ogm_min_coef_v": args.ogm_min_coef_v,
                "max_audio_seconds": args.max_audio_seconds,
                "grad_checkpointing": bool(args.grad_ckpt),
                "log_every": 50,
            },
        }
        res = run_coadaptive_oof_fold(
            cfg,
            args.manifest,
            args.splits,
            args.fold,
            args.output,
            device=args.device,
            num_inner_folds=args.inner_folds,
            epochs_inner=args.epochs_inner,
            patience_inner=args.patience_inner,
            audio_val_csv=args.audio_val_csv,
            visual_val_csv=args.visual_val_csv,
            overwrite=args.overwrite,
            cal_lr=args.cal_lr,
            cal_gate_bias_reg=args.cal_gate_bias_reg,
            cal_gate_reg=args.cal_gate_reg,
            cal_wsum_reg=args.cal_wsum_reg,
            cal_weight_l2_reg=args.cal_weight_l2_reg,
            cal_unimodal_nll_reg=args.cal_unimodal_nll_reg,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        res = run_inner_oof_fold(
            args.manifest,
            args.splits,
            args.fold,
            args.output,
            device=args.device,
            num_inner_folds=args.inner_folds,
            audio_unfreeze=args.audio_unfreeze,
            visual_unfreeze=args.visual_unfreeze,
            epochs_inner=args.epochs_inner,
            patience_inner=args.patience_inner,
            batch_size_inner=args.batch_size_inner,
            accum_inner=args.accum_inner,
            seed=args.seed,
            outer_audio_ckpt=args.outer_audio_ckpt,
            outer_visual_ckpt=args.outer_visual_ckpt,
            audio_backbone_lr=args.audio_backbone_lr,
            visual_backbone_lr=args.visual_backbone_lr,
            num_workers=args.num_workers,
            audio_val_csv=args.audio_val_csv,
            visual_val_csv=args.visual_val_csv,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
