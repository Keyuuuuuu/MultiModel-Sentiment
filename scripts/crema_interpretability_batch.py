"""Full-validation (N > 1000) quantitative interpretability audit on real trained CREMA-D models.

Measures:
  3A) Audio temporal-window energy confounding (C010 WavLM-Large):
      Pre-norm zero-out vs post-norm zero-out vs energy-matched random window vs
      low-energy window vs RMS-matched Gaussian noise replacement (W_top vs controls).
  3B) Visual spatial & temporal occlusion faithfulness (V004 CLIP + TemporalTransformer):
      Temporal saliency-top/random/boundary frames + spatial mouth/eyes/matched-border regions
      under raw black zero-fill [0,0,0] vs CLIP-mean-fill.
  3C) Multimodal faithfulness & cross-modal compensation (AV003 vs PoE vs Learnable Fusion):
      Modality masking, salient audio/visual sub-window occlusion, conflict vs agreement subsets,
      Comprehensiveness/Sufficiency, and paired Wilcoxon signed-rank statistics.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any

if os.path.exists("/root/autodl-tmp/ser-cache/huggingface"):
    os.environ.setdefault("HF_HOME", "/root/autodl-tmp/ser-cache/huggingface")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import torch
from torch import Tensor, nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from avemotion.datasets import CLIP_MEAN, CLIP_STD  # noqa: E402
from avemotion.metrics import classification_metrics  # noqa: E402
from avemotion.models import build_model, masked_mean, masked_stats  # noqa: E402
from avemotion.train import autocast_context, load_protocol  # noqa: E402
import crema_fusion_minimal as cfm  # noqa: E402

CLASSES = ["ang", "dis", "fea", "hap", "neu", "sad"]
NUM_CLASSES = 6


def _safe_uar_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> tuple[float, float]:
    """Compute UAR and Macro-F1 robustly even if a subset omits rare classes."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    if len(y) == 0:
        return 0.0, 0.0
    present = np.unique(y)
    if len(present) == num_classes:
        m = classification_metrics(y, p, num_classes)
        return float(m["uar"]), float(m["macro_f1"])
    recalls, f1s = [], []
    for c in present.tolist():
        tp = float(np.sum((y == c) & (p == c)))
        fn = float(np.sum((y == c) & (p != c)))
        fp = float(np.sum((y != c) & (p == c)))
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        pr = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * pr * r / (pr + r)) if (pr + r) > 0 else 0.0
        recalls.append(r)
        f1s.append(f1)
    return float(np.mean(recalls)), float(np.mean(f1s))


def _stats_summary(arr: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(arr, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"n": 0}
    return {
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
    }


def _wilcoxon_pair(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    if len(diff) < 5 or np.all(diff == 0):
        return {"n": int(len(diff)), "stat": None, "p_value": 1.0, "diff_mean": float(diff.mean()) if len(diff) else 0.0}
    res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return {
        "n": int(len(diff)),
        "stat": float(res.statistic),
        "p_value": float(res.pvalue),
        "diff_mean": float(diff.mean()),
        "diff_std": float(diff.std(ddof=1)),
        "diff_median": float(np.median(diff)),
    }


def _normalize_audio_np(wav: np.ndarray) -> np.ndarray:
    return ((wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)).astype(np.float32)


def _pad_audio_batch(wavs: list[np.ndarray], device: torch.device) -> tuple[Tensor, Tensor]:
    max_len = max(len(w) for w in wavs)
    arr = np.zeros((len(wavs), max_len), dtype=np.float32)
    mask = np.zeros((len(wavs), max_len), dtype=bool)
    for i, w in enumerate(wavs):
        arr[i, : len(w)] = w
        mask[i, : len(w)] = True
    return torch.from_numpy(arr).to(device), torch.from_numpy(mask).to(device)


def _audio_seq_and_pool(
    model: nn.Module,
    hidden_states: tuple[Tensor, ...],
    feat_lengths: Tensor,
    *,
    detach_mix: bool = False,
) -> tuple[Tensor, Tensor]:
    mix_logits = model.layer_mix_logits.detach() if detach_mix else model.layer_mix_logits
    weights = mix_logits.softmax(dim=0)
    seq = sum(w.to(s.dtype) * s for w, s in zip(weights, hidden_states))
    fmask = torch.arange(seq.shape[1], device=seq.device)[None] < feat_lengths.to(seq.device)[:, None]
    seq = seq.masked_fill(~fmask.unsqueeze(-1), 0)
    bb_embed = masked_mean(seq, fmask)
    if model.variant == "a1":
        times = model._times(seq.shape[1], seq.device)[None].expand(seq.shape[0], -1)
        seq_t = model.temporal(seq, fmask, times)
        pooled = model.pooled_projection(model.pool(seq_t, fmask))
    else:
        pooled = masked_stats(seq, fmask)
    return pooled, bb_embed


def _audio_forward_batch(
    model: nn.Module,
    audio_norm_list: list[np.ndarray],
    device: torch.device,
    precision: str,
    return_grad: bool = False,
    return_backbone_embed: bool = False,
) -> tuple[Any, ...]:
    """Forward batch through AudioBranch; optionally returns penult, grad_abs, and backbone_embed."""
    au, mask = _pad_audio_batch(audio_norm_list, device)
    if return_grad:
        au.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        with autocast_context(device, precision):
            lengths = mask.sum(dim=1)
            feat_lengths = model.backbone._get_feat_extract_output_lengths(lengths)
            out = model.backbone(
                input_values=au.masked_fill(~mask, 0),
                attention_mask=mask.long(),
                output_hidden_states=True,
                return_dict=True,
            )
            pooled, _ = _audio_seq_and_pool(model, out.hidden_states, feat_lengths)
            logits = model.classifier(pooled)
        yhat = logits.detach().argmax(dim=-1)
        target_sum = logits.gather(1, yhat[:, None]).sum()
        target_sum.backward()
        grad_abs = au.grad.detach().abs().float().cpu()
        return logits.detach().float().cpu(), None, grad_abs

    with torch.inference_mode(), autocast_context(device, precision):
        lengths = mask.sum(dim=1)
        feat_lengths = model.backbone._get_feat_extract_output_lengths(lengths)
        out = model.backbone(
            input_values=au.masked_fill(~mask, 0),
            attention_mask=mask.long(),
            output_hidden_states=True,
            return_dict=True,
        )
        pooled, bb_embed = _audio_seq_and_pool(model, out.hidden_states, feat_lengths)
        penult = model.classifier[:3](pooled)
        logits = model.classifier(pooled)
    if return_backbone_embed:
        return logits.float().cpu(), penult.float().cpu(), None, bb_embed.float().cpu()
    return logits.float().cpu(), penult.float().cpu(), None


def _decode_npz_frames(data: Any, sample_id: str) -> np.ndarray:
    """Decode raw `(T,H,W,3)` uint8 frames or JPEG-packed `frames_jpg` payloads."""
    if "frames_jpg" in data:
        import cv2

        buf = np.asarray(data["frames_jpg"], dtype=np.uint8)
        lengths = np.asarray(data["jpg_lengths"], dtype=np.int64)
        out: list[np.ndarray] = []
        pos = 0
        for ln in lengths.tolist():
            end = pos + int(ln)
            bgr = cv2.imdecode(buf[pos:end], cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Failed JPEG decode for {sample_id}")
            out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            pos = end
        return np.stack(out, axis=0)
    return np.array(data["frames"], dtype=np.uint8, copy=True)


def _visual_normalize_frames(frames_u8: np.ndarray) -> Tensor:
    pixels = torch.from_numpy(frames_u8).permute(0, 3, 1, 2).float().div_(255.0)
    mean = pixels.new_tensor(CLIP_MEAN).view(1, 3, 1, 1)
    std = pixels.new_tensor(CLIP_STD).view(1, 3, 1, 1)
    return (pixels - mean) / std


@torch.inference_mode()
def _visual_forward_batch(
    model: nn.Module,
    frames_norm: Tensor,
    frame_masks: Tensor,
    frame_times: Tensor,
    device: torch.device,
    precision: str,
    return_backbone_embed: bool = False,
) -> tuple[Tensor, ...]:
    batch = {
        "frames": frames_norm.to(device),
        "frame_mask": frame_masks.to(device),
        "frame_times_s": frame_times.to(device),
    }
    variant = getattr(model, "variant", "v1")
    with autocast_context(device, precision):
        if variant in {"v2_marlin", "v3_mae_dfer"}:
            out = model(batch)
            logits = out["logits"]
            penult = out["penult"]
            bb_embed = out.get("backbone_embed", penult)
        else:
            seq = model.encode_frames(batch)
            bb_embed = masked_mean(seq, batch["frame_mask"])
            if variant == "v1":
                seq = model.temporal(seq, batch["frame_mask"], batch["frame_times_s"])
            pooled = masked_mean(seq, batch["frame_mask"])
            penult = model.classifier[:3](pooled)
            logits = model.classifier(pooled)
    if return_backbone_embed:
        return logits.float().cpu(), penult.float().cpu(), bb_embed.float().cpu()
    return logits.float().cpu(), penult.float().cpu()


def _spatial_masks_224() -> dict[str, np.ndarray]:
    """Legacy fixed 224x224 masks kept for backwards compatibility; prefer build_landmark_spatial_masks."""
    eye = np.zeros((224, 224), dtype=bool)
    eye[48:112, 52:172] = True
    mouth = np.zeros((224, 224), dtype=bool)
    mouth[132:208, 64:160] = True
    border = np.zeros((224, 224), dtype=bool)
    border[:38, :98] = True
    border[:38, 126:] = True
    border[186:, :98] = True
    border[186:, 126:] = True
    return {"eye": eye, "mouth": mouth, "border": border}


def _rect_mask_exact(h: int, w: int, cy: float, cx: float, bh: int, bw: int) -> np.ndarray:
    """Place an exact (bh x bw) box inside an (h, w) image, shifting if near boundaries."""
    y0 = max(0, min(h - bh, int(round(cy - 0.5 * bh))))
    x0 = max(0, min(w - bw, int(round(cx - 0.5 * bw))))
    mask = np.zeros((h, w), dtype=bool)
    mask[y0 : y0 + bh, x0 : x0 + bw] = True
    return mask


def _periphery_control_mask(h: int, w: int, forbidden: np.ndarray, target_px: int) -> np.ndarray:
    """Select exact `target_px` periphery/background pixels disjoint from `forbidden` (eyes+mouth)."""
    yy, xx = np.mgrid[0:h, 0:w]
    center_dist = np.maximum(np.abs(yy - (h - 1) * 0.5), np.abs(xx - (w - 1) * 0.5))
    cand_y, cand_x = np.where(~forbidden)
    if len(cand_y) < target_px:
        cand_y, cand_x = np.mgrid[0:h, 0:w]
        cand_y, cand_x = cand_y.ravel(), cand_x.ravel()
    order = np.argsort(-center_dist[cand_y, cand_x], kind="stable")[:target_px]
    mask = np.zeros((h, w), dtype=bool)
    mask[cand_y[order], cand_x[order]] = True
    return mask


def detect_crop_landmarks_224(frames_u8: np.ndarray, yunet_detector: Any | None) -> tuple[np.ndarray, float]:
    """Detect 5 YuNet facial landmarks (R-eye, L-eye, nose, R-mouth, L-mouth) directly on 224x224 RGB frames."""
    t_len = len(frames_u8)
    landmarks = np.full((t_len, 5, 2), np.nan, dtype=np.float32)
    if yunet_detector is None or t_len == 0:
        return landmarks, 0.0
    import cv2

    hits = 0
    yunet_detector.setInputSize((224, 224))
    for t in range(t_len):
        bgr = cv2.cvtColor(frames_u8[t], cv2.COLOR_RGB2BGR)
        _, det = yunet_detector.detect(bgr)
        if det is not None and len(det) > 0:
            best = det[int(np.argmax(det[:, 14]))]
            if len(best) >= 14 and np.isfinite(best[4:14]).all():
                landmarks[t] = np.asarray(best[4:14], dtype=np.float32).reshape(5, 2)
                hits += 1
    return landmarks, float(hits / max(1, t_len))


def build_landmark_spatial_masks(
    frames_u8: np.ndarray,
    frame_landmarks_224: np.ndarray | None = None,
    yunet_detector: Any | None = None,
    patch_hw: tuple[int, int] = (36, 96),
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build per-frame strictly equal-area (36x96 = 3456 px) eye, mouth, and periphery control masks."""
    t_len, h, w = frames_u8.shape[:3]
    bh, bw = int(patch_hw[0]), int(patch_hw[1])
    target_px = bh * bw

    if frame_landmarks_224 is not None and frame_landmarks_224.shape == (t_len, 5, 2):
        lm = frame_landmarks_224.astype(np.float32, copy=False)
        valid_frames = np.isfinite(lm).all(axis=(1, 2))
        hit_rate = float(valid_frames.mean()) if t_len else 0.0
    elif yunet_detector is not None:
        lm, hit_rate = detect_crop_landmarks_224(frames_u8, yunet_detector)
        valid_frames = np.isfinite(lm).all(axis=(1, 2))
    else:
        lm = np.full((t_len, 5, 2), np.nan, dtype=np.float32)
        valid_frames = np.zeros(t_len, dtype=bool)
        hit_rate = 0.0

    # Clip median fallback before geometric default (centered aligned crop landmarks).
    if valid_frames.any():
        med_lm = np.nanmedian(lm[valid_frames], axis=0)
    else:
        med_lm = np.array([[84.0, 82.0], [140.0, 82.0], [112.0, 114.0], [90.0, 162.0], [134.0, 162.0]], dtype=np.float32)

    eye_masks = np.zeros((t_len, h, w), dtype=bool)
    mouth_masks = np.zeros((t_len, h, w), dtype=bool)
    border_masks = np.zeros((t_len, h, w), dtype=bool)
    for t in range(t_len):
        pts = lm[t] if valid_frames[t] else med_lm
        eye_c = 0.5 * (pts[0] + pts[1])
        mouth_c = 0.5 * (pts[3] + pts[4])
        em = _rect_mask_exact(h, w, float(eye_c[1]), float(eye_c[0]), bh, bw)
        mm = _rect_mask_exact(h, w, float(mouth_c[1]), float(mouth_c[0]), bh, bw)
        bm = _periphery_control_mask(h, w, em | mm, target_px)
        eye_masks[t] = em
        mouth_masks[t] = mm
        border_masks[t] = bm

    return (
        {"eye": eye_masks, "mouth": mouth_masks, "border": border_masks},
        {"landmark_hit_rate": hit_rate, "mask_area_px": target_px, "eye_px": int(eye_masks[0].sum()), "mouth_px": int(mouth_masks[0].sum()), "border_px": int(border_masks[0].sum())},
    )


def _audio_logits_from_input(model: nn.Module, x_inp: Tensor, mask: Tensor) -> Tensor:
    lengths = mask.sum(dim=1)
    feat_lengths = model.backbone._get_feat_extract_output_lengths(lengths)
    out = model.backbone(
        input_values=x_inp.masked_fill(~mask, 0),
        attention_mask=mask.long(),
        output_hidden_states=True,
        return_dict=True,
    )
    pooled, _ = _audio_seq_and_pool(model, out.hidden_states, feat_lengths, detach_mix=True)
    return model.classifier(pooled)


def _compute_audio_saliency_maps(
    model: nn.Module,
    audio_norm_list: list[np.ndarray],
    device: torch.device,
    ig_steps: int = 0,
) -> dict[str, Tensor]:
    """Compute naive |dL/dx|, |Grad*Input|, and optional alpha=t^8 reparameterized IG saliency maps."""
    au, mask = _pad_audio_batch(audio_norm_list, device)
    x_inp = au.detach().clone().requires_grad_(True)
    # Use fp32 when integrating smooth IG paths for numerical exactness matching reparameterized_ig.py.
    with autocast_context(device, "fp32"):
        logits = _audio_logits_from_input(model, x_inp, mask)
    yhat = logits.detach().argmax(dim=-1)
    grad_x = torch.autograd.grad(logits.gather(1, yhat[:, None]).sum(), x_inp, only_inputs=True)[0]
    g = grad_x.detach().float().cpu()
    res = {
        "grad_abs": g.abs(),
        "grad_x_input_abs": (g * au.detach().cpu()).abs(),
    }
    if ig_steps and ig_steps >= 2:
        # Trapezoidal quadrature of int_0^1 (df/dx)(t^8 * x) * 8 t^7 dt * x (reparameterized_ig.py).
        acc = torch.zeros_like(au, dtype=torch.float64, device="cpu")
        for k in range(ig_steps + 1):
            t_val = float(k) / float(ig_steps)
            if t_val == 0.0:
                continue
            alpha = t_val ** 8
            w_trap = (0.5 if k in (0, ig_steps) else 1.0) / float(ig_steps)
            dt_weight = w_trap * 8.0 * (t_val ** 7)
            xk = (au.detach() * alpha).requires_grad_(True)
            with autocast_context(device, "fp32"):
                lg_k = _audio_logits_from_input(model, xk, mask)
            gk = torch.autograd.grad(lg_k.gather(1, yhat[:, None]).sum(), xk, only_inputs=True)[0]
            acc += dt_weight * gk.detach().double().cpu()
        res["ig_t8_abs"] = (acc * au.detach().double().cpu()).abs().float()
    return res


def _select_audio_chunks(raw_wav: np.ndarray, grad_abs: np.ndarray, rng: random.Random) -> dict[str, Any]:
    """Split waveform into >=4 equal/250ms chunks and pick pre-registered target + matched/low/rand controls."""
    n = len(raw_wav)
    chunk_len = 4000 if n >= 16000 else max(1600, n // 4)
    starts = list(range(0, max(1, n - chunk_len + 1), chunk_len))
    if len(starts) < 4:
        chunk_len = max(400, n // 4)
        starts = [i * chunk_len for i in range(4)]
    chunks = [(s, min(n, s + chunk_len)) for s in starts]
    rms = np.array([float(np.sqrt(np.mean(raw_wav[s:e] ** 2) + 1e-12)) for s, e in chunks])
    sal = np.array([float(grad_abs[s:e].sum()) for s, e in chunks])

    top_idx = int(np.argmax(sal))
    other_idx = [i for i in range(len(chunks)) if i != top_idx]
    top_rms = rms[top_idx]
    rel_diff = [abs(rms[i] - top_rms) / max(top_rms, 1e-8) for i in other_idx]
    best_match_pos = int(np.argmin(rel_diff))
    match_idx = other_idx[best_match_pos]
    low_idx = other_idx[int(np.argmin([rms[i] for i in other_idx]))]
    rand_idx = rng.choice(other_idx)
    return {
        "top": chunks[top_idx],
        "match": chunks[match_idx],
        "low": chunks[low_idx],
        "rand": chunks[rand_idx],
        "top_rms": float(top_rms),
        "match_rms": float(rms[match_idx]),
        "low_rms": float(rms[low_idx]),
        "rand_rms": float(rms[rand_idx]),
        "match_rel_diff": float(rel_diff[best_match_pos]),
    }


def _apply_audio_cond(raw_wav: np.ndarray, span: tuple[int, int], mode: str, seed_int: int) -> np.ndarray:
    s, e = span
    if mode == "prenorm_zero":
        mod = raw_wav.copy()
        mod[s:e] = 0.0
        return _normalize_audio_np(mod)
    if mode == "postnorm_zero":
        normed = _normalize_audio_np(raw_wav).copy()
        normed[s:e] = 0.0
        return normed
    if mode == "energy_matched_noise":
        mod = raw_wav.copy()
        seg = raw_wav[s:e]
        target_rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
        gen = np.random.default_rng(seed_int)
        noise = gen.standard_normal(e - s).astype(np.float32)
        noise = noise * (target_rms / float(np.sqrt(np.mean(noise ** 2) + 1e-12)))
        mod[s:e] = noise
        return _normalize_audio_np(mod)
    raise ValueError(mode)


def _fusion_predict_from_models(
    fusion_model: nn.Module | None,
    a_logits: Tensor,
    v_logits: Tensor,
    a_penult: Tensor,
    v_penult: Tensor,
    device: torch.device,
    present_a: Tensor | None = None,
    present_v: Tensor | None = None,
) -> dict[str, Tensor]:
    pa = a_logits.softmax(dim=-1)
    pv = v_logits.softmax(dim=-1)
    av003_probs = 0.6 * pa + 0.4 * pv
    poe_logits = 0.6 * pa.clamp_min(1e-12).log() + 0.4 * pv.clamp_min(1e-12).log()
    poe_probs = poe_logits.softmax(dim=-1)
    out = {"av003_probs": av003_probs, "poe_probs": poe_probs}
    if fusion_model is not None:
        payload = {
            "audio_logits": a_logits.to(device),
            "visual_logits": v_logits.to(device),
            "audio_penult": a_penult.to(device),
            "visual_penult": v_penult.to(device),
        }
        with torch.inference_mode():
            if getattr(fusion_model, "supports_presence", False) and (present_a is not None or present_v is not None):
                f_out = fusion_model(
                    payload,
                    present_a=present_a.to(device) if present_a is not None else None,
                    present_v=present_v.to(device) if present_v is not None else None,
                )["logits"].float().cpu()
            else:
                f_out = fusion_model(payload)["logits"].float().cpu()
        out["learnable_probs"] = f_out.softmax(dim=-1)
    return out


def _plot_summary_figures(
    out_dir: Path,
    sample_rows: list[dict[str, Any]],
    visual_name: str = "V004",
    linear_name: str = "AV003",
    learnable_name: str = "Learnable_PoE",
) -> None:
    plt.style.use("default")
    # 1. Audio Zero-out vs Energy-matched Controls
    dz_top = np.array([r["a_prenorm_top_dz"] for r in sample_rows])
    dz_match = np.array([r["a_prenorm_match_dz"] for r in sample_rows])
    dz_low = np.array([r["a_prenorm_low_dz"] for r in sample_rows])
    dz_noise = np.array([r["a_noise_top_dz"] for r in sample_rows])
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=180)
    bp = ax.boxplot([dz_top, dz_match, dz_low, dz_noise], tick_labels=["Zero(Top)", "Zero(Match)", "Zero(Low)", "Noise(Top)"], showfliers=False, patch_artist=True)
    for patch, col in zip(bp["boxes"], ["#c0392b", "#e67e22", "#7f8c8d", "#2980b9"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax.set_ylabel("Target-Class Logit Drop (Δz)")
    ax.set_title(f"Audio Window Confounding Audit (N={len(sample_rows)})")
    fig.tight_layout()
    fig.savefig(out_dir / "audio_control_flips.png")
    plt.close(fig)

    # 2. Visual Zero-Black vs CLIP-Mean Occlusion
    labels_v = ["Mouth\n(Black)", "Mouth\n(Mean)", "Eye\n(Black)", "Eye\n(Mean)", "Border\n(Black)", "Border\n(Mean)"]
    vals_v = [
        [r["v_mouth_zero_dp"] for r in sample_rows],
        [r["v_mouth_mean_dp"] for r in sample_rows],
        [r["v_eye_zero_dp"] for r in sample_rows],
        [r["v_eye_mean_dp"] for r in sample_rows],
        [r["v_border_zero_dp"] for r in sample_rows],
        [r["v_border_mean_dp"] for r in sample_rows],
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=180)
    ax.bar(labels_v, [float(np.mean(v)) for v in vals_v], yerr=[float(np.std(v, ddof=1) / math.sqrt(len(v))) for v in vals_v], capsize=4, color=["#8e44ad", "#bb8fce", "#16a085", "#76d7c4", "#7f8c8d", "#bdc3c7"])
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_ylabel("Mean Probability Drop ± SE (Δp)")
    ax.set_title(f"{visual_name} Spatial Face Occlusion Faithfulness (N={len(sample_rows)})")
    fig.tight_layout()
    fig.savefig(out_dir / "visual_occlusion_effects.png")
    plt.close(fig)

    # 3. Multimodal Modality Ablation Drop (Audio vs Visual Masked)
    models_m = [f"{linear_name}_linear", "PoE_fixed"]
    if "l_drop_a_dp" in sample_rows[0]:
        models_m.append(learnable_name)
    a_drops = [float(np.mean([r["av003_drop_a_dp"] for r in sample_rows])), float(np.mean([r["poe_drop_a_dp"] for r in sample_rows]))]
    v_drops = [float(np.mean([r["av003_drop_v_dp"] for r in sample_rows])), float(np.mean([r["poe_drop_v_dp"] for r in sample_rows]))]
    if "l_drop_a_dp" in sample_rows[0]:
        a_drops.append(float(np.mean([r["l_drop_a_dp"] for r in sample_rows])))
        v_drops.append(float(np.mean([r["l_drop_v_dp"] for r in sample_rows])))
    x = np.arange(len(models_m))
    w = 0.35
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=180)
    ax.bar(x - w / 2, a_drops, w, label="Audio Masked (Δp)", color="#1f77b4")
    ax.bar(x + w / 2, v_drops, w, label="Visual Masked (Δp)", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(models_m)
    ax.set_ylabel("Mean Predicted-Class Prob Drop (Δp)")
    ax.set_title(f"Multimodal Comprehensiveness Across Ablations (N={len(sample_rows)})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "multimodal_faithfulness.png")
    plt.close(fig)


def run_batch_interpretability(
    records: list[dict[str, Any]],
    audio_model: nn.Module,
    visual_model: nn.Module,
    fusion_model: nn.Module | None,
    out_dir: Path,
    device: torch.device,
    batch_size: int = 16,
    seed: int = 2026,
    dataset_name: str = "CREMA-D",
    audio_name: str = "C010",
    visual_name: str = "V004",
    linear_name: str = "AV003",
    learnable_name: str = "Learnable_PoE",
    face_model_path: Path | None = None,
    use_landmark_masks: bool = True,
    ig_steps: int = 0,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    precision = "bf16" if device.type == "cuda" else "fp32"
    rng = random.Random(seed)
    sp_masks_legacy = _spatial_masks_224()
    yunet_detector = None
    if use_landmark_masks and face_model_path and Path(face_model_path).is_file():
        import cv2

        yunet_detector = cv2.FaceDetectorYN.create(str(face_model_path), "", (224, 224), 0.45, 0.3, 5000)
    mean_rgb_u8 = np.rint(np.array(CLIP_MEAN) * 255.0).astype(np.uint8)
    use_bb = getattr(fusion_model, "embed_source", "penult") == "backbone_embed"

    sample_rows: list[dict[str, Any]] = []
    n_total = len(records)

    for start in range(0, n_total, batch_size):
        chunk_recs = records[start : start + batch_size]
        raw_wavs: list[np.ndarray] = []
        norm_wavs: list[np.ndarray] = []
        frames_u8_list: list[np.ndarray] = []
        landmarks_list: list[np.ndarray | None] = []
        fmasks_list: list[Tensor] = []
        ftimes_list: list[Tensor] = []

        for r in chunk_recs:
            with np.load(r["prepared_path"], allow_pickle=False) as d:
                wav = np.array(d["audio"], dtype=np.float32, copy=True)
                raw_wavs.append(wav)
                norm_wavs.append(_normalize_audio_np(wav))
                frames_u8_list.append(_decode_npz_frames(d, r["sample_id"]))
                landmarks_list.append(np.asarray(d["face_landmarks_224"], dtype=np.float32).copy() if "face_landmarks_224" in d else None)
                fmasks_list.append(torch.from_numpy(np.array(d["frame_mask"], dtype=bool, copy=True)))
                ftimes_list.append(torch.from_numpy(np.array(d["frame_times_s"], dtype=np.float32, copy=True)))

        # 1) Original Audio forward + |dL/dx|, |Grad*Input|, and optional t^8 IG saliency
        if use_bb:
            a_logits_orig, _, _, a_penult_orig = _audio_forward_batch(
                audio_model, norm_wavs, device, precision, return_grad=False, return_backbone_embed=True
            )
        else:
            a_logits_orig, a_penult_orig, _ = _audio_forward_batch(audio_model, norm_wavs, device, precision, return_grad=False)
        assert a_penult_orig is not None
        sal_maps = _compute_audio_saliency_maps(audio_model, norm_wavs, device, ig_steps=ig_steps)
        grad_abs = sal_maps["grad_abs"]
        gxi_abs = sal_maps["grad_x_input_abs"]
        ig_abs = sal_maps.get("ig_t8_abs")

        a_probs_orig = a_logits_orig.softmax(dim=-1)
        a_pred = a_logits_orig.argmax(dim=-1)

        # Select pre-registered windows under raw |dL/dx|, |Grad*Input|, and optional t^8 IG
        win_specs = [_select_audio_chunks(w, grad_abs[i, : len(w)].numpy(), rng) for i, w in enumerate(raw_wavs)]
        gxi_specs = [_select_audio_chunks(w, gxi_abs[i, : len(w)].numpy(), random.Random(seed + start + i)) for i, w in enumerate(raw_wavs)]
        ig_specs = (
            [_select_audio_chunks(w, ig_abs[i, : len(w)].numpy(), random.Random(seed + 50000 + start + i)) for i, w in enumerate(raw_wavs)]
            if ig_abs is not None
            else None
        )

        # Run symmetric audio perturbation conditions including Noise(Match) and Noise(Low)
        cond_keys = ["pre_top", "pre_match", "pre_low", "pre_rand", "post_top", "post_match", "noise_top", "noise_match", "noise_low", "gxi_top", "gxi_match"]
        if ig_specs is not None:
            cond_keys.extend(["ig_top", "ig_match"])
        cond_wavs: dict[str, list[np.ndarray]] = {k: [] for k in cond_keys}
        for i, (w, ws, gs) in enumerate(zip(raw_wavs, win_specs, gxi_specs)):
            cond_wavs["pre_top"].append(_apply_audio_cond(w, ws["top"], "prenorm_zero", seed + start + i))
            cond_wavs["pre_match"].append(_apply_audio_cond(w, ws["match"], "prenorm_zero", seed + start + i))
            cond_wavs["pre_low"].append(_apply_audio_cond(w, ws["low"], "prenorm_zero", seed + start + i))
            cond_wavs["pre_rand"].append(_apply_audio_cond(w, ws["rand"], "prenorm_zero", seed + start + i))
            cond_wavs["post_top"].append(_apply_audio_cond(w, ws["top"], "postnorm_zero", seed + start + i))
            cond_wavs["post_match"].append(_apply_audio_cond(w, ws["match"], "postnorm_zero", seed + start + i))
            cond_wavs["noise_top"].append(_apply_audio_cond(w, ws["top"], "energy_matched_noise", seed + start + i))
            cond_wavs["noise_match"].append(_apply_audio_cond(w, ws["match"], "energy_matched_noise", seed + start + i + 10000))
            cond_wavs["noise_low"].append(_apply_audio_cond(w, ws["low"], "energy_matched_noise", seed + start + i + 20000))
            cond_wavs["gxi_top"].append(_apply_audio_cond(w, gs["top"], "prenorm_zero", seed + start + i))
            cond_wavs["gxi_match"].append(_apply_audio_cond(w, gs["match"], "prenorm_zero", seed + start + i))
            if ig_specs is not None:
                igs = ig_specs[i]
                cond_wavs["ig_top"].append(_apply_audio_cond(w, igs["top"], "prenorm_zero", seed + start + i))
                cond_wavs["ig_match"].append(_apply_audio_cond(w, igs["match"], "prenorm_zero", seed + start + i))

        cond_logits_a, cond_pen_a = {}, {}
        for ck, lst in cond_wavs.items():
            if use_bb:
                lg, _, _, bb = _audio_forward_batch(audio_model, lst, device, precision, return_grad=False, return_backbone_embed=True)
                cond_logits_a[ck], cond_pen_a[ck] = lg, bb
            else:
                lg, pn, _ = _audio_forward_batch(audio_model, lst, device, precision, return_grad=False)
                cond_logits_a[ck], cond_pen_a[ck] = lg, pn

        # 2) Visual Original + Temporal & Equal-Area Dynamic Landmark Spatial Occlusions
        v_frames_orig = torch.stack([_visual_normalize_frames(fr) for fr in frames_u8_list], dim=0)
        fmasks = torch.stack(fmasks_list, dim=0)
        ftimes = torch.stack(ftimes_list, dim=0)
        if use_bb:
            v_logits_orig, _, v_penult_orig = _visual_forward_batch(
                visual_model, v_frames_orig, fmasks, ftimes, device, precision, return_backbone_embed=True
            )
        else:
            v_logits_orig, v_penult_orig = _visual_forward_batch(visual_model, v_frames_orig, fmasks, ftimes, device, precision)
        v_probs_orig = v_logits_orig.softmax(dim=-1)
        v_pred = v_logits_orig.argmax(dim=-1)

        with torch.inference_mode(), autocast_context(device, precision):
            if getattr(visual_model, "variant", "v1") in ("v2_marlin", "v3_mae_dfer"):
                seq_emb = visual_model(
                    {"frames": v_frames_orig.to(device), "frame_mask": fmasks.to(device), "frame_times_s": ftimes.to(device)}
                )["sequence"].float().cpu()
            else:
                seq_emb = visual_model.encode_frames({"frames": v_frames_orig.to(device), "frame_mask": fmasks.to(device)}).float().cpu()
        seq_dev = (seq_emb - seq_emb.mean(dim=1, keepdim=True)).norm(dim=-1)
        if seq_dev.shape[1] != fmasks.shape[1]:
            stride = max(1, math.ceil(fmasks.shape[1] / max(1, seq_dev.shape[1])))
            frame_dev = seq_dev.repeat_interleave(stride, dim=1)[:, : fmasks.shape[1]]
        else:
            frame_dev = seq_dev

        temp_top_frames = v_frames_orig.clone()
        temp_rand_frames = v_frames_orig.clone()
        for i in range(len(chunk_recs)):
            valid_idx = torch.where(fmasks[i])[0].tolist()
            k = min(4, len(valid_idx))
            valid_scores = frame_dev[i, valid_idx]
            top_local = torch.topk(valid_scores, k=k).indices.tolist()
            top4 = torch.tensor([valid_idx[idx] for idx in top_local], dtype=torch.long)
            rand4 = torch.tensor(rng.sample(valid_idx, k=k), dtype=torch.long)
            temp_top_frames[i, top4] = 0.0
            temp_rand_frames[i, rand4] = 0.0
        v_lg_ttop, _ = _visual_forward_batch(visual_model, temp_top_frames, fmasks, ftimes, device, precision)
        v_lg_trand, _ = _visual_forward_batch(visual_model, temp_rand_frames, fmasks, ftimes, device, precision)

        sample_sp_masks: list[dict[str, np.ndarray]] = []
        sample_sp_meta: list[dict[str, Any]] = []
        for fr, lm in zip(frames_u8_list, landmarks_list):
            if use_landmark_masks:
                dm, dm_meta = build_landmark_spatial_masks(fr, frame_landmarks_224=lm, yunet_detector=yunet_detector)
            else:
                dm = {k: np.broadcast_to(v[None, :, :], (len(fr), 224, 224)).copy() for k, v in sp_masks_legacy.items()}
                dm_meta = {"landmark_hit_rate": 0.0, "mask_area_px": int(sp_masks_legacy["eye"].sum())}
            sample_sp_masks.append(dm)
            sample_sp_meta.append(dm_meta)

        sp_results: dict[str, tuple[Tensor, Tensor]] = {}
        for region_name in ("eye", "mouth", "border"):
            for fill_name in ("zero", "mean"):
                mod_list = []
                for fr, dm in zip(frames_u8_list, sample_sp_masks):
                    fr_c = fr.copy()
                    rmask = dm[region_name]
                    fr_c[rmask] = 0 if fill_name == "zero" else mean_rgb_u8
                    mod_list.append(_visual_normalize_frames(fr_c))
                if use_bb:
                    vl_sp, _, vbb_sp = _visual_forward_batch(
                        visual_model, torch.stack(mod_list, dim=0), fmasks, ftimes, device, precision, return_backbone_embed=True
                    )
                    sp_results[f"{region_name}_{fill_name}"] = (vl_sp, vbb_sp)
                else:
                    sp_results[f"{region_name}_{fill_name}"] = _visual_forward_batch(
                        visual_model, torch.stack(mod_list, dim=0), fmasks, ftimes, device, precision
                    )

        # 3) Multimodal evaluations: Original, Audio Zeroed, Visual Zeroed, TopAudioOccluded, MouthOccluded
        f_orig = _fusion_predict_from_models(fusion_model, a_logits_orig, v_logits_orig, a_penult_orig, v_penult_orig, device)
        zero_a_log = torch.zeros_like(a_logits_orig)
        zero_a_pen = torch.zeros_like(a_penult_orig)
        zero_v_log = torch.zeros_like(v_logits_orig)
        zero_v_pen = torch.zeros_like(v_penult_orig)
        pa_0 = torch.zeros(len(chunk_recs), dtype=torch.bool)
        pa_1 = torch.ones(len(chunk_recs), dtype=torch.bool)
        f_drop_a = _fusion_predict_from_models(fusion_model, zero_a_log, v_logits_orig, zero_a_pen, v_penult_orig, device, present_a=pa_0, present_v=pa_1)
        f_drop_v = _fusion_predict_from_models(fusion_model, a_logits_orig, zero_v_log, a_penult_orig, zero_v_pen, device, present_a=pa_1, present_v=pa_0)
        f_sub_a = _fusion_predict_from_models(fusion_model, cond_logits_a["pre_top"], v_logits_orig, cond_pen_a["pre_top"], v_penult_orig, device)
        f_sub_v = _fusion_predict_from_models(fusion_model, a_logits_orig, sp_results["mouth_mean"][0], a_penult_orig, sp_results["mouth_mean"][1], device)

        # Record per-sample statistics
        for i, r in enumerate(chunk_recs):
            ap = int(a_pred[i])
            vp = int(v_pred[i])
            ws = win_specs[i]

            def _ad(key: str) -> tuple[float, float, int]:
                pr = cond_logits_a[key][i].softmax(dim=-1)
                dp = float(a_probs_orig[i, ap] - pr[ap])
                dz = float(a_logits_orig[i, ap] - cond_logits_a[key][i, ap])
                fl = int(int(cond_logits_a[key][i].argmax()) != ap)
                return dp, dz, fl

            pre_t_dp, pre_t_dz, pre_t_fl = _ad("pre_top")
            pre_m_dp, pre_m_dz, pre_m_fl = _ad("pre_match")
            pre_l_dp, pre_l_dz, _ = _ad("pre_low")
            pre_r_dp, pre_r_dz, _ = _ad("pre_rand")
            post_t_dp, post_t_dz, _ = _ad("post_top")
            post_m_dp, post_m_dz, _ = _ad("post_match")
            noise_t_dp, noise_t_dz, noise_t_fl = _ad("noise_top")
            noise_m_dp, noise_m_dz, noise_m_fl = _ad("noise_match")
            noise_l_dp, noise_l_dz, _ = _ad("noise_low")
            gxi_t_dp, gxi_t_dz, gxi_t_fl = _ad("gxi_top")
            gxi_m_dp, gxi_m_dz, _ = _ad("gxi_match")
            if ig_specs is not None:
                ig_t_dp, ig_t_dz, ig_t_fl = _ad("ig_top")
                ig_m_dp, ig_m_dz, _ = _ad("ig_match")

            def _vd(lg_tensor: Tensor) -> tuple[float, float, int]:
                pr = lg_tensor[i].softmax(dim=-1)
                return float(v_probs_orig[i, vp] - pr[vp]), float(v_logits_orig[i, vp] - lg_tensor[i, vp]), int(int(lg_tensor[i].argmax()) != vp)

            mz_dp, mz_dz, mz_fl = _vd(sp_results["mouth_zero"][0])
            mm_dp, mm_dz, mm_fl = _vd(sp_results["mouth_mean"][0])
            ez_dp, ez_dz, ez_fl = _vd(sp_results["eye_zero"][0])
            em_dp, em_dz, em_fl = _vd(sp_results["eye_mean"][0])
            bz_dp, bz_dz, bz_fl = _vd(sp_results["border_zero"][0])
            bm_dp, bm_dz, bm_fl = _vd(sp_results["border_mean"][0])
            tt_dp, tt_dz, _ = _vd(v_lg_ttop)
            tr_dp, tr_dz, _ = _vd(v_lg_trand)

            row: dict[str, Any] = {
                "sample_id": r["sample_id"],
                "true_label": int(r["label"]),
                "true_name": r["label_name"],
                "audio_pred": ap,
                "visual_pred": vp,
                "modal_conflict": int(ap != vp),
                "match_rel_rms_diff": ws["match_rel_diff"],
                "top_rms": ws["top_rms"],
                "match_rms": ws["match_rms"],
                "low_rms": ws["low_rms"],
                "a_prenorm_top_dp": pre_t_dp,
                "a_prenorm_top_dz": pre_t_dz,
                "a_prenorm_top_flip": pre_t_fl,
                "a_prenorm_match_dp": pre_m_dp,
                "a_prenorm_match_dz": pre_m_dz,
                "a_prenorm_match_flip": pre_m_fl,
                "a_prenorm_low_dz": pre_l_dz,
                "a_prenorm_rand_dz": pre_r_dz,
                "a_postnorm_top_dz": post_t_dz,
                "a_postnorm_match_dz": post_m_dz,
                "a_noise_top_dp": noise_t_dp,
                "a_noise_top_dz": noise_t_dz,
                "a_noise_top_flip": noise_t_fl,
                "a_noise_match_dp": noise_m_dp,
                "a_noise_match_dz": noise_m_dz,
                "a_noise_match_flip": noise_m_fl,
                "a_noise_low_dz": noise_l_dz,
                "a_gxi_top_dz": gxi_t_dz,
                "a_gxi_top_flip": gxi_t_fl,
                "a_gxi_match_dz": gxi_m_dz,
                "a_gxi_reversed": int((gxi_t_dz > 0.0) and (gxi_t_dz <= gxi_m_dz)),
                "a_conclusion_reversed": int((pre_t_dz > 0.0) and (pre_t_dz <= pre_m_dz)),
                "v_landmark_hit_rate": float(sample_sp_meta[i]["landmark_hit_rate"]),
                "v_mask_area_px": int(sample_sp_meta[i]["mask_area_px"]),
                "v_mouth_zero_dp": mz_dp,
                "v_mouth_zero_flip": mz_fl,
                "v_mouth_mean_dp": mm_dp,
                "v_mouth_mean_flip": mm_fl,
                "v_eye_zero_dp": ez_dp,
                "v_eye_mean_dp": em_dp,
                "v_border_zero_dp": bz_dp,
                "v_border_mean_dp": bm_dp,
                "v_temp_top4_dp": tt_dp,
                "v_temp_rand4_dp": tr_dp,
            }
            if ig_specs is not None:
                row["a_ig_top_dz"] = ig_t_dz
                row["a_ig_top_flip"] = ig_t_fl
                row["a_ig_match_dz"] = ig_m_dz
                row["a_ig_reversed"] = int((ig_t_dz > 0.0) and (ig_t_dz <= ig_m_dz))
            for mkey, pfx in [("av003_probs", "av003"), ("poe_probs", "poe"), ("learnable_probs", "l")]:
                if mkey not in f_orig:
                    continue
                mp = int(f_orig[mkey][i].argmax())
                row[f"{pfx}_pred"] = mp
                row[f"{pfx}_correct"] = int(mp == int(r["label"]))
                row[f"{pfx}_drop_a_dp"] = float(f_orig[mkey][i, mp] - f_drop_a[mkey][i, mp])
                row[f"{pfx}_drop_v_dp"] = float(f_orig[mkey][i, mp] - f_drop_v[mkey][i, mp])
                row[f"{pfx}_sub_a_dp"] = float(f_orig[mkey][i, mp] - f_sub_a[mkey][i, mp])
                row[f"{pfx}_sub_v_dp"] = float(f_orig[mkey][i, mp] - f_sub_v[mkey][i, mp])
            sample_rows.append(row)

        if (start + batch_size) % 256 < batch_size or start + batch_size >= n_total:
            print(f"[interp-batch] Processed {min(n_total, start + batch_size)}/{n_total}", flush=True)

    # Write per-sample CSV
    csv_path = out_dir / "sample_level_effects.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sample_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sample_rows)

    def col(name: str) -> np.ndarray:
        return np.array([r[name] for r in sample_rows], dtype=np.float64)

    strict_mask = col("match_rel_rms_diff") <= 0.15
    dz_top = col("a_prenorm_top_dz")
    dz_match = col("a_prenorm_match_dz")
    dz_low = col("a_prenorm_low_dz")
    dz_noise = col("a_noise_top_dz")
    dz_noise_match = col("a_noise_match_dz")
    dz_noise_low = col("a_noise_low_dz")
    dz_gxi_top = col("a_gxi_top_dz")
    dz_gxi_match = col("a_gxi_match_dz")

    audio_summary: dict[str, Any] = {
        "prenorm_top_dz": _stats_summary(dz_top),
        "prenorm_match_dz": _stats_summary(dz_match),
        "prenorm_low_dz": _stats_summary(dz_low),
        "prenorm_rand_dz": _stats_summary(col("a_prenorm_rand_dz")),
        "postnorm_top_dz": _stats_summary(col("a_postnorm_top_dz")),
        "postnorm_match_dz": _stats_summary(col("a_postnorm_match_dz")),
        "energy_matched_noise_top_dz": _stats_summary(dz_noise),
        "energy_matched_noise_match_dz": _stats_summary(dz_noise_match),
        "energy_matched_noise_low_dz": _stats_summary(dz_noise_low),
        "grad_x_input_top_dz": _stats_summary(dz_gxi_top),
        "grad_x_input_match_dz": _stats_summary(dz_gxi_match),
        "top_zero_pred_flip_rate": float(col("a_prenorm_top_flip").mean()),
        "match_zero_pred_flip_rate": float(col("a_prenorm_match_flip").mean()),
        "noise_top_pred_flip_rate": float(col("a_noise_top_flip").mean()),
        "noise_match_pred_flip_rate": float(col("a_noise_match_flip").mean()),
        "gxi_conclusion_reversal_rate": float(col("a_gxi_reversed").mean()),
        "conclusion_reversal_rate_all": float(col("a_conclusion_reversed").mean()),
        "conclusion_reversal_rate_strict15pct": float(col("a_conclusion_reversed")[strict_mask].mean()) if strict_mask.any() else None,
        "wilcoxon_top_vs_match_all": _wilcoxon_pair(dz_top, dz_match),
        "wilcoxon_top_vs_match_strict15pct": _wilcoxon_pair(dz_top[strict_mask], dz_match[strict_mask]) if strict_mask.any() else None,
        "wilcoxon_top_vs_low": _wilcoxon_pair(dz_top, dz_low),
        "wilcoxon_prenorm_vs_noise_top": _wilcoxon_pair(dz_top, dz_noise),
        "wilcoxon_noise_top_vs_match": _wilcoxon_pair(dz_noise, dz_noise_match),
        "wilcoxon_noise_top_vs_low": _wilcoxon_pair(dz_noise, dz_noise_low),
        "wilcoxon_gxi_top_vs_match": _wilcoxon_pair(dz_gxi_top, dz_gxi_match),
        "spearman_rms_vs_zero_dz": float(stats.spearmanr(col("top_rms"), dz_top).statistic),
    }
    if "a_ig_top_dz" in sample_rows[0]:
        dz_ig_top = col("a_ig_top_dz")
        dz_ig_match = col("a_ig_match_dz")
        audio_summary.update(
            {
                "ig_steps": int(ig_steps),
                "ig_t8_top_dz": _stats_summary(dz_ig_top),
                "ig_t8_match_dz": _stats_summary(dz_ig_match),
                "ig_t8_reversal_rate": float(col("a_ig_reversed").mean()),
                "wilcoxon_ig_t8_top_vs_match": _wilcoxon_pair(dz_ig_top, dz_ig_match),
            }
        )

    summary: dict[str, Any] = {
        "n_samples": len(sample_rows),
        "n_strict_energy_matched_15pct": int(strict_mask.sum()),
        "use_landmark_masks": bool(use_landmark_masks),
        "audio_3a": audio_summary,
        "visual_3b": {
            "landmark_hit_rate_mean": float(col("v_landmark_hit_rate").mean()),
            "mask_area_px": int(col("v_mask_area_px").mean()),
            "mouth_zero_dp": _stats_summary(col("v_mouth_zero_dp")),
            "mouth_mean_dp": _stats_summary(col("v_mouth_mean_dp")),
            "eye_zero_dp": _stats_summary(col("v_eye_zero_dp")),
            "eye_mean_dp": _stats_summary(col("v_eye_mean_dp")),
            "border_zero_dp": _stats_summary(col("v_border_zero_dp")),
            "border_mean_dp": _stats_summary(col("v_border_mean_dp")),
            "temp_top4_dp": _stats_summary(col("v_temp_top4_dp")),
            "temp_rand4_dp": _stats_summary(col("v_temp_rand4_dp")),
            "mouth_zero_flip_rate": float(col("v_mouth_zero_flip").mean()),
            "mouth_mean_flip_rate": float(col("v_mouth_mean_flip").mean()),
            "wilcoxon_mouth_vs_border_meanfill": _wilcoxon_pair(col("v_mouth_mean_dp"), col("v_border_mean_dp")),
            "wilcoxon_eye_vs_border_meanfill": _wilcoxon_pair(col("v_eye_mean_dp"), col("v_border_mean_dp")),
            "wilcoxon_mouth_vs_eye_meanfill": _wilcoxon_pair(col("v_mouth_mean_dp"), col("v_eye_mean_dp")),
            "wilcoxon_zero_vs_mean_border_artifact": _wilcoxon_pair(col("v_border_zero_dp"), col("v_border_mean_dp")),
            "wilcoxon_temp_top4_vs_rand4": _wilcoxon_pair(col("v_temp_top4_dp"), col("v_temp_rand4_dp")),
        },
        "multimodal_3c": {},
    }

    conflict_mask = col("modal_conflict") == 1
    agree_mask = ~conflict_mask
    mm: dict[str, Any] = {
        "n_conflict": int(conflict_mask.sum()),
        "n_agree": int(agree_mask.sum()),
    }
    y_true_arr = col("true_label").astype(np.int64)
    num_cls = int(max(len(np.unique(y_true_arr)), int(y_true_arr.max()) + 1)) if len(y_true_arr) else NUM_CLASSES
    for pfx in ("av003", "poe", "l"):
        if f"{pfx}_correct" not in sample_rows[0]:
            continue
        p_arr = col(f"{pfx}_pred").astype(np.int64)
        uar_all, f1_all = _safe_uar_f1(y_true_arr, p_arr, num_cls)
        uar_conf, _ = _safe_uar_f1(y_true_arr[conflict_mask], p_arr[conflict_mask], num_cls) if conflict_mask.any() else (None, None)
        uar_agr, _ = _safe_uar_f1(y_true_arr[agree_mask], p_arr[agree_mask], num_cls) if agree_mask.any() else (None, None)
        mm[pfx] = {
            "acc_all": float(col(f"{pfx}_correct").mean()),
            "acc_conflict": float(col(f"{pfx}_correct")[conflict_mask].mean()) if conflict_mask.any() else None,
            "acc_agree": float(col(f"{pfx}_correct")[agree_mask].mean()) if agree_mask.any() else None,
            "uar_all": uar_all,
            "uar_conflict": uar_conf,
            "uar_agree": uar_agr,
            "macro_f1_all": f1_all,
            "drop_audio_dp": _stats_summary(col(f"{pfx}_drop_a_dp")),
            "drop_visual_dp": _stats_summary(col(f"{pfx}_drop_v_dp")),
            "sub_audio_chunk_dp": _stats_summary(col(f"{pfx}_sub_a_dp")),
            "sub_visual_mouth_dp": _stats_summary(col(f"{pfx}_sub_v_dp")),
        }
    if "l" in mm:
        mm["wilcoxon_learnable_vs_av003_drop_a"] = _wilcoxon_pair(col("l_drop_a_dp"), col("av003_drop_a_dp"))
        mm["wilcoxon_learnable_vs_av003_drop_v"] = _wilcoxon_pair(col("l_drop_v_dp"), col("av003_drop_v_dp"))
    summary["multimodal_3c"] = mm

    cfm.write_json(out_dir / "interpretability_summary.json", summary)
    _plot_summary_figures(
        out_dir,
        sample_rows,
        visual_name=visual_name,
        linear_name=linear_name,
        learnable_name=learnable_name,
    )

    md_lines = [
        f"# {dataset_name} Full-Validation Interpretability Audit (N={len(sample_rows)})\n",
        f"## 3A. Audio Energy Confounding (WavLM {audio_name})",
        f"- Strict Energy-Matched (|dRMS|/RMS <= 15%) pairs: **{summary['n_strict_energy_matched_15pct']}/{len(sample_rows)}**",
        f"- Naive |dL/dx| conclusion reversal rate (Zero(Top) <= Zero(Match) while Zero(Top) > 0): **{summary['audio_3a']['conclusion_reversal_rate_all']*100:.2f}%** (strict subset: **{(summary['audio_3a']['conclusion_reversal_rate_strict15pct'] or 0)*100:.2f}%**)",
        f"- |Grad x Input| reversal rate: **{summary['audio_3a']['gxi_conclusion_reversal_rate']*100:.2f}%** (Wilcoxon Top vs Match: p = **{summary['audio_3a']['wilcoxon_gxi_top_vs_match']['p_value']:.3e}**)",
        f"- Wilcoxon Zero(Top) vs Zero(Match): p = **{summary['audio_3a']['wilcoxon_top_vs_match_all']['p_value']:.3e}**, Zero(Top) vs Noise(Top): p = **{summary['audio_3a']['wilcoxon_prenorm_vs_noise_top']['p_value']:.3e}**",
        f"- Wilcoxon Noise(Top) vs Noise(Match): p = **{summary['audio_3a']['wilcoxon_noise_top_vs_match']['p_value']:.3e}**, Noise(Top) vs Noise(Low): p = **{summary['audio_3a']['wilcoxon_noise_top_vs_low']['p_value']:.3e}**\n",
        "| Perturbation Condition | Mean Δz | SD | Median Δz | Pred Flip % |",
        "|---|---:|---:|---:|---:|",
        f"| Pre-Norm Zero (Top Saliency, |dL/dx|) | {dz_top.mean():.4f} | {dz_top.std(ddof=1):.4f} | {np.median(dz_top):.4f} | {summary['audio_3a']['top_zero_pred_flip_rate']*100:.2f}% |",
        f"| Pre-Norm Zero (Energy-Matched Control) | {dz_match.mean():.4f} | {dz_match.std(ddof=1):.4f} | {np.median(dz_match):.4f} | {summary['audio_3a']['match_zero_pred_flip_rate']*100:.2f}% |",
        f"| Pre-Norm Zero (Low-Energy Control) | {dz_low.mean():.4f} | {dz_low.std(ddof=1):.4f} | {np.median(dz_low):.4f} | - |",
        f"| RMS-Matched Gaussian Noise (Top Saliency) | {dz_noise.mean():.4f} | {dz_noise.std(ddof=1):.4f} | {np.median(dz_noise):.4f} | {summary['audio_3a']['noise_top_pred_flip_rate']*100:.2f}% |",
        f"| RMS-Matched Gaussian Noise (Matched Control) | {dz_noise_match.mean():.4f} | {dz_noise_match.std(ddof=1):.4f} | {np.median(dz_noise_match):.4f} | {summary['audio_3a']['noise_match_pred_flip_rate']*100:.2f}% |",
        f"| RMS-Matched Gaussian Noise (Low-Energy Control) | {dz_noise_low.mean():.4f} | {dz_noise_low.std(ddof=1):.4f} | {np.median(dz_noise_low):.4f} | - |",
        f"| Pre-Norm Zero (Top, |Grad x Input|) | {dz_gxi_top.mean():.4f} | {dz_gxi_top.std(ddof=1):.4f} | {np.median(dz_gxi_top):.4f} | {float(col('a_gxi_top_flip').mean())*100:.2f}% |",
        f"| Pre-Norm Zero (Match, |Grad x Input|) | {dz_gxi_match.mean():.4f} | {dz_gxi_match.std(ddof=1):.4f} | {np.median(dz_gxi_match):.4f} | - |",
    ]
    if "ig_t8_top_dz" in summary["audio_3a"]:
        dz_it = col("a_ig_top_dz")
        dz_im = col("a_ig_match_dz")
        md_lines.extend(
            [
                f"| Pre-Norm Zero (Top, t^8 IG {ig_steps}-step) | {dz_it.mean():.4f} | {dz_it.std(ddof=1):.4f} | {np.median(dz_it):.4f} | {float(col('a_ig_top_flip').mean())*100:.2f}% |",
                f"| Pre-Norm Zero (Match, t^8 IG {ig_steps}-step) | {dz_im.mean():.4f} | {dz_im.std(ddof=1):.4f} | {np.median(dz_im):.4f} | - |",
            ]
        )
    md_lines.extend(
        [
            "",
            f"## 3B. Visual Occlusion Faithfulness ({visual_name})",
            f"- Equal-area mask px: **{summary['visual_3b']['mask_area_px']}**, mean landmark hit rate: **{summary['visual_3b']['landmark_hit_rate_mean']*100:.1f}%**",
            f"- Wilcoxon Mouth vs Border (CLIP-Mean Fill): p = **{summary['visual_3b']['wilcoxon_mouth_vs_border_meanfill']['p_value']:.3e}**",
            f"- Wilcoxon Eye vs Border (CLIP-Mean Fill): p = **{summary['visual_3b']['wilcoxon_eye_vs_border_meanfill']['p_value']:.3e}**",
            f"- Wilcoxon Mouth vs Eye (CLIP-Mean Fill): p = **{summary['visual_3b']['wilcoxon_mouth_vs_eye_meanfill']['p_value']:.3e}**",
            f"- Wilcoxon Zero-Black vs CLIP-Mean Border Artifact: p = **{summary['visual_3b']['wilcoxon_zero_vs_mean_border_artifact']['p_value']:.3e}**",
            f"- Wilcoxon Temporal Top-4 vs Random-4 Frames: p = **{summary['visual_3b']['wilcoxon_temp_top4_vs_rand4']['p_value']:.3e}**\n",
            "## 3C. Multimodal Faithfulness & Conflict Resolution",
            f"- Conflict subset ({audio_name} != {visual_name}): **{mm['n_conflict']}/{len(sample_rows)}**",
        ]
    )
    pfx_labels = {"av003": f"{linear_name}_linear", "poe": "poe_fixed", "l": learnable_name}
    for pfx in ("av003", "poe", "l"):
        if pfx in mm:
            m = mm[pfx]
            md_lines.append(
                f"- **{pfx_labels[pfx]}**: UAR={m['uar_all']*100:.2f}% (conf={(m['uar_conflict'] or 0)*100:.2f}%), "
                f"Acc={m['acc_all']*100:.2f}% (conf={(m['acc_conflict'] or 0)*100:.2f}%), "
                f"DropAudio={m['drop_audio_dp']['mean']:.4f}, DropVisual={m['drop_visual_dp']['mean']:.4f}, "
                f"SubAudioChunk={m['sub_audio_chunk_dp']['mean']:.4f}, SubVisualMouth={m['sub_visual_mouth_dp']['mean']:.4f}"
            )
    (out_dir / "interpretability_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


class JointCalibratorAdapter(nn.Module):
    """Wrap NeutralCalibratedPoeHead so JointCrossModalPoeNet integrates with XAI drop tests."""

    def __init__(self, calibrator: nn.Module) -> None:
        super().__init__()
        self.calibrator = calibrator

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        pa = batch["audio_penult"].abs().sum(dim=-1) > 1e-8
        pv = batch["visual_penult"].abs().sum(dim=-1) > 1e-8
        return self.calibrator(batch["audio_logits"], batch["visual_logits"], present_a=pa, present_v=pv)


class B1FusionAdapter(nn.Module):
    """Wrap frozen-Stage-1 DynamicQCalPoeNet / Stage-2 OOF model for unified XAI and robustness APIs."""

    def __init__(self, core: nn.Module, embed_source: str = "backbone_embed") -> None:
        super().__init__()
        self.core = core
        self.embed_source = str(embed_source)
        self.is_b1 = True
        self.supports_presence = True

    def forward(
        self,
        batch: dict[str, Tensor],
        present_a: Tensor | None = None,
        present_v: Tensor | None = None,
    ) -> dict[str, Tensor]:
        la = batch["logits_a"] if "logits_a" in batch else batch["audio_logits"]
        lv = batch["logits_v"] if "logits_v" in batch else batch["visual_logits"]
        pa = batch["penult_a"] if "penult_a" in batch else batch["audio_penult"]
        pv = batch["penult_v"] if "penult_v" in batch else batch["visual_penult"]
        return self.core(
            {"logits_a": la, "logits_v": lv, "penult_a": pa, "penult_v": pv},
            present_a=present_a,
            present_v=present_v,
        )


def _load_stage1_branch_ckpt(ckpt_path: Path, device: torch.device) -> nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ckpt.get("metadata", ckpt)
    mcfg = dict(meta["config"]["model"])
    mcfg["local_files_only"] = True
    model = build_model(mcfg, len(meta["classes"]))
    state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt["model_state_dict"]
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def _load_b1_fusion_adapter(b1_ckpt: Path, device: torch.device) -> B1FusionAdapter:
    from avemotion.dynamic_oof_fusion import build_stage2_oof_model

    ck = torch.load(b1_ckpt, map_location="cpu", weights_only=False)
    core = build_stage2_oof_model(
        ck["arch"],
        audio_dim=int(ck["audio_dim"]),
        visual_dim=int(ck["visual_dim"]),
        num_classes=int(ck["num_classes"]),
        **ck["config"],
    )
    core.load_state_dict(ck["state_dict"], strict=True)
    core.to(device).eval()
    return B1FusionAdapter(core, embed_source=ck.get("embed_source", "backbone_embed")).to(device).eval()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--partition", default="val", choices=["val", "train"])
    p.add_argument("--manifest", default=None)
    p.add_argument("--splits", default=None)
    p.add_argument("--runs-root", default="/root/autodl-tmp/ser-runs/CREMA-D")
    p.add_argument("--fusion-candidate", default=None)
    p.add_argument("--fusion-ckpt", default=None)
    p.add_argument("--joint-ckpt", default=None)
    p.add_argument("--b1-ckpt", default=None)
    p.add_argument("--audio-ckpt", default=None)
    p.add_argument("--visual-ckpt", default=None)
    p.add_argument("--visual-name", default="V004")
    p.add_argument("--learnable-name", default="Learnable_PoE")
    p.add_argument("--dataset-name", default="CREMA-D")
    p.add_argument("--output-dir", default="/root/autodl-tmp/ser-runs/CREMA-D/interpretability_batch_fold0")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--face-model", default="weights/face_detection_yunet_2023mar.onnx")
    p.add_argument("--ig-steps", type=int, default=16)
    p.add_argument("--no-landmark-masks", action="store_true")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    vis_name = args.visual_name
    lrn_name = args.learnable_name
    if args.b1_ckpt:
        bck = torch.load(args.b1_ckpt, map_location="cpu", weights_only=False)
        a_path = Path(args.audio_ckpt or bck["audio_ckpt"])
        v_path = Path(args.visual_ckpt or bck["visual_ckpt"])
        paths = cfm.resolve_crema_paths(args.manifest, args.splits, args.runs_root)
        by_id, _, fspec = load_protocol(paths["manifest"], paths["splits"], args.fold)
        recs = [by_id[sid] for sid in fspec[args.partition]]
        if args.max_samples > 0:
            recs = recs[: args.max_samples]
        audio_model = _load_stage1_branch_ckpt(a_path, device)
        visual_model = _load_stage1_branch_ckpt(v_path, device)
        fusion_model = _load_b1_fusion_adapter(Path(args.b1_ckpt), device)
        if args.visual_name == "V004":
            vis_name = "V002_MARLIN"
        if args.learnable_name == "Learnable_PoE":
            lrn_name = "DynamicQCalPoe"
    elif args.joint_ckpt:
        from avemotion.joint_and_oof_fusion import JointCrossModalPoeNet

        ckpt = torch.load(args.joint_ckpt, map_location="cpu", weights_only=True)
        cfg = ckpt["metadata"]["config"]
        m = cfg["fusion"]
        manifest_p = args.manifest
        splits_p = args.splits
        if not manifest_p or not splits_p:
            paths = cfm.resolve_crema_paths(args.manifest, args.splits, args.runs_root)
            manifest_p, splits_p = paths["manifest"], paths["splits"]
        by_id, split, fspec = load_protocol(manifest_p, splits_p, args.fold)
        recs = [by_id[sid] for sid in fspec[args.partition]]
        if args.max_samples > 0:
            recs = recs[: args.max_samples]
        joint = JointCrossModalPoeNet(
            audio_cfg=cfg["audio_model"],
            visual_cfg=cfg["visual_model"],
            num_classes=len(split["classes"]),
            fusion_dim=int(m["dim"]),
            fusion_heads=int(m["heads"]),
            fusion_layers=int(m["layers"]),
            fusion_dropout=float(m["dropout"]),
            cm_max_delta=float(m["cm_max_delta"]),
            use_sample_gate=bool(m["use_sample_gate"]),
            class_specific_weights=bool(m.get("class_specific_weights", True)),
        )
        joint.load_state_dict(ckpt["state_dict"], strict=True)
        joint.to(device).eval()
        audio_model = joint.audio_branch
        visual_model = joint.visual_branch
        fusion_model = JointCalibratorAdapter(joint.fusion.calibrator).to(device).eval()
    else:
        paths = cfm.resolve_crema_paths(args.manifest, args.splits, args.runs_root)
        by_id, _, fspec = load_protocol(paths["manifest"], paths["splits"], args.fold)
        recs = [by_id[sid] for sid in fspec[args.partition]]
        if args.max_samples > 0:
            recs = recs[: args.max_samples]

        a_ckpt = cfm.parent_ckpt_path(paths["runs_root"], "audio", args.fold)
        v_ckpt = cfm.parent_ckpt_path(paths["runs_root"], "visual", args.fold)
        audio_model, _ = cfm._load_parent_model(a_ckpt, device)
        visual_model, _ = cfm._load_parent_model(v_ckpt, device)

        fusion_model = None
        if args.fusion_ckpt and args.fusion_candidate:
            fck = torch.load(args.fusion_ckpt, map_location="cpu", weights_only=True)
            fusion_model = cfm.build_candidate_model(args.fusion_candidate, cfm.CANDIDATE_SPECS[args.fusion_candidate]["model_kwargs"])
            fusion_model.load_state_dict(fck["state_dict"], strict=True)
            fusion_model.to(device).eval()

    face_model_p = Path(args.face_model) if args.face_model else None
    summ = run_batch_interpretability(
        recs,
        audio_model,
        visual_model,
        fusion_model,
        Path(args.output_dir),
        device,
        batch_size=args.batch_size,
        seed=args.seed,
        dataset_name=args.dataset_name,
        visual_name=vis_name,
        learnable_name=lrn_name,
        face_model_path=face_model_p,
        use_landmark_masks=not args.no_landmark_masks,
        ig_steps=args.ig_steps,
    )
    print(json.dumps({k: summ[k] for k in ("n_samples", "n_strict_energy_matched_15pct")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
