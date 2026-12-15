"""IEMOCAP interpretability, dual-dataset AV misalignment/shuffle robustness, cross-corpus eval, and real replay trace export."""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

if os.path.exists("/root/autodl-tmp/ser-cache/huggingface"):
    os.environ["HF_HOME"] = "/root/autodl-tmp/ser-cache/huggingface"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from avemotion.metrics import classification_metrics  # noqa: E402
from avemotion.models import masked_mean  # noqa: E402
from avemotion.train import autocast_context, load_protocol  # noqa: E402
import crema_fusion_minimal as cfm  # noqa: E402
import crema_interpretability_batch as cib  # noqa: E402
import iemocap_minimal_pipeline as imp  # noqa: E402

CREMA_CLASSES = list(cfm.CLASSES)  # ["ang", "dis", "fea", "hap", "neu", "sad"]
IEMO_CLASSES = list(imp.IEMO_CLASSES)  # ["ang", "hap", "neu", "sad"]
SHARED_CLASSES = ["ang", "hap", "neu", "sad"]
CREMA_TO_SHARED_IDX = [0, 3, 4, 5]  # ang, hap, neu, sad inside 6-class CREMA logits


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, Any]:
    """Exact binomial McNemar comparison: b = a right & b wrong; c = a wrong & b right."""
    ca = pred_a == y_true
    cb = pred_b == y_true
    b = int(np.sum(ca & (~cb)))
    c = int(np.sum((~ca) & cb))
    n = b + c
    p = float(binomtest(min(b, c), n, 0.5).pvalue) if n > 0 else 1.0
    return {"b_ours_only": b, "c_other_only": c, "discordant": n, "p": p}


def eval_calibrated_poe(
    fusion_model: nn.Module,
    a_logits: torch.Tensor,
    v_logits: torch.Tensor,
    a_penult: torch.Tensor,
    v_penult: torch.Tensor,
    device: torch.device,
    wa_bounds: tuple[float, float],
    ka: float = 1.0,
    kv: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Evaluate Calibrated PoE fusion (handles legacy bounded heads and NeutralCalibratedPoeHead)."""
    fusion_model.eval()
    with torch.inference_mode():
        al = a_logits.float().to(device)
        vl = v_logits.float().to(device)
        ap = a_penult.float().to(device)
        vp = v_penult.float().to(device)

        if getattr(fusion_model, "is_b1", False):
            pa_t = torch.full((al.shape[0],), ka > 0.5, dtype=torch.bool, device=device)
            pv_t = torch.full((vl.shape[0],), kv > 0.5, dtype=torch.bool, device=device)
            raw = fusion_model(
                {"logits_a": al, "logits_v": vl, "penult_a": ap, "penult_v": vp},
                present_a=pa_t,
                present_v=pv_t,
            )
            logits = raw["logits"].float()
            anchor = raw.get("anchor_logits", logits).float()
            wa_t = raw.get("wa", torch.full((al.shape[0], 1), 0.5, device=device)).float()
            wv_t = raw.get("wv", torch.full((vl.shape[0], 1), 0.5, device=device)).float()
            share_a = (wa_t / (wa_t + wv_t).clamp_min(1e-8)).detach().cpu().mean(dim=0)
            ta_t = raw.get("ta", torch.ones((al.shape[0], 1), device=device)).detach().float().cpu().mean()
            tv_t = raw.get("tv", torch.ones((vl.shape[0], 1), device=device)).detach().float().cpu().mean()
            res_b1: dict[str, torch.Tensor] = {
                "logits": logits.cpu(),
                "probs": logits.softmax(dim=-1).cpu(),
                "anchor_probs": anchor.softmax(dim=-1).cpu(),
                "delta_logits": (logits - anchor).cpu(),
                "wa": share_a,
                "tv": tv_t,
                "tau": ta_t,
            }
            for opt_k in ("qa", "qv", "s_av"):
                if opt_k in raw:
                    res_b1[opt_k] = raw[opt_k].detach().float().cpu()
            return res_b1

        cal_mod = getattr(fusion_model, "calibrator", None)
        if cal_mod is not None:
            pa_t = torch.full((al.shape[0],), ka > 0.5, dtype=torch.bool, device=device)
            pv_t = torch.full((vl.shape[0],), kv > 0.5, dtype=torch.bool, device=device)
            cal_out = cal_mod(al, vl, present_a=pa_t, present_v=pv_t)
            logits = cal_out["logits"].float()
            wa_t, wv_t, ta_t, tv_t = cal_mod.effective_weights()
            share_a = (wa_t / (wa_t + wv_t).clamp_min(1e-8)).detach().cpu()
            return {
                "logits": logits.cpu(),
                "probs": logits.softmax(dim=-1).cpu(),
                "anchor_probs": logits.softmax(dim=-1).cpu(),
                "delta_logits": torch.zeros_like(logits).cpu(),
                "wa": share_a,
                "tv": tv_t.detach().float().cpu(),
                "tau": ta_t.detach().float().cpu(),
            }

        wa_lo, wa_hi = wa_bounds
        if ka == 1.0 and kv == 1.0:
            raw = fusion_model(
                {
                    "audio_logits": al,
                    "visual_logits": vl,
                    "audio_penult": ap,
                    "visual_penult": vp,
                }
            )
            logits = raw["logits"].float()

        tv = 1.0 + 1.5 * torch.sigmoid(fusion_model.s_tv)
        log_pa = F.log_softmax(al, dim=-1)
        log_pv = F.log_softmax(vl / tv, dim=-1)
        wa = wa_lo + (wa_hi - wa_lo) * torch.sigmoid(fusion_model.s_a)
        wv = 1.0 - wa
        tau = 0.7 + 0.6 * torch.sigmoid(fusion_model.log_tau)
        ka_t = torch.full((al.shape[0], 1), float(ka), device=device)
        kv_t = torch.full((al.shape[0], 1), float(kv), device=device)
        scale = 1.0 / (ka_t * wa + kv_t * wv).clamp_min(1e-6)
        anchor = tau * scale * (ka_t * wa * log_pa + kv_t * wv * log_pv) + fusion_model.class_bias

        if ka != 1.0 or kv != 1.0:
            za = fusion_model.a_enc(ap) * ka_t
            zv = fusion_model.v_enc(vp) * kv_t
            cross = torch.cat([za, zv, za * zv, za - zv], dim=-1)
            delta = fusion_model.max_delta * torch.tanh(fusion_model.delta_head(cross)) * (ka_t * kv_t)
            logits = (anchor + delta).float()
        else:
            delta = logits - anchor

    return {
        "logits": logits.cpu(),
        "probs": logits.softmax(dim=-1).cpu(),
        "anchor_probs": anchor.softmax(dim=-1).cpu(),
        "delta_logits": delta.cpu(),
        "wa": wa.squeeze(0).float().cpu(),
        "tv": tv.squeeze().float().cpu(),
        "tau": tau.squeeze().float().cpu(),
    }


def _baseline_probs_from_logits(a_logits: torch.Tensor, v_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pa = a_logits.float().softmax(dim=-1)
    pv = v_logits.float().softmax(dim=-1)
    linear = 0.6 * pa + 0.4 * pv
    poe = (0.6 * pa.clamp_min(1e-12).log() + 0.4 * pv.clamp_min(1e-12).log()).softmax(dim=-1)
    return pa, pv, linear, poe


def _pick_embeds(cache: dict[str, Any], fusion_model: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    if getattr(fusion_model, "embed_source", "penult") == "backbone_embed" and "audio_bb" in cache and "visual_bb" in cache:
        return cache["audio_bb"], cache["visual_bb"]
    return cache["audio_penult"], cache["visual_penult"]


@torch.inference_mode()
def extract_clean_val_cache(
    records: list[dict[str, Any]],
    audio_model: nn.Module,
    visual_model: nn.Module,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run one clean pass over validation NPZs to cache raw arrays + clean logits/penults/backbone_embeds/seq embeddings."""
    precision = "bf16" if device.type == "cuda" else "fp32"
    n_total = len(records)
    raw_wavs: list[np.ndarray] = []
    fmasks_all: list[torch.Tensor] = []
    ftimes_all: list[torch.Tensor] = []
    seq_emb_all: list[torch.Tensor] = []
    a_logits_all, a_penult_all, a_bb_all = [], [], []
    v_logits_all, v_penult_all, v_bb_all = [], [], []
    vis_variant = getattr(visual_model, "variant", "v1")

    for start in range(0, n_total, batch_size):
        chunk = records[start:start + batch_size]
        wavs_norm: list[np.ndarray] = []
        frames_list: list[torch.Tensor] = []
        masks_list: list[torch.Tensor] = []
        times_list: list[torch.Tensor] = []
        for r in chunk:
            with np.load(r["prepared_path"], allow_pickle=False) as d:
                wav = np.asarray(d["audio"], dtype=np.float32).copy()
                frames_u8 = cib._decode_npz_frames(d, r["sample_id"])
                fmask = torch.from_numpy(np.asarray(d["frame_mask"], dtype=bool).copy())
                ftimes = torch.from_numpy(np.asarray(d["frame_times_s"], dtype=np.float32).copy())
            raw_wavs.append(wav)
            wavs_norm.append(cib._normalize_audio_np(wav))
            frames_list.append(cib._visual_normalize_frames(frames_u8))
            masks_list.append(fmask)
            times_list.append(ftimes)

        al, ap, _, abb = cib._audio_forward_batch(
            audio_model, wavs_norm, device, precision, return_grad=False, return_backbone_embed=True
        )
        a_logits_all.append(al)
        assert ap is not None and abb is not None
        a_penult_all.append(ap)
        a_bb_all.append(abb)

        f_t = torch.stack(frames_list, dim=0)
        m_t = torch.stack(masks_list, dim=0)
        t_t = torch.stack(times_list, dim=0)
        fmasks_all.append(m_t)
        ftimes_all.append(t_t)

        batch_v = {
            "frames": f_t.to(device, non_blocking=True),
            "frame_mask": m_t.to(device, non_blocking=True),
            "frame_times_s": t_t.to(device, non_blocking=True),
        }
        with autocast_context(device, precision):
            if vis_variant in {"v2_marlin", "v3_mae_dfer"}:
                out_v = visual_model(batch_v)
                seq_emb_all.append(out_v["sequence"].float().cpu())
                v_pen = out_v["penult"].float().cpu()
                v_log = out_v["logits"].float().cpu()
                v_bb = out_v.get("backbone_embed", out_v["penult"]).float().cpu()
            else:
                seq = visual_model.encode_frames(batch_v)
                seq_emb_all.append(seq.float().cpu())
                v_bb = masked_mean(seq, batch_v["frame_mask"]).float().cpu()
                seq_t = visual_model.temporal(seq, batch_v["frame_mask"], batch_v["frame_times_s"]) if vis_variant == "v1" else seq
                pooled = masked_mean(seq_t, batch_v["frame_mask"])
                v_pen = visual_model.classifier[:3](pooled).float().cpu()
                v_log = visual_model.classifier(pooled).float().cpu()
        v_penult_all.append(v_pen)
        v_logits_all.append(v_log)
        v_bb_all.append(v_bb)

    return {
        "sample_ids": [r["sample_id"] for r in records],
        "labels": np.array([int(r["label"]) for r in records], dtype=np.int64),
        "raw_wavs": raw_wavs,
        "frame_masks": torch.cat(fmasks_all, dim=0),
        "frame_times": torch.cat(ftimes_all, dim=0),
        "visual_seq_emb": torch.cat(seq_emb_all, dim=0),
        "audio_logits": torch.cat(a_logits_all, dim=0),
        "audio_penult": torch.cat(a_penult_all, dim=0),
        "audio_bb": torch.cat(a_bb_all, dim=0),
        "visual_logits": torch.cat(v_logits_all, dim=0),
        "visual_penult": torch.cat(v_penult_all, dim=0),
        "visual_bb": torch.cat(v_bb_all, dim=0),
    }


@torch.inference_mode()
def forward_audio_from_wavs(
    audio_model: nn.Module,
    wavs: list[np.ndarray],
    device: torch.device,
    batch_size: int = 16,
    return_backbone_embed: bool = False,
) -> tuple[torch.Tensor, ...]:
    precision = "bf16" if device.type == "cuda" else "fp32"
    logits_l, penult_l, bb_l = [], [], []
    for start in range(0, len(wavs), batch_size):
        norms = [cib._normalize_audio_np(w) for w in wavs[start:start + batch_size]]
        al, ap, _, abb = cib._audio_forward_batch(
            audio_model, norms, device, precision, return_grad=False, return_backbone_embed=True
        )
        logits_l.append(al)
        assert ap is not None and abb is not None
        penult_l.append(ap)
        bb_l.append(abb)
    if return_backbone_embed:
        return torch.cat(logits_l, dim=0), torch.cat(penult_l, dim=0), torch.cat(bb_l, dim=0)
    return torch.cat(logits_l, dim=0), torch.cat(penult_l, dim=0)


def perturb_waveform_snr(wav: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add stationary Gaussian noise calibrated to a target utterance SNR in dB."""
    sig_rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2) + 1e-12))
    noise_rms = sig_rms / (10.0 ** (float(snr_db) / 20.0))
    noise = rng.standard_normal(len(wav)).astype(np.float32) * noise_rms
    return (wav + noise).astype(np.float32)


@torch.inference_mode()
def forward_visual_perturbed_from_records(
    records: list[dict[str, Any]],
    visual_model: nn.Module,
    mode: str,
    device: torch.device,
    batch_size: int = 16,
    rng: np.random.Generator | None = None,
    noise_sigma: float = 0.35,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Perturb raw valid normalized video frames in mini-batches and forward through full visual backbone."""
    rng = rng if rng is not None else np.random.default_rng(2026)
    precision = "bf16" if device.type == "cuda" else "fp32"
    logits_l, pen_l, bb_l = [], [], []
    for start in range(0, len(records), batch_size):
        chunk = records[start:start + batch_size]
        f_list, m_list, t_list = [], [], []
        for r in chunk:
            with np.load(r["prepared_path"], allow_pickle=False) as d:
                frames_u8 = cib._decode_npz_frames(d, r["sample_id"])
                fmask = torch.from_numpy(np.asarray(d["frame_mask"], dtype=bool).copy())
                ftimes = torch.from_numpy(np.asarray(d["frame_times_s"], dtype=np.float32).copy())
            f_norm = cib._visual_normalize_frames(frames_u8)
            idx = np.flatnonzero(fmask.numpy())
            if len(idx) > 1 and mode in {"frame_shuffle", "frame_reverse", "frame_roll_50pct"}:
                if mode == "frame_shuffle":
                    perm = idx.copy()
                    rng.shuffle(perm)
                elif mode == "frame_reverse":
                    perm = idx[::-1].copy()
                else:
                    perm = np.roll(idx, max(1, len(idx) // 2))
                f_norm[idx] = f_norm[perm]
            elif mode == "gaussian_noise" and len(idx) > 0:
                eps = torch.from_numpy(rng.standard_normal(f_norm[idx].shape).astype(np.float32)) * float(noise_sigma)
                f_norm[idx] = f_norm[idx] + eps
            f_list.append(f_norm)
            m_list.append(fmask)
            t_list.append(ftimes)
        vl, vp, vbb = cib._visual_forward_batch(
            visual_model,
            torch.stack(f_list, dim=0),
            torch.stack(m_list, dim=0),
            torch.stack(t_list, dim=0),
            device,
            precision,
            return_backbone_embed=True,
        )
        logits_l.append(vl)
        pen_l.append(vp)
        bb_l.append(vbb)
    return torch.cat(logits_l, dim=0), torch.cat(pen_l, dim=0), torch.cat(bb_l, dim=0)


@torch.inference_mode()
def forward_visual_temporal_head(
    visual_model: nn.Module,
    seq_emb: torch.Tensor,
    frame_masks: torch.Tensor,
    frame_times: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run VisualBranch temporal encoder + masked mean + classifier over cached per-frame CLIP embeddings."""
    precision = "bf16" if device.type == "cuda" else "fp32"
    logits_l, penult_l = [], []
    for start in range(0, seq_emb.shape[0], batch_size):
        s_b = seq_emb[start:start + batch_size].to(device)
        m_b = frame_masks[start:start + batch_size].to(device)
        t_b = frame_times[start:start + batch_size].to(device)
        with autocast_context(device, precision):
            seq_t = visual_model.temporal(s_b, m_b, t_b) if getattr(visual_model, "variant", "v1") == "v1" else s_b
            pooled = masked_mean(seq_t, m_b)
            pen = visual_model.classifier[:3](pooled).float().cpu()
            log = visual_model.classifier(pooled).float().cpu()
        penult_l.append(pen)
        logits_l.append(log)
    return torch.cat(logits_l, dim=0), torch.cat(penult_l, dim=0)


def perturb_waveform(wav: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    """Perturb raw 16kHz audio waveform temporally while keeping total energy/samples valid."""
    if mode == "chunk_shuffle":
        k = max(4, int(round(len(wav) / 4000)))
        chunks = np.array_split(wav, k)
        perm = rng.permutation(k)
        if np.all(perm == np.arange(k)) and k >= 2:
            perm = np.roll(perm, 1)
        return np.concatenate([chunks[idx] for idx in perm]).astype(np.float32)
    if mode == "chunk_reverse":
        k = max(4, int(round(len(wav) / 4000)))
        chunks = np.array_split(wav, k)
        return np.concatenate(chunks[::-1]).astype(np.float32)
    if mode == "roll_50pct":
        return np.roll(wav, len(wav) // 2).astype(np.float32)
    raise ValueError(f"Unknown audio perturbation mode: {mode}")


def permute_valid_visual_sequence(
    seq_emb: torch.Tensor,
    frame_masks: torch.Tensor,
    mode: str,
    rng: np.random.Generator,
) -> torch.Tensor:
    """Permute only valid frame slots (0..n_valid-1) while preserving padding & chronological time anchors."""
    out = seq_emb.clone()
    for i in range(seq_emb.shape[0]):
        valid_idx = torch.where(frame_masks[i])[0].tolist()
        nv = len(valid_idx)
        if nv < 2:
            continue
        if mode == "frame_shuffle":
            perm = rng.permutation(nv)
            if np.all(perm == np.arange(nv)):
                perm = np.roll(perm, 1)
            src_idx = [valid_idx[p] for p in perm]
        elif mode == "frame_reverse":
            src_idx = list(reversed(valid_idx))
        elif mode == "frame_roll_50pct":
            shift = max(1, nv // 2)
            src_idx = valid_idx[-shift:] + valid_idx[:-shift]
        else:
            raise ValueError(f"Unknown visual sequence mode: {mode}")
        out[i, valid_idx] = seq_emb[i, src_idx]
    return out


def build_derangement_indices(labels: np.ndarray, conflict_only: bool, rng: np.random.Generator) -> np.ndarray:
    """Return index array j such that j[i] != i (and labels[j[i]] != labels[i] when conflict_only=True)."""
    n = len(labels)
    out = np.empty(n, dtype=np.int64)
    all_idx = np.arange(n)
    for i in range(n):
        candidates = all_idx[labels != labels[i]] if conflict_only else all_idx[all_idx != i]
        if len(candidates) == 0:
            candidates = all_idx[all_idx != i]
        out[i] = int(rng.choice(candidates)) if len(candidates) else i
    return out


def _score_condition(
    y_true: np.ndarray,
    num_classes: int,
    a_logits: torch.Tensor,
    v_logits: torch.Tensor,
    a_penult: torch.Tensor,
    v_penult: torch.Tensor,
    fusion_model: nn.Module,
    device: torch.device,
    wa_bounds: tuple[float, float],
    clean_preds: dict[str, np.ndarray] | None,
    clean_uars: dict[str, float] | None,
    ka: float = 1.0,
    kv: float = 1.0,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    pa, pv, linear_p, poe_p = _baseline_probs_from_logits(a_logits, v_logits)
    learn = eval_calibrated_poe(fusion_model, a_logits, v_logits, a_penult, v_penult, device, wa_bounds, ka=ka, kv=kv)

    prob_map = {
        "audio_only": pa.numpy(),
        "visual_only": pv.numpy(),
        "linear_fixed": linear_p.numpy(),
        "poe_fixed": poe_p.numpy(),
        "learnable_poe": learn["probs"].numpy(),
    }
    preds = {k: probs.argmax(axis=1) for k, probs in prob_map.items()}

    out: dict[str, Any] = {}
    for k, pred in preds.items():
        cm = classification_metrics(y_true, pred, num_classes)
        entry = {
            "uar": cm["uar"],
            "wa": cm["wa"],
            "macro_f1": cm["macro_f1"],
            "recall": cm["recall"],
        }
        if clean_uars is not None and k in clean_uars:
            entry["delta_uar_vs_clean_pp"] = float((cm["uar"] - clean_uars[k]) * 100.0)
        if clean_preds is not None and k in clean_preds:
            entry["pred_flip_rate_vs_clean"] = float(np.mean(pred != clean_preds[k]))
        out[k] = entry

    out["mcnemar_learnable_vs_linear"] = _mcnemar_exact(y_true, preds["learnable_poe"], preds["linear_fixed"])
    out["mcnemar_learnable_vs_poe_fixed"] = _mcnemar_exact(y_true, preds["learnable_poe"], preds["poe_fixed"])
    out["mcnemar_learnable_vs_audio"] = _mcnemar_exact(y_true, preds["learnable_poe"], preds["audio_only"])
    return out, preds


def _plot_robustness_comparison(out_path: Path, summary: dict[str, Any]) -> None:
    plt.style.use("default")
    merged_conds = dict(summary["conditions"])
    merged_conds.update(summary.get("noise_conditions", {}))
    conds = list(merged_conds.keys())
    nice_names = {
        "clean": "Clean",
        "audio_chunk_shuffle": "Aud Shuffle",
        "audio_chunk_reverse": "Aud Reverse",
        "audio_roll_50pct": "Aud Roll 50%",
        "visual_frame_shuffle": "Vis Shuffle",
        "visual_frame_reverse": "Vis Reverse",
        "visual_frame_roll_50pct": "Vis Roll 50%",
        "both_temporal_shuffle": "Both Shuffle",
        "av_mismatch_visual_rand": "AV Misalign (Rand)",
        "av_mismatch_visual_conflict": "AV Misalign (Vis Conf)",
        "av_mismatch_audio_conflict": "AV Misalign (Aud Conf)",
        "missing_visual_zero": "Drop Vis (Zero)",
        "missing_visual_fallback": "Drop Vis (Fallback)",
        "missing_audio_zero": "Drop Aud (Zero)",
        "missing_audio_fallback": "Drop Aud (Fallback)",
        "audio_snr_5db": "Aud 5dB SNR",
        "audio_snr_0db": "Aud 0dB SNR",
        "visual_noise_035": "Vis Noise (0.35)",
    }
    labels = [nice_names.get(c, c) for c in conds]
    x = np.arange(len(conds))
    w = 0.25

    fig, ax = plt.subplots(figsize=(13.5, 5.2), dpi=180)
    models = [
        ("linear_fixed", summary["linear_name"], "#7f8c8d"),
        ("poe_fixed", "PoE_fixed", "#e67e22"),
        ("learnable_poe", summary["learnable_name"], "#1f77b4"),
    ]
    for idx, (mkey, mlabel, col) in enumerate(models):
        vals = [merged_conds[c][mkey]["uar"] * 100.0 for c in conds]
        ax.bar(x + (idx - 1) * w, vals, w, label=mlabel, color=col, alpha=0.88)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.5)
    ax.set_ylabel("Validation UAR (%)")
    ax.set_title(f"{summary['dataset']} Fold 0 Val (N={summary['n_val']}): Misalignment, Temporal Shuffle & Missing Modality Robustness")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_robustness_audit(
    dataset: str,
    records: list[dict[str, Any]],
    audio_model: nn.Module,
    visual_model: nn.Module,
    fusion_model: nn.Module,
    out_dir: Path,
    device: torch.device,
    wa_bounds: tuple[float, float],
    classes: list[str],
    audio_name: str,
    visual_name: str,
    linear_name: str,
    learnable_name: str,
    batch_size: int = 16,
    seed: int = 2026,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    num_classes = len(classes)

    cache = extract_clean_val_cache(records, audio_model, visual_model, device, batch_size=batch_size)
    y_true = cache["labels"]
    use_bb = getattr(fusion_model, "embed_source", "penult") == "backbone_embed"
    vis_variant = getattr(visual_model, "variant", "v1")
    al_clean, vl_clean = cache["audio_logits"], cache["visual_logits"]
    ap_clean, vp_clean = _pick_embeds(cache, fusion_model)
    seq_clean, fmasks, ftimes = cache["visual_seq_emb"], cache["frame_masks"], cache["frame_times"]
    wavs_clean = cache["raw_wavs"]

    conditions: dict[str, Any] = {}
    clean_res, clean_preds = _score_condition(
        y_true, num_classes, al_clean, vl_clean, ap_clean, vp_clean,
        fusion_model, device, wa_bounds, None, None,
    )
    clean_uars = {k: v["uar"] for k, v in clean_res.items() if isinstance(v, dict) and "uar" in v}
    clean_res, clean_preds = _score_condition(
        y_true, num_classes, al_clean, vl_clean, ap_clean, vp_clean,
        fusion_model, device, wa_bounds, clean_preds, clean_uars,
    )
    conditions["clean"] = clean_res

    # Audio temporal perturbations (re-runs real AudioBranch / WavLM-Large)
    aud_pert_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for cond_name, mode in [
        ("audio_chunk_shuffle", "chunk_shuffle"),
        ("audio_chunk_reverse", "chunk_reverse"),
        ("audio_roll_50pct", "roll_50pct"),
    ]:
        p_wavs = [perturb_waveform(w, mode, rng) for w in wavs_clean]
        al_p, ap_p, abb_p = forward_audio_from_wavs(audio_model, p_wavs, device, batch_size=batch_size, return_backbone_embed=True)
        a_feat_p = abb_p if use_bb else ap_p
        aud_pert_cache[cond_name] = (al_p, a_feat_p)
        conditions[cond_name], _ = _score_condition(
            y_true, num_classes, al_p, vl_clean, a_feat_p, vp_clean,
            fusion_model, device, wa_bounds, clean_preds, clean_uars,
        )

    # Visual temporal perturbations: full raw-frame forward for 3D spatiotemporal MARLIN, cached head for 2D CLIP
    vis_pert_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for cond_name, mode in [
        ("visual_frame_shuffle", "frame_shuffle"),
        ("visual_frame_reverse", "frame_reverse"),
        ("visual_frame_roll_50pct", "frame_roll_50pct"),
    ]:
        if vis_variant in {"v2_marlin", "v3_mae_dfer"}:
            vl_p, vp_p, vbb_p = forward_visual_perturbed_from_records(
                records, visual_model, mode, device, batch_size=batch_size, rng=rng,
            )
            v_feat_p = vbb_p if use_bb else vp_p
        else:
            seq_p = permute_valid_visual_sequence(seq_clean, fmasks, mode, rng)
            vl_p, vp_p = forward_visual_temporal_head(visual_model, seq_p, fmasks, ftimes, device, batch_size=max(32, batch_size * 2))
            v_feat_p = masked_mean(seq_p, fmasks) if use_bb else vp_p
        vis_pert_cache[cond_name] = (vl_p, v_feat_p)
        conditions[cond_name], _ = _score_condition(
            y_true, num_classes, al_clean, vl_p, ap_clean, v_feat_p,
            fusion_model, device, wa_bounds, clean_preds, clean_uars,
        )

    # Joint temporal shuffle
    al_shuf, ap_shuf = aud_pert_cache["audio_chunk_shuffle"]
    vl_shuf, vp_shuf = vis_pert_cache["visual_frame_shuffle"]
    conditions["both_temporal_shuffle"], _ = _score_condition(
        y_true, num_classes, al_shuf, vl_shuf, ap_shuf, vp_shuf,
        fusion_model, device, wa_bounds, clean_preds, clean_uars,
    )

    # Asynchronous cross-clip AV pairing (misalignment)
    j_v_rand = build_derangement_indices(y_true, conflict_only=False, rng=rng)
    conditions["av_mismatch_visual_rand"], _ = _score_condition(
        y_true, num_classes, al_clean, vl_clean[j_v_rand], ap_clean, vp_clean[j_v_rand],
        fusion_model, device, wa_bounds, clean_preds, clean_uars,
    )
    j_v_conf = build_derangement_indices(y_true, conflict_only=True, rng=rng)
    conditions["av_mismatch_visual_conflict"], _ = _score_condition(
        y_true, num_classes, al_clean, vl_clean[j_v_conf], ap_clean, vp_clean[j_v_conf],
        fusion_model, device, wa_bounds, clean_preds, clean_uars,
    )
    j_a_conf = build_derangement_indices(y_true, conflict_only=True, rng=rng)
    conditions["av_mismatch_audio_conflict"], _ = _score_condition(
        y_true, num_classes, al_clean[j_a_conf], vl_clean, ap_clean[j_a_conf], vp_clean,
        fusion_model, device, wa_bounds, clean_preds, clean_uars,
    )

    # Modality missingness: uncalibrated silent zeroing vs native Modality Dropout anchor fallback
    z_vl = torch.zeros_like(vl_clean)
    z_vp = torch.zeros_like(vp_clean)
    z_al = torch.zeros_like(al_clean)
    z_ap = torch.zeros_like(ap_clean)
    conditions["missing_visual_zero"], _ = _score_condition(
        y_true, num_classes, al_clean, z_vl, ap_clean, z_vp,
        fusion_model, device, wa_bounds, clean_preds, clean_uars, ka=1.0, kv=1.0,
    )
    conditions["missing_visual_fallback"], _ = _score_condition(
        y_true, num_classes, al_clean, z_vl, ap_clean, z_vp,
        fusion_model, device, wa_bounds, clean_preds, clean_uars, ka=1.0, kv=0.0,
    )
    conditions["missing_audio_zero"], _ = _score_condition(
        y_true, num_classes, z_al, vl_clean, z_ap, vp_clean,
        fusion_model, device, wa_bounds, clean_preds, clean_uars, ka=1.0, kv=1.0,
    )
    conditions["missing_audio_fallback"], _ = _score_condition(
        y_true, num_classes, z_al, vl_clean, z_ap, vp_clean,
        fusion_model, device, wa_bounds, clean_preds, clean_uars, ka=0.0, kv=1.0,
    )

    # Real signal noise corruptions (stationary acoustic SNR + spatial sensor noise)
    noise_conditions: dict[str, Any] = {}
    for cname, snr_db in [("audio_snr_5db", 5.0), ("audio_snr_0db", 0.0)]:
        noisy_wavs = [perturb_waveform_snr(w, snr_db, rng) for w in wavs_clean]
        al_n, ap_n, abb_n = forward_audio_from_wavs(audio_model, noisy_wavs, device, batch_size=batch_size, return_backbone_embed=True)
        a_feat_n = abb_n if use_bb else ap_n
        noise_conditions[cname], _ = _score_condition(
            y_true, num_classes, al_n, vl_clean, a_feat_n, vp_clean,
            fusion_model, device, wa_bounds, clean_preds, clean_uars,
        )
    vl_n, vp_n, vbb_n = forward_visual_perturbed_from_records(
        records, visual_model, "gaussian_noise", device, batch_size=batch_size, rng=rng, noise_sigma=0.35,
    )
    v_feat_n = vbb_n if use_bb else vp_n
    noise_conditions["visual_noise_035"], _ = _score_condition(
        y_true, num_classes, al_clean, vl_n, ap_clean, v_feat_n,
        fusion_model, device, wa_bounds, clean_preds, clean_uars,
    )

    summary = {
        "dataset": dataset,
        "split": "fold0_val",
        "n_val": int(len(records)),
        "classes": classes,
        "audio_name": audio_name,
        "visual_name": visual_name,
        "linear_name": linear_name,
        "learnable_name": learnable_name,
        "wa_bounds": list(wa_bounds),
        "conditions": conditions,
        "noise_conditions": noise_conditions,
    }
    _write_json(out_dir / "robustness_summary.json", summary)
    _plot_robustness_comparison(out_dir / "robustness_comparison.png", summary)

    lines = [
        f"# {dataset} Fold 0 Val 音视频错位 / 乱序 / 缺模态 / 噪损鲁棒性评估（N = {len(records)}）",
        "",
        "| Stress Condition | Audio UAR | Visual UAR | Linear UAR | PoE_fixed UAR | Learnable PoE UAR | Δ vs Clean (pp) | Flip Rate | McNemar p (vs Linear) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c_name, c_data in {**conditions, **noise_conditions}.items():
        au = c_data["audio_only"]["uar"] * 100.0
        vu = c_data["visual_only"]["uar"] * 100.0
        lu = c_data["linear_fixed"]["uar"] * 100.0
        pu = c_data["poe_fixed"]["uar"] * 100.0
        ou = c_data["learnable_poe"]["uar"] * 100.0
        du = c_data["learnable_poe"]["delta_uar_vs_clean_pp"]
        fr = c_data["learnable_poe"]["pred_flip_rate_vs_clean"] * 100.0
        mp = c_data["mcnemar_learnable_vs_linear"]["p"]
        lines.append(f"| `{c_name}` | {au:.2f}% | {vu:.2f}% | {lu:.2f}% | {pu:.2f}% | **{ou:.2f}%** | {du:+.2f} | {fr:.2f}% | {mp:.3e} |")
    (out_dir / "robustness_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def _score_4class_probs(y4: np.ndarray, p_map: dict[str, np.ndarray]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    preds = {k: probs.argmax(axis=1) for k, probs in p_map.items()}
    for k, pred in preds.items():
        cm = classification_metrics(y4, pred, 4)
        out[k] = {
            "uar": cm["uar"],
            "wa": cm["wa"],
            "macro_f1": cm["macro_f1"],
            "recall_by_class": {c: r for c, r in zip(SHARED_CLASSES, cm["recall"])},
            "confusion_matrix": cm["confusion_matrix"],
        }
    out["mcnemar_learnable_vs_linear"] = _mcnemar_exact(y4, preds["learnable_poe"], preds["linear_fixed"])
    out["mcnemar_learnable_vs_poe_fixed"] = _mcnemar_exact(y4, preds["learnable_poe"], preds["poe_fixed"])
    out["mcnemar_learnable_vs_audio"] = _mcnemar_exact(y4, preds["learnable_poe"], preds["audio_only"])
    return out


def apply_unsupervised_collapse_damping(
    logits_a4: torch.Tensor,
    logits_v4: torch.Tensor,
    base_ta: float = 1.0,
    base_tv: float = 1.0,
    wa_prior: torch.Tensor | float = 0.5,
    wv_prior: torch.Tensor | float = 0.5,
    k_collapse: float = 8.0,
    lambda_collapse: float = 4.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Unsupervised target-domain PoE adaptation: detect single-class visual collapse & damp visual branch."""
    c_num = logits_v4.shape[-1]
    pv_base = (logits_v4.float() / float(base_tv)).softmax(dim=-1)
    q_bar = pv_base.mean(dim=0).clamp_min(1e-6)
    q_bar = q_bar / q_bar.sum()
    u_prior = torch.full_like(q_bar, 1.0 / float(c_num))
    kl_collapse = float((q_bar * torch.log(q_bar / u_prior)).sum().item())
    tv_adapt = float(base_tv) * (1.0 + float(k_collapse) * kl_collapse)
    wv_scale = math.exp(-float(lambda_collapse) * kl_collapse)

    wa_t = torch.as_tensor(wa_prior, dtype=torch.float32)
    wv_t = torch.as_tensor(wv_prior, dtype=torch.float32) * wv_scale
    share_a = wa_t / (wa_t + wv_t).clamp_min(1e-8)
    share_v = 1.0 - share_a

    lp_a = F.log_softmax(logits_a4.float() / float(base_ta), dim=-1)
    lp_v = F.log_softmax(logits_v4.float() / tv_adapt, dim=-1)
    adapted_probs = (share_a * lp_a + share_v * lp_v).softmax(dim=-1)
    q_after = (logits_v4.float() / tv_adapt).softmax(dim=-1).mean(dim=0)
    telemetry = {
        "visual_marginal_before": [float(x) for x in pv_base.mean(dim=0).tolist()],
        "visual_marginal_after": [float(x) for x in q_after.tolist()],
        "visual_kl_collapse": kl_collapse,
        "tv_adapt": tv_adapt,
        "wv_scale": wv_scale,
        "effective_wa_share_mean": float(share_a.mean().item()),
    }
    return adapted_probs, telemetry


def run_cross_corpus_zeroshot(
    crema_val: list[dict[str, Any]],
    iemo_val: list[dict[str, Any]],
    crema_models: tuple[nn.Module, nn.Module, nn.Module],
    iemo_models: tuple[nn.Module, nn.Module, nn.Module],
    out_dir: Path,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Zero-shot cross-corpus evaluation with shared 4-class subspace masking & unsupervised collapse damping."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ca_m, cv_m, cf_m = crema_models
    ia_m, iv_m, if_m = iemo_models

    # Direction 1: CREMA Fold 0 -> IEMOCAP Fold 0 Val (shared 4 classes: ang, hap, neu, sad)
    i_cache = extract_clean_val_cache(iemo_val, ca_m, cv_m, device, batch_size=batch_size)
    y_iemo = i_cache["labels"]
    pa6, pv6, lin6, poe6 = _baseline_probs_from_logits(i_cache["audio_logits"], i_cache["visual_logits"])
    i_ap, i_vp = _pick_embeds(i_cache, cf_m)
    learn6_out = eval_calibrated_poe(
        cf_m, i_cache["audio_logits"], i_cache["visual_logits"],
        i_ap, i_vp,
        device, wa_bounds=(0.52, 0.80),
    )
    learn6 = learn6_out["probs"]

    def _renorm4(p6: torch.Tensor) -> np.ndarray:
        sub = p6[:, CREMA_TO_SHARED_IDX].numpy()
        return sub / np.clip(sub.sum(axis=1, keepdims=True), 1e-12, None)

    c2i_unconstrained_dis_fea_frac = {
        k: float(np.mean(np.isin(probs.numpy().argmax(axis=1), [1, 2])))
        for k, probs in [("audio_only", pa6), ("visual_only", pv6), ("linear_fixed", lin6), ("poe_fixed", poe6), ("learnable_poe", learn6)]
    }

    # Principled Shared-4-Class Logit Subspace Masking BEFORE softmax & unsupervised collapse damping
    al_c4 = i_cache["audio_logits"][:, CREMA_TO_SHARED_IDX].float()
    vl_c4 = i_cache["visual_logits"][:, CREMA_TO_SHARED_IDX].float()
    wa_6 = learn6_out["wa"] if torch.is_tensor(learn6_out["wa"]) else torch.full((6,), float(learn6_out["wa"]))
    wa_4 = wa_6[CREMA_TO_SHARED_IDX] if wa_6.numel() == 6 else torch.full((4,), float(wa_6.mean()))
    ta_c = float(learn6_out.get("tau", torch.tensor(1.0)))
    tv_c = float(learn6_out.get("tv", torch.tensor(1.0)))
    adapted_c2i_probs, c2i_telemetry = apply_unsupervised_collapse_damping(
        al_c4, vl_c4, base_ta=ta_c, base_tv=tv_c, wa_prior=wa_4, wv_prior=1.0 - wa_4
    )

    c2i_scores = _score_4class_probs(
        y_iemo,
        {
            "audio_only": _renorm4(pa6),
            "visual_only": _renorm4(pv6),
            "linear_fixed": _renorm4(lin6),
            "poe_fixed": _renorm4(poe6),
            "learnable_poe": _renorm4(learn6),
            "learnable_masked4_tta": adapted_c2i_probs.numpy(),
        },
    )

    # Direction 2: IEMOCAP Fold 0 -> CREMA Fold 0 Val filtered to 4 shared classes
    crema_idx_to_iemo = {0: 0, 3: 1, 4: 2, 5: 3}
    crema_shared_recs = []
    y_crema_shared = []
    for r in crema_val:
        lbl = int(r["label"])
        if lbl in crema_idx_to_iemo:
            crema_shared_recs.append(r)
            y_crema_shared.append(crema_idx_to_iemo[lbl])
    y_c4 = np.asarray(y_crema_shared, dtype=np.int64)
    c_cache = extract_clean_val_cache(crema_shared_recs, ia_m, iv_m, device, batch_size=batch_size)
    pa4, pv4, lin4, poe4 = _baseline_probs_from_logits(c_cache["audio_logits"], c_cache["visual_logits"])
    c_ap, c_vp = _pick_embeds(c_cache, if_m)
    learn4_out = eval_calibrated_poe(
        if_m, c_cache["audio_logits"], c_cache["visual_logits"],
        c_ap, c_vp,
        device, wa_bounds=(0.50, 0.85),
    )
    learn4 = learn4_out["probs"]
    wa_i = learn4_out["wa"] if torch.is_tensor(learn4_out["wa"]) else torch.full((4,), float(learn4_out["wa"]))
    ta_i = float(learn4_out.get("tau", torch.tensor(1.0)))
    tv_i = float(learn4_out.get("tv", torch.tensor(1.0)))
    adapted_i2c_probs, i2c_telemetry = apply_unsupervised_collapse_damping(
        c_cache["audio_logits"], c_cache["visual_logits"], base_ta=ta_i, base_tv=tv_i, wa_prior=wa_i, wv_prior=1.0 - wa_i
    )

    i2c_scores = _score_4class_probs(
        y_c4,
        {
            "audio_only": pa4.numpy(),
            "visual_only": pv4.numpy(),
            "linear_fixed": lin4.numpy(),
            "poe_fixed": poe4.numpy(),
            "learnable_poe": learn4.numpy(),
            "learnable_masked4_tta": adapted_i2c_probs.numpy(),
        },
    )

    summary = {
        "shared_classes": SHARED_CLASSES,
        "crema_shared_indices_used": CREMA_TO_SHARED_IDX,
        "directions": {
            "CREMA_to_IEMOCAP": {
                "n_samples": int(len(y_iemo)),
                "unconstrained_dis_fea_pred_fraction": c2i_unconstrained_dis_fea_frac,
                "unsupervised_collapse_damping": c2i_telemetry,
                "metrics": c2i_scores,
            },
            "IEMOCAP_to_CREMA": {
                "n_samples": int(len(y_c4)),
                "unsupervised_collapse_damping": i2c_telemetry,
                "metrics": i2c_scores,
            },
        },
    }
    _write_json(out_dir / "cross_corpus_summary.json", summary)

    # Plot side-by-side comparison
    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=180)
    mkeys = ["audio_only", "visual_only", "linear_fixed", "poe_fixed", "learnable_poe", "learnable_masked4_tta"]
    mnames = ["Audio", "Visual", "Linear Fixed", "PoE Fixed", "Learnable PoE", "Masked4 + TTA"]
    x = np.arange(len(mkeys))
    w = 0.36
    v1 = [c2i_scores[m]["uar"] * 100.0 for m in mkeys]
    v2 = [i2c_scores[m]["uar"] * 100.0 for m in mkeys]
    ax.bar(x - w / 2, v1, w, label=f"CREMA -> IEMOCAP (N={len(y_iemo)})", color="#1f77b4")
    ax.bar(x + w / 2, v2, w, label=f"IEMOCAP -> CREMA-4 (N={len(y_c4)})", color="#ff7f0e")
    ax.axhline(25.0, color="#7f8c8d", linestyle=":", linewidth=1.2, label="Random Chance (25.0%)")
    ax.set_xticks(x)
    ax.set_xticklabels(mnames, rotation=15, ha="right")
    ax.set_ylabel("4-Class Zero-Shot UAR (%)")
    ax.set_title("Cross-Corpus Zero-Shot Generalization (Shared 4 Classes + Unsupervised Collapse Damping)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "cross_corpus_comparison.png")
    plt.close(fig)

    lines = [
        "# 跨语料 4 类零样本迁移评估（Shared 4 Classes + 无监督熵阻尼自适应）",
        "",
        "## 1. CREMA-D Fold 0 -> IEMOCAP Fold 0 Val（N = %d）" % len(y_iemo),
        f"- Visual collapse KL={c2i_telemetry['visual_kl_collapse']:.3f} -> unsupervised `Tv_adapt={c2i_telemetry['tv_adapt']:.2f}`, `effective_wa_share={c2i_telemetry['effective_wa_share_mean']:.3f}`",
        "",
        "| Model | 4-Class UAR | WA | Macro-F1 | ang Recall | hap Recall | neu Recall | sad Recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in mkeys:
        s = c2i_scores[m]
        rc = s["recall_by_class"]
        lines.append(
            f"| `{m}` | **{s['uar']*100:.2f}%** | {s['wa']*100:.2f}% | {s['macro_f1']*100:.2f}% | "
            f"{rc['ang']*100:.1f}% | {rc['hap']*100:.1f}% | {rc['neu']*100:.1f}% | {rc['sad']*100:.1f}% |"
        )
    lines.extend([
        "",
        "## 2. IEMOCAP Fold 0 -> CREMA-D Fold 0 Val 4 类子集（N = %d）" % len(y_c4),
        f"- Visual collapse KL={i2c_telemetry['visual_kl_collapse']:.3f} -> unsupervised `Tv_adapt={i2c_telemetry['tv_adapt']:.2f}`, `effective_wa_share={i2c_telemetry['effective_wa_share_mean']:.3f}`",
        "",
        "| Model | 4-Class UAR | WA | Macro-F1 | ang Recall | hap Recall | neu Recall | sad Recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m in mkeys:
        s = i2c_scores[m]
        rc = s["recall_by_class"]
        lines.append(
            f"| `{m}` | **{s['uar']*100:.2f}%** | {s['wa']*100:.2f}% | {s['macro_f1']*100:.2f}% | "
            f"{rc['ang']*100:.1f}% | {rc['hap']*100:.1f}% | {rc['neu']*100:.1f}% | {rc['sad']*100:.1f}% |"
        )
    (out_dir / "cross_corpus_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def _select_representative_indices(
    labels: np.ndarray,
    a_pred: np.ndarray,
    v_pred: np.ndarray,
    lin_pred: np.ndarray,
    learn_pred: np.ndarray,
    max_cases: int = 6,
) -> list[tuple[int, str]]:
    """Select diverse validation examples for interactive trace replay (conflicts, rescues, and agreements)."""
    chosen: list[tuple[int, str]] = []
    used: set[int] = set()

    def _pick(mask: np.ndarray, tag: str, limit: int) -> None:
        idxs = np.flatnonzero(mask)
        for idx in idxs:
            ii = int(idx)
            if ii in used:
                continue
            chosen.append((ii, tag))
            used.add(ii)
            if len([1 for _, t in chosen if t == tag]) >= limit or len(chosen) >= max_cases:
                return

    conflict = a_pred != v_pred
    _pick(conflict & (learn_pred == labels) & (lin_pred != labels), "conflict_poe_rescue_vs_linear", 2)
    _pick(conflict & (a_pred == labels) & (v_pred != labels) & (learn_pred == labels), "conflict_audio_dominant", 2)
    _pick(conflict & (v_pred == labels) & (a_pred != labels) & (learn_pred == labels), "conflict_visual_rescue", 1)
    _pick((~conflict) & (learn_pred == labels), "multimodal_agreement_correct", max(1, max_cases - len(chosen)))
    if len(chosen) < max_cases:
        _pick(np.ones(len(labels), dtype=bool), "additional_validation_case", max_cases - len(chosen))
    return chosen[:max_cases]


def export_replay_cases(
    dataset: str,
    records: list[dict[str, Any]],
    audio_model: nn.Module,
    visual_model: nn.Module,
    fusion_model: nn.Module,
    out_path: Path,
    device: torch.device,
    wa_bounds: tuple[float, float],
    classes: list[str],
    model_names: dict[str, str],
    max_cases: int = 6,
    seed: int = 2026,
) -> dict[str, Any]:
    """Export real-model sample traces + live intervention responses for the interactive replay viewer."""
    precision = "bf16" if device.type == "cuda" else "fp32"
    cache = extract_clean_val_cache(records, audio_model, visual_model, device, batch_size=16)
    y_true = cache["labels"]
    use_bb = getattr(fusion_model, "embed_source", "penult") == "backbone_embed"
    vis_variant = getattr(visual_model, "variant", "v1")
    al, vl = cache["audio_logits"], cache["visual_logits"]
    ap, vp = _pick_embeds(cache, fusion_model)
    pa, pv, lin_p, poe_p = _baseline_probs_from_logits(al, vl)
    learn = eval_calibrated_poe(fusion_model, al, vl, ap, vp, device, wa_bounds)

    a_pred = pa.numpy().argmax(axis=1)
    v_pred = pv.numpy().argmax(axis=1)
    lin_pred = lin_p.numpy().argmax(axis=1)
    learn_pred = learn["probs"].numpy().argmax(axis=1)

    selected = _select_representative_indices(y_true, a_pred, v_pred, lin_pred, learn_pred, max_cases=max_cases)
    spatial_masks = cib._spatial_masks_224()
    mean_rgb = torch.tensor(cib.CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std_rgb = torch.tensor(cib.CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1)
    norm_mean_pixel = torch.zeros((1, 3, 1, 1), dtype=torch.float32)
    norm_black_pixel = (0.0 - mean_rgb) / std_rgb

    rng = np.random.default_rng(seed)
    conflict_partners = build_derangement_indices(y_true, conflict_only=True, rng=rng)

    cases = []
    for idx, tag in selected:
        rec = records[idx]
        with np.load(rec["prepared_path"], allow_pickle=False) as d:
            wav = np.asarray(d["audio"], dtype=np.float32)
            sr = int(d["sample_rate"]) if "sample_rate" in d else 16000
            frames_u8 = cib._decode_npz_frames(d, rec["sample_id"])
            fmask = np.asarray(d["frame_mask"], dtype=bool)
            ftimes = np.asarray(d["frame_times_s"], dtype=np.float32)

        # Compact waveform & RMS envelope (16 bins + 320 waveform points)
        w_norm = cib._normalize_audio_np(wav)
        al_1, ap_1, grad_abs = cib._audio_forward_batch(audio_model, [w_norm], device, precision, return_grad=True)
        assert grad_abs is not None
        g_np = grad_abs[0, :len(wav)].numpy()
        bins = np.array_split(np.arange(len(wav)), 16)
        rms_env = [float(np.sqrt(np.mean(wav[b] ** 2))) for b in bins]
        grad_env = [float(np.mean(g_np[b])) for b in bins]
        edges = np.linspace(0, max(0, len(wav) - 1), min(320, len(wav)), dtype=int)
        wav_preview = [round(float(w_norm[k]), 5) for k in edges]
        audio_chunks = cib._select_audio_chunks(wav, g_np, random.Random(seed + idx))
        top_span, match_span = audio_chunks["top"], audio_chunks["match"]

        # Compact visual frame JPEG thumbnails (up to 8 evenly spaced valid frames at 96x96)
        valid_pos = np.flatnonzero(fmask).tolist()
        pick_pos = valid_pos[::max(1, math.ceil(len(valid_pos) / 8))][:8] if valid_pos else [0]
        thumbs_b64 = []
        for fi in pick_pos:
            small = cv2.resize(frames_u8[fi], (96, 96), interpolation=cv2.INTER_AREA)
            ok, enc = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                thumbs_b64.append(base64.b64encode(enc.tobytes()).decode("ascii"))
        seq_rms_arr = torch.sqrt(torch.mean(cache["visual_seq_emb"][idx] ** 2, dim=-1)).numpy()
        if len(seq_rms_arr) < len(fmask):
            stride = max(1, math.ceil(len(fmask) / max(1, len(seq_rms_arr))))
            seq_rms_arr = np.repeat(seq_rms_arr, stride)[: len(fmask)]
        seq_rms_valid = seq_rms_arr[fmask].tolist()

        # Real intervention sweeps for this sample
        f_norm = cib._visual_normalize_frames(frames_u8).unsqueeze(0)
        m_t = torch.from_numpy(fmask).unsqueeze(0)
        t_t = torch.from_numpy(ftimes).unsqueeze(0)

        def _eval_pair(al_x: torch.Tensor, ap_x: torch.Tensor, vl_x: torch.Tensor, vp_x: torch.Tensor, ka: float = 1.0, kv: float = 1.0) -> dict[str, Any]:
            pa_x, pv_x, lin_x, poe_x = _baseline_probs_from_logits(al_x, vl_x)
            lr_x = eval_calibrated_poe(fusion_model, al_x, vl_x, ap_x, vp_x, device, wa_bounds, ka=ka, kv=kv)
            return {
                "audio_probs": [round(float(v), 5) for v in pa_x[0].tolist()],
                "visual_probs": [round(float(v), 5) for v in pv_x[0].tolist()],
                "linear_probs": [round(float(v), 5) for v in lin_x[0].tolist()],
                "poe_fixed_probs": [round(float(v), 5) for v in poe_x[0].tolist()],
                "learnable_probs": [round(float(v), 5) for v in lr_x["probs"][0].tolist()],
            }

        interventions: dict[str, Any] = {}
        interventions["clean"] = _eval_pair(al[idx:idx + 1], ap[idx:idx + 1], vl[idx:idx + 1], vp[idx:idx + 1])

        def _aud_fwd_single(wav_arr: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
            res_a = cib._audio_forward_batch(
                audio_model, [wav_arr], device, precision, return_grad=False, return_backbone_embed=use_bb
            )
            return res_a[0], (res_a[3] if use_bb else res_a[1])

        def _vis_fwd_single(fn_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            res_v = cib._visual_forward_batch(
                visual_model, fn_t, m_t, t_t, device, precision, return_backbone_embed=use_bb
            )
            return res_v[0], (res_v[2] if use_bb else res_v[1])

        for aname, amode, aspan in [
            ("audio_zero_top", "prenorm_zero", top_span),
            ("audio_zero_match", "prenorm_zero", match_span),
            ("audio_rms_noise_top", "energy_matched_noise", top_span),
        ]:
            mod_w = cib._apply_audio_cond(wav, aspan, amode, seed + idx)
            al_m, ap_m = _aud_fwd_single(mod_w)
            interventions[aname] = _eval_pair(al_m, ap_m, vl[idx:idx + 1], vp[idx:idx + 1])

        shuf_w = cib._normalize_audio_np(perturb_waveform(wav, "chunk_shuffle", rng))
        al_s, ap_s = _aud_fwd_single(shuf_w)
        interventions["audio_chunk_shuffle"] = _eval_pair(al_s, ap_s, vl[idx:idx + 1], vp[idx:idx + 1])

        for vname, mkey, fill in [
            ("visual_mask_mouth_mean", "mouth", norm_mean_pixel),
            ("visual_mask_eye_mean", "eye", norm_mean_pixel),
            ("visual_mask_border_mean", "border", norm_mean_pixel),
            ("visual_mask_border_black", "border", norm_black_pixel),
        ]:
            mod_f = f_norm.clone()
            mask2d = spatial_masks[mkey]
            mod_f[:, :, :, mask2d] = fill.reshape(1, 1, 3, 1)
            vl_m, vp_m = _vis_fwd_single(mod_f)
            interventions[vname] = _eval_pair(al[idx:idx + 1], ap[idx:idx + 1], vl_m, vp_m)

        if vis_variant in {"v2_marlin", "v3_mae_dfer"}:
            shuf_f = f_norm.clone()
            if len(valid_pos) > 1:
                vp_arr = np.array(valid_pos, dtype=np.int64)
                perm_pos = vp_arr.copy()
                rng.shuffle(perm_pos)
                shuf_f[:, vp_arr] = f_norm[:, perm_pos]
            vl_vs, vp_vs = _vis_fwd_single(shuf_f)
        else:
            seq_vshuf = permute_valid_visual_sequence(cache["visual_seq_emb"][idx:idx + 1], m_t, "frame_shuffle", rng)
            vl_vs, vp_vs = forward_visual_temporal_head(visual_model, seq_vshuf, m_t, t_t, device, batch_size=1)
            if use_bb:
                vp_vs = masked_mean(seq_vshuf, m_t)
        interventions["visual_frame_shuffle"] = _eval_pair(al[idx:idx + 1], ap[idx:idx + 1], vl_vs, vp_vs)

        pj = int(conflict_partners[idx])
        interventions["av_mismatch_visual_conflict"] = _eval_pair(al[idx:idx + 1], ap[idx:idx + 1], vl[pj:pj + 1], vp[pj:pj + 1])
        interventions["missing_visual_fallback"] = _eval_pair(al[idx:idx + 1], ap[idx:idx + 1], torch.zeros_like(vl[idx:idx + 1]), torch.zeros_like(vp[idx:idx + 1]), ka=1.0, kv=0.0)
        interventions["missing_audio_fallback"] = _eval_pair(torch.zeros_like(al[idx:idx + 1]), torch.zeros_like(ap[idx:idx + 1]), vl[idx:idx + 1], vp[idx:idx + 1], ka=0.0, kv=1.0)

        poe_int: dict[str, Any] = {
            "wa_per_class": [round(float(v), 4) for v in learn["wa"].reshape(-1).tolist()],
            "tv": round(float(learn["tv"].mean().item()), 4),
            "tau": round(float(learn["tau"].mean().item()), 4),
            "anchor_probs": [round(float(v), 5) for v in learn["anchor_probs"][idx].tolist()],
            "delta_logits": [round(float(v), 5) for v in learn["delta_logits"][idx].tolist()],
        }
        if "qa" in learn:
            poe_int["qa"] = round(float(learn["qa"][idx].mean().item()), 4)
        if "qv" in learn:
            poe_int["qv"] = round(float(learn["qv"][idx].mean().item()), 4)
        if "s_av" in learn:
            poe_int["s_av"] = round(float(learn["s_av"][idx].mean().item()), 4)

        cases.append({
            "sample_id": rec["sample_id"],
            "selection_tag": tag,
            "true_label": int(y_true[idx]),
            "true_name": classes[int(y_true[idx])],
            "audio": {
                "sample_rate": sr,
                "duration_s": round(len(wav) / max(1, sr), 4),
                "waveform_preview": wav_preview,
                "rms_envelope_16": [round(v, 5) for v in rms_env],
                "grad_saliency_16": [round(v, 6) for v in grad_env],
                "top_chunk_s": [round(top_span[0] / sr, 3), round(top_span[1] / sr, 3)],
                "match_chunk_s": [round(match_span[0] / sr, 3), round(match_span[1] / sr, 3)],
            },
            "visual": {
                "num_valid_frames": len(valid_pos),
                "frame_times_s": [round(float(v), 4) for v in ftimes[fmask].tolist()],
                "picked_frame_indices": pick_pos,
                "frames_b64_jpeg": thumbs_b64,
                "seq_activation_rms": [round(float(v), 4) for v in seq_rms_valid],
            },
            "poe_internals": poe_int,
            "interventions": interventions,
        })

    payload = {
        "dataset": dataset,
        "split": "fold0_val",
        "classes": classes,
        "models": model_names,
        "cases": cases,
    }
    _write_json(out_path, payload)
    return payload


def run_disk_audit(out_dir: Path) -> dict[str, Any]:
    """Capture remote df -h and directory size inventory to explain disk usage cleanly."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = "df -h /root/autodl-tmp; echo '---'; du -h --max-depth=2 /root/autodl-tmp 2>/dev/null | sort -hr | head -n 40"
    proc = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, check=False)
    report = (proc.stdout or "") + ("\n[stderr]\n" + proc.stderr if proc.stderr else "")
    (out_dir / "disk_inventory.txt").write_text(report, encoding="utf-8")
    payload = {"returncode": proc.returncode, "report": report}
    _write_json(out_dir / "disk_inventory.json", payload)
    return payload


def _load_joint_bundle(joint_ckpt: Path, manifest_p: str | Path, splits_p: str | Path, dataset: str, device: torch.device) -> dict[str, Any]:
    from avemotion.joint_and_oof_fusion import JointCrossModalPoeNet

    ckpt = torch.load(joint_ckpt, map_location="cpu", weights_only=True)
    cfg = ckpt["metadata"]["config"]
    m = cfg["fusion"]
    by_id, split, fold0 = load_protocol(manifest_p, splits_p, int(ckpt["metadata"]["fold"]))
    val_recs = [by_id[s] for s in fold0["val"]]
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
    return {
        "dataset": "CREMA-D" if dataset == "crema" else "IEMOCAP",
        "records": val_recs,
        "audio_model": joint.audio_branch,
        "visual_model": joint.visual_branch,
        "fusion_model": cib.JointCalibratorAdapter(joint.fusion.calibrator).to(device).eval(),
        "wa_bounds": (0.0, 1.0),
        "classes": CREMA_CLASSES if dataset == "crema" else IEMO_CLASSES,
        "audio_name": "Joint_Audio_Aux",
        "visual_name": "Joint_Visual_Aux",
        "linear_name": "Linear_060_040",
        "learnable_name": "Joint_Cal_PoE",
    }


def _load_b1_bundle(
    b1_ckpt: Path,
    audio_ckpt: Path | None,
    visual_ckpt: Path | None,
    manifest_p: str | Path,
    splits_p: str | Path,
    dataset: str,
    device: torch.device,
) -> dict[str, Any]:
    bck = torch.load(b1_ckpt, map_location="cpu", weights_only=False)
    by_id, _, fold0 = load_protocol(manifest_p, splits_p, int(bck.get("fold", 0)))
    val_recs = [by_id[s] for s in fold0["val"]]
    a_m = cib._load_stage1_branch_ckpt(Path(audio_ckpt or bck["audio_ckpt"]), device)
    v_m = cib._load_stage1_branch_ckpt(Path(visual_ckpt or bck["visual_ckpt"]), device)
    f_m = cib._load_b1_fusion_adapter(b1_ckpt, device)
    v_var = getattr(v_m, "variant", "v2_marlin")
    v_disp = "V003_MAE_DFER" if v_var == "v3_mae_dfer" else "V002_MARLIN"
    return {
        "dataset": "CREMA-D" if dataset == "crema" else "IEMOCAP",
        "records": val_recs,
        "audio_model": a_m,
        "visual_model": v_m,
        "fusion_model": f_m,
        "wa_bounds": (0.50, 0.85),
        "classes": CREMA_CLASSES if dataset == "crema" else IEMO_CLASSES,
        "audio_name": "C010" if dataset == "crema" else "A001",
        "visual_name": v_disp,
        "linear_name": "Stage1_Linear",
        "learnable_name": bck.get("display_name", "DynamicQCalPoe"),
    }


def _load_dataset_and_models(
    dataset: str,
    device: torch.device,
    crema_manifest: str | None = None,
    crema_splits: str | None = None,
    crema_runs: Path = Path("/root/autodl-tmp/ser-runs/CREMA-D"),
    iemo_manifest: Path = Path("/root/autodl-tmp/ser-data/IEMOCAP/av_minimal_7s_5492/manifest_av.jsonl"),
    iemo_splits: Path = Path("/root/autodl-tmp/ser-data/IEMOCAP/av_minimal_7s_5492/splits_av.json"),
    iemo_runs: Path = Path("/root/autodl-tmp/ser-runs/IEMOCAP"),
    crema_joint_ckpt: Path | None = None,
    iemo_joint_ckpt: Path | None = None,
    crema_b1_ckpt: Path | None = None,
    crema_audio_ckpt: Path | None = None,
    crema_visual_ckpt: Path | None = None,
    iemo_b1_ckpt: Path | None = None,
    iemo_audio_ckpt: Path | None = None,
    iemo_visual_ckpt: Path | None = None,
) -> dict[str, Any]:
    if dataset == "crema":
        paths = cfm.resolve_crema_paths(crema_manifest, crema_splits, str(crema_runs), None, None)
        if crema_b1_ckpt is not None:
            return _load_b1_bundle(crema_b1_ckpt, crema_audio_ckpt, crema_visual_ckpt, paths["manifest"], paths["splits"], "crema", device)
        if crema_joint_ckpt is not None:
            return _load_joint_bundle(crema_joint_ckpt, paths["manifest"], paths["splits"], "crema", device)
        by_id, _, fold0 = load_protocol(paths["manifest"], paths["splits"], 0)
        val_recs = [by_id[s] for s in fold0["val"]]
        a_m, _ = cfm._load_parent_model(cfm.parent_ckpt_path(paths["runs_root"], "audio", 0), device)
        v_m, _ = cfm._load_parent_model(cfm.parent_ckpt_path(paths["runs_root"], "visual", 0), device)
        f_ckpt = paths["runs_root"] / "multimodal" / "av016_cal_poe_penult_res" / "fold0" / "fit" / "best.pt"
        ck = torch.load(f_ckpt, map_location="cpu", weights_only=True)
        cfg = ck["config"]
        f_m = cfm.build_candidate_model(cfg["candidate"], cfg["model_kwargs"])
        f_m.load_state_dict(ck["state_dict"], strict=True)
        f_m.to(device).eval()
        return {
            "dataset": "CREMA-D",
            "records": val_recs,
            "audio_model": a_m,
            "visual_model": v_m,
            "fusion_model": f_m,
            "wa_bounds": (0.52, 0.80),
            "classes": CREMA_CLASSES,
            "audio_name": "C010",
            "visual_name": "V004",
            "linear_name": "AV003",
            "learnable_name": "av016",
        }

    if dataset == "iemocap":
        if iemo_b1_ckpt is not None:
            return _load_b1_bundle(iemo_b1_ckpt, iemo_audio_ckpt, iemo_visual_ckpt, iemo_manifest, iemo_splits, "iemocap", device)
        if iemo_joint_ckpt is not None:
            return _load_joint_bundle(iemo_joint_ckpt, iemo_manifest, iemo_splits, "iemocap", device)
        by_id, _, fold0 = load_protocol(iemo_manifest, iemo_splits, 0)
        val_recs = [by_id[s] for s in fold0["val"]]
        a_m, _ = imp._load_iemocap_branch(iemo_runs / "audio" / "A001_minimal" / "fold0" / "fit" / "best.pt", device)
        v_m, _ = imp._load_iemocap_branch(iemo_runs / "visual" / "V001_minimal" / "fold0" / "fit" / "best.pt", device)
        f_ckpt = iemo_runs / "multimodal" / "AV002_learnable_poe" / "fold0" / "fit" / "best.pt"
        ck = torch.load(f_ckpt, map_location="cpu", weights_only=True)
        f_m = imp.IemoLearnablePoeFusion()
        f_m.load_state_dict(ck["state_dict"], strict=True)
        f_m.to(device).eval()
        return {
            "dataset": "IEMOCAP",
            "records": val_recs,
            "audio_model": a_m,
            "visual_model": v_m,
            "fusion_model": f_m,
            "wa_bounds": (0.50, 0.85),
            "classes": IEMO_CLASSES,
            "audio_name": "A001",
            "visual_name": "V001",
            "linear_name": "AV001",
            "learnable_name": "AV002",
        }
    raise ValueError(f"Unknown dataset: {dataset}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    for name in ("iemocap-xai", "robustness", "export-replay"):
        sp = sub.add_parser(name)
        sp.add_argument("--dataset", choices=["crema", "iemocap"], default="iemocap")
        sp.add_argument("--out-dir", type=Path, required=True)
        sp.add_argument("--batch-size", type=int, default=16)
        sp.add_argument("--seed", type=int, default=2026)
        sp.add_argument("--crema-manifest", default=None)
        sp.add_argument("--crema-splits", default=None)
        sp.add_argument("--crema-runs", type=Path, default=Path("/root/autodl-tmp/ser-runs/CREMA-D"))
        sp.add_argument("--iemo-manifest", type=Path, default=Path("/root/autodl-tmp/ser-data/IEMOCAP/av_minimal_7s_5492/manifest_av.jsonl"))
        sp.add_argument("--iemo-splits", type=Path, default=Path("/root/autodl-tmp/ser-data/IEMOCAP/av_minimal_7s_5492/splits_av.json"))
        sp.add_argument("--iemo-runs", type=Path, default=Path("/root/autodl-tmp/ser-runs/IEMOCAP"))
        sp.add_argument("--crema-joint-ckpt", type=Path, default=None)
        sp.add_argument("--iemo-joint-ckpt", type=Path, default=None)
        sp.add_argument("--crema-b1-ckpt", type=Path, default=None)
        sp.add_argument("--crema-audio-ckpt", type=Path, default=None)
        sp.add_argument("--crema-visual-ckpt", type=Path, default=None)
        sp.add_argument("--iemo-b1-ckpt", type=Path, default=None)
        sp.add_argument("--iemo-audio-ckpt", type=Path, default=None)
        sp.add_argument("--iemo-visual-ckpt", type=Path, default=None)
        sp.add_argument("--face-model", default="weights/face_detection_yunet_2023mar.onnx")
        sp.add_argument("--ig-steps", type=int, default=16)
        if name == "export-replay":
            sp.add_argument("--max-cases", type=int, default=6)

    cc = sub.add_parser("cross-corpus")
    cc.add_argument("--out-dir", type=Path, required=True)
    cc.add_argument("--batch-size", type=int, default=16)
    cc.add_argument("--crema-manifest", default=None)
    cc.add_argument("--crema-splits", default=None)
    cc.add_argument("--crema-runs", type=Path, default=Path("/root/autodl-tmp/ser-runs/CREMA-D"))
    cc.add_argument("--iemo-manifest", type=Path, default=Path("/root/autodl-tmp/ser-data/IEMOCAP/av_minimal_7s_5492/manifest_av.jsonl"))
    cc.add_argument("--iemo-splits", type=Path, default=Path("/root/autodl-tmp/ser-data/IEMOCAP/av_minimal_7s_5492/splits_av.json"))
    cc.add_argument("--iemo-runs", type=Path, default=Path("/root/autodl-tmp/ser-runs/IEMOCAP"))
    cc.add_argument("--crema-joint-ckpt", type=Path, default=None)
    cc.add_argument("--iemo-joint-ckpt", type=Path, default=None)
    cc.add_argument("--crema-b1-ckpt", type=Path, default=None)
    cc.add_argument("--crema-audio-ckpt", type=Path, default=None)
    cc.add_argument("--crema-visual-ckpt", type=Path, default=None)
    cc.add_argument("--iemo-b1-ckpt", type=Path, default=None)
    cc.add_argument("--iemo-audio-ckpt", type=Path, default=None)
    cc.add_argument("--iemo-visual-ckpt", type=Path, default=None)

    da = sub.add_parser("disk-audit")
    da.add_argument("--out-dir", type=Path, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.cmd == "disk-audit":
        res = run_disk_audit(args.out_dir)
        print(res["report"], flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[xai-robust] cmd={args.cmd} device={device}", flush=True)

    if args.cmd == "cross-corpus":
        crema = _load_dataset_and_models(
            "crema", device, args.crema_manifest, args.crema_splits, args.crema_runs,
            args.iemo_manifest, args.iemo_splits, args.iemo_runs,
            crema_joint_ckpt=args.crema_joint_ckpt,
            crema_b1_ckpt=args.crema_b1_ckpt, crema_audio_ckpt=args.crema_audio_ckpt, crema_visual_ckpt=args.crema_visual_ckpt,
        )
        iemo = _load_dataset_and_models(
            "iemocap", device, args.crema_manifest, args.crema_splits, args.crema_runs,
            args.iemo_manifest, args.iemo_splits, args.iemo_runs,
            iemo_joint_ckpt=args.iemo_joint_ckpt,
            iemo_b1_ckpt=args.iemo_b1_ckpt, iemo_audio_ckpt=args.iemo_audio_ckpt, iemo_visual_ckpt=args.iemo_visual_ckpt,
        )
        res = run_cross_corpus_zeroshot(
            crema["records"],
            iemo["records"],
            (crema["audio_model"], crema["visual_model"], crema["fusion_model"]),
            (iemo["audio_model"], iemo["visual_model"], iemo["fusion_model"]),
            args.out_dir,
            device,
            batch_size=args.batch_size,
        )
        print(json.dumps({
            "CREMA_to_IEMOCAP_learnable_uar": res["directions"]["CREMA_to_IEMOCAP"]["metrics"]["learnable_poe"]["uar"],
            "CREMA_to_IEMOCAP_masked4_tta_uar": res["directions"]["CREMA_to_IEMOCAP"]["metrics"]["learnable_masked4_tta"]["uar"],
            "IEMOCAP_to_CREMA_learnable_uar": res["directions"]["IEMOCAP_to_CREMA"]["metrics"]["learnable_poe"]["uar"],
            "IEMOCAP_to_CREMA_masked4_tta_uar": res["directions"]["IEMOCAP_to_CREMA"]["metrics"]["learnable_masked4_tta"]["uar"],
        }, indent=2), flush=True)
        return

    ds_name = "iemocap" if args.cmd == "iemocap-xai" else args.dataset
    bundle = _load_dataset_and_models(
        ds_name, device, args.crema_manifest, args.crema_splits, args.crema_runs,
        args.iemo_manifest, args.iemo_splits, args.iemo_runs,
        crema_joint_ckpt=args.crema_joint_ckpt, iemo_joint_ckpt=args.iemo_joint_ckpt,
        crema_b1_ckpt=args.crema_b1_ckpt, crema_audio_ckpt=args.crema_audio_ckpt, crema_visual_ckpt=args.crema_visual_ckpt,
        iemo_b1_ckpt=args.iemo_b1_ckpt, iemo_audio_ckpt=args.iemo_audio_ckpt, iemo_visual_ckpt=args.iemo_visual_ckpt,
    )

    if args.cmd == "iemocap-xai":
        res = cib.run_batch_interpretability(
            bundle["records"],
            bundle["audio_model"],
            bundle["visual_model"],
            bundle["fusion_model"],
            args.out_dir,
            device,
            batch_size=args.batch_size,
            seed=args.seed,
            dataset_name=bundle["dataset"],
            audio_name=bundle["audio_name"],
            visual_name=bundle["visual_name"],
            linear_name=bundle["linear_name"],
            learnable_name=bundle["learnable_name"],
            face_model_path=Path(args.face_model) if args.face_model else None,
            use_landmark_masks=True,
            ig_steps=args.ig_steps,
        )
        print(f"[xai-robust] Completed {bundle['dataset']} interpretability N={res['n_samples']}", flush=True)
    elif args.cmd == "robustness":
        res = run_robustness_audit(
            bundle["dataset"],
            bundle["records"],
            bundle["audio_model"],
            bundle["visual_model"],
            bundle["fusion_model"],
            args.out_dir,
            device,
            wa_bounds=bundle["wa_bounds"],
            classes=bundle["classes"],
            audio_name=bundle["audio_name"],
            visual_name=bundle["visual_name"],
            linear_name=bundle["linear_name"],
            learnable_name=bundle["learnable_name"],
            batch_size=args.batch_size,
            seed=args.seed,
        )
        print(f"[xai-robust] Completed {bundle['dataset']} robustness clean_uar={res['conditions']['clean']['learnable_poe']['uar']:.4f}", flush=True)
    elif args.cmd == "export-replay":
        out_json = args.out_dir / "real_replay_cases.json"
        res = export_replay_cases(
            bundle["dataset"],
            bundle["records"],
            bundle["audio_model"],
            bundle["visual_model"],
            bundle["fusion_model"],
            out_json,
            device,
            wa_bounds=bundle["wa_bounds"],
            classes=bundle["classes"],
            model_names={
                "audio": bundle["audio_name"],
                "visual": bundle["visual_name"],
                "linear": bundle["linear_name"],
                "learnable": bundle["learnable_name"],
            },
            max_cases=args.max_cases,
            seed=args.seed,
        )
        print(f"[xai-robust] Exported {len(res['cases'])} real replay cases -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
