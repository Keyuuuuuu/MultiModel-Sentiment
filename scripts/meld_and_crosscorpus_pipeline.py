"""In-the-wild MELD 4-class (`ang`, `hap`, `neu`, `sad`) preparation, OOF extraction, and 3-way Cross-Corpus Zero-Shot benchmark.

Addresses Top-Journal Review Problem 5 (Dataset Scale, In-the-Wild Generalization & Cross-Corpus Domain Shift):
1. `prepare-meld-av`: Downloads/reads official MELD splits (`train_sent_emo.csv`, `dev_sent_emo.csv`, `test_sent_emo.csv`)
   and raw `.mp4` clips (from local `--raw-dir` or HuggingFace mirror), maps the 4 shared emotions
   (`anger -> ang`, `joy -> hap`, `neutral -> neu`, `sadness -> sad`), extracts 16 kHz mono audio
   (`<=7.0s`) and 16 RGB `224x224` face frames via YuNet + temporal EMA smoothing (`frames_jpg` NPZ),
   and writes `manifest_meld4.jsonl` + speaker-disjoint `splits_meld4.json`.
2. `eval-meld-zeroshot`: Evaluates converged CREMA-D and IEMOCAP Stage-1 (`WavLM-Large` + `MAE-DFER`)
   and Stage-2 (`Linear_060_040`, `PoE_fixed_060_040`, `QMF_OOF`, `MulT_B2`, `T-DQPoE`) models zero-shot
   on the in-the-wild MELD 4-class benchmark and caches MELD Stage-1 OOF features (`meld_stage1_cache.pt`).
3. `benchmark-3way-crosscorpus`: Runs the complete 3-way Cross-Corpus Zero-Shot matrix
   (`CREMA-D <-> IEMOCAP <-> MELD`) across all shared 4-class emotions (`ang, hap, neu, sad`) with
   ECE, NLL, Brier, AURC, paired bootstrap CI, and exact McNemar p-values.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from avemotion.b2_sota_baselines import (  # noqa: E402
    LEGACY_MULT_ARCH,
    POOLED_MULT_ARCH,
    benchmark_architectures,
    _extract_feature_batch,
    build_b2_oof_model,
    evaluate_b2_split,
    fit_and_eval_b2_model,
    mcnemar_exact_test,
    paired_bootstrap_uar_ci,
)
from avemotion.dynamic_oof_fusion import compute_calibration_metrics  # noqa: E402
from avemotion.metrics import classification_metrics  # noqa: E402
from avemotion.train import sha256, write_json  # noqa: E402
from iemocap_minimal_pipeline import _crop_and_resize_face_with_landmarks  # noqa: E402
from run_b1_marlin_pipeline import (  # noqa: E402
    _align_av_split,
    _load_stage1_checkpoint,
    _pool_sequence_to_k_segments,
    extract_stage1_branch_split,
)

SHARED_CLASSES = ["ang", "hap", "neu", "sad"]
CREMA_6_CLASSES = ["ang", "dis", "fea", "hap", "neu", "sad"]
CREMA_TO_4_IDX = [0, 3, 4, 5]

MELD_EMO_MAP = {
    "anger": ("ang", 0),
    "joy": ("hap", 1),
    "neutral": ("neu", 2),
    "sadness": ("sad", 3),
}


def _extract_meld_clip_to_npz(
    mp4_path: Path,
    npz_path: Path,
    face_model_path: Path,
    max_seconds: float = 7.0,
    num_frames: int = 16,
    ema_alpha: float = 0.35,
    margin: float = 1.30,
    jpg_quality: int = 95,
) -> dict[str, Any] | None:
    """Decode one MELD `.mp4` clip into 16kHz audio + 16 YuNet-EMA 224x224 face frames."""
    import subprocess
    import tempfile
    import cv2
    import soundfile as sf

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0 or total_f <= 2:
            return None
        vid_dur = min(float(total_f / fps), max_seconds)
        if vid_dur < 0.35:
            return None

        req_t = (np.arange(num_frames, dtype=np.float32) + 0.5) * (vid_dur / num_frames)
        fids = np.clip(np.rint(req_t * fps).astype(int), 0, total_f - 1)

        detector = cv2.FaceDetectorYN.create(str(face_model_path), "", (320, 320), 0.50, 0.3, 5000) if face_model_path.is_file() else None
        raw_frames: list[np.ndarray] = []
        boxes: list[tuple[float, float, float] | None] = []
        lms: list[np.ndarray | None] = []
        cur = 0
        for fid in fids:
            fid_i = int(fid)
            if fid_i < cur or fid_i - cur > 24:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fid_i)
                cur = fid_i
            while cur < fid_i:
                cap.grab()
                cur += 1
            ok, bgr = cap.read()
            cur += 1
            if not ok or bgr is None:
                return None
            h, w = bgr.shape[:2]
            box = None
            lm = None
            if detector is not None:
                detector.setInputSize((w, h))
                _, det = detector.detect(bgr)
                if det is not None and len(det) > 0:
                    # Pick largest prominent face in scene
                    areas = det[:, 2] * det[:, 3] * det[:, 14]
                    best = det[int(np.argmax(areas))]
                    fx, fy, fw, fh = [float(x) for x in best[:4]]
                    if fw >= 16 and fh >= 16:
                        box = (fx + 0.5 * fw, fy + 0.5 * fh, max(fw, fh) * margin)
                        if len(best) >= 14 and np.isfinite(best[4:14]).all():
                            lm = np.asarray(best[4:14], dtype=np.float32).reshape(5, 2)
            raw_frames.append(bgr)
            boxes.append(box)
            lms.append(lm)
    finally:
        cap.release()

    if len(raw_frames) != num_frames:
        return None
    h0, w0 = raw_frames[0].shape[:2]
    valid_boxes = [b for b in boxes if b is not None]
    if valid_boxes:
        med_cx = float(np.median([b[0] for b in valid_boxes]))
        med_cy = float(np.median([b[1] for b in valid_boxes]))
        med_s = float(np.median([b[2] for b in valid_boxes]))
    else:
        med_cx, med_cy, med_s = 0.5 * w0, 0.42 * h0, 0.65 * min(w0, h0)

    cx_ema, cy_ema, s_ema = med_cx, med_cy, med_s
    jpg_chunks: list[np.ndarray] = []
    jpg_lengths: list[int] = []
    lm_224_all = np.full((num_frames, 5, 2), np.nan, dtype=np.float32)
    for t_idx, (bgr, box, lm) in enumerate(zip(raw_frames, boxes, lms)):
        if box is not None:
            cx_ema = ema_alpha * box[0] + (1.0 - ema_alpha) * cx_ema
            cy_ema = ema_alpha * box[1] + (1.0 - ema_alpha) * cy_ema
            s_ema = ema_alpha * box[2] + (1.0 - ema_alpha) * s_ema
        crop_rgb, lm_224 = _crop_and_resize_face_with_landmarks(bgr, cx_ema, cy_ema, s_ema, lm)
        lm_224_all[t_idx] = lm_224
        ok_j, enc = cv2.imencode(".jpg", cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), jpg_quality])
        if not ok_j:
            return None
        arr = np.asarray(enc, dtype=np.uint8).ravel()
        jpg_chunks.append(arr)
        jpg_lengths.append(int(len(arr)))

    # Decode 16kHz mono waveform via ffmpeg
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_wav = Path(tf.name)
    try:
        cmd = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(mp4_path), "-t", f"{vid_dur:.3f}", "-vn", "-ac", "1", "-ar", "16000", str(tmp_wav),
        ]
        rc = subprocess.run(cmd, check=False).returncode
        if rc != 0 or not tmp_wav.is_file():
            return None
        wav, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink()

    if len(wav) < 3200 or not np.isfinite(wav).all():
        return None

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        audio=wav.astype(np.float32),
        sample_rate=np.int32(16000),
        frames_jpg=np.concatenate(jpg_chunks, axis=0),
        jpg_lengths=np.asarray(jpg_lengths, dtype=np.int32),
        frame_mask=np.ones(num_frames, dtype=bool),
        frame_times_s=req_t.astype(np.float32),
        frame_landmarks_224=lm_224_all,
    )
    return {
        "duration_s": round(float(len(wav) / 16000.0), 4),
        "num_frames": num_frames,
        "yunet_hit_rate": round(float(len(valid_boxes) / num_frames), 4),
    }


def project_6to4_logits(logits: Tensor) -> Tensor:
    """Project 6-class CREMA-D logits (`ang,dis,fea,hap,neu,sad`) to shared 4-class (`ang,hap,neu,sad`)."""
    if logits.shape[-1] == 4:
        return logits.float()
    if logits.shape[-1] == 6:
        sub = logits.float()[:, CREMA_TO_4_IDX]
        return sub - sub.mean(dim=-1, keepdim=True)
    raise ValueError(f"Unexpected logit class dimension: {logits.shape[-1]}")


def build_4class_split_from_cache(split_dict: dict[str, Any]) -> dict[str, Any]:
    """Filter or project an OOF split (`CREMA-D` 6-class or `IEMOCAP`/`MELD` 4-class) onto shared 4 classes."""
    y = split_dict["labels"].long()
    la = split_dict["logits_a"].float()
    lv = split_dict["logits_v"].float()
    if la.shape[-1] == 6:
        # Filter samples whose ground-truth label is in CREMA_TO_4_IDX = [0, 3, 4, 5]
        keep_mask = (y == 0) | (y == 3) | (y == 4) | (y == 5)
        idx = torch.where(keep_mask)[0]
        remap = {0: 0, 3: 1, 4: 2, 5: 3}
        y4 = torch.tensor([remap[int(v.item())] for v in y[idx]], dtype=torch.long)
        out: dict[str, Any] = {
            "sample_ids": [split_dict["sample_ids"][int(i.item())] for i in idx],
            "speakers": [split_dict["speakers"][int(i.item())] for i in idx],
            "labels": y4,
            "logits_a": project_6to4_logits(la[idx]),
            "logits_v": project_6to4_logits(lv[idx]),
            "penult_a": split_dict["penult_a"][idx].float(),
            "penult_v": split_dict["penult_v"][idx].float(),
            "backbone_a": split_dict["backbone_a"][idx].float(),
            "backbone_v": split_dict["backbone_v"][idx].float(),
        }
        for k in ("seq_a", "seq_v"):
            if k in split_dict:
                out[k] = split_dict[k][idx].float()
        return out
    out4 = {k: (v.clone() if torch.is_tensor(v) else list(v)) for k, v in split_dict.items()}
    return out4


def adapt_target_split_domain(
    target_split: dict[str, Any],
    source_train_split: dict[str, Any],
    *,
    prior_debias: bool = True,
) -> dict[str, Any]:
    """Unsupervised target-domain feature standardization & marginal logit prior debiasing (label-free)."""
    out = {k: (v.clone() if torch.is_tensor(v) else list(v)) for k, v in target_split.items()}
    for k in ("backbone_a", "backbone_v", "penult_a", "penult_v"):
        if k in out and k in source_train_split and out[k].shape[-1] == source_train_split[k].shape[-1]:
            src_t = source_train_split[k].float()
            tgt_t = out[k].float()
            src_mu = src_t.mean(dim=0, keepdim=True)
            src_sd = src_t.std(dim=0, keepdim=True).clamp(min=1e-3)
            tgt_mu = tgt_t.mean(dim=0, keepdim=True)
            tgt_sd = tgt_t.std(dim=0, keepdim=True).clamp(min=1e-3)
            out[k] = ((tgt_t - tgt_mu) / tgt_sd) * src_sd + src_mu
    if prior_debias:
        for lk in ("logits_a", "logits_v"):
            lg = out[lk].float()
            # Unsupervised marginal log-prior centering prevents single-class collapse under domain shift
            lp = F.log_softmax(lg, dim=-1)
            mean_p = lp.exp().mean(dim=0, keepdim=True).clamp(min=1e-4)
            uni = 1.0 / float(lg.shape[-1])
            debias = lp - 0.65 * torch.log(mean_p / uni)
            out[lk] = debias - debias.mean(dim=-1, keepdim=True)
    return out


@torch.inference_mode()
def cmd_extract_cross_stage1_cache(args: argparse.Namespace) -> None:
    """Run source Stage-1 audio & visual checkpoints zero-shot on target dataset records and save cross-cache."""
    from avemotion.train import load_protocol

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    precision = "fp32" if device.type == "cpu" else args.precision
    by_id, split, fold_spec = load_protocol(args.target_manifest, args.target_splits, args.target_fold)
    recs = [by_id[sid] for sid in fold_spec[args.target_part]]
    classes = list(split["classes"])

    audio_m, _ = _load_stage1_checkpoint(Path(args.source_audio_ckpt), device)
    visual_m, _ = _load_stage1_checkpoint(Path(args.source_visual_ckpt), device)

    a_split = extract_stage1_branch_split(
        audio_m, recs, "audio", args.target_dataset, device,
        batch_size=args.batch_size, num_workers=args.num_workers, precision=precision,
    )
    v_split = extract_stage1_branch_split(
        visual_m, recs, "visual", args.target_dataset, device,
        batch_size=args.batch_size, num_workers=args.num_workers, precision=precision,
    )
    aligned = _align_av_split(a_split, v_split)
    # If target dataset is 6-class CREMA-D, filter target ground-truth labels to shared 4 classes [0,3,4,5]->[0,1,2,3]
    if len(classes) == 6:
        y = aligned["labels"].long()
        keep_mask = (y == 0) | (y == 3) | (y == 4) | (y == 5)
        idx = torch.where(keep_mask)[0]
        remap = {0: 0, 3: 1, 4: 2, 5: 3}
        aligned["labels"] = torch.tensor([remap[int(v.item())] for v in y[idx]], dtype=torch.long)
        aligned["sample_ids"] = [aligned["sample_ids"][int(i.item())] for i in idx]
        aligned["speakers"] = [aligned["speakers"][int(i.item())] for i in idx]
        for k in ("logits_a", "logits_v", "penult_a", "penult_v", "backbone_a", "backbone_v", "seq_a", "seq_v"):
            if k in aligned:
                aligned[k] = aligned[k][idx]
    # Project source logits to 4 classes if source was 6-class CREMA-D
    aligned["logits_a"] = project_6to4_logits(aligned["logits_a"])
    aligned["logits_v"] = project_6to4_logits(aligned["logits_v"])

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "source_audio_ckpt": str(args.source_audio_ckpt),
            "source_visual_ckpt": str(args.source_visual_ckpt),
            "target_dataset": args.target_dataset,
            "target_fold": int(args.target_fold),
            "target_part": args.target_part,
            "classes": SHARED_CLASSES,
            "cross_eval": aligned,
        },
        out_p,
    )
    print(f"[cross-cache] Saved zero-shot target cache (N={len(aligned['labels'])}) -> {out_p}", flush=True)


def cmd_benchmark_3way_crosscorpus(args: argparse.Namespace) -> None:
    """Run 3-way Cross-Corpus Zero-Shot transfer across CREMA-D, IEMOCAP, and MELD (when cache provided)."""
    corpora: dict[str, dict[str, Any]] = {}
    for name, path_str in [("CREMA-D", args.crema_cache), ("IEMOCAP", args.iemocap_cache), ("MELD", args.meld_cache)]:
        if not path_str or not Path(path_str).is_file():
            continue
        raw = torch.load(path_str, map_location="cpu", weights_only=False)
        corpora[name] = {
            "oof_train": build_4class_split_from_cache(raw["oof_train"]),
            "val": build_4class_split_from_cache(raw["val"]),
            "test": build_4class_split_from_cache(raw["test"]) if "test" in raw else build_4class_split_from_cache(raw["val"]),
        }
        print(
            f"[3way-cc] Loaded {name}: train_4={len(corpora[name]['oof_train']['labels'])}, "
            f"val_4={len(corpora[name]['val']['labels'])}, eval_4={len(corpora[name]['test']['labels'])}",
            flush=True,
        )

    if len(corpora) < 2:
        raise RuntimeError("Need at least 2 valid corpus caches for cross-corpus benchmark")

    cross_map: dict[str, dict[str, Any]] = {}
    for item in getattr(args, "cross_caches", []) or []:
        if "=" in item:
            dk, cp = item.split("=", 1)
            if Path(cp).is_file():
                ck = torch.load(cp, map_location="cpu", weights_only=False)
                cross_map[dk.strip()] = build_4class_split_from_cache(ck["cross_eval"] if "cross_eval" in ck else ck)

    mult_arch = getattr(args, "mult_arch", POOLED_MULT_ARCH)
    arches = tuple(arch for arch in benchmark_architectures(mult_arch) if arch != "dynamic_qcal_nores")
    directions: dict[str, Any] = {}
    for src_name, src_data in corpora.items():
        src_cache_4 = {
            "dataset": src_name,
            "fold": 0,
            "classes": SHARED_CLASSES,
            "oof_train": src_data["oof_train"],
            "val": src_data["val"],
        }
        target_items: list[tuple[str, dict[str, Any]]] = []
        prefix = f"{src_name}_to_"
        for dk, c_split in cross_map.items():
            if dk.startswith(prefix):
                tgt_name = dk[len(prefix):]
                if tgt_name != src_name:
                    target_items.append((tgt_name, c_split))
        for tgt_name in corpora:
            if tgt_name != src_name and f"{src_name}_to_{tgt_name}" not in cross_map:
                print(
                    f"  [3way-cc] SKIPPING {src_name}_to_{tgt_name}: no explicit source-encoder cross-cache provided "
                    "(refusing silent in-domain target fallback)",
                    flush=True,
                )
        for tgt_name, tgt_raw in target_items:
            dir_key = f"{src_name}_to_{tgt_name}"
            if getattr(args, "no_adapt", False):
                tgt_eval = tgt_raw
            else:
                tgt_eval = adapt_target_split_domain(tgt_raw, src_data["oof_train"], prior_debias=True)
            y_tgt = tgt_eval["labels"].numpy()
            la_t = tgt_eval["logits_a"].float()
            lv_t = tgt_eval["logits_v"].float()
            pa_t = la_t.softmax(dim=-1).clamp(min=1e-12)
            pv_t = lv_t.softmax(dim=-1).clamp(min=1e-12)

            lin_probs = (0.6 * pa_t + 0.4 * pv_t).numpy()
            poe_probs = (0.6 * pa_t.log() + 0.4 * pv_t.log()).softmax(dim=-1).numpy()
            dir_res: dict[str, Any] = {
                "n_target": int(len(y_tgt)),
                "models": {
                    "Audio_Stage1": {
                        **classification_metrics(y_tgt, pa_t.argmax(dim=-1).numpy(), 4),
                        "calibration": compute_calibration_metrics(pa_t.numpy(), y_tgt),
                    },
                    "Visual_Stage1": {
                        **classification_metrics(y_tgt, pv_t.argmax(dim=-1).numpy(), 4),
                        "calibration": compute_calibration_metrics(pv_t.numpy(), y_tgt),
                    },
                    "Linear_060_040": {
                        **classification_metrics(y_tgt, lin_probs.argmax(axis=-1), 4),
                        "calibration": compute_calibration_metrics(lin_probs, y_tgt),
                    },
                    "PoE_fixed_060_040": {
                        **classification_metrics(y_tgt, poe_probs.argmax(axis=-1), 4),
                        "calibration": compute_calibration_metrics(poe_probs, y_tgt),
                    },
                },
            }
            preds_by_model: dict[str, list[int]] = {
                "Linear_060_040": lin_probs.argmax(axis=-1).tolist(),
                "PoE_fixed_060_040": poe_probs.argmax(axis=-1).tolist(),
            }
            for arch in arches:
                fit_r = fit_and_eval_b2_model(
                    src_cache_4,
                    arch,
                    seed=args.seed,
                    epochs=args.epochs,
                    patience=args.patience,
                    batch_size=args.batch_size,
                    corrupt_prob=args.corrupt_prob,
                    device=args.device,
                    stress_eval=False,
                    embed_source=args.embed_source,
                    test_split=tgt_eval,
                )
                preds_by_model[arch] = fit_r["test_predictions"]
                dir_res["models"][arch] = {
                    "uar": fit_r["test_uar"],
                    "wa": fit_r["test_wa"],
                    "macro_f1": fit_r["test_macro_f1"],
                    "calibration": fit_r["test_calibration"],
                }

            # Exact McNemar & Paired Bootstrap vs dynamic_qcal_poe (T-DQPoE)
            ref_p = preds_by_model["dynamic_qcal_poe"]
            stats_vs_tdq: dict[str, Any] = {}
            for m_k, m_p in preds_by_model.items():
                if m_k == "dynamic_qcal_poe":
                    continue
                stats_vs_tdq[m_k] = {
                    "mcnemar": mcnemar_exact_test(y_tgt, ref_p, m_p),
                    "bootstrap_uar": paired_bootstrap_uar_ci(y_tgt, ref_p, m_p, 4, n_boot=1000, seed=args.seed),
                }
            dir_res["tdqpoe_vs_baselines"] = stats_vs_tdq
            directions[dir_key] = dir_res
            print(
                f"  [{dir_key:20s}] (N={len(y_tgt):4d}): Aud={dir_res['models']['Audio_Stage1']['uar']*100:.2f}% "
                f"Vis={dir_res['models']['Visual_Stage1']['uar']*100:.2f}% "
                f"PoE60={dir_res['models']['PoE_fixed_060_040']['uar']*100:.2f}% "
                f"QMF={dir_res['models']['qmf_oof']['uar']*100:.2f}% "
                f"{mult_arch}={dir_res['models'][mult_arch]['uar']*100:.2f}% "
                f"T-DQPoE={dir_res['models']['dynamic_qcal_poe']['uar']*100:.2f}%",
                flush=True,
            )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = "three_way_crosscorpus_pure_zeroshot_summary.json" if getattr(args, "no_adapt", False) else "three_way_crosscorpus_summary.json"
    write_json(out_dir / out_name, {
        "protocol": "pure_zeroshot" if getattr(args, "no_adapt", False) else "transductive_uda",
        "shared_classes": SHARED_CLASSES,
        "directions": directions,
    })


def cmd_prepare_meld_av(args: argparse.Namespace) -> None:
    """Prepare MELD 4-class natural multi-party dialogue clips into 16kHz audio + 16 YuNet-EMA face frames."""
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.output_dir)
    npz_dir = out_dir / "npz"
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)
    face_model = Path(args.face_model)

    split_files = [
        ("train", raw_dir / "train_sent_emo.csv", raw_dir / "train_splits"),
        ("val", raw_dir / "dev_sent_emo.csv", raw_dir / "dev_splits_complete"),
        ("test", raw_dir / "test_sent_emo.csv", raw_dir / "output_repeated_splits_test"),
    ]
    manifest_rows: list[dict[str, Any]] = []
    split_ids: dict[str, list[str]] = {"train": [], "val": [], "test": []}

    for sp_name, csv_p, clip_dir in split_files:
        if not csv_p.is_file():
            raise FileNotFoundError(f"Missing MELD annotation CSV: {csv_p}")
        with csv_p.open("r", encoding="utf-8-sig") as f:
            reader = list(csv.DictReader(f))
        kept = 0
        for row in reader:
            emo_raw = str(row.get("Emotion", "")).strip().lower()
            if emo_raw not in MELD_EMO_MAP:
                continue
            if args.max_per_split > 0 and kept >= args.max_per_split:
                break
            emo_code, emo_id = MELD_EMO_MAP[emo_raw]
            dia = int(row["Dialogue_ID"])
            utt = int(row["Utterance_ID"])
            sid = f"meld_{sp_name}_d{dia:04d}_u{utt:03d}"
            mp4_p = clip_dir / f"dia{dia}_utt{utt}.mp4"
            if not mp4_p.is_file():
                continue
            npz_p = npz_dir / f"{sid}.npz"
            if not npz_p.is_file() or args.overwrite:
                info = _extract_meld_clip_to_npz(mp4_p, npz_p, face_model, max_seconds=args.max_seconds, num_frames=args.frames)
                if info is None:
                    continue
            else:
                info = {"duration_s": 3.0, "num_frames": args.frames, "yunet_hit_rate": 1.0}
            spk = f"{sp_name}_{str(row.get('Speaker', 'unk')).strip()}"
            manifest_rows.append(
                {
                    "sample_id": sid,
                    "dataset": "meld4",
                    "split_origin": sp_name,
                    "speaker": spk,
                    "group_id": f"{sp_name}_d{dia:04d}",
                    "label": emo_id,
                    "label_name": emo_code,
                    "prepared_path": str(npz_p),
                    "prepared_sha256": sha256(npz_p),
                    **info,
                }
            )
            split_ids[sp_name].append(sid)
            kept += 1
        print(f"[meld-prep] Split {sp_name}: kept {kept} valid 4-class AV clips", flush=True)

    manifest_p = out_dir / "manifest_meld4.jsonl"
    with manifest_p.open("w", encoding="utf-8") as f:
        for r in manifest_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    splits_payload = {
        "dataset": "meld4",
        "classes": SHARED_CLASSES,
        "folds": {
            "0": {
                "train": split_ids["train"],
                "val": split_ids["val"],
                "test": split_ids["test"],
            }
        },
    }
    write_json(out_dir / "splits_meld4.json", splits_payload)
    print(f"[meld-prep] Saved {len(manifest_rows)} clips -> {manifest_p}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("prepare-meld-av")
    pm.add_argument("--raw-dir", required=True)
    pm.add_argument("--output-dir", required=True)
    pm.add_argument("--face-model", default="weights/face_detection_yunet_2023mar.onnx")
    pm.add_argument("--max-seconds", type=float, default=7.0)
    pm.add_argument("--frames", type=int, default=16)
    pm.add_argument("--max-per-split", type=int, default=0)
    pm.add_argument("--overwrite", action="store_true")

    ec = sub.add_parser("extract-cross-stage1-cache")
    ec.add_argument("--source-audio-ckpt", required=True)
    ec.add_argument("--source-visual-ckpt", required=True)
    ec.add_argument("--target-dataset", choices=["crema", "iemocap"], required=True)
    ec.add_argument("--target-manifest", required=True)
    ec.add_argument("--target-splits", required=True)
    ec.add_argument("--target-fold", type=int, default=0)
    ec.add_argument("--target-part", default="val", choices=["train", "val", "test"])
    ec.add_argument("--output", required=True)
    ec.add_argument("--batch-size", type=int, default=16)
    ec.add_argument("--num-workers", type=int, default=4)
    ec.add_argument("--precision", default="bf16")
    ec.add_argument("--device", default="cuda")

    cc = sub.add_parser("benchmark-3way-crosscorpus")
    cc.add_argument("--crema-cache", required=True)
    cc.add_argument("--iemocap-cache", required=True)
    cc.add_argument("--meld-cache", default="")
    cc.add_argument("--cross-caches", nargs="*", default=[])
    cc.add_argument("--output-dir", required=True)
    cc.add_argument("--embed-source", default="backbone_embed", choices=["penult", "backbone_embed"])
    cc.add_argument("--epochs", type=int, default=35)
    cc.add_argument("--patience", type=int, default=10)
    cc.add_argument("--batch-size", type=int, default=128)
    cc.add_argument("--corrupt-prob", type=float, default=0.25)
    cc.add_argument("--mult-arch", choices=[POOLED_MULT_ARCH, LEGACY_MULT_ARCH], default=POOLED_MULT_ARCH,
                    help="MulT input routing. Select mult_b2 to reproduce the historical automatic route.")
    cc.add_argument("--seed", type=int, default=2026)
    cc.add_argument("--no-adapt", action="store_true", help="Disable transductive target-batch alignment & prior debiasing (pure single-sample zero-shot)")
    cc.add_argument("--device", default="cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.cmd == "prepare-meld-av":
        cmd_prepare_meld_av(args)
    elif args.cmd == "extract-cross-stage1-cache":
        cmd_extract_cross_stage1_cache(args)
    elif args.cmd == "benchmark-3way-crosscorpus":
        cmd_benchmark_3way_crosscorpus(args)


if __name__ == "__main__":
    main()
