"""Minimalist IEMOCAP automated AV preprocessing, unimodal baselines (A001/V001), and fusion pipeline.

Replaces manual frame-by-frame audit gates with deterministic dialog left/right camera assignment,
YuNet face detection + temporal EMA smoothing (+ dialog median fallback), automatic black/corrupt
clip filtering (~39 right-camera black clips -> ~5,492 clean .npz clips), and strict train/val
selection before once-only independent test evaluation per LOSO fold.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

if os.path.exists("/root/autodl-tmp/ser-cache/huggingface"):
    os.environ.setdefault("HF_HOME", "/root/autodl-tmp/ser-cache/huggingface")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import avemotion.datasets as _av_datasets  # noqa: E402
import avemotion.train as _av_train  # noqa: E402
from avemotion.datasets import CLIP_MEAN, CLIP_STD, EmotionDataset, collate_batch  # noqa: E402
from avemotion.manifest import read_manifest, write_manifest  # noqa: E402
from avemotion.metrics import classification_metrics  # noqa: E402
from avemotion.models import build_model, masked_mean, masked_stats  # noqa: E402
from avemotion.reporting import (  # noqa: E402
    write_classification_report,
    write_fit_report,
    write_predictions,
)
from avemotion.train import (  # noqa: E402
    autocast_context,
    evaluate_model,
    load_protocol,
    run_training,
    schedule,
    test_checkpoint,
    train_epoch,
)

IEMO_CLASSES = ["ang", "hap", "neu", "sad"]
NUM_CLASSES = 4
EPS = 1e-12
UTT_RE = re.compile(r"((Ses0[1-5])([FM])_.+)_([FM])[0-9]{3}")

DEFAULT_IEMO_MANIFEST = Path(
    "results/IEMOCAP/audio/IEMO4-A000/IEMO4_A000_b0dda52caf23_f0_s2026/fit/protocol/manifest.jsonl"
)
DEFAULT_IEMO_SPLITS = Path(
    "results/IEMOCAP/audio/IEMO4-A000/IEMO4_A000_b0dda52caf23_f0_s2026/fit/protocol/splits.json"
)
DEFAULT_YUNET_ONNX = Path("weights/face_detection_yunet_2023mar.onnx")


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def seed_all(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


class IemoAVDataset(Dataset):
    """Drop-in EmotionDataset replacement decoding JPEG-packed frames (`frames_jpg`) or raw `frames`."""

    LABEL_TO_ID = {c: i for i, c in enumerate(IEMO_CLASSES)}

    def __init__(self, records: list[dict[str, Any]], modality: str, training: bool = False):
        if modality not in {"audio", "visual"}:
            raise ValueError("modality must be audio or visual")
        self.records = list(records)
        self.modality = modality
        self.training = training
        self._mean = np.asarray(CLIP_MEAN, dtype=np.float32).reshape(1, 1, 1, 3)
        self._std = np.asarray(CLIP_STD, dtype=np.float32).reshape(1, 1, 1, 3)

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _decode_frames(data: Any, sid: str) -> np.ndarray:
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
                    raise ValueError(f"Failed JPEG decode for {sid}")
                out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                pos = end
            return np.stack(out, axis=0)
        return np.asarray(data["frames"], dtype=np.uint8)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.records[index]
        sid = row["sample_id"]
        raw_label = row["label"]
        label = self.LABEL_TO_ID[raw_label] if isinstance(raw_label, str) else int(raw_label)

        with np.load(row["prepared_path"], allow_pickle=False) as data:
            if int(data["sample_rate"]) != 16000:
                raise ValueError(f"Unexpected sample_rate in {row['prepared_path']}")
            if self.modality == "audio":
                audio = np.asarray(data["audio"], dtype=np.float32)
                if audio.ndim != 1 or len(audio) < 1600 or not np.isfinite(audio).all():
                    raise ValueError(f"Invalid prepared audio: {sid}")
                std = max(float(audio.std()), 1e-6)
                audio = (audio - float(audio.mean())) / std
                return {"sample_id": sid, "label": label, "audio": torch.from_numpy(audio)}

            rgb = self._decode_frames(data, sid)
            if rgb.ndim != 4 or rgb.shape[1:] != (224, 224, 3):
                raise ValueError(f"Invalid prepared RGB frame tensor: {sid} shape={rgb.shape}")
            if self.training and random.random() < 0.5:
                rgb = rgb[:, :, ::-1, :]
            norm = (rgb.astype(np.float32) / 255.0 - self._mean) / self._std
            frames = torch.from_numpy(np.ascontiguousarray(norm.transpose(0, 3, 1, 2)))
            frame_mask = torch.from_numpy(np.asarray(data["frame_mask"], dtype=bool).copy())
            frame_times = torch.from_numpy(np.asarray(data["frame_times_s"], dtype=np.float32).copy())
            return {
                "sample_id": sid,
                "label": label,
                "frames": frames,
                "frame_mask": frame_mask,
                "frame_times_s": frame_times,
            }


def _bind_iemo_dataset() -> None:
    _av_datasets.EmotionDataset = IemoAVDataset  # type: ignore[misc]
    _av_train.EmotionDataset = IemoAVDataset  # type: ignore[misc]


def camera_side_for_utterance(sample_id: str) -> str:
    """Deterministic IEMOCAP rule: mocap wearer sits on left camera half, interlocutor on right."""
    m = UTT_RE.fullmatch(sample_id)
    if m is None:
        raise ValueError(f"Unexpected IEMOCAP sample_id format: {sample_id}")
    return "left" if m.group(3) == m.group(4) else "right"


def resolve_media(row: dict[str, Any], field: str, member_field: str, release_root: Path | None) -> Path:
    raw = Path(row[field])
    if raw.is_file():
        return raw
    if release_root is not None and row.get(member_field):
        candidate = release_root / row[member_field]
        if candidate.is_file():
            return candidate
    return raw


def _read_audio_segment(audio_path: Path, audio_start_s: float, crop_start_s: float, duration_s: float) -> tuple[np.ndarray, float]:
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    if sr <= 0 or len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError("invalid_audio_stream")
    if audio.shape[1] > 1:
        audio = audio[:, 0]
    else:
        audio = audio[:, 0]
    audio_dur = len(audio) / float(sr) - audio_start_s
    i0 = max(0, int(round((audio_start_s + crop_start_s) * sr)))
    i1 = min(len(audio), int(round((audio_start_s + crop_start_s + duration_s) * sr)))
    seg = audio[i0:i1]
    if sr != 16000:
        g = math.gcd(int(sr), 16000)
        seg = resample_poly(seg, 16000 // g, int(sr) // g)
    seg = np.asarray(seg, dtype=np.float32)
    if len(seg) < 1600 or not np.isfinite(seg).all():
        raise ValueError("audio_segment_too_short")
    return seg, audio_dur


def _ema_smooth_boxes(
    per_frame_boxes: list[tuple[float, float, float] | None],
    fallback_box: tuple[float, float, float],
    alpha: float,
) -> list[tuple[float, float, float]]:
    """Fill missing YuNet detections via nearest-valid/fallback, then forward+backward EMA smooth."""
    n = len(per_frame_boxes)
    valid_idx = [i for i, b in enumerate(per_frame_boxes) if b is not None]
    filled: list[tuple[float, float, float]] = []
    if not valid_idx:
        filled = [fallback_box] * n
    else:
        for i in range(n):
            if per_frame_boxes[i] is not None:
                filled.append(per_frame_boxes[i])  # type: ignore[arg-type]
            else:
                nearest = min(valid_idx, key=lambda j: abs(j - i))
                filled.append(per_frame_boxes[nearest])  # type: ignore[arg-type]

    if n <= 1 or alpha >= 1.0:
        return filled

    arr = np.asarray(filled, dtype=np.float64)
    fwd = arr.copy()
    for i in range(1, n):
        fwd[i] = alpha * arr[i] + (1.0 - alpha) * fwd[i - 1]
    bwd = arr.copy()
    for i in range(n - 2, -1, -1):
        bwd[i] = alpha * arr[i] + (1.0 - alpha) * bwd[i + 1]
    smoothed = 0.5 * (fwd + bwd)
    return [(float(row[0]), float(row[1]), float(row[2])) for row in smoothed]


def _crop_and_resize_face_with_landmarks(
    bgr_half: np.ndarray,
    cx: float,
    cy: float,
    side: float,
    landmarks_xy: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    hh, hw = bgr_half.shape[:2]
    half_side = max(12.0, side * 0.5)
    x0 = max(0, int(math.floor(cx - half_side)))
    y0 = max(0, int(math.floor(cy - half_side)))
    x1 = min(hw, int(math.ceil(cx + half_side)))
    y1 = min(hh, int(math.ceil(cy + half_side)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        x0, y0, x1, y1 = 0, 0, hw, hh
    rgb = cv2.cvtColor(bgr_half[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    sq = max(h, w)
    top, left = (sq - h) // 2, (sq - w) // 2
    square = cv2.copyMakeBorder(rgb, top, sq - h - top, left, sq - w - left, cv2.BORDER_REPLICATE)
    resized = cv2.resize(square, (224, 224), interpolation=cv2.INTER_CUBIC)
    lm_224 = np.full((5, 2), np.nan, dtype=np.float32)
    if landmarks_xy is not None and np.isfinite(landmarks_xy).all():
        scale = 224.0 / float(max(1, sq))
        lm_224[:, 0] = np.clip((landmarks_xy[:, 0] - x0 + left) * scale, 0.0, 223.999)
        lm_224[:, 1] = np.clip((landmarks_xy[:, 1] - y0 + top) * scale, 0.0, 223.999)
    return resized, lm_224


def _crop_and_resize_face(bgr_half: np.ndarray, cx: float, cy: float, side: float) -> np.ndarray:
    resized, _ = _crop_and_resize_face_with_landmarks(bgr_half, cx, cy, side, None)
    return resized


def _process_dialog_side_group(task: dict[str, Any]) -> dict[str, Any]:
    """Process all utterances for one (video_path, left/right side) in one video open."""
    import cv2

    video_path = Path(task["video_path"])
    side = task["side"]
    rows = sorted(task["rows"], key=lambda r: float(r["video_start_s"]))
    output_dir = Path(task["output_dir"])
    release_root = Path(task["release_root"]) if task["release_root"] else None
    face_model = task["face_model"]
    max_seconds = float(task["max_seconds"])
    num_frames = int(task["frames"])
    ema_alpha = float(task["ema_alpha"])
    margin = float(task["margin"])
    min_std = float(task["min_std"])
    jpg_quality = int(task.get("jpg_quality", 95))
    overwrite = bool(task["overwrite"])

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []

    if not video_path.is_file():
        for r in rows:
            dropped.append({"sample_id": r["sample_id"], "reason": "missing_video_file"})
        return {"kept": kept, "dropped": dropped, "yunet_hits": 0, "total_frames": 0}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        for r in rows:
            dropped.append({"sample_id": r["sample_id"], "reason": "cannot_open_video"})
        return {"kept": kept, "dropped": dropped, "yunet_hits": 0, "total_frames": 0}

    detector = cv2.FaceDetectorYN.create(str(face_model), "", (320, 320), 0.55, 0.3, 5000)

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0 or total_frames_vid <= 0:
            for r in rows:
                dropped.append({"sample_id": r["sample_id"], "reason": "invalid_video_fps_or_frames"})
            return {"kept": kept, "dropped": dropped, "yunet_hits": 0, "total_frames": 0}
        video_dur = total_frames_vid / fps

        # Decode utterance frames sequentially and collect YuNet detections per clip
        clip_buffers: list[dict[str, Any]] = []
        dialog_boxes: list[tuple[float, float, float]] = []
        last_hw_hh: tuple[int, int] | None = None
        cur_pos = 0

        for r in rows:
            sid = r["sample_id"]
            audio_path = resolve_media(r, "audio_path", "audio_member", release_root)
            if not audio_path.is_file():
                dropped.append({"sample_id": sid, "reason": "missing_audio_file"})
                continue

            v_start = float(r["video_start_s"])
            a_start = float(r.get("audio_start_s", 0.0))
            ann_dur = float(r["duration_s"])
            if v_start < 0 or v_start >= video_dur:
                dropped.append({"sample_id": sid, "reason": "video_start_out_of_range"})
                continue

            # Determine common duration cleanly without failing on slight container tails
            v_avail = video_dur - v_start
            raw_common = min(ann_dur, v_avail)
            if raw_common < 0.25:
                dropped.append({"sample_id": sid, "reason": "shared_window_too_short"})
                continue
            dur = min(raw_common, max_seconds)
            crop_start = 0.5 * (raw_common - dur)

            try:
                waveform, audio_dur = _read_audio_segment(audio_path, a_start, crop_start, dur)
            except Exception as exc:
                dropped.append({"sample_id": sid, "reason": f"audio_error:{exc}"})
                continue

            v0 = v_start + crop_start
            first_f = max(0, math.ceil(v0 * fps - 1e-6))
            last_f = min(total_frames_vid - 1, math.ceil((v0 + dur) * fps - 1e-6) - 1)
            if first_f > last_f:
                first_f = last_f = max(0, min(total_frames_vid - 1, int(round(v0 * fps))))
            requested = v0 + (np.arange(num_frames) + 0.5) * dur / num_frames
            fids = np.clip(np.rint(requested * fps).astype(int), first_f, last_f)

            half_frames: list[np.ndarray] = []
            frame_boxes: list[tuple[float, float, float] | None] = []
            frame_landmarks: list[np.ndarray | None] = []
            stds: list[float] = []
            decode_failed = False

            for fid in fids:
                fid_i = int(fid)
                if fid_i < cur_pos or fid_i - cur_pos > 24:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fid_i)
                    cur_pos = fid_i
                while cur_pos < fid_i:
                    cap.grab()
                    cur_pos += 1
                ok, frame = cap.read()
                cur_pos += 1
                if not ok or frame is None:
                    decode_failed = True
                    break
                h, w = frame.shape[:2]
                x_mid = w // 2
                half = frame[:, :x_mid] if side == "left" else frame[:, x_mid:]
                hh, hw = half.shape[:2]
                last_hw_hh = (hw, hh)
                stds.append(float(half.std()))

                detector.setInputSize((hw, hh))
                _, det = detector.detect(half)
                box = None
                lm_raw = None
                if det is not None and len(det) > 0:
                    # Prefer highest confidence face inside speaker half-frame
                    best = det[int(np.argmax(det[:, 14]))]
                    fx, fy, fw, fh = [float(x) for x in best[:4]]
                    if math.isfinite(fx + fy + fw + fh) and fw >= 12 and fh >= 12:
                        cx = fx + 0.5 * fw
                        cy = fy + 0.5 * fh
                        s = max(fw, fh) * margin
                        box = (cx, cy, s)
                        dialog_boxes.append(box)
                        if len(best) >= 14 and np.isfinite(best[4:14]).all():
                            lm_raw = np.asarray(best[4:14], dtype=np.float32).reshape(5, 2)
                half_frames.append(half)
                frame_boxes.append(box)
                frame_landmarks.append(lm_raw)

            if decode_failed or len(half_frames) != num_frames:
                dropped.append({"sample_id": sid, "reason": "video_decode_failure"})
                continue

            if float(np.median(stds)) < min_std:
                dropped.append({"sample_id": sid, "reason": "black_target_camera"})
                continue

            clip_buffers.append(
                {
                    "row": r,
                    "waveform": waveform,
                    "half_frames": half_frames,
                    "frame_boxes": frame_boxes,
                    "frame_landmarks": frame_landmarks,
                    "fids": fids,
                    "times": (fids / fps - v0).astype(np.float32),
                    "crop_start": crop_start,
                    "duration": dur,
                }
            )
    finally:
        cap.release()

    if not clip_buffers:
        return {"kept": kept, "dropped": dropped, "yunet_hits": 0, "total_frames": 0}

    hw_ref, hh_ref = last_hw_hh if last_hw_hh is not None else (360, 240)
    if dialog_boxes:
        arr = np.asarray(dialog_boxes, dtype=np.float64)
        dialog_fallback = (float(np.median(arr[:, 0])), float(np.median(arr[:, 1])), float(np.median(arr[:, 2])))
    else:
        dialog_fallback = (0.5 * hw_ref, 0.42 * hh_ref, 0.55 * min(hw_ref, hh_ref))

    yunet_hits = 0
    total_clip_frames = 0
    output_dir.mkdir(parents=True, exist_ok=True)

    for buf in clip_buffers:
        r = buf["row"]
        sid = r["sample_id"]
        target = output_dir / f"{sid}.npz"
        hits = sum(1 for b in buf["frame_boxes"] if b is not None)
        yunet_hits += hits
        total_clip_frames += len(buf["frame_boxes"])

        smoothed = _ema_smooth_boxes(buf["frame_boxes"], dialog_fallback, ema_alpha)
        if not target.is_file() or overwrite:
            cropped_pairs = [
                _crop_and_resize_face_with_landmarks(hf, cx, cy, s, lm)
                for hf, (cx, cy, s), lm in zip(buf["half_frames"], smoothed, buf["frame_landmarks"])
            ]
            rgb_list = [p[0] for p in cropped_pairs]
            landmarks_224 = np.stack([p[1] for p in cropped_pairs], axis=0).astype(np.float32)
            meta = {
                "sample_id": sid,
                "camera_side": side,
                "crop_start_s": buf["crop_start"],
                "crop_duration_s": buf["duration"],
                "yunet_hits": hits,
                "frames": num_frames,
                "ema_alpha": ema_alpha,
                "margin": margin,
                "jpg_quality": jpg_quality,
            }
            tmp = target.with_suffix(".npz.tmp")
            payload: dict[str, Any] = {
                "audio": buf["waveform"],
                "sample_rate": np.int32(16000),
                "frame_mask": np.ones(num_frames, dtype=bool),
                "frame_times_s": buf["times"],
                "face_landmarks_224": landmarks_224,
                "metadata_json": np.asarray(json.dumps(meta)),
            }
            if jpg_quality > 0:
                blobs: list[bytes] = []
                for fr in rgb_list:
                    ok_enc, enc = cv2.imencode(
                        ".jpg",
                        cv2.cvtColor(fr, cv2.COLOR_RGB2BGR),
                        [int(cv2.IMWRITE_JPEG_QUALITY), jpg_quality],
                    )
                    if not ok_enc:
                        raise RuntimeError(f"cv2.imencode failed for {sid}")
                    blobs.append(enc.tobytes())
                payload["frames_jpg"] = np.frombuffer(b"".join(blobs), dtype=np.uint8)
                payload["jpg_lengths"] = np.asarray([len(b) for b in blobs], dtype=np.int32)
            else:
                payload["frames"] = np.stack(rgb_list)
            with tmp.open("wb") as f:
                np.savez_compressed(f, **payload)
            tmp.replace(target)

        raw_bytes = target.read_bytes()
        out_row = dict(r)
        out_row["prepared_path"] = str(target)
        out_row["prepared_bytes"] = len(raw_bytes)
        out_row["prepared_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
        out_row["camera_side"] = side
        out_row["yunet_hits"] = hits
        out_row["num_frames"] = num_frames
        out_row["audio_samples"] = int(len(buf["waveform"]))
        out_row["input_modalities"] = ["audio", "visual"]
        out_row["eligible_as_paired_AV_parent"] = True
        kept.append(out_row)

    return {"kept": kept, "dropped": dropped, "yunet_hits": yunet_hits, "total_frames": total_clip_frames}


def cmd_prepare_av(args: argparse.Namespace) -> None:
    rows = read_manifest(args.manifest)
    splits = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    release_root = Path(args.release_root) if args.release_root else None
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    face_model = str(Path(args.face_model).resolve())
    if not Path(face_model).is_file():
        raise FileNotFoundError(f"Missing YuNet ONNX model: {face_model}")

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        side = camera_side_for_utterance(r["sample_id"])
        vpath = str(resolve_media(r, "video_path", "video_member", release_root))
        groups.setdefault((vpath, side), []).append(r)

    tasks = [
        {
            "video_path": vp,
            "side": side,
            "rows": grp_rows,
            "output_dir": str(out_dir / "npz"),
            "release_root": str(release_root) if release_root else "",
            "face_model": face_model,
            "max_seconds": args.max_seconds,
            "frames": args.frames,
            "ema_alpha": args.ema_alpha,
            "margin": args.margin,
            "min_std": args.min_std,
            "jpg_quality": args.jpg_quality,
            "overwrite": args.overwrite,
        }
        for (vp, side), grp_rows in sorted(groups.items())
    ]

    t0 = time.perf_counter()
    kept_all: list[dict[str, Any]] = []
    dropped_all: list[dict[str, Any]] = []
    total_hits = 0
    total_frames = 0

    if args.workers <= 1:
        for i, task in enumerate(tasks, 1):
            res = _process_dialog_side_group(task)
            kept_all.extend(res["kept"])
            dropped_all.extend(res["dropped"])
            total_hits += res["yunet_hits"]
            total_frames += res["total_frames"]
            if i % 25 == 0 or i == len(tasks):
                print(f"[prepare-av] {i}/{len(tasks)} groups | kept={len(kept_all)} dropped={len(dropped_all)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_process_dialog_side_group, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                kept_all.extend(res["kept"])
                dropped_all.extend(res["dropped"])
                total_hits += res["yunet_hits"]
                total_frames += res["total_frames"]
                if i % 25 == 0 or i == len(tasks):
                    print(f"[prepare-av] {i}/{len(tasks)} groups | kept={len(kept_all)} dropped={len(dropped_all)}", flush=True)

    # Restore exact source order
    kept_by_id = {r["sample_id"]: r for r in kept_all}
    ordered_kept = [kept_by_id[r["sample_id"]] for r in rows if r["sample_id"] in kept_by_id]

    out_manifest = out_dir / "manifest_av.jsonl"
    out_splits = out_dir / "splits_av.json"
    write_manifest(out_manifest, ordered_kept)

    kept_set = set(kept_by_id)
    new_folds = []
    for fspec in splits["folds"]:
        nf = dict(fspec)
        for part in ("train", "val", "test"):
            nf[part] = [sid for sid in fspec[part] if sid in kept_set]
        new_folds.append(nf)
    out_split_obj = dict(splits)
    out_split_obj["folds"] = new_folds
    out_split_obj["manifest_sha256"] = hashlib.sha256(out_manifest.read_bytes()).hexdigest()
    out_split_obj["manifest_count"] = len(ordered_kept)
    out_split_obj["input_modalities"] = 2
    out_split_obj["eligible_as_paired_AV_parent"] = True
    out_split_obj["protocol"] = "iemocap_full4_av_minimal_auto"
    write_json(out_splits, out_split_obj)

    reason_counts = dict(Counter(d["reason"] for d in dropped_all))
    summary = {
        "requested": len(rows),
        "kept": len(ordered_kept),
        "dropped": len(dropped_all),
        "drop_reasons": reason_counts,
        "yunet_frame_hit_rate": (total_hits / total_frames) if total_frames else 0.0,
        "elapsed_s": time.perf_counter() - t0,
        "manifest": str(out_manifest),
        "splits": str(out_splits),
        "folds_counts": [{p: len(f[p]) for p in ("train", "val", "test")} for f in new_folds],
    }
    write_json(out_dir / "prepare_summary.json", summary)
    write_json(out_dir / "dropped_samples.json", dropped_all)
    if getattr(args, "report_dir", ""):
        rdir = Path(args.report_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        for name in ("prepare_summary.json", "dropped_samples.json", "manifest_av.jsonl", "splits_av.json"):
            (rdir / name).write_bytes((out_dir / name).read_bytes())
    print(f"[prepare-av] Done in {summary['elapsed_s']:.1f}s: kept={len(ordered_kept)} dropped={len(dropped_all)} reasons={reason_counts}", flush=True)


def _parse_unfreeze_layers(variant: str) -> int:
    m = re.search(r"ft(\d+)", variant)
    return int(m.group(1)) if m else 0


def _audio_config(variant: str) -> dict[str, Any]:
    unfreeze = _parse_unfreeze_layers(variant)
    # Use batch_size=8, accum=4 when unfreezing audio layers on 7.0s sequences to keep VRAM bounded.
    bs = 8 if unfreeze > 0 else 16
    accum = 4 if unfreeze > 0 else 2
    return {
        "schema_version": 1,
        "experiment_name": variant,
        "dataset": "iemocap",
        "seed": 2026,
        "model": {
            "branch": "audio",
            "variant": "a1" if variant.startswith("a1") else "a0",
            "pretrained_name": "microsoft/wavlm-large",
            "revision": "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c",
            "freeze_backbone": (unfreeze == 0),
            "unfreeze_last_n": unfreeze,
            "temporal_dim": 512,
            "temporal_heads": 8,
            "temporal_layers": 2,
            "pooling_queries": 4,
            "position_scale": 10.0,
            "dropout": 0.25,
            "sample_rate": 16000,
            "local_files_only": True,
        },
        "training": {
            "batch_size": bs,
            "accumulation_steps": accum,
            "epochs": 20,
            "patience": 5,
            "num_workers": 2,
            "backbone_lr": 1e-5,
            "head_lr": 1e-4,
            "layer_mix_lr": 1e-3,
            "weight_decay": 0.005,
            "warmup_fraction": 0.1,
            "label_smoothing": 0.1,
            "gradient_clip": 1.0,
            "precision": "bf16",
            "selection_metric": "uar",
        },
    }


def _visual_config(variant: str) -> dict[str, Any]:
    unfreeze = _parse_unfreeze_layers(variant)
    return {
        "schema_version": 1,
        "experiment_name": variant,
        "dataset": "iemocap",
        "seed": 2026,
        "model": {
            "branch": "visual",
            "variant": "v1",
            "pretrained_name": "openai/clip-vit-base-patch16",
            "revision": "57c216476eefef5ab752ec549e440a49ae4ae5f3",
            "freeze_backbone": (unfreeze == 0),
            "unfreeze_last_n": unfreeze,
            "temporal_dim": 256,
            "temporal_layers": 1,
            "temporal_heads": 4,
            "position_scale": 10.0,
            "dropout": 0.35 if unfreeze == 0 else 0.3,
            "sample_rate": 16000,
            "local_files_only": True,
        },
        "training": {
            "batch_size": 8,
            "accumulation_steps": 4,
            "epochs": 25,
            "patience": 7,
            "num_workers": 2,
            "backbone_lr": 5e-6,
            "head_lr": 1e-4,
            "layer_mix_lr": 1e-3,
            "weight_decay": 0.01,
            "warmup_fraction": 0.1,
            "label_smoothing": 0.1,
            "gradient_clip": 1.0,
            "precision": "bf16",
            "selection_metric": "uar",
            "cache_visual_features": (unfreeze == 0),
        },
    }


def _summarize_unimodal_folds(out_root: Path, folds: list[int], tag: str) -> dict[str, Any]:
    rows = []
    has_all_test = True
    for f in folds:
        fs = json.loads((out_root / f"fold{f}" / "fit" / "fit_summary.json").read_text(encoding="utf-8"))
        test_json = out_root / f"fold{f}" / "test" / "metrics.json"
        if test_json.is_file():
            ts = json.loads(test_json.read_text(encoding="utf-8"))
            rows.append({"fold": f, "val_uar": fs["best_validation_value"], "test_uar": ts["metrics"]["uar"], "test_wa": ts["metrics"]["wa"], "test_macro_f1": ts["metrics"]["macro_f1"]})
        else:
            has_all_test = False
            rows.append({"fold": f, "val_uar": fs["best_validation_value"]})
    summary: dict[str, Any] = {
        "tag": tag,
        "folds": folds,
        "val_uar_mean": float(np.mean([r["val_uar"] for r in rows])),
        "val_uar_std": float(np.std([r["val_uar"] for r in rows])),
        "test_evaluated": has_all_test,
        "per_fold": rows,
    }
    if has_all_test:
        summary.update(
            {
                "test_uar_mean": float(np.mean([r["test_uar"] for r in rows])),
                "test_uar_std": float(np.std([r["test_uar"] for r in rows])),
                "test_wa_mean": float(np.mean([r["test_wa"] for r in rows])),
                "test_macro_f1_mean": float(np.mean([r["test_macro_f1"] for r in rows])),
            }
        )
    write_json(out_root / "five_fold_summary.json", summary)
    return summary


def cmd_train_unimodal(args: argparse.Namespace, branch: str) -> None:
    _bind_iemo_dataset()
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cfg = _audio_config(args.variant) if branch == "audio" else _visual_config(args.variant)
    cfg["seed"] = args.seed
    if getattr(args, "batch_size", None):
        cfg["training"]["batch_size"] = int(args.batch_size)
    if getattr(args, "accum_steps", None):
        cfg["training"]["accumulation_steps"] = int(args.accum_steps)
    if args.device == "cpu":
        cfg["training"]["precision"] = "fp32"
        cfg["training"]["num_workers"] = 0

    for f in args.folds:
        fit_dir = out_root / f"fold{f}" / "fit"
        if not (fit_dir / "best.pt").is_file() or args.overwrite:
            print(f"[train-{branch}] Fitting Fold {f} ({args.variant})...", flush=True)
            run_training(cfg, args.manifest, args.splits, f, fit_dir, device=args.device)
        test_dir = out_root / f"fold{f}" / "test"
        if not getattr(args, "val_only", False) and (not (test_dir / "metrics.json").is_file() or args.overwrite):
            print(f"[train-{branch}] Evaluating Fold {f} test (once-only)...", flush=True)
            test_checkpoint(fit_dir / "best.pt", args.manifest, args.splits, test_dir, device=args.device)

    summary = _summarize_unimodal_folds(out_root, list(args.folds), f"{branch}:{args.variant}")
    if summary.get("test_evaluated"):
        print(f"[train-{branch}] Summary: val_UAR={summary['val_uar_mean']*100:.2f}%, test_UAR={summary['test_uar_mean']*100:.2f}% +/- {summary['test_uar_std']*100:.2f}%", flush=True)
    else:
        print(f"[train-{branch}] Val-only Summary: val_UAR={summary['val_uar_mean']*100:.2f}% (test not touched)", flush=True)


# ---------------------------------------------------------------------------
# Compact Cache + 4-Class Multimodal Fusion (Fixed Linear / PoE / Learnable)
# ---------------------------------------------------------------------------

class IemoCompactDataset(Dataset):
    def __init__(self, bundle_path: Path):
        self.data = torch.load(bundle_path, map_location="cpu", weights_only=True)
        self.ids = list(self.data["sample_ids"])
        self.labels = self.data["labels"].long()
        self.pa = self.data["audio_logits"].softmax(dim=-1)
        self.pv = self.data["visual_logits"].softmax(dim=-1)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "sample_id": self.ids[idx],
            "label": int(self.labels[idx]),
            "audio_penult": self.data["audio_penult"][idx],
            "audio_logits": self.data["audio_logits"][idx],
            "visual_penult": self.data["visual_penult"][idx],
            "visual_logits": self.data["visual_logits"][idx],
        }


def _collate_iemo_compact(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "ids": [r["sample_id"] for r in rows],
        "labels": torch.tensor([r["label"] for r in rows], dtype=torch.long),
        "audio_penult": torch.stack([r["audio_penult"] for r in rows], dim=0),
        "audio_logits": torch.stack([r["audio_logits"] for r in rows], dim=0),
        "visual_penult": torch.stack([r["visual_penult"] for r in rows], dim=0),
        "visual_logits": torch.stack([r["visual_logits"] for r in rows], dim=0),
    }


def _load_iemocap_branch(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt["metadata"]["config"]
    model_cfg = dict(cfg["model"])
    try:
        model = build_model(model_cfg, NUM_CLASSES)
    except Exception:
        model_cfg["local_files_only"] = True
        model = build_model(model_cfg, NUM_CLASSES)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()
    return model, cfg


@torch.inference_mode()
def _extract_branch_compact(
    ckpt_path: Path,
    records: list[dict[str, Any]],
    modality: str,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    _bind_iemo_dataset()
    model, _ = _load_iemocap_branch(ckpt_path, device)

    ds = IemoAVDataset(records, modality, training=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_batch)
    ids, labels, penults, logits = [], [], [], []
    precision = "bf16" if device.type == "cuda" else "fp32"

    for raw in loader:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in raw.items()}
        with autocast_context(device, precision):
            if modality == "audio":
                audio = batch["audio"]
                feat_lengths = model.backbone._get_feat_extract_output_lengths(batch["audio_mask"].sum(dim=-1))
                out = model.backbone(audio, attention_mask=batch["audio_mask"], output_hidden_states=True)
                weights = model.layer_mix_logits.softmax(dim=0)
                seq = sum(w.to(s.dtype) * s for w, s in zip(weights, out.hidden_states))
                fmask = torch.arange(seq.shape[1], device=audio.device)[None] < feat_lengths[:, None]
                seq = seq.masked_fill(~fmask.unsqueeze(-1), 0)
                pooled = masked_stats(seq, fmask)
            else:
                seq = model.encode_frames(batch)
                if getattr(model, "variant", "v1") == "v1":
                    seq = model.temporal(seq, batch["frame_mask"], batch["frame_times_s"])
                pooled = masked_mean(seq, batch["frame_mask"])
            pen = model.classifier[:3](pooled)
            log = model.classifier(pooled)
        ids.extend(raw["ids"])
        labels.append(raw["labels"].cpu())
        penults.append(pen.float().cpu())
        logits.append(log.float().cpu())

    return {
        "sample_ids": ids,
        "labels": torch.cat(labels, dim=0),
        f"{modality}_penult": torch.cat(penults, dim=0),
        f"{modality}_logits": torch.cat(logits, dim=0),
    }


class IemoLearnablePoeFusion(nn.Module):
    """4-class Audio-prior bounded PoE + Modality Dropout + Calibrated Visual Logits + Bounded Residual."""

    def __init__(
        self,
        proj_dim: int = 96,
        dropout: float = 0.5,
        drop_a: float = 0.15,
        drop_v: float = 0.40,
        max_delta: float = 0.6,
        noise_std_a: float = 0.10,
        noise_std_v: float = 0.25,
    ):
        super().__init__()
        self.drop_a = drop_a
        self.drop_v = drop_v
        self.max_delta = max_delta
        self.noise_std_a = noise_std_a
        self.noise_std_v = noise_std_v
        init_sa = math.log((0.60 - 0.50) / (0.85 - 0.60))
        self.s_a = nn.Parameter(torch.full((1, NUM_CLASSES), init_sa))
        self.s_tv = nn.Parameter(torch.zeros(1, 1))
        self.log_tau = nn.Parameter(torch.zeros(1))
        self.class_bias = nn.Parameter(torch.zeros(1, NUM_CLASSES))
        self.a_enc = nn.Sequential(nn.LayerNorm(512), nn.Dropout(dropout), nn.Linear(512, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())
        self.v_enc = nn.Sequential(nn.LayerNorm(512), nn.Dropout(dropout), nn.Linear(512, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())
        self.delta_head = nn.Sequential(
            nn.LayerNorm(proj_dim * 4),
            nn.Dropout(dropout),
            nn.Linear(proj_dim * 4, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, NUM_CLASSES),
        )
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        tv = 1.0 + 1.5 * torch.sigmoid(self.s_tv)
        log_pa = F.log_softmax(batch["audio_logits"].float(), dim=-1)
        log_pv = F.log_softmax(batch["visual_logits"].float() / tv, dim=-1)
        ha, hv = batch["audio_penult"].float(), batch["visual_penult"].float()
        if self.training:
            if self.noise_std_a > 0:
                ha = ha + torch.randn_like(ha) * self.noise_std_a
            if self.noise_std_v > 0:
                hv = hv + torch.randn_like(hv) * self.noise_std_v

        bsz = log_pa.shape[0]
        if self.training:
            ka = (torch.rand(bsz, 1, device=log_pa.device) >= self.drop_a).float()
            kv = (torch.rand(bsz, 1, device=log_pa.device) >= self.drop_v).float()
            none_kept = (ka + kv) == 0
            ka = torch.where(none_kept, torch.ones_like(ka), ka)
        else:
            ka = torch.ones(bsz, 1, device=log_pa.device)
            kv = torch.ones(bsz, 1, device=log_pa.device)

        wa = 0.50 + 0.35 * torch.sigmoid(self.s_a)
        wv = 1.0 - wa
        tau = 0.7 + 0.6 * torch.sigmoid(self.log_tau)
        scale = 1.0 / (ka * wa + kv * wv).clamp_min(1e-6)
        anchor = tau * scale * (ka * wa * log_pa + kv * wv * log_pv) + self.class_bias
        za = self.a_enc(ha) * ka
        zv = self.v_enc(hv) * kv
        delta = self.max_delta * torch.tanh(self.delta_head(torch.cat([za, zv, za * zv, za - zv], dim=-1))) * (ka * kv)
        return {"logits": anchor + delta}


def cmd_extract_and_fuse(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    audio_root = Path(args.audio_runs)
    visual_root = Path(args.visual_runs)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    folds = list(args.folds)

    for f in folds:
        fdir = cache_dir / f"fold{f}"
        fdir.mkdir(parents=True, exist_ok=True)
        if not all((fdir / f"{p}.pt").is_file() for p in ("train", "val", "test")) or args.overwrite:
            by_id, _, fspec = load_protocol(args.manifest, args.splits, f)
            a_ckpt = audio_root / f"fold{f}" / "fit" / "best.pt"
            v_ckpt = visual_root / f"fold{f}" / "fit" / "best.pt"
            for part in ("train", "val", "test"):
                recs = [by_id[sid] for sid in fspec[part]]
                ad = _extract_branch_compact(a_ckpt, recs, "audio", device, args.batch_size)
                vd = _extract_branch_compact(v_ckpt, recs, "visual", device, args.batch_size)
                assert ad["sample_ids"] == vd["sample_ids"]
                torch.save({**ad, "visual_penult": vd["visual_penult"], "visual_logits": vd["visual_logits"]}, fdir / f"{part}.pt")
            print(f"[iemo-fusion] Extracted compact cache fold {f}", flush=True)

    # Strict val-only training for all folds, then once-only test evaluation
    fold_details = []
    for f in folds:
        seed_all(args.seed)
        tr = IemoCompactDataset(cache_dir / f"fold{f}" / "train.pt")
        va = IemoCompactDataset(cache_dir / f"fold{f}" / "val.pt")
        tr_loader = DataLoader(tr, batch_size=64, shuffle=True, collate_fn=_collate_iemo_compact)
        va_loader = DataLoader(va, batch_size=64, shuffle=False, collate_fn=_collate_iemo_compact)
        model = IemoLearnablePoeFusion().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.1)
        sched = schedule(opt, len(tr_loader) * 40, 0.15)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        fit_dir = out_root / f"fold{f}" / "fit"
        fit_dir.mkdir(parents=True, exist_ok=True)
        best, stale, best_ep, hist = -math.inf, 0, -1, []
        tcfg = {"accumulation_steps": 1, "precision": "fp32", "label_smoothing": 0.05, "gradient_clip": 1.0, "log_every_batches": 999999}
        for ep in range(1, 41):
            if stale >= 12:
                break
            t0 = time.perf_counter()
            tm = train_epoch(model, tr_loader, opt, sched, scaler, device, tcfg)
            vm, _ = evaluate_model(model, va_loader, device, NUM_CLASSES, "fp32")
            imp = vm["uar"] > best
            hist.append({"epoch": ep, "train": tm, "val": vm, "seconds": time.perf_counter() - t0, "lr": [g["lr"] for g in opt.param_groups], "selected": imp})
            if imp:
                best, stale, best_ep = vm["uar"], 0, ep
                torch.save({"state_dict": model.state_dict(), "epoch": ep, "val_metrics": vm}, fit_dir / "best.pt")
            else:
                stale += 1
        fit_sum = {"fold": f, "best_epoch": best_ep, "best_validation_value": best, "selection_metric": "uar", "epochs_completed": len(hist)}
        write_json(fit_dir / "fit_summary.json", fit_sum)
        write_fit_report(fit_dir, hist, fit_sum)

    for f in folds:
        te = IemoCompactDataset(cache_dir / f"fold{f}" / "test.pt")
        te_loader = DataLoader(te, batch_size=64, shuffle=False, collate_fn=_collate_iemo_compact)
        ckpt = torch.load(out_root / f"fold{f}" / "fit" / "best.pt", map_location="cpu", weights_only=True)
        model = IemoLearnablePoeFusion().to(device)
        model.load_state_dict(ckpt["state_dict"])
        tm, rows = evaluate_model(model, te_loader, device, NUM_CLASSES, "fp32")
        y = te.labels.numpy()
        refs = {
            "A001_audio": classification_metrics(y, te.pa.argmax(-1).numpy(), NUM_CLASSES),
            "V001_visual": classification_metrics(y, te.pv.argmax(-1).numpy(), NUM_CLASSES),
            "AV001_linear_060_040": classification_metrics(y, (0.6 * te.pa + 0.4 * te.pv).argmax(-1).numpy(), NUM_CLASSES),
            "PoE_fixed_060_040": classification_metrics(y, (0.6 * te.pa.clamp_min(EPS).log() + 0.4 * te.pv.clamp_min(EPS).log()).argmax(-1).numpy(), NUM_CLASSES),
        }
        test_dir = out_root / f"fold{f}" / "test"
        write_classification_report(test_dir, tm, IEMO_CLASSES, f"IEMOCAP Learnable PoE Test fold {f}")
        write_predictions(test_dir / "predictions.csv", rows, IEMO_CLASSES)
        write_json(test_dir / "metrics.json", {"fold": f, "learnable": tm, "refs": refs})
        fold_details.append({"fold": f, "learnable_test_uar": tm["uar"], "learnable_test_wa": tm["wa"], "learnable_test_f1": tm["macro_f1"], **{k: v["uar"] for k, v in refs.items()}})
        print(f"[iemo-fusion] Fold {f} TEST: A001={refs['A001_audio']['uar']*100:.2f}%, V001={refs['V001_visual']['uar']*100:.2f}%, AV001={refs['AV001_linear_060_040']['uar']*100:.2f}%, PoE={refs['PoE_fixed_060_040']['uar']*100:.2f}%, Learnable={tm['uar']*100:.2f}%", flush=True)

    summary = {
        "folds": folds,
        "means": {k: float(np.mean([r[k] for r in fold_details])) for k in fold_details[0] if k != "fold"},
        "stds": {k: float(np.std([r[k] for r in fold_details])) for k in fold_details[0] if k != "fold"},
        "per_fold": fold_details,
    }
    write_json(out_root / "five_fold_summary.json", summary)
    print("[iemo-fusion] Overall TEST means:", {k: f"{v*100:.2f}%" for k, v in summary["means"].items()}, flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("prepare-av")
    pa.add_argument("--manifest", default=str(DEFAULT_IEMO_MANIFEST))
    pa.add_argument("--splits", default=str(DEFAULT_IEMO_SPLITS))
    pa.add_argument("--release-root", default="/root/autodl-tmp/ser-data/IEMOCAP/verified_IEMOCAP_PARTS_INGEST_20261104R1")
    pa.add_argument("--face-model", default=str(DEFAULT_YUNET_ONNX))
    pa.add_argument("--output-dir", default="/root/autodl-tmp/ser-data/IEMOCAP/av_minimal_7s_5492")
    pa.add_argument("--report-dir", default="")
    pa.add_argument("--max-seconds", type=float, default=7.0)
    pa.add_argument("--frames", type=int, default=16)
    pa.add_argument("--ema-alpha", type=float, default=0.35)
    pa.add_argument("--margin", type=float, default=1.25)
    pa.add_argument("--min-std", type=float, default=2.0)
    pa.add_argument("--jpg-quality", type=int, default=95)
    pa.add_argument("--workers", type=int, default=4)
    pa.add_argument("--overwrite", action="store_true")

    for name in ("train-audio", "train-visual"):
        tu = sub.add_parser(name)
        tu.add_argument("--manifest", required=True)
        tu.add_argument("--splits", required=True)
        tu.add_argument("--variant", default="a0_ft0" if name == "train-audio" else "v1_cached")
        tu.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
        tu.add_argument("--output-dir", required=True)
        tu.add_argument("--seed", type=int, default=2026)
        tu.add_argument("--batch-size", type=int, default=None)
        tu.add_argument("--accum-steps", type=int, default=None)
        tu.add_argument("--val-only", action="store_true", help="Fit and evaluate val only; defer test until config is locked")
        tu.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        tu.add_argument("--overwrite", action="store_true")

    ef = sub.add_parser("extract-and-fuse")
    ef.add_argument("--manifest", required=True)
    ef.add_argument("--splits", required=True)
    ef.add_argument("--audio-runs", required=True)
    ef.add_argument("--visual-runs", required=True)
    ef.add_argument("--cache-dir", default="/root/autodl-tmp/ser-compact-cache/IEMOCAP")
    ef.add_argument("--output-dir", default="/root/autodl-tmp/ser-runs/IEMOCAP/multimodal/AV002_learnable_poe")
    ef.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ef.add_argument("--batch-size", type=int, default=16)
    ef.add_argument("--seed", type=int, default=2026)
    ef.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ef.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.cmd == "prepare-av":
        cmd_prepare_av(args)
    elif args.cmd == "train-audio":
        cmd_train_unimodal(args, "audio")
    elif args.cmd == "train-visual":
        cmd_train_unimodal(args, "visual")
    elif args.cmd == "extract-and-fuse":
        cmd_extract_and_fuse(args)


if __name__ == "__main__":
    main()
