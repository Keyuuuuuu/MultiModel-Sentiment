"""Prepare one shared audio/face cohort; failures never silently change its members."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from .manifest import assert_media_file, read_manifest, sha256_file, write_manifest


def load_rois(path):
    """CSV: dialog_id,speaker,x0,y0,x1,y1,confirmed; coordinates normalized to [0,1]."""
    rois = {}
    if path is None:
        return rois
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["dialog_id"], row["speaker"])
            if key in rois:
                raise ValueError(f"Duplicate target ROI: {key}")
            if row["confirmed"].strip().lower() not in {"true", "1", "yes"}:
                raise ValueError(f"Target identity must be manually confirmed: {key}")
            box = tuple(float(row[k]) for k in ["x0", "y0", "x1", "y1"])
            x0, y0, x1, y1 = box
            if not all(math.isfinite(v) for v in box) or not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError(f"Invalid normalized ROI: {key}: {box}")
            rois[key] = box
    return rois


def load_offsets(path):
    """Positive video_offset_s advances the video source time relative to annotation."""
    offsets = {}
    if path is None:
        return offsets
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            sid = row["sample_id"]
            value = float(row["video_offset_s"])
            if sid in offsets or not math.isfinite(value) or not row.get("reason", "").strip():
                raise ValueError(f"Offset needs unique ID, finite value and evidence/reason: {sid}")
            offsets[sid] = {"video_offset_s": value, "reason": row["reason"]}
    return offsets


def shared_window(audio_duration, video_available, annotated_duration, max_seconds, tolerance=.25):
    """Window in utterance coordinates; mismatch beyond tolerance must be investigated."""
    numbers = [audio_duration, video_available, max_seconds, tolerance]
    if not all(math.isfinite(x) for x in numbers) or min(audio_duration, video_available, max_seconds) <= 0 or tolerance < 0:
        raise ValueError("Invalid durations/window parameters")
    expected = audio_duration if annotated_duration is None else float(annotated_duration)
    if not math.isfinite(expected) or expected <= 0:
        raise ValueError("Invalid annotation duration")
    if abs(audio_duration - expected) > tolerance:
        raise ValueError(f"Audio/annotation duration mismatch: {audio_duration:.3f} vs {expected:.3f}s")
    if video_available + tolerance < expected:
        raise ValueError(f"Video ends before utterance: {video_available:.3f} < {expected:.3f}s")
    common_duration = min(audio_duration, video_available, expected)
    if common_duration < .1:
        raise ValueError("Shared interval shorter than 0.1s")
    length = min(common_duration, max_seconds)
    return (common_duration - length) / 2, length


def stable_square_box(boxes, width, height, margin=1.15):
    """Use one spatial box for a complete clip, avoiding detector-induced fake motion."""
    import numpy as np

    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or len(boxes) == 0 or not np.isfinite(boxes).all():
        raise ValueError("Expected nonempty finite [N,4] xyxy face boxes")
    if (boxes[:, 2:] <= boxes[:, :2]).any() or width < 1 or height < 1 or margin < 1:
        raise ValueError("Invalid face geometry")
    lo, hi = boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)
    center = (lo + hi) / 2
    side = max(hi - lo) * margin
    # Clipping can make this rectangular near image borders; retain exact geometry.
    x0, y0 = np.floor(center - side / 2).astype(int)
    x1, y1 = np.ceil(center + side / 2).astype(int)
    result = (max(0, x0), max(0, y0), min(width, x1), min(height, y1))
    if result[2] - result[0] < 8 or result[3] - result[1] < 8:
        raise ValueError("Face crop is too small")
    return result


def _read_face_frames(video_path, video_start, duration, count, detector, normalized_roi):
    import cv2
    import numpy as np

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Cannot decode video: {video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0 or total <= 0:
            raise ValueError("Video has invalid frame count or FPS; inspect with ffprobe")
        requested = video_start + (np.arange(count) + .5) * duration / count
        frame_ids = np.rint(requested * fps).astype(int)
        first_in_window = math.ceil(video_start * fps - 1e-6)
        last_in_window = math.ceil((video_start + duration) * fps - 1e-6) - 1
        if first_in_window > last_in_window:
            raise ValueError("No video frames inside shared interval")
        frame_ids = np.clip(frame_ids, first_in_window, last_in_window)
        if (frame_ids < 0).any() or (frame_ids >= total).any():
            raise ValueError("Requested synchronized frame falls outside video")
        raw_frames, boxes, timestamps = [], [], []
        expected_shape = None
        for frame_id in frame_ids:
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_id)):
                raise ValueError(f"Video decoder cannot seek to frame {frame_id}")
            success, frame = capture.read()
            if not success or frame is None:
                raise ValueError(f"Video decoding failure at frame {frame_id}")
            actual = int(round(capture.get(cv2.CAP_PROP_POS_FRAMES))) - 1
            if actual != frame_id:
                raise ValueError(f"Inaccurate frame seek: requested {frame_id}, read {actual}")
            height, width = frame.shape[:2]
            if expected_shape is None:
                expected_shape = (height, width)
            elif expected_shape != (height, width):
                raise ValueError("Video spatial resolution changes inside utterance")
            # OpenCV frame-index/fps assumes CFR. Report this explicitly for later audit.
            timestamps.append(frame_id / fps - video_start)
            if normalized_roi is None:
                x0, y0, x1, y1 = 0, 0, width, height
            else:
                rx0, ry0, rx1, ry1 = normalized_roi
                x0, y0 = int(rx0 * width), int(ry0 * height)
                x1, y1 = int(math.ceil(rx1 * width)), int(math.ceil(ry1 * height))
            region = frame[y0:y1, x0:x1]
            if min(region.shape[:2]) < 8:
                raise ValueError("Confirmed target ROI is too small")
            detector.setInputSize((region.shape[1], region.shape[0]))
            _, detected = detector.detect(region)
            if detected is None or len(detected) != 1:
                n = 0 if detected is None else len(detected)
                raise ValueError(f"Expected one face inside target ROI, detected {n} at video frame {frame_id}")
            fx, fy, fw, fh = detected[0, :4].tolist()
            if not all(math.isfinite(v) for v in (fx, fy, fw, fh)) or min(fw, fh) <= 0:
                raise ValueError("Invalid face detector geometry")
            boxes.append([fx + x0, fy + y0, fx + x0 + fw, fy + y0 + fh])
            raw_frames.append(frame)
        crop_box = stable_square_box(boxes, width, height)
        # Keep the final crop inside the manually confirmed target region.
        cx0, cy0, cx1, cy1 = crop_box
        crop_box = (max(cx0, x0), max(cy0, y0), min(cx1, x1), min(cy1, y1))
        cx0, cy0, cx1, cy1 = crop_box
        if min(cx1 - cx0, cy1 - cy0) < 8:
            raise ValueError("Target-clipped face crop is too small")
        faces = []
        for frame in raw_frames:
            rgb = cv2.cvtColor(frame[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2RGB)
            # Letterbox to preserve geometry if the frame or target ROI clipped the square.
            h, w = rgb.shape[:2]
            side = max(h, w)
            top, left = (side - h) // 2, (side - w) // 2
            square = cv2.copyMakeBorder(rgb, top, side - h - top, left, side - w - left, cv2.BORDER_REPLICATE)
            faces.append(cv2.resize(square, (224, 224), interpolation=cv2.INTER_CUBIC))
        return {"frames": np.stack(faces), "frame_mask": np.ones(count, dtype=bool),
                "frame_times_s": np.asarray(timestamps, dtype=np.float32),
                "frame_indices": frame_ids.astype(np.int64),
                "face_boxes_xyxy": np.asarray(boxes, dtype=np.float32),
                "crop_box_xyxy": np.asarray(crop_box, dtype=np.int32)}, fps, total
    finally:
        capture.release()


def prepare_record(row, output_dir, detector, rois, *, max_seconds, frames, offsets=None,
                   tolerance=.25, face_model_sha256=None):
    import cv2
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    sid = row["sample_id"]
    output_dir = Path(output_dir).resolve()
    target = output_dir / f"{sid}.npz"
    if target.exists():
        raise ValueError(f"Prepared NPZ already exists; choose a new versioned output directory: {target}")
    normalized_roi = rois.get((row["dialog_id"], row["speaker"]))
    if row["dataset"] == "iemocap" and normalized_roi is None:
        raise ValueError(f"Missing manually confirmed dialog/speaker ROI: {row['dialog_id']}, {row['speaker']}")
    assert_media_file(row["audio_path"])
    assert_media_file(row["video_path"])
    audio, sample_rate = sf.read(row["audio_path"], dtype="float32", always_2d=True)
    if sample_rate <= 0 or not np.isfinite(audio).all() or len(audio) == 0:
        raise ValueError("Invalid audio stream")
    # Official utterance WAVs expected mono; averaging distinct conversation channels
    # would mix speakers and cannot be an implicit preprocessing operation.
    if audio.shape[1] != 1:
        raise ValueError(f"Expected mono target utterance WAV, found {audio.shape[1]} channels")
    audio = audio[:, 0]
    audio_start = float(row.get("audio_start_s", 0))
    offset_entry = (offsets or {}).get(sid, {"video_offset_s": 0.0, "reason": "source timestamps; no correction"})
    video_start = float(row["video_start_s"]) + offset_entry["video_offset_s"]
    if min(audio_start, video_start) < 0:
        raise ValueError("Negative source start after alignment correction")
    capture = cv2.VideoCapture(row["video_path"])
    try:
        if not capture.isOpened():
            raise ValueError("Cannot open source video")
        fps, total = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not math.isfinite(fps) or fps <= 0 or total <= 0:
            raise ValueError("Cannot determine video duration")
        video_duration = total / fps
    finally:
        capture.release()
    audio_duration = len(audio) / sample_rate - audio_start
    video_available = video_duration - video_start
    if row["dataset"] == "crema" and abs(audio_duration - video_available) > tolerance:
        raise ValueError(f"CREMA WAV/video duration mismatch: {audio_duration:.3f} vs {video_available:.3f}s")
    crop_start, duration = shared_window(audio_duration, video_available, row["duration_s"], max_seconds, tolerance)
    start_index = round((audio_start + crop_start) * sample_rate)
    stop_index = round((audio_start + crop_start + duration) * sample_rate)
    waveform = audio[start_index:stop_index]
    if sample_rate != 16000:
        divisor = math.gcd(int(sample_rate), 16000)
        waveform = resample_poly(waveform, 16000 // divisor, int(sample_rate) // divisor)
    # Preserve raw amplitudes and pauses for future prosody/RMS traces.
    waveform = np.asarray(waveform, dtype=np.float32)
    if len(waveform) < 1600 or not np.isfinite(waveform).all():
        raise ValueError("Prepared audio is invalid or too short")
    video_data, fps, total = _read_face_frames(row["video_path"], video_start + crop_start, duration,
                                             frames, detector, normalized_roi)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {"sample_id": sid, "crop_start_s": crop_start, "crop_duration_s": duration,
                "audio_source_start_s": audio_start + crop_start,
                "video_source_start_s": video_start + crop_start,
                "audio_source_rate": sample_rate, "audio_source_channels": 1,
                "audio_original_duration_s": audio_duration,
                "video_original_duration_s": video_duration, "video_fps": fps,
                "timestamp_source": "frame_index/fps; constant-frame-rate assumption requires source audit",
                "video_offset": offset_entry, "target_roi_normalized": normalized_roi,
                "target_identity_source": "manually_confirmed_roi" if normalized_roi else "single_face_in_CREMA_frame",
                "face_model_sha256": face_model_sha256,
                "normalization": "none; raw amplitude retained", "temporal_policy": "fixed_center_shared_window",
                "crop_policy": "clip_union_square_margin_1.15_target_clipped_replicate_letterbox"}
    tmp = target.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, audio=waveform, sample_rate=np.int32(16000),
                            metadata_json=np.asarray(json.dumps(metadata)), **video_data)
    tmp.replace(target)
    return dict(row, prepared_path=str(target), prepared_sha256=sha256_file(target),
                preparation=metadata, num_frames=frames, audio_samples=len(waveform))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--output-manifest", required=True)
    parser.add_argument("--max-seconds", type=float, required=True)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--face-model", required=True, help="OpenCV 4.x: face_detection_yunet_2023mar.onnx")
    parser.add_argument("--roi-csv", help="Required IEMOCAP target-speaker ROI annotations")
    parser.add_argument("--offsets-csv", help="Optional reviewed sample-specific video timing corrections")
    parser.add_argument("--duration-tolerance", type=float, default=.25)
    args = parser.parse_args()
    if args.frames < 1 or args.max_seconds <= 0:
        parser.error("frames and max-seconds must be positive")
    output_manifest = Path(args.output_manifest)
    if output_manifest.exists():
        raise ValueError("Output manifest already exists; choose a new versioned path")
    existing_npz = next(Path(args.output_dir).glob("*.npz"), None)
    if existing_npz is not None:
        raise ValueError(f"Output directory contains existing NPZs ({existing_npz}); choose a NEW versioned directory. "
                         "After any failure, retain its audit and rerun in a new directory.")
    records = read_manifest(args.manifest)
    rois, offsets = load_rois(args.roi_csv), load_offsets(args.offsets_csv)
    unknown_offsets = set(offsets) - {r["sample_id"] for r in records}
    if unknown_offsets:
        raise ValueError(f"Timing correction IDs not in cohort: {sorted(unknown_offsets)}")
    if records[0]["dataset"] == "iemocap":
        missing = sorted({(r["dialog_id"], r["speaker"]) for r in records} - set(rois))
        if missing:
            raise ValueError(f"Missing confirmed target ROIs ({len(missing)} pairs); first entries: {missing[:10]}")
    assert_media_file(args.face_model)
    face_hash = sha256_file(args.face_model)
    import cv2
    detector = cv2.FaceDetectorYN.create(str(args.face_model), "", (320, 320), .9, .3, 5000)
    prepared, failures = [], []
    for i, row in enumerate(records):
        try:
            prepared.append(prepare_record(row, args.output_dir, detector, rois,
                                           max_seconds=args.max_seconds, frames=args.frames, offsets=offsets,
                                           tolerance=args.duration_tolerance, face_model_sha256=face_hash))
        except Exception as exc:
            failures.append({"sample_id": row["sample_id"], "error": f"{type(exc).__name__}: {exc}"})
        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{len(records)}; failures={len(failures)}", flush=True)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    failed_ids = {r["sample_id"] for r in failures}
    failed_records = [r for r in records if r["sample_id"] in failed_ids]
    distributions = {
        name: {"by_label": dict(Counter(r["label_name"] for r in rows)),
               "by_speaker": dict(Counter(r["speaker"] for r in rows)),
               "by_session": dict(Counter(r["session"] for r in rows))}
        for name, rows in [("requested", records), ("prepared", prepared), ("failed", failed_records)]}
    report = {"raw_manifest_sha256": sha256_file(args.manifest), "requested": len(records),
              "prepared": len(prepared), "failures": failures, "face_model_sha256": face_hash,
              "manifest_published": not failures, "settings": vars(args),
              "cohort_distributions": distributions,
              "caution": "OpenCV timestamps assume CFR; review target identity, timestamps and alignment before training"}
    Path(str(output_manifest) + ".audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if failures:
        raise SystemExit(f"Preparation failed for {len(failures)} clips; no prepared manifest published. "
                         "Inspect audit, fix media/ROI/timing or explicitly exclude with reasons, then rebuild BOTH modalities' cohort.")
    write_manifest(output_manifest, prepared)
    print(f"Prepared {len(prepared)} aligned examples: {output_manifest}")


if __name__ == "__main__":
    main()
