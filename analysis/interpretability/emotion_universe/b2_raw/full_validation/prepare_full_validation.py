"""Bind CREMA-D Fold 0 val media and recover historical B1 windows from precise RMS witnesses."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
RAW = HERE.parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if read(tmp) != payload:
        raise ValueError(f"Artifact readback differs: {path}")
    tmp.replace(path)


def load_manifest(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    ids = [row["sample_id"] for row in rows]
    if len(rows) != 1460 or len(set(ids)) != 1460 or not all(re.fullmatch(r"[0-9]{4}_[A-Z]{3}_[A-Z]{3}_[A-Z]{2}", sid) for sid in ids):
        raise ValueError("Full validation manifest must contain exactly 1460 distinct CREMA-D sample IDs")
    return rows


def select_rows(rows, cases, limit):
    ids = set(cases or ())
    if ids - {row["sample_id"] for row in rows}:
        raise ValueError("A requested sample is outside frozen CREMA-D Fold 0 val")
    selected = [row for row in rows if not ids or row["sample_id"] in ids]
    if limit < 1:
        raise ValueError("A positive --limit is required")
    return selected[:limit]


def historical_windows(wave, witness):
    # Exact source candidate construction in crema_interpretability_batch._select_audio_chunks.
    n = len(wave)
    chunk = 4000 if n >= 16000 else max(1600, n // 4)
    starts = list(range(0, max(1, n - chunk + 1), chunk))
    if len(starts) < 4:
        chunk = max(400, n // 4)
        starts = [i * chunk for i in range(4)]
    candidates = [(start, min(n, start + chunk)) for start in starts]
    rms = [float(np.sqrt(np.mean(wave[start:end] ** 2) + 1e-12)) for start, end in candidates]
    indexed = {}
    for name in ("top", "match"):
        known = float(witness[f"{name}_rms"])
        found = [index for index, value in enumerate(rms) if value == known]
        if len(found) != 1:
            nearest = min(abs(value - known) for value in rms)
            raise ValueError(f"Historical {name} RMS has {len(found)} exact candidates; nearest error {nearest:.9g}")
        indexed[name] = found[0]
    top, match = indexed["top"], indexed["match"]
    if top == match:
        raise ValueError("Archived target and matched control resolve to the same interval")
    other = [i for i in range(len(candidates)) if i != top]
    relative = [abs(rms[i] - rms[top]) / max(rms[top], 1e-8) for i in other]
    chosen = min(range(len(other)), key=relative.__getitem__)
    archived_gap = float(witness["match_rel_rms_diff"])
    if other[chosen] != match or not math.isclose(relative[chosen], archived_gap, rel_tol=1e-13, abs_tol=1e-15):
        raise ValueError("Historical nearest-RMS control or saved relative gap differs")
    windows = {}
    for name, index in indexed.items():
        start, end = candidates[index]
        windows[name] = {
            "start_sample": start, "end_sample": end, "start_s": start / 16000, "end_s": end / 16000,
            "historical_rms": rms[index], "rms": float(np.sqrt(np.mean(wave[start:end] ** 2))),
        }
    windows["match_relative_error"] = archived_gap
    windows["within_15pct_rms_gap"] = archived_gap <= 0.15
    windows["duration_samples"] = chunk
    return windows


def existing_input(sid):
    if sid == "1015_IWW_SAD_XX":
        return RAW / "inputs"
    if sid == "1020_IEO_SAD_LO":
        return RAW / "1020/inputs"
    candidate = RAW / "cohort" / sid / "inputs"
    return candidate if (candidate / "input_receipt.json").is_file() else None


def prepare_input(row, media, repo, detector=None, detector_sha=None):
    sid = row["sample_id"]
    target = HERE / "cases" / sid
    old = existing_input(sid)
    if old:
        original = read(old / "input_receipt.json")
        if (original["sample_id"] != sid or original["split"] != "fold0_val"
                or original["original_manifest_npz_sha256"] != row["prepared_sha256"]):
            raise ValueError("Prior six-case preparation belongs to another manifest")
        npz = old / original["full_window_path"]
        if sha256(npz) != original["rebuilt_npz_sha256"]:
            raise ValueError("Prior prepared input changed")
        source_audio_sha256 = original["source_audio_sha256"]
        source_video_sha256 = original["source_video_sha256"]
    else:
        from avemotion.prepare import prepare_record

        media_receipt = read(media / (sid + ".json"))
        if (media_receipt["sample_id"] != sid or media_receipt["source_repository"] != "CheyneyComputerScience/CREMA-D"
                or media_receipt["source_revision"] != "1658cd342dff90010aa843eaeebd53610a08b1dc"):
            raise ValueError("Media receipt does not match the frozen official source revision")
        audio_ref, visual_ref = (media_receipt["files"][key] for key in (".wav", ".flv"))
        if (audio_ref["name"], visual_ref["name"], audio_ref["canonical_path"], visual_ref["canonical_path"]) != (
            sid + ".wav", sid + ".flv", row["source_audio_rel"], row["source_video_rel"],
        ):
            raise ValueError("Original paths do not match the archived case")
        source_audio = media / audio_ref["name"]
        source_video = media / visual_ref["name"]
        if not (source_audio.is_file() and source_video.is_file()):
            raise FileNotFoundError(f"Raw pair unavailable: {sid}")
        source_audio_sha256, source_video_sha256 = sha256(source_audio), sha256(source_video)
        if (source_audio_sha256, source_video_sha256) != (audio_ref["sha256"], visual_ref["sha256"]):
            raise ValueError("Original media hash differs from the pinned official pair")
        inputs = target / "inputs"
        npz = inputs / (sid + ".npz")
        prep = row["preparation"]
        if not npz.is_file():
            if detector_sha != prep["face_model_sha256"]:
                raise ValueError("YuNet weights differ from the cached preparation protocol")
            pair = {"sample_id": sid, "dataset": "crema", "duration_s": None, "dialog_id": sid,
                    "speaker": row["speaker"], "audio_path": str(source_audio), "video_path": str(source_video),
                    "audio_start_s": prep["audio_source_start_s"] - prep["crop_start_s"],
                    "video_start_s": prep["video_source_start_s"] - prep["crop_start_s"] - prep["video_offset"]["video_offset_s"]}
            prepare_record(pair, inputs, detector, {}, max_seconds=3.0, frames=row["num_frames"], tolerance=0.25,
                           offsets={sid: prep["video_offset"]}, face_model_sha256=detector_sha)

    with np.load(npz, allow_pickle=False) as data:
        wave = data["audio"].astype(np.float32)
        frame_times = data["frame_times_s"]
        frames = data["frames"]
        valid = data["frame_mask"]
        metadata = json.loads(data["metadata_json"].item())
        if (
            int(data["sample_rate"]) != 16000 or len(wave) != row["audio_samples"] or not np.isfinite(wave).all()
            or frames.shape != (row["num_frames"], 224, 224, 3) or frames.dtype != np.uint8
            or rows_bad(frame_times, valid, row["num_frames"])
            or metadata != row["preparation"]
        ):
            raise ValueError("Rebuilt input size, PCM, timing or preparation metadata differ from archived pair")
    windows = historical_windows(wave, row["historical_window_witness"])
    actual_sha = sha256(npz)
    receipt = {
        "sample_id": sid, "split": "fold0_val", "fixed_class": row["fixed_class"],
        "fixed_class_index": row["fixed_class_index"],
        "npz": str(npz), "rebuilt_npz_sha256": actual_sha, "original_manifest_npz_sha256": row["prepared_sha256"],
        "exact_npz_sha256_match": actual_sha == row["prepared_sha256"],
        "source_audio_sha256": source_audio_sha256, "source_video_sha256": source_video_sha256,
        "preparation": metadata, "windows": windows, "bound_by_prior_six_case_receipt": bool(old),
    }
    write(target / "input_receipt.json", receipt)
    return receipt


def rows_bad(times, valid, expected):
    return (
        times.shape != (expected,) or valid.shape != (expected,) or valid.dtype != bool
        or not bool(valid.any()) or not np.isfinite(times[valid]).all() or np.any(np.diff(times[valid]) < 0)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path, default=HERE / "manifest.jsonl")
    parser.add_argument("--media", type=Path, default=HERE / "source")
    parser.add_argument("--case", action="append")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo / "src"))
    import cv2

    cv2.setNumThreads(1)
    weights = repo / "weights/face_detection_yunet_2023mar.onnx"
    detector = cv2.FaceDetectorYN.create(str(weights), "", (320, 320), 0.9, 0.3, 5000)
    detector_sha = sha256(weights)
    for row in select_rows(load_manifest(args.manifest), args.case, args.limit):
        sid = row["sample_id"]
        output = HERE / "cases" / sid
        try:
            receipt = prepare_input(row, args.media, repo, detector, detector_sha)
        except (FileNotFoundError, ValueError) as error:
            write(output / "input_issue.json", {"sample_id": sid, "reason": str(error)})
            print(f"{sid}: input excluded: {error}", flush=True)
        else:
            for label in ("top", "match"):
                interval = receipt["windows"][label]
                print(f"{sid}: {label} [{interval['start_s']:.6f}, {interval['end_s']:.6f})", flush=True)


if __name__ == "__main__":
    main()
