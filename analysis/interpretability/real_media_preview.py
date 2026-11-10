"""Auditable IEMOCAP train/val media preview, without a model or inference.

Consumes existing diagnostic crops and their original source inventory. This
does not certify audiovisual alignment, ROI quality, or training readiness.
"""
import argparse
import base64
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

from .trace_recorder import canonical, sha


def build_media_payload(probe_directory, splits, *, sample_id, fold=0, partition="train", input_scale=2):
    if partition not in {"train", "val"}:
        raise ValueError("Media preview refuses test before any file read")
    if type(fold) is not int or fold not in range(5) or type(input_scale) is not int or input_scale not in {1, 2}:
        raise ValueError("Explicit fold and existing diagnostic scale required")
    base = Path(probe_directory)
    control = [base / "sample_plan.json", base / "probe_results.json",
               base / "source_cache_manifest.json", Path(splits)]
    before = {str(p): sha(p) for p in control}
    plan, reports, cache, split = [json.loads(p.read_text("utf-8")) for p in control]
    cohort = next(r for r in split["folds"] if r["fold"] == fold)
    if sample_id not in cohort[partition] or any(sample_id in cohort[p] for p in {"train", "val", "test"} - {partition}):
        raise ValueError("Sample is outside the explicit train/val partition")
    selections = [r for r in plan["samples"] if r["sample_id"] == sample_id]
    results = [r for r in reports if r["sample_id"] == sample_id and r["input_scale"] == input_scale]
    if len(selections) != 1 or len(results) != 1:
        raise ValueError("Exactly one existing sample/crop diagnostic required")
    selected, report = selections[0], results[0]
    if (split["classes"] != ["ang", "hap", "neu", "sad"]
            or selected["label_name"] != split["classes"][selected["label"]]
            or report["source_window"] != selected["window"]):
        raise ValueError("Class order or source-window evidence differs")
    npz_name = report["candidate_npz"]
    if Path(npz_name).name != npz_name:
        raise ValueError("Only a flat diagnostic NPZ path is accepted")
    npz = base / npz_name
    if npz.stat().st_size != report["candidate_npz_bytes"] or sha(npz) != report["candidate_npz_sha256"]:
        raise ValueError("Diagnostic crop bytes changed")
    source_files = {}
    for key in ("audio_member", "video_member"):
        member = selected[key]
        source = cache["files"][member]
        if Path(source["path"]).name != source["path"]:
            raise ValueError("Flat original source-cache entry required")
        path = base / "source_cache" / source["path"]
        if path.stat().st_size != source["bytes"] or sha(path) != source["sha256"]:
            raise ValueError("Original media differs from its fixed source inventory")
        source_files[key] = dict(path=str(path), member=member, **{k: source[k] for k in ("bytes", "sha256")})
    with np.load(npz, allow_pickle=False) as archive:
        audio = archive["candidate_audio"].copy()
        frames = archive["candidate_frames"].copy()
        times = archive["candidate_frame_times_s"].copy()
        mask = archive["candidate_frame_mask"].copy()
        metadata = json.loads(str(archive["diagnostic_metadata_json"]))
    if (metadata["sample_id"] != sample_id or report["sample_id"] != sample_id
            or metadata["source_window"] != selected["window"]
            or metadata["camera"] != report["camera"] or metadata["camera"] != selected["camera"]
            or metadata["speaker"] != report["speaker"] or metadata["speaker"] != selected["speaker"]
            or metadata["dialog"] != report["dialog"] or metadata["dialog"] != selected["dialog_id"]
            or metadata["input_scale"] != input_scale or report["input_scale"] != input_scale
            or any(row.get("diagnostic_only") is not True or row.get("AV_alignment_verified") is not False
                   or row.get("training_ready") is not False for row in (metadata, report, selected["window"]))
            or metadata["target_ROI_verified"] is not False or report["target_ROI_verified"] is not False):
        raise ValueError("Diagnostic media identity/status changed")
    duration = float(Fraction(selected["window"]["duration_s"]))
    if (audio.dtype != np.float32 or audio.ndim != 1 or not np.isfinite(audio).all()
            or frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[1:] != (224, 224, 3)
            or not 1 <= len(frames) <= 64 or mask.dtype != np.bool_ or mask.shape != (len(frames),)
            or not mask.all() or times.shape != mask.shape or not np.isfinite(times).all()
            or (np.diff(times) <= 0).any() or times.min() < 0 or times.max() > duration
            or abs(len(audio) / 16000 - duration) > 1 / 16000):
        raise ValueError("Unsupported actual diagnostic input/time/mask")
    start = float(Fraction(selected["window"]["video_start_s"]))
    source_times = [float(Fraction(r["source_time"])) - start for r in selected["window"]["source_images"]]
    if len(source_times) != len(times) or not np.allclose(times, source_times, atol=1e-6, rtol=0):
        raise ValueError("Preview frame anchors differ from actual source-image times")
    info = sf.info(source_files["audio_member"]["path"])
    if info.samplerate != 16000 or info.channels != 1 or info.subtype != "PCM_16":
        raise ValueError("Exact original 16 kHz mono PCM16 source required")
    pcm, _ = sf.read(source_files["audio_member"]["path"], dtype="int16")
    audio_start = int(Fraction(selected["window"]["audio_start_s"]) * 16000)
    pcm = pcm[audio_start:audio_start + len(audio)]
    if len(pcm) != len(audio) or not np.array_equal(pcm.astype(np.float32) / 32768, audio):
        raise ValueError("Preview audio is not the recorded original PCM crop")
    wav = io.BytesIO()
    sf.write(wav, pcm, 16000, format="WAV", subtype="PCM_16")
    pictures = []
    for rgb in frames:
        display = cv2.resize(rgb, (192, 192), interpolation=cv2.INTER_AREA)
        okay, encoded = cv2.imencode(".jpg", cv2.cvtColor(display, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 84])
        if not okay:
            raise ValueError("Preview JPEG encoding failed")
        pictures.append("data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii"))
    bins = np.linspace(0, len(audio), min(640, len(audio)) + 1, dtype=int)
    waveform = [[float(audio[a:b].min()), float(audio[a:b].max())] for a, b in zip(bins[:-1], bins[1:])]
    payload = dict(schema_version=1, kind="real_media_without_model_analysis", dataset="IEMOCAP",
        sample_id=sample_id, fold=fold, partition=partition, classes=split["classes"],
        dataset_label=selected["label_name"], dataset_label_is_model_prediction=False,
        duration_s=duration, source_window=selected["window"], camera=selected["camera"],
        frame_times_s=times.astype(float).tolist(), frames=pictures, frame_count=len(pictures),
        audio_wav="data:audio/wav;base64," + base64.b64encode(wav.getvalue()).decode("ascii"),
        audio_sample_rate=16000, waveform=waveform, waveform_method="min_max_per_contiguous_sample_bin",
        source_files=source_files, control_sha256=before, diagnostic_npz_sha256=report["candidate_npz_sha256"],
        original_rgb_sha256=hashlib.sha256(frames.tobytes()).hexdigest(),
        actual_trained_parent_bound=False, model_predictions_available=False,
        internal_activations_available=False, attribution_available=False,
        AV_alignment_verified=False, target_ROI_verified=False, training_ready=False,
        contains_raw_media=True, exported_media_is_display_preview=True)
    if len(canonical(payload)) > 850_000:
        raise ValueError("Real-media payload exceeds finite display bound")
    if any(sha(p) != digest for p, digest in before.items()) or sha(npz) != report["candidate_npz_sha256"]:
        raise ValueError("Source/control changed during preview creation")
    for source in source_files.values():
        if sha(source["path"]) != source["sha256"]:
            raise ValueError("Original source changed during preview creation")
    return payload


def build_media_viewer(probe_directory, splits, output, *, sample_id, fold=0, partition="train", input_scale=2):
    if partition not in {"train", "val"}:
        raise ValueError("Media preview refuses test before any file read")
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new immutable real-media preview path")
    payload = build_media_payload(probe_directory, splits, sample_id=sample_id, fold=fold,
                                  partition=partition, input_scale=input_scale)
    template = Path(__file__).with_name("real_media_viewer.html").read_text("utf-8")
    if template.count("__REAL_MEDIA_PAYLOAD__") != 1:
        raise ValueError("Exactly one media payload marker required")
    text = template.replace("__REAL_MEDIA_PAYLOAD__", canonical(payload).decode("utf-8").replace("<", "\\u003c"))
    encoded = text.encode("utf-8")
    if len(encoded) >= 1_000_000:
        raise ValueError("Inline real-media viewer exceeds one million bytes")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(encoded)
    if output.read_bytes() != encoded:
        raise ValueError("Media viewer byte readback differs")
    return dict(path=str(output.resolve()), bytes=len(encoded), sha256=sha(output),
                sample_id=sample_id, real_media=True, model_analysis_available=False,
                AV_alignment_verified=False, contains_raw_media=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-directory", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--partition", choices=["train", "val"], default="train")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(build_media_viewer(args.probe_directory, args.splits, args.output,
          sample_id=args.sample_id, fold=args.fold, partition=args.partition), ensure_ascii=False))
