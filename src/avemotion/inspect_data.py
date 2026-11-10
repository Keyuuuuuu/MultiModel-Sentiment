"""Create a local, self-contained media quality-review gallery (not a model explanation)."""
from __future__ import annotations

import argparse
import base64
import csv
from html import escape
import io
import json
import math
from pathlib import Path
import random

import cv2
import numpy as np

from .manifest import read_manifest, sha256_file


def review_subset(records, limit, seed):
    if limit < 1:
        raise ValueError("limit must be positive")
    ordered = sorted(records, key=lambda r: (r["session"], r["speaker"], r["label"], r["sample_id"]))
    if len(ordered) <= limit:
        return ordered
    rng = random.Random(seed)
    buckets = np.array_split(np.arange(len(ordered)), limit)
    return [ordered[rng.choice(bucket.tolist())] for bucket in buckets]


def _image_uri(rgb):
    height, width = rgb.shape[:2]
    if width > 512:
        rgb = cv2.resize(rgb, (512, round(height * 512 / width)), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("Cannot encode preview image")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def _audio_uri(waveform, sample_rate):
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, waveform, sample_rate, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _raw_preview(row, with_audio):
    import soundfile as sf

    capture = cv2.VideoCapture(row["video_path"])
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0 or total <= 0:
            raise ValueError("Cannot decode raw source video")
        start = float(row.get("video_start_s", 0))
        duration = row.get("duration_s")
        duration = total / fps - start if duration is None else float(duration)
        indices = np.rint((start + np.array([.05, .5, .95]) * duration) * fps).astype(int)
        images = []
        for index in indices:
            if index < 0 or index >= total:
                raise ValueError("Annotated utterance exceeds source video")
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot read frame {index}")
            images.append((_image_uri(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                           f"Source frame {index}; estimated source time {index / fps:.3f} s"))
        metadata = {"video_start_s": start, "annotation_duration_s": row.get("duration_s"),
                    "video_duration_s": total / fps, "video_fps": fps,
                    "target": row["speaker"], "note": "Full frame: target identity is NOT automatically assigned; review against speech/source metadata."}
    finally:
        capture.release()
    audio_uri = None
    if with_audio:
        audio, rate = sf.read(row["audio_path"], dtype="float32")
        astart = float(row.get("audio_start_s", 0))
        end = len(audio) / rate if row.get("duration_s") is None else astart + float(row["duration_s"])
        audio_uri = _audio_uri(audio[round(astart * rate):round(end * rate)], rate)
        metadata["audio_file_duration_s"] = len(audio) / rate
    return images, metadata, audio_uri


def _prepared_preview(row, with_audio):
    with np.load(row["prepared_path"], allow_pickle=False) as data:
        frames, times, mask = data["frames"], data["frame_times_s"], data["frame_mask"]
        valid = np.flatnonzero(mask)
        if not len(valid):
            raise ValueError("No valid prepared face frames")
        indices = valid[np.rint(np.linspace(0, len(valid) - 1, min(3, len(valid)))).astype(int)]
        images = [(_image_uri(frames[index]), f"Prepared frame {index}; time within crop {float(times[index]):.3f} s") for index in indices]
        metadata = json.loads(str(data["metadata_json"])) if "metadata_json" in data else row.get("preparation", {})
        metadata["audio_duration_s"] = len(data["audio"]) / int(data["sample_rate"])
        metadata["frame_indices"] = data["frame_indices"].tolist() if "frame_indices" in data else None
        metadata["crop_box_xyxy"] = data["crop_box_xyxy"].tolist() if "crop_box_xyxy" in data else None
        actual_hash = sha256_file(row["prepared_path"])
        metadata["npz_sha256_matches"] = actual_hash == row.get("prepared_sha256")
        if row.get("prepared_sha256") and actual_hash != row["prepared_sha256"]:
            raise ValueError("Prepared NPZ hash mismatch")
        audio_uri = _audio_uri(data["audio"], int(data["sample_rate"])) if with_audio else None
    return images, metadata, audio_uri


def write_roi_template(records, path):
    path = Path(path)
    if path.exists():
        raise ValueError(f"ROI template exists; preserve prior manual annotations: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        fields = ["dialog_id", "speaker", "video_path", "x0", "y0", "x1", "y1", "confirmed"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for dialog, speaker, video in sorted({(r["dialog_id"], r["speaker"], r["video_path"]) for r in records}):
            writer.writerow({"dialog_id": dialog, "speaker": speaker, "video_path": video,
                             "x0": "", "y0": "", "x1": "", "y1": "", "confirmed": "false"})


def make_gallery(records, output, *, limit=20, seed=2026, with_audio=False, manifest_hash=None):
    output = Path(output)
    if output.exists():
        raise ValueError(f"Gallery already exists; choose a new versioned file: {output}")
    selected = review_subset(records, limit, seed)
    prepared = all("prepared_path" in row for row in records)
    if any("prepared_path" in row for row in records) != prepared:
        raise ValueError("Cannot mix raw and prepared records in one gallery")
    pieces = ["<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>Dataset review</title>",
              "<style>body{font:16px system-ui;max-width:1400px;margin:2rem auto;padding:0 1rem;background:#f6f7fb;color:#202633}"
              "article{background:white;padding:1.2rem;margin:1rem 0;border:1px solid #ddd;border-radius:8px}"
              ".frames{display:flex;gap:1rem;flex-wrap:wrap}figure{margin:0;max-width:32%}img{max-width:100%;height:auto}"
              "figcaption{font-size:13px;color:#46516a}pre{white-space:pre-wrap;word-break:break-all;font-size:12px}"
              ".error{color:#a31818}audio{width:100%;max-width:500px}</style>",
              "<h1>数据质量审核 / Dataset review</h1>",
              f"<p>Mode: {'prepared paired cohort' if prepared else 'raw paired sources'}; "
              f"showing {len(selected)} / {len(records)} samples; seed={seed}. Manifest SHA256: {escape(str(manifest_hash))}</p>",
              "<p>按会话／人物／标签排序分桶后固定随机抽样。此抽样不保证覆盖所有异常，不是模型解释或识别性能证据。"
              "检查目标人物、标签、裁剪是否丢失嘴眼、时间顺序与音画同步。原始 IEMOCAP 预览不猜测人物位于左侧还是右侧。"
              "帧时间使用 frame_index/FPS，需要确认源视频为恒定帧率。</p>"]
    errors = []
    for row in selected:
        pieces.append(f"<article><h2>{escape(row['sample_id'])}</h2><p>Dataset: {escape(row['dataset'])}; "
                      f"speaker: {escape(row['speaker'])}; session: {escape(row['session'])}; label: {escape(row['label_name'])}</p>")
        try:
            images, metadata, audio_uri = (_prepared_preview if prepared else _raw_preview)(row, with_audio)
            pieces.append("<div class='frames'>")
            for uri, caption in images:
                pieces.append(f"<figure><img src='{uri}' alt='{escape(caption, quote=True)}'><figcaption>{escape(caption)}</figcaption></figure>")
            pieces.append("</div>")
            if audio_uri:
                pieces.append(f"<p><audio controls preload='none' src='{audio_uri}'></audio></p>")
            pieces.append("<details><summary>Timing / crop metadata</summary><pre>" + escape(json.dumps(metadata, indent=2, ensure_ascii=False)) + "</pre></details>")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            errors.append({"sample_id": row["sample_id"], "error": error})
            pieces.append(f"<p class='error'>Decode/review error: {escape(error)}</p>")
        pieces.append("</article>")
    pieces.append("</html>")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(pieces), encoding="utf-8")
    return {"mode": "prepared" if prepared else "raw", "selected_ids": [r["sample_id"] for r in selected],
            "errors": errors, "seed": seed, "manifest_sha256": manifest_hash}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True, help="Self-contained local HTML file")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--with-audio", action="store_true", help="Embed local WAV listening controls")
    parser.add_argument("--roi-template", help="Write blank ROI CSV for ALL IEMOCAP dialog/speaker pairs")
    args = parser.parse_args()
    records = read_manifest(args.manifest)
    if args.roi_template:
        if records[0]["dataset"] != "iemocap":
            raise ValueError("Manual target ROI template applies to IEMOCAP")
        if Path(args.roi_template).exists():
            raise ValueError("ROI template already exists; preserve manual work and choose a new path")
    report = make_gallery(records, args.output, limit=args.limit, seed=args.seed,
                          with_audio=args.with_audio, manifest_hash=sha256_file(args.manifest))
    if args.roi_template:
        write_roi_template(records, args.roi_template)
    Path(args.output + ".audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Review gallery: {args.output}; errors={len(report['errors'])}")
    if report["errors"]:
        raise SystemExit("Gallery contains decoding failures; inspect its error records")


if __name__ == "__main__":
    main()
