"""Bind F007's existing review notes to exact original PCM slices and native frames."""

import argparse
from fractions import Fraction
import hashlib
import io
import json
import math
from pathlib import Path
import re
import wave


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FULL = HERE.parent / "F007_FULL_UTTERANCE_20261109R1"
OUTPUT = HERE / "anchor_evidence_R1.json"
MANIFEST_SHA = "998c937911935cca4faf802bf5a21d64bc08dd0eb048e1949f344cc2e0a4569e"
SAMPLE = "Ses03F_impro02_F007"
RATE = 16000
SAMPLES = 87320
TIME_BASE = Fraction(1, 1198800)
NATIVE_AUDIT = "anchors/native_anchor_audit_R1.json"
ANCHORS = "anchors/replay_anchors_R1.json"
MEDIA = "media/full_media_receipt_R1.json"
WAV = "media/f007_full_original.wav"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pinned(path, expected, size=None):
    target = path.resolve(strict=True)
    length = target.stat().st_size
    require(target.is_relative_to(FULL.resolve()) and target.is_file() and 0 < length <= 1024**2
            and (size is None or length == size), f"Unexpected source path or size for {path.name}")
    raw = target.read_bytes()
    require(len(raw) == length and sha(raw) == expected, f"Unexpected sealed bytes for {path.name}")
    return raw


def member(manifest, name):
    entry = manifest["files"][name]
    return pinned(FULL / name, entry["sha256"], entry["bytes"])


def source(name, digest):
    return dict(path=(FULL / name).relative_to(ROOT).as_posix(), sha256=digest)


def pcm_payload(manifest, media, native):
    wav = member(manifest, WAV)
    audio = media["audio"]
    require(audio["file"] == Path(WAV).name and audio["sha256"] == sha(wav)
            and audio["bytes"] == len(wav) and audio["original_file_exact_copy"] is True,
            "Original WAV file identity differs")
    with wave.open(io.BytesIO(wav), "rb") as reader:
        require((reader.getnchannels(), reader.getsampwidth(), reader.getframerate(),
                 reader.getnframes(), reader.getcomptype()) == (1, 2, RATE, SAMPLES, "NONE"),
                "Original WAV must contain the exact F007 mono PCM16 layout")
        pcm = reader.readframes(SAMPLES)
    require(len(pcm) == SAMPLES * 2
            and sha(pcm) == audio["PCM_sha256"] == native["audio"]["canonical_pcm_sha256"]
            and native["audio"]["sample_rate"] == audio["sample_rate"] == RATE
            and native["audio"]["mono_samples"] == audio["samples"] == SAMPLES,
            "Original PCM or native audit identity differs")
    return pcm


def frame_map(media, native):
    video = media["video"]
    frames = video["frames"]
    raw_frames = native["presentation"]["frames"]
    require(Fraction(video["track_time_base"]) == TIME_BASE and video["audio_stream_count"] == 0
            and len(frames) == len(raw_frames) == video["frame_count"] == 165,
            "Complete original source frame mapping required")
    table = {}
    next_ticks = 0
    for ordinal, frame, raw in zip(range(1357, 1522), frames, raw_frames):
        ticks = frame["preview_pts_ticks"]
        span = frame["preview_duration_ticks"]
        digest = frame["source_YUV_sha256"]
        require(frame["display_ordinal"] == raw["display_ordinal"] == ordinal
                and frame["source_time_rational_seconds"] == raw["source_time_rational_seconds"]
                and frame["decoder_original_pts"] == raw["source_decoder_pts"]
                and digest == raw["source_yuv_sha256"] and re.fullmatch("[0-9a-f]{64}", digest)
                and type(ticks) is int and ticks == next_ticks and type(span) is int and span > 0,
                "A native source frame hash, order or clock differs")
        time = float(ticks * TIME_BASE)
        require(frame["preview_time_seconds"] == time, "Stored presentation seconds differ from exact frame tick")
        table[ordinal] = dict(ordinal=ordinal, time_s=time, sha256=digest)
        next_ticks += span
    require(next_ticks * TIME_BASE == Fraction(SAMPLES, RATE), "Source frame coverage differs from audio duration")
    return table


def exact_sample(seconds):
    value = Fraction(str(seconds)) * RATE
    require(value.denominator == 1, "Review boundary does not identify an exact PCM sample")
    return value.numerator


def build():
    manifest = json.loads(pinned(FULL / "manifest_R1.json", MANIFEST_SHA))
    require(manifest["sample_id"] == SAMPLE, "Expected the sealed full F007 replay")
    anchors = json.loads(member(manifest, ANCHORS))
    native = json.loads(member(manifest, NATIVE_AUDIT))
    media = json.loads(member(manifest, MEDIA))
    require(anchors["sample_id"] == native["sample_id"] == media["sample_id"] == SAMPLE
            and Fraction(str(anchors["duration_s"])) == Fraction(str(media["duration_seconds"]))
            == Fraction(SAMPLES, RATE)
            and anchors["native_audit_sha256"] == manifest["files"][NATIVE_AUDIT]["sha256"]
            and media["physical_lip_synchrony_verified"] is native["physical_lip_synchrony_verified"]
            is anchors["physical_lip_synchrony_verified"] is False
            and media["physical_offset_applied"] is native["physical_offset_applied"] is False
            and media["source_audio_clock"]["source_audio_clock_agreement"] is True,
            "Anchor identity or scientific scope differs")
    pcm = pcm_payload(manifest, media, native)
    frames = frame_map(media, native)
    reviews = {}
    strips = []
    for review in native["review"]:
        strip = review["native_crop"]
        require(re.fullmatch("[a-z_]+_R1[.]png", strip) and review["id"] not in reviews,
                "Unexpected contact strip path or duplicate native review")
        relative = "anchors/" + strip
        raw = member(manifest, relative)
        require(raw.startswith(b"\x89PNG\r\n\x1a\n") and sha(raw) == review["native_crop_sha256"],
                "Native inspection contact strip does not match its audit")
        ordinals = review["inspected_ordinals"]
        require(len(ordinals) == 8 and ordinals == list(range(ordinals[0], ordinals[0] + 8))
                and all(ordinal in frames for ordinal in ordinals)
                and set(review["manual_event_bracket_ordinals"]) <= set(ordinals),
                "Native review ordinal coverage differs")
        reviews[review["id"]] = dict(review, inspected_frames=[frames[ordinal] for ordinal in ordinals])
        strips.append(source(relative, sha(raw)))

    rows, review_ids = [], []
    previous_end = 0
    for anchor in anchors["anchors"]:
        left = exact_sample(anchor["start_s"])
        right = exact_sample(anchor["end_s"])
        selected = [reviews[name] for name in anchor["native_audit_review_ids"]]
        seen_frames = {frame["ordinal"] for review in selected for frame in review["inspected_frames"]}
        seek_ordinal = anchor["seek_source_display_ordinal"]
        require(previous_end <= left < right <= SAMPLES
                and anchor["start_s"] <= anchor["seek_s"] < anchor["end_s"]
                and seek_ordinal in seen_frames and math.isclose(frames[seek_ordinal]["time_s"], anchor["seek_s"],
                                                               abs_tol=1e-12, rel_tol=0),
                "Anchor seek, source frames or PCM review interval differs")
        rows.append(dict(anchor, clip_samples=[left, right], clip_pcm_sha256=sha(pcm[2 * left:2 * right]),
                         reviews=selected))
        review_ids.extend(anchor["native_audit_review_ids"])
        previous_end = right
    require(len(rows) == len({row["id"] for row in rows}) == 9 and len(review_ids) == len(reviews) == 10
            and set(review_ids) == set(reviews) and len({item["path"] for item in strips}) == 10
            and sum(row["status"] == "candidate" for row in rows) == 1
            and sum(row["status"] == "unresolved" for row in rows) == 8,
            "Expected one candidate, eight unresolved anchors and ten distinct native inspections")

    return dict(
        schema_version=1, sample_id=SAMPLE, sample_rate=RATE, duration_s=SAMPLES / RATE, anchors=rows,
        frame_hash_encoding="SHA-256 of original native YUV, from the independently checked source display frame",
        frame_time_encoding="seconds in the full replay from the original clipped presentation tick",
        clip_pcm_encoding="source mono signed PCM16 little-endian sample payload, excluding WAV header",
        pins=dict(full_utterance_manifest_sha256=MANIFEST_SHA,
                  replay_anchors_sha256=manifest["files"][ANCHORS]["sha256"],
                  native_audit_sha256=manifest["files"][NATIVE_AUDIT]["sha256"],
                  full_media_receipt_sha256=manifest["files"][MEDIA]["sha256"],
                  source_wav_sha256=manifest["files"][WAV]["sha256"], source_pcm_sha256=sha(pcm),
                  video_proxy_sha256=media["video"]["sha256"]),
        sources=[source("manifest_R1.json", MANIFEST_SHA)]
                + [source(name, manifest["files"][name]["sha256"]) for name in (ANCHORS, NATIVE_AUDIT, MEDIA, WAV)]
                + strips,
        limitations=[
            "原声片段使用整句时间轴的半开样本范围。检查帧清单是原审阅的取样范围，两者分别保留。",
            "发音标注沿用原资料的名义时刻。声能阈值仅提供候选线索。",
            "整句源音轨时基已核验。已有一处局部候选，物理口型同步仍待确认。",
        ],
        source_audio_clock_agreement=True, physical_lip_synchrony_verified=False,
        physical_offset_applied=False, trained_visual_parent_bound=False, model_calls=0, new_media_files=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute and compare saved anchor evidence")
    args = parser.parse_args()
    encoded = (json.dumps(build(), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    if args.check:
        require(OUTPUT.read_bytes() == encoded, "Saved anchor evidence differs from recomputation")
        print("F007 per-anchor source evidence reproduced")
    else:
        with OUTPUT.open("xb") as stream:
            stream.write(encoded)
        print(OUTPUT)


if __name__ == "__main__":
    main()
