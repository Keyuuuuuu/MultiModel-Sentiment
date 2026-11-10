"""Reconcile local F007 OpenCV frames with validated original PyAV display frames."""

import argparse
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from analysis.interpretability.f007_real_media_preview import (
    ANNOTATION_END, ANNOTATION_START, AVI, CLIP_END, CLIP_START, FRAME_PERIOD, SOURCES, TIMELINE,
    TIMELINE_SHA, load_av, require, sha, validate_frame, yuv_digest,
)

MEDIA = HERE.parent.parent / "F007_FULL_UTTERANCE_20261109R1/media/full_media_receipt_R1.json"
MEDIA_SHA = "33fce1fc12f4a0da49d923b4f3d953233769d3423b674a27058eef44d4fa25d3"
REPORT = HERE / "decoder_readback_R1.json"
FPS = Fraction(2997, 100)
FRAMES = 9446
FIRST = ANNOTATION_START // FRAME_PERIOD
LAST = -(-ANNOTATION_END // FRAME_PERIOD) - 1
SLOT_COUNT = 16
SECONDS_BOUND = 45


def pixels(array, shape):
    require(array.shape == shape and array.dtype == np.uint8, "Unexpected decoded pixel geometry")
    return hashlib.sha256(array.tobytes()).hexdigest()


def schedule(start, end):
    duration = end - start
    st, length, fps = float(start), float(duration), float(FPS)
    requested = st + (np.arange(SLOT_COUNT) + .5) * length / SLOT_COUNT
    indices = np.clip(np.rint(requested * fps).astype(int),
                      math.ceil(st * fps - 1e-6), math.ceil((st + length) * fps - 1e-6) - 1)
    return dict(window_source_seconds_rational=[str(start), str(end)],
                slots=SLOT_COUNT, requested_frame_indices=indices.tolist())


def load_sources():
    source_pins = {"original_avi": (AVI, SOURCES["avi"][2]),
                   "original_timeline": (TIMELINE, TIMELINE_SHA), "full_replay_receipt": (MEDIA, MEDIA_SHA)}
    for name, (path, expected) in source_pins.items():
        require(sha(path) == expected, f"Unexpected {name} digest")
    with gzip.open(TIMELINE, "rt", encoding="utf-8") as handle:
        timeline = json.load(handle)
    media = json.loads(MEDIA.read_bytes())
    require(timeline["source_sha256"] == SOURCES["avi"][2] and len(timeline["frames"]) == FRAMES,
            "Recovered timeline source or frame count differs")
    require(media["source_timeline_sha256"] == TIMELINE_SHA
            and media["source_interval_rational_seconds"] == [str(ANNOTATION_START), str(ANNOTATION_END)]
            and [row["display_ordinal"] for row in media["video"]["frames"]] == list(range(FIRST, LAST + 1)),
            "Full replay native frame scope differs")
    pins = {name: dict(path=path.relative_to(ROOT).as_posix(), sha256=digest, bytes=path.stat().st_size)
            for name, (path, digest) in source_pins.items()}
    return timeline["frames"], media["video"]["frames"], pins


def native_frames(timeline, replay_frames, deadline):
    av = load_av()
    found = {}
    with av.open(str(AVI), mode="r", hwaccel=None) as source:
        stream = source.streams.video[0]
        codec = stream.codec_context
        codec.thread_count = 1
        codec.thread_type = "NONE"
        require(codec.name == "mpeg4" and codec.codec_tag == "DX50"
                and Fraction(stream.time_base) == FRAME_PERIOD and stream.frames == FRAMES,
                "Unexpected native AVI video stream")
        for ordinal, frame in enumerate(source.decode(stream)):
            deadline()
            reference = timeline[ordinal]
            validate_frame(frame, ordinal, reference)
            source_time = ordinal * FRAME_PERIOD
            require(reference["coded_VOP_clock"] == ordinal * 1000
                    and Fraction(reference["relative_AVI_time_numerator"], reference["relative_AVI_time_denominator"])
                    == source_time, "Recovered source clock differs")
            if ordinal >= FIRST:
                replay = replay_frames[ordinal - FIRST]
                digest = yuv_digest(frame)
                require(replay["source_YUV_sha256"] == digest
                        and replay["decoder_original_pts"] == frame.pts
                        and Fraction(replay["source_time_rational_seconds"]) == source_time,
                        "Native picture does not match full replay receipt")
                plane = frame.planes[0]
                luma = np.frombuffer(plane, dtype=np.uint8).reshape(480, plane.line_size)[:, :720]
                found[ordinal] = dict(display_ordinal=ordinal, native_decoder_pts=frame.pts,
                    coded_vop_clock=reference["coded_VOP_clock"], picture_type=int(frame.pict_type),
                    source_time_seconds_rational=str(source_time), native_yuv_sha256=digest,
                    native_y_sha256=pixels(luma, (480, 720)),
                    native_bgr_sha256=pixels(frame.to_ndarray(format="bgr24"), (480, 720, 3)))
            if ordinal == LAST:
                break
    require(list(found) == list(range(FIRST, LAST + 1)), "Incomplete native full replay decode")
    return found, dict(version=av.__version__, library_versions=av.library_versions,
                       codec="mpeg4/DX50", decoder_threads=1, thread_type="NONE")


def capture_frames(rgb, sought, deadline):
    # Bounded thread count, same local FFmpeg capture backend in both modes.
    capture = cv2.VideoCapture(str(AVI), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    shape = (480, 720, 3) if rgb else (480, 720)
    observed = {}
    try:
        require(capture.isOpened() and capture.getBackendName() == "FFMPEG"
                and capture.get(cv2.CAP_PROP_FPS) == float(FPS)
                and capture.get(cv2.CAP_PROP_FRAME_COUNT) == FRAMES
                and capture.get(cv2.CAP_PROP_N_THREADS) == 1, "Unexpected local capture metadata")
        if not rgb:
            require(capture.set(cv2.CAP_PROP_CONVERT_RGB, 0), "Could not disable BGR conversion")
        ordinals = sought if sought is not None else range(LAST + 1)
        for ordinal in ordinals:
            deadline()
            if sought is not None:
                require(capture.set(cv2.CAP_PROP_POS_FRAMES, ordinal), "Local OpenCV seek failed")
            success, frame = capture.read()
            require(success and frame is not None
                    and int(round(capture.get(cv2.CAP_PROP_POS_FRAMES))) - 1 == ordinal,
                    "Local OpenCV decoded-index claim differs")
            if ordinal >= FIRST:
                observed[ordinal] = pixels(frame, shape)
    finally:
        capture.release()
    return observed


def audit():
    begin = time.monotonic()

    def deadline():
        require(time.monotonic() - begin < SECONDS_BOUND, "Decoder diagnostic exceeded CPU time window")

    cv2.setNumThreads(1)
    cv2.setLogLevel(2)
    timeline, replay_frames, pins = load_sources()
    plans = {
        "hypothetical_center_3s": schedule(CLIP_START, CLIP_END),
        "hypothetical_full_utterance": schedule(ANNOTATION_START, ANNOTATION_END),
    }
    sought = sorted({ordinal for plan in plans.values() for ordinal in plan["requested_frame_indices"]})
    require(len(sought) == 30 and min(sought) >= FIRST and max(sought) <= LAST,
            "Declared hypothetical sampling candidates differ")
    rows, pyav = native_frames(timeline, replay_frames, deadline)
    linear_bgr = capture_frames(True, None, deadline)
    linear_y = capture_frames(False, None, deadline)
    seek_bgr = capture_frames(True, sought, deadline)
    seek_y = capture_frames(False, sought, deadline)
    require(rows.keys() == linear_bgr.keys() == linear_y.keys() and seek_bgr.keys() == seek_y.keys() == set(sought),
            "Cross-decoder index coverage differs")
    for ordinal, row in rows.items():
        row.update(opencv_sequential_bgr_sha256=linear_bgr[ordinal], opencv_sequential_y_sha256=linear_y[ordinal],
                   opencv_seek_bgr_sha256=seek_bgr.get(ordinal), opencv_seek_y_sha256=seek_y.get(ordinal))
        require(row["native_bgr_sha256"] == linear_bgr[ordinal]
                and row["native_y_sha256"] == linear_y[ordinal], "Sequential decoder bytes differ")
        if ordinal in seek_bgr:
            require(row["native_bgr_sha256"] == seek_bgr[ordinal]
                    and row["native_y_sha256"] == seek_y[ordinal], "Sought source bytes differ")
    ffmpeg = {}
    for line in cv2.getBuildInformation().splitlines():
        key, _, value = line.partition(":")
        if key.strip() in {"avcodec", "avformat", "avutil", "swscale"}:
            ffmpeg[key.strip()] = value.strip()
    require(len(ffmpeg) == 4, "OpenCV FFmpeg build information missing")

    return dict(schema_version=1, sample_id="Ses03F_impro02_F007",
        status="local_original_decode_identity_diagnostic_passed",
        source_pins=pins, frame_period_seconds_rational=str(FRAME_PERIOD),
        source_display_ordinals_inclusive=[FIRST, LAST], verified_native_yuv_against_replay=len(rows),
        verified_opencv_sequential_y_and_bgr_against_pyav=len(rows),
        verified_opencv_seek_y_and_bgr_against_pyav=len(sought),
        original_display_ordinal_differs_from_decoder_pts=sum(r["native_decoder_pts"] != i for i, r in rows.items()),
        opencv=dict(version=cv2.__version__, backend="FFMPEG", ffmpeg_build=ffmpeg,
            decoder_threads=1, nominal_fps=float(FPS), reported_frame_count=FRAMES,
            raw_plane_note="Local FFmpeg CAP_PROP_CONVERT_RGB=0 returns an 8-bit luma plane for yuv420p."),
        pyav=pyav,
        sampling_formula="16 uniform bin midpoints, round requested time x nominal fps with numpy.rint and clamp to half-open window indices.",
        hypothetical_schedules=plans,
        rows=list(rows.values()),
        paired_prepared_npz_qualified=False, production_roi_qualified=False,
        training_parent_qualified=False, cross_runtime_decoder_qualified=False,
        physical_lip_synchrony_verified=False, model_calls=0,
        limits=[
            "The 30 sought candidate ordinals are deduplicated from two hypothetical schedules. They do not assert production visual sampling.",
            "The remaining native rows were independently validated by sequential OpenCV and PyAV, not random-seek tested.",
            "Exact BGR bytes bind a native picture for these local builds. They are not an authenticated ROI, resized RGB224 training crop, or normalized model tensor.",
            "An external original paired NPZ, its manifest pin, and an independently authenticated per-slot pixel reconstruction are still needed for the production crosswalk.",
            "Decoder PTS is not a frame index. Use the recovered display ordinal and exact rational presentation time for this source.",
        ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute and compare saved decoder evidence")
    args = parser.parse_args()
    encoded = (json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if args.check:
        require(REPORT.read_bytes() == encoded, "Saved diagnostic differs from replay")
        print("F007 native/OpenCV decoder evidence reproduced")
    else:
        with REPORT.open("xb") as output:
            output.write(encoded)
        print(REPORT)


if __name__ == "__main__":
    main()
