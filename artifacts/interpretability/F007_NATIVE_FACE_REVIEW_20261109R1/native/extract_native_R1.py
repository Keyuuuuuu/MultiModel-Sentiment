"""Materialize the registered F007 review pictures from the original AVI."""

import argparse
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from analysis.interpretability.f007_real_media_preview import (
    AVI, CLIP_START, FRAME_PERIOD, SOURCES, TIMELINE, TIMELINE_SHA,
    load_av, require, sha, validate_frame, yuv_digest,
)


REGISTRATION = HERE.parent / "review_registration_R1.json"
RECEIPT = HERE / "native_receipt_R1.json"
DECODER = HERE.parent.parent / "F007_VISUAL_FULL_TIMELINE_20261109R1/decoder/decoder_readback_R1.json"
DECODER_SHA = "e6009d9df3884839f1e4e7c0daf759e30b48c5aa01ee80ecc63ee9d467dfaa89"
ORDINALS = [1397, 1403, 1409, 1414, 1420, 1425, 1431, 1437, 1442, 1448, 1454, 1459, 1465, 1470, 1476, 1482]
PANE = [0, 120, 360, 360]
SAMPLE = "Ses03F_impro02_F007"
CASE = f"fold0:train:{SAMPLE}:hap"
COOPERATIVE_SECONDS = 30
HARD_SECONDS = 45
MAX_PNG_BYTES = 2 * 1024**2
MAX_OUTPUT_BYTES = 24 * 1024**2


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def pixels(image):
    return digest(image.tobytes(order="C"))


def read_pinned(path, expected, limit=1024**2):
    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= limit,
            "Expected bounded local registered source metadata")
    raw = path.read_bytes()
    require(digest(raw) == expected, f"Unexpected sealed bytes for {path.name}")
    return raw


def bindings(registration_sha):
    plan = json.loads(read_pinned(REGISTRATION, registration_sha))
    require(plan["case_id"] == CASE and plan["sample_id"] == SAMPLE and plan["partition"] == "train"
            and plan["native_dimensions"] == [720, 480] and plan["camera_pane_xyxy"] == PANE
            and plan["source_avi"] == dict(path=AVI.relative_to(ROOT).as_posix(), bytes=SOURCES["avi"][1],
                                          sha256=SOURCES["avi"][2])
            and plan["decoder_readback"]["sha256"] == DECODER_SHA,
            "Unexpected registered F007 case")
    requested = plan["frames"]
    require([row["display_ordinal"] for row in requested] == ORDINALS, "Unexpected registered F007 ordinals")
    decoder = json.loads(read_pinned(DECODER, DECODER_SHA))
    require(decoder["sample_id"] == SAMPLE
            and decoder["source_pins"]["original_avi"]["sha256"] == SOURCES["avi"][2]
            and decoder["source_pins"]["original_timeline"]["sha256"] == TIMELINE_SHA
            and decoder["hypothetical_schedules"]["hypothetical_center_3s"]["requested_frame_indices"] == ORDINALS,
            "Pinned native decoder scope differs")
    rows = {row["display_ordinal"]: row for row in decoder["rows"]}
    selected = {}
    for row in requested:
        native = rows[row["display_ordinal"]]
        require(all(row[key] == native[key] for key in (
                    "native_decoder_pts", "coded_vop_clock", "picture_type",
                    "native_bgr_sha256", "native_y_sha256", "native_yuv_sha256"))
                and row["source_time_rational_seconds"] == native["source_time_seconds_rational"],
                "Registered picture differs from independent native receipt")
        selected[row["display_ordinal"]] = row
    return selected


def save_png(name, image):
    path = HERE / name
    success, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    require(success and 0 < len(data) <= MAX_PNG_BYTES, "Native PNG failed or exceeded byte limit")
    raw = data.tobytes()
    with path.open("xb") as stream:
        stream.write(raw)
    saved = path.read_bytes()
    reread = cv2.imdecode(np.frombuffer(saved, dtype=np.uint8), cv2.IMREAD_COLOR)
    require(saved == raw and reread is not None and reread.shape == image.shape
            and pixels(reread) == pixels(image), "Saved lossless PNG pixels differ")
    return dict(path=name, bytes=len(raw), sha256=digest(raw), width=image.shape[1], height=image.shape[0])


def sheet(group_index, group):
    left, gap, top_margin, title, footer, width, height = 45, 56, 14, 26, 31, 360, 240
    canvas = np.full((top_margin + 2 * (title + height + footer), left + 2 * width + gap + 20, 3),
                     246, dtype=np.uint8)
    tiles = []
    for index, (ordinal, image) in enumerate(group):
        row, column = divmod(index, 2)
        x = left + column * (width + gap)
        y = top_margin + row * (title + height + footer)
        local = float(ordinal * FRAME_PERIOD - CLIP_START)
        cv2.putText(canvas, f"Frame {ordinal}   +{local:.5f} s", (x, y + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (30, 35, 44), 1, cv2.LINE_AA)
        top = y + title
        pane = image[PANE[1]:PANE[3], PANE[0]:PANE[2]]
        canvas[top:top + height, x:x + width] = pane
        ink = (45, 53, 62)
        bottom = top + height
        for tick in range(0, width + 1, 20):
            cv2.line(canvas, (x + tick, bottom), (x + tick, bottom + 4), ink, 1)
            cv2.putText(canvas, str(tick), (x + tick - 7, bottom + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, .30, ink, 1, cv2.LINE_AA)
        for tick in range(0, height + 1, 20):
            cv2.line(canvas, (x - 5, top + tick), (x - 1, top + tick), ink, 1)
            cv2.putText(canvas, str(PANE[1] + tick), (x - 28, top + tick + 3),
                        cv2.FONT_HERSHEY_SIMPLEX, .36, ink, 1, cv2.LINE_AA)
        tiles.append(dict(display_ordinal=ordinal, sheet_tile_xyxy=[x, top, x + width, top + height],
                          native_pane_xyxy=PANE, pane_bgr_sha256=pixels(pane)))
    record = save_png(f"left_camera_group_{group_index:02d}_R1.png", canvas)
    return dict(record, tiles=tiles)


def extract(registration_sha):
    started = time.monotonic()
    cv2.setNumThreads(1)
    require(HERE == ROOT / "artifacts/interpretability/F007_NATIVE_FACE_REVIEW_20261109R1/native"
            and not any(path.is_symlink() or path.is_junction() for path in (HERE, *HERE.parents)),
            "Unexpected private native output scope")
    wanted = bindings(registration_sha)
    names = [f"native_display_{ordinal:06d}.png" for ordinal in ORDINALS]
    names += [f"left_camera_group_{i:02d}_R1.png" for i in range(1, 5)]
    require(not RECEIPT.exists() and not any((HERE / name).exists() for name in names),
            "New output directory required for native evidence")
    before = AVI.stat()
    require(before.st_size == SOURCES["avi"][1] and not AVI.is_symlink()
            and sha(AVI) == SOURCES["avi"][2] and sha(TIMELINE) == TIMELINE_SHA,
            "Original AVI or recovered timeline SHA differs")
    with gzip.open(TIMELINE, "rt", encoding="utf-8") as stream:
        timeline = json.load(stream)["frames"]

    av = load_av()
    frames, images = [], []
    with av.open(str(AVI), mode="r", hwaccel=None) as source:
        stream = source.streams.video[0]
        codec = stream.codec_context
        codec.thread_count = 1
        codec.thread_type = "NONE"
        require(codec.name == "mpeg4" and codec.codec_tag == "DX50"
                and Fraction(stream.time_base) == FRAME_PERIOD and stream.frames == 9446,
                "Unexpected source AVI stream")
        for ordinal, frame in enumerate(source.decode(stream)):
            require(time.monotonic() - started < COOPERATIVE_SECONDS, "Native extraction exceeded deadline")
            if ordinal in wanted:
                expected = wanted[ordinal]
                reference = timeline[ordinal]
                validate_frame(frame, ordinal, reference)
                pts = ordinal * FRAME_PERIOD
                require(expected["native_decoder_pts"] == frame.pts
                        and expected["coded_vop_clock"] == reference["coded_VOP_clock"] == ordinal * 1000
                        and Fraction(expected["source_time_rational_seconds"]) == pts,
                        "Native frame ordinal, clock or decoder PTS differs")
                yuv = yuv_digest(frame)
                luma = frame.planes[0]
                y = np.frombuffer(luma, dtype=np.uint8).reshape(480, luma.line_size)[:, :720]
                bgr = frame.to_ndarray(format="bgr24")
                require(bgr.shape == (480, 720, 3) and bgr.dtype == np.uint8
                        and yuv == expected["native_yuv_sha256"] and pixels(y) == expected["native_y_sha256"]
                        and pixels(bgr) == expected["native_bgr_sha256"],
                        "Native source picture differs from pinned independent decode")
                png = save_png(f"native_display_{ordinal:06d}.png", bgr)
                frames.append(dict(image=png, display_ordinal=ordinal, native_decoder_pts=frame.pts,
                                   coded_vop_clock=expected["coded_vop_clock"], source_time_rational_seconds=str(pts),
                                   model_time_rational_seconds=str(pts - CLIP_START),
                                   slot=expected["slot"], time_s=expected["time_s"], picture_type=expected["picture_type"],
                                   preview_pts_ticks=expected["preview_pts_ticks"],
                                   preview_duration_ticks=expected["preview_duration_ticks"],
                                   native_yuv_sha256=yuv, native_y_sha256=expected["native_y_sha256"],
                                   native_bgr_sha256=expected["native_bgr_sha256"]))
                images.append((ordinal, bgr))
            if ordinal == ORDINALS[-1]:
                break
    after = AVI.stat()
    require([row["display_ordinal"] for row in frames] == ORDINALS
            and (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns),
            "Native frame coverage or source identity differs")
    sheets = [sheet(i + 1, images[i * 4:i * 4 + 4]) for i in range(4)]
    total_bytes = sum(row["image"]["bytes"] for row in frames) + sum(row["bytes"] for row in sheets)
    require(total_bytes <= MAX_OUTPUT_BYTES
            and time.monotonic() - started < COOPERATIVE_SECONDS, "Native review scope exceeded")
    record = dict(
        schema_version=1, status="registered_native_review_pictures_ready", case_id=CASE, sample_id=SAMPLE,
        registration_sha256=registration_sha, decoder_readback_sha256=DECODER_SHA,
        source_avi=dict(path=AVI.relative_to(ROOT).as_posix(), bytes=before.st_size, sha256=SOURCES["avi"][2]),
        source_timeline_sha256=TIMELINE_SHA, native_geometry=[720, 480], left_pane_xyxy=PANE,
        target_speaker="Ses03F", target_camera="left", frames=frames, contact_sheets=sheets,
        native_frames_materialized=len(frames), sequential_decoder_prefix_frames=ORDINALS[-1] + 1,
        output_bytes=total_bytes,
        pyav_version=av.__version__, opencv_version=cv2.__version__, decoder_threads=1,
        hard_seconds=HARD_SECONDS, cooperative_seconds=COOPERATIVE_SECONDS,
        source_frames_resized_or_interpolated=False, source_archive_reads=0, model_calls=0,
        physical_lip_synchrony_verified=False, production_roi_qualified=False,
        trained_visual_parent_bound=False,
    )
    encoded = (json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with RECEIPT.open("xb") as stream:
        stream.write(encoded)
    print(RECEIPT)


def check(registration_sha):
    cv2.setNumThreads(1)
    wanted = bindings(registration_sha)
    result = json.loads(RECEIPT.read_bytes())
    require(result["registration_sha256"] == registration_sha and result["native_frames_materialized"] == 16
            and [row["display_ordinal"] for row in result["frames"]] == ORDINALS,
            "Native receipt identity differs")
    images = {}
    for row in result["frames"] + result["contact_sheets"]:
        saved = row.get("image", row)
        raw = read_pinned(HERE / saved["path"], saved["sha256"], MAX_PNG_BYTES)
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        require(len(raw) == saved["bytes"] and image is not None
                and image.shape == (saved["height"], saved["width"], 3), "Saved review PNG format differs")
        if "display_ordinal" in row:
            ordinal = row["display_ordinal"]
            require(pixels(image) == row["native_bgr_sha256"] == wanted[ordinal]["native_bgr_sha256"],
                    "Saved native picture bytes differ")
            images[ordinal] = image
        else:
            for tile in row["tiles"]:
                x0, y0, x1, y1 = tile["sheet_tile_xyxy"]
                pane = images[tile["display_ordinal"]][PANE[1]:PANE[3], PANE[0]:PANE[2]]
                require(tile["native_pane_xyxy"] == PANE
                        and pixels(image[y0:y1, x0:x1]) == pixels(pane) == tile["pane_bgr_sha256"],
                        "Saved review tile differs from the native pane")
    print("F007 native PNGs and exact contact tiles verified without AVI decode")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if args.check:
        check(args.registration_sha256)
    elif args.child:
        extract(args.registration_sha256)
    else:
        completed = subprocess.run([sys.executable, "-B", str(Path(__file__)), "--child",
                                    "--registration-sha256", args.registration_sha256],
                                   cwd=ROOT, timeout=HARD_SECONDS, check=False)
        raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
