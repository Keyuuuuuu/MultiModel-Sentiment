"""Read bounded original F007 frames near the outside-preview P/M labels."""

import argparse
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from analysis.interpretability.f007_real_media_preview import (
    ANNOTATION_START, AVI, CLIP_END, FRAME_PERIOD, SOURCES, TIMELINE,
    TIMELINE_SHA, load_av, require, sha, validate_frame, yuv_digest,
)

PHSEG = HERE / "alignment_sources/Ses03F_impro02_F007.phseg"
TIMEINFO = ROOT / "control_web/.local/iemocap_media_preflight_local_20261104R1/source_text_review/documentation_timeinfo.txt"
PHSEG_SHA = "9845b1b7c8b30530df20ab7196a5f8efcdcc1a44e72f27de5dc000d0c21680fc"
TIMEINFO_SHA = "d1778a42080a9b5a529f8474f89b88f4ab66a4884fd464afa43d33ac75d0b6f7"
FIRST, LAST = 1492, 1503
CROP_XYXY = (208, 201, 259, 246)
MONTAGE = HERE / "outside_preview_bilabials_R1.png"
REPORT = HERE / "outside_preview_bilabials_R1.json"


def annotated_windows():
    require(sha(PHSEG) == PHSEG_SHA and sha(TIMEINFO) == TIMEINFO_SHA,
            "Annotation timing source digest differs")
    windows = {}
    for line in PHSEG.read_text(encoding="ascii").splitlines():
        fields = line.split()
        if len(fields) < 4 or fields[3] not in {"P", "M"} or not fields[0].isdigit():
            continue
        start, end = map(int, fields[:2])
        low = ANNOTATION_START + Fraction(start + 2, 100)
        high = ANNOTATION_START + Fraction(end + 3, 100)
        if low < CLIP_END:
            continue
        windows[fields[3]] = {
            "source_label_frames_inclusive": [start, end],
            "nominal_dialogue_seconds_half_open": [float(low), float(high)],
            "overlapping_video_display_ordinals": [
                i for i in range(FIRST, LAST + 1) if i * FRAME_PERIOD < high and (i + 1) * FRAME_PERIOD > low
            ],
        }
    require({k: v["source_label_frames_inclusive"] for k, v in windows.items()}
            == {"P": [451, 458], "M": [465, 468]}, "Outside-preview bilabial labels differ")
    return windows


def decode_contact_sheet():
    start = time.monotonic()
    require(sha(AVI) == SOURCES["avi"][2] and sha(TIMELINE) == TIMELINE_SHA,
            "Native AVI or source timeline digest differs")
    with gzip.open(TIMELINE, "rt", encoding="utf-8") as handle:
        references = json.load(handle)["frames"]

    cv2.setNumThreads(1)
    av = load_av()
    tiles, evidence = [], []
    x0, y0, x1, y1 = CROP_XYXY
    with av.open(str(AVI), mode="r", hwaccel=None) as source:
        stream = source.streams.video[0]
        stream.codec_context.thread_count = 1
        stream.codec_context.thread_type = "NONE"
        require(stream.codec_context.name == "mpeg4" and stream.codec_context.codec_tag == "DX50"
                and Fraction(stream.time_base) == FRAME_PERIOD, "Unexpected original video stream")
        for index, frame in enumerate(source.decode(stream)):
            require(time.monotonic() - start <= 20, "CPU audit duration exceeded")
            reference = references[index]
            validate_frame(frame, index, reference)
            require(reference["coded_VOP_clock"] == index * 1000
                    and Fraction(reference["relative_AVI_time_numerator"], reference["relative_AVI_time_denominator"])
                    == index * FRAME_PERIOD, "Source display time differs")
            if index >= FIRST:
                cropped = frame.to_ndarray(format="bgr24")[y0:y1, x0:x1]
                tile = cv2.resize(cropped, (3 * (x1 - x0), 3 * (y1 - y0)), interpolation=cv2.INTER_NEAREST)
                cv2.putText(tile, str(index), (3, 15), cv2.FONT_HERSHEY_SIMPLEX, .45,
                            (250, 250, 250), 1, cv2.LINE_AA)
                tiles.append(tile)
                evidence.append(dict(display_ordinal=index, source_time_seconds=float(index * FRAME_PERIOD),
                                     source_time_rational_seconds=str(index * FRAME_PERIOD),
                                     source_YUV_sha256=yuv_digest(frame), original_decoder_pts=frame.pts))
            if index == LAST:
                break
    require([row["display_ordinal"] for row in evidence] == list(range(FIRST, LAST + 1)),
            "Source decode did not cover every required native frame")
    sheet = np.concatenate([np.concatenate(tiles[i:i + 4], axis=1) for i in range(0, len(tiles), 4)])
    success, encoded = cv2.imencode(".png", sheet)
    require(success, "Contact sheet PNG encode failed")
    return evidence, encoded.tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute and compare with saved evidence")
    check = parser.parse_args().check
    if not check:
        require(not REPORT.exists() and not MONTAGE.exists(), "New output paths required")
    windows = annotated_windows()
    frames, montage = decode_contact_sheet()
    result = {
        "schema_version": 1,
        "sample_id": "Ses03F_impro02_F007",
        "scope": "supplementary human review of original-AVI crops outside the fixed 3-second replay",
        "status": "no_unambiguous_visible_bilabial_closure",
        "source_sha256": {"avi": SOURCES["avi"][2], "timeline": TIMELINE_SHA, "phseg": PHSEG_SHA,
                          "documentation_timeinfo": TIMEINFO_SHA},
        "phseg_nominal_mapping": "inclusive 10-ms label bins, with documented +2 ticks and utterance origin 45.3025 s",
        "windows": windows,
        "native_frame_period": str(FRAME_PERIOD),
        "native_crop_xyxy": list(CROP_XYXY),
        "montage": MONTAGE.name,
        "montage_sha256": hashlib.sha256(montage).hexdigest(),
        "display_frames_checked_sequentially": LAST + 1,
        "frames": frames,
        "observations": {
            "P": "Lip opening appears to narrow near 1495 and increase after that. A complete closure and release cannot be read distinctly.",
            "M": "The mouth looks open in the readable frames near the nominal label, including 1498. A short closure between sampled frames is unresolved.",
        },
        "limits": [
            "Phoneme labels are a nominal acoustic reference, separate from the AVI display clock.",
            "Left mouth region covers few source pixels. Enlarging the native crops adds no detail.",
            "The manual observation does not establish a unique matching acoustic and visual event or estimate physical offset.",
            "The fixed replay, model input, and local clock evidence were not changed.",
        ],
        "physical_lip_synchrony_verified": False,
        "physical_offset_applied": False,
        "model_inference_calls": 0,
    }
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if check:
        require(MONTAGE.read_bytes() == montage and REPORT.read_text(encoding="utf-8") == text,
                "Supplementary evidence differs from saved results")
    else:
        with MONTAGE.open("xb") as handle:
            handle.write(montage)
        with REPORT.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    print("F007 outside-preview bilabial review reproduced" if check else str(REPORT))


if __name__ == "__main__":
    main()
