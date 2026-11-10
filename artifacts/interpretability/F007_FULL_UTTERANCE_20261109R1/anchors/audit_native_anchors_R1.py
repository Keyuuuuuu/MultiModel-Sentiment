"""Audit candidate F007 mouth/phoneme anchors from the original local sources."""

import argparse
from fractions import Fraction
import gzip
import hashlib
from itertools import groupby
import json
from pathlib import Path
import sys
import time
import wave

import cv2
import numpy as np
import scipy
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from analysis.interpretability.f007_real_media_preview import (
    ANNOTATION_END, ANNOTATION_START, AVI, FRAME_PERIOD, SOURCES, TIMELINE, TIMELINE_SHA,
    UTTERANCE, WAV, load_av, require, sha, validate_frame, yuv_digest,
)

PREVIOUS = HERE.parent.parent / "F007_SYNC_SPEAKER_20261109R1"
PHSEG = PREVIOUS / "alignment_sources/Ses03F_impro02_F007.phseg"
WDSEG = PREVIOUS / "alignment_sources/Ses03F_impro02_F007.wdseg"
TIMEINFO = ROOT / "control_web/.local/iemocap_media_preflight_local_20261104R1/source_text_review/documentation_timeinfo.txt"
PHSEG_SHA = "9845b1b7c8b30530df20ab7196a5f8efcdcc1a44e72f27de5dc000d0c21680fc"
WDSEG_SHA = "a4456fe0e26de9425837027664a0f07dfe54ba5ec2ee4aa229f89b7cfee4a00d"
TIMEINFO_SHA = "d1778a42080a9b5a529f8474f89b88f4ab66a4884fd464afa43d33ac75d0b6f7"
RATE = 16000
THRESHOLDS = (70, 110, 150)
FIRST = ANNOTATION_START // FRAME_PERIOD
LAST = -(-ANNOTATION_END // FRAME_PERIOD) - 1
LEFT = (201, 191, 262, 260)
RIGHT = (566, 155, 627, 224)
REPORT = HERE / "native_anchor_audit_R1.json"

# Every row gives a distinct inspection target with nominal source phoneme or
# silence range, plus consecutive original display ordinals used for inspection.
ANCHORS = (
    ("well_w", 84, "W", 1379, "mouth_motion_unresolved", [],
     "Left gaze is down. Subtle lower-face movement is visible but a distinct rounding onset is not readable."),
    ("umm_m", 122, "M", 1390, "closure_unresolved", [],
     "Downcast mouth remains small in the native pixels. No definite complete closure or release."),
    ("actually_ae", 143, "AE", 1398, "mouth_motion_unresolved", [],
     "Left lower face changes slightly near the acoustic rise, with concurrent head and cheek motion."),
    ("labeled_silence_control", 204, "SIL", 1436, "acoustic_burst_in_labeled_silence", [],
     "Neither camera crop gives a unique lip event matching the burst. The forced label says SIL and does not identify its cause."),
    ("they_dh", 299, "DH", 1444, "weak_coarse_candidate", [1447, 1448],
     "The left jaw/lower face appears to move as the head changes angle. The weak energy rise overlaps the bracket, while higher thresholds trigger later."),
    ("i_ay", 399, "AY", 1474, "coarse_local_candidate", [1477, 1478],
     "The left jaw is visibly more open at 1478 than 1477 and the adjacent frames continue opening. Sustained voice-band energy rises within the frame bracket."),
    ("was_w", 437, "W", 1486, "distinct_onset_unresolved", [],
     "Lip shape varies, but no distinct matched rounding onset is readable and the energy threshold does not locate this W onset."),
    ("promoted_p", 451, "P", 1491, "closure_unresolved", [],
     "Lips appear to narrow near 1495 and widen afterward. A complete closure and release are not separately readable."),
    ("promoted_m", 465, "M", 1494, "closure_unresolved", [],
     "The mouth appears open at 1498 within the nominal M label. A brief closure between sampled frames remains unresolved."),
    ("trailing_silence", 501, "SIL", 1505, "end_boundary_unresolved", [],
     "The left head lowers as mouth activity subsides. No exact acoustic/visible offset can be paired."),
)
ENERGY_MATCH_WINDOWS = {
    "well_w": (.80, 1.00), "actually_ae": (1.35, 1.60),
    "labeled_silence_control": (2.60, 2.85), "they_dh": (2.95, 3.20),
    "i_ay": (3.92, 4.12), "was_w": (4.32, 4.56),
    "promoted_m": (4.55, 4.79),
}


def segment_rows(path):
    rows = []
    for line in path.read_text(encoding="ascii").splitlines():
        fields = line.split()
        if len(fields) >= 4 and fields[0].isdigit():
            start, end = map(int, fields[:2])
            rows.append(dict(label=fields[3], source_bins_inclusive=[start, end],
                             nominal_utterance_seconds_half_open=[(start + 2) / 100, (end + 3) / 100]))
    require(rows[0]["source_bins_inclusive"][0] == 0
            and all(a["source_bins_inclusive"][1] + 1 == b["source_bins_inclusive"][0]
                    for a, b in zip(rows, rows[1:])), "Nonconsecutive forced alignment bins")
    return rows


def read_pcm():
    rate = RATE
    start = ANNOTATION_START * rate
    samples = (ANNOTATION_END - ANNOTATION_START) * rate
    require(start.denominator == samples.denominator == 1, "Source audio bounds are fractional")
    with wave.open(str(UTTERANCE), "rb") as source:
        require((source.getframerate(), source.getnchannels(), source.getsampwidth(), source.getnframes())
                == (rate, 1, 2, int(samples)), "Unexpected utterance PCM shape")
        original = source.readframes(int(samples))
    with wave.open(str(WAV), "rb") as source:
        require((source.getframerate(), source.getnchannels(), source.getsampwidth()) == (rate, 2, 2),
                "Unexpected dialogue PCM shape")
        source.setpos(int(start))
        stereo = np.frombuffer(source.readframes(int(samples)), dtype="<i2").reshape(-1, 2)
    require(stereo[:, 1].tobytes() == original and stereo[:, 0].tobytes() != original,
            "Full F007 utterance does not match unique dialogue channel 1")
    pcm = np.frombuffer(original, dtype="<i2")
    voice = sosfiltfilt(butter(4, [300, 3400], fs=rate, btype="bandpass", output="sos"), pcm)
    centers = np.arange(160, len(pcm) - 160, 80)
    rms = [np.sqrt(np.mean(voice[i - 160:i + 160] ** 2)) for i in centers]
    runs_by_threshold = {}
    for threshold in THRESHOLDS:
        runs = []
        for active, group in groupby(zip(centers, rms), key=lambda row: row[1] >= threshold):
            run = list(group)
            if active and len(run) >= 8:
                runs.append(dict(first_center_seconds=int(run[0][0]) / rate,
                                 last_center_seconds=int(run[-1][0]) / rate,
                                 peak_rms=round(float(max(row[1] for row in run)), 6)))
        runs_by_threshold[str(threshold)] = runs
    silence_start, silence_end = (round(seconds * rate) for seconds in (2.70, 2.84))
    return {
        "scope": "source utterance WAV vs native dialogue WAV, separate from physical lip sync",
        "sample_rate": rate,
        "mono_samples": len(pcm),
        "absolute_dialogue_sample_range_half_open": [int(start), int(start + samples)],
        "matched_zero_based_channel": 1,
        "sample_exact_equality": True,
        "canonical_pcm_sha256": hashlib.sha256(original).hexdigest(),
        "envelope_method": "300-3400 Hz fourth-order Butterworth forward-backward, 20 ms RMS, 5 ms center hop",
        "run_rule": "at least eight consecutive centers above or equal to threshold",
        "runs_by_pcm_rms_threshold": runs_by_threshold,
        "silence_control_raw_rms_by_channel_at_2_70_to_2_84": [
            round(float(value), 6) for value in np.sqrt(np.mean(stereo[silence_start:silence_end].astype(float) ** 2, axis=0))
        ],
    }


def decode_frames():
    started = time.monotonic()
    with gzip.open(TIMELINE, "rt", encoding="utf-8") as handle:
        reference = json.load(handle)["frames"]
    wanted = {i for _, _, _, first, *_ in ANCHORS for i in range(first, first + 8)}
    cv2.setNumThreads(1)
    av = load_av()
    evidence, crops = [], {}
    with av.open(str(AVI), mode="r", hwaccel=None) as source:
        stream = source.streams.video[0]
        stream.codec_context.thread_count = 1
        stream.codec_context.thread_type = "NONE"
        require(stream.codec_context.name == "mpeg4" and stream.codec_context.codec_tag == "DX50"
                and Fraction(stream.time_base) == FRAME_PERIOD, "Unexpected original AVI")
        for i, frame in enumerate(source.decode(stream)):
            require(time.monotonic() - started <= 25, "Native decode time bound exceeded")
            row = reference[i]
            validate_frame(frame, i, row)
            timestamp = i * FRAME_PERIOD
            require(row["coded_VOP_clock"] == i * 1000
                    and Fraction(row["relative_AVI_time_numerator"], row["relative_AVI_time_denominator"]) == timestamp,
                    "Source presentation clock differs")
            if i >= FIRST:
                evidence.append(dict(display_ordinal=i, source_time_seconds=float(timestamp),
                                     utterance_time_seconds=float(timestamp - ANNOTATION_START),
                                     source_time_rational_seconds=str(timestamp), source_decoder_pts=frame.pts,
                                     source_yuv_sha256=yuv_digest(frame)))
            if i in wanted:
                bgr = frame.to_ndarray(format="bgr24")
                crops[i] = tuple(bgr[y0:y1, x0:x1].copy() for x0, y0, x1, y1 in (LEFT, RIGHT))
            if i == LAST:
                break
    require([row["display_ordinal"] for row in evidence] == list(range(FIRST, LAST + 1))
            and crops.keys() == wanted, "Incomplete source-native coverage")
    return evidence, crops, av.__version__


def contact_sheet(crops, first, paired):
    tiles = []
    for i in range(first, first + 8):
        left, right = crops[i]
        image = np.hstack((left, right)) if paired else left
        enlarged = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.putText(enlarged, str(i), (3, 14), cv2.FONT_HERSHEY_SIMPLEX, .48, (250, 250, 250), 1, cv2.LINE_AA)
        tiles.append(enlarged)
    grid = np.vstack((np.hstack(tiles[:4]), np.hstack(tiles[4:])))
    ok, encoded = cv2.imencode(".png", grid)
    require(ok, "Could not encode native crops")
    return encoded.tobytes()


def audit():
    source_pins = {"avi": (AVI, SOURCES["avi"][2]), "dialogue_wav": (WAV, SOURCES["dialogue_wav"][2]),
                   "utterance_wav": (UTTERANCE, SOURCES["utterance_wav"][2]), "timeline": (TIMELINE, TIMELINE_SHA),
                   "phseg": (PHSEG, PHSEG_SHA), "wdseg": (WDSEG, WDSEG_SHA), "timeinfo": (TIMEINFO, TIMEINFO_SHA)}
    for label, (path, expected) in source_pins.items():
        require(sha(path) == expected, f"Unexpected source digest for {label}")
    phseg, wdseg = segment_rows(PHSEG), segment_rows(WDSEG)
    phones_by_start = {row["source_bins_inclusive"][0]: row for row in phseg}
    audio = read_pcm()
    frames, crops, pyav_version = decode_frames()
    reviews, image_bytes = [], {}
    for name, source_bin, phone, first, outcome, observations, reason in ANCHORS:
        label = phones_by_start[source_bin]
        require(label["label"] == phone, f"Unexpected phone label for {name}")
        paired = name == "labeled_silence_control"
        png = contact_sheet(crops, first, paired)
        filename = name + "_R1.png"
        image_bytes[filename] = png
        nominated = {
            "id": name, "classification": outcome, "phoneme": label,
            "forced_word": next((word["label"] for word in wdseg
                                 if word["source_bins_inclusive"][0] <= source_bin <= word["source_bins_inclusive"][1]), None),
            "inspected_ordinals": list(range(first, first + 8)), "native_crop": filename,
            "native_crop_sha256": hashlib.sha256(png).hexdigest(), "paired_left_right_control": paired,
            "manual_observation": reason, "manual_event_bracket_ordinals": observations,
            "manual_event_bracket_utterance_seconds": [
                float(i * FRAME_PERIOD - ANNOTATION_START) for i in observations
            ],
        }
        if name in ENERGY_MATCH_WINDOWS:
            low, high = ENERGY_MATCH_WINDOWS[name]
            nominated["searched_acoustic_onset_window_seconds_half_open"] = [low, high]
            nominated["sustained_energy_onset_seconds_by_threshold"] = {
                threshold: [run["first_center_seconds"] for run in runs if low <= run["first_center_seconds"] < high]
                for threshold, runs in audio["runs_by_pcm_rms_threshold"].items()
            }
        reviews.append(nominated)
    return {
        "schema_version": 1,
        "sample_id": "Ses03F_impro02_F007",
        "scope": "one complete F007 utterance, original native AVI display and original WAV",
        "classification": "one_coarse_local_candidate_no_distinct_multi_anchor_confirmation",
        "physical_lip_synchrony_verified": False, "physical_lag_estimated": False,
        "physical_offset_applied": False, "model_inference_calls": 0,
        "full_annotation_dialogue_seconds_half_open": [float(ANNOTATION_START), float(ANNOTATION_END)],
        "duration_seconds": float(ANNOTATION_END - ANNOTATION_START),
        "source_pins": {label: {"path": path.relative_to(ROOT).as_posix(), "sha256": digest}
                        for label, (path, digest) in source_pins.items()},
        "presentation": {
            "source_frame_period_seconds": str(FRAME_PERIOD), "full_display_ordinals": [FIRST, LAST],
            "verified_native_frame_count": len(frames), "validated_sequential_count": LAST + 1,
            "native_geometry": [720, 480], "left_xyxy_half_open": list(LEFT), "right_xyxy_half_open": list(RIGHT),
            "frames": frames,
        },
        "forced_alignment_mapping": "Utterance time = (10-ms bin + 2)/100 from source timeinfo. End is the start of the next bin.",
        "audio": audio,
        "review": reviews,
        "versions": {"opencv": cv2.__version__, "numpy": np.__version__, "scipy": scipy.__version__, "pyav": pyav_version},
        "limitations": [
            "Labels guide where to inspect and do not identify a clock offset or prove a phonetic event in a native frame.",
            "Crops are magnified for readability without adding source detail. The mouth is small and downcast in early phrases.",
            "Acoustic thresholds identify sustained band energy, which can include non-phonetic activity. The labeled silence control contains a strong burst.",
            "I/AY is a coarse coincidence. The THEY candidate depends on an ambiguous head/lower-face change and the low threshold.",
            "This was single-reviewer, cue-directed inspection without independent blind landmark labels. No whole-utterance physical synchronization claim.",
        ],
    }, image_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute and compare saved evidence")
    check = parser.parse_args().check
    result, images = audit()
    files = {name: raw for name, raw in images.items()}
    files[REPORT.name] = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if check:
        require(all((HERE / name).read_bytes() == raw for name, raw in files.items()), "Saved anchor audit differs")
    else:
        require(not any((HERE / name).exists() for name in files), "New anchor audit paths required")
        for name, raw in files.items():
            with (HERE / name).open("xb") as handle:
                handle.write(raw)
    print("Full F007 anchor audit reproduced" if check else str(REPORT))


if __name__ == "__main__":
    main()
