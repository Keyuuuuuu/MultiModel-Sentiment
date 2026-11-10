"""Explore physical lip/audio timing in the fixed F007 replay, on CPU."""

import argparse
import hashlib
from itertools import groupby
import json
from pathlib import Path

import cv2
import numpy as np
import scipy
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt


HERE = Path(__file__).resolve().parent
MEDIA = HERE.parent / "F007_REAL_AV_REPLAY_20261109R1" / "media_preview"
RECEIPT_SHA256 = "d125b99a570069a4b2f3102f36e0a0d949c57f5400423a9989af7bf5bec39412"
OUTPUT = HERE / "av_check_R1.json"

# Half-open source-proxy pixel boxes in x0, y0, x1, y1 order.
REGIONS = {
    "left": {"patch": (111, 95, 180, 174), "upper": (128, 114, 168, 143),
             "lower": (143, 146, 165, 168)},
    "right": {"patch": (362, 90, 418, 156), "upper": (372, 97, 405, 123),
              "lower": (377, 124, 396, 145)},
}
FLOW = dict(pyr_scale=.5, levels=2, winsize=11, iterations=3, poly_n=5,
            poly_sigma=1.2, flags=0)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_inputs():
    receipt_path = MEDIA / "preview_receipt.json"
    if digest(receipt_path) != RECEIPT_SHA256:
        raise ValueError("Unexpected F007 media receipt")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    video = MEDIA / receipt["video"]["file"]
    audio = MEDIA / receipt["audio"]["file"]
    for file, metadata in ((video, receipt["video"]), (audio, receipt["audio"])):
        if digest(file) != metadata["sha256"]:
            raise ValueError(f"Unexpected media bytes for {file.name}")

    reader = cv2.VideoCapture(str(video))
    frames = []
    try:
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            if frame.shape != (320, 480, 3):
                raise ValueError("Unexpected preview frame geometry")
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    finally:
        reader.release()
    mapping = receipt["video"]["frames"]
    if len(frames) != len(mapping) or len(frames) != 91:
        raise ValueError("Frame decode does not cover the receipt")
    if [row["display_ordinal"] for row in mapping] != list(range(1394, 1485)):
        raise ValueError("Unexpected source display order")

    rate, pcm = wavfile.read(audio)
    if rate != 16000 or pcm.shape != (48000,) or pcm.dtype != np.int16:
        raise ValueError("Unexpected fixed WAV layout")
    return receipt, mapping, frames, rate, pcm


def flow_metrics(frames, region):
    x0, y0, x1, y1 = region["patch"]

    def crop_flow(flow, box):
        left, top, right, bottom = box
        return flow[top - y0:bottom - y0, left - x0:right - x0]

    crops = [frame[y0:y1, x0:x1] for frame in frames]
    rows = []
    for previous, current in zip(crops[:-1], crops[1:]):
        flow = cv2.calcOpticalFlowFarneback(previous, current, None, **FLOW)
        upper = crop_flow(flow, region["upper"])
        lower = crop_flow(flow, region["lower"])
        translation = np.median(upper, axis=(0, 1))
        lower_residual = np.linalg.norm(lower - translation, axis=2)
        rows.append((np.median(lower_residual), np.quantile(lower_residual, .8),
                     np.median(np.linalg.norm(upper, axis=2))))
    return np.asarray(rows)


def lag_summary(motion, frame_pair_times, audio_times, audio_log_rms):
    # Every shift uses the same frame pairs and stays within the waveform crop.
    keep = (frame_pair_times >= .32) & (frame_pair_times <= 2.68)
    shifts_ms = np.arange(-300, 301, 10)
    values = [
        float(np.corrcoef(motion[keep], np.interp(frame_pair_times[keep] + lag / 1000,
                                                audio_times, audio_log_rms))[0, 1])
        for lag in shifts_ms
    ]
    if not np.isfinite(values).all():
        raise ValueError("Undefined correlation")
    peak = int(np.argmax(values))
    return dict(zero_lag_r=round(values[30], 6), searched_peak_r=round(values[peak], 6),
                searched_peak_lag_ms=int(shifts_ms[peak]),
                r_by_search_lag=[round(r, 6) for r in values])


def sustained_onsets(audio_times, audio_rms, threshold):
    groups = groupby(zip(audio_times, audio_rms >= threshold), key=lambda row: row[1])
    return [float(run[0][0]) for active, group in groups
            if len(run := list(group)) >= 8 and active]


def audit():
    cv2.setNumThreads(1)
    receipt, mapping, frames, rate, pcm = read_inputs()
    times = np.asarray([row["preview_pts_ticks"] / 95904 for row in mapping])
    if np.any(np.diff(times) <= 0):
        raise ValueError("Preview frame times are not strictly increasing")
    pair_times = (times[:-1] + times[1:]) / 2

    band = sosfiltfilt(butter(4, [300, 3400], fs=rate, btype="bandpass", output="sos"), pcm)
    centers = np.arange(160, len(pcm) - 160, 80)
    rms = np.asarray([np.sqrt(np.mean(band[i - 160:i + 160] ** 2)) for i in centers])
    audio_times = centers / rate
    log_rms = np.log1p(rms)

    signals = ("lower_face_residual_median", "lower_face_residual_p80", "upper_head_motion_median")
    scores = {}
    for side, boxes in REGIONS.items():
        flows = flow_metrics(frames, boxes)
        scores[side] = {name: lag_summary(flows[:, col], pair_times, audio_times, log_rms)
                        for col, name in enumerate(signals)}

    return {
        "schema_version": 1,
        "sample_id": receipt["sample_id"],
        "scope": "fixed 3-second F007 preview only",
        "classification": "exploratory_physical_lip_audio_check_inconclusive",
        "physical_lip_synchrony_verified": False,
        "physical_lag_estimated": False,
        "physical_offset_applied": False,
        "speaker_identity_inferred_from_this_check": False,
        "global_AV_alignment_verified": False,
        "model_inference_calls": 0,
        "input_sha256": {"preview_receipt": RECEIPT_SHA256, "video": receipt["video"]["sha256"],
                         "audio": receipt["audio"]["sha256"]},
        "versions": {"opencv": cv2.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
        "video": {"frames_read": len(frames), "first_source_ordinal": 1394, "last_source_ordinal": 1484,
                  "time_base": "1/95904",
                  "timing": "ordered preview decode with frame timestamps from the hash-pinned receipt",
                  "frame_pair_time": "midpoint of consecutive exact presentation timestamps"},
        "audio": {"samples": len(pcm), "sample_rate": rate, "passband_hz": [300, 3400],
                  "filter": "fourth-order Butterworth bandpass, forward-backward SOS",
                  "rms_window_ms": 20, "rms_center_spacing_ms": 5,
                  "sustained_onset_definition": "first center of >=8 consecutive above-threshold RMS centers",
                  "all_sustained_onsets_seconds_by_pcm_rms_threshold": {
                      str(level): sustained_onsets(audio_times, rms, level) for level in (70, 110, 150)
                  }},
        "manual_candidate": {
            "observation": "Left jaw appears more open in proxy frame 84 than frame 83, near the late sustained voice-band rise.",
            "preview_frame_indices": [83, 84],
            "source_ordinals": [mapping[i]["display_ordinal"] for i in (83, 84)],
            "frame_presentation_ticks": [mapping[i]["preview_pts_ticks"] for i in (83, 84)],
            "frame_presentation_seconds": [float(times[i]) for i in (83, 84)],
            "sustained_audio_onset_seconds_by_pcm_rms_threshold": {
                str(level): sustained_onsets(audio_times, rms, level)[-1] for level in (70, 110, 150)
            },
            "limit": "A qualitative observation between two frames, without a uniquely matched phonetic event or independent annotators. The RMS center also averages +/-10 ms.",
        },
        "flow_check": {
            "region_definition": "Hand-chosen proxy boxes; xyxy half-open. Upper region supplies median head translation and serves as a nuisance control. Right participant serves as a separate visual control.",
            "regions_xyxy": REGIONS,
            "farneback": FLOW,
            "decoded_frame_pairs": len(pair_times),
            "frame_pair_midpoint_window_seconds": [.32, 2.68],
            "evaluated_frame_pairs": int(np.count_nonzero((pair_times >= .32) & (pair_times <= 2.68))),
            "window_reason": "Common shift support within the waveform crop. The late manual candidate is evaluated separately.",
            "correlation": "Pearson r between fixed flow statistic and linearly interpolated log(1 + voice-band RMS)",
            "lag_ms": list(range(-300, 301, 10)),
            "lag_sign": "Positive searches audio after the visual frame pair.",
            "results": scores,
        },
        "interpretation": [
            "The one late candidate is compatible with approximate local coincidence.",
            "The right control has a higher exploratory correlation peak than the left for both lower-face statistics. Upper-head motion also correlates, so these shifts are not identified physical delays.",
            "Downcast and turning head, small mouth area, window averaging, and unrelated motion limit a lip-specific estimate.",
            "This result does not revise source audio clock agreement, infer a speaker from motion, or verify a whole dialogue.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute and compare with saved results")
    args = parser.parse_args()
    result = audit()
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.check:
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != json.loads(encoded):
            raise ValueError("Saved exploratory result differs from recomputation")
        print("F007 exploratory AV check reproduced")
    else:
        with OUTPUT.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(encoded)
        print(OUTPUT)


if __name__ == "__main__":
    main()
