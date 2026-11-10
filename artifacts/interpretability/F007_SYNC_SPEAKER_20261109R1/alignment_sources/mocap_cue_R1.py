"""Summarize uncalibrated F007 mouth-marker deformation near one cue."""
from itertools import combinations
import hashlib
import json
from math import dist, isfinite, sqrt
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
PREVIEW = HERE.parent.parent / "F007_REAL_AV_REPLAY_20261109R1/media_preview/preview_receipt.json"
CHECK = HERE.parent / "av_check_R1.json"
MOCAP = HERE / "Ses03F_impro02_F007.txt"
MOCAP_SHA256 = "cac5d4f04238591e2cae85929ae5116677e632bd4f3271e3ace71ba47e8a30fe"
MOUTH_MARKERS = tuple(f"Mou{i}" for i in range(1, 9))
BASELINE = (2.45, 2.70)
WINDOWS = ((2.45, 2.60), (2.60, 2.70), (2.70, 2.73), (2.73, 2.75),
           (2.75, 2.775), (2.775, 2.80), (2.80, 2.825), (2.825, 2.85))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def assess():
    raw = MOCAP.read_bytes()
    require(sha(raw) == MOCAP_SHA256, "Unexpected F007 motion source digest")
    preview_raw = PREVIEW.read_bytes()
    check_raw = CHECK.read_bytes()
    preview = json.loads(preview_raw)
    check = json.loads(check_raw)
    require(preview["sample_id"] == check["sample_id"] == "Ses03F_impro02_F007", "Unexpected sample")
    crop = preview["source_crop_half_open_samples"]
    sample_rate = preview["source_crop_sample_rate"]
    require(crop == [19660, 67660] and sample_rate == 16000, "Unexpected F007 replay window")
    crop_start = crop[0] / sample_rate

    names, axes, *lines = raw.decode("ascii").splitlines()
    header = names.split()
    coordinate_count = len(axes.split())
    require(header[:2] == ["Frame#", "Time"] and coordinate_count == 3 * (len(header) - 2),
            "Unexpected F007 motion header")
    marker_cols = [3 * (header.index(name) - 2) for name in MOUTH_MARKERS]
    pairs = tuple(combinations(range(len(marker_cols)), 2))
    rows = []
    missing_frames = []
    for line in lines:
        frame, source_time, *coordinates = line.split()
        frame, source_time = int(frame), float(source_time)
        xyz = tuple(float(value) for value in coordinates)
        require(len(xyz) == coordinate_count, "Unexpected F007 motion row length")
        points = tuple(xyz[column:column + 3] for column in marker_cols)
        if any(not all(isfinite(value) for value in point) or point == (0, 0, 0) for point in points):
            missing_frames.append((frame, source_time))
            rows.append((frame, source_time, None))
        else:
            rows.append((frame, source_time, tuple(dist(points[a], points[b]) for a, b in pairs)))
    require(len(rows) == 654 and all(b[0] == a[0] + 1 and b[1] > a[1] for a, b in zip(rows, rows[1:])),
            "Unexpected F007 frame sequence")
    require(all(not 0 <= t - crop_start < 3.0 for _, t in missing_frames),
            "An incomplete mouth-marker frame falls within the replay")

    baseline = [distances for _, t, distances in rows if BASELINE[0] <= t - crop_start < BASELINE[1]]
    reference = tuple(median(distances) for distances in zip(*baseline))
    samples = [
        dict(frame=frame, utterance_time_seconds=t, replay_seconds_under_nominal_origin=t - crop_start,
             deformation_rms=sqrt(sum((value - ref) ** 2 for value, ref in zip(distances, reference)) / len(pairs)))
        for frame, t, distances in rows if distances is not None
    ]

    def select(low, high):
        return [row for row in samples if low <= row["replay_seconds_under_nominal_origin"] < high]

    late = select(2.75, 2.825)
    return {
        "schema_version": 1,
        "sample_id": preview["sample_id"],
        "status": "exploratory_mouth_marker_deformation_compatible_with_late_cue",
        "method": "RMS distance from the baseline median of each of all 28 3D marker-pair separations",
        "units": "native source coordinate units",
        "source_hashes": {
            "mocap_rotated": MOCAP_SHA256,
            "preview_receipt": sha(preview_raw),
            "separate_av_check": sha(check_raw),
        },
        "marker_names": MOUTH_MARKERS,
        "pair_count": len(pairs),
        "all_zero_or_nonfinite_marker_frames": missing_frames,
        "source_timing": {
            "first_frame": rows[0][0],
            "last_frame": rows[-1][0],
            "frame_count": len(rows),
            "first_utterance_seconds": rows[0][1],
            "last_utterance_seconds": rows[-1][1],
            "mean_rate_hz": (len(rows) - 1) / (rows[-1][1] - rows[0][1]),
            "replay_origin_rule": "utterance-relative MoCap Time minus the nominal 19660/16000 s audio crop origin",
            "crop_utterance_start_seconds": crop_start,
        },
        "baseline_nominal_replay_seconds_half_open": BASELINE,
        "baseline_frame_count": len(baseline),
        "windows": [
            dict(nominal_replay_seconds_half_open=(lo, hi), frame_count=len(select(lo, hi)),
                 median_deformation_rms=median(row["deformation_rms"] for row in select(lo, hi)))
            for lo, hi in WINDOWS
        ],
        "late_samples": late,
        "late_local_peak": max(late, key=lambda row: row["deformation_rms"]),
        "separate_candidate": check["manual_candidate"],
        "scope": [
            "The exploratory window and baseline were chosen after the late cue was observed.",
            "Pairwise distances remove rigid translation and rotation. Individual lip anatomy and jaw opening remain uncalibrated.",
            "The deformation develops before the cue and reaches a local peak near it. A unique MoCap onset cannot be isolated from this metric.",
            "MoCap and replay use a nominal utterance origin for comparison. Independent MoCap-to-AVI origin, absolute lag, and whole-clip synchrony remain undetermined.",
        ],
        "physical_offset_applied": False,
        "physical_lip_synchrony_verified": False,
        "model_calls": 0,
    }


if __name__ == "__main__":
    print(json.dumps(assess(), indent=2, allow_nan=False))
