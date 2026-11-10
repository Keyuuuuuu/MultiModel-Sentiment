"""Exercise F007 RGB identity with transient manufactured NPZs on real native pictures."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import wave
import zipfile

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from analysis.interpretability.f007_real_media_preview import (
    AVI, CLIP_START, FRAME_PERIOD, SOURCES, sha, require,
)

OUTPUT = HERE / "real_source_fixture_R1.json"
DECODE_RECEIPT = HERE.parent.parent / "F007_VISUAL_FULL_TIMELINE_20261109R1/decoder/decoder_readback_R1.json"
DECODE_SHA = "e6009d9df3884839f1e4e7c0daf759e30b48c5aa01ee80ecc63ee9d467dfaa89"
CROP_AUDIO = HERE.parent.parent / "F007_REAL_AV_REPLAY_20261109R1/media_preview/f007_original_crop.wav"
CROP_AUDIO_SHA = "b0ae7f59b905c80deb1206e176cf40f051fb09bc07c2ff4355ac8009a0a43d56"
UTTERANCE_START = Fraction("45.3025")
FPS = 29.97
NATIVE_ORDINALS = (1410, 1439, 1469)
FIXTURE_CROP = (192, 163, 270, 256)
FIXTURE_ROI = (0.0, 0.25, 0.5, 0.75)
TAMPER = (1, 109, 83, 2)


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_array(array):
    return hash_bytes(array.tobytes(order="C"))


def source_frames():
    require(sha(AVI) == SOURCES["avi"][2] and sha(DECODE_RECEIPT) == DECODE_SHA,
            "Unexpected AVI or native decode receipt")
    rows = {row["display_ordinal"]: row for row in json.loads(DECODE_RECEIPT.read_bytes())["rows"]}
    capture = cv2.VideoCapture(str(AVI), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    found = []
    try:
        require(capture.isOpened() and capture.get(cv2.CAP_PROP_FPS) == FPS
                and capture.get(cv2.CAP_PROP_FRAME_COUNT) == 9446, "Unexpected independent decoder")
        for ordinal in range(NATIVE_ORDINALS[-1] + 1):
            require(capture.grab() and round(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1 == ordinal,
                    "Native fixture sequence differs")
            if ordinal not in NATIVE_ORDINALS:
                continue
            ok, bgr = capture.retrieve()
            require(ok and bgr.shape == (480, 720, 3) and bgr.dtype == np.uint8
                    and sha_array(bgr) == rows[ordinal]["native_bgr_sha256"],
                    "Fixture native picture differs from pinned source")
            found.append(bgr)
    finally:
        capture.release()
    require(len(found) == len(NATIVE_ORDINALS), "Incomplete fixture native pictures")
    return found


def independently_prepare_rgb(bgr):
    # Use NumPy channel reversal and edge padding rather than OpenCV's channel
    # conversion and border operators so the two preparation paths differ.
    x0, y0, x1, y1 = FIXTURE_CROP
    rgb = bgr[y0:y1, x0:x1, ::-1].copy()
    h, w = rgb.shape[:2]
    require((h, w) == (93, 78), "Fixture needs a rectangular crop with asymmetric padding")
    left = (h - w) // 2
    square = np.pad(rgb, ((0, 0), (left, h - w - left), (0, 0)), mode="edge")
    return cv2.resize(square, (224, 224), interpolation=cv2.INTER_CUBIC)


def fixture_data():
    cv2.setNumThreads(1)
    frames = np.stack([independently_prepare_rgb(bgr) for bgr in source_frames()])
    require(sha(CROP_AUDIO) == CROP_AUDIO_SHA, "Unexpected source audio crop")
    with wave.open(str(CROP_AUDIO), "rb") as reader:
        require((reader.getnchannels(), reader.getsampwidth(), reader.getframerate(), reader.getnframes())
                == (1, 2, 16000, 48000), "Unexpected source WAV layout")
        audio = np.frombuffer(reader.readframes(48000), dtype="<i2").astype("<f4") / np.float32(32768)
    count = len(NATIVE_ORDINALS)
    start = float(CLIP_START)
    metadata = dict(sample_id="Ses03F_impro02_F007", crop_start_s=1.22875, crop_duration_s=3.0,
                    audio_source_start_s=1.22875, video_source_start_s=start,
                    audio_source_rate=16000, audio_source_channels=1, audio_original_duration_s=5.4575,
                    video_original_duration_s=9446 / FPS, video_fps=FPS,
                    timestamp_source="frame_index/fps; constant-frame-rate assumption requires source audit",
                    video_offset={"video_offset_s": 0.0, "reason": "source timestamps; no correction"},
                    target_roi_normalized=list(FIXTURE_ROI), target_identity_source="manually_confirmed_roi",
                    face_model_sha256=None, normalization="none; raw amplitude retained",
                    temporal_policy="fixed_center_shared_window",
                    crop_policy="clip_union_square_margin_1.15_target_clipped_replicate_letterbox")
    requested = [round((start + (i + .5) * 3 / count) * FPS) for i in range(count)]
    require(requested == list(NATIVE_ORDINALS), "Independent fixture sampling formula differs")
    payload = dict(audio=audio, sample_rate=np.asarray(16000, dtype="<i4"),
                   metadata_json=np.asarray(json.dumps(metadata)), frames=frames,
                   frame_mask=np.ones(count, dtype=bool),
                   frame_times_s=np.asarray([i / FPS - start for i in NATIVE_ORDINALS], dtype="<f4"),
                   frame_indices=np.asarray(NATIVE_ORDINALS, dtype="<i8"),
                   face_boxes_xyxy=np.asarray([[196, 172, 262, 249], [197, 174, 262, 249],
                                              [198, 169, 263, 249]], dtype="<f4"),
                   crop_box_xyxy=np.asarray(FIXTURE_CROP, dtype="<i4"))
    return metadata, payload


def write_npz(path, payload):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **payload)
    with zipfile.ZipFile(path) as archive:
        require(len(archive.namelist()) == 9 and archive.testzip() is None,
                "Fixture needs nine valid CRC-checked original members")
    return dict(sha256=sha(path), bytes=path.stat().st_size)


def audit():
    from analysis.interpretability.f007_prepared_rgb_identity import authenticate_f007_prepared_rgb

    metadata, payload = fixture_data()
    with tempfile.TemporaryDirectory(prefix="f007_rgb_fixture_") as temporary:
        work = Path(temporary)
        prepared_path = work / "fixture_exact.npz"
        prepared = write_npz(prepared_path, payload)
        kwargs = dict(expected_preparation=metadata, expected_num_frames=len(NATIVE_ORDINALS), max_seconds=30)
        result = authenticate_f007_prepared_rgb(prepared_path, expected_prepared_sha256=prepared["sha256"],
                                               expected_prepared_bytes=prepared["bytes"], **kwargs)
        evidence = result["pixel_evidence"]
        require(evidence["prepared_RGB_matches_registered_native_frames"] is True
                and evidence["production_roi_qualified"] is False
                and evidence["training_parent_qualified"] is False and evidence["model_calls"] == 0,
                "Fixture pixel identity or scope differs")
        crosswalk = result["crosswalk"]
        mapping = result["full_replay_mapping"]
        require([row["recovered_display_ordinal"] for row in crosswalk["frames"]] == list(NATIVE_ORDINALS)
                and [row["recovered_display_ordinal"] for row in mapping["frames"]] == list(NATIVE_ORDINALS),
                "Native fixture crosswalk differs")
        expected_times = [str(i * FRAME_PERIOD - UTTERANCE_START) for i in NATIVE_ORDINALS]
        require([row["replay_time_rational_seconds"] for row in mapping["frames"]] == expected_times
                and mapping["replay_anchor_slots"] == mapping["unique_replay_frame_anchors"] == len(NATIVE_ORDINALS)
                and mapping["visual_trace_admitted"] is False and mapping["trained_visual_parent_admitted"] is False,
                "Full replay mapping or visual trace scope differs")

        original = int(payload["frames"][TAMPER])
        tampered_frames = payload["frames"].copy()
        tampered_frames[TAMPER] ^= np.uint8(1)
        tampered_path = work / "fixture_one_wrong_RGB_byte.npz"
        tampered = write_npz(tampered_path, dict(payload, frames=tampered_frames))
        require(tampered["sha256"] != prepared["sha256"], "Tampered NPZ must have its own valid pin")
        try:
            authenticate_f007_prepared_rgb(tampered_path, expected_prepared_sha256=tampered["sha256"],
                                          expected_prepared_bytes=tampered["bytes"], **kwargs)
        except ValueError as error:
            rejection = str(error)
            require("RGB" in rejection or "pixel" in rejection.lower(), "Expected an RGB identity rejection")
        else:
            raise ValueError("Unexpectedly authenticated the tampered prepared RGB")
        rows = [
            dict(slot=slot, ordinal=ordinal, full_utterance_time_rational=relative,
                 fixture_prepared_rgb_sha256=sha_array(payload["frames"][slot]))
            for slot, (ordinal, relative) in enumerate(zip(NATIVE_ORDINALS, expected_times))
        ]
    return dict(
        schema_version=1, status="manufactured_fixture_passed_with_real_F007_native_images",
        sample_id=metadata["sample_id"],
        prepared_npz_is_manufactured_fixture=True, original_avi_sha256=SOURCES["avi"][2],
        decoder_receipt_sha256=DECODE_SHA, opencv_version=cv2.__version__, numpy_version=np.__version__,
        original_parent_or_preparation_claim=False, production_roi_qualified=False,
        training_parent_qualified=False, physical_lip_synchrony_verified=False, model_calls=0,
        fixture_metadata=metadata, fixture_crop_xyxy=list(FIXTURE_CROP), fixture_exact_npz=prepared,
        positive=dict(authenticated=True, rows=rows, crosswalk=crosswalk, full_replay_mapping=mapping),
        negative=dict(authenticated=False, npz=tampered, coordinate_THWC=list(TAMPER),
                      original_uint8=original, altered_uint8=int(tampered_frames[TAMPER]), rejection=rejection),
        scope_note="NPZ files and their geometry were manufactured for this test. No detector, prepared training file, production ROI or model was authenticated. NPZs were deleted with the temporary directory.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute and compare stable fixture results")
    parser.add_argument("--receipt", choices=(OUTPUT.name, 'real_source_fixture_R2.json'), default=OUTPUT.name)
    args = parser.parse_args()
    output_path = OUTPUT.with_name(args.receipt)
    encoded = (json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if args.check:
        require(output_path.read_bytes() == encoded, "Saved fixture evidence differs from rerun")
        print("F007 real-source manufactured fixture reproduced")
    else:
        with output_path.open("xb") as output:
            output.write(encoded)
        print(output_path)


if __name__ == "__main__":
    main()
