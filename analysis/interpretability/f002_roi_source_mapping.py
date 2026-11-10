"""Bounded F002 source/ROI audit; no AVI decode, model, or audio computation.

This checks the saved geometry and its metadata chain. Saved per-frame detector
boxes are absent, so it cannot rederive the aggregate face box or certify identity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = "Ses03F_impro01_F002"
DIALOG = "Ses03F_impro01"
BASE = "control_web/.local/iemocap_crop_capacity_probe_20261104R1/"
CAMERA = "control_web/.local/iemocap_speaker_camera_review_20261104R1/"
PINS = {
    "policy": ("configs/interpretability_f002_media_time_reference_v1.json", "ecf5859250c2de585c7fb44208b5338701a328475dc6f33410e0504bce1c0a7b"),
    "plan": (BASE + "sample_plan.json", "1d9ceedbd425adb1d1fd836d5e2643ee4bc7440a01572d4623bdcbcd22ff34df"),
    "results": (BASE + "probe_results.json", "da9bb093ddf244996ac80b0be559d294faeb40acab88f3bf099b0de6e8141bfe"),
    "extraction": (BASE + "source_frame_extraction.json", "e480b054c6005c16b89bbfb528359fc0eefa87d378269f97d57a2023e96895bb"),
    "cache_manifest": (BASE + "source_cache_manifest.json", "cee6654cb821a0fd756a83b20cab2141a15c67d96584d3d9deab29820ec7f9d0"),
    "producer": (BASE + "probe.py", "8261513db81ffde78c0fe0dc2a4bde3a2b76d5918a374fc2fb109063af3b5099"),
    "summary": (BASE + "summary.json", "e0d61a4b1f0916ed2f637e2163fe1a94cf2e2e4320d3bba630ee87278bb97f80"),
    "first_image": (BASE + "Ses03F_impro01_first_image.png", "7c5403f683d51fb1bd888af5fa515200420300b3303adec038aae9a1a85ae5aa"),
    "crop_sheet": (BASE + "crop_AV_review_page3.jpg", "af7bb5c32898ba67b1c5ee190b6021007fd394e97e4da78e6753621d65a9fd83"),
    "review": (CAMERA + "camera_identity_review.json", "93a1d404304c61f8ea82f168ccfbc032962432c07e6622cc6e21510b39f4beb1"),
    "sheet_manifest": (CAMERA + "review_sheets_manifest.json", "b6dd6744c1aee306f988f828f4b541d8186cef3f21203e2f43ab33af1b582ce8"),
    "README": ("control_web/.local/iemocap_media_preflight_local_20261104R1/source_text_review/source_README.txt", "969ff5fe495297a6cb0c22c4d66856e327484c4e4de0f9bdd2a9d3cf6227351b"),
}


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def pinned_bytes(root: Path, relative: str, expected: str) -> bytes:
    path = root / relative
    require(path.stat().st_size <= 3_000_000, "bounded source exceeds 3 MB")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, "source hash mismatch: " + relative)
    return raw


def validate_geometry(box: list[int], pane: list[int], scale: int) -> dict:
    # This is the fixed F002 reference, not a general detector/crop converter.
    # The mapping descriptions below intentionally refer to its 51x51 ROI.
    require(type(scale) is int and scale == 2, "fixed F002 reference requires integer detector scale2")
    require(len(box) == len(pane) == 4, "xyxy requires four coordinates")
    require(all(type(x) is int for x in box + pane), "native coordinates must be integers")
    x0, y0, x1, y1 = pane
    l, t, r, b = box
    require(0 <= x0 < x1 <= 720 and 0 <= y0 < y1 <= 480, "invalid camera pane")
    require(x0 <= l < r <= x1 and y0 <= t < b <= y1, "ROI outside native pane")
    require(box == [189, 194, 240, 245] and pane == [0, 120, 360, 360],
            "fixed F002 reference requires its pinned ROI and camera pane")
    w, h = r - l, b - t
    require(w == h, "this reference requires no square-padding ambiguity")
    # These are ROI envelope edges transformed into detector-input coordinates,
    # NOT stored individual detector detections.
    scaled = [(l - x0) * scale, (t - y0) * scale,
              (r - x0) * scale, (b - y0) * scale]
    return {
        "native_xyxy_half_open": box,
        "native_width_height": [w, h],
        "camera_native_xyxy_half_open": pane,
        "detector_input_scale": scale,
        "detector_input_width_height": [(x1 - x0) * scale, (y1 - y0) * scale],
        "ROI_envelope_in_detector_input_xyxy": scaled,
        "detector_to_native_rule": "native_x=pane_left+detector_x/scale; native_y=pane_top+detector_y/scale",
        "diagnostic_output_width_height": [224, 224],
        "resize_edge_scale": str(Fraction(224, w)),
        "extra_source_resolution_created": False,
        "crop_edge_mapping": "x_native=left+x_output_edge*51/224; y_native=top+y_output_edge*51/224",
        "pixel_center_mapping": "x_native=left+(j+1/2)*51/224-1/2; y_native=top+(i+1/2)*51/224-1/2",
        "interpolation_in_producer": "OpenCV INTER_CUBIC; no square padding for this 51x51 ROI",
        "detector_individual_boxes_saved": False,
        "detector_aggregation_independently_recomputed": False,
    }


def bind_frames(window: dict, extraction: dict) -> list[dict]:
    rows = window["source_images"]
    require(len(rows) == 16, "expected 16 anchors")
    require(len({x["ordinal"] for x in rows}) == 16, "duplicate display ordinal")
    proofs = {x["ordinal"]: x for x in extraction["frames"]}
    out = []
    previous = -1
    for index, row in enumerate(rows):
        ordinal = row["ordinal"]
        require(type(ordinal) is int and ordinal > previous, "unordered display ordinal")
        require(ordinal in proofs, "missing extraction evidence")
        proof = proofs[ordinal]
        display_time = Fraction(ordinal * 100, 2997)
        require(Fraction(row["source_time"]) == display_time, "rational display clock mismatch")
        require(row["source_coded_clock"] == proof["coded_VOP_clock"] == ordinal * 1000,
                "coded VOP binding mismatch")
        require(abs(display_time - Fraction(row["requested_time"])) <= Fraction(50, 2997),
                "anchor is not nearest display frame")
        require(re.fullmatch(r"[0-9a-f]{64}", proof["pixel_YUV_sha256"]) is not None,
                "missing source pixel digest")
        out.append({"diagnostic_frame_index": index, "display_ordinal": ordinal,
                    "source_time_rational_s": str(display_time),
                    "relative_to_annotation_start_s": str(display_time - Fraction(window["video_start_s"])),
                    "requested_time_rational_s": row["requested_time"],
                    "original_decoder_pts": proof["source_pts"],
                    "coded_VOP_clock": proof["coded_VOP_clock"],
                    "source_YUV_SHA256_from_prior_decode": proof["pixel_YUV_sha256"]})
        previous = ordinal
    return out


def build_audit(root: Path = ROOT) -> tuple[dict, dict[str, bytes]]:
    source = {key: pinned_bytes(root, *pin) for key, pin in PINS.items()}
    parsed = {k: json.loads(v) for k, v in source.items()
              if k not in ("producer", "first_image", "crop_sheet", "README")}
    policy = parsed["policy"]
    require(policy["sample_id"] == SAMPLE, "wrong policy sample")
    sample = next(x for x in parsed["plan"]["samples"] if x["sample_id"] == SAMPLE)
    result_rows = [(i, x) for i, x in enumerate(parsed["results"]) if x["sample_id"] == SAMPLE]
    require(len(result_rows) == 2, "missing scale control")
    index, result = next((i, x) for i, x in result_rows if x["input_scale"] == 2)
    require(index == 25 and result["per_frame_face_count"] == [1] * 16, "scale2 result changed")
    require(sample["camera"] == result["camera"] == "left", "camera assignment mismatch")
    require(sample["window"] == result["source_window"], "sample/window mismatch")
    require(result["clip_crop_box_xyxy"] == policy["diagnostic_ROI_box_xyxy"] == [189, 194, 240, 245],
            "saved native ROI differs")
    extraction = next(x for x in parsed["extraction"] if x["dialog"] == DIALOG)
    require(extraction["source_sha256"] == policy["source_video_sha256"], "source AVI identity differs")
    files = parsed["cache_manifest"]["files"]
    require(files[sample["video_member"]]["sha256"] == policy["source_video_sha256"], "AVI manifest mismatch")
    require(files[sample["audio_member"]]["sha256"] == policy["source_audio_sha256"], "WAV manifest mismatch")
    review = next(x for x in parsed["review"]["reviews"] if x["dialog_id"] == DIALOG)
    require(review["speaker_to_camera"] == {"Ses03F": "left", "Ses03M": "right"}, "prior mapping differs")
    readme = source["README"].decode("utf-8")
    require("Female actor is wearing the markers" in readme and "first utterance of the Male actor" in readme,
            "primary filename rule absent")
    match = re.fullmatch(r"((Ses0[1-5])([FM])_.+)_([FM])[0-9]{3}", SAMPLE)
    require(match is not None and match.group(1) == DIALOG, "invalid dataset identifier")
    require(sample["speaker"] == match.group(2) + match.group(4) == "Ses03F", "speaker suffix mismatch")
    require(review["mocap_wearer_dataset_speaker"] == match.group(2) + match.group(3), "wearer prefix mismatch")
    sheet = next(x for x in parsed["summary"]["review_sheets"] if index in x["result_rows"])
    require(sheet["path"] == "crop_AV_review_page3.jpg" and sheet["sha256"] == PINS["crop_sheet"][1], "preview sheet mismatch")
    row_in_sheet = sheet["result_rows"].index(index)
    require(row_in_sheet == 5, "unexpected crop contact row")
    report = {
        "schema_version": 1, "artifact_id": "ROI_SOURCE_MAPPING_001_20261105", "sample_id": SAMPLE,
        "scope": "existing small metadata + cached PNG/JPEG only; no AVI decode, NPZ load, model or audio recomputation",
        "verified_in_this_execution": {"source_metadata_hashes": True, "native_ROI_containment": True,
                                       "scale_coordinate_contract": True, "saved_16_frame_binding": True,
                                       "primary_README_filename_rule": True},
        "sample_binding": {k: sample[k] for k in ("sample_id", "speaker", "dialog_id", "audio_member", "video_member",
                                                  "annotation_source", "annotation_source_sha256", "transcript_source", "transcript_source_sha256")},
        "source_native_width_height": [720, 480],
        "source_AVI_SHA256_from_prior_verified_manifest": policy["source_video_sha256"],
        "source_AVI_rehashed_in_this_execution": False,
        "geometry": validate_geometry(result["clip_crop_box_xyxy"], [0, 120, 360, 360], 2),
        "frames": bind_frames(result["source_window"], extraction),
        "detector_result_prior_observation": {"scale1_face_counts": next(x for _, x in result_rows if x["input_scale"] == 1)["per_frame_face_count"],
                                               "scale2_face_counts": result["per_frame_face_count"],
                                               "scale2_min_confidence": result["minimum_face_confidence"],
                                               "identity_inferred_from_single_face": False},
        "camera_mapping": {"dataset_speaker_from_utterance_suffix": "Ses03F", "dataset_MoCap_wearer_from_dialog_prefix": "Ses03F",
                           "prior_review_observed_MoCap_camera": review["observed_mocap_camera"],
                           "prior_review_mapping": review["speaker_to_camera"],
                           "prior_review_is_new_independent_identity_proof": False,
                           "primary_README_specifies_left_right_camera": False,
                           "identity_from_filename_alone": False,
                           "new_target_window_identity_certificate": False},
        "derived_media": {"context": {"source_key": "first_image", "original_display_ordinal": 0,
                                      "inside_F002_window": False, "purpose": "native geometry and marker context only"},
                          "crop_row": {"source_key": "crop_sheet", "result_index_zero_based": 25,
                                       "row_index_zero_based": 5, "sheet_xyxy_half_open": [0, 790, 1200, 948],
                                       "JPEG_is_exact_source_pixel_inverse": False,
                                       "has_16_face_previews_from_prior_producer": True,
                                       "enlargement_adds_information": False}},
        "claims": {"AV_alignment_verified": False, "target_speaker_ROI_verified": False,
                   "visual_trained_parent_bound": False, "training_ready": False},
        "limits": ["Original per-frame detector boxes are not saved: aggregate ROI cannot be independently recalculated from metadata.",
                   "Native 51x51 ROI is enlarged to 224x224; source face detail stays 51x51.",
                   "MoCap/filename provenance and face presence are not target-window identity or lip-sync proof.",
                   "Cached review JPEG pixels are lossy and resized, and their frame labels are prior producer bindings.",
                   "No trained visual parent, new AV acceptance, or frozen-cohort inclusion is established."],
        "next_minimal_evidence": ["Bind actual F002 native 16-frame source pixels to a fixed ROI with saved per-frame candidate boxes and explicit failure cases.",
                                  "Record target-window MoCap/camera continuity with original source references; keep identity conditional if evidence is insufficient.",
                                  "Perform separate physical AV anchor validation and trained visual-parent analysis when those prerequisites exist."],
        "inputs": [{"role": k, "path": v[0], "bytes": len(source[k]), "sha256": v[1]} for k, v in PINS.items()],
    }
    return report, source


def render_small_previews(root: Path, output: Path, report: dict) -> None:
    # PIL is imported only for these two small existing raster images.
    from PIL import Image, ImageDraw
    with Image.open(root / PINS["first_image"][0]) as src:
        require(src.size == (720, 480), "original context size mismatch")
        canvas = Image.new("RGB", (720, 555), "white")
        canvas.paste(src.convert("RGB"), (0, 75))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), "F002 ROI native geometry; ordinal 0 is CONTEXT, outside F002 window", fill="black")
    draw.text((8, 26), "Saved target ROI=[189,194,240,245], 51x51. Identity/AV still unverified.", fill="black")
    draw.text((8, 44), "Overlay shows coordinate location only; it is not an F002 anchor image.", fill="black")
    for box, color in [([0, 120, 360, 360], "cyan"), ([360, 120, 720, 360], "orange"), ([189, 194, 240, 245], "red")]:
        l, t, r, b = box
        draw.rectangle((l, t + 75, min(719, r - 1), b + 74), outline=color, width=2)
    canvas.save(output / "native_geometry_context.png")
    with Image.open(root / PINS["crop_sheet"][0]) as src:
        require(src.size == (1200, 1580), "crop sheet size mismatch")
        row = src.crop(tuple(report["derived_media"]["crop_row"]["sheet_xyxy_half_open"])).convert("RGB")
    row.save(output / "f002_scale2_derived_preview.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    require(output.is_relative_to((ROOT / "artifacts/interpretability").resolve()), "output outside independent artifacts")
    output.mkdir(parents=True, exist_ok=True)
    require(not (output / "source_mapping.json").exists(), "audit output already exists; retain immutable result")
    report, _ = build_audit()
    render_small_previews(ROOT, output, report)
    for name in ("native_geometry_context.png", "f002_scale2_derived_preview.png"):
        raw = (output / name).read_bytes()
        report["derived_media"][name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    (output / "source_mapping.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"artifact": str(output), "frames": len(report["frames"]), "claims": report["claims"]}))


if __name__ == "__main__":
    main()
