"""Bind an accepted audio case to a rational original-video reference clock.

Only bounded metadata and a 48 KiB audited clock are read. No media decoder,
NumPy, model, checkpoint or case-array reader is imported. Offset zero remains
an explicit hypothesis; reference pictures never become a visual-model trace.
"""
import argparse
import gzip
import hashlib
import io
import json
from fractions import Fraction
from pathlib import Path, PurePosixPath

from scripts.iemocap_frame_selector import read_timeline, select_center_window

ROOT = Path(__file__).resolve().parents[2]
POLICY = ROOT / "configs/interpretability_f002_media_time_reference_v1.json"
POLICY_PIN = "ecf5859250c2de585c7fb44208b5338701a328475dc6f33410e0504bce1c0a7b"
CASE = ROOT / "artifacts/interpretability/REAL_ENDPOINT_CONTROLS_001_20261105/execution_R1/case"
CASE_PIN = "3f7c26b79b647cb8746f39b3ced49178d3989be356c55c1742b0e1751c1de0e0"
CASE_JSON = {"case_manifest.json": "manifest.json", "case_report.json": "report.json",
             "prepared_parent_input_binding.json": "prepared_parent_input_binding.json"}
CONDITIONS = ["original", "identity", "target_zero", "low_zero", "random_zero"]


def _require(value, message):
    if not value:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, "Duplicate JSON field")
            result[key] = value
        return result
    result = json.loads(raw, object_pairs_hook=pairs)
    _canonical(result)
    return result


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _read(path, maximum=4 * 1024 * 1024):
    path = Path(path)
    _require(path.is_file() and not path.is_symlink(), "Regular nonsymlink metadata required")
    before = path.stat()
    _require(before.st_size <= maximum, "Metadata byte bound exceeded")
    raw = path.read_bytes()
    after = path.stat()
    _require((before.st_size, before.st_mtime_ns, before.st_ino) ==
             (after.st_size, after.st_mtime_ns, after.st_ino) and len(raw) == before.st_size,
             "Metadata changed during read")
    return raw


def _rational(value):
    _require(isinstance(value, str) and 0 < len(value) <= 80, "Explicit rational string required")
    try:
        result = Fraction(value)
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError("Invalid rational time") from error
    return result


def _integer(value, message):
    _require(type(value) is int, message)
    return value


def derive_rational_timeline(window, extraction_frames, *, sample_rate,
                             first_source_sample, last_source_sample_exclusive):
    """Pure time arithmetic. Input metadata/source authenticity is not inferred."""
    _integer(sample_rate, "Integer sample rate required")
    _integer(first_source_sample, "Integer source sample bound required")
    _integer(last_source_sample_exclusive, "Integer source sample bound required")
    _require(sample_rate > 0 and 0 <= first_source_sample < last_source_sample_exclusive,
             "Positive half-open source crop required")
    valid = last_source_sample_exclusive - first_source_sample
    duration = Fraction(valid, sample_rate)
    start = _rational(window["video_start_s"])
    _require(start >= 0 and _rational(window["audio_start_s"]) == Fraction(first_source_sample, sample_rate)
             and _rational(window["duration_s"]) == duration, "Audio and video crop durations/bounds differ")
    hypothesis = _rational(window["explicit_video_offset_hypothesis_s"])
    _require(window.get("diagnostic_only") is True and window.get("AV_alignment_verified") is False
             and window.get("training_ready") is False, "Diagnostic time map must not claim alignment")
    frames = window["source_images"]
    _require(isinstance(frames, list) and 2 <= len(frames) <= 256, "Finite selected frame anchors required")
    by_ordinal = {}
    for frame in extraction_frames:
        ordinal = _integer(frame.get("ordinal"), "Integer extracted image ordinal required")
        _require(ordinal not in by_ordinal, "Duplicate extracted ordinal")
        by_ordinal[ordinal] = frame
    anchors = []; last_time = None; last_ordinal = -1
    for frame in frames:
        ordinal = _integer(frame.get("ordinal"), "Integer selected image ordinal required")
        source_time = _rational(frame["source_time"])
        requested = _rational(frame["requested_time"])
        _require(ordinal > last_ordinal and (last_time is None or source_time > last_time)
                 and start <= source_time < start + duration and start <= requested < start + duration,
                 "Nonmonotonic, duplicate or out-of-crop frame anchor")
        extracted = by_ordinal.get(ordinal, {})
        pts = _integer(extracted.get("source_pts"), "Original decoder PTS evidence required")
        coded = _integer(extracted.get("coded_VOP_clock"), "Coded presentation clock required")
        _require(coded == frame.get("source_coded_clock") and _hex(extracted.get("pixel_YUV_sha256")),
                 "Selected source clock/pixel evidence differs")
        relative = source_time - start
        sample_position = relative * sample_rate
        anchors.append(dict(decoded_ordinal=ordinal, original_decoder_pts=pts, coded_VOP_clock=coded,
            source_time_s=str(source_time), requested_source_time_s=str(requested),
            clip_time_s=str(relative), exact_audio_sample_position=str(sample_position),
            lower_audio_sample=sample_position.numerator // sample_position.denominator,
            pixel_YUV_sha256=extracted["pixel_YUV_sha256"]))
        last_ordinal, last_time = ordinal, source_time
    return dict(sample_rate=sample_rate, first_source_sample=first_source_sample,
        last_source_sample_exclusive=last_source_sample_exclusive, valid_samples=valid,
        clip_duration_s=str(duration), video_start_s=str(start), video_end_s=str(start + duration),
        annotation_video_start_s=str(start - Fraction(first_source_sample, sample_rate) - hypothesis),
        video_offset_hypothesis_s=str(hypothesis), anchors=anchors,
        source_clock="audited_coded_VOP_display_order_on_container_CFR_grid_relative_origin",
        original_decoder_pts_retained_but_not_used_as_display_clock=True,
        AV_alignment_verified=False, video_origin_verified=False,
        input_or_execution_source_authenticated_by_pure_time_function=False)


def rational_audio_to_video_time(timeline, sample_index):
    """Map a clip-relative sample boundary, including its exclusive endpoint."""
    _integer(sample_index, "Integer clip-relative sample index required")
    _require(0 <= sample_index <= timeline["valid_samples"], "Sample boundary outside valid crop")
    return str(_rational(timeline["video_start_s"]) + Fraction(sample_index, timeline["sample_rate"]))


def map_audio_window(timeline, start_sample, end_sample_exclusive):
    _integer(start_sample, "Integer half-open window bounds required")
    _integer(end_sample_exclusive, "Integer half-open window bounds required")
    _require(0 <= start_sample < end_sample_exclusive <= timeline["valid_samples"], "Window exceeds valid crop")
    rate = timeline["sample_rate"]
    return dict(start_sample=start_sample, end_sample_exclusive=end_sample_exclusive,
        clip_start_s=str(Fraction(start_sample, rate)), clip_end_s=str(Fraction(end_sample_exclusive, rate)),
        source_utterance_start_sample=timeline["first_source_sample"] + start_sample,
        source_utterance_end_sample_exclusive=timeline["first_source_sample"] + end_sample_exclusive,
        video_start_s=rational_audio_to_video_time(timeline, start_sample),
        video_end_s=rational_audio_to_video_time(timeline, end_sample_exclusive),
        video_time_scope="reference_under_unverified_offset_hypothesis_not_AV_alignment")


def _one(rows, key, value):
    result = [row for row in rows if row.get(key) == value]
    _require(len(result) == 1, "Exactly one bound source row required: " + key)
    return result[0]


def _derive(sources):
    policy = _json(sources["policy.json"])
    _require(_sha(sources["policy.json"]) == POLICY_PIN, "Frozen media-reference policy differs")
    evidence = policy["source_evidence"]
    _require(set(sources) == {"policy.json", "binding_source.py", *evidence, *CASE_JSON}, "Closed source snapshot inventory required")
    _require(sources["binding_source.py"] == _read(__file__), "Media binding source differs from this reader")
    for name, item in evidence.items():
        _require(len(sources[name]) == item["bytes"] and _sha(sources[name]) == item["sha256"], "Pinned source evidence differs: " + name)
    _require(_read(ROOT / "scripts/iemocap_frame_selector.py") == sources["frame_selector.py"], "Audited selector source differs")
    manifest = _json(sources["case_manifest.json"])
    _require(_sha(sources["case_manifest.json"]) == policy["accepted_audio_case_manifest_sha256"] == CASE_PIN,
             "Accepted audio case manifest pin differs")
    for name, relative in CASE_JSON.items():
        if name != "case_manifest.json":
            item = manifest["files"][relative]
            _require(item["bytes"] == len(sources[name]) and item["sha256"] == _sha(sources[name]), "Audio case metadata differs")
    report = _json(sources["case_report.json"])
    binding = _json(sources["prepared_parent_input_binding.json"])
    receipt = _json(sources["accepted_independent_readback.json"])
    sid = policy["sample_id"]
    _require(report.get("sample_id") == binding["prepared_metadata"]["sample_id"] == sid
        and report.get("case_id") == policy["accepted_audio_case_id"]
        and report.get("partition") == "train" and report.get("fold") == 0
        and report.get("classes") == policy["classes"] and report.get("fixed_target_index") == 2
        and report.get("fixed_target_class") == "neu" and report.get("condition_order") == CONDITIONS
        and report.get("actual_model_forwards") == 5 and report.get("actual_input_backward_calls") == 0
        and report.get("actual_trained_parent_bound") is True and report.get("all_five_endpoints_captured") is True
        and report.get("model_type") == "AudioBranch" and report.get("eligible_as_paired_AV_parent") is False,
        "Prior accepted audio-only case identity/scope differs")
    _require(receipt.get("case_manifest_sha256") == CASE_PIN
        and receipt.get("status") == "independent_raw_array_endpoint_readback_passed"
        and receipt.get("five_inputs_exactly_expected_zero_windows") is True
        and receipt.get("identity_all_saved_tensors_exact") is True
        and receipt.get("each_condition_own_sequence_and_three_modules_verified") is True,
        "Previously accepted independent audio readback receipt differs")
    for key in ("source_audio_sha256", "normalized_input_sha256"):
        _require(report.get(key) == policy[key], "Audio source/input pin differs")
    metadata = binding["prepared_metadata"]
    _require(all(metadata.get(k) == policy[k] for k in ("first_source_sample", "last_source_sample_exclusive"))
        and metadata.get("source_rate") == policy["sample_rate"] and metadata.get("crop_duration_s") == policy["duration_s"]
        and binding["identities"]["source_audio_sha256"] == policy["source_audio_sha256"], "Prepared audio crop differs")
    selected = _one(_json(sources["sample_plan.json"])["samples"], "sample_id", sid)
    candidates = [row for row in _json(sources["probe_results.json"]) if row.get("sample_id") == sid and row.get("input_scale") == 2]
    _require(len(candidates) == 1, "Exactly one fixed scale2 diagnostic ROI required")
    roi = candidates[0]
    camera = _one(_json(sources["camera_binding_inventory.json"])["samples"], "sample_id", sid)
    video_rows = [_json(line) for line in sources["per_AVI.jsonl"].splitlines() if line]
    video = _one(video_rows, "member", selected["video_member"])
    _require(video["source_sha256"] == policy["source_video_sha256"] and video.get("AV_origin_verified") is False,
             "Audited video source/origin scope differs")
    compressed = sources["Ses03F_impro01_timeline.json.gz"]
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
        decoded = stream.read(policy["maximum_timeline_uncompressed_bytes"] + 1)
    _require(len(decoded) <= policy["maximum_timeline_uncompressed_bytes"], "Audited clock expansion bound exceeded")
    clock = read_timeline(compressed, expected_sha256=video["timeline_sha256"],
        expected_source_sha256=video["source_sha256"], expected_member=video["member"])
    expected_window = select_center_window(clock, annotation_start=policy["annotation_video_start_s"],
        annotation_duration=policy["duration_s"], audio_duration=policy["duration_s"], max_seconds=3,
        count=policy["frame_count"], video_offset_hypothesis=policy["video_offset_hypothesis_s"])
    _require(_canonical(selected["window"]) == _canonical(expected_window)
        and _canonical(roi["source_window"]) == _canonical(expected_window), "Original rational frame selection differs")
    extracted = _one(_json(sources["source_frame_extraction.json"]), "dialog", selected["dialog_id"])
    _require(extracted["source_sha256"] == policy["source_video_sha256"], "Decoded-image source pin differs")
    by_ordinal = {row["ordinal"]: row for row in extracted["frames"]}
    for row in expected_window["source_images"]:
        frame, proof = clock["frames"][row["ordinal"]], by_ordinal[row["ordinal"]]
        _require(proof["source_pts"] == frame["decoder_original_pts"] and proof["coded_VOP_clock"] == frame["coded_VOP_clock"],
                 "Original decoder PTS/coded-clock extraction evidence differs")
    timeline = derive_rational_timeline(expected_window, extracted["frames"], sample_rate=policy["sample_rate"],
        first_source_sample=policy["first_source_sample"], last_source_sample_exclusive=policy["last_source_sample_exclusive"])
    _require(roi.get("clip_crop_box_xyxy") == policy["diagnostic_ROI_box_xyxy"] and camera.get("camera") == selected.get("camera") == "left"
        and roi.get("all_16_frames_single_face") is True and camera.get("camera_identity_mapping_verified") is True
        and camera.get("target_speaker_ROI_verified") is False and roi.get("target_ROI_verified") is False,
        "Diagnostic camera/ROI evidence differs")
    inventory = _json(sources["source_cache_manifest.json"])["files"]
    media = {}
    for kind, member, expected_pin in (("audio", selected["audio_member"], policy["source_audio_sha256"]),
            ("video", selected["video_member"], policy["source_video_sha256"])):
        item = inventory[member]
        _require(item["sha256"] == expected_pin and PurePosixPath(item["path"]).name == item["path"], "Source inventory member differs")
        media[kind] = dict(source_member=member, source_filename=item["path"], source_bytes=item["bytes"],
            source_sha256=item["sha256"], evidence="previous_pinned_source_inventory_not_current_media_rehash")
    windows = {name: map_audio_window(timeline, 0, timeline["valid_samples"]) for name in CONDITIONS[:2]}
    for role in ("target", "low", "random"):
        point = receipt["selected_windows"][role]
        windows[role + "_zero"] = map_audio_window(timeline, point["start_sample"], point["end_sample_exclusive"])
    return dict(schema_version=1, work_package="F002-MEDIA-TIME-REFERENCE-001", policy_sha256=POLICY_PIN,
        sample_id=sid, partition="train", fold=0, fixed_target_index=2, fixed_target_class="neu",
        accepted_audio_case_manifest_sha256=CASE_PIN, prior_audio_case_metadata_and_receipt_binding_verified=True,
        prior_audio_readback_receipt_sha256=_sha(sources["accepted_independent_readback.json"]),
        audio_parent_run_id=report["parent_run_id"], audio_case_backend_profile=report["execution_backend_profile"],
        audio_case_effects=report["effects"], negative_audio_case_effects_preserved=True,
        timeline=timeline, condition_windows=windows, media=media,
        roi=dict(camera="left", camera_identity_mapping_previously_verified=True, diagnostic_input_scale=2,
            box_xyxy=policy["diagnostic_ROI_box_xyxy"], box_coordinates="original_720x480_source_pixels_half_open",
            source_geometry=policy["source_geometry"], all_selected_frames_single_face_previously_reported=True,
            target_speaker_ROI_verified=False, current_face_detector_run=False),
        audio_dialog_correspondence=roi["audio_dialog_correspondence"],
        alignment_status="offset_zero_hypothesis_only_audio_dialog_correspondence_is_not_video_sync",
        interpretation="original_video_reference_for_audio_only_model_not_a_visual_model_explanation",
        actual_model_execution_reverified=False, actual_model_or_media_or_array_read=False,
        AV_alignment_verified=False, video_origin_verified=False, target_speaker_ROI_verified=False,
        visual_trained_parent_bound=False, eligible_as_paired_AV_parent=False,
        training_ready=False, validation_execution_authorized=False, binding_source_sha256=_sha(sources["binding_source.py"]))


def build_f002_media_time_snapshot(directory, *, case_directory=CASE, expected_case_manifest_sha256):
    """Create a closed metadata-only reference package; never touch media bytes."""
    _require(expected_case_manifest_sha256 == CASE_PIN, "Only the prior accepted F002 case is registered")
    policy_raw = _read(POLICY)
    _require(_sha(policy_raw) == POLICY_PIN, "Frozen policy bytes differ")
    policy = _json(policy_raw)
    sources = {"policy.json": policy_raw, "binding_source.py": _read(__file__)}
    for name, item in policy["source_evidence"].items():
        path = ROOT / item["path"]
        _require(path.resolve().is_relative_to(ROOT.resolve()), "Source evidence path escaped project")
        sources[name] = _read(path, policy["maximum_metadata_file_bytes"])
    for name, relative in CASE_JSON.items():
        sources[name] = _read(Path(case_directory) / relative)
    report = _derive(sources)
    _require(sum(map(len, sources.values())) <= policy["maximum_snapshot_bytes"], "Finite metadata snapshot byte bound exceeded")
    directory = Path(directory)
    _require(not directory.exists(), "New unique snapshot directory required")
    directory.mkdir(parents=True)
    source_dir = directory / "sources"; source_dir.mkdir()
    for name, raw in sources.items():
        with (source_dir / name).open("xb") as stream:
            stream.write(raw)
    with (directory / "report.json").open("xb") as stream:
        stream.write(_canonical(report) + b"\n")
    files = {path.relative_to(directory).as_posix(): dict(bytes=path.stat().st_size, sha256=_sha(_read(path)))
             for path in sorted(directory.rglob("*")) if path.is_file()}
    with (directory / "manifest.json").open("xb") as stream:
        stream.write(_canonical(dict(schema_version=1, files=files)) + b"\n")
    return dict(directory=str(directory.resolve()), manifest_sha256=_sha(_read(directory / "manifest.json")), report=report)


def _read_closed_snapshot(directory, *, expected_manifest_sha256):
    directory = Path(directory)
    raw = _read(directory / "manifest.json")
    _require(_hex(expected_manifest_sha256) and _sha(raw) == expected_manifest_sha256, "External snapshot manifest pin differs")
    manifest = _json(raw); files = manifest["files"]
    _require(manifest.get("schema_version") == 1 and isinstance(files, dict) and 1 <= len(files) <= 24,
             "Finite closed snapshot inventory required")
    contents = {}
    for name, item in files.items():
        relative = PurePosixPath(name)
        _require(isinstance(name, str) and name and "\\" not in name and ":" not in name
            and not relative.is_absolute() and ".." not in relative.parts and name != "manifest.json", "Closed snapshot path required")
        path = directory / name
        _require(path.resolve().is_relative_to(directory.resolve()), "Snapshot path escape refused")
        raw = _read(path)
        _require(type(item.get("bytes")) is int and len(raw) == item["bytes"] and _sha(raw) == item["sha256"], "Snapshot file bytes differ")
        contents[name] = raw
    actual = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}
    _require(actual == {"manifest.json", *files}, "Extra or missing snapshot file refused")
    _require(sum(map(len, contents.values())) <= 12 * 1024 * 1024, "Snapshot aggregate byte bound exceeded")
    return contents


def verify_f002_media_time_snapshot(directory, *, expected_manifest_sha256):
    contents = _read_closed_snapshot(directory, expected_manifest_sha256=expected_manifest_sha256)
    _require("report.json" in contents and all(name == "report.json" or name.startswith("sources/") for name in contents),
             "Closed report/source layout required")
    sources = {name.removeprefix("sources/"): raw for name, raw in contents.items() if name.startswith("sources/")}
    expected = _derive(sources)
    _require(_canonical(_json(contents["report.json"])) == _canonical(expected), "Saved rational map or claims differ from source recomputation")
    return dict(report=expected, manifest_sha256=expected_manifest_sha256,
                current_media_bytes_read_or_hashed=False, actual_model_or_array_execution=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--case-directory", default=str(CASE))
    parser.add_argument("--expected-case-manifest-sha256", required=True)
    args = parser.parse_args(argv)
    result = build_f002_media_time_snapshot(args.output_directory, case_directory=args.case_directory,
        expected_case_manifest_sha256=args.expected_case_manifest_sha256)
    print(json.dumps(dict(directory=result["directory"], manifest_sha256=result["manifest_sha256"],
        AV_alignment_verified=False, model_or_media_reads=False)))


if __name__ == "__main__":
    main()
