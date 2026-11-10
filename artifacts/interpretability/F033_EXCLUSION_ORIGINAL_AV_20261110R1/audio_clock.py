"""Run the single frozen F033 local PCM source-clock comparison."""

import argparse
from fractions import Fraction
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import wave


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
REGISTRATION = HERE / "audio_clock_registration_R1.json"
REGISTRATION_SHA = "1570452a0d4ab86872190fe2df4312c538814b05f2d1f9f9e2d482cdfd876404"
RECEIPT_SHA = "f5650513a2dab6a484b68bc2ac6369aad4724958cc22b079253712e5937951d6"
RESULT = HERE / "audio_clock_R1.json"
SAMPLE = "Ses04M_script01_1_F033"
CASE = f"fold0:train:{SAMPLE}:neu"
RATE = 16000
HARD_SECONDS = 60


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pinned(path, digest, expected_bytes=None):
    target = path.resolve(strict=True)
    size = target.stat().st_size
    require(target.is_relative_to(ROOT) and target.is_file() and not path.is_symlink()
            and 0 < size <= 1024**2 and (expected_bytes is None or expected_bytes == size),
            f"Metadata path or size out of scope: {path.name}")
    raw = target.read_bytes()
    require(len(raw) == size and sha(raw) == digest, f"Metadata pin differs: {path.name}")
    return raw


def read_pin(item):
    return pinned(ROOT / item["path"], item["sha256"], item["bytes"])


def load_helper(item, name):
    path = ROOT / item["path"]
    read_pin(item)
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    read_pin(item)
    return module


def exact(value):
    return f"{value.numerator}/{value.denominator}"


def read_plan():
    plan = json.loads(pinned(REGISTRATION, REGISTRATION_SHA))
    require(plan["case_id"] == CASE and plan["sample_id"] == SAMPLE and plan["partition"] == "train"
            and plan["eligibility"] == "excluded_quality_gate" and plan["fixed_target_class"] == "neu"
            and plan["sample_rate"] == RATE and plan["maximum_attempts"] == 1 and plan["hard_seconds"] == HARD_SECONDS
            and plan["crop_half_open_samples"] == [0, 35546], "Unexpected F033 clock registration")
    return plan


def metadata(plan):
    protocol = json.loads(read_pin(plan["comparison_protocol"]))
    filter_protocol = json.loads(read_pin(plan["filter_protocol"]))
    require(plan["threshold"] == protocol["threshold"] == filter_protocol["threshold"],
            "Existing fixed source-clock thresholds differ")
    require(protocol["helper_sources"] == filter_protocol["helper_sources"], "Existing helper pins disagree")
    for name, digest in {**protocol["helper_sources"], **filter_protocol["scipy_implementation_sources"]}.items():
        pinned(ROOT / name, digest)
    helper = load_helper(plan["comparison_implementation"], "f033_source_clock_comparison")
    support_helper = load_helper(plan["filter_support_implementation"], "f033_source_clock_filter_support")

    queue = json.loads(read_pin(plan["frozen_queue"]))["cases"]
    require(len(queue) == 32, "Original frozen queue length differs")
    row, = (entry for entry in queue if entry["case_id"] == CASE)
    source = plan["source_members"]["utterance"]
    require(all(row[key] == plan[key] for key in ("case_id", "sample_id", "partition", "speaker", "fixed_target_class", "sample_rate"))
            and row["valid_samples"] == plan["reference_sample_count"]
            and row["source_audio_sha256"] == source["sha256"]
            and Path(row["source_audio_path"]) == ROOT / source["path"]
            and [row["source_crop_first_sample"], row["source_crop_end_sample_exclusive"]] == plan["crop_half_open_samples"],
            "Frozen F033 utterance or crop differs")

    old = plan["exclusion_manifest"]
    manifest = json.loads(read_pin(old))["files"]
    old_dir = (ROOT / old["path"]).parent
    binding_name = plan["exclusion_binding_member"]
    binding_pin = manifest[binding_name]
    binding = json.loads(pinned(old_dir / binding_name, binding_pin["sha256"], binding_pin["bytes"]))
    excluded, = (entry for entry in binding["rows"] if entry["case_id"] == CASE)
    audio = excluded["audio"]
    require(excluded["status"] == plan["eligibility"] and excluded["controls_executed"] is False
            and excluded["failure_reasons"] == ["agreement", "stability"] and excluded["proof"]["source_wav"] == source
            and [audio["source_first_sample"], audio["source_last_sample_exclusive"]] == plan["crop_half_open_samples"]
            and audio["sample_count"] == plan["reference_sample_count"] and audio["pcm_sha256"] == plan["reference_pcm_sha256"]
            and audio["prepared_pcm_fp32_sha256"] == row["prepared_raw_PCM_array_sha256"]
            and manifest[audio["href"]] == {key: audio[key] for key in ("bytes", "sha256")},
            "Sealed F033 exclusion or exact original WAV binding differs")

    annotations = tuple(map(Fraction, plan["original_annotation"]))
    require(set(plan["annotations"]) == {"EmoEvaluation", "transcriptions"}, "Two original annotation sources required")
    for item in plan["annotations"].values():
        read_pin(item)
        require(helper.annotation_for(SAMPLE, item) == annotations, "F033 original annotations differ")
    start, end = tuple(annotations[0] + Fraction(sample, RATE) for sample in plan["crop_half_open_samples"])
    halo = (Fraction(math.floor(2 * start) - 1, 2), Fraction(math.ceil(2 * end) + 1, 2))
    require([exact(start), exact(end)] == plan["reference_time_half_open"]
            and [exact(value) for value in halo] == plan["halo_time_half_open"], "Exact frozen crop or halo differs")

    receipt = json.loads(pinned(HERE / plan["source_archive_receipt"], RECEIPT_SHA))
    require(receipt["status"] == "two_original_members_verified" and receipt["case_id"] == CASE
            and receipt["inventory_sha256"] == plan["source_archive_inventory_sha256"]
            and receipt["whole_archive_hash_rerun"] is False and receipt["network_accesses"] == 0,
            "Sealed local media extraction receipt differs")
    expected = {plan["source_members"][role]["member"] for role in ("avi", "dialogue")}
    require(set(receipt["members"]) == expected, "Unexpected dialogue extraction members")
    for role in ("avi", "dialogue"):
        item = plan["source_members"][role]
        member = receipt["members"][item["member"]]
        require(Path(item["path"]).name == member["path"] and (ROOT / item["path"]).parent == HERE / "source_media"
                and all(item[key] == member[key] for key in ("member", "bytes", "sha256")), "Original dialogue source differs")
    return helper, support_helper, protocol, filter_protocol, excluded["failure_reasons"]


def base_result(plan):
    fields = {key: plan[key] for key in ("sample_id", "case_id", "partition", "speaker", "fixed_target_class", "eligibility",
            "original_annotation", "crop_half_open_samples", "reference_time_half_open", "approximate_reference_seconds",
            "reference_sample_count", "work_package")}
    return dict(**fields, schema_version=1, registration_sha256=REGISTRATION_SHA,
                producer_sha256=sha(Path(__file__).read_bytes()), source_archive_receipt_sha256=RECEIPT_SHA,
                model_calls=0, validation_tensor_reads=0, video_decodes=0, source_archive_rereads=0,
                physical_offset_applied=False, physical_lip_synchrony_verified=False, trained_visual_parent_bound=False,
                ROI_identity_verified=False, source_video_origin_independently_verified=False, global_AV_alignment_verified=False,
                controls_executed=False, attempts=1)


def measure(plan):
    import numpy as np
    import scipy
    from scipy.signal import firwin, resample_poly

    started = time.monotonic()
    require({"numpy": np.__version__, "scipy": scipy.__version__} == plan["numeric_runtime"]
            and Path(scipy.__file__).resolve() == ROOT / ".venv/Lib/site-packages/scipy/__init__.py"
            and firwin.__module__ == "scipy.signal._fir_filter_design" and resample_poly.__module__ == "scipy.signal._signaltools",
            "Registered SciPy/NumPy environment differs")
    helper, support_helper, protocol, filter_protocol, reasons = metadata(plan)
    first, finish = plan["crop_half_open_samples"]
    count = finish - first
    budget = helper.extraction_budget(protocol, count, started)
    sources = {role: ROOT / item["path"] for role, item in plan["source_members"].items()}
    identities = {role: helper.checked_identity(path, plan["source_members"][role], budget.check)
                  for role, path in sources.items()}
    total_identity = sum(item["bytes"] for item in identities.values())
    limit = protocol["budget"]["maximum_media_bytes_per_case"]
    require(total_identity + protocol["budget"]["maximum_extraction_read_bytes_per_case"] <= limit,
            "Combined media identity and extraction cap differs")
    pcm, wav_format = helper.read_wave_window(sources["utterance"], first, count, {"channels": 1, "rate": RATE}, budget)
    require(len(pcm) == 2 * count and sha(pcm) == plan["reference_pcm_sha256"], "Exact original crop PCM differs")
    start, end = map(Fraction, plan["reference_time_half_open"])
    halo_start, halo_end = map(Fraction, plan["halo_time_half_open"])
    header = helper.audit_avi_headers(sources["avi"])
    with wave.open(str(sources["dialogue"]), "rb") as stream:
        require((stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) == (2, 2, RATE),
                "Original dialogue PCM header differs")
        dialogue_frames = stream.getnframes()
    require(halo_end <= min(Fraction(header["streams"][1]["length"], 22050), Fraction(dialogue_frames, RATE)),
            "Registered halo exceeds the actual source support")
    center = round(start * RATE) - int(halo_start * RATE)
    filter_plan = {"threshold": plan["threshold"], "filter_support_rule": filter_protocol["filter_support_rule"]}
    support = support_helper.support(filter_plan, center, count, halo_start, halo_end, np, firwin)
    comparison = helper.compare_source_clock(sources["avi"], sources["dialogue"], header, start, end,
                                             pcm, plan["threshold"], budget, np, resample_poly)
    require(comparison["halo_time_half_open"] == plan["halo_time_half_open"], "Measured halo differs from registration")
    require(all(all(identities[role][key] == value for key, value in helper.stat(path).items())
                for role, path in sources.items()) and total_identity + budget.total <= limit,
            "Original source changed or total media-read cap exceeded")
    require("torch" not in sys.modules, "Unexpected model runtime")
    budget.check()
    annotation_start, annotation_end = map(Fraction, plan["original_annotation"])
    return dict(**base_result(plan), **comparison, source_identities=identities, original_crop_pcm_sha256=sha(pcm),
                frozen_exclusion_reasons=reasons, filter_search_support=support, comparison_thresholds=plan["threshold"],
                PCM_utterance_end_minus_annotation_seconds=exact(annotation_start + Fraction(wav_format["total_frames"], RATE) - annotation_end),
                exact_identity_hash_bytes=total_identity, extraction_explicit_read_bytes=budget.total,
                runtime=dict(**plan["numeric_runtime"], elapsed_seconds=time.monotonic() - started))


def save(result):
    with RESULT.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    raw = RESULT.read_bytes()
    require(json.loads(raw) == result, "F033 result byte readback differs")
    print(json.dumps({"status": result["status"], "result_sha256": sha(raw)}), flush=True)


def save_failure(plan, error_type, reason):
    save(dict(**base_result(plan), status="source_clock_measurement_failed", error_type=error_type, error_message=reason,
              selected_channels=None, pairs={}, local_source_audio_clock_agreement=False, original_crop_pcm_sha256=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("metadata", "run", "worker"))
    mode = parser.parse_args().mode
    plan = read_plan()
    if mode == "metadata":
        metadata(plan)
        print(json.dumps({"case_id": CASE, "metadata_admission": True, "media_payload_reads": 0}))
        return 0
    require(not RESULT.exists(), "The one registered F033 measurement already has a result")
    if mode == "worker":
        require(os.environ.get("F033_AUDIO_CLOCK_WORKER") == REGISTRATION_SHA, "Missing parent-enforced worker deadline")
        try:
            save(measure(plan))
        except Exception as error:
            if not RESULT.exists():
                save_failure(plan, type(error).__name__, str(error))
            raise
        return 0
    env = dict(os.environ, F033_AUDIO_CLOCK_WORKER=REGISTRATION_SHA,
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    try:
        process = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "worker"], cwd=ROOT, env=env,
                                 timeout=HARD_SECONDS, check=False)
    except subprocess.TimeoutExpired:
        if not RESULT.exists():
            save_failure(plan, "TimeoutExpired", "F033 comparison reached its external hard deadline")
        return 1
    if process.returncode and not RESULT.exists():
        save_failure(plan, "SubprocessExit", f"F033 comparison process exited {process.returncode}")
    return process.returncode


if __name__ == "__main__":
    raise SystemExit(main())
