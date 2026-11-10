"""Single bounded F021 source-audio clock comparison on the registered fixed train crop."""
from fractions import Fraction
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

REGISTRATION = HERE / "audio_clock_registration_R1.json"
REGISTRATION_SHA = "937138c39336f39c34fe45bdea981e11a5e140fd409be532441c733b9c2c6176"
RESULT = HERE / "audio_clock_R1.json"
FAILURE = HERE / "audio_clock_failure_R1.json"
SAMPLE = "Ses03F_impro02_F021"
CASE_ID = "fold0:train:Ses03F_impro02_F021:sad"
RATE = 16000
HARD_SECONDS = 60


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pinned(pin):
    path = ROOT / pin["path"]
    raw = path.read_bytes()
    require(len(raw) == pin["bytes"] and sha(raw) == pin["sha256"], f"Registered input differs: {path.name}")
    return raw


def save_new(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    require(json.loads(path.read_bytes()) == value, f"Result readback differs: {path.name}")


def read_plan():
    require(HERE == ROOT / "artifacts/interpretability/F021_FROZEN_TRAIN_AV_REPLAY_20261109R1", "Unexpected F021 output scope")
    raw = REGISTRATION.read_bytes()
    require(sha(raw) == REGISTRATION_SHA, "F021 preregistration SHA differs")
    plan = json.loads(raw)
    require(plan["sample_id"] == SAMPLE and plan["case_id"] == CASE_ID and plan["partition"] == "train"
            and plan["fixed_target_class"] == "sad" and plan["sample_rate"] == RATE and plan["permitted_attempts"] == 1
            and plan["hard_seconds"] == HARD_SECONDS and plan["crop_half_open_samples"] == [28960, 76960]
            and plan["reference_time_half_open"] == ["684/5", "699/5"], "F021 registered scientific scope differs")
    return plan


def validate_metadata(plan):
    protocol = json.loads(pinned(plan["frozen_local_clock_protocol"]))
    for key in ("threshold", "resample", "absolute_time", "extraction", "decision_rule", "independent_check", "budget", "helper_sources"):
        require(plan[key] == protocol[key], f"Frozen local clock policy differs on {key}")
    for file, digest in plan["helper_sources"].items():
        require(sha((ROOT / file).read_bytes()) == digest, "Registered clock helper differs")
    implementation = plan["reused_comparison_implementation"]
    pinned(implementation)
    spec = spec_from_file_location("frozen_val_clock_helpers_F021", ROOT / implementation["path"])
    helper = module_from_spec(spec)
    spec.loader.exec_module(helper)
    require(sha((ROOT / implementation["path"]).read_bytes()) == implementation["sha256"], "Clock helper changed during import")

    frozen = json.loads(pinned(plan["frozen_queue"]))
    row, = (item for item in frozen["cases"] if item["case_id"] == CASE_ID)
    require(len(frozen["cases"]) == 32 and row["sample_id"] == SAMPLE and row["partition"] == plan["partition"]
            and row["speaker"] == plan["speaker"] and row["fixed_target_class"] == plan["fixed_target_class"]
            and [row["source_crop_first_sample"], row["source_crop_end_sample_exclusive"]] == plan["crop_half_open_samples"]
            and row["sample_rate"] == RATE and row["valid_samples"] == plan["reference_sample_count"]
            and row["source_audio_sha256"] == plan["source_members"]["utterance"]["sha256"]
            and Path(row["source_audio_path"]) == ROOT / plan["source_members"]["utterance"]["path"], "Frozen F021 queue row differs")
    catalogue = json.loads(pinned(plan["accepted_saved_catalogue"]))
    saved, = (item for item in catalogue["rows"] if item["case_id"] == CASE_ID)
    require(saved["status"] == plan["accepted_saved_case_status"] == "complete"
            and saved["execution_state"] == "registered_complete" and saved["partition"] == "train",
            "Accepted saved F021 case differs")
    require(set(plan["annotations"]) == {"EmoEvaluation", "transcriptions"}, "Both original F021 annotation sources required")
    ann = tuple(map(Fraction, plan["original_annotation"]))
    for item in plan["annotations"].values():
        pinned(item)
        require(helper.annotation_for(SAMPLE, item) == ann, "F021 utterance annotation differs")
    times = tuple(ann[0] + Fraction(index, RATE) for index in plan["crop_half_open_samples"])
    require(times == tuple(map(Fraction, plan["reference_time_half_open"])), "Exact F021 source interval differs")

    extract = json.loads(pinned(plan["source_archive_receipt"]))
    members = {item["path"]: item for item in extract["members"]}
    require(extract["status"] == "two_original_members_verified" and len(members) == 2,
            "Sealed F007 original dialogue extraction receipt differs")
    media = ROOT / plan["source_archive_receipt"]["path"]
    for role in ("avi", "dialogue"):
        registered = plan["source_members"][role]
        path = ROOT / registered["path"]
        require(path.parent == media.parent and path.name in members
                and (registered["bytes"], registered["sha256"], registered["archive_member"]) ==
                tuple(members[path.name][key] for key in ("bytes", "sha256", "member")), "Pinned original dialogue source differs")
    return helper


def base_result(plan):
    fields = {key: plan[key] for key in (
        "sample_id", "case_id", "partition", "speaker", "fixed_target_class", "original_annotation",
        "crop_half_open_samples", "reference_time_half_open", "approximate_reference_seconds", "reference_sample_count")}
    return dict(**fields, schema_version=1, work_package=plan["work_package"], registration_sha256=REGISTRATION_SHA,
        producer_sha256=sha(Path(__file__).read_bytes()), frozen_queue_sha256=plan["frozen_queue"]["sha256"],
        frozen_clock_policy_sha256=plan["frozen_local_clock_protocol"]["sha256"],
        source_archive_receipt_sha256=plan["source_archive_receipt"]["sha256"], other_case_rechecks=0, source_archive_rereads=0,
        model_calls=0, video_decodes=0, physical_offset_applied=False, physical_lip_synchrony_verified=False,
        source_video_origin_independently_verified=False, global_AV_alignment_verified=False, ROI_identity_verified=False,
        trained_visual_parent_bound=False)


def measure(plan):
    import numpy as np
    import scipy
    from scipy.signal import resample_poly

    started = time.monotonic()
    require(dict(numpy=np.__version__, scipy=scipy.__version__) == plan["numeric_runtime"], "F021 registered numeric runtime differs")
    helper = validate_metadata(plan)
    first, end = plan["crop_half_open_samples"]
    count = end - first
    budget = helper.extraction_budget(plan, count, started)
    sources = {role: ROOT / item["path"] for role, item in plan["source_members"].items()}
    identities = {role: helper.checked_identity(path, plan["source_members"][role], budget.check) for role, path in sources.items()}
    total_identity_bytes = sum(item["bytes"] for item in identities.values())
    require(total_identity_bytes <= plan["budget"]["maximum_media_bytes_per_case"], "F021 source identity read exceeds cap")
    original, wav_format = helper.read_wave_window(sources["utterance"], first, count, dict(channels=1, rate=RATE), budget)
    require(len(original) == 2 * count, "Exact original F021 PCM crop is incomplete")
    start, finish = map(Fraction, plan["reference_time_half_open"])
    try:
        header = helper.audit_avi_headers(sources["avi"])
        comparison = helper.compare_source_clock(sources["avi"], sources["dialogue"], header, start, finish,
                                                 original, plan["threshold"], budget, np, resample_poly)
        require(comparison["halo_time_half_open"] == plan["registered_halo_time_half_open"], "F021 observed halo differs")
    except (ValueError, OSError) as error:
        comparison = dict(status="source_clock_measurement_failed", error_type=type(error).__name__, error_message=str(error),
                          local_source_audio_clock_agreement=False, selected_channels=None, pairs={})
    for role, path in sources.items():
        require(all(identities[role][key] == value for key, value in helper.stat(path).items()), "Original F021 source changed")
    require(total_identity_bytes + budget.total <= plan["budget"]["maximum_media_bytes_per_case"], "F021 total explicit media bytes exceed cap")
    require("torch" not in sys.modules, "Unexpected model runtime")
    budget.check()
    original_start, original_end = map(Fraction, plan["original_annotation"])
    return dict(**base_result(plan), **comparison, source_identities=identities, original_crop_pcm_sha256=sha(original),
        PCM_utterance_end_minus_annotation_seconds=helper.exact(original_start + Fraction(wav_format["total_frames"], RATE) - original_end),
        exact_identity_hash_bytes=total_identity_bytes, extraction_explicit_read_bytes=budget.total,
        runtime=dict(**plan["numeric_runtime"], elapsed_seconds=time.monotonic()-started), attempts=1)


def write_failure(plan, error_type, error_message):
    result = dict(**base_result(plan), status="source_clock_measurement_failed", error_type=error_type, error_message=error_message,
                  selected_channels=None, pairs={}, local_source_audio_clock_agreement=False, original_crop_pcm_sha256=None, attempts=1)
    save_new(FAILURE, result)
    save_new(RESULT, result)


if __name__ == "__main__":
    plan = read_plan()
    if sys.argv[1:] == ["--metadata"]:
        validate_metadata(plan)
        print(json.dumps(dict(sample_id=SAMPLE, metadata_admission=True, media_payload_reads=0)))
        raise SystemExit(0)
    require(not RESULT.exists() and not FAILURE.exists(), "The single registered F021 attempt has already run")
    if sys.argv[1:] == ["--run"]:
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        try:
            process = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--child"], cwd=ROOT,
                                     env=env, timeout=HARD_SECONDS, check=False)
        except subprocess.TimeoutExpired:
            write_failure(plan, "TimeoutExpired", "The single F021 comparison exceeded its external hard deadline")
            raise SystemExit(1)
        if process.returncode and not RESULT.exists() and not FAILURE.exists():
            write_failure(plan, "SubprocessExit", f"The single F021 comparison exited with code {process.returncode}")
        raise SystemExit(process.returncode)
    if sys.argv[1:] == ["--child"]:
        try:
            result = measure(plan)
        except Exception as error:
            write_failure(plan, type(error).__name__, str(error))
            raise SystemExit(1)
        save_new(RESULT, result)
        print(json.dumps(dict(status=result["status"], result_sha256=sha(RESULT.read_bytes()))), flush=True)
    else:
        raise SystemExit("Choose --metadata or --run")
