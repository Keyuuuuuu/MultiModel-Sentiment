"""Run the sealed F007 detector mechanism once over the registered F021 frames."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import subprocess
import sys

from .f007_yunet_native_diagnostic import file_sha, pinned_bytes, require, sha
from .windows_memory_job import WindowsMemoryJob

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "artifacts/interpretability/F021_YUNET_NATIVE_DIAGNOSTIC_20261109R1"
SITE = ROOT / ".venv/Lib/site-packages"
PLAN = HERE / "registration_R1.json"
RESULT = HERE / "detector_R1.json"
SHARED = ROOT / "analysis/interpretability/f007_yunet_native_diagnostic.py"
SHARED_SHA = "8fcffde2e313ac1cca22deeff888b40da90f308d62252bb2e7a30fcb05916b73"
F007_ARTIFACT = ROOT / "artifacts/interpretability/F007_YUNET_NATIVE_DIAGNOSTIC_20261109R1"
F007_REG_SHA = "7756a64419db54bd40fdf922bd74166829998eb04c1aab24a6d91f6aae3d21aa"
F007_DETECTOR_SHA = "52643654c3b817e65c8d71011d576f134dfcd4ce78f78ab3b9d850347925b0ec"
CASE = "fold0:train:Ses03F_impro02_F021:sad"
SAMPLE = "Ses03F_impro02_F021"
ORDINALS = [4103, 4108, 4114, 4120, 4125, 4131, 4136, 4142, 4148, 4153, 4159, 4165, 4170, 4176, 4181, 4187]
HANDSHAKE = "registered_F021_same_native_YuNet_once_v1"


def read_registration(expected_sha):
    raw = PLAN.read_bytes()
    require(sha(raw) == expected_sha, "F021 detector preregistration SHA differs")
    plan = json.loads(raw)
    require(plan["schema_version"] == "f021_yunet_native_diagnostic_registration.v1"
            and plan["case_id"] == CASE and plan["sample_id"] == SAMPLE and plan["partition"] == "train"
            and plan["native_dimensions"] == [720, 480] and plan["pane_xyxy"] == [0, 120, 360, 360]
            and plan["track_time_base"] == "1/14985" and len(plan["rows"]) == 16
            and [row["slot"] for row in plan["rows"]] == list(range(16))
            and [row["display_ordinal"] for row in plan["rows"]] == ORDINALS,
            "Registered F021 detector scope differs")
    return plan


def source_metadata(plan):
    pins = plan["inputs"]
    require(set(pins) == {"review_manifest", "review_registration", "roi_review", "native_receipt", "face_model", "prepare_source",
                         "reference_registration", "reference_detector", "reference_audit"},
            "Expected the original F021 and three F007 reference pins")
    baseline_pin = pins["reference_registration"]
    require(ROOT / baseline_pin["path"] == F007_ARTIFACT / "registration_R1.json"
            and baseline_pin["sha256"] == F007_REG_SHA, "Unexpected reference YuNet registration")
    baseline = json.loads(pinned_bytes(baseline_pin))
    audit_pin = pins["reference_audit"]
    require(ROOT / audit_pin["path"] == F007_ARTIFACT / "audit_R1.json", "Unexpected F007 reference audit path")
    audit = json.loads(pinned_bytes(audit_pin))
    require(audit["registration_sha256"] == F007_REG_SHA and audit["detector_sha256"] == F007_DETECTOR_SHA,
            "F007 detector/audit source binding differs")
    require(plan["detector"] == baseline["detector"] and plan["readback"] == baseline["readback"]
            and plan["scope_limits"] == baseline["scope_limits"], "F021/F007 frozen detector policy or limits differ")
    for key in ("face_model", "prepare_source"):
        require(pins[key] == baseline["inputs"][key], "F021/F007 face model or preparation bytes differ")
        pinned_bytes(pins[key])

    prior = ROOT / plan["inputs"]["review_manifest"]["path"]
    review_root = prior.parent
    manifest = json.loads(pinned_bytes(pins["review_manifest"]))["files"]
    native_reg = json.loads(pinned_bytes(pins["review_registration"]))
    native = json.loads(pinned_bytes(pins["native_receipt"]))
    reviewed = json.loads(pinned_bytes(pins["roi_review"]))
    require(native_reg["case_id"] == native["case_id"] == reviewed["case_id"] == CASE
            and native["registration_sha256"] == pins["review_registration"]["sha256"]
            and reviewed["native_receipt_sha256"] == pins["native_receipt"]["sha256"]
            and native_reg["left_pane_xyxy"] == native["left_pane_xyxy"] == plan["pane_xyxy"]
            and native_reg["track_time_base"] == native["track_time_base"] == reviewed["track_time_base"] == plan["track_time_base"]
            and native["source_YUV_all_match_prior_F021_video_receipt"] and native["camera_identity_verified"]
            and not native["source_frames_resized_or_interpolated"] and not reviewed["production_roi_verified"]
            and len(native_reg["frames"]) == len(native["frames"]) == len(reviewed["rows"]) == 16,
            "Pinned F021 original native review inputs differ")
    for pin in (pins["review_registration"], pins["native_receipt"], pins["roi_review"]):
        rel = (ROOT / pin["path"]).relative_to(review_root).as_posix()
        require(all(pin[key] == manifest[rel][key] for key in ("bytes", "sha256")), "F021 review manifest member differs")
    common = ("slot", "display_ordinal", "preview_pts_ticks", "preview_duration_ticks", "time_s")
    for row, reg, frame, review in zip(plan["rows"], native_reg["frames"], native["frames"], reviewed["rows"]):
        require(all(row[k] == reg[k] == frame[k] == review[k] for k in common)
                and row["native_bgr_sha256"] == frame["native_bgr_sha256"] == review["native_bgr_sha256"]
                and reg["native_yuv_sha256"] == frame["native_yuv_sha256"] == review["native_yuv_sha256"],
                "Registered F021 native pixel/clock mapping differs")
        pin = row["image"]
        rel = (ROOT / pin["path"]).relative_to(review_root).as_posix()
        require(rel == review["image"]["path"] == f"native/{frame['image']['path']}"
                and all(pin[k] == frame["image"][k] == review["image"][k] == manifest[rel][k] for k in ("bytes", "sha256")),
                "F021 sealed native PNG path/hash differs")
    return pins


def reference_detector(plan):
    pin = plan["inputs"]["reference_detector"]
    require(ROOT / pin["path"] == F007_ARTIFACT / "detector_R1.json"
            and pin["sha256"] == F007_DETECTOR_SHA, "F007 detector comparison evidence pin differs")
    report = json.loads(pinned_bytes(pin))
    require(report["registration_sha256"] == F007_REG_SHA and report["producer_sha256"] == SHARED_SHA
            and report["summary"]["detector_completed_calls"] == 16, "F007 reference detector run differs")
    return report


def load_shared(expected_sha):
    # Private module instance, used only inside this dedicated process.
    require(file_sha(SHARED) == SHARED_SHA, "Sealed common detector source differs")
    spec = spec_from_file_location("analysis.interpretability._f021_registered_yunet_common", SHARED)
    worker = module_from_spec(spec)
    spec.loader.exec_module(worker)
    require(file_sha(SHARED) == SHARED_SHA, "Common detector source changed during load")
    worker.HERE = HERE
    worker.PLAN_SHA = expected_sha
    worker.source_metadata = source_metadata
    return worker


def decorate(record):
    record.update(schema_version="f021_yunet_native_diagnostic_detector_receipt.v1",
                  producer_sha256=file_sha(Path(__file__)), shared_detector_source_sha256=SHARED_SHA,
                  reference_detector_receipt_sha256=F007_DETECTOR_SHA)
    return record


def child(plan, worker):
    require(sys.stdin.readline().strip() == HANDSHAKE, "Missing admitted F021 detector worker handshake")
    ledger = dict(detector_attempts=0, detector_completed_calls=0, detector_creations=0)
    result = None
    try:
        reference = reference_detector(plan)
        result = worker.run_detector(plan, ledger)
        for key in ("opencv_version", "numpy_version", "opencv_binary_sha256", "cv2_build_info_sha256",
                    "opencv_threads", "opencl", "use_optimized", "available_opencv_dnn_targets"):
            require(result["runtime"][key] == reference["runtime"][key], f"Actual F007/F021 detector runtime differs on {key}")
        require(result["detector"] == reference["detector"], "Actual F007/F021 engine settings differ")
    except Exception as error:
        if result is None:
            result = dict(**worker.base_result(plan), summary=ledger, rows=[])
        result.update(status="detector_worker_failed", error_type=type(error).__name__, error_message=str(error))
        print(json.dumps(decorate(result), allow_nan=False), flush=True)
        return 1
    print(json.dumps(decorate(result), allow_nan=False), flush=True)
    return 0


def seal(result, worker):
    raw = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    require(len(raw) <= worker.MAX_REPORT_BYTES, "F021 detector receipt exceeds byte cap")
    with RESULT.open("xb") as out:
        out.write(raw)
    require(RESULT.read_bytes() == raw, "F021 detector receipt readback differs")
    print(json.dumps(dict(status=result["status"], sha256=sha(raw), summary=result.get("summary"))), flush=True)


def dispatch(plan, worker, expected_sha):
    require(not RESULT.exists(), "Single registered F021 detector attempt already used")
    require(file_sha(ROOT / "analysis/interpretability/windows_memory_job.py") == worker.JOB_HELPER_SHA,
            "Reviewed Windows Job implementation differs")
    base = Path(sys._base_executable)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT), str(SITE))), PYTHONNOUSERSITE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    proc = None
    released = False
    stderr = ""
    try:
        resources = worker.resource_check()
        with WindowsMemoryJob(worker.JOB_COMMIT_BYTES) as job:
            proc = subprocess.Popen([str(base), "-B", "-m", "analysis.interpretability.f021_yunet_native_diagnostic",
                                    "--registration-sha256", expected_sha, "--child"], cwd=ROOT, env=env,
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8")
            job.assign(proc)
            released = True
            stdout, stderr = proc.communicate(HANDSHAKE + "\n", timeout=worker.HARD_SECONDS)
            require(len(stdout) <= worker.MAX_REPORT_BYTES and len(stderr) <= 128 * 1024, "Detector worker report exceeds byte cap")
            result = json.loads(stdout)
            require(result["registration_sha256"] == expected_sha
                    and ((proc.returncode == 0 and len(result["rows"]) == 16) or
                         (proc.returncode != 0 and result["status"] == "detector_worker_failed")),
                    "F021 detector worker receipt differs")
            result.update(windows_job=job.observation(), worker_returncode=proc.returncode, worker_stderr=stderr,
                outer_resource_check=resources, hard_seconds=worker.HARD_SECONDS, cooperative_seconds=worker.COOPERATIVE_SECONDS,
                base_python_sha256=file_sha(base), worker_reaped=True, job_assigned_before_handshake=True)
            seal(result, worker)
            return proc.returncode
    except Exception as error:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        if not RESULT.exists():
            seal(decorate(dict(**worker.base_result(plan), status="detector_dispatch_failed", rows=[],
                summary=dict(detector_attempts=None if released else 0, retries=0),
                error_type=type(error).__name__, error_message=str(error), handshake_released=released,
                worker_stderr=stderr[:4096])), worker)
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration-sha256", required=True)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--metadata", action="store_true")
    actions.add_argument("--child", action="store_true")
    actions.add_argument("--run", action="store_true")
    args = parser.parse_args()
    plan = read_registration(args.registration_sha256)
    if args.metadata:
        source_metadata(plan)
        reference_detector(plan)
        print(json.dumps(dict(status="metadata_verified_no_detection", registered_frames=len(plan["rows"]))))
        return 0
    worker = load_shared(args.registration_sha256)
    if args.child:
        return child(plan, worker)
    return dispatch(plan, worker, args.registration_sha256)


if __name__ == "__main__":
    raise SystemExit(main())
