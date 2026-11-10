"""Bounded CPU YuNet diagnostic over registered original F007 native PNGs."""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from .endpoint_cohort_cpu_scope import probe
from .windows_memory_job import WindowsMemoryJob

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "artifacts/interpretability/F007_YUNET_NATIVE_DIAGNOSTIC_20261109R1"
SITE = ROOT / ".venv/Lib/site-packages"
PLAN = HERE / "registration_R1.json"
RESULT = HERE / "detector_R1.json"
PLAN_SHA = "7756a64419db54bd40fdf922bd74166829998eb04c1aab24a6d91f6aae3d21aa"
OPENCV_BINARY_SHA = "cb94fb2b0224b1ea1dffef2e69ed56467df2c57f00b8ce88c89ff76a08b39d00"
JOB_HELPER_SHA = "7cc5f042558541a08b7312ada6f068831e0b32681c9a963105cc3f29dd9dd815"
HARD_SECONDS = 30
COOPERATIVE_SECONDS = 20
JOB_COMMIT_BYTES = 512 * 1024**2
MIN_AVAILABLE_BYTES = 512 * 1024**2
MAX_REPORT_BYTES = 1024**2
HANDSHAKE = "F007_registered_native_YuNet_once_v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def path_from(pin):
    path = ROOT / pin["path"]
    require(path.is_file() and path.resolve() == path and path.is_relative_to(ROOT)
            and not path.is_symlink() and not path.is_junction(), "Pinned input path is not a regular project file")
    return path


def pinned_bytes(pin):
    path = path_from(pin)
    before = file_identity(path)
    require(before[2] == pin["bytes"], f"Pinned file size differs: {path.name}")
    raw = path.read_bytes()
    require(len(raw) == pin["bytes"] and sha(raw) == pin["sha256"] and file_identity(path) == before,
            f"Pinned file bytes or identity differ: {path.name}")
    return raw


def read_plan():
    raw = PLAN.read_bytes()
    require(sha(raw) == PLAN_SHA, "F007 YuNet registration SHA differs")
    plan = json.loads(raw)
    detector = plan["detector"]
    require(plan["schema_version"] == "f007_yunet_native_diagnostic_registration.v1"
            and plan["case_id"] == "fold0:train:Ses03F_impro02_F007:hap"
            and plan["sample_id"] == "Ses03F_impro02_F007" and plan["partition"] == "train"
            and plan["native_dimensions"] == [720, 480] and plan["pane_xyxy"] == [0, 120, 360, 360]
            and len(plan["rows"]) == 16 and detector["max_calls"] == 16
            and [row["slot"] for row in plan["rows"]] == list(range(16))
            and len({row["display_ordinal"] for row in plan["rows"]}) == 16,
            "F007 frozen native frame scope differs")
    require((detector["initial_input_size"], detector["input_size"], detector["score_threshold"],
             detector["nms_threshold"], detector["top_k"], detector["backend_id"], detector["target_id"],
             detector["opencv_threads"], detector["opencl"]) == ([320, 320], [360, 240], .9, .3, 5000, 3, 0, 1, False)
            and HARD_SECONDS <= detector["hard_seconds"], "Registered YuNet preprocessing or CPU profile differs")
    return plan


def source_metadata(plan):
    pins = plan["inputs"]
    review_root = path_from(pins["review_manifest"]).parent
    manifest = json.loads(pinned_bytes(pins["review_manifest"]))["files"]
    reg = json.loads(pinned_bytes(pins["review_registration"]))
    roi = json.loads(pinned_bytes(pins["roi_review"]))
    receipt = json.loads(pinned_bytes(pins["native_receipt"]))
    model_raw = pinned_bytes(pins["face_model"])
    require(sha(model_raw) == pins["face_model"]["sha256"], "YuNet ONNX bytes differ")
    pinned_bytes(pins["prepare_source"])
    require(reg["case_id"] == roi["case_id"] == receipt["case_id"] == plan["case_id"]
            and receipt["registration_sha256"] == roi["registration_sha256"] == pins["review_registration"]["sha256"]
            and roi["native_receipt_sha256"] == pins["native_receipt"]["sha256"]
            and reg["camera_pane_xyxy"] == receipt["left_pane_xyxy"] == plan["pane_xyxy"]
            and len(reg["frames"]) == len(roi["rows"]) == len(receipt["frames"]) == len(plan["rows"]),
            "Registered review, receipt and camera-pane identities differ")
    keys = ("slot", "display_ordinal", "preview_pts_ticks", "preview_duration_ticks", "time_s", "native_bgr_sha256")
    for row, a, b, c in zip(plan["rows"], reg["frames"], roi["rows"], receipt["frames"]):
        require(all(row[key] == a[key] == b[key] == c[key] for key in keys), "Pinned native frame mapping differs")
        pin = row["image"]
        path = path_from(pin)
        rel = path.relative_to(review_root).as_posix()
        require(rel == b["image"]["path"] == f"native/{c['image']['path']}"
                and all(pin[key] == b["image"][key] == c["image"][key] == manifest[rel][key]
                        for key in ("bytes", "sha256")), "Sealed native PNG identity differs")
    return pins


def resource_check():
    observed = probe(HERE)
    require(not observed["errors"] and observed["physical_available_bytes"] >= MIN_AVAILABLE_BYTES
            and observed["system_commit_headroom_bytes"] >= MIN_AVAILABLE_BYTES
            and observed["free_output_disk_bytes"] >= MAX_REPORT_BYTES, "Bounded detector CPU resources unavailable")
    return {k: observed[k] for k in ("observed_at", "physical_available_bytes", "system_commit_headroom_bytes",
                                     "physical_API", "commit_API", "free_output_disk_bytes")}


def mapped_detection(row, pane, np):
    raw = np.asarray(row, dtype="<f4").tobytes()
    values = [float(value) if math.isfinite(float(value)) else None for value in row]
    x0, y0 = pane[:2]
    geometry_valid = all(value is not None for value in values) and values[2] > 0 and values[3] > 0
    box, landmarks = None, None
    if geometry_valid:
        x, y, w, h = values[:4]
        box = [x + x0, y + y0, x + x0 + w, y + y0 + h]
        landmarks = [[values[i] + x0, values[i + 1] + y0] for i in range(4, 14, 2)]
    return dict(raw_f32=values, raw_f32_le_hex=raw.hex(), box_xyxy_native=box, landmarks_xy_native=landmarks,
                score=values[14], valid_geometry=geometry_valid)


def run_detector(plan, ledger):
    started = time.monotonic()

    def check_time():
        require(time.monotonic() - started <= COOPERATIVE_SECONDS, "YuNet cooperative deadline exceeded")

    resources_before = resource_check()
    pins = source_metadata(plan)
    import cv2
    import numpy as np

    cv2_binary = SITE / "cv2/cv2.pyd"
    require(cv2.__version__ == "4.11.0" and np.__version__ == "2.2.6"
            and Path(cv2.__file__).resolve().is_relative_to(SITE) and Path(np.__file__).resolve().is_relative_to(SITE)
            and file_sha(cv2_binary) == OPENCV_BINARY_SHA, "Actual pinned OpenCV/NumPy runtime differs")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    require(cv2.getNumThreads() == 1 and not cv2.ocl.useOpenCL()
            and cv2.dnn.DNN_BACKEND_OPENCV == plan["detector"]["backend_id"]
            and cv2.dnn.DNN_TARGET_CPU == plan["detector"]["target_id"], "Actual CPU/OpenCV detector flags differ")
    available_targets = [int(target) for target in cv2.dnn.getAvailableTargets(cv2.dnn.DNN_BACKEND_OPENCV)]
    require(cv2.dnn.DNN_TARGET_CPU in available_targets, "OpenCV CPU DNN target unavailable")
    raw_panes = []
    x0, y0, x1, y1 = plan["pane_xyxy"]
    for row in plan["rows"]:
        check_time()
        raw = pinned_bytes(row["image"])
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        require(image is not None and image.shape == (480, 720, 3) and image.dtype == np.uint8
                and sha(image.tobytes()) == row["native_bgr_sha256"], "PNG does not decode to registered original BGR pixels")
        pane = np.ascontiguousarray(image[y0:y1, x0:x1])
        require(pane.shape == (240, 360, 3), "Native cropped left pane shape differs")
        raw_panes.append((row, pane))

    resources_before_detector = resource_check()
    settings = plan["detector"]
    model_path = path_from(pins["face_model"])
    model_identity = file_identity(model_path)
    detector = cv2.FaceDetectorYN.create(str(model_path), "", tuple(settings["initial_input_size"]),
        settings["score_threshold"], settings["nms_threshold"], settings["top_k"], settings["backend_id"], settings["target_id"])
    ledger["detector_creations"] += 1
    require(detector is not None and file_identity(model_path) == model_identity, "YuNet creation or model identity differs")
    rows = []
    for registered, pane in raw_panes:
        check_time()
        image_sha = registered["image"]["sha256"]
        row = dict(slot=registered["slot"], display_ordinal=registered["display_ordinal"],
            preview_pts_ticks=registered["preview_pts_ticks"], preview_duration_ticks=registered["preview_duration_ticks"],
            time_s=registered["time_s"], source_image_sha256=image_sha, native_bgr_sha256=registered["native_bgr_sha256"],
            detector_input_bgr_sha256=sha(pane.tobytes()), pane_xyxy=plan["pane_xyxy"],
            detection_count=None, engine_return_status=None, selected_index=None, selected_box_xyxy_native=None, detections=[])
        try:
            detector.setInputSize(tuple(settings["input_size"]))
            require(tuple(detector.getInputSize()) == tuple(settings["input_size"]), "YuNet actual left-pane dimensions differ")
            require(ledger["detector_attempts"] < settings["max_calls"], "Detector invocation cap exceeded")
            ledger["detector_attempts"] += 1
            engine_status, found = detector.detect(pane)
            ledger["detector_completed_calls"] += 1
            row["engine_return_status"] = int(engine_status)
            if found is None:
                found = np.empty((0, 15), dtype=np.float32)
            require(found.ndim == 2 and found.shape[1] == 15 and found.dtype == np.float32,
                    "Unexpected raw detector output layout")
            row["detections"] = [mapped_detection(candidate, plan["pane_xyxy"], np) for candidate in found]
            row["detection_count"] = len(row["detections"])
            if row["detection_count"] == 0:
                row["status"] = "no_detection"
            elif row["detection_count"] != 1:
                row["status"] = "multiple_detections"
            else:
                single = row["detections"][0]
                require(single["valid_geometry"], "Only one detector result with invalid geometry")
                row.update(status="single_face", selected_index=0, selected_box_xyxy_native=single["box_xyxy_native"])
        except (cv2.error, ValueError) as error:
            row.update(status="detector_error", error_type=type(error).__name__, error_message=str(error))
        rows.append(row)
    require(file_identity(model_path) == model_identity and file_sha(model_path) == pins["face_model"]["sha256"],
            "Face-model bytes changed during registered diagnostic")
    check_time()
    counts = Counter(row["status"] for row in rows)
    runtime = dict(opencv_version=cv2.__version__, numpy_version=np.__version__,
        opencv_binary_sha256=OPENCV_BINARY_SHA, cv2_build_info_sha256=sha(cv2.getBuildInformation().encode("utf-8")),
        opencv_threads=cv2.getNumThreads(), opencl=bool(cv2.ocl.useOpenCL()), opencl_available=bool(cv2.ocl.haveOpenCL()),
        use_optimized=bool(cv2.useOptimized()), available_opencv_dnn_targets=available_targets,
        python_executable=sys.executable, python_version=sys.version,
        resources_before=resources_before, resources_before_detector=resources_before_detector,
        elapsed_seconds=time.monotonic()-started)
    return dict(**base_result(plan), status="completed_native_YuNet_diagnostic", runtime=runtime,
        detector=dict(**settings, config="", model=pins["face_model"], backend_name="DNN_BACKEND_OPENCV",
            target_name="DNN_TARGET_CPU", actual_input_size=[360, 240], raw_f32_fields=[
                "x", "y", "width", "height", "right_eye_x", "right_eye_y", "left_eye_x", "left_eye_y",
                "nose_x", "nose_y", "right_mouth_x", "right_mouth_y", "left_mouth_x", "left_mouth_y", "score"]),
        summary=dict(denominator=16, status_counts={key: counts[key] for key in
            ("single_face", "no_detection", "multiple_detections", "detector_error")},
            detector_attempts=ledger["detector_attempts"], detector_completed_calls=ledger["detector_completed_calls"],
            detector_creations=ledger["detector_creations"], native_png_frames_read=len(raw_panes),
            per_frame_single_face_geometry_gate_all_passed=counts["single_face"] == 16, retries=0),
        rows=rows)


def base_result(plan):
    return dict(schema_version="f007_yunet_native_diagnostic_detector_receipt.v1",
        work_package=plan["work_package"], registration_sha256=PLAN_SHA, producer_sha256=file_sha(Path(__file__)),
        sample_id=plan["sample_id"], case_id=plan["case_id"], partition=plan["partition"],
        native_dimensions=plan["native_dimensions"], pane_xyxy=plan["pane_xyxy"], inputs=plan["inputs"],
        native_video_decodes=0, **plan["scope_limits"])


def child(plan):
    require(sys.stdin.readline().strip() == HANDSHAKE, "Missing admitted detector worker handshake")
    ledger = dict(detector_attempts=0, detector_completed_calls=0, detector_creations=0)
    try:
        result = run_detector(plan, ledger)
    except Exception as error:
        result = dict(**base_result(plan), status="detector_worker_failed", summary=ledger, rows=[],
                      error_type=type(error).__name__, error_message=str(error))
        print(json.dumps(result, allow_nan=False), flush=True)
        return 1
    print(json.dumps(result, allow_nan=False), flush=True)
    return 0


def seal(result):
    raw = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    require(len(raw) <= MAX_REPORT_BYTES, "Detector output receipt exceeds byte cap")
    with RESULT.open("xb") as file:
        file.write(raw)
    require(RESULT.read_bytes() == raw, "Detector output readback differs")
    print(json.dumps(dict(status=result["status"], sha256=sha(raw), summary=result.get("summary"))), flush=True)


def dispatch(plan):
    require(not RESULT.exists(), "Registered YuNet attempt already executed")
    require(file_sha(ROOT / "analysis/interpretability/windows_memory_job.py") == JOB_HELPER_SHA,
            "Known Windows Job implementation differs")
    base = Path(sys._base_executable)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT), str(SITE))), PYTHONNOUSERSITE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    proc = None
    released = False
    try:
        resources = resource_check()
        with WindowsMemoryJob(JOB_COMMIT_BYTES) as job:
            proc = subprocess.Popen([str(base), "-B", "-m", "analysis.interpretability.f007_yunet_native_diagnostic", "--child"],
                                    cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, encoding="utf-8")
            job.assign(proc)
            released = True
            stdout, stderr = proc.communicate(HANDSHAKE + "\n", timeout=HARD_SECONDS)
            require(len(stdout) <= MAX_REPORT_BYTES and len(stderr) <= 128 * 1024, "Detector worker report exceeds byte cap")
            result = json.loads(stdout)
            require(result["registration_sha256"] == PLAN_SHA and
                    ((proc.returncode == 0 and len(result["rows"]) == 16) or
                     (proc.returncode != 0 and result["status"] == "detector_worker_failed")),
                    "Detector worker receipt differs")
            result.update(windows_job=job.observation(), worker_returncode=proc.returncode, worker_stderr=stderr,
                          outer_resource_check=resources, hard_seconds=HARD_SECONDS,
                          cooperative_seconds=COOPERATIVE_SECONDS, base_python_sha256=file_sha(base),
                          worker_reaped=True, job_assigned_before_handshake=True)
            seal(result)
            return proc.returncode
    except Exception as error:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        if not RESULT.exists():
            seal(dict(**base_result(plan), status="detector_dispatch_failed", rows=[],
                      summary=dict(detector_attempts=None if released else 0, retries=0),
                      error_type=type(error).__name__, error_message=str(error), handshake_released=released))
        return 1


if __name__ == "__main__":
    plan = read_plan()
    if sys.argv[1:] == ["--metadata"]:
        source_metadata(plan)
        print(json.dumps(dict(status="metadata_verified_no_detection", registered_frames=len(plan["rows"]))))
    elif sys.argv[1:] == ["--child"]:
        raise SystemExit(child(plan))
    elif sys.argv[1:] == ["--run"]:
        raise SystemExit(dispatch(plan))
    else:
        raise SystemExit("Choose --metadata or --run")
