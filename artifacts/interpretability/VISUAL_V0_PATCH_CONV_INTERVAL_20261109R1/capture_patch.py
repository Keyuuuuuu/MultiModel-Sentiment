"""Capture three registered CPU patch-projection calls without loading a model."""
import hashlib
import json
import os
from pathlib import Path
import pickletools
import subprocess
import sys
import time
import zipfile
import zlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SITE = ROOT / ".venv/Lib/site-packages"
sys.path.insert(0, str(ROOT))

from analysis.interpretability.endpoint_cohort_cpu_scope import probe
from analysis.interpretability.windows_memory_job import WindowsMemoryJob

PLAN = HERE / "registration_R1.json"
PLAN_SHA = "08da7bf73237636ba1b7cd2147ab3bf0feecc4f3b04866bb842bc9f5dd07409c"
RECEIPT = HERE / "capture_R1.json"
FAILURE = HERE / "capture_failure_R1.json"
WEIGHT = HERE / "patch_weight_R1.bin"
JOB_LIMIT = 1 << 30
JOB_HELPER_PIN = "7cc5f042558541a08b7312ada6f068831e0b32681c9a963105cc3f29dd9dd815"
HANDSHAKE = "registered_patch_conv_once_v1"
TRACE_IDS = ("c00", "c02", "c05")
CONDITION_NAMES = ("original", "target", "joint_control")
OUTPUTS = {trace: HERE / f"{trace}_patch_output_R1.bin" for trace in TRACE_IDS}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def identity(path):
    stat = path.stat()
    return dict(bytes=stat.st_size, device=stat.st_dev, inode=stat.st_ino,
                mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns)


def stable_path(path):
    require(path.is_file() and path.resolve() == path and not path.is_symlink() and not path.is_junction(),
            f"Expected regular pinned file without indirection: {path.name}")
    return path


def pinned_bytes(pin):
    path = stable_path(ROOT / pin["path"])
    before = identity(path)
    require(before["bytes"] == pin["bytes"], f"Registered size differs: {path.name}")
    raw = path.read_bytes()
    require(len(raw) == pin["bytes"] and sha(raw) == pin["sha256"] and identity(path) == before,
            f"Registered bytes or source identity differ: {path.name}")
    return raw


def read_plan():
    require(HERE == ROOT / "artifacts/interpretability/VISUAL_V0_PATCH_CONV_INTERVAL_20261109R1",
            "Unexpected patch-capture output scope")
    raw = PLAN.read_bytes()
    require(sha(raw) == PLAN_SHA, "Patch capture registration SHA differs")
    plan = json.loads(raw)
    require(plan["schema_version"] == 1 and plan["synthetic_untrained"] and plan["permitted_attempts"] == 1
            and plan["maximum_operator_calls"] == 3 and plan["full_model_forward_calls"] == 0
            and plan["backward_calls"] == 0 and not plan["trained_visual_parent_bound"]
            and tuple(item["trace_id"] for item in plan["conditions"]) == TRACE_IDS
            and tuple(item["name"] for item in plan["conditions"]) == CONDITION_NAMES,
            "Registered single-attempt synthetic operator scope differs")
    require(plan["coordinates"] == [[frame, channel, y, x] for frame in (0, 1)
            for y, x in ((1, 1), (7, 7), (11, 12)) for channel in (0, 255, 511, 767)],
            "Registered output coordinate roster differs")
    require(plan["operator"] == dict(name="torch.nn.functional.conv2d", bias=False, dilation=[1, 1], groups=1,
            input_shape=[2, 3, 224, 224], output_shape=[2, 768, 14, 14], padding=[0, 0], stride=[16, 16]),
            "Registered operator geometry differs")
    return plan


def resource_check(plan):
    observed = probe(HERE)
    limits = plan["limits"]
    require(not observed["errors"] and observed["physical_available_bytes"] >= limits["minimum_available_physical_bytes"]
            and observed["system_commit_headroom_bytes"] >= limits["minimum_system_commit_headroom_bytes"],
            "Available physical RAM or system commit falls below registered limits")
    require(observed["free_output_disk_bytes"] >= 8 * 1024**2, "Insufficient bounded capture output capacity")
    return {key: observed[key] for key in ("physical_available_bytes", "system_commit_headroom_bytes",
                                           "free_output_disk_bytes", "observed_at", "physical_API", "commit_API")}


def runtime_pin(pin):
    path = stable_path(Path(pin["path"]))
    before = identity(path)
    require(sha(path.read_bytes()) == pin["sha256"] and identity(path) == before, "Registered Python runtime differs")
    return path


def trace_frames(item):
    trace = json.loads(pinned_bytes(item["trace"]))
    manifest = json.loads(pinned_bytes(item["manifest"]))
    directory = (ROOT / item["trace"]["path"]).parent
    require(trace["trace_id"] == item["trace_id"] and trace["branch"] == "visual"
            and trace["variant"] == "v0" and trace["device"] == "cpu" and trace["precision"] == "fp32"
            and trace["context"]["origin"] == "synthetic_fixture" and trace["context"]["frame_mask"] == [[True, True]]
            and manifest["files"]["trace.json"] == {key: item["trace"][key] for key in ("bytes", "sha256")}
            and (ROOT / item["manifest"]["path"]).parent == directory, "Saved synthetic trace identity differs")
    result = {}
    for label, name, shape, dtype in (("input_frames", "input/frames", [1, 2, 3, 224, 224], "torch.float32"),
                                      ("input_mask", "input/frame_mask", [1, 2], "torch.bool")):
        row, = (row for row in trace["records"] if row["name"] == name)
        pin = item[label]
        digest = {key: pin[key] for key in ("bytes", "sha256")}
        require(row["shape"] == shape and row["dtype"] == dtype
                and digest == {key: row[key] for key in digest} == manifest["files"][row["key"]]
                and ROOT / pin["path"] == directory / row["key"], "Saved frame or mask binding differs")
        result[label] = pinned_bytes(pin)
    require(len(result["input_frames"]) == 1204224 and result["input_mask"] == bytes([1, 1]),
            "Exactly two valid original synthetic frames required")
    return result["input_frames"]


def weights_from_checkpoint(pin, check_time):
    path = stable_path(ROOT / pin["path"])
    before = identity(path)
    require(before["bytes"] == pin["bytes"], "Registered checkpoint size differs")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024**2):
            check_time()
            digest.update(block)
    require(digest.hexdigest() == pin["sha256"] and identity(path) == before, "Registered checkpoint bytes changed")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == 209 and len(set(names)) == len(names), "Registered checkpoint ZIP layout differs")
        meta = archive.getinfo(pin["data_pickle_member"])
        require(meta.file_size == pin["data_pickle_bytes"], "Registered data.pkl size differs")
        pickle_raw = archive.read(meta)
        require(sha(pickle_raw) == pin["data_pickle_sha256"] and archive.read(pin["byteorder_member"]) == b"little",
                "Registered checkpoint storage metadata or byteorder differs")
        operations = [(op.name, arg) for op, arg, _ in pickletools.genops(pickle_raw)]
        key, = (i for i, value in enumerate(operations) if value == ("BINUNICODE", pin["weight_key"]))
        storage = operations[key:key + 36]
        require(storage[7] == ("BINUNICODE", "1") and storage[10] == ("BININT", 589824)
                and storage[13:20] == [("BINPERSID", None), ("BININT1", 0), ("MARK", None), ("BININT2", 768),
                                       ("BININT1", 3), ("BININT1", 16), ("BININT1", 16)]
                and storage[23:27] == [("BININT2", 768), ("BININT2", 256), ("BININT1", 16), ("BININT1", 1)]
                and ("GLOBAL", "torch FloatStorage") in operations[:key] and pin["weight_member"] == "archive/data/1"
                and pin["weight_shape"] == [768, 3, 16, 16], "Pinned patch storage key/shape/stride differs")
        item = archive.getinfo(pin["weight_member"])
        require(item.file_size == item.compress_size == pin["weight_bytes"] == 2359296
                and item.CRC == int(pin["weight_crc32"], 16) and item.compress_type == zipfile.ZIP_STORED,
                "Unexpected patch storage byte count, CRC or compression")
        raw = archive.read(item)
        require(len(raw) == item.file_size and zlib.crc32(raw) == item.CRC, "Patch storage CRC differs after read")
    require(identity(path) == before, "Checkpoint changed during patch extraction")
    return raw, before


def write_binary(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
    require(path.read_bytes() == raw, f"Binary output readback differs: {path.name}")


def save_json(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    require(json.loads(path.read_bytes()) == data, "Capture receipt readback differs")


def capture(plan, ledger):
    started = time.monotonic()

    def check_time():
        require(time.monotonic() - started <= plan["limits"]["maximum_worker_seconds"], "Cooperative capture deadline exceeded")

    require(sys.byteorder == "little" and Path(sys.executable) == runtime_pin(plan["runtime"]["python_base_executable"]),
            "Exact registered base interpreter or native byte order differs")
    snapshots = [resource_check(plan)]
    pinned_bytes(plan["origin_manifest"])
    pinned_bytes(plan["pipeline_receipt"])
    input_bytes = [trace_frames(item) for item in plan["conditions"]]
    patch_bytes, source_identity = weights_from_checkpoint(plan["checkpoint"], check_time)
    snapshots.append(resource_check(plan))
    check_time()

    import numpy as np
    import torch
    from torch.nn import functional as F

    registered_runtime = plan["runtime"]
    require(torch.__version__ == registered_runtime["torch_version"] and torch.version.cuda is None
            and np.__version__ == registered_runtime["numpy_version"]
            and Path(torch.__file__).resolve().is_relative_to(SITE) and Path(np.__file__).resolve().is_relative_to(SITE),
            "Actual CPU Torch or NumPy runtime differs")
    torch.set_num_threads(registered_runtime["torch_threads"])
    torch.set_num_interop_threads(registered_runtime["torch_interop_threads"])
    torch.backends.mkldnn.enabled = registered_runtime["mkldnn_enabled"]
    torch.set_float32_matmul_precision("highest")
    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1
            and torch.backends.mkldnn.enabled is False and torch.get_default_dtype() == torch.float32
            and torch.get_float32_matmul_precision() == "highest" and not torch.is_autocast_enabled("cpu"),
            "Actual patch CPU backend or FP32/thread settings differ")
    weights = torch.frombuffer(bytearray(patch_bytes), dtype=torch.float32).reshape(plan["checkpoint"]["weight_shape"])
    require(torch.isfinite(weights).all().item(), "Nonfinite registered patch weights")
    out_payloads = {}
    rows = []
    op = plan["operator"]
    with torch.inference_mode():
        for item, frame_bytes in zip(plan["conditions"], input_bytes):
            check_time()
            snapshots.append(resource_check(plan))
            frames = torch.frombuffer(bytearray(frame_bytes), dtype=torch.float32).reshape(op["input_shape"])
            require(torch.isfinite(frames).all().item(), "Nonfinite registered patch inputs")
            ledger["operator_attempts"] += 1
            result = F.conv2d(frames, weights, bias=None, stride=op["stride"], padding=op["padding"],
                              dilation=op["dilation"], groups=op["groups"])
            ledger["completed_operator_calls"] += 1
            require(list(result.shape) == op["output_shape"] and result.dtype == torch.float32
                    and result.device.type == "cpu" and not result.requires_grad and torch.isfinite(result).all().item(),
                    "Actual patch result shape/type/finite check differs")
            out_array = np.ascontiguousarray(result.numpy(), dtype="<f4")
            out_raw = out_array.tobytes()
            out_words = out_array.view("<u4")
            require(len(out_raw) == 1204224, "Unexpected raw patch output size")
            trace_id = item["trace_id"]
            out_payloads[trace_id] = out_raw
            rows.append(dict(name=item["name"], trace_id=trace_id, input_frames_sha256=item["input_frames"]["sha256"],
                input_mask_sha256=item["input_mask"]["sha256"], input_frame_shape=op["input_shape"],
                trace_sha256=item["trace"]["sha256"], trace_manifest_sha256=item["manifest"]["sha256"],
                output_path=OUTPUTS[trace_id].name, output_bytes=len(out_raw), output_shape=op["output_shape"], output_sha256=sha(out_raw),
                observations=[dict(coordinate=point, observed_word_hex=f"0x{int(out_words[tuple(point)]):08x}") for point in plan["coordinates"]]))
    require(ledger["operator_attempts"] == ledger["completed_operator_calls"] == plan["maximum_operator_calls"] == 3,
            "Registered operator call budget differs")
    require(identity(ROOT / plan["checkpoint"]["path"]) == source_identity, "Checkpoint changed after operator calls")
    check_time()
    write_binary(WEIGHT, patch_bytes)
    for trace, payload in out_payloads.items():
        write_binary(OUTPUTS[trace], payload)
    check_time()
    runtime = dict(torch_version=torch.__version__, numpy_version=np.__version__, cpu_only=True,
        python_version=sys.version, python_executable=str(Path(sys.executable)),
        torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads(),
        mkldnn_enabled=bool(torch.backends.mkldnn.enabled), float32_matmul_precision=torch.get_float32_matmul_precision(),
        cpu_autocast_enabled=False, inference_mode=True, torch_build_config=torch.__config__.show())
    return dict(schema_version=1, status="captured_three_registered_CPU_patch_operator_calls",
        work_package=plan["work_package"], registration_sha256=PLAN_SHA, producer_sha256=sha(Path(__file__).read_bytes()),
        runtime=runtime, resource_checks=snapshots, elapsed_seconds=time.monotonic()-started, operator=op,
        conditions=rows, coordinates=plan["coordinates"], observed_word_hex_format="0x-prefixed numerical binary32 bits",
        raw_tensor_encoding="C-order little-endian IEEE binary32", checkpoint_sha256=plan["checkpoint"]["sha256"],
        checkpoint_source_identity=source_identity, checkpoint_data_pickle_sha256=plan["checkpoint"]["data_pickle_sha256"],
        weight=dict(path=WEIGHT.name, bytes=len(patch_bytes), sha256=sha(patch_bytes), shape=plan["checkpoint"]["weight_shape"],
                    archive_member=plan["checkpoint"]["weight_member"], crc32=plan["checkpoint"]["weight_crc32"]),
        operator_calls=ledger["completed_operator_calls"], operator_attempts=ledger["operator_attempts"],
        full_model_forward_calls=0, backward_calls=0, torch_checkpoint_load_calls=0, synthetic_untrained=True,
        trained_visual_parent_bound=False, historical_backbone_equivalence_verified=False, full_model_error_bounded=False)


def child(plan):
    require(sys.stdin.readline().strip() == HANDSHAKE, "Missing private patch worker start handshake")
    ledger = dict(operator_attempts=0, completed_operator_calls=0)
    try:
        result = capture(plan, ledger)
    except Exception as error:
        print(json.dumps(dict(status="capture_failed", error_type=type(error).__name__, error_message=str(error), **ledger)),
              flush=True)
        return 1
    print(json.dumps(result, allow_nan=False), flush=True)
    return 0


def dispatch(plan):
    require(not any(path.exists() for path in (RECEIPT, FAILURE, WEIGHT, *OUTPUTS.values())), "Registered single patch attempt is already used")
    require(Path(sys.executable) == runtime_pin(plan["runtime"]["python_executable"]), "Use the pinned project Python launcher")
    base_python = runtime_pin(plan["runtime"]["python_base_executable"])
    require(sha((ROOT / "analysis/interpretability/windows_memory_job.py").read_bytes()) == JOB_HELPER_PIN,
            "Reviewed Windows memory job source differs")
    observation = resource_check(plan)
    hard = plan["limits"]["hard_seconds"]
    env = dict(os.environ, PYTHONPATH=str(SITE), PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    proc = None
    released = False
    job_observation = None
    try:
        with WindowsMemoryJob(JOB_LIMIT) as job:
            proc = subprocess.Popen([str(base_python), "-B", str(Path(__file__).resolve()), "--child"], cwd=ROOT, env=env,
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8")
            job.assign(proc)
            released = True
            stdout, stderr = proc.communicate(HANDSHAKE + "\n", timeout=hard)
            job_observation = job.observation()
            require(len(stdout) <= 128 * 1024 and len(stderr) <= 128 * 1024, "Worker report exceeds bounded size")
            report = json.loads(stdout)
            if proc.returncode:
                require(report["status"] == "capture_failed", "Patch worker failed without a structured receipt")
                report.update(registration_sha256=PLAN_SHA, windows_job=job_observation, parent_resource_check=observation,
                              worker_returncode=proc.returncode, worker_stderr=stderr, full_model_forward_calls=0, backward_calls=0)
                save_json(FAILURE, report)
                return 1
            require(report["operator_calls"] == 3 and report["registration_sha256"] == PLAN_SHA
                    and report["full_model_forward_calls"] == report["backward_calls"] == 0,
                    "Worker result differs from registered call cap")
            report.update(windows_job=job_observation, parent_resource_check=observation, worker_returncode=proc.returncode,
                          worker_stderr=stderr, hard_deadline_seconds=hard, process_commit_limit_bytes=JOB_LIMIT,
                          job_assigned_before_handshake=True, worker_reaped=True)
            save_json(RECEIPT, report)
            print(json.dumps(dict(capture=RECEIPT.name, sha256=sha(RECEIPT.read_bytes()), operator_calls=3)), flush=True)
            return 0
    except Exception as error:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        if not FAILURE.exists() and not RECEIPT.exists():
            save_json(FAILURE, dict(schema_version=1, status="capture_failed", registration_sha256=PLAN_SHA,
                error_type=type(error).__name__, error_message=str(error), worker_started=proc is not None,
                handshake_released=released, operator_attempts=None if released else 0,
                full_model_forward_calls=0, backward_calls=0, windows_job=job_observation,
                parent_resource_check=observation, process_commit_limit_bytes=JOB_LIMIT))
        print(json.dumps(dict(status="capture_failed", failure=FAILURE.name, error=str(error))), flush=True)
        return 1


if __name__ == "__main__":
    plan = read_plan()
    if sys.argv[1:] == ["--child"]:
        raise SystemExit(child(plan))
    if sys.argv[1:] == ["--run"]:
        raise SystemExit(dispatch(plan))
    raise SystemExit("Choose --run")
