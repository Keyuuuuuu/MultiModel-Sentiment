"""Independent stdlib-only Windows admission and bounded Python phaseA runner.

Resource admission is not proof that a 3-second model call will fit. This module
does not import Torch, construct a model or alter the old full-case RAM policy.
The externally frozen request and producer own all scientific source bindings.
"""
from datetime import datetime, timezone
import ctypes
from ctypes import wintypes
import hashlib
import importlib.machinery
import json
import math
import os
from pathlib import Path, PurePosixPath
import secrets
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SCOPE_SOURCE = "analysis/interpretability/endpoint_cohort_cpu_scope.py"
JOB_SOURCE = "analysis/interpretability/windows_memory_job.py"
LOCK_PATH = ROOT / "artifacts/interpretability/ENDPOINT_COHORT_CPU_SCOPE_001_20261105/active_worker.lock"
HANDSHAKE_ID = "endpoint_cohort_cpu_scope_v1"
PHASE_ID = "phaseA_reference_gradient"
MAX_SOURCE_BYTES = 1024 * 1024
MAX_LOG_BYTES = 16 * 1024 * 1024
SITE_PACKAGES = ROOT / ".venv/Lib/site-packages"
WORKER_ENV = dict(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
    PYTHONUTF8="1", PYTHONNOUSERSITE="1")


def _now(): return datetime.now(timezone.utc)
def _canonical(value): return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
def _sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _hex(value): return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
def _positive(value): return type(value) is int and value > 0
def _write(path, value):
    with Path(path).open("xb") as stream: stream.write(_canonical(value) + b"\n")


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [(n, ctypes.c_ulonglong) for n in
        ("total_phys", "avail_phys", "total_page", "avail_page", "total_virtual", "avail_virtual", "avail_extended")]


class _PerformanceInfo(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in
        ("CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable", "SystemCache",
         "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize")] + [(n, wintypes.DWORD) for n in
        ("HandleCount", "ProcessCount", "ThreadCount")]


def _physical():
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MemoryStatus)]
    api.GlobalMemoryStatusEx.restype = wintypes.BOOL
    value = _MemoryStatus(); value.length = ctypes.sizeof(value)
    if not api.GlobalMemoryStatusEx(ctypes.byref(value)): raise ctypes.WinError(ctypes.get_last_error())
    return dict(physical_available_bytes=int(value.avail_phys), physical_total_bytes=int(value.total_phys))


def _commit():
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.K32GetPerformanceInfo.argtypes = [ctypes.POINTER(_PerformanceInfo), wintypes.DWORD]
    api.K32GetPerformanceInfo.restype = wintypes.BOOL
    value = _PerformanceInfo(); value.cb = ctypes.sizeof(value)
    if not api.K32GetPerformanceInfo(ctypes.byref(value), ctypes.sizeof(value)): raise ctypes.WinError(ctypes.get_last_error())
    page = int(value.PageSize)
    if page <= 0 or value.CommitLimit < value.CommitTotal: raise ValueError("Invalid system commit page counters")
    return dict(system_commit_page_size=page, system_commit_total_pages=int(value.CommitTotal),
        system_commit_limit_pages=int(value.CommitLimit), system_commit_total_bytes=int(value.CommitTotal) * page,
        system_commit_limit_bytes=int(value.CommitLimit) * page,
        system_commit_headroom_bytes=int(value.CommitLimit - value.CommitTotal) * page)


def probe(output_directory):
    """Separate physical, global system commit and output-disk observations."""
    started = time.monotonic()
    result = dict(schema_version=1, observed_at=_now().isoformat(), platform=os.name,
        physical_available_bytes=None, physical_total_bytes=None, system_commit_page_size=None,
        system_commit_total_pages=None, system_commit_limit_pages=None, system_commit_total_bytes=None,
        system_commit_limit_bytes=None, system_commit_headroom_bytes=None, free_output_disk_bytes=None,
        physical_API="GlobalMemoryStatusEx", commit_API="K32GetPerformanceInfo",
        physical_measurement_kind="available_physical_RAM_bytes",
        commit_measurement_kind="global_system_CommitLimit_minus_CommitTotal_pages_times_PageSize",
        unknown_is_not_zero=True, errors={})
    for kind, observer in (("physical", _physical), ("commit", _commit)):
        try:
            if os.name != "nt": raise RuntimeError("Windows stdlib observation required")
            result.update(observer())
        except (OSError, ValueError, RuntimeError, AttributeError) as error:
            result["errors"][kind] = type(error).__name__ + ": " + str(error)
    try: result["free_output_disk_bytes"] = int(shutil.disk_usage(output_directory).free)
    except OSError as error: result["errors"]["disk"] = type(error).__name__ + ": " + str(error)
    result["observation_elapsed_seconds"] = time.monotonic() - started
    return result


def _policy(value):
    if not isinstance(value, dict): raise ValueError("Explicit phaseA resource policy required")
    _canonical(value)
    integer_keys = ("minimum_available_physical_bytes", "minimum_process_commit_bytes", "maximum_process_commit_bytes",
        "physical_reserve_bytes", "system_commit_reserve_bytes", "minimum_free_output_disk_bytes",
        "emergency_available_physical_bytes", "emergency_system_commit_headroom_bytes")
    if (value.get("schema_version") != 1 or not isinstance(value.get("policy_id"), str) or not value["policy_id"]
            or any(not _positive(value.get(k)) for k in integer_keys)
            or value["minimum_process_commit_bytes"] != value["maximum_process_commit_bytes"]
            or value["maximum_process_commit_bytes"] > 2684354560
            or value.get("maximum_active_processes") != 1 or type(value.get("maximum_active_processes")) is not int
            or value.get("kill_on_close") is not True
            or type(value.get("maximum_model_forwards")) is not int or value["maximum_model_forwards"] != 2
            or type(value.get("maximum_input_backward_calls")) is not int or value["maximum_input_backward_calls"] != 1):
        raise ValueError("Fixed finite phaseA cap, one worker, kill-on-close and 2-forward/1-backward policy required")
    for key in ("maximum_worker_seconds", "cooperative_worker_seconds"):
        if type(value.get(key)) not in (int, float) or not math.isfinite(value[key]) or not 0 < value[key] <= 150:
            raise ValueError("Finite phaseA deadline at most150 seconds required")
    if value["cooperative_worker_seconds"] >= value["maximum_worker_seconds"]:
        raise ValueError("A positive hard-deadline cleanup margin is required")
    return value


def decide(snapshot, policy):
    """Pure numerical resource decision; no clock read, file read or launch."""
    policy = _policy(policy)
    cap = policy["maximum_process_commit_bytes"]
    reasons = []
    required_physical = max(policy["minimum_available_physical_bytes"], cap + policy["physical_reserve_bytes"])
    required_commit = cap + policy["system_commit_reserve_bytes"]
    if not isinstance(snapshot, dict): snapshot = {}
    for field, limit in (("physical_available_bytes", required_physical), ("system_commit_headroom_bytes", required_commit),
            ("free_output_disk_bytes", policy["minimum_free_output_disk_bytes"])):
        observed = snapshot.get(field)
        if not _positive(observed): reasons.append(field + "_unknown_or_invalid")
        elif observed < limit: reasons.append(field + "_below_required")
    if (snapshot.get("schema_version") != 1 or snapshot.get("platform") != "nt"
            or snapshot.get("physical_API") != "GlobalMemoryStatusEx" or snapshot.get("commit_API") != "K32GetPerformanceInfo"):
        reasons.append("observation_API_or_platform_contract_differs")
    page, total, limit = (snapshot.get(k) for k in ("system_commit_page_size", "system_commit_total_pages", "system_commit_limit_pages"))
    if (not _positive(page) or type(total) is not int or total < 0 or not _positive(limit) or total > limit
            or snapshot.get("system_commit_total_bytes") != total * page
            or snapshot.get("system_commit_limit_bytes") != limit * page
            or snapshot.get("system_commit_headroom_bytes") != (limit - total) * page):
        reasons.append("system_commit_page_to_byte_identity_invalid")
    return dict(schema_version=1, admitted=not reasons, status="resource_admitted_for_finite_unverified_phaseA" if not reasons else "deferred_resources",
        reasons=reasons, process_commit_limit_bytes=cap, required_physical_available_bytes=required_physical,
        required_system_commit_headroom_bytes=required_commit, policy_sha256=hashlib.sha256(_canonical(policy)).hexdigest(),
        three_second_model_resource_acceptance=False, scientific_parent_or_execution_authorization=False,
        old_fullcase_RAM_policy_changed=False, immediate_fresh_probe_required_by_runner=True)


def _relative(path):
    if not isinstance(path, str) or "\\" in path: raise ValueError("Workspace-relative forward-slash source path required")
    pure = PurePosixPath(path)
    if pure.is_absolute() or ".." in pure.parts: raise ValueError("Unsafe source path")
    result = ROOT / path
    if not result.is_file() or result.is_symlink() or not result.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Regular workspace source file required")
    if any(p.is_symlink() for p in result.parents if p == ROOT or ROOT in p.parents): raise ValueError("Linked source parent refused")
    return result


def _request(path, expected):
    path = Path(path)
    if (not _hex(expected) or path.is_symlink() or not path.is_file() or path.stat().st_size > 256 * 1024 or _sha(path) != expected):
        raise ValueError("Externally pinned bounded request required")
    value = json.loads(path.read_text("utf-8")); _canonical(value)
    if value.get("schema_version") != 1 or value.get("phase_id") != PHASE_ID: raise ValueError("Explicit phaseA request required")
    _policy(value.get("resource_policy"))
    entry = _relative(value.get("producer_entrypoint"))
    if (entry.suffix != ".py" or not (entry.is_relative_to(ROOT / "analysis/interpretability")
            or entry.is_relative_to(ROOT / "artifacts/interpretability"))):
        raise ValueError("Only a frozen independent-analysis Python producer may run")
    python = Path(value.get("python_executable", ""))
    base = Path(getattr(sys, "_base_executable", sys.executable))
    if (not python.is_file() or python.is_symlink() or not os.path.samefile(python, base)
            or not _hex(value.get("python_executable_sha256")) or _sha(python) != value["python_executable_sha256"]):
        raise ValueError("Exact current base-Python executable identity required; redirectors/arbitrary commands refused")
    sources = value.get("source_sha256")
    if not isinstance(sources, dict) or not 3 <= len(sources) <= 128 or not {SCOPE_SOURCE, JOB_SOURCE, value["producer_entrypoint"]} <= set(sources):
        raise ValueError("Producer and supervision dependencies must be explicitly frozen")
    for relative, expected_sha in sources.items():
        source = _relative(relative)
        if not _hex(expected_sha) or source.stat().st_size > MAX_SOURCE_BYTES or _sha(source) != expected_sha:
            raise ValueError("Frozen small source bytes differ: " + relative)
    return value, entry, python


def _import_contract(paths):
    """Resolve top-level Torch spec without importing its package or loaders."""
    expected = SITE_PACKAGES / "torch/__init__.py"
    spec = importlib.machinery.PathFinder.find_spec("torch", [str(p) for p in paths])
    if (spec is None or not isinstance(spec.origin, str) or Path(spec.origin).resolve() != expected.resolve()
            or not expected.is_file() or expected.is_symlink()):
        raise ValueError("Controlled import paths must resolve Torch to this project's exact venv")
    if "torch" in sys.modules or "transformers" in sys.modules:
        raise ValueError("Torch spec inspection must not import heavy packages")
    return dict(torch_spec_origin=str(expected), package_import_performed=False)


def validate_worker_handshake(request_path):
    """Call before Torch import; verify exact parent/PID/nonce/request and source."""
    if "torch" in sys.modules or "transformers" in sys.modules:
        raise ValueError("Handshake must precede Torch/Transformers imports")
    expected = os.environ.get("ENDPOINT_COHORT_CPU_REQUEST_SHA256")
    request, entry, python = _request(request_path, expected)
    import_contract = _import_contract(sys.path)
    if (Path(os.environ.get("ENDPOINT_COHORT_CPU_REQUEST_PATH", "")).resolve() != Path(request_path).resolve()
            or Path(sys.argv[0]).resolve() != entry.resolve()
            or not os.path.samefile(Path(getattr(sys, "_base_executable", sys.executable)), python)
            or sys.argv[1:] != ["--worker", str(request_path)]):
        raise ValueError("Live worker Python/entry/request identity differs")
    raw = sys.stdin.buffer.readline(16385)
    if not raw.endswith(b"\n") or len(raw) > 16384: raise ValueError("One bounded complete handshake line required")
    handshake = json.loads(raw)
    keys = {"schema_version", "handshake_id", "request_sha256", "worker_pid", "supervisor_pid", "nonce",
        "producer_source_sha256", "process_commit_limit_bytes", "maximum_worker_seconds"}
    if (set(handshake) != keys or handshake["schema_version"] != 1 or handshake["handshake_id"] != HANDSHAKE_ID
            or handshake["request_sha256"] != expected or type(handshake["worker_pid"]) is not int
            or handshake["worker_pid"] != os.getpid() or type(handshake["supervisor_pid"]) is not int
            or handshake["supervisor_pid"] != os.getppid() or handshake["nonce"] != os.environ.get("ENDPOINT_COHORT_CPU_SCOPE_NONCE")
            or not _hex(handshake["nonce"])
            or handshake["producer_source_sha256"] != request["source_sha256"][request["producer_entrypoint"]]
            or handshake["process_commit_limit_bytes"] != request["resource_policy"]["maximum_process_commit_bytes"]
            or handshake["maximum_worker_seconds"] != request["resource_policy"]["maximum_worker_seconds"]):
        raise ValueError("Exact import-before-work phaseA handshake differs")
    return dict(request=request, handshake=handshake, import_contract=import_contract)


def run_bounded_python_phase(request_path, directory, *, expected_request_sha256):
    """Run only the pinned base-Python producer, under an exact-PID Windows Job."""
    if "torch" in sys.modules or "transformers" in sys.modules:
        raise ValueError("The supervising process must remain free of Torch/Transformers")
    from .windows_memory_job import WindowsMemoryJob, observe_owned_process_memory
    if os.name != "nt": raise RuntimeError("Windows bounded phaseA runner required")
    request_path = Path(request_path).resolve(); request, entry, python = _request(request_path, expected_request_sha256)
    controlled_paths = [ROOT, ROOT / "src", SITE_PACKAGES]
    import_contract = _import_contract(controlled_paths)
    directory = Path(directory)
    if not directory.resolve().is_relative_to(ROOT / "artifacts/interpretability"):
        raise ValueError("Supervision output must stay inside independent research artifacts")
    if directory.exists(): raise FileExistsError("Immutable supervision output required")
    directory.mkdir(parents=True)
    policy = request["resource_policy"]; nonce = secrets.token_hex(32)
    claim = dict(schema_version=1, supervisor_pid=os.getpid(), request_sha256=expected_request_sha256, nonce=nonce)
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with LOCK_PATH.open("xb") as stream: stream.write(_canonical(claim) + b"\n")
    except FileExistsError:
        receipt = dict(status="deferred_active_scope_lock", worker_spawned=False, worker_reaped=True, actual_model_calls=0)
        _write(directory / "process_receipt.json", receipt); return receipt
    child = None; job = None; memory = []; reason = None; final_job = None; started = time.monotonic()
    try:
        _write(directory / "supervisor_claim.json", dict(schema_version=1, phase_id=PHASE_ID,
            request_sha256=expected_request_sha256, scope_source_sha256=_sha(__file__),
            producer_entrypoint=request["producer_entrypoint"], python_executable=str(python),
            python_executable_sha256=request["python_executable_sha256"],
            command=[str(python), "-S", "-u", str(entry), "--worker", str(request_path)],
            observed_at=_now().isoformat(), supervisor_pid=os.getpid(),
            controlled_PYTHONPATH=[str(p) for p in controlled_paths], import_contract=import_contract,
            forced_worker_environment=WORKER_ENV,
            heavy_imports_performed_by_supervisor=False, model_execution_authentication=False))
        snapshot = probe(directory); admission = decide(snapshot, policy)
        _write(directory / "admission.json", dict(snapshot=snapshot, decision=admission, request_sha256=expected_request_sha256))
        if not admission["admitted"]:
            receipt = dict(status="deferred_resources", worker_spawned=False, worker_reaped=True, actual_model_calls=0, decision=admission)
            _write(directory / "process_receipt.json", receipt); return receipt
        age = (_now() - datetime.fromisoformat(snapshot["observed_at"])).total_seconds()
        if not 0 <= age <= 5: raise ValueError("Immediate fresh resource observation required")
        env = dict(os.environ, ENDPOINT_COHORT_CPU_SCOPE_NONCE=nonce,
            ENDPOINT_COHORT_CPU_REQUEST_PATH=str(request_path), ENDPOINT_COHORT_CPU_REQUEST_SHA256=expected_request_sha256)
        env["PYTHONPATH"] = os.pathsep.join(str(p) for p in controlled_paths)
        env.update(WORKER_ENV)
        for key in ("PYTHONHOME", "PYTHONINSPECT", "PYTHONSTARTUP"):
            env.pop(key, None)
        command = [str(python), "-S", "-u", str(entry), "--worker", str(request_path)]
        with (directory / "stdout.log").open("xb") as stdout, (directory / "stderr.log").open("xb") as stderr:
            job = WindowsMemoryJob(admission["process_commit_limit_bytes"]); job.__enter__()
            child = subprocess.Popen(command, cwd=str(ROOT), env=env, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            job.assign(child)
            handshake = dict(schema_version=1, handshake_id=HANDSHAKE_ID, request_sha256=expected_request_sha256,
                worker_pid=child.pid, supervisor_pid=os.getpid(), nonce=nonce,
                producer_source_sha256=request["source_sha256"][request["producer_entrypoint"]],
                process_commit_limit_bytes=admission["process_commit_limit_bytes"], maximum_worker_seconds=policy["maximum_worker_seconds"])
            _write(directory / "OS_job_assigned_before_handshake.json", dict(handshake=handshake, job=job.observation()))
            child.stdin.write(_canonical(handshake) + b"\n"); child.stdin.flush(); child.stdin.close()
            while child.poll() is None:
                memory.append(observe_owned_process_memory(child)); current = probe(directory)
                sample = dict(elapsed_seconds=time.monotonic() - started, resources=current, process=memory[-1])
                with (directory / "resource_observations.jsonl").open("ab") as stream: stream.write(_canonical(sample) + b"\n")
                for key, floor in (("physical_available_bytes", policy["emergency_available_physical_bytes"]),
                        ("system_commit_headroom_bytes", policy["emergency_system_commit_headroom_bytes"])):
                    if not _positive(current.get(key)): reason = "resource_observation_unavailable:" + key
                    elif current[key] < floor: reason = "emergency_resource_floor:" + key
                if time.monotonic() - started >= policy["maximum_worker_seconds"]: reason = "hard_deadline"
                if (directory / "stdout.log").stat().st_size > MAX_LOG_BYTES or (directory / "stderr.log").stat().st_size > MAX_LOG_BYTES:
                    reason = "bounded_log_limit"
                try: _request(request_path, expected_request_sha256)
                except (OSError, ValueError) as error: reason = "source_or_request_drift:" + str(error)
                if reason:
                    final_job = job.observation(); job.close(); break
                time.sleep(.1)
            child.wait(timeout=5)
            memory.append(observe_owned_process_memory(child))
            if final_job is None: final_job = job.observation()
        _request(request_path, expected_request_sha256)
        receipt = dict(schema_version=1, status="completed" if child.returncode == 0 and reason is None else "terminated" if reason else "failed",
            request_sha256=expected_request_sha256, worker_pid=child.pid, supervisor_pid=os.getpid(), exit_code=child.returncode,
            worker_spawned=True, worker_reaped=child.poll() is not None, termination_reason=reason,
            elapsed_seconds=time.monotonic() - started, job=final_job, memory_observations=memory,
            stdout_sha256=_sha(directory / "stdout.log"), stderr_sha256=_sha(directory / "stderr.log"),
            subprocess_success_is_not_scientific_success=True, three_second_resource_acceptance_by_runner=False,
            model_calls_authenticated_by_runner=False, no_GPU_remote_training_download_or_paid_action_by_runner=True)
        _write(directory / "process_receipt.json", receipt)
        return receipt
    except BaseException as error:
        if job is not None:
            try:
                if job.handle is not None: final_job = job.observation()
            except OSError: pass
            job.close()
        if child is not None and child.poll() is None:
            try: child.wait(timeout=5)
            except subprocess.TimeoutExpired: child.kill(); child.wait(timeout=5)
        receipt = dict(schema_version=1, status="supervision_failed", request_sha256=expected_request_sha256,
            error=type(error).__name__ + ": " + str(error), worker_spawned=child is not None,
            worker_pid=None if child is None else child.pid, worker_reaped=child is None or child.poll() is not None,
            termination_reason=reason, job=final_job, elapsed_seconds=time.monotonic() - started,
            model_calls_authenticated_by_runner=False)
        if not (directory / "process_receipt.json").exists(): _write(directory / "process_receipt.json", receipt)
        raise
    finally:
        if job is not None: job.close()
        if LOCK_PATH.is_file() and LOCK_PATH.read_bytes() == _canonical(claim) + b"\n": LOCK_PATH.unlink()
