"""Stdlib-only ready/go bootstrap for the missing14 successor, never auto-run.

No project core, decoder or media is imported/opened before the exact parent/PID/
nonce/request/source handshake. The supervisor must assign its 512 MiB Windows
Job before sending GO. Only the registered eight small source files are hashed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SCOPE_ID = "F002_NATIVE14_CPU_V1"
TARGETS = (551, 555, 558, 562, 565, 569, 572, 576, 579, 583, 586, 589, 593, 596)
WORKER_RELATIVE = "analysis/interpretability/f002_native14_worker.py"
SOURCE_FILES = {
    "analysis/interpretability/f002_native14_scope.py", WORKER_RELATIVE,
    "analysis/interpretability/f002_native14_core.py", "analysis/interpretability/f002_native14_protocol.py",
    "configs/interpretability_f002_native14_v1.json", "analysis/interpretability/endpoint_cohort_cpu_scope.py",
    "analysis/interpretability/windows_memory_job.py", "analysis/interpretability/f002_roi_native_admission.py",
}
STATIC_SHARED_PINS = {
    "analysis/interpretability/endpoint_cohort_cpu_scope.py": "52c1c2a7b8a9852c9ce6570a4e939026852d265f142526e62d14072d423b0bc9",
    "analysis/interpretability/windows_memory_job.py": "7cc5f042558541a08b7312ada6f068831e0b32681c9a963105cc3f29dd9dd815",
    "analysis/interpretability/f002_roi_native_admission.py": "94beb4e747c02915fa33f4af001c0be0039996b2f9ed0ad051d6f151c8463ac9",
}
MAX_REQUEST = 65536
MAX_GO = 16384


def require(condition, reason):
    if not condition: raise ValueError(reason)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def digest(raw): return hashlib.sha256(raw).hexdigest()


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def read_small(path, root, maximum):
    require(path.is_absolute() and path.resolve().is_relative_to(root.resolve()), "small source outside workspace")
    require(path.is_file() and not path.is_symlink(), "regular source required")
    current = path
    while current != root.parent:
        require(not current.is_symlink() and not (getattr(current.lstat(), "st_file_attributes", 0) & 0x400), "linked source refused")
        if current == root: break
        current = current.parent
    require(path.stat().st_size <= maximum, "small source byte cap")
    with path.open("rb") as file: raw = file.read(maximum + 1)
    require(len(raw) <= maximum, "small source byte cap")
    return raw


def validate_bootstrap_request(value, worker_sha, root=ROOT):
    require(isinstance(value, dict) and type(value.get("schema_version")) is int
            and value["schema_version"] == 1 and value.get("scope_id") == SCOPE_ID, "wrong native14 request")
    require(type(value.get("supervisor_pid")) is int and value["supervisor_pid"] > 0, "supervisor pid required")
    require(value.get("worker_entrypoint") == str(root / WORKER_RELATIVE)
            and is_digest(worker_sha) and value.get("worker_sha256") == worker_sha, "worker source differs")
    pins = value.get("source_sha256")
    require(isinstance(pins, dict) and set(pins) == SOURCE_FILES and pins[WORKER_RELATIVE] == worker_sha,
            "exact eight source pins required")
    require(all(pins.get(k) == v for k, v in STATIC_SHARED_PINS.items()), "shared resource guard source differs")
    require(all(is_digest(v) for v in pins.values()), "source pin malformed")
    for key, limit in dict(maximum_total_output_bytes=5242880, maximum_process_commit_bytes=536870912,
                            maximum_worker_seconds=10, maximum_active_processes=1, decoder_threads=1).items():
        require(type(value.get(key)) is int and value[key] == limit, "fixed native14 limit differs: " + key)
    require(value.get("av_version") == "19.0.2", "decoder version differs")
    targets = value.get("targets")
    require(isinstance(targets, list) and len(targets) == 14 and [x.get("display_ordinal") for x in targets] == list(TARGETS),
            "missing14 target list differs")
    require(all(type(x.get("display_ordinal")) is int and x.get("width") == 720 and x.get("height") == 480
                and x.get("pixel_format") == "yuv420p" and is_digest(x.get("source_YUV_sha256")) for x in targets),
            "all missing14 require native geometry and non-null prior YUV")
    output = Path(value.get("output_directory", ""))
    base = root / "artifacts/interpretability"
    require(output.is_absolute() and output.resolve().is_relative_to(base.resolve())
            and output != base and str(output) == str(output.resolve()) and not output.exists(), "new independent output required")
    source = value.get("source", {})
    require(source.get("path") == str(root / "control_web/.local/iemocap_crop_capacity_probe_20261104R1/source_cache/Ses03F_impro01.avi")
            and source.get("prior_verified_sha256") == "759fd0a92008813403e86fcb8f70ac1e536be7ad9f73a69ec06551f762245b63"
            and type(source.get("size_bytes")) is int and source["size_bytes"] == 15035094
            and type(source.get("mtime_ns")) is int and source["mtime_ns"] > 0, "fixed source identity differs")
    return value


def validate_source_closure(request, root=ROOT):
    for relative, expected in request["source_sha256"].items():
        require(digest(read_small(root / relative, root, 1048576)) == expected, "frozen small source differs: " + relative)


def ready_message(request, request_sha, worker_sha, nonce, pid, parent_pid, environment_nonce):
    require(isinstance(nonce, str) and len(nonce) == 64 and all(c in "0123456789abcdef" for c in nonce)
            and nonce == environment_nonce, "environment nonce differs")
    require(request["supervisor_pid"] == parent_pid and is_digest(request_sha) and is_digest(worker_sha), "parent/source binding differs")
    return dict(event="ready", pid=pid, supervisor_pid=parent_pid, nonce=nonce,
                request_sha256=request_sha, worker_sha256=worker_sha)


def verify_go(raw, ready):
    require(isinstance(raw, bytes) and 0 < len(raw) <= MAX_GO and raw.endswith(b"\n"), "bounded newline go required")
    go = json.loads(raw)
    expected = dict(ready, event="go")
    require(isinstance(go, dict) and set(go) == set(expected)
            and all(type(go[k]) is type(v) and go[k] == v for k, v in expected.items()), "exact ready/go binding differs")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--request-sha256", required=True)
    parser.add_argument("--nonce", required=True)
    args = parser.parse_args()
    try:
        require(args.request.is_absolute() and args.request.resolve().is_relative_to((ROOT / "artifacts/interpretability").resolve()),
                "request outside independent artifacts")
        raw = read_small(args.request, ROOT, MAX_REQUEST)
        require(is_digest(args.request_sha256) and digest(raw) == args.request_sha256, "request digest differs")
        worker_sha = digest(Path(__file__).read_bytes())
        request = validate_bootstrap_request(json.loads(raw), worker_sha)
        validate_source_closure(request)
        ready = ready_message(request, args.request_sha256, worker_sha, args.nonce, os.getpid(), os.getppid(),
                              os.environ.get("F002_NATIVE14_NONCE"))
        print(canonical(ready).decode().rstrip(), flush=True)
        verify_go(sys.stdin.buffer.readline(MAX_GO + 1), ready)
        validate_source_closure(request)
        # The source-pinned project core is imported only AFTER GO.
        from analysis.interpretability.f002_native14_core import run_after_go
        result = run_after_go(request, ready)
        success = result["status"] == "complete_native14_source_bound"
        print(canonical(dict(event="complete" if success else "failed", pid=os.getpid(), status=result["status"],
                             frames=len(result["frames"]), output_directory=request["output_directory"],
                             total_worker_output_bytes=result["total_worker_output_bytes"], error=result.get("error"))).decode().rstrip(), flush=True)
        return 0 if success else 2
    except Exception as error:
        print(canonical(dict(event="failed", pid=os.getpid(), error_type=type(error).__name__, error=str(error)[:1024])).decode().rstrip(), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
