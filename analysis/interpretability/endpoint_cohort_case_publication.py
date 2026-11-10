"""Publish a byte-preserved measured case into a new short Windows directory.

This is an I/O repair, never a model call or scientific case reader. Original
worker files, request, source and receipts remain untouched. A returned manifest
still needs the separately approved real-case reader before registration.
"""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath

MAX_PATH_CHARACTERS = 240
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_TOTAL_BYTES = 128 * 1024 * 1024
CLASSES = ["ang", "hap", "neu", "sad"]
RESERVED = {"manifest.json", "worker_manifest.json", "request.json"}


def _require(value, message):
    if not value:
        raise ValueError(message)


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read(path):
    path = Path(path)
    _require(path.is_file() and not path.is_symlink() and path.stat().st_size <= MAX_FILE_BYTES,
             "Bounded regular publication metadata required")
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, "Duplicate publication metadata field")
            result[key] = value
        return result
    result = json.loads(path.read_text("utf-8"), object_pairs_hook=pairs)
    _canonical(result)
    return result


def _relative(value):
    _require(isinstance(value, str) and value and "\\" not in value and ":" not in value,
             "Closed forward-slash publication member required")
    path = PurePosixPath(value)
    _require(not path.is_absolute() and ".." not in path.parts and str(path) == value,
             "Closed forward-slash publication member required")
    return value


def _source_file(root, relative):
    _relative(relative)
    path = root / relative
    _require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root.resolve()),
             "Regular in-root publication source required")
    for parent in path.parents:
        if parent == root.parent:
            break
        _require(not parent.is_symlink(), "Linked publication source ancestor refused")
    return path


def _identity(path):
    _require(path.is_file() and not path.is_symlink() and path.stat().st_size <= MAX_FILE_BYTES,
             "Bounded regular publication source required")
    return dict(bytes=path.stat().st_size, sha256=_sha(path))


def _destination(root, relative):
    _relative(relative)
    path = root / relative
    _require(not str(path).startswith(("\\\\?\\", "\\\\.\\"))
        and len(str(path.absolute())) <= MAX_PATH_CHARACTERS,
        "Every ordinary destination path must be at most240 characters")
    _require(path.resolve().is_relative_to(root.resolve()), "Publication destination escapes its new root")
    return path


def _measured_report(report, request):
    target = request.get("target_index")
    _require(type(target) is int and 0 <= target < 4 and request.get("classes") == CLASSES
        and request.get("target_class") == CLASSES[target] and request.get("partition") == "train",
        "Explicit frozen train true-class declaration required")
    _require(report.get("status") == "actual_frozen_endpoint_cohort_case_measured" and report.get("error") is None
        and report.get("sample_id") == request.get("sample_id") and report.get("partition") == "train"
        and type(report.get("target_index")) is int and report["target_index"] == target
        and report.get("target_class") == CLASSES[target], "Terminal measured report/request declaration differs")
    status = report.get("endpoint_status")
    expected = {"complete": (19, 1, True, False), "reference_drift": (2, 0, False, True),
        "excluded_quality_gate": (14, 1, False, False), "excluded_no_positive_support": (14, 1, False, False),
        "excluded_insufficient_complete_blocks": (14, 1, False, False)}.get(status)
    actual = tuple(report.get(k) for k in ("actual_model_forwards", "actual_input_backward_calls", "controls_executed", "candidate_batch_stop"))
    _require(expected is not None and _canonical(actual) == _canonical(expected), "Measured terminal declaration/count differs")
    return status


def _completed_supervision(directory, request_sha, request):
    process = _read(directory / "process_receipt.json")
    assigned = _read(directory / "OS_job_assigned_before_handshake.json")
    handshake = assigned.get("handshake", {})
    _require(process.get("status") == "completed" and process.get("worker_spawned") is True
        and process.get("worker_reaped") is True and process.get("exit_code") == 0
        and process.get("termination_reason") is None and process.get("request_sha256") == request_sha
        and handshake.get("request_sha256") == request_sha
        and type(process.get("worker_pid")) is int and process["worker_pid"] > 0
        and process["worker_pid"] == handshake.get("worker_pid") == assigned.get("job", {}).get("assigned_pid")
        and process["worker_pid"] == process.get("job", {}).get("assigned_pid")
        and process.get("supervisor_pid") == handshake.get("supervisor_pid")
        and handshake.get("producer_source_sha256") == request["source_sha256"].get(request["producer_entrypoint"]),
        "Exact completed/reaped original worker and request/Job identity required")
    for key in ("stdout", "stderr"):
        _require(_sha(directory / (key + ".log")) == process.get(key + "_sha256"), "Original supervisor log hash differs")
    return process


def publish_measured_cohort_case(execution_directory, publication_directory, request_path, supervision_directory,
        source_snapshot_directory, *, expected_request_sha256, expected_model_sources):
    """Copy selected immutable bytes, then publish a final manifest last.

    Preflight failures create no destination. Later failures retain a partial new
    directory. No repair receipt is placed inside the case: reader73 requires
    its worker-vs-publication inventory to stay exact. The returned receipt is
    for the caller to save in its separate repair stage.
    """
    execution, publication = Path(execution_directory).absolute(), Path(publication_directory).absolute()
    request_path, supervision, source_root = Path(request_path).absolute(), Path(supervision_directory).absolute(), Path(source_snapshot_directory).absolute()
    for path in (execution, publication, request_path, supervision, source_root):
        _require(not str(path).startswith(("\\\\?\\", "\\\\.\\")) and not path.is_symlink(), "Ordinary unlinked publication paths required")
    _require(execution.is_dir() and supervision.is_dir() and source_root.is_dir() and not publication.exists(),
             "Existing immutable sources and a new publication directory required")
    _require(not publication.resolve().is_relative_to(execution.resolve())
        and not execution.resolve().is_relative_to(publication.resolve()), "Publication must be disjoint from the original worker case")
    _require(_hex(expected_request_sha256) and _sha(request_path) == expected_request_sha256,
             "External original request pin differs")
    request = _read(request_path)
    _require(Path(request.get("case_directory", "")).resolve() == execution.resolve(), "Original executed case path differs; do not rewrite the request")
    _require(isinstance(expected_model_sources, dict) and 1 <= len(expected_model_sources) <= 128
        and _canonical(request.get("source_sha256")) == _canonical(expected_model_sources)
        and request.get("producer_entrypoint") in expected_model_sources,
        "Externally frozen model-source map must equal the original request")
    worker_path = execution / "worker_manifest.json"; worker = _read(worker_path).get("files")
    _require(isinstance(worker, dict) and 1 <= len(worker) <= 200, "Finite original worker inventory required")
    _require({"case_report.json", "parent_input_binding.json", "reference_arrays.npz", "backend_profile_execution.json", "gradient/manifest.json", "gradient/report.json"} <= set(worker),
             "Required completed-worker evidence missing")
    selected = []
    for relative, identity in worker.items():
        _relative(relative)
        _require(relative not in RESERVED and not relative.startswith(("source_before_execution/", "supervision/")),
                 "Worker inventory must not contain publication or partial-controller files")
        path = _source_file(execution, relative)
        _require(isinstance(identity, dict) and set(identity) == {"bytes", "sha256"}
            and type(identity["bytes"]) is int and identity["bytes"] >= 0 and _hex(identity["sha256"])
            and _identity(path) == identity, "Original worker evidence bytes differ")
        selected.append((relative, path, identity))
    status = _measured_report(_read(execution / "case_report.json"), request)
    process = _completed_supervision(supervision, expected_request_sha256, request)
    selected += [("worker_manifest.json", worker_path, _identity(worker_path)), ("request.json", request_path, _identity(request_path))]
    for relative, digest in expected_model_sources.items():
        _relative(relative); path = _source_file(source_root, relative); identity = _identity(path)
        _require(_hex(digest) and identity["sha256"] == digest, "Frozen pre-batch source bytes differ")
        selected.append(("source_before_execution/" + relative, path, identity))
    for path in supervision.rglob("*"):
        _require(not path.is_symlink(), "Linked supervisor evidence refused")
        if path.is_file():
            relative = path.relative_to(supervision).as_posix()
            selected.append(("supervision/" + relative, _source_file(supervision, relative), _identity(path)))
    _require(len(selected) <= 256 and len({v[0] for v in selected}) == len(selected)
        and sum(v[2]["bytes"] for v in selected) <= MAX_TOTAL_BYTES, "Finite unique publication inventory/budget required")
    for relative, original, identity in selected:
        _destination(publication, relative)
    _destination(publication, "manifest.json")
    # No source or original case writes occur below; every destination is new.
    publication.mkdir(parents=True)
    copied = {}
    for relative, original, identity in selected:
        destination = _destination(publication, relative); destination.parent.mkdir(parents=True, exist_ok=True)
        _require(_identity(original) == identity, "Original publication source changed before copying")
        with original.open("rb") as source_stream, destination.open("xb") as output:
            for chunk in iter(lambda: source_stream.read(1024 * 1024), b""): output.write(chunk)
        _require(_identity(destination) == identity and _identity(original) == identity, "Publication copy or original source drifted")
        copied[relative] = identity
    for relative, original, identity in selected:
        _require(_identity(original) == identity, "Original source changed before final publication")
    _require(_sha(request_path) == expected_request_sha256, "Original request changed during publication")
    manifest_path = publication / "manifest.json"
    manifest_bytes = _canonical(dict(schema_version=1, files=dict(sorted(copied.items())))) + b"\n"
    with manifest_path.open("xb") as stream: stream.write(manifest_bytes); stream.flush(); os.fsync(stream.fileno())
    manifest_sha = _sha(manifest_path)
    _require(manifest_sha == hashlib.sha256(manifest_bytes).hexdigest(), "Final publication manifest readback differs")
    receipt = dict(schema_version=1, status="byte_publication_complete_scientific_readback_pending",
        original_execution_directory=str(execution), publication_directory=str(publication),
        original_request_sha256=expected_request_sha256, original_worker_manifest_sha256=_sha(worker_path),
        original_process_receipt_sha256=_sha(supervision / "process_receipt.json"),
        published_manifest_sha256=manifest_sha, published_files=len(copied), published_bytes=sum(v["bytes"] for v in copied.values()),
        declared_endpoint_status=status, original_worker_pid=process["worker_pid"], original_worker_reaped=True,
        worker_files_selected_only_from_manifest=True, original_partial_controller_copies_ignored=True,
        request_bytes_unchanged=True, model_source_bytes_unchanged=True, original_worker_bytes_unchanged=True,
        long_path_prefix_used=False, maximum_destination_characters=max(len(str(publication / name)) for name in copied),
        repair_receipt_inside_case=False, model_constructions=0, model_forwards=0, input_backward_calls=0,
        actual_trained_parent_or_model_execution_authenticated=False, required_next_step="source_pinned_case_reader73_before_registration")
    return dict(manifest_sha256=manifest_sha, request_sha256=expected_request_sha256,
                publication_directory=str(publication), receipt=receipt)
