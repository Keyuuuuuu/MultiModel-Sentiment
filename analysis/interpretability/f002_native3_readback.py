"""Independent, stdlib-only native3 artifact consumer; never decodes media.

Checks the frozen request/source contract, recorded process supervision and PNG
bytes. It does not re-observe a historical OS process, rehash the source AVI,
reconstruct YUV from RGB, or establish ROI identity/physical AV/visual-model claims.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import stat
import struct
import zlib

ROOT = Path(__file__).resolve().parents[2]
SCOPE = "F002_NATIVE3_CPU_V1"
AVI_REL = "control_web/.local/iemocap_crop_capacity_probe_20261104R1/source_cache/Ses03F_impro01.avi"
AVI_SHA = "759fd0a92008813403e86fcb8f70ac1e536be7ad9f73a69ec06551f762245b63"
WORKER_REL = "analysis/interpretability/f002_native3_worker.py"
CONFIG_REL = "configs/interpretability_f002_native3_v1.json"
SOURCE6 = {WORKER_REL, CONFIG_REL, "analysis/interpretability/f002_native3_scope.py",
           "analysis/interpretability/endpoint_cohort_cpu_scope.py",
           "analysis/interpretability/windows_memory_job.py", "analysis/interpretability/f002_roi_native_admission.py"}
REGISTERED_SOURCE6_SHA = {
    "analysis/interpretability/endpoint_cohort_cpu_scope.py": "52c1c2a7b8a9852c9ce6570a4e939026852d265f142526e62d14072d423b0bc9",
    "analysis/interpretability/f002_native3_scope.py": "74971d3cc2e6421063b8b9b7d6acd33f4edc10be6ae2c91cd909f48473261ce9",
    "analysis/interpretability/f002_native3_worker.py": "5cda712c51074d81152b6fea5c78a078db2fde449a83921d785bed938a640128",
    "analysis/interpretability/f002_roi_native_admission.py": "94beb4e747c02915fa33f4af001c0be0039996b2f9ed0ad051d6f151c8463ac9",
    "analysis/interpretability/windows_memory_job.py": "7cc5f042558541a08b7312ada6f068831e0b32681c9a963105cc3f29dd9dd815",
    "configs/interpretability_f002_native3_v1.json": "43e9749521b1b4ffc4ef0987d6ae427443936f7a4eb356033a6422faf45352a8",
}
ORDINALS = (548, 574, 600)
OLD16 = (548, 551, 555, 558, 562, 565, 569, 572, 576, 579, 583, 586, 589, 593, 596, 600)
YUV = {548: "44c3c72dc86d3e7b132e7cff19e6d5a10870934875d5a3a9ad81c3dc431fa8a2", 574: None,
       600: "0a17ce0d6cc6a532ba0de85c8fefaefbbf21b971dd6fcfeca4ed8ea3cbd3213d"}
CLOCK = {548: (551, 3), 574: (575, 2), 600: (602, 1)}
SMALL_EVIDENCE = {
    "timeline": ("control_web/.local/iemocap_divx_presentation_all_20261104R1/Ses03F_impro01_timeline.json.gz", 48317,
                 "6a0b9dddb48365efd72267aa027738ed5b3fbb5ee85010309657ab48268bafdc"),
    "extraction": ("control_web/.local/iemocap_crop_capacity_probe_20261104R1/source_frame_extraction.json", 102467,
                   "e480b054c6005c16b89bbfb528359fc0eefa87d378269f97d57a2023e96895bb"),
    "source_manifest": ("control_web/.local/iemocap_crop_capacity_probe_20261104R1/source_cache_manifest.json", 12171,
                        "cee6654cb821a0fd756a83b20cab2141a15c67d96584d3d9deab29820ec7f9d0"),
}
MAX_NATIVE_BYTES = 5242880
PNG_RAW_BYTES = 480 * (1 + 720 * 3)
BASE_FILES = {"request.json", "admission.json", "process_receipt.json"}
COMPLETE_FILES = BASE_FILES | {"supervisor_claim.json", "job_assigned.json", "verified_ready_before_go.json",
                                "stdout.log", "stderr.log", "resource_observations.json", "native_frames"}
NATIVE_FILES = {"native_display_%06d.png" % n for n in ORDINALS} | {"native3_result.json"}


class Rejected(ValueError):
    def __init__(self, code: str, detail: str = ""):
        self.code = code
        super().__init__(detail or code)


def need(condition: bool, code: str, detail: str = "") -> None:
    if not condition:
        raise Rejected(code, detail)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def hex64(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def positive_int(value) -> bool:
    return type(value) is int and value > 0


def finite_nonnegative(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def expected_policy() -> dict:
    return dict(schema_version=1, scope_id=SCOPE, sample_id="Ses03F_impro01_F002",
                target_display_ordinals=list(ORDINALS), native_width_height=[720, 480],
                maximum_worker_seconds=10, maximum_process_commit_bytes=536870912,
                maximum_active_processes=1, kill_on_job_close=True,
                minimum_available_physical_bytes=1610612736, minimum_system_commit_headroom_bytes=1073741824,
                emergency_available_physical_bytes=536870912, emergency_system_commit_headroom_bytes=536870912,
                minimum_output_disk_free_bytes=67108864, maximum_total_output_bytes=MAX_NATIVE_BYTES,
                maximum_log_bytes_each=65536, decoder_threads=1, av_version="19.0.2",
                hardware_acceleration=None, audio_decode=False, model_or_GPU_calls=0, source_rehash=False,
                source_authentication_scope="prior_full_SHA_plus_current_size_mtime_and_native548_600_YUV_equality_574_new_pixels_only",
                claims=dict(ROI_identity_verified=False, physical_lipsync_verified=False,
                            global_AV_alignment_verified=False, trained_visual_parent_bound=False,
                            new_native_output_is_trained_visual_analysis=False))


def safe_path(path: Path, anchor: Path, *, directory: bool = False) -> Path:
    """Reject links/reparse points as well as paths resolving outside the anchor."""
    need(path.is_absolute() and path.resolve().is_relative_to(anchor.resolve()), "path_escape", str(path))
    current = path
    while current != anchor.parent and current != current.parent:
        info = current.lstat()
        need(not current.is_symlink() and not (getattr(info, "st_file_attributes", 0) & 0x400),
             "linked_path", str(current))
        if current == anchor:
            break
        current = current.parent
    info = path.lstat()
    need(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode), "regular_path_required", str(path))
    return path


def read_small(path: Path, anchor: Path, maximum: int) -> bytes:
    safe_path(path, anchor)
    before = path.stat()
    need(0 <= before.st_size <= maximum, "file_byte_cap", path.name)
    with path.open("rb") as stream:
        raw = stream.read(maximum + 1)
    after = path.stat()
    need(len(raw) <= maximum and len(raw) == before.st_size and before.st_size == after.st_size
         and before.st_mtime_ns == after.st_mtime_ns, "file_changed_or_oversized", path.name)
    return raw


def parse_json(raw: bytes):
    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            need(key not in obj, "duplicate_JSON_key", key)
            obj[key] = value
        return obj
    return json.loads(raw, object_pairs_hook=no_duplicates,
                      parse_constant=lambda text: (_ for _ in ()).throw(Rejected("nonfinite_JSON", text)))


def read_json(path: Path, anchor: Path, maximum: int = 131072):
    raw = read_small(path, anchor, maximum)
    return parse_json(raw), raw


def coverage(complete: bool) -> dict:
    planned = sorted(set(ORDINALS) & set(OLD16))
    actual = planned if complete else []
    return dict(old_frame_reference_ordinals=list(OLD16), old_frame_reference_count=16,
                planned_native_ordinals=list(ORDINALS), planned_old_frame_coverage_ordinals=planned,
                planned_old_frame_coverage_count=len(planned), planned_old_frame_remaining_count=16 - len(planned),
                planned_extra_ordinals=[574], actual_old_frame_coverage_ordinals=actual,
                actual_old_frame_coverage_count=len(actual), actual_old_frame_remaining_count=16 - len(actual),
                actual_extra_ordinals=[574] if complete else [], accepted_native_frame_count=3 if complete else 0,
                all_16_native_frames_verified=False,
                explanation="574 is not in OLD16; it never substitutes for ordinal576 or counts as a third old frame.")


def scientific_claims() -> dict:
    return dict(ROI_identity_verified=False, face_extent_verified=False, physical_lipsync_verified=False,
                global_AV_alignment_verified=False, trained_visual_parent_bound=False,
                new_native_output_is_trained_visual_analysis=False)


def validate_request(directory: Path, root: Path) -> tuple[dict, str, dict]:
    request, raw = read_json(directory / "request.json", directory, 65536)
    need(isinstance(request, dict) and type(request.get("schema_version")) is int and request["schema_version"] == 1
         and request.get("scope_id") == SCOPE, "request_schema")
    need(positive_int(request.get("supervisor_pid")), "request_supervisor_pid")
    need(canonical(request.get("resource_policy")) == canonical(expected_policy()), "request_policy")
    need(request.get("worker_entrypoint") == str(root / WORKER_REL), "request_worker_path")
    pins = request.get("source_sha256")
    need(isinstance(pins, dict) and set(pins) == SOURCE6, "request_source6_set")
    need(pins == REGISTERED_SOURCE6_SHA, "unregistered_V1_source6", "A producer revision requires a new registered consumer policy.")
    source_receipts = {}
    for relative in sorted(SOURCE6):
        need(hex64(pins[relative]), "source6_digest_shape", relative)
        code_raw = read_small(root / relative, root, 1048576)
        need(sha(code_raw) == pins[relative], "source6_digest", relative)
        source_receipts[relative] = dict(bytes=len(code_raw), sha256=pins[relative])
    need(request.get("worker_sha256") == pins[WORKER_REL], "request_worker_digest")
    need(request.get("config_sha256") == pins[CONFIG_REL], "request_config_digest")
    config_raw = read_small(root / CONFIG_REL, root, 65536)
    need(canonical(parse_json(config_raw)) == canonical(request["resource_policy"]), "config_policy_binding")
    for key in ("maximum_total_output_bytes", "maximum_process_commit_bytes", "maximum_worker_seconds",
                "maximum_active_processes", "decoder_threads", "av_version"):
        value = expected_policy()[key]
        need(type(request.get(key)) is type(value) and request[key] == value, "request_limit", key)
    source = request.get("source")
    need(isinstance(source, dict) and set(source) == {"path", "size_bytes", "mtime_ns", "prior_verified_sha256"},
         "request_source_shape")
    # Deliberately no stat/open/hash of source['path'].
    need(source["path"] == str(root / AVI_REL) and source["prior_verified_sha256"] == AVI_SHA
         and type(source["size_bytes"]) is int and source["size_bytes"] == 15035094
         and positive_int(source["mtime_ns"]), "request_source_binding")
    targets = [dict(display_ordinal=n, width=720, height=480, pixel_format="yuv420p", source_YUV_sha256=YUV[n])
               for n in ORDINALS]
    need(canonical(request.get("targets")) == canonical(targets), "request_targets_or_prior_YUV")
    need(request.get("output_directory") == str(directory / "native_frames"), "request_output_path")
    need(isinstance(request.get("python_executable"), str) and Path(request["python_executable"]).is_absolute()
         and request.get("supervisor_base_python_executable") == request["python_executable"]
         and hex64(request.get("python_executable_sha256"))
         and request.get("supervisor_base_python_sha256") == request["python_executable_sha256"],
         "request_interpreter_binding")
    need(request.get("decoder_environment_site") == str(root / "control_web/.local/iemocap_avi_probe_venv_20261104R1/Lib/site-packages"),
         "request_decoder_site")
    return request, sha(raw), source_receipts


def snapshot_valid(snapshot: dict) -> bool:
    if not isinstance(snapshot, dict):
        return False
    page, total, limit = (snapshot.get(k) for k in ("system_commit_page_size", "system_commit_total_pages", "system_commit_limit_pages"))
    return (snapshot.get("schema_version") == 1 and snapshot.get("platform") == "nt"
            and snapshot.get("physical_API") == "GlobalMemoryStatusEx"
            and snapshot.get("commit_API") == "K32GetPerformanceInfo"
            and positive_int(page) and type(total) is int and total >= 0 and positive_int(limit) and limit >= total
            and snapshot.get("system_commit_headroom_bytes") == (limit - total) * page)


def expected_decision(snapshot: dict) -> dict:
    # Reproduce the frozen preflight arithmetic; no resource API or old module is imported.
    reasons = []
    for key, threshold in (("physical_available_bytes", 1610612736), ("system_commit_headroom_bytes", 1073741824)):
        value = snapshot.get(key)
        if not positive_int(value): reasons.append(key + "_unknown_or_invalid")
        elif value < threshold: reasons.append(key + "_below_required")
    if (snapshot.get("platform") != "nt" or snapshot.get("physical_API") != "GlobalMemoryStatusEx"
            or snapshot.get("commit_API") != "K32GetPerformanceInfo"):
        reasons.append("observation_API_or_platform_contract_differs")
    page, total, limit = (snapshot.get(k) for k in ("system_commit_page_size", "system_commit_total_pages", "system_commit_limit_pages"))
    if (not positive_int(page) or type(total) is not int or total < 0 or type(limit) is not int or limit < total
            or snapshot.get("system_commit_headroom_bytes") != (limit - total) * page):
        reasons.append("commit_page_to_byte_identity_invalid")
    value = dict(admitted_by_numerical_preflight=not reasons, reasons=reasons,
                 status="eligible_for_guarded_worker_preparation_only" if not reasons else "deferred_resources",
                 worker_processes_started=0, decoder_imports_in_preflight=0, actual_native_frames_decoded=0)
    # The frozen supervisor appends its disk decision without rewriting the earlier status string.
    if not positive_int(snapshot.get("free_output_disk_bytes")) or snapshot["free_output_disk_bytes"] < 67108864:
        value["admitted_by_numerical_preflight"] = False
        value["reasons"].append("output_disk_below_required_or_unknown")
    return value


def validate_admission(admission: dict, request_sha: str) -> dict:
    need(isinstance(admission, dict) and admission.get("request_sha256") == request_sha, "admission_request_digest")
    snapshot = admission.get("snapshot")
    need(isinstance(snapshot, dict) and snapshot.get("schema_version") == 1, "admission_snapshot")
    need(canonical(admission.get("decision")) == canonical(expected_decision(snapshot)), "admission_decision_arithmetic")
    observed = snapshot.get("observed_at")
    need(isinstance(observed, str) and datetime.fromisoformat(observed).tzinfo is not None, "admission_timestamp")
    return admission["decision"]


def exact_directory(directory: Path, expected: set[str], anchor: Path) -> None:
    safe_path(directory, anchor, directory=True)
    actual = set()
    for entry in directory.iterdir():
        need(not entry.is_symlink() and not (getattr(entry.lstat(), "st_file_attributes", 0) & 0x400), "linked_path", entry.name)
        actual.add(entry.name)
    need(actual == expected, "unexpected_or_missing_files", str(sorted(actual ^ expected)))


def check_job(job: dict, pid: int) -> None:
    need(isinstance(job, dict), "job_missing")
    for key, value in dict(configured_process_commit_limit_bytes=536870912, kill_on_close=True,
                           maximum_active_processes=1, assigned_pid=pid).items():
        need(type(job.get(key)) is type(value) and job[key] == value, "job_binding", key)
    need(type(job.get("peak_process_commit_bytes")) is int
         and 0 <= job["peak_process_commit_bytes"] <= 536870912, "job_process_commit_cap")
    # The producer set PROCESS_MEMORY, not JOB_MEMORY. The aggregate Job counter
    # is an observation; do not invent a separate 512 MiB aggregate-memory limit.
    need(type(job.get("peak_job_commit_bytes")) is int and job["peak_job_commit_bytes"] >= 0,
         "job_aggregate_counter_invalid")
    need(job.get("measurement_kind") == "Windows_Job_committed_memory_not_physical_RAM_or_mapped_file_working_set",
         "job_measurement_scope")


def parse_native_png(raw: bytes) -> dict:
    """The frozen encoder emits precisely IHDR, one IDAT and IEND; bounded inflate."""
    need(0 < len(raw) <= MAX_NATIVE_BYTES and raw.startswith(b"\x89PNG\r\n\x1a\n"), "PNG_signature_or_size")
    offset = 8
    chunks = []
    payloads = []
    while offset < len(raw):
        need(len(chunks) < 3 and offset + 12 <= len(raw), "PNG_chunk_count_or_truncation")
        length = struct.unpack(">I", raw[offset:offset + 4])[0]
        kind = raw[offset + 4:offset + 8]
        end = offset + 8 + length
        need(length <= MAX_NATIVE_BYTES and end + 4 <= len(raw), "PNG_chunk_length")
        payload = raw[offset + 8:end]
        expected_crc = struct.unpack(">I", raw[end:end + 4])[0]
        need(zlib.crc32(kind + payload) & 0xffffffff == expected_crc, "PNG_CRC", kind.decode("ascii", errors="replace"))
        chunks.append(kind); payloads.append(payload); offset = end + 4
    need(chunks == [b"IHDR", b"IDAT", b"IEND"] and len(payloads[0]) == 13 and payloads[2] == b"", "PNG_chunk_layout")
    need(struct.unpack(">IIBBBBB", payloads[0]) == (720, 480, 8, 2, 0, 0, 0), "PNG_native_RGB8_IHDR")
    compressed = payloads[1]
    need(len(compressed) >= 6 and compressed[0] == 0x78 and compressed[1] & 0x20 == 0, "PNG_zlib_header")
    inflater = zlib.decompressobj()
    try:
        decoded = inflater.decompress(compressed, PNG_RAW_BYTES + 1)
    except zlib.error as error:
        raise Rejected("PNG_zlib_stream", str(error)) from error
    need(len(decoded) == PNG_RAW_BYTES, "PNG_inflated_size_or_bomb")
    need(inflater.eof and not inflater.unconsumed_tail and not inflater.unused_data, "PNG_zlib_trailing_or_incomplete")
    stride = 2161
    need(all(decoded[y * stride] == 0 for y in range(480)), "PNG_filter_not_zero")
    pixels = hashlib.sha256()
    for y in range(480): pixels.update(decoded[y * stride + 1:(y + 1) * stride])
    return dict(width=720, height=480, bit_depth=8, color_type=2, filter_type=0,
                decoded_scanline_bytes=len(decoded), RGB_visible_pixels_sha256=pixels.hexdigest())


def validate_complete(directory: Path, root: Path, request: dict, request_sha: str,
                      receipt: dict, admission: dict) -> dict:
    exact_directory(directory, COMPLETE_FILES, directory)
    need(admission["decision"]["admitted_by_numerical_preflight"] is True and snapshot_valid(admission["snapshot"]),
         "complete_without_admission")
    for key, value in dict(schema_version=1, scope_id=SCOPE, status="completed_process_only",
                           worker_spawned=True, worker_reaped=True, exit_code=0, termination_reason=None,
                           ready_verified=True, actual_model_calls=0, source_fresh_full_SHA_performed=False,
                           subprocess_success_is_not_ROI_identity_or_AV_or_visual_parent_verification=True).items():
        need(key in receipt and type(receipt[key]) is type(value) and receipt[key] == value, "process_receipt", key)
    need(receipt.get("request_sha256") == request_sha and positive_int(receipt.get("worker_pid")), "process_request_or_pid")
    need(finite_nonnegative(receipt.get("elapsed_seconds")) and receipt["elapsed_seconds"] <= 10, "process_deadline")
    pid = receipt["worker_pid"]
    check_job(receipt.get("job"), pid)
    claim, _ = read_json(directory / "supervisor_claim.json", directory)
    nonce = claim.get("nonce")
    need(isinstance(nonce, str) and len(nonce) == 64 and all(c in "0123456789abcdef" for c in nonce), "supervisor_nonce")
    ready = dict(event="ready", pid=pid, supervisor_pid=request["supervisor_pid"], nonce=nonce,
                 request_sha256=request_sha, worker_sha256=request["worker_sha256"])
    expected_command = [request["python_executable"], "-S", "-u", request["worker_entrypoint"], "--request",
                        str(directory / "request.json"), "--request-sha256", request_sha, "--nonce", nonce]
    need(claim.get("request_sha256") == request_sha and claim.get("supervisor_pid") == request["supervisor_pid"]
         and claim.get("command") == expected_command and claim.get("heavy_imports") is False, "supervisor_claim_binding")
    env = claim.get("environment", {})
    need(all(env.get(k) == v for k, v in {"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1",
         "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}.items()),
         "supervisor_environment")
    assigned, _ = read_json(directory / "job_assigned.json", directory)
    check_job(assigned, pid)
    verified, _ = read_json(directory / "verified_ready_before_go.json", directory)
    need(canonical(verified.get("ready")) == canonical(ready), "ready_before_go_binding")
    check_job(verified.get("job"), pid)
    stdout = read_small(directory / "stdout.log", directory, 65536)
    stderr = read_small(directory / "stderr.log", directory, 65536)
    need(receipt.get("stdout_sha256") == sha(stdout) and receipt.get("stderr_sha256") == sha(stderr), "process_log_digest")
    lines = stdout.splitlines(keepends=True)
    need(len(lines) == 2 and all(line.endswith(b"\n") and len(line) <= 16384 for line in lines), "stdout_protocol_layout")
    need(canonical(parse_json(lines[0])) == canonical(ready), "stdout_ready_binding")
    complete_line = parse_json(lines[1])
    observations, _ = read_json(directory / "resource_observations.json", directory, 1048576)
    need(isinstance(observations, list) and 1 <= len(observations) <= 256, "resource_observations_missing")
    observed_process = False
    for item in observations:
        need(finite_nonnegative(item.get("elapsed_seconds")) and item["elapsed_seconds"] < 10, "observation_deadline")
        resources = item.get("resources")
        need(snapshot_valid(resources) and positive_int(resources.get("physical_available_bytes"))
             and resources["physical_available_bytes"] >= 536870912
             and resources["system_commit_headroom_bytes"] >= 536870912, "observation_emergency_resource")
        process = item.get("process", {})
        need(process.get("pid") == pid and process.get("status") in ("observed", "unavailable"), "observation_pid")
        if process["status"] == "observed":
            observed_process = True
            need(type(process.get("private_commit_bytes")) is int and 0 <= process["private_commit_bytes"] <= 536870912,
                 "observed_process_commit_cap")
    need(observed_process, "no_observed_owned_process")
    native = directory / "native_frames"
    exact_directory(native, NATIVE_FILES, directory)
    total_bytes = sum(p.stat().st_size for p in native.iterdir())
    need(total_bytes <= MAX_NATIVE_BYTES, "native_total_byte_quota")
    report, report_raw = read_json(native / "native3_result.json", directory, 16384)
    fixed = dict(schema_version=1, scope_id=SCOPE, status="complete_native3_source_bound",
                 source_rehashed=False, source_pixel_format="yuv420p", output_pixel_format="rgb24",
                 native_width_height=[720, 480], audio_streams_decoded=0, hwaccel=None, decoder_threads=1,
                 model_imported=False, numpy_or_Pillow_API_used=False, display_frames_checked=601,
                 prior_pixel_digest_missing_ordinals=[574], physical_AV_alignment_verified=False,
                 target_speaker_ROI_verified=False, face_extent_verified=False, visual_trained_parent_bound=False)
    for key, value in fixed.items():
        need(key in report and type(report[key]) is type(value) and report[key] == value, "native_report_contract", key)
    need(canonical(report.get("handshake")) == canonical(ready) and report.get("source") == request["source"]
         and report.get("output_directory") == request["output_directory"] and report.get("targets") == list(ORDINALS),
         "native_report_request_binding")
    need(finite_nonnegative(report.get("elapsed_seconds")) and report["elapsed_seconds"] < 10, "native_report_deadline")
    returned = report.get("decoder_frames_returned")
    need(type(returned) is int and 601 <= returned <= 605
         and report.get("returned_but_not_checked_after_last_target") == returned - 601, "native_report_display_count")
    expected_stat = {k: request["source"][k] for k in ("size_bytes", "mtime_ns")}
    need(report.get("source_stat_before") == report.get("source_stat_after") == expected_stat, "native_report_source_stat")
    expected_evidence = [dict(role=role, path=entry[0], bytes=entry[1], sha256=entry[2]) for role, entry in SMALL_EVIDENCE.items()]
    need(canonical(report.get("small_evidence")) == canonical(expected_evidence), "native_report_small_pins")
    need(report.get("av_version") == "19.0.2" and report.get("av_source") == str(root /
         "control_web/.local/iemocap_avi_probe_venv_20261104R1/Lib/site-packages/av/__init__.py"), "native_report_decoder")
    versions = report.get("av_library_versions")
    need(isinstance(versions, dict) and {"libavutil", "libavcodec", "libavformat", "libswscale"} <= set(versions)
         and all(isinstance(v, list) and len(v) == 3 and all(type(x) is int and x >= 0 for x in v) for v in versions.values()),
         "native_report_library_versions")
    encoding = report.get("PNG_encoding", {})
    need(all(type(encoding.get(k)) is type(v) and encoding[k] == v for k, v in
         dict(implementation="standard_library", bit_depth=8, color_type=2, filter_type=0, interlace=0,
              zlib_level=6, overlay_added=False).items()), "native_report_PNG_encoding")
    need(all(isinstance(encoding.get(k), str) and encoding[k] for k in
         ("zlib_build_version", "zlib_runtime_version", "RGB_conversion")), "native_report_PNG_versions")
    rows = report.get("frames")
    need(isinstance(rows, list) and len(rows) == 3, "native_report_frame_count")
    validated = []
    png_bytes = 0
    for row, ordinal in zip(rows, ORDINALS):
        name = "native_display_%06d.png" % ordinal
        need(type(row.get("display_ordinal")) is int and row["display_ordinal"] == ordinal
             and row.get("path") == name, "native_frame_path_or_order")
        need(type(row.get("width")) is int and row["width"] == 720 and type(row.get("height")) is int
             and row["height"] == 480, "native_frame_geometry")
        expected = YUV[ordinal]
        need(hex64(row.get("source_YUV_sha256")) and row.get("prior_source_YUV_sha256") == expected
             and row.get("prior_YUV_verified") is (expected is not None), "native_frame_prior_YUV")
        if expected is not None:
            need(row["source_YUV_sha256"] == expected and row.get("pixel_evidence_status") == "prior_YUV_equal", "native_frame_YUV_equality")
        else:
            need(row.get("pixel_evidence_status") == "new_pixels_with_pinned_timeline_binding_only", "native574_not_prior_verified")
        need(row.get("coded_VOP_clock") == ordinal * 1000 and row.get("original_decoder_pts") == CLOCK[ordinal][0]
             and row.get("picture_type") == CLOCK[ordinal][1]
             and row.get("source_time_rational_s") == str(Fraction(ordinal * 100, 2997)), "native_frame_clock_binding")
        png = read_small(native / name, directory, MAX_NATIVE_BYTES)
        need(type(row.get("png_bytes")) is int and row["png_bytes"] == len(png)
             and row.get("png_sha256") == sha(png), "native_PNG_digest_or_bytes", name)
        decoded = parse_native_png(png)
        png_bytes += len(png)
        validated.append(dict(display_ordinal=ordinal, path=name, png_sha256=sha(png), png_bytes=len(png),
                              producer_reported_prior_YUV_equal=expected is not None, PNG=decoded))
    need(report.get("PNG_output_bytes") == png_bytes and png_bytes + len(report_raw) == total_bytes, "native_output_byte_accounting")
    expected_complete = dict(event="complete", pid=pid, status="complete_native3_source_bound", frames=3,
                             output_directory=request["output_directory"], total_worker_output_bytes=total_bytes, error=None)
    need(canonical(complete_line) == canonical(expected_complete), "stdout_complete_binding")
    return dict(native_total_output_bytes=total_bytes, PNG_total_bytes=png_bytes, result_JSON_bytes=len(report_raw),
                frames=validated, request_sha256=request_sha, worker_pid=pid,
                stderr_bytes=len(stderr), receipt_log_digests_verified=True,
                verification_method="producer_report_binding_and_saved_PNG_integrity",
                independent_source_YUV_recomputed=False,
                source_YUV_comparison_basis="registered producer code, pinned prior anchors, producer report and recorded process supervision chain")


def read_run(directory: Path, *, root: Path = ROOT) -> dict:
    directory, root = Path(directory).absolute(), Path(root).absolute()
    result = dict(schema_version=1, component="F002_NATIVE3_READBACK_V1", run_directory=str(directory),
                  status="rejected", accepted=False, failures=[], coverage=coverage(False), claims=scientific_claims(),
                  source_AVI_opened=False, decoder_or_model_imported=False,
                  verification_scope="producer_report_binding_and_saved_PNG_integrity",
                  verification_limits="No historical OS re-observation, independent source decode or YUV recomputation; RGB PNG cannot invert original YUV.")
    try:
        need(directory.resolve().is_relative_to((root / "artifacts/interpretability").resolve()), "run_path_escape")
        safe_path(directory, root, directory=True)
        request, request_sha, source_receipts = validate_request(directory, root)
        admission, _ = read_json(directory / "admission.json", directory)
        decision = validate_admission(admission, request_sha)
        receipt, _ = read_json(directory / "process_receipt.json", directory)
        need(isinstance(receipt, dict), "process_receipt_shape")
        result.update(request_sha256=request_sha, source6=source_receipts)
        if receipt.get("status") == "deferred_resources":
            exact_directory(directory, BASE_FILES, directory)
            need(decision["admitted_by_numerical_preflight"] is False
                 and canonical(receipt.get("decision")) == canonical(decision), "deferred_decision_binding")
            for key, value in dict(worker_spawned=False, worker_reaped=True, actual_native_frames_decoded=0, actual_model_calls=0).items():
                need(type(receipt.get(key)) is type(value) and receipt[key] == value, "deferred_false_execution", key)
            result.update(status="not_executed_resource_deferred", accepted=False,
                          execution_state="zero_worker_zero_native_frames", resource_reasons=decision["reasons"])
        else:
            detail = validate_complete(directory, root, request, request_sha, receipt, admission)
            result.update(status="accepted_native3_artifacts", accepted=True, execution_state="completed_and_reaped_artifact_consistency_verified",
                          details=detail, coverage=coverage(True))
    except (Rejected, OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, struct.error, OverflowError) as error:
        result["failures"].append(dict(code=getattr(error, "code", type(error).__name__), detail=str(error)[:1024]))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = read_run(args.run)
    encoded = canonical(result) + b"\n"
    if args.output is not None:
        output = args.output.absolute()
        need(output.resolve().is_relative_to((ROOT / "artifacts/interpretability").resolve())
             and not output.resolve().is_relative_to(args.run.resolve()), "readback_output_path")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as file: file.write(encoded)
    print(encoded.decode().rstrip())
    return 2 if result["status"] == "rejected" else 0


if __name__ == "__main__":
    raise SystemExit(main())
