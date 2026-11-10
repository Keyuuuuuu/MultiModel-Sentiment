"""Missing14 consumer: registered producer chain and saved-PNG integrity only.

Reuses the frozen stdlib PNG codec/file/Job checks, never the old run consumer,
decoder or supervisor. The scope covers14/16 by itself; joining the previously
accepted548/600 requires a separate explicit readback join by the caller.
"""
from fractions import Fraction
from pathlib import Path

from . import f002_native14_protocol as P
from . import f002_native3_readback as C

ROOT = P.ROOT
CODEC_RELATIVE = "analysis/interpretability/f002_native3_readback.py"
CODEC_SHA256 = "920916a65d9429176e0d9f842e53b6d50e2a04cb386b5a9220e0d9bd37c019f7"
# Filled once after the new producer/supervisor closure is frozen; not caller supplied.
REGISTERED_SOURCE8_SHA = {
    "analysis/interpretability/f002_native14_scope.py": "3948ccfdb0d7f29df67c5204f4833ea48335220346b8609a6c54af71c98de82b",
    "analysis/interpretability/f002_native14_worker.py": "19059c0d29771453728eeeba544cebed244f59d0a7c006c60926659ba4dadbff",
    "analysis/interpretability/f002_native14_core.py": "64c556794add19a3598997deb53a029366fda45f769da6ef6cc468d4c7811453",
    "analysis/interpretability/f002_native14_protocol.py": "c0ee8c4399e2bed6683ea20e765107f1c12d67c8e79bf968edf0431e731d4dee",
    "configs/interpretability_f002_native14_v1.json": "ad646d8c8ac3a0375ba5a0adbcd03f8d5c0a7f79680e04f9e5f8e77c124fdb51",
    "analysis/interpretability/endpoint_cohort_cpu_scope.py": "52c1c2a7b8a9852c9ce6570a4e939026852d265f142526e62d14072d423b0bc9",
    "analysis/interpretability/windows_memory_job.py": "7cc5f042558541a08b7312ada6f068831e0b32681c9a963105cc3f29dd9dd815",
    "analysis/interpretability/f002_roi_native_admission.py": "94beb4e747c02915fa33f4af001c0be0039996b2f9ed0ad051d6f151c8463ac9"
}


def coverage(complete=False):
    return dict(old_frame_reference_count=16, old_frame_reference_ordinals=list(P.OLD16),
                planned_scope_old_frame_count=14, planned_scope_old_frame_ordinals=list(P.TARGETS),
                planned_scope_complement=[548, 600], actual_scope_old_frame_count=14 if complete else 0,
                actual_scope_old_frame_ordinals=list(P.TARGETS) if complete else [],
                actual_scope_remaining_old_frame_count=2 if complete else 16,
                native3_old_frame_complement=[548, 600], native3_extra_frame_not_counted=574,
                cross_scope_union_verified=False,
                union_requirement="Explicitly join accepted native3 OLD16 anchors548/600 with this accepted14; this consumer does not reread old cases.")


def request_binding(directory, root):
    codec_raw = C.read_small(root / CODEC_RELATIVE, root, 65536)
    C.need(C.sha(codec_raw) == CODEC_SHA256, "codec_source_changed")
    request, raw = C.read_json(directory / "request.json", directory, 65536)
    C.need(isinstance(request, dict) and type(request.get("schema_version")) is int
           and request["schema_version"] == 1 and request.get("scope_id") == P.SCOPE_ID
           and C.positive_int(request.get("supervisor_pid")), "native14_request_schema")
    C.need(request.get("source_sha256") == REGISTERED_SOURCE8_SHA
           and set(REGISTERED_SOURCE8_SHA) == set(P.SOURCE_FILES), "unregistered_native14_source8")
    for relative, expected in REGISTERED_SOURCE8_SHA.items():
        C.need(C.sha(C.read_small(root / relative, root, 1048576)) == expected, "native14_source_digest", relative)
    C.need(request.get("worker_entrypoint") == str(root / P.WORKER_RELATIVE)
           and request.get("worker_sha256") == REGISTERED_SOURCE8_SHA[P.WORKER_RELATIVE], "native14_worker_binding")
    config = C.read_small(root / P.CONFIG_RELATIVE, root, 65536)
    C.need(request.get("config_sha256") == REGISTERED_SOURCE8_SHA[P.CONFIG_RELATIVE]
           and C.canonical(C.parse_json(config)) == C.canonical(request.get("resource_policy"))
           == C.canonical(P.expected_policy()), "native14_config_binding")
    for key in ("maximum_total_output_bytes", "maximum_process_commit_bytes", "maximum_worker_seconds",
                "maximum_active_processes", "decoder_threads", "av_version"):
        expected = P.expected_policy()[key]
        C.need(type(request.get(key)) is type(expected) and request[key] == expected, "native14_request_limit", key)
    C.need(C.canonical(request.get("targets")) == C.canonical(P.expected_targets()), "native14_targets_or_prior_YUV")
    source = request.get("source", {})
    C.need(source.get("path") == str(root / P.SOURCE_RELATIVE) and source.get("prior_verified_sha256") == P.SOURCE_SHA256
           and type(source.get("size_bytes")) is int and source["size_bytes"] == 15035094
           and C.positive_int(source.get("mtime_ns")), "native14_source_binding")
    C.need(request.get("output_directory") == str(directory / "native_frames"), "native14_output_path")
    C.need(isinstance(request.get("python_executable"), str) and Path(request["python_executable"]).is_absolute()
           and request.get("supervisor_base_python_executable") == request["python_executable"]
           and C.hex64(request.get("python_executable_sha256"))
           and request.get("supervisor_base_python_sha256") == request["python_executable_sha256"], "native14_interpreter_binding")
    C.need(request.get("decoder_environment_site") == str(root / "control_web/.local/iemocap_avi_probe_venv_20261104R1/Lib/site-packages"),
           "native14_decoder_site")
    return request, C.sha(raw)


def supervision(directory, request, request_sha, receipt, admission):
    C.exact_directory(directory, C.COMPLETE_FILES, directory)
    C.need(admission["decision"]["admitted_by_numerical_preflight"] is True and C.snapshot_valid(admission["snapshot"]),
           "native14_complete_without_admission")
    fixed = dict(schema_version=1, scope_id=P.SCOPE_ID, status="completed_process_only", worker_spawned=True,
                 worker_reaped=True, exit_code=0, termination_reason=None, ready_verified=True, actual_model_calls=0,
                 source_fresh_full_SHA_performed=False,
                 subprocess_success_is_not_ROI_identity_or_AV_or_visual_parent_verification=True)
    for key, expected in fixed.items():
        C.need(type(receipt.get(key)) is type(expected) and receipt[key] == expected, "native14_process_receipt", key)
    C.need(receipt.get("request_sha256") == request_sha and C.positive_int(receipt.get("worker_pid")), "native14_process_binding")
    C.need(C.finite_nonnegative(receipt.get("elapsed_seconds")) and receipt["elapsed_seconds"] <= 10, "native14_process_deadline")
    pid = receipt["worker_pid"]; C.check_job(receipt.get("job"), pid)
    claim, _ = C.read_json(directory / "supervisor_claim.json", directory)
    nonce = claim.get("nonce")
    C.need(isinstance(nonce, str) and len(nonce) == 64 and all(x in "0123456789abcdef" for x in nonce), "native14_nonce")
    ready = dict(event="ready", pid=pid, supervisor_pid=request["supervisor_pid"], nonce=nonce,
                 request_sha256=request_sha, worker_sha256=request["worker_sha256"])
    command = [request["python_executable"], "-S", "-u", request["worker_entrypoint"], "--request", str(directory / "request.json"),
               "--request-sha256", request_sha, "--nonce", nonce]
    C.need(claim.get("request_sha256") == request_sha and claim.get("supervisor_pid") == request["supervisor_pid"]
           and claim.get("command") == command and claim.get("heavy_imports") is False, "native14_supervisor_claim")
    env = claim.get("environment", {})
    C.need(all(env.get(k) == v for k, v in {"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}.items()), "native14_environment")
    assigned, _ = C.read_json(directory / "job_assigned.json", directory); C.check_job(assigned, pid)
    verified, _ = C.read_json(directory / "verified_ready_before_go.json", directory)
    C.need(C.canonical(verified.get("ready")) == C.canonical(ready), "native14_ready_before_go")
    C.check_job(verified.get("job"), pid)
    stdout = C.read_small(directory / "stdout.log", directory, 65536)
    stderr = C.read_small(directory / "stderr.log", directory, 65536)
    C.need(receipt.get("stdout_sha256") == C.sha(stdout) and receipt.get("stderr_sha256") == C.sha(stderr), "native14_log_digest")
    lines = stdout.splitlines(keepends=True)
    C.need(len(lines) == 2 and all(x.endswith(b"\n") and len(x) <= 16384 for x in lines), "native14_stdout_protocol")
    C.need(C.canonical(C.parse_json(lines[0])) == C.canonical(ready), "native14_stdout_ready")
    observations, _ = C.read_json(directory / "resource_observations.json", directory, 1048576)
    C.need(isinstance(observations, list) and 1 <= len(observations) <= 256, "native14_resource_trace")
    seen = False
    for obs in observations:
        resources, process = obs.get("resources"), obs.get("process", {})
        C.need(C.finite_nonnegative(obs.get("elapsed_seconds")) and obs["elapsed_seconds"] < 10
               and C.snapshot_valid(resources) and C.positive_int(resources.get("physical_available_bytes"))
               and resources["physical_available_bytes"] >= 536870912 and resources["system_commit_headroom_bytes"] >= 536870912,
               "native14_resource_or_deadline")
        C.need(process.get("pid") == pid and process.get("status") in ("observed", "unavailable"), "native14_observed_pid")
        if process["status"] == "observed":
            seen = True
            C.need(type(process.get("private_commit_bytes")) is int and 0 <= process["private_commit_bytes"] <= 536870912,
                   "native14_process_commit")
    C.need(seen, "native14_no_observed_process")
    return ready, C.parse_json(lines[1])


def native_outputs(directory, root, request, ready, completion):
    native = directory / "native_frames"
    names = {"native_display_%06d.png" % n for n in P.TARGETS} | {P.RESULT_FILENAME}
    C.exact_directory(native, names, directory)
    total = sum(path.stat().st_size for path in native.iterdir())
    C.need(total <= P.MAX_OUTPUT_BYTES, "native14_total_quota")
    report, report_raw = C.read_json(native / P.RESULT_FILENAME, directory, P.REPORT_RESERVE_BYTES)
    fixed = dict(schema_version=1, scope_id=P.SCOPE_ID, status="complete_native14_source_bound", source_rehashed=False,
                 source_pixel_format="yuv420p", output_pixel_format="rgb24", native_width_height=[720, 480],
                 audio_streams_decoded=0, hwaccel=None, decoder_threads=1, model_imported=False, numpy_or_Pillow_API_used=False,
                 display_frames_checked=597, prior_pixel_digest_missing_ordinals=[], physical_AV_alignment_verified=False,
                 target_speaker_ROI_verified=False, face_extent_verified=False, visual_trained_parent_bound=False,
                 planned_old16_scope_coverage_count=14, old16_scope_coverage_count=14,
                 old16_scope_remaining_ordinals=[548, 600], native3_outputs_not_repeated=[548, 574, 600])
    for key, expected in fixed.items():
        C.need(key in report and type(report[key]) is type(expected) and report[key] == expected, "native14_report_contract", key)
    C.need(C.canonical(report.get("handshake")) == C.canonical(ready) and report.get("source") == request["source"]
           and report.get("output_directory") == request["output_directory"] and report.get("targets") == list(P.TARGETS),
           "native14_report_binding")
    C.need(C.finite_nonnegative(report.get("elapsed_seconds")) and report["elapsed_seconds"] < 10, "native14_report_deadline")
    returned = report.get("decoder_frames_returned")
    C.need(type(returned) is int and 597 <= returned <= 601
           and report.get("returned_but_not_checked_after_last_target") == returned - 597, "native14_display_count")
    stat = {k: request["source"][k] for k in ("size_bytes", "mtime_ns")}
    C.need(report.get("source_stat_before") == report.get("source_stat_after") == stat, "native14_source_stat")
    evidence = [dict(role=k, path=v[0], bytes=v[1], sha256=v[2]) for k, v in P.EVIDENCE.items()]
    C.need(C.canonical(report.get("small_evidence")) == C.canonical(evidence), "native14_small_evidence")
    C.need(report.get("av_version") == "19.0.2" and report.get("av_source") == str(root /
           "control_web/.local/iemocap_avi_probe_venv_20261104R1/Lib/site-packages/av/__init__.py"), "native14_decoder")
    versions = report.get("av_library_versions")
    C.need(isinstance(versions, dict) and {"libavutil", "libavcodec", "libavformat", "libswscale"} <= set(versions)
           and all(isinstance(v, list) and len(v) == 3 and all(type(x) is int and x >= 0 for x in v) for v in versions.values()),
           "native14_library_versions")
    flags = report.get("PNG_encoding", {})
    C.need(all(type(flags.get(k)) is type(v) and flags[k] == v for k, v in dict(implementation="standard_library", bit_depth=8,
           color_type=2, filter_type=0, interlace=0, zlib_level=6, overlay_added=False).items())
           and all(isinstance(flags.get(k), str) and flags[k] for k in ("zlib_build_version", "zlib_runtime_version", "RGB_conversion")),
           "native14_PNG_flags")
    rows = report.get("frames")
    C.need(isinstance(rows, list) and len(rows) == 14, "native14_frame_count")
    validated, png_bytes = [], 0
    for row, ordinal in zip(rows, P.TARGETS):
        name = "native_display_%06d.png" % ordinal
        C.need(type(row.get("display_ordinal")) is int and row["display_ordinal"] == ordinal
               and row.get("path") == name and type(row.get("width")) is int and row["width"] == 720
               and type(row.get("height")) is int and row["height"] == 480, "native14_frame_path_geometry")
        C.need(row.get("source_YUV_sha256") == row.get("prior_source_YUV_sha256") == P.PRIOR_YUV[ordinal]
               and row.get("prior_YUV_verified") is True and row.get("pixel_evidence_status") == "prior_YUV_equal", "native14_prior_YUV")
        C.need(row.get("coded_VOP_clock") == ordinal * 1000 and row.get("original_decoder_pts") == P.CLOCK[ordinal][0]
               and row.get("picture_type") == P.CLOCK[ordinal][1]
               and row.get("source_time_rational_s") == str(Fraction(ordinal * 100, 2997)), "native14_clock")
        raw = C.read_small(native / name, directory, P.MAX_OUTPUT_BYTES)
        C.need(type(row.get("png_bytes")) is int and row["png_bytes"] == len(raw) and row.get("png_sha256") == C.sha(raw), "native14_PNG_digest")
        decoded = C.parse_native_png(raw); png_bytes += len(raw)
        validated.append(dict(display_ordinal=ordinal, path=name, png_sha256=C.sha(raw), png_bytes=len(raw),
                              producer_reported_prior_YUV_equal=True, PNG=decoded))
    C.need(report.get("PNG_output_bytes") == png_bytes and png_bytes + len(report_raw) == total, "native14_byte_accounting")
    expected = dict(event="complete", pid=ready["pid"], status="complete_native14_source_bound", frames=14,
                    output_directory=request["output_directory"], total_worker_output_bytes=total, error=None)
    C.need(C.canonical(completion) == C.canonical(expected), "native14_stdout_complete")
    return dict(frames=validated, native_total_output_bytes=total, PNG_total_bytes=png_bytes,
                result_JSON_bytes=len(report_raw), independent_source_YUV_recomputed=False)


def read_run(directory, *, root=ROOT):
    directory, root = Path(directory).absolute(), Path(root).absolute()
    result = dict(schema_version=1, component="F002_NATIVE14_READBACK_V1", run_directory=str(directory), status="rejected", accepted=False,
                  failures=[], coverage=coverage(), claims=C.scientific_claims(), source_AVI_opened=False,
                  decoder_or_model_imported=False, verification_scope="producer_report_binding_and_saved_PNG_integrity",
                  verification_limits="No historical OS re-observation, independent AVI/YUV decode, ROI certification, or cross-scope union.")
    try:
        C.need(directory.resolve().is_relative_to((root / "artifacts/interpretability").resolve()), "native14_run_path")
        C.safe_path(directory, root, directory=True)
        request, request_sha = request_binding(directory, root)
        admission, _ = C.read_json(directory / "admission.json", directory)
        decision = C.validate_admission(admission, request_sha)
        receipt, _ = C.read_json(directory / "process_receipt.json", directory)
        result["request_sha256"] = request_sha
        if receipt.get("status") == "deferred_resources":
            C.exact_directory(directory, C.BASE_FILES, directory)
            C.need(decision["admitted_by_numerical_preflight"] is False
                   and C.canonical(receipt.get("decision")) == C.canonical(decision), "native14_deferred_decision")
            for key, expected in dict(worker_spawned=False, worker_reaped=True, actual_native_frames_decoded=0, actual_model_calls=0).items():
                C.need(type(receipt.get(key)) is type(expected) and receipt[key] == expected, "native14_deferred_false_execution", key)
            result.update(status="not_executed_resource_deferred", resource_reasons=decision["reasons"])
        else:
            ready, completion = supervision(directory, request, request_sha, receipt, admission)
            detail = native_outputs(directory, root, request, ready, completion)
            result.update(status="accepted_native14_artifacts", accepted=True, details=detail, coverage=coverage(True))
    except (C.Rejected, OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError) as error:
        result["failures"].append(dict(code=getattr(error, "code", type(error).__name__), detail=str(error)[:1024]))
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True); parser.add_argument("--output", type=Path)
    args = parser.parse_args(); result = read_run(args.run); raw = C.canonical(result) + b"\n"
    if args.output is not None:
        output = args.output.absolute()
        C.need(output.resolve().is_relative_to((ROOT / "artifacts/interpretability").resolve())
               and not output.resolve().is_relative_to(args.run.resolve()), "native14_readback_output")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as file: file.write(raw)
    print(raw.decode().rstrip())
    return 2 if result["status"] == "rejected" else 0


if __name__ == "__main__":
    raise SystemExit(main())
