"""Finite native F002 decoder worker; its supervisor owns the Windows Job.

Before a bound ready/go exchange this file imports only the standard library,
reads only its request and its own source, and neither opens media nor imports av.
The source AVI is NOT rehashed. Two prior YUV anchors are checked; ordinal574
has no prior pixel digest and is explicitly a newly observed, timeline-bound image.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import time
import zlib

ROOT = Path(__file__).resolve().parents[2]
SCOPE_ID = "F002_NATIVE3_CPU_V1"
WORKER_RELATIVE = "analysis/interpretability/f002_native3_worker.py"
SOURCE_RELATIVE = "control_web/.local/iemocap_crop_capacity_probe_20261104R1/source_cache/Ses03F_impro01.avi"
SOURCE_MEMBER = "IEMOCAP_full_release/Session3/dialog/avi/DivX/Ses03F_impro01.avi"
SOURCE_SHA256 = "759fd0a92008813403e86fcb8f70ac1e536be7ad9f73a69ec06551f762245b63"
TARGETS = (548, 574, 600)
PRIOR_YUV = {
    548: "44c3c72dc86d3e7b132e7cff19e6d5a10870934875d5a3a9ad81c3dc431fa8a2",
    574: None,
    600: "0a17ce0d6cc6a532ba0de85c8fefaefbbf21b971dd6fcfeca4ed8ea3cbd3213d",
}
EVIDENCE = {
    "timeline": ("control_web/.local/iemocap_divx_presentation_all_20261104R1/Ses03F_impro01_timeline.json.gz",
                 "6a0b9dddb48365efd72267aa027738ed5b3fbb5ee85010309657ab48268bafdc"),
    "extraction": ("control_web/.local/iemocap_crop_capacity_probe_20261104R1/source_frame_extraction.json",
                   "e480b054c6005c16b89bbfb528359fc0eefa87d378269f97d57a2023e96895bb"),
    "source_manifest": ("control_web/.local/iemocap_crop_capacity_probe_20261104R1/source_cache_manifest.json",
                        "cee6654cb821a0fd756a83b20cab2141a15c67d96584d3d9deab29820ec7f9d0"),
}
MAX_REQUEST_BYTES = 128 * 1024
MAX_HANDSHAKE_BYTES = 16 * 1024
MAX_OUTPUT_BYTES = 5 * 1024 ** 2
REPORT_RESERVE_BYTES = 16 * 1024
CONFIG_RELATIVE = "configs/interpretability_f002_native3_v1.json"


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def canonical(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8") + b"\n"


def hex64(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_resource_policy(policy: dict) -> None:
    require(isinstance(policy, dict), "frozen resource policy required")
    expected = dict(schema_version=1, scope_id=SCOPE_ID, sample_id="Ses03F_impro01_F002",
                    target_display_ordinals=list(TARGETS), native_width_height=[720, 480],
                    maximum_worker_seconds=10, maximum_process_commit_bytes=536870912,
                    maximum_active_processes=1, kill_on_job_close=True,
                    minimum_available_physical_bytes=1610612736,
                    minimum_system_commit_headroom_bytes=1073741824,
                    emergency_available_physical_bytes=536870912,
                    emergency_system_commit_headroom_bytes=536870912,
                    maximum_total_output_bytes=MAX_OUTPUT_BYTES, decoder_threads=1,
                    av_version="19.0.2", hardware_acceleration=None, audio_decode=False,
                    model_or_GPU_calls=0, source_rehash=False)
    for key, value in expected.items():
        require(key in policy and type(policy[key]) is type(value) and policy[key] == value,
                "frozen policy differs: " + key)
    require(isinstance(policy.get("claims"), dict) and all(v is False for v in policy["claims"].values()),
            "policy scientific claims must remain false")


def validate_request(value: dict, worker_sha256: str, root: Path = ROOT) -> dict:
    """Validate the required subset; supervisor-specific additional fields survive."""
    require(isinstance(value, dict), "request must be an object")
    require(type(value.get("schema_version")) is int and value["schema_version"] == 1,
            "unsupported request schema")
    require(value.get("scope_id") == SCOPE_ID, "wrong scope")
    require(type(value.get("supervisor_pid")) is int and value["supervisor_pid"] > 0,
            "invalid supervisor pid")
    require(value.get("worker_entrypoint") == str((root / WORKER_RELATIVE).resolve()), "wrong worker source path")
    require(hex64(worker_sha256) and value.get("worker_sha256") == worker_sha256, "worker source digest differs")
    source = value.get("source")
    require(isinstance(source, dict), "source object required")
    require(source.get("path") == str((root / SOURCE_RELATIVE).resolve()), "source outside fixed AVI")
    require(type(source.get("size_bytes")) is int and source["size_bytes"] == 15035094, "source size differs")
    require(type(source.get("mtime_ns")) is int and source["mtime_ns"] > 0, "source mtime required")
    require(source.get("prior_verified_sha256") == SOURCE_SHA256, "prior source identity differs")
    targets = value.get("targets")
    require(isinstance(targets, list) and len(targets) == 3, "exactly three targets required")
    for target, ordinal in zip(targets, TARGETS):
        require(isinstance(target, dict) and type(target.get("display_ordinal")) is int
                and target["display_ordinal"] == ordinal, "target order differs")
        require(target.get("width") == 720 and type(target.get("width")) is int
                and target.get("height") == 480 and type(target.get("height")) is int, "native geometry differs")
        require(target.get("pixel_format") == "yuv420p", "expected native yuv420p")
        require("source_YUV_sha256" in target and target["source_YUV_sha256"] == PRIOR_YUV[ordinal],
                "prior pixel evidence differs; ordinal574 must stay null")
    for key, expected in (("maximum_total_output_bytes", MAX_OUTPUT_BYTES), ("decoder_threads", 1),
                          ("maximum_process_commit_bytes", 512 * 1024 ** 2),
                          ("maximum_worker_seconds", 10), ("maximum_active_processes", 1)):
        require(type(value.get(key)) is int and value[key] == expected, "scope limit differs: " + key)
    require(value.get("av_version") == "19.0.2", "decoder version differs")
    validate_resource_policy(value.get("resource_policy"))
    require(hex64(value.get("config_sha256")), "config digest required")
    for key in ("maximum_worker_seconds", "maximum_process_commit_bytes", "maximum_active_processes",
                "maximum_total_output_bytes", "decoder_threads", "av_version"):
        require(value[key] == value["resource_policy"][key], "request/policy limit mismatch: " + key)
    output = Path(value.get("output_directory", ""))
    require(output.is_absolute(), "absolute output directory required")
    resolved = output.resolve()
    base = (root / "artifacts/interpretability").resolve()
    require(resolved.is_relative_to(base) and resolved != base and str(output) == str(resolved),
            "output outside independent artifacts or noncanonical")
    require(not resolved.exists(), "output directory already exists; no overwrite")
    return value


def ready_message(request: dict, request_sha256: str, worker_sha256: str, nonce: str,
                  pid: int, parent_pid: int, environment_nonce: str | None) -> dict:
    require(isinstance(nonce, str) and 16 <= len(nonce) <= 256 and nonce == environment_nonce,
            "environment nonce mismatch")
    require(request["supervisor_pid"] == parent_pid, "supervisor is not the process parent")
    require(hex64(request_sha256) and hex64(worker_sha256), "handshake source digest required")
    return dict(event="ready", pid=pid, supervisor_pid=parent_pid, nonce=nonce,
                request_sha256=request_sha256, worker_sha256=worker_sha256)


def verify_go(raw: bytes, ready: dict) -> dict:
    require(isinstance(raw, bytes) and 0 < len(raw) <= MAX_HANDSHAKE_BYTES and raw.endswith(b"\n"),
            "bounded complete newline-terminated go required")
    go = json.loads(raw)
    require(isinstance(go, dict), "go must be an object")
    expected = dict(ready, event="go")
    require(all(go.get(key) == value and type(go.get(key)) is type(value) for key, value in expected.items()),
            "go pid/parent/nonce/request/source binding differs")
    return go


def checked_small_json(root: Path, role: str) -> tuple[dict | list, dict]:
    relative, expected = EVIDENCE[role]
    path = root / relative
    require(path.stat().st_size <= 3 * 1024 ** 2, "small evidence exceeds size cap")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, "evidence digest differs: " + role)
    if role == "timeline":
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as compressed:
            payload = compressed.read(3 * 1024 ** 2 + 1)
        require(len(payload) <= 3 * 1024 ** 2, "expanded timeline exceeds size cap")
    else:
        payload = raw
    return json.loads(payload), dict(role=role, path=relative, bytes=len(raw), sha256=expected)


def load_evidence(request: dict, root: Path = ROOT) -> tuple[list[dict], list[dict]]:
    config_path = root / CONFIG_RELATIVE
    require(config_path.stat().st_size <= 65536, "config exceeds byte cap")
    config_raw = config_path.read_bytes()
    require(hashlib.sha256(config_raw).hexdigest() == request["config_sha256"]
            and json.loads(config_raw) == request["resource_policy"], "frozen config/policy identity differs")
    validate_resource_policy(request["resource_policy"])
    timeline, timeline_receipt = checked_small_json(root, "timeline")
    extraction, extraction_receipt = checked_small_json(root, "extraction")
    manifest, manifest_receipt = checked_small_json(root, "source_manifest")
    require(timeline["member"] == SOURCE_MEMBER and timeline["source_sha256"] == SOURCE_SHA256,
            "timeline source differs")
    frames = timeline["frames"]
    require(len(frames) > 600, "timeline ends before last target")
    for ordinal, frame in enumerate(frames[:601]):
        require(frame["decoded_ordinal"] == ordinal and frame["coded_VOP_clock"] == ordinal * 1000,
                "display/coded timeline order differs")
        require(Fraction(frame["relative_AVI_time_numerator"], frame["relative_AVI_time_denominator"])
                == Fraction(ordinal * 100, 2997), "display time differs from coded reference")
    original = next(row for row in extraction if row["dialog"] == "Ses03F_impro01")
    require(original["source_sha256"] == SOURCE_SHA256, "old extraction source differs")
    old_pixels = {row["ordinal"]: row for row in original["frames"]}
    for target in request["targets"]:
        ordinal = target["display_ordinal"]
        reference = frames[ordinal]
        for key, ref_key in (("coded_VOP_clock", "coded_VOP_clock"), ("decoder_pts", "decoder_original_pts")):
            if key in target:
                require(target[key] == reference[ref_key], "request clock evidence differs: " + key)
        if PRIOR_YUV[ordinal] is None:
            require(ordinal not in old_pixels, "new prior pixel evidence needs a new frozen worker")
        else:
            old = old_pixels[ordinal]
            require(old["pixel_YUV_sha256"] == PRIOR_YUV[ordinal]
                    and old["source_pts"] == reference["decoder_original_pts"]
                    and old["coded_VOP_clock"] == reference["coded_VOP_clock"], "old pixel/clock evidence differs")
    cached = manifest["files"][SOURCE_MEMBER]
    require(cached["sha256"] == SOURCE_SHA256 and cached["bytes"] == request["source"]["size_bytes"],
            "source cache manifest differs")
    return frames, [timeline_receipt, extraction_receipt, manifest_receipt]


def validate_decoded_frame(frame, ordinal: int, reference: dict) -> None:
    require(not frame.is_corrupt, "corrupt decoded frame")
    require(frame.width == 720 and frame.height == 480 and frame.format.name == "yuv420p", "native frame format differs")
    # PTS is an integrity label only. Presentation time comes from the pinned
    # coded/display timeline, never from PTS or from a simple decoder count alone.
    require(reference["decoded_ordinal"] == ordinal and frame.pts == reference["decoder_original_pts"]
            and int(frame.pict_type) == reference["picture_type"], "decoded display order/PTS/picture type differs")


def source_yuv_sha256(frame) -> str:
    require(len(frame.planes) == 3, "three source YUV planes required")
    digest = hashlib.sha256()
    for plane, shape in zip(frame.planes, ((720, 480), (360, 240), (360, 240))):
        require((plane.width, plane.height) == shape and plane.line_size >= plane.width, "source plane geometry differs")
        data = memoryview(plane).cast("B")
        require(len(data) >= plane.line_size * plane.height, "short source plane")
        for y in range(plane.height):
            digest.update(data[y * plane.line_size:y * plane.line_size + plane.width])
    return digest.hexdigest()


def png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def encode_rgb_png(width: int, height: int, plane, line_size: int) -> bytes:
    """PNG RGB8/filter0; skip decoder row padding; no NumPy/Pillow."""
    require(type(width) is int and type(height) is int and 0 < width <= 720 and 0 < height <= 480,
            "PNG dimensions outside bounded native geometry")
    require(type(line_size) is int and line_size >= width * 3, "short RGB line stride")
    raw = memoryview(plane).cast("B")
    require(len(raw) >= line_size * height, "short RGB plane")
    scanlines = bytearray()
    for y in range(height):
        scanlines.append(0)
        scanlines.extend(raw[y * line_size:y * line_size + width * 3])
    return (b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + png_chunk(b"IDAT", zlib.compress(scanlines, 6)) + png_chunk(b"IEND", b""))


def write_new_bounded(output: Path, name: str, payload: bytes, used: int,
                      reserve: int = REPORT_RESERVE_BYTES) -> int:
    require(Path(name).name == name and name not in ("", ".", ".."), "invalid output filename")
    require(used >= 0 and used + len(payload) + reserve <= MAX_OUTPUT_BYTES, "encoded output would exceed byte cap")
    with (output / name).open("xb") as file:
        file.write(payload)
    return used + len(payload)


def source_stat_matches(request: dict) -> dict:
    st = Path(request["source"]["path"]).stat()
    require(st.st_size == request["source"]["size_bytes"] and st.st_mtime_ns == request["source"]["mtime_ns"],
            "source size/mtime changed")
    return dict(size_bytes=st.st_size, mtime_ns=st.st_mtime_ns)


def run_after_go(request: dict, ready: dict, root: Path = ROOT) -> dict:
    started = time.monotonic()
    deadline = started + 9.0  # supervisor hard deadline10s remains authoritative
    output = Path(request["output_directory"])
    used = 0
    created_output = False
    rows = []
    report = dict(schema_version=1, scope_id=SCOPE_ID, status="failed", handshake=ready,
                  source=request["source"], output_directory=str(output), targets=list(TARGETS),
                  source_rehashed=False, source_pixel_format="yuv420p", output_pixel_format="rgb24",
                  native_width_height=[720, 480], audio_streams_decoded=0,
                  hwaccel=None, decoder_threads=1, model_imported=False,
                  numpy_or_Pillow_API_used=False, display_frames_checked=0, decoder_frames_returned=0,
                  prior_pixel_digest_missing_ordinals=[574], frames=rows,
                  physical_AV_alignment_verified=False, target_speaker_ROI_verified=False,
                  face_extent_verified=False, visual_trained_parent_bound=False)
    try:
        clock, evidence_receipts = load_evidence(request, root)
        report["small_evidence"] = evidence_receipts
        report["source_stat_before"] = source_stat_matches(request)
        require(not output.exists(), "output already exists at go")
        output.mkdir(parents=False, exist_ok=False)
        created_output = True
        import av  # deliberately after verified GO and source/evidence checks
        require(av.__version__ == request["av_version"], "installed av version differs")
        av_path = Path(av.__file__).resolve()
        expected_av = (root / "control_web/.local/iemocap_avi_probe_venv_20261104R1/Lib/site-packages/av").resolve()
        require(av_path.is_relative_to(expected_av), "decoder imported from unexpected environment")
        report["av_version"] = av.__version__
        report["av_source"] = str(av_path)
        report["av_library_versions"] = {name: list(version) for name, version in av.library_versions.items()}
        report["PNG_encoding"] = dict(implementation="standard_library", bit_depth=8, color_type=2,
                                      filter_type=0, interlace=0, zlib_level=6,
                                      zlib_build_version=zlib.ZLIB_VERSION,
                                      zlib_runtime_version=zlib.ZLIB_RUNTIME_VERSION,
                                      RGB_conversion="PyAV VideoFrame.reformat(format=rgb24), other conversion options unspecified",
                                      overlay_added=False)
        def finite():
            if time.monotonic() >= deadline:
                raise TimeoutError("cooperative native3 decode deadline")
        ordinal = 0
        with av.open(request["source"]["path"], mode="r", hwaccel=None) as container:
            require(len(container.streams.video) == 1, "one video stream required")
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            stream.codec_context.thread_type = "NONE"
            for packet in container.demux(stream):
                finite()
                if not packet.size:
                    continue
                decoded = packet.decode()
                report["decoder_frames_returned"] += len(decoded)
                for frame in decoded:
                    finite()
                    if ordinal > TARGETS[-1]:
                        break
                    validate_decoded_frame(frame, ordinal, clock[ordinal])
                    require(not stream.codec_context.is_hwaccel, "hardware decoder is forbidden")
                    report["display_frames_checked"] += 1
                    if ordinal in TARGETS:
                        native_sha = source_yuv_sha256(frame)
                        expected = PRIOR_YUV[ordinal]
                        require(expected is None or native_sha == expected, "source YUV digest differs at " + str(ordinal))
                        rgb = frame.reformat(format="rgb24")
                        require(len(rgb.planes) == 1, "packed RGB plane required")
                        png = encode_rgb_png(rgb.width, rgb.height, rgb.planes[0], rgb.planes[0].line_size)
                        name = "native_display_%06d.png" % ordinal
                        used = write_new_bounded(output, name, png, used)
                        ref = clock[ordinal]
                        rows.append(dict(display_ordinal=ordinal, path=name, width=720, height=480,
                                         source_YUV_sha256=native_sha, prior_source_YUV_sha256=expected,
                                         prior_YUV_verified=expected is not None,
                                         pixel_evidence_status="prior_YUV_equal" if expected is not None else "new_pixels_with_pinned_timeline_binding_only",
                                         coded_VOP_clock=ref["coded_VOP_clock"], original_decoder_pts=frame.pts,
                                         picture_type=int(frame.pict_type),
                                         source_time_rational_s=str(Fraction(ref["relative_AVI_time_numerator"], ref["relative_AVI_time_denominator"])),
                                         png_bytes=len(png), png_sha256=hashlib.sha256(png).hexdigest()))
                    ordinal += 1
                if ordinal > TARGETS[-1]:
                    break
        finite()
        require([r["display_ordinal"] for r in rows] == list(TARGETS) and report["display_frames_checked"] == 601,
                "incomplete three-frame decode or display order check")
        report["source_stat_after"] = source_stat_matches(request)
        report["returned_but_not_checked_after_last_target"] = report["decoder_frames_returned"] - report["display_frames_checked"]
        report["scan_contract"] = "sequential video packet decoding from start through packet emitting display600; source is not selected-compressed-frame-only IO"
        report["status"] = "complete_native3_source_bound"
    except Exception as error:
        report["error_type"] = type(error).__name__
        report["error"] = str(error)[:1024]
    report["elapsed_seconds"] = time.monotonic() - started
    report["PNG_output_bytes"] = used
    report["output_accounting"] = "PNG_output_bytes excludes this JSON; stdout total_worker_output_bytes includes every worker file"
    if created_output:
        payload = canonical(report)
        require(len(payload) <= REPORT_RESERVE_BYTES, "result exceeds reserved report size")
        used = write_new_bounded(output, "native3_result.json", payload, used, reserve=0)
    # Returned to stdout/supervisor only; no recursive self-size declaration.
    report["total_worker_output_bytes"] = used
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--request-sha256", required=True)
    parser.add_argument("--nonce", required=True)
    args = parser.parse_args()
    try:
        require(args.request.is_absolute() and args.request.resolve().is_relative_to((ROOT / "artifacts/interpretability").resolve()),
                "request outside independent artifacts")
        require(args.request.stat().st_size <= MAX_REQUEST_BYTES, "request exceeds byte cap")
        raw = args.request.read_bytes()
        require(hex64(args.request_sha256) and hashlib.sha256(raw).hexdigest() == args.request_sha256, "request digest differs")
        worker_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        request = validate_request(json.loads(raw), worker_sha)
        ready = ready_message(request, args.request_sha256, worker_sha, args.nonce, os.getpid(), os.getppid(),
                              os.environ.get("F002_NATIVE3_NONCE"))
        print(canonical(ready).decode("utf-8").rstrip(), flush=True)
        verify_go(sys.stdin.buffer.readline(MAX_HANDSHAKE_BYTES + 1), ready)
        result = run_after_go(request, ready)
        print(canonical(dict(event="complete" if result["status"] == "complete_native3_source_bound" else "failed",
                             pid=os.getpid(), status=result["status"], frames=len(result["frames"]),
                             output_directory=request["output_directory"],
                             total_worker_output_bytes=result["total_worker_output_bytes"],
                             error=result.get("error"))).decode("utf-8").rstrip(), flush=True)
        return 0 if result["status"] == "complete_native3_source_bound" else 2
    except Exception as error:
        print(canonical(dict(event="failed", pid=os.getpid(), error_type=type(error).__name__, error=str(error)[:1024])).decode("utf-8").rstrip(), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
