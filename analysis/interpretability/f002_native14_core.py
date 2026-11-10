"""New configurable finite decoder core; the native14 bootstrap calls it after GO.

No old decoder/supervisor/consumer is imported. Pixel hashing and PNG encoding
use stdlib buffers. The new protocol supplies target, resource and source limits.
"""
from fractions import Fraction
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import time
import zlib

from . import f002_native14_protocol as P


def require(ok, reason):
    if not ok: raise ValueError(reason)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def digest(raw): return hashlib.sha256(raw).hexdigest()


def load_evidence(request, root=P.ROOT, protocol=P):
    config_path = root / protocol.CONFIG_RELATIVE
    require(config_path.stat().st_size <= 65536, "config byte cap")
    config_raw = config_path.read_bytes()
    require(digest(config_raw) == request["config_sha256"]
            and json.loads(config_raw) == request["resource_policy"] == protocol.expected_policy(), "config/policy binding differs")
    require(request["targets"] == protocol.expected_targets(), "prior missing14 YUV/target contract differs")
    parsed, receipts = {}, []
    for role, (relative, expected_bytes, expected_sha) in protocol.EVIDENCE.items():
        path = root / relative
        require(path.stat().st_size == expected_bytes, "small evidence size differs: " + role)
        raw = path.read_bytes()
        require(digest(raw) == expected_sha, "small evidence digest differs: " + role)
        if role == "timeline":
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream: payload = stream.read(3 * 1024 ** 2 + 1)
            require(len(payload) <= 3 * 1024 ** 2, "expanded timeline cap")
        else: payload = raw
        parsed[role] = json.loads(payload)
        receipts.append(dict(role=role, path=relative, bytes=len(raw), sha256=expected_sha))
    timeline = parsed["timeline"]
    require(timeline["member"] == protocol.SOURCE_MEMBER and timeline["source_sha256"] == protocol.SOURCE_SHA256,
            "timeline source differs")
    frames = timeline["frames"]
    last = max(protocol.TARGETS)
    require(len(frames) > last, "timeline ends before target")
    for ordinal, row in enumerate(frames[:last + 1]):
        require(row["decoded_ordinal"] == ordinal and row["coded_VOP_clock"] == ordinal * 1000
                and Fraction(row["relative_AVI_time_numerator"], row["relative_AVI_time_denominator"])
                == Fraction(ordinal * 100, 2997), "display/coded timeline differs")
    old = next(x for x in parsed["extraction"] if x["dialog"] == "Ses03F_impro01")
    require(old["source_sha256"] == protocol.SOURCE_SHA256, "extraction source differs")
    old = {x["ordinal"]: x for x in old["frames"]}
    for ordinal in protocol.TARGETS:
        pixel, ref = old[ordinal], frames[ordinal]
        require(pixel["pixel_YUV_sha256"] == protocol.PRIOR_YUV[ordinal]
                and pixel["source_pts"] == ref["decoder_original_pts"] == protocol.CLOCK[ordinal][0]
                and pixel["coded_VOP_clock"] == ref["coded_VOP_clock"]
                and ref["picture_type"] == protocol.CLOCK[ordinal][1], "old YUV/clock anchor differs")
    cached = parsed["source_manifest"]["files"][protocol.SOURCE_MEMBER]
    require(cached["sha256"] == protocol.SOURCE_SHA256 and cached["bytes"] == request["source"]["size_bytes"], "cached source differs")
    return frames, receipts


def validate_frame(frame, ordinal, reference):
    require(not frame.is_corrupt and (frame.width, frame.height, frame.format.name) == (720, 480, "yuv420p"), "native frame invalid")
    require(reference["decoded_ordinal"] == ordinal and frame.pts == reference["decoder_original_pts"]
            and int(frame.pict_type) == reference["picture_type"], "display order/PTS integrity label differs")


def yuv_digest(frame):
    require(len(frame.planes) == 3, "three YUV planes required")
    hashed = hashlib.sha256()
    for plane, shape in zip(frame.planes, ((720, 480), (360, 240), (360, 240))):
        require((plane.width, plane.height) == shape and plane.line_size >= plane.width, "YUV plane geometry differs")
        raw = memoryview(plane).cast("B")
        require(len(raw) >= plane.line_size * plane.height, "short YUV plane")
        for y in range(plane.height): hashed.update(raw[y * plane.line_size:y * plane.line_size + plane.width])
    return hashed.hexdigest()


def chunk(kind, payload):
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xffffffff)


def encode_rgb_png(width, height, plane, line_size):
    require(type(width) is int and type(height) is int and 0 < width <= 720 and 0 < height <= 480
            and type(line_size) is int and line_size >= width * 3, "RGB dimensions/stride outside bound")
    raw = memoryview(plane).cast("B")
    require(len(raw) >= line_size * height, "short RGB plane")
    scanlines = bytearray()
    for y in range(height):
        scanlines.append(0); scanlines.extend(raw[y * line_size:y * line_size + width * 3])
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(scanlines, 6)) + chunk(b"IEND", b""))


def write_bounded(output, name, raw, used, *, reserve=P.REPORT_RESERVE_BYTES, maximum=P.MAX_OUTPUT_BYTES):
    require(Path(name).name == name and name not in ("", ".", ".."), "unsafe output basename")
    require(0 <= used and used + len(raw) + reserve <= maximum, "native14 total encoded quota would be exceeded")
    with (output / name).open("xb") as file: file.write(raw)
    return used + len(raw)


def source_stat(request):
    info = Path(request["source"]["path"]).stat()
    require(info.st_size == request["source"]["size_bytes"] and info.st_mtime_ns == request["source"]["mtime_ns"], "AVI size/mtime changed")
    return dict(size_bytes=info.st_size, mtime_ns=info.st_mtime_ns)


def run_after_go(request, ready, root=P.ROOT, protocol=P):
    """Protocol-supplied targets share one bounded streaming decode implementation."""
    started = time.monotonic(); deadline = started + 9.0
    output = Path(request["output_directory"]); created_output = False; used = 0; rows = []
    targets = tuple(protocol.TARGETS); last = max(targets)
    report = dict(schema_version=1, scope_id=protocol.SCOPE_ID, status="failed", handshake=ready,
        source=request["source"], output_directory=str(output), targets=list(targets), source_rehashed=False,
        source_pixel_format="yuv420p", output_pixel_format="rgb24", native_width_height=[720, 480],
        audio_streams_decoded=0, hwaccel=None, decoder_threads=1, model_imported=False,
        numpy_or_Pillow_API_used=False, display_frames_checked=0, decoder_frames_returned=0,
        prior_pixel_digest_missing_ordinals=[], frames=rows, physical_AV_alignment_verified=False,
        target_speaker_ROI_verified=False, face_extent_verified=False, visual_trained_parent_bound=False,
        planned_old16_scope_coverage_count=len(targets), old16_scope_coverage_count=0,
        planned_old16_scope_remaining_ordinals=[548, 600],
        old16_scope_remaining_ordinals=list(protocol.OLD16),
        native3_outputs_not_repeated=[548, 574, 600])
    try:
        clock, report["small_evidence"] = load_evidence(request, root, protocol)
        report["source_stat_before"] = source_stat(request)
        require(not output.exists(), "native output already exists")
        output.mkdir(parents=False, exist_ok=False); created_output = True
        import av  # only reachable through the bootstrap's verified GO
        require(av.__version__ == "19.0.2", "installed decoder version differs")
        av_path = Path(av.__file__).resolve()
        require(av_path.is_relative_to((root / "control_web/.local/iemocap_avi_probe_venv_20261104R1/Lib/site-packages/av").resolve()),
                "decoder environment differs")
        report.update(av_version=av.__version__, av_source=str(av_path),
                      av_library_versions={name: list(version) for name, version in av.library_versions.items()},
                      PNG_encoding=dict(implementation="standard_library", bit_depth=8, color_type=2,
                        filter_type=0, interlace=0, zlib_level=6, zlib_build_version=zlib.ZLIB_VERSION,
                        zlib_runtime_version=zlib.ZLIB_RUNTIME_VERSION,
                        RGB_conversion="PyAV VideoFrame.reformat(format=rgb24), other conversion options unspecified", overlay_added=False))
        def finite():
            if time.monotonic() >= deadline: raise TimeoutError("cooperative native14 deadline")
        ordinal = 0
        with av.open(request["source"]["path"], mode="r", hwaccel=None) as container:
            require(len(container.streams.video) == 1, "one video stream required")
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1; stream.codec_context.thread_type = "NONE"
            for packet in container.demux(stream):
                finite()
                if not packet.size: continue
                decoded = packet.decode(); report["decoder_frames_returned"] += len(decoded)
                for frame in decoded:
                    finite()
                    if ordinal > last: break
                    validate_frame(frame, ordinal, clock[ordinal])
                    require(not stream.codec_context.is_hwaccel, "hardware decoder forbidden")
                    report["display_frames_checked"] += 1
                    if ordinal in targets:
                        pixel_sha = yuv_digest(frame)
                        require(pixel_sha == protocol.PRIOR_YUV[ordinal], "old YUV mismatch at " + str(ordinal))
                        rgb = frame.reformat(format="rgb24"); require(len(rgb.planes) == 1, "packed RGB required")
                        png = encode_rgb_png(rgb.width, rgb.height, rgb.planes[0], rgb.planes[0].line_size)
                        name = "native_display_%06d.png" % ordinal
                        used = write_bounded(output, name, png, used)
                        ref = clock[ordinal]
                        rows.append(dict(display_ordinal=ordinal, path=name, width=720, height=480,
                            source_YUV_sha256=pixel_sha, prior_source_YUV_sha256=protocol.PRIOR_YUV[ordinal],
                            prior_YUV_verified=True, pixel_evidence_status="prior_YUV_equal",
                            coded_VOP_clock=ref["coded_VOP_clock"], original_decoder_pts=frame.pts,
                            picture_type=int(frame.pict_type), source_time_rational_s=str(Fraction(ref["relative_AVI_time_numerator"], ref["relative_AVI_time_denominator"])),
                            png_bytes=len(png), png_sha256=digest(png)))
                    ordinal += 1
                if ordinal > last: break
        finite()
        require([x["display_ordinal"] for x in rows] == list(targets) and report["display_frames_checked"] == last + 1,
                "missing14 output or complete display-sequence check absent")
        report["source_stat_after"] = source_stat(request)
        report["returned_but_not_checked_after_last_target"] = report["decoder_frames_returned"] - report["display_frames_checked"]
        report["scan_contract"] = "sequential video packets from start through packet emitting display596; compressed-selected-only IO is not claimed"
        report["status"] = "complete_native14_source_bound"
        report["old16_scope_coverage_count"] = len(targets)
        report["old16_scope_remaining_ordinals"] = [548, 600]
    except Exception as error:
        report.update(error_type=type(error).__name__, error=str(error)[:1024])
    report.update(elapsed_seconds=time.monotonic() - started, PNG_output_bytes=used,
                  output_accounting="PNG_output_bytes excludes this JSON; stdout total includes every worker file")
    if created_output:
        raw = canonical(report)
        require(len(raw) <= protocol.REPORT_RESERVE_BYTES, "native14 report exceeds reserved metadata cap")
        used = write_bounded(output, protocol.RESULT_FILENAME, raw, used, reserve=0)
    report["total_worker_output_bytes"] = used
    return report
