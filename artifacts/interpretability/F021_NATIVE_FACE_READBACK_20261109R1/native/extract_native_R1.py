"""Materialize one registered F021 native frame set from the verified original AVI."""
from fractions import Fraction
import gzip
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SITE = ROOT / ".venv/Lib/site-packages"
sys.path.insert(0, str(ROOT))

from analysis.interpretability import f007_real_media_preview as source
from analysis.interpretability.endpoint_cohort_cpu_scope import probe
from analysis.interpretability.windows_memory_job import WindowsMemoryJob

PLAN = HERE / "native_registration_R1.json"
PLAN_SHA = "dc790a7773ca68e1df539574447c10482c32d34809d1d48686a4e1e98222aecb"
RECEIPT = HERE / "native_receipt_R1.json"
FAILURE = HERE / "native_failure_R1.json"
CASE = "fold0:train:Ses03F_impro02_F021:sad"
SAMPLE = "Ses03F_impro02_F021"
PANE = [0, 120, 360, 360]
ORDINALS = [4103, 4108, 4114, 4120, 4125, 4131, 4136, 4142, 4148, 4153, 4159, 4165, 4170, 4176, 4181, 4187]
HARD_SECONDS = 45
COOPERATIVE_SECONDS = 30
JOB_LIMIT = 512 * 1024**2
MAX_PNG = 2 * 1024**2
MAX_OUTPUT = 24 * 1024**2
HANDSHAKE = "registered_F021_native_once_v1"
require = source.require


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def pixels(image):
    return digest(image.tobytes(order="C"))


def identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def path_from(pin):
    path = ROOT / pin["path"]
    require(path.is_file() and path.resolve() == path and path.is_relative_to(ROOT)
            and not path.is_symlink() and not path.is_junction(), "Registered source path is not a regular project file")
    return path


def pinned_bytes(pin):
    path = path_from(pin)
    before = identity(path)
    require(before[2] == pin["bytes"], f"Registered size differs: {path.name}")
    raw = path.read_bytes()
    require(len(raw) == pin["bytes"] and digest(raw) == pin["sha256"] and identity(path) == before,
            f"Registered bytes or source identity differ: {path.name}")
    return raw


def read_plan():
    require(HERE == ROOT / "artifacts/interpretability/F021_NATIVE_FACE_READBACK_20261109R1/native", "Unexpected output scope")
    raw = PLAN.read_bytes()
    require(digest(raw) == PLAN_SHA, "F021 native capture registration pin differs")
    plan = json.loads(raw)
    require(plan["case_id"] == CASE and plan["sample_id"] == SAMPLE and plan["partition"] == "train"
            and plan["source_model_window"] == ["684/5", "699/5"] and plan["crop_half_open_samples"] == [28960, 76960]
            and plan["track_time_base"] == "1/14985" and plan["target_camera"] == "left" and plan["target_speaker"] == "Ses03F"
            and plan["native_dimensions"] == [720, 480] and plan["left_pane_xyxy"] == PANE
            and [row["display_ordinal"] for row in plan["frames"]] == ORDINALS
            and (plan["cooperative_seconds"], plan["hard_seconds"], plan["maximum_process_commit_bytes"])
            == (COOPERATIVE_SECONDS, HARD_SECONDS, JOB_LIMIT), "Registered F021 capture scope differs")
    return plan


def bindings(plan):
    manifest = json.loads(pinned_bytes(plan["sealed_F021_manifest"]))["files"]
    preview_pin, video_pin = plan["prior_F021_preview"], plan["prior_F021_video_receipt"]
    for pin in (preview_pin, video_pin):
        require(manifest[Path(pin["path"]).name] == {key: pin[key] for key in ("sha256", "bytes")}, "Prior F021 replay pin differs")
    pinned_bytes(preview_pin)
    video = json.loads(pinned_bytes(video_pin))
    require(video["case_id"] == CASE and video["source_avi_sha256"] == plan["source_avi"]["sha256"]
            and video["source_timeline_sha256"] == plan["source_timeline"]["sha256"]
            and video["target_camera_side"] == plan["target_camera"] and video["camera_identity_verified"]
            and video["reference_time_half_open"] == plan["source_model_window"]
            and video["video"]["track_time_base"] == plan["track_time_base"], "Prior F021 video scope differs")
    queue = json.loads(pinned_bytes(plan["frozen_queue"]))
    case, = (row for row in queue["cases"] if row["case_id"] == CASE)
    require(case["sample_id"] == SAMPLE and case["speaker"] == plan["target_speaker"]
            and case["fixed_target_class"] == plan["fixed_target_class"] == "sad"
            and [case["source_crop_first_sample"], case["source_crop_end_sample_exclusive"]] == plan["crop_half_open_samples"],
            "Frozen F021 train row differs")
    extraction = json.loads(pinned_bytes(plan["source_extraction_receipt"]))
    avi = plan["source_avi"]
    member, = (row for row in extraction["members"] if row["member"] == avi["member"])
    require(all(member[key] == avi[key] for key in ("bytes", "sha256", "member"))
            and member["path"] == Path(avi["path"]).name, "Registered original AVI receipt differs")
    with gzip.GzipFile(fileobj=BytesIO(pinned_bytes(plan["source_timeline"]))) as stream:
        raw = stream.read(3 * 1024**2 + 1)
    require(len(raw) <= 3 * 1024**2, "Bounded source timing metadata exceeded")
    timeline = json.loads(raw)
    require(timeline["member"] == avi["member"] and timeline["source_sha256"] == avi["sha256"]
            and len(timeline["frames"]) == 9446, "Original source timeline differs")
    start, end = map(Fraction, plan["source_model_window"])
    time_base = Fraction(plan["track_time_base"])
    shown = [row for row in video["video"]["frames"] if start <= Fraction(row["source_time_rational_seconds"]) < end]
    for slot, registered in enumerate(plan["frames"]):
        midpoint = start + (end - start) * Fraction(2 * slot + 1, 32)
        prior = min(shown, key=lambda row: (abs(Fraction(row["source_time_rational_seconds"]) - midpoint), row["display_ordinal"]))
        ordinal = prior["display_ordinal"]
        timing = timeline["frames"][ordinal]
        pts = Fraction(prior["source_time_rational_seconds"])
        require(registered["slot"] == slot and registered["display_ordinal"] == ordinal
                and Fraction(registered["requested_midpoint_source_seconds"]) == midpoint
                and registered["native_decoder_pts"] == prior["decoder_original_pts"] == timing["decoder_original_pts"]
                and registered["coded_vop_clock"] == prior["coded_VOP_clock"] == timing["coded_VOP_clock"] == ordinal * 1000
                and registered["picture_type"] == timing["picture_type"]
                and registered["native_yuv_sha256"] == prior["source_YUV_sha256"]
                and Fraction(registered["source_time_rational_seconds"]) == pts
                and Fraction(registered["model_time_rational_seconds"]) == pts - start
                and registered["time_s"] == float(pts - start)
                and registered["preview_pts_ticks"] == prior["preview_pts_ticks"]
                and registered["preview_duration_ticks"] == prior["preview_duration_ticks"] == 500
                and registered["preview_pts_ticks"] * time_base == pts - start,
                "Selected native F021 slot differs from original and playback clocks")
    return timeline["frames"]


def save_png(name, image, cv2, np):
    output = HERE / name
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    require(ok and 0 < len(encoded) <= MAX_PNG, "Native review PNG exceeds size limit")
    raw = encoded.tobytes()
    with output.open("xb") as stream:
        stream.write(raw)
    saved = output.read_bytes()
    restored = cv2.imdecode(np.frombuffer(saved, dtype=np.uint8), cv2.IMREAD_COLOR)
    require(saved == raw and restored is not None and restored.shape == image.shape
            and pixels(restored) == pixels(image), "Saved native PNG pixel readback differs")
    return dict(path=name, bytes=len(raw), sha256=digest(raw), width=image.shape[1], height=image.shape[0])


def review_sheet(group_index, group, cv2, np):
    left, gap, top_margin, title, footer, width, height = 45, 56, 35, 26, 31, 360, 240
    canvas = np.full((top_margin + 2 * (title + height + footer), left + 2 * width + gap + 20, 3), 246, np.uint8)
    ink = (45, 53, 62)
    cv2.putText(canvas, "REVIEW AID  /  left pane, exact source pixels, native coordinates", (left, 25),
                cv2.FONT_HERSHEY_SIMPLEX, .52, ink, 1, cv2.LINE_AA)
    tiles = []
    for index, (registered, image) in enumerate(group):
        row, column = divmod(index, 2)
        x = left + column * (width + gap)
        y = top_margin + row * (title + height + footer)
        ordinal = registered["display_ordinal"]
        cv2.putText(canvas, f"Frame {ordinal}  +{registered['time_s']:.5f} s", (x, y + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, ink, 1, cv2.LINE_AA)
        top = y + title
        pane = image[PANE[1]:PANE[3], PANE[0]:PANE[2]]
        canvas[top:top + height, x:x + width] = pane
        bottom = top + height
        for tick in range(0, width + 1, 20):
            cv2.line(canvas, (x + tick, bottom), (x + tick, bottom + 4), ink, 1)
            cv2.putText(canvas, str(tick), (x + tick - 7, bottom + 15), cv2.FONT_HERSHEY_SIMPLEX, .30, ink, 1, cv2.LINE_AA)
        for tick in range(0, height + 1, 20):
            cv2.line(canvas, (x - 5, top + tick), (x - 1, top + tick), ink, 1)
            cv2.putText(canvas, str(PANE[1] + tick), (x - 28, top + tick + 3), cv2.FONT_HERSHEY_SIMPLEX, .36, ink, 1, cv2.LINE_AA)
        tiles.append(dict(display_ordinal=ordinal, sheet_tile_xyxy=[x, top, x + width, top + height],
                          native_pane_xyxy=PANE, pane_bgr_sha256=pixels(pane)))
    return dict(**save_png(f"left_camera_group_{group_index:02d}_R1.png", canvas, cv2, np),
                role="transformed_review_aid_not_source_frame", tiles=tiles)


def resource_check():
    memory = probe(HERE)
    require(not memory["errors"] and memory["physical_available_bytes"] >= JOB_LIMIT
            and memory["system_commit_headroom_bytes"] >= JOB_LIMIT and memory["free_output_disk_bytes"] >= MAX_OUTPUT,
            "Current local resources do not admit the bounded native decode")
    return {key: memory[key] for key in ("physical_available_bytes", "system_commit_headroom_bytes", "free_output_disk_bytes", "observed_at")}


def extract(plan):
    started = time.monotonic()

    def check_time():
        require(time.monotonic() - started <= COOPERATIVE_SECONDS, "F021 native cooperative deadline exceeded")

    resource_check()
    timing = bindings(plan)
    path = path_from(plan["source_avi"])
    before = identity(path)
    require(before[2] == plan["source_avi"]["bytes"] and source.sha(path) == plan["source_avi"]["sha256"]
            and identity(path) == before, "Original AVI does not match registration")
    check_time()

    import cv2
    import numpy as np

    av = source.load_av()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    require(cv2.getNumThreads() == 1 and not cv2.ocl.useOpenCL(), "Native frame capture must stay on one local CPU thread")
    chosen = {item["display_ordinal"]: item for item in plan["frames"]}
    frames, images = [], []
    ordinal = packets = 0
    with av.open(str(path), mode="r", hwaccel=None) as container:
        require(len(container.streams.video) == 1, "Expected one original video stream")
        video = container.streams.video[0]
        codec = video.codec_context
        codec.thread_count = 1
        codec.thread_type = "NONE"
        require(codec.name == "mpeg4" and codec.codec_tag == "DX50" and Fraction(video.time_base) == source.FRAME_PERIOD
                and video.frames == len(timing) and not codec.is_hwaccel, "Original DivX decoder geometry or time base differs")
        for packet in container.demux(video):
            check_time()
            if not packet.size:
                continue
            packets += 1
            require(packets <= plan["maximum_source_packets"] and not packet.is_corrupt, "Original packet bound or integrity failed")
            for frame in packet.decode():
                check_time()
                if ordinal > ORDINALS[-1]:
                    break
                source.validate_frame(frame, ordinal, timing[ordinal])
                if ordinal in chosen:
                    reg = chosen[ordinal]
                    yuv = source.yuv_digest(frame)
                    require(yuv == reg["native_yuv_sha256"] and frame.pts == reg["native_decoder_pts"],
                            "Original native pixels or decoder PTS differ from prior F021 evidence")
                    luma = frame.planes[0]
                    y = np.frombuffer(luma, dtype=np.uint8).reshape(480, luma.line_size)[:, :720]
                    bgr = frame.to_ndarray(format="bgr24")
                    require(bgr.shape == (480, 720, 3) and bgr.dtype == np.uint8, "Original BGR geometry differs")
                    frames.append(dict(**reg, native_bgr_sha256=pixels(bgr), native_y_sha256=pixels(y)))
                    images.append((reg, bgr))
                ordinal += 1
            if ordinal > ORDINALS[-1]:
                break
    require([row["display_ordinal"] for row in frames] == ORDINALS and ordinal == ORDINALS[-1] + 1
            and identity(path) == before, "Original native sequence, selected coverage or source identity differs")
    for row, (_, image) in zip(frames, images):
        check_time()
        row["image"] = save_png(f"native_display_{row['display_ordinal']:06d}.png", image, cv2, np)
    sheets = [review_sheet(i + 1, images[i * 4:i * 4 + 4], cv2, np) for i in range(4)]
    output_bytes = sum(row["image"]["bytes"] for row in frames) + sum(sheet["bytes"] for sheet in sheets)
    require(output_bytes <= MAX_OUTPUT, "Native image export exceeded registered local limits")
    check_time()
    return dict(schema_version=1, status="registered_native_review_pictures_ready", sample_id=SAMPLE, case_id=CASE,
        registration_sha256=PLAN_SHA, producer_sha256=source.sha(Path(__file__)), partition="train",
        prior_F021_video_receipt_sha256=plan["prior_F021_video_receipt"]["sha256"],
        prior_F021_preview_sha256=plan["prior_F021_preview"]["sha256"], source_avi=plan["source_avi"],
        source_timeline_sha256=plan["source_timeline"]["sha256"], source_model_window=plan["source_model_window"],
        track_time_base=plan["track_time_base"], native_geometry=[720,480], left_pane_xyxy=PANE,
        target_speaker="Ses03F", target_camera="left", camera_identity_verified=True, frames=frames, contact_sheets=sheets,
        native_frames_materialized=16, sequential_decoder_prefix_frames=ordinal, original_packets_checked=packets,
        maximum_source_packets=plan["maximum_source_packets"], output_bytes=output_bytes,
        decoder_threads=1, pyav_version=av.__version__, opencv_version=cv2.__version__,
        source_frames_resized_or_interpolated=False, source_archive_reads=0, model_calls=0,
        source_YUV_all_match_prior_F021_video_receipt=True, elapsed_seconds=time.monotonic()-started,
        physical_lip_synchrony_verified=False, production_roi_qualified=False, trained_visual_parent_bound=False)


def save_json(path, result):
    raw = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as output:
        output.write(raw)
    require(path.read_bytes() == raw, "Native receipt byte readback differs")
    print(json.dumps(dict(path=path.name, sha256=digest(raw), status=result["status"])), flush=True)


def dispatch(plan):
    names = [RECEIPT, FAILURE] + [HERE / f"native_display_{ordinal:06d}.png" for ordinal in ORDINALS]
    names += [HERE / f"left_camera_group_{i:02d}_R1.png" for i in range(1, 5)]
    require(not any(path.exists() for path in names), "Registered F021 native capture has already been attempted")
    proc = None
    started = False
    stderr = ""
    try:
        resource = resource_check()
        env = dict(os.environ, PYTHONPATH=str(SITE), PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
        with WindowsMemoryJob(JOB_LIMIT) as job:
            proc = subprocess.Popen([str(Path(sys._base_executable)), "-B", str(Path(__file__).resolve()), "--child"],
                cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8")
            job.assign(proc)
            started = True
            stdout, stderr = proc.communicate(HANDSHAKE + "\n", timeout=HARD_SECONDS)
            require(len(stdout) <= 128 * 1024 and len(stderr) <= 128 * 1024, "Native worker output exceeds byte cap")
            result = json.loads(stdout)
            require(proc.returncode == 0 and len(result["frames"]) == 16 and result["registration_sha256"] == PLAN_SHA,
                    "Native child did not return complete registered capture")
            result.update(windows_job=job.observation(), hard_seconds=HARD_SECONDS, cooperative_seconds=COOPERATIVE_SECONDS,
                          parent_resource_check=resource, child_stderr=stderr, worker_reaped=True, job_assigned_before_handshake=True)
            save_json(RECEIPT, result)
    except Exception as error:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        if not FAILURE.exists() and not RECEIPT.exists():
            save_json(FAILURE, dict(schema_version=1, status="registered_native_capture_failed", registration_sha256=PLAN_SHA,
                                   error_type=type(error).__name__, error_message=str(error), handshake_released=started,
                                   worker_returncode=proc.returncode if proc is not None else None, child_stderr=stderr[:4096], model_calls=0))
        return 1
    return 0


if __name__ == "__main__":
    plan = read_plan()
    if sys.argv[1:] == ["--metadata"]:
        bindings(plan)
        print(json.dumps(dict(registered_ordinals=ORDINALS, original_AVI_decodes=0)))
    elif sys.argv[1:] == ["--child"]:
        require(sys.stdin.readline().strip() == HANDSHAKE, "Missing F021 native child handshake")
        print(json.dumps(extract(plan), allow_nan=False), flush=True)
    elif sys.argv[1:] == ["--run"]:
        raise SystemExit(dispatch(plan))
    else:
        raise SystemExit("Choose --metadata or --run")
