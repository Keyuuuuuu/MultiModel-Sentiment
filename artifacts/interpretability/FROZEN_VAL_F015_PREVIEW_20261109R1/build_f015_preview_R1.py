"""Produce one frozen F015 video-only preview and exact registered sentence PCM."""
from fractions import Fraction
import gzip
import hashlib
from io import BytesIO
import json
from math import lcm
from pathlib import Path
import sys
import time
import wave

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from analysis.interpretability import f007_real_media_preview as media

require = media.require
SAMPLE = "Ses02M_impro01_F015"
DIALOGUE = "Ses02M_impro01"
MEMBER = "IEMOCAP_full_release/Session2/dialog/avi/DivX/Ses02M_impro01.avi"
CLOCK = HERE.parent / "FROZEN_VAL_LOCAL_MEDIA_CLOCK_20261109R1/result_R1.json"
CLOCK_SHA = "70ee4b7b8a31f197680ccfa920a8fc96caf04bcfe707bc54061e32e6d524dbcd"
TIMELINE = ROOT / "control_web/.local/iemocap_divx_presentation_all_20261104R1" / (DIALOGUE + "_timeline.json.gz")
TIMELINE_SHA = "ec96596839a4318bf62b9c71eb4215140268697e76a8fa2951c6d0228f457205"
CAMERAS = ROOT / "control_web/.local/iemocap_speaker_camera_review_20261104R1/camera_identity_review.json"
CAMERAS_SHA = "93a1d404304c61f8ea82f168ccfbc032962432c07e6622cc6e21510b39f4beb1"
CACHE = ROOT / "control_web/.local/iemocap_crop_capacity_probe_20261104R1/source_cache"
UTTERANCE = HERE.parent / "ENDPOINT_COHORT_LOCALITY_001_20261105/source_audio_R1" / (SAMPLE + ".wav")
SOURCE_PATHS = {"avi": CACHE / (DIALOGUE + ".avi"), "dialogue": CACHE / (DIALOGUE + ".wav"), "utterance": UTTERANCE}
MODEL_WINDOW = (0, 22637)
RATE = 16000
START = Fraction("98.7147")
ANNOTATION_END = Fraction("100.1295")
DURATION = Fraction(MODEL_WINDOW[1] - MODEL_WINDOW[0], RATE)
END = START + DURATION
PERIOD = Fraction(100, 2997)
TIME_BASE = Fraction(1, lcm(START.denominator, END.denominator, PERIOD.denominator))
GEOMETRY = (480, 320)
VIDEO = HERE / "f015_original.mp4"
AUDIO = HERE / "f015_original.wav"
RECEIPT = HERE / "preview_receipt_R1.json"
MAX_VIDEO_BYTES = 150_000
MAX_SOURCE_PACKETS = 3030
DEADLINE_SECONDS = 45


def pinned_json(path, digest):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, f"Pin mismatch: {path.name}")
    return json.loads(raw)


def bindings():
    report = pinned_json(CLOCK, CLOCK_SHA)
    clock, = (row for row in report["results"] if row["sample_id"] == SAMPLE)
    require(report["original_validation_gate_unchanged"] and report["validation_model_calls"] == 0
            and clock["partition"] == "val" and clock["local_source_audio_clock_agreement"]
            and tuple(map(Fraction, clock["reference_time_half_open"])) == (START, END)
            and clock["reference_sample_count"] == MODEL_WINDOW[1], "F015 prior source-clock receipt differs")
    queue = pinned_json(media.QUEUE, media.QUEUE_SHA)
    case, = (row for row in queue["cases"] if row["sample_id"] == SAMPLE)
    require(case["partition"] == "val" and not case["launch_authorized"]
            and case["model_or_gradient_or_control_status"] == "not_executed"
            and (case["source_crop_first_sample"], case["source_crop_end_sample_exclusive"]) == MODEL_WINDOW
            and case["sample_rate"] == RATE and Path(case["source_audio_path"]) == UTTERANCE
            and case["source_audio_sha256"] == clock["source_identities"]["utterance"]["sha256"],
            "F015 frozen queue binding differs")
    cameras = pinned_json(CAMERAS, CAMERAS_SHA)
    camera, = (row for row in cameras["reviews"] if row["dialog_id"] == DIALOGUE)
    require(camera["camera_identity_mapping_verified"] and not camera["target_speaker_ROI_verified"]
            and camera["speaker_to_camera"][case["speaker"]] == "right", "F015 target-side evidence differs")
    require(media.sha(TIMELINE) == TIMELINE_SHA, "F015 registered presentation timeline differs")
    with gzip.open(TIMELINE, "rb") as stream:
        expanded = stream.read(2 * 1024**2 + 1)
    require(len(expanded) <= 2 * 1024**2, "F015 timeline exceeds expanded byte cap")
    timeline = json.loads(expanded)
    require(timeline["member"] == MEMBER and timeline["source_sha256"] == clock["source_identities"]["avi"]["sha256"]
            and len(timeline["frames"]) == 4756 and clock["video_stream_header"]["length"] == 4756,
            "F015 native presentation/source count differs")
    return case, clock, timeline["frames"]


def ticks(point):
    value = point / TIME_BASE
    require(value.denominator == 1, "F015 timestamp is off the exact MP4 grid")
    return value.numerator


def preview_spans():
    spans = {}
    for ordinal in range(START // PERIOD, -(-END // PERIOD)):
        left = max(ordinal * PERIOD, START)
        right = min((ordinal + 1) * PERIOD, END)
        spans[ordinal] = ticks(left - START), ticks(right - left)
    points = list(spans.values())
    require(list(spans) == list(range(2958, 3001)) and points[0][0] == 0
            and all(duration > 0 for _, duration in points)
            and all(a + b == c for (a, b), (c, _) in zip(points, points[1:]))
            and sum(points[-1]) == ticks(DURATION), "F015 presentation span coverage differs")
    return spans


def build_video(av, native, check_time):
    spans = preview_spans()
    durations = {pts * TIME_BASE: duration * TIME_BASE for pts, duration in spans.values()}
    buffer = BytesIO()
    timescale = str(TIME_BASE.denominator)
    ordinal = packets = 0
    frames = []
    last = max(spans)
    with av.open(buffer, mode="w", format="mp4", options={"video_track_timescale": timescale, "movie_timescale": timescale}) as output:
        stream = media.output_stream(output, *GEOMETRY)
        stream.time_base = stream.codec_context.time_base = TIME_BASE
        with av.open(str(SOURCE_PATHS["avi"]), mode="r", hwaccel=None) as original:
            require(len(original.streams.video) == 1, "Expected one original F015 video stream")
            source = original.streams.video[0]
            require(source.codec_context.name == "mpeg4" and source.codec_context.codec_tag == "DX50"
                    and Fraction(source.time_base) == PERIOD and not source.codec_context.is_hwaccel,
                    "Original DivX codec, clock or CPU decoding differs")
            source.codec_context.thread_count = 1
            source.codec_context.thread_type = "NONE"
            for packet in original.demux(source):
                check_time()
                if not packet.size:
                    continue
                packets += 1
                require(packets <= MAX_SOURCE_PACKETS and not packet.is_corrupt, "Sequential F015 packet bound or integrity failed")
                for frame in packet.decode():
                    check_time()
                    if ordinal > last:
                        break
                    reference = native[ordinal]
                    media.validate_frame(frame, ordinal, reference)
                    source_time = ordinal * PERIOD
                    require(reference["coded_VOP_clock"] == ordinal * 1000
                            and Fraction(reference["relative_AVI_time_numerator"], reference["relative_AVI_time_denominator"])
                            == source_time, "F015 registered native presentation time differs")
                    if ordinal in spans:
                        pts, duration = spans[ordinal]
                        frames.append(dict(display_ordinal=ordinal, decoder_original_pts=frame.pts,
                                           coded_VOP_clock=reference["coded_VOP_clock"], source_YUV_sha256=media.yuv_digest(frame),
                                           source_time_rational_seconds=str(source_time), source_time_seconds=float(source_time),
                                           preview_pts_ticks=pts, preview_duration_ticks=duration,
                                           preview_time_seconds=float(pts * TIME_BASE)))
                        proxy = frame.reformat(width=GEOMETRY[0], height=GEOMETRY[1], format="yuv420p")
                        proxy.pts, proxy.time_base, proxy.pict_type = pts, TIME_BASE, 0
                        media.mux_encoded(output, stream.encode(proxy), durations)
                    ordinal += 1
                if ordinal > last:
                    break
        media.mux_encoded(output, stream.encode(), durations)
        require(ordinal == last + 1 and len(frames) == len(spans) and not durations, "F015 decode/encode coverage incomplete")
    payload = buffer.getvalue()
    require(0 < len(payload) <= MAX_VIDEO_BYTES, "F015 video exceeds bounded byte cap")
    with av.open(BytesIO(payload), mode="r", hwaccel=None) as readback:
        require(len(readback.streams.video) == 1 and not readback.streams.audio, "Expected video-only F015 proxy")
        video = readback.streams.video[0]
        require(video.codec_context.name == "h264" and (video.width, video.height) == GEOMETRY
                and video.time_base == TIME_BASE and video.start_time == 0 and video.duration == ticks(DURATION)
                and abs(Fraction(readback.duration, 1_000_000) - DURATION) <= Fraction(1, 2_000_000),
                "F015 MP4 track geometry or exact stream duration differs")
        require([(packet.pts, packet.duration) for packet in readback.demux(video) if packet.size] == list(spans.values()),
                "F015 muxed presentation intervals differ")
    with av.open(BytesIO(payload), mode="r", hwaccel=None) as readback:
        video = readback.streams.video[0]
        video.codec_context.thread_count = 1
        video.codec_context.thread_type = "NONE"
        require([frame.pts for frame in readback.decode(video)] == [pts for pts, _ in spans.values()],
                "F015 decoded frame timestamps differ")
    return payload, frames, packets


def run():
    started = time.monotonic()

    def check_time():
        require(time.monotonic() - started <= DEADLINE_SECONDS, "F015 cooperative deadline exceeded")

    require(HERE == ROOT / "artifacts/interpretability/FROZEN_VAL_F015_PREVIEW_20261109R1"
            and all(not path.exists() for path in (VIDEO, AUDIO, RECEIPT)), "Expected new F015 output files")
    case, clock, timeline = bindings()
    identities = {}
    for role, path in SOURCE_PATHS.items():
        expected = clock["source_identities"][role]
        before = media.stat(path)
        require(path.is_file() and not path.is_symlink() and Path(expected["path"]) == path
                and before["bytes"] == expected["bytes"] and media.sha(path) == expected["sha256"]
                and media.stat(path) == before, f"F015 {role} identity differs")
        identities[role] = dict(path=path.relative_to(ROOT).as_posix(), sha256=expected["sha256"], **before)
        check_time()

    wav = UTTERANCE.read_bytes()
    with wave.open(BytesIO(wav), "rb") as audio:
        require((audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getnframes())
                == (1, 2, RATE, MODEL_WINDOW[1]), "F015 source WAV does not exactly span the frozen crop")
        pcm = audio.readframes(audio.getnframes())
    require(len(pcm) == 2 * MODEL_WINDOW[1] and hashlib.sha256(wav).hexdigest() == identities["utterance"]["sha256"],
            "F015 exact source audio readback differs")
    av = media.load_av()
    proxy, frames, packets = build_video(av, timeline, check_time)
    for role, path in SOURCE_PATHS.items():
        require(all(identities[role][key] == value for key, value in media.stat(path).items()),
                "F015 original source changed during decode")
    check_time()

    records = {}
    for name, path, payload in (("audio", AUDIO, wav), ("video", VIDEO, proxy)):
        with path.open("xb") as output:
            output.write(payload)
        digest = hashlib.sha256(payload).hexdigest()
        require(media.sha(path) == digest, "F015 persisted media SHA differs")
        records[name] = dict(file=path.name, bytes=len(payload), sha256=digest)

    pair = clock["pairs"]["avi0_utterance"]
    media.write_json(RECEIPT, dict(
        schema_version=1, status="frozen_validation_media_preview_ready", sample_id=SAMPLE, case_id=case["case_id"],
        partition="val", fixed_target_class=case["fixed_target_class"], source_media=identities,
        frozen_queue_sha256=media.QUEUE_SHA, native_timeline_sha256=TIMELINE_SHA, source_video_archive_member=MEMBER,
        source_annotation_seconds=["98.7147", "100.1295"], source_interval_rational_seconds=[str(START), str(END)],
        source_interval_seconds=[float(START), float(END)], duration_seconds=float(DURATION), end_minus_annotation_seconds=str(END - ANNOTATION_END),
        crop_half_open_samples=MODEL_WINDOW, audio=dict(**records["audio"], sample_rate=RATE,
             samples=MODEL_WINDOW[1], pcm_sha256=hashlib.sha256(pcm).hexdigest(), original_file_exact_copy=True),
        video=dict(**records["video"], frame_count=len(frames), frames=frames, codec="h264", geometry=GEOMETRY,
                   audio_stream_count=0, track_time_base=str(TIME_BASE), duration_seconds=float(DURATION),
                   original_packet_count=packets, maximum_source_packets=MAX_SOURCE_PACKETS, source_frames_checked=max(preview_spans()) + 1,
                   source_frames_interpolated=False, mp4_browser_proxy=True),
        local_source_audio_clock=dict(prior_receipt=CLOCK.relative_to(ROOT).as_posix(), sha256=CLOCK_SHA,
             selected_channels=clock["selected_channels"], avi_utterance_lag_samples=pair["best_lag_samples"],
             avi_utterance_correlation=pair["signed_peak_correlation"], locally_verified=True, prior_calculation_rerun=False),
        target_camera=dict(speaker=case["speaker"], side="right", camera_identity_verified=True,
                           historical_review_sha256=CAMERAS_SHA, target_face_ROI_verified=False),
        physical_lip_synchrony_verified=False, source_video_origin_independently_verified=False,
        global_AV_alignment_verified=False, physical_offset_applied=False, trained_visual_parent_bound=False,
        validation_inference_withheld=True, validation_model_calls=0, prior_model_calls_rerun=0,
        producer_sha256=media.sha(Path(__file__)), helper_sha256=media.sha(Path(media.__file__)),
        pyav_version=av.__version__, elapsed_seconds=time.monotonic() - started))
    print(json.dumps({"receipt": RECEIPT.name, "receipt_sha256": media.sha(RECEIPT), "audio_samples": MODEL_WINDOW[1],
                      "video_frames": len(frames), "original_packets": packets, "video_bytes": len(proxy)}))


if __name__ == "__main__":
    run()
