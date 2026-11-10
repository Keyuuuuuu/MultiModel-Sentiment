"""Build the complete F007 browser video and lossless original sentence audio."""
from fractions import Fraction
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import time
import wave

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from analysis.interpretability import f007_real_media_preview as prior

START = prior.ANNOTATION_START
END = prior.ANNOTATION_END
DURATION = END - START
RATE = prior.RATE
SAMPLES = int(DURATION * RATE)
TIME_BASE = Fraction(1, 1198800)
GEOMETRY = (480, 320)
VIDEO_NAME = "f007_full_original.mp4"
AUDIO_NAME = "f007_full_original.wav"
RECEIPT_NAME = "full_media_receipt_R1.json"
VIDEO_BYTE_CAP = 420_000
SOURCE_PACKET_CAP = 1550
PREVIEW_SOURCE_SHA = "4a0fe597e60144309de1eb441c3bcce7fe4a17fda6e01a20a16a8fa6718f9a21"
OLD_RECEIPT_SHA = "d125b99a570069a4b2f3102f36e0a0d949c57f5400423a9989af7bf5bec39412"
POLICY = dict(prior.AUDIO_POLICY, reference_samples=SAMPLES, maximum_audio_payload_bytes=600_000)
require = prior.require


def tick(point):
    value = point / TIME_BASE
    require(value.denominator == 1, "Expected exact MP4 presentation tick")
    return value.numerator


def presentation_spans():
    period = prior.FRAME_PERIOD
    spans = [
        (ordinal, tick(max(ordinal * period, START) - START),
         tick(min((ordinal + 1) * period, END) - max(ordinal * period, START)))
        for ordinal in range(START // period, -(-END // period))
    ]
    require([row[0] for row in spans] == list(range(1357, 1522))
            and all(row[2] > 0 for row in spans) and spans[0][1] == 0
            and all(a[1] + a[2] == b[1] for a, b in zip(spans, spans[1:]))
            and spans[-1][1] + spans[-1][2] == tick(DURATION),
            "Incomplete full source presentation spans")
    return spans


def verify_audio(budget, prior_receipt):
    import numpy as np
    import scipy
    from scipy.signal import resample_poly

    require((np.__version__, scipy.__version__) == ("2.2.6", "1.15.3"), "Registered numeric dependencies required")
    native_rate = 22050
    halo_first, halo_end = 45, 51
    offset = int((START - halo_first) * RATE)
    absolute_start = int(START * RATE)
    require(absolute_start == 724840 and SAMPLES == 87320 and Fraction(SAMPLES, RATE) == DURATION,
            "Full utterance source clock differs")
    utterance_pcm, wav_format = prior.read_wave_window(
        prior.UTTERANCE, 0, SAMPLES, dict(channels=1, rate=RATE), budget)
    require(wav_format["total_frames"] == SAMPLES, "Original WAV includes samples outside F007")
    old_path = prior.OUTPUT / prior_receipt["audio"]["file"]
    require(prior.sha(old_path) == prior_receipt["audio"]["sha256"], "Frozen model-crop WAV digest differs")
    with wave.open(str(old_path), "rb") as wave_in:
        require((wave_in.getnchannels(), wave_in.getsampwidth(), wave_in.getframerate(), wave_in.getnframes())
                == (1, 2, RATE, prior.END - prior.FIRST), "Frozen model-crop WAV format differs")
        old_pcm = wave_in.readframes(wave_in.getnframes())
    require(old_pcm == utterance_pcm[2 * prior.FIRST:2 * prior.END], "Frozen model-crop PCM differs from the full WAV")

    header = prior.audit_avi_headers(prior.AVI)
    require(header["streams"] == [prior_receipt["selected_audio"]["source_video_header"],
                                  prior_receipt["selected_audio"]["source_audio_header"]],
            "Registered original AVI stream headers differ")
    avi_pcm, extraction = prior.extract_pcm_window(prior.AVI, header["movi_payloads"],
        start_frame=halo_first * native_rate, end_frame=halo_end * native_rate, budget=budget)
    dialogue_pcm, _ = prior.read_wave_window(prior.WAV, halo_first * RATE, (halo_end - halo_first) * RATE,
                                            dict(channels=2, rate=RATE), budget)
    native = np.frombuffer(avi_pcm, dtype="<i2").reshape(-1, 2).astype(np.float64)
    avi = resample_poly(native, 320, 441, axis=0, window=("kaiser", 5.0), padtype="constant", cval=0)
    dialogue_int = np.frombuffer(dialogue_pcm, dtype="<i2").reshape(-1, 2)
    dialogue = dialogue_int.astype(np.float64)
    reference_int = np.frombuffer(utterance_pcm, dtype="<i2")
    reference = reference_int.astype(np.float64)
    require(avi.shape == dialogue.shape == ((halo_end - halo_first) * RATE, 2), "Incomplete PCM comparison halo")

    metrics, direct_errors = {}, []

    def compare(name, candidate, target):
        metric, _, _ = prior.lag_curve(candidate, target, offset, POLICY)
        for lag_name, value_name in (("best_lag_samples", "signed_peak_correlation"),
                                     ("secondary_best_lag_samples", "secondary_peak_correlation")):
            lag = metric.get(lag_name)
            if lag is not None:
                direct_errors.append(prior.direct_peak(candidate, target, offset, lag, metric[value_name]))
        metrics[name] = metric

    for channel in range(2):
        compare(f"avi{channel}_utterance", avi[:, channel], reference)
        compare(f"dialogue{channel}_utterance", dialogue[:, channel], reference)
        for other in range(2):
            compare(f"avi{channel}_dialogue{other}", avi[:, channel], dialogue[offset:offset + SAMPLES, other])
    avi_pass = [i for i in range(2) if metrics[f"avi{i}_utterance"]["thresholds_pass"]]
    dialogue_pass = [i for i in range(2) if metrics[f"dialogue{i}_utterance"]["thresholds_pass"]]
    selected = None
    passed = False
    if len(avi_pass) == len(dialogue_pass) == 1:
        a, d = avi_pass[0], dialogue_pass[0]
        selected = {"avi": a, "dialogue": d}
        delta = abs(metrics[f"avi{a}_utterance"]["best_lag_samples"] - metrics[f"dialogue{d}_utterance"]["best_lag_samples"])
        passed = metrics[f"avi{a}_dialogue{d}"]["thresholds_pass"] and delta <= 16
    exact_dialogue = [i for i in range(2) if np.array_equal(dialogue_int[offset:offset + SAMPLES, i], reference_int)]
    return utterance_pcm, dict(
        status="passed_full_utterance_source_audio_clock" if passed else "inconclusive_full_utterance_source_audio_clock",
        source_audio_clock_agreement=passed, selected_channels=selected, dialogue_exact_pcm_channels=exact_dialogue,
        source_dialogue_interval_samples=[absolute_start, absolute_start + SAMPLES], comparison_halo_source_seconds=[halo_first, halo_end],
        full_reference_sample_count=SAMPLES, sample_rate=RATE, policy=POLICY,
        lag_sign="positive if matching content occurs later in candidate audio",
        resampling=dict(up=320, down=441, window=["kaiser", 5.0], padtype="constant", input_precision="float64"),
        all_channel_comparisons=metrics, direct_centered_pearson_maximum_peak_error=max(direct_errors),
        extraction=extraction, numpy_version=np.__version__, scipy_version=scipy.__version__,
        frozen_crop=dict(half_open_utterance_samples=[prior.FIRST, prior.END],
                         exact_pcm_equal=True, pcm_sha256=hashlib.sha256(old_pcm).hexdigest()))


def build_video(av, timeline, budget):
    spans = presentation_spans()
    indexed_spans = {ordinal: (pts, duration) for ordinal, pts, duration in spans}
    durations = {pts * TIME_BASE: duration * TIME_BASE for _, pts, duration in spans}
    timescale = str(TIME_BASE.denominator)
    buffer = BytesIO()
    records = []
    ordinal = packets = 0
    last = spans[-1][0]
    with av.open(buffer, mode="w", format="mp4", options={"video_track_timescale": timescale, "movie_timescale": timescale}) as output:
        stream = prior.output_stream(output, *GEOMETRY)
        stream.time_base = stream.codec_context.time_base = TIME_BASE
        with av.open(str(prior.AVI), mode="r", hwaccel=None) as original:
            require(len(original.streams.video) == 1, "Expected one original video stream")
            source = original.streams.video[0]
            require(source.codec_context.name == "mpeg4" and source.codec_context.codec_tag == "DX50"
                    and Fraction(source.time_base) == prior.FRAME_PERIOD, "Original DivX source clock differs")
            source.codec_context.thread_count = 1
            source.codec_context.thread_type = "NONE"
            for packet in original.demux(source):
                budget.check()
                if not packet.size:
                    continue
                packets += 1
                require(packets <= SOURCE_PACKET_CAP and not packet.is_corrupt, "Bounded sequential AVI packet decode failed")
                for frame in packet.decode():
                    budget.check()
                    if ordinal > last:
                        break
                    reference = timeline[ordinal]
                    prior.validate_frame(frame, ordinal, reference)
                    source_time = ordinal * prior.FRAME_PERIOD
                    require(not source.codec_context.is_hwaccel and reference["coded_VOP_clock"] == ordinal * 1000
                            and Fraction(reference["relative_AVI_time_numerator"], reference["relative_AVI_time_denominator"])
                            == source_time, "Registered DivX coded or presentation clock differs")
                    if ordinal in indexed_spans:
                        pts, duration = indexed_spans[ordinal]
                        records.append(dict(
                            display_ordinal=ordinal, coded_VOP_clock=reference["coded_VOP_clock"],
                            decoder_original_pts=frame.pts, picture_type=int(frame.pict_type),
                            source_YUV_sha256=prior.yuv_digest(frame),
                            source_time_rational_seconds=str(source_time), source_time_seconds=float(source_time),
                            unclipped_local_time_rational_seconds=str(source_time - START),
                            preview_pts_ticks=pts, preview_duration_ticks=duration,
                            preview_time_seconds=float(pts * TIME_BASE)))
                        converted = frame.reformat(width=GEOMETRY[0], height=GEOMETRY[1], format="yuv420p")
                        converted.pts, converted.time_base, converted.pict_type = pts, TIME_BASE, 0
                        prior.mux_encoded(output, stream.encode(converted), durations)
                    ordinal += 1
                if ordinal > last:
                    break
        require(ordinal == last + 1 and len(records) == len(spans), "Incomplete sequential source frame coverage")
        prior.mux_encoded(output, stream.encode(), durations)
        require(not durations, "MP4 encoder failed to mux exact intervals")
    media = buffer.getvalue()
    require(0 < len(media) <= VIDEO_BYTE_CAP, "Encoded video exceeds bounded byte budget")
    with av.open(BytesIO(media), mode="r", hwaccel=None) as readback:
        require(len(readback.streams.video) == 1 and not readback.streams.audio, "Expected silent H.264 proxy")
        video = readback.streams.video[0]
        video.codec_context.thread_count = 1
        video.codec_context.thread_type = "NONE"
        require(video.codec_context.name == "h264" and (video.width, video.height) == GEOMETRY
                and video.time_base == TIME_BASE and video.start_time == 0
                and video.duration == tick(DURATION) and readback.duration == int(DURATION * 1_000_000),
                "Muxed playback duration or video track geometry differs")
        expected = [(pts, duration) for _, pts, duration in spans]
        packets_read = [(packet.pts, packet.duration) for packet in readback.demux(video) if packet.size]
        require(packets_read == expected, "Muxed frame presentation spans differ")
    with av.open(BytesIO(media), mode="r", hwaccel=None) as readback:
        video = readback.streams.video[0]
        video.codec_context.thread_count = 1
        video.codec_context.thread_type = "NONE"
        decoded = [frame.pts for frame in readback.decode(video)]
        require(decoded == [pts for _, pts, _ in spans], "Decoded frame timestamps differ")

    return media, dict(file=VIDEO_NAME, bytes=len(media), sha256=hashlib.sha256(media).hexdigest(),
        video_codec="h264", audio_stream_count=0, width=GEOMETRY[0], height=GEOMETRY[1],
        source_frame_geometry=[720, 480], source_frame_ordinals=[spans[0][0], last], frame_count=len(spans),
        frames=records, source_frames_checked=ordinal, source_video_packets_decoded=packets,
        track_time_base=str(TIME_BASE), track_duration_rational_seconds=str(DURATION),
        track_duration_seconds=float(DURATION), first_frame_hold_from_before_crop_seconds=float(START - spans[0][0] * prior.FRAME_PERIOD),
        video_clock_origin="container-relative source display clock without physical offset adjustment",
        proxy_reencoded=True, source_frames_interpolated=False, h264_options=prior.ENCODER_OPTIONS)


def run():
    started = time.monotonic()
    require(HERE == ROOT / "artifacts/interpretability/F007_FULL_UTTERANCE_20261109R1/media",
            "Unexpected full media output scope")
    files = [HERE / name for name in (VIDEO_NAME, AUDIO_NAME, RECEIPT_NAME)]
    require(all(not path.exists() for path in files), "Full media outputs must be new")
    require(prior.sha(Path(prior.__file__)) == PREVIEW_SOURCE_SHA, "Registered video builder dependency differs")
    receipt_path = prior.OUTPUT / "preview_receipt.json"
    require(prior.sha(receipt_path) == OLD_RECEIPT_SHA, "Old frozen model-crop receipt differs")
    old_receipt = json.loads(receipt_path.read_bytes())
    case, timeline = prior.check_bindings()
    av = prior.load_av()
    budget = prior.Budget(POLICY, started)
    identities = {}
    for role, (path, size, digest) in prior.SOURCES.items():
        require(path.is_file() and not path.is_symlink(), "Original media must be a regular file")
        identities[role] = budget.source_hash(path, dict(expected_bytes=size, expected_sha256=digest))
    pcm, audio_clock = verify_audio(budget, old_receipt)
    video_bytes, video = build_video(av, timeline, budget)
    wav_bytes = prior.UTTERANCE.read_bytes()
    with wave.open(BytesIO(wav_bytes), "rb") as wave_in:
        require((wave_in.getnchannels(), wave_in.getsampwidth(), wave_in.getframerate(), wave_in.getnframes())
                == (1, 2, RATE, SAMPLES) and wave_in.readframes(SAMPLES) == pcm, "Exact full WAV readback differs")
    for role, (path, _, _) in prior.SOURCES.items():
        require(prior.stat(path) == identities[role]["stat_after"], "Original media changed during verification")
    budget.check()
    require(hashlib.sha256(wav_bytes).hexdigest() == identities["utterance_wav"]["sha256"], "Original full WAV SHA differs")
    for path, data in zip(files, (video_bytes, wav_bytes)):
        with path.open("xb") as file:
            file.write(data)
        require(prior.sha(path) == hashlib.sha256(data).hexdigest(), "Written full media SHA differs")

    receipt = dict(
        schema_version=1, status="source_bound_full_utterance_media_ready", sample_id=prior.SAMPLE,
        case_id=case["case_id"], partition=case["partition"], fixed_target=case["fixed_target_class"],
        source_video_member=prior.MEMBER, source_media=identities, source_timeline_sha256=prior.TIMELINE_SHA,
        prior_preview_receipt_sha256=OLD_RECEIPT_SHA, prior_preview_builder_sha256=PREVIEW_SOURCE_SHA,
        producer_sha256=prior.sha(Path(__file__)), source_annotation_seconds=["45.3025", "50.7600"],
        source_interval_seconds=[float(START), float(END)], source_interval_rational_seconds=[str(START), str(END)],
        source_crop_half_open_samples=[0, SAMPLES], source_crop_sample_rate=RATE, duration_seconds=float(DURATION),
        source_audio_clock=audio_clock, audio=dict(file=AUDIO_NAME, bytes=len(wav_bytes), sha256=identities["utterance_wav"]["sha256"],
            PCM_sha256=hashlib.sha256(pcm).hexdigest(), channels=1, sample_width_bytes=2,
            sample_rate=RATE, samples=SAMPLES, duration_seconds=float(DURATION), original_file_exact_copy=True),
        video=video, pyav_version=av.__version__, library_versions=av.library_versions, elapsed_seconds=time.monotonic() - started,
        explicit_audio_and_identity_read_bytes=budget.total, model_calls=0, physical_offset_applied=False,
        source_video_origin_independently_verified=False, physical_lip_synchrony_verified=False, global_AV_alignment_verified=False)
    prior.write_json(files[-1], receipt)
    require(json.loads(files[-1].read_bytes())["audio"]["sha256"] == prior.sha(files[1]), "Full media receipt readback differs")
    print(json.dumps(dict(video=video["file"], video_bytes=video["bytes"], audio=AUDIO_NAME,
        frames=video["frame_count"], duration_seconds=float(DURATION), audio_clock=audio_clock["status"],
        dialogue_exact_pcm_channels=audio_clock["dialogue_exact_pcm_channels"], receipt_sha256=prior.sha(files[-1]))))


if __name__ == "__main__":
    run()
