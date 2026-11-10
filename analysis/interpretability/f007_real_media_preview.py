"""Build and verify the fixed F007 video preview from the original local media."""

from fractions import Fraction
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time
import wave

from .f002_av_stream_audit import audit_avi_headers
from .f002_native14_core import validate_frame, yuv_digest
from .f002_source_audio_clock import Budget, extract_pcm_window, lag_curve, read_wave_window, stat


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / 'artifacts/interpretability/F007_REAL_AV_REPLAY_20261109R1'
MEDIA = ARTIFACT / 'media_source'
OUTPUT = ARTIFACT / 'media_preview'
DIALOGUE = 'Ses03F_impro02'
SAMPLE = DIALOGUE + '_F007'
MEMBER = 'IEMOCAP_full_release/Session3/dialog/avi/DivX/' + DIALOGUE + '.avi'
AVI = MEDIA / (DIALOGUE + '.avi')
WAV = MEDIA / (DIALOGUE + '.wav')
UTTERANCE = ROOT / 'artifacts/interpretability/ENDPOINT_COHORT_LOCALITY_001_20261105/source_audio_R1' / (SAMPLE + '.wav')
QUEUE = ROOT / 'artifacts/interpretability/ENDPOINT_COHORT_PROTOCOL_001_20261105/source_bound_queue_R1.json'
TIMELINE = ROOT / 'control_web/.local/iemocap_divx_presentation_all_20261104R1' / (DIALOGUE + '_timeline.json.gz')
AV_PACKAGES = ROOT / 'control_web/.local/iemocap_avi_probe_venv_20261104R1/Lib/site-packages'
ANNOTATIONS = ROOT / 'control_web/.local/iemocap_text_format_audit_20261104R1/texts/IEMOCAP_full_release/Session3/dialog'
SOURCES = {
    'avi': (AVI, 58754912, '4895ebaf79538bef3d70ea4866c8c5bf361fe76e5a4ea37f21936e4fde7302ae'),
    'dialogue_wav': (WAV, 20172668, '7e58c75e6c625ae1dbd7ce3c02908ac14cab5f74c189185bd1e1e36c8c2bb00d'),
    'utterance_wav': (UTTERANCE, 174684, 'f881a05f0961ba712e86290638bcf9ecb2519fbee1262227b60d815986e07892'),
}
QUEUE_SHA = '265b00fc32a3f3b31c3fa84cbb5737f75d9c0115c01ce27152419f23f8bfd303'
TIMELINE_SHA = 'ee2bc72285b3cf024c7047dc0e3a8efb51d6fbbb41befb50c410a2cb7d0f1633'
ANNOTATION_SHA = {
    'EmoEvaluation': 'b57db87f7a3015f380646696d69acf9c883d827ac06aae74c6ffbc16ac2673f0',
    'transcriptions': '997995e3ced0ca14fe4115db420db9db30ad98e16a64ed162e5054f482813714',
}
ANNOTATION_START = Fraction('45.3025')
ANNOTATION_END = Fraction('50.7600')
FIRST, END = 19660, 67660
RATE = 16000
CLIP_START = ANNOTATION_START + Fraction(FIRST, RATE)
DURATION = Fraction(END - FIRST, RATE)
CLIP_END = CLIP_START + DURATION
FRAME_PERIOD = Fraction(100, 2997)
TIME_BASE = Fraction(1, 95904)
VIDEO_NAME = 'f007_original.mp4'
AUDIO_NAME = 'f007_original_crop.wav'
PROXY_WIDTH, PROXY_HEIGHT = 480, 320
MAX_VIDEO_BYTES = 225000
ENCODER_OPTIONS = {'preset': 'veryfast', 'crf': '22', 'profile': 'baseline', 'bf': '0', 'threads': '1',
                   'x264-params': 'vbv-maxrate=450:vbv-bufsize=64'}
AUDIO_POLICY = dict(reference_samples=END-FIRST, maximum_worker_seconds=45,
    maximum_total_read_bytes=82 * 1024**2, maximum_seek_operations=20000,
    maximum_extraction_header_bytes=262144, maximum_list_depth=4, maximum_chunk_headers=18000,
    maximum_audio_payload_bytes=512000, lag_min_samples=-1600, lag_max_samples=1600,
    uniqueness_exclusion_radius_samples=160, signed_peak_correlation_minimum=0.98,
    absolute_best_lag_maximum_samples=16, minimum_peak_minus_secondary=0.05, output_rate=RATE)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


def load_av():
    sys.path.append(str(AV_PACKAGES))
    import av

    require(av.__version__ == '19.0.2' and Path(av.__file__).resolve().is_relative_to(AV_PACKAGES.resolve()),
            'Registered PyAV 19.0.2 required')
    return av


def frame_tick(value):
    ticks = value / TIME_BASE
    require(ticks.denominator == 1, 'Video timestamp must be exactly representable')
    return ticks.numerator


def video_spans():
    """Exact intersections of the source display intervals with the clip."""
    first = CLIP_START // FRAME_PERIOD
    end_exclusive = -(-CLIP_END // FRAME_PERIOD)
    spans = []
    for ordinal in range(first, end_exclusive):
        timestamp = ordinal * FRAME_PERIOD
        left = max(timestamp, CLIP_START)
        right = min(timestamp + FRAME_PERIOD, CLIP_END)
        spans.append((ordinal, frame_tick(left - CLIP_START), frame_tick(right - left)))
    require([row[0] for row in spans] == list(range(1394, 1485)) and sum(row[2] for row in spans) == frame_tick(DURATION),
            'Registered source-frame coverage differs')
    return spans


def check_bindings():
    require(sha(QUEUE) == QUEUE_SHA and sha(TIMELINE) == TIMELINE_SHA, 'Frozen media bindings differ')
    queue = json.loads(QUEUE.read_bytes())['cases']
    case, = (row for row in queue if row['sample_id'] == SAMPLE)
    require(case['partition'] == 'train' and case['case_id'] == 'fold0:train:' + SAMPLE + ':hap'
            and case['sample_rate'] == RATE and case['source_audio_sha256'] == SOURCES['utterance_wav'][2]
            and Path(case['source_audio_path']) == UTTERANCE
            and (case['source_crop_first_sample'], case['source_crop_end_sample_exclusive']) == (FIRST, END),
            'Frozen cohort audio crop differs')
    for category, pin in ANNOTATION_SHA.items():
        path = ANNOTATIONS / category / (DIALOGUE + '.txt')
        require(sha(path) == pin, 'Frozen annotation source differs')
        line, = (row for row in path.read_text(encoding='utf-8-sig').splitlines() if SAMPLE in row)
        times = re.search(r'\[\s*(\d+\.\d+)\s*-\s*(\d+\.\d+)\s*\]', line)
        require(times and tuple(map(Fraction, times.groups())) == (ANNOTATION_START, ANNOTATION_END),
                'Utterance annotation span differs')
    with gzip.open(TIMELINE, 'rb') as stream:
        raw = stream.read(4 * 1024**2 + 1)
    require(len(raw) <= 4 * 1024**2, 'Expanded timeline byte bound exceeded')
    timeline = json.loads(raw)
    require(timeline['member'] == MEMBER and timeline['source_sha256'] == SOURCES['avi'][2]
            and len(timeline['frames']) == 9446, 'Source timeline identity differs')
    return case, timeline['frames']


def direct_peak(candidate, reference, offset, lag, expected):
    import numpy as np

    selected = candidate[offset + lag:offset + lag + len(reference)]
    left = selected - selected.mean()
    right = reference - reference.mean()
    actual = float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))
    error = abs(actual - expected)
    require(error <= 1e-10, 'FFT peak did not match direct centered Pearson calculation')
    return error


def verify_audio(budget):
    import numpy as np
    import scipy
    from scipy.signal import resample_poly

    require((np.__version__, scipy.__version__) == ('2.2.6', '1.15.3'), 'Registered numeric dependencies required')
    header = audit_avi_headers(AVI)
    require([item['type'] for item in header['streams']] == ['vids', 'auds'], 'Original video/audio stream count differs')
    video_header, audio_header = header['streams']
    layout = audio_header['stream_format']
    require(audio_header['start'] == 0 and (audio_header['scale'], audio_header['rate']) == (4, 88200)
            and (layout['format_tag'], layout['channels'], layout['samples_per_second'], layout['block_align'], layout['bits_per_sample'])
            == (1, 2, 22050, 4, 16), 'Registered AVI PCM stream geometry differs')
    require(video_header['start'] == 0 and Fraction(video_header['scale'], video_header['rate']) == FRAME_PERIOD,
            'Declared source video clock differs')
    avi_raw, extraction = extract_pcm_window(AVI, header['movi_payloads'], start_frame=46 * 22050,
        end_frame=50 * 22050, budget=budget)
    dialogue_raw, _ = read_wave_window(WAV, 46 * RATE, 4 * RATE, dict(channels=2, rate=RATE), budget)
    clip_pcm, _ = read_wave_window(UTTERANCE, FIRST, END - FIRST, dict(channels=1, rate=RATE), budget)
    pcm = np.frombuffer(avi_raw, dtype='<i2').reshape(-1, 2).astype(np.float64)
    avi_audio = resample_poly(pcm, 320, 441, axis=0, window=('kaiser', 5.0), padtype='constant', cval=0)
    dialogue = np.frombuffer(dialogue_raw, dtype='<i2').reshape(-1, 2).astype(np.float64)
    reference = np.frombuffer(clip_pcm, dtype='<i2').astype(np.float64)
    require(avi_audio.shape == dialogue.shape == (4 * RATE, 2), 'Registered comparison window size differs')
    expected_index = int((CLIP_START - 46) * RATE)
    require(Fraction(expected_index, RATE) == CLIP_START - 46, 'PCM clock offset must be exact')

    comparisons = {}
    direct_errors = []

    def compare(name, candidate, ref):
        metric, _, _ = lag_curve(candidate, ref, expected_index, AUDIO_POLICY)
        for lag_key, value_key in (('best_lag_samples', 'signed_peak_correlation'),
                                   ('secondary_best_lag_samples', 'secondary_peak_correlation')):
            lag = metric.get(lag_key)
            if lag is not None:
                direct_errors.append(direct_peak(candidate, ref, expected_index, lag, metric[value_key]))
        comparisons[name] = metric

    for a in range(2):
        compare(f'avi{a}_utterance', avi_audio[:, a], reference)
        compare(f'dialogue{a}_utterance', dialogue[:, a], reference)
        for d in range(2):
            compare(f'avi{a}_dialogue{d}', avi_audio[:, a], dialogue[expected_index:expected_index + len(reference), d])
    qualified_avi = [a for a in range(2) if comparisons[f'avi{a}_utterance']['thresholds_pass']]
    qualified_dialogue = [d for d in range(2) if comparisons[f'dialogue{d}_utterance']['thresholds_pass']]
    selected = None
    lag_delta = None
    passed = False
    if len(qualified_avi) == len(qualified_dialogue) == 1:
        a, d = qualified_avi[0], qualified_dialogue[0]
        selected = dict(avi=a, dialogue=d)
        lag_delta = abs(comparisons[f'avi{a}_utterance']['best_lag_samples'] - comparisons[f'dialogue{d}_utterance']['best_lag_samples'])
        passed = comparisons[f'avi{a}_dialogue{d}']['thresholds_pass'] and lag_delta <= 16
    return clip_pcm, dict(status='passed_local_source_audio_clock' if passed else 'inconclusive_or_mismatch_under_frozen_thresholds',
        local_source_audio_clock_agreement=bool(passed), selected_channels=selected, difference_of_reference_lags_samples=lag_delta,
        clock_scope='AVI PCM and dialogue WAV against the exact frozen utterance PCM in this crop',
        reference_absolute_dialogue_samples=[int(CLIP_START * RATE), int(CLIP_END * RATE)],
        comparison_halo_source_seconds=[46, 50], reference_sample_count=len(reference), sample_rate=RATE,
        lag_sign='positive if matching content occurs later in candidate audio',
        resampling=dict(up=320, down=441, window=['kaiser', 5.0], padtype='constant', input_precision='float64'),
        policy=AUDIO_POLICY, maximum_reference_lag_difference_samples=16,
        decision_rule='one qualified channel per candidate and the selected pair also passes',
        all_channel_comparisons=comparisons, direct_centered_pearson_maximum_peak_error=max(direct_errors, default=None),
        extraction=extraction, original_PCM_sha256=hashlib.sha256(clip_pcm).hexdigest(),
        source_video_header=video_header, source_audio_header=audio_header,
        numpy_version=np.__version__, scipy_version=scipy.__version__)


def output_stream(container, width, height):
    stream = container.add_stream('libx264', rate=1 / FRAME_PERIOD, options=ENCODER_OPTIONS)
    stream.width, stream.height = width, height
    stream.pix_fmt = 'yuv420p'
    stream.time_base = TIME_BASE
    stream.codec_context.time_base = TIME_BASE
    stream.codec_context.thread_count = 1
    stream.codec_context.max_b_frames = 0
    stream.codec_context.gop_size = 12
    return stream


def mux_encoded(container, packets, durations):
    for packet in packets:
        require(packet.pts is not None and packet.dts == packet.pts and packet.time_base is not None,
                'Expected unreordered H.264 timestamps')
        timestamp = packet.pts * Fraction(packet.time_base)
        duration = durations.pop(timestamp)
        ticks = duration / Fraction(packet.time_base)
        require(ticks.denominator == 1, 'Exact packet duration required')
        packet.duration = ticks.numerator
        container.mux(packet)


def readback_video(av, source, spans, duration, geometry):
    with av.open(source, mode='r', hwaccel=None) as container:
        require(len(container.streams.video) == 1 and not container.streams.audio, 'Expected video-only MP4')
        stream = container.streams.video[0]
        require(stream.codec_context.name == 'h264' and (stream.width, stream.height) == geometry,
                'Unexpected H.264 readback geometry')
        stream.codec_context.thread_count = 1
        stream.codec_context.thread_type = 'NONE'
        pts = [Fraction(frame.pts) * frame.time_base for frame in container.decode(stream)]
        observed_duration = Fraction(stream.duration) * stream.time_base
        require(pts == [ticks * TIME_BASE for _, ticks, _ in spans] and observed_duration == duration
                and len(pts) == len(spans) and pts[0] == 0, 'MP4 presentation readback differs')
        return dict(video_codec='h264', width=stream.width, height=stream.height, audio_stream_count=0,
            frame_count=len(pts), track_duration_seconds=float(observed_duration),
            track_duration_rational_seconds=str(observed_duration), track_time_base=str(stream.time_base),
            verified_frame_pts_rational_seconds=[str(point) for point in pts])


def build_video(av, timeline, output, budget):
    spans = video_spans()
    span_by_ordinal = {ordinal: (pts, duration) for ordinal, pts, duration in spans}
    durations = {pts * TIME_BASE: duration * TIME_BASE for _, pts, duration in spans}
    records = []
    ordinal = 0
    packets = 0
    last = spans[-1][0]
    with av.open(str(output), mode='w', format='mp4', options={'video_track_timescale': '95904'}) as target:
        output_video = output_stream(target, PROXY_WIDTH, PROXY_HEIGHT)
        with av.open(str(AVI), mode='r', hwaccel=None) as source:
            require(len(source.streams.video) == 1, 'Expected one original video stream')
            video = source.streams.video[0]
            require(video.codec_context.name == 'mpeg4' and video.codec_context.codec_tag == 'DX50'
                    and Fraction(video.time_base) == FRAME_PERIOD, 'Original DivX stream differs')
            video.codec_context.thread_count = 1
            video.codec_context.thread_type = 'NONE'
            for packet in source.demux(video):
                budget.check()
                if not packet.size:
                    continue
                packets += 1
                require(packets <= 1510 and not packet.is_corrupt, 'Sequential original-video packet bound or integrity failed')
                for frame in packet.decode():
                    budget.check()
                    if ordinal > last:
                        break
                    reference = timeline[ordinal]
                    validate_frame(frame, ordinal, reference)
                    require(not video.codec_context.is_hwaccel
                            and reference['coded_VOP_clock'] == ordinal * 1000
                            and Fraction(reference['relative_AVI_time_numerator'], reference['relative_AVI_time_denominator'])
                            == ordinal * FRAME_PERIOD, 'Original coded/display clock differs')
                    if ordinal in span_by_ordinal:
                        pts, duration = span_by_ordinal[ordinal]
                        source_time = ordinal * FRAME_PERIOD
                        records.append(dict(display_ordinal=ordinal, coded_VOP_clock=reference['coded_VOP_clock'],
                            decoder_original_pts=frame.pts, picture_type=int(frame.pict_type), source_YUV_sha256=yuv_digest(frame),
                            source_time_rational_seconds=str(source_time), source_time_seconds=float(source_time),
                            unclipped_local_time_rational_seconds=str(source_time - CLIP_START),
                            preview_pts_ticks=pts, preview_duration_ticks=duration, preview_time_seconds=float(pts * TIME_BASE)))
                        preview_frame = frame.reformat(width=PROXY_WIDTH, height=PROXY_HEIGHT, format='yuv420p')
                        preview_frame.pts = pts
                        preview_frame.time_base = TIME_BASE
                        preview_frame.pict_type = 0
                        mux_encoded(target, output_video.encode(preview_frame), durations)
                    ordinal += 1
                if ordinal > last:
                    break
        require(ordinal == last + 1 and len(records) == len(spans), 'Sequential source decode coverage incomplete')
        mux_encoded(target, output_video.encode(), durations)
        require(not durations, 'H.264 encoder did not emit every exact span')
    require(0 < output.stat().st_size <= MAX_VIDEO_BYTES, 'Video proxy byte budget exceeded')
    observed = readback_video(av, str(output), spans, DURATION, (PROXY_WIDTH, PROXY_HEIGHT))
    return dict(**observed, file=VIDEO_NAME, bytes=output.stat().st_size, sha256=sha(output),
        frames=records, source_frames_checked=ordinal, source_video_packets_decoded=packets,
        scope='sequential CPU decode from source start; cut exact display interval intersections and encode an H.264 proxy',
        video_clock_origin='container-relative display clock; zero physical AV offset is a reference assumption',
        first_frame_hold_from_before_crop_seconds=float(CLIP_START - spans[0][0] * FRAME_PERIOD),
        h264_options=ENCODER_OPTIONS, maximum_file_bytes=MAX_VIDEO_BYTES, source_frame_geometry=[720, 480],
        proxy_reencoded=True, source_frames_interpolated=False)


def codec_check(av):
    """Exercise the exact trim pattern in memory before using original pixels."""
    container_bytes = io.BytesIO()
    spans = video_spans()
    durations = {pts * TIME_BASE: duration * TIME_BASE for _, pts, duration in spans}
    with av.open(container_bytes, mode='w', format='mp4', options={'video_track_timescale': '95904'}) as output:
        stream = output_stream(output, 16, 16)
        for _, pts, _ in spans:
            frame = av.VideoFrame(16, 16, 'yuv420p')
            for plane, level in zip(frame.planes, (32, 128, 128)):
                plane.update(bytes([level]) * plane.buffer_size)
            frame.pts, frame.time_base = pts, TIME_BASE
            mux_encoded(output, stream.encode(frame), durations)
        mux_encoded(output, stream.encode(), durations)
    require(not durations, 'Codec check did not flush all frames')
    observed = readback_video(av, io.BytesIO(container_bytes.getvalue()), spans, DURATION, (16, 16))
    print(json.dumps({k: v for k, v in observed.items() if k != 'verified_frame_pts_rational_seconds'}))


def run(av):
    started = time.monotonic()
    require(not OUTPUT.exists(), 'New immutable media_preview directory required')
    require((MEDIA / 'extraction_receipt_R1.json').is_file(), 'Completed media extraction receipt required')
    case, timeline = check_bindings()
    budget = Budget(AUDIO_POLICY, started)
    identities = {}
    for role, (path, size, digest) in SOURCES.items():
        require(path.is_file() and not path.is_symlink(), 'Original media must be a regular file')
        identities[role] = budget.source_hash(path, dict(expected_bytes=size, expected_sha256=digest))
    clip_pcm, audio = verify_audio(budget)
    OUTPUT.mkdir()
    video_path = OUTPUT / VIDEO_NAME
    video = build_video(av, timeline, video_path, budget)
    audio_path = OUTPUT / AUDIO_NAME
    with audio_path.open('xb') as file, wave.open(file, 'wb') as stream:
        stream.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
        stream.writeframes(clip_pcm)
    with wave.open(str(audio_path), 'rb') as stream:
        require((stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes())
                == (1, 2, RATE, END - FIRST) and stream.readframes(END - FIRST) == clip_pcm,
                'Exact PCM preview readback differs')
    for role, (path, _, _) in SOURCES.items():
        require(stat(path) == identities[role]['stat_after'], 'Original media changed after the SHA check')
    budget.check()
    receipt = dict(schema_version=1, status='source_bound_media_preview_ready', sample_id=SAMPLE,
        case_id=case['case_id'], partition=case['partition'], fixed_target=case['fixed_target_class'],
        source_member=MEMBER, source_media=identities, queue_sha256=QUEUE_SHA, source_timeline_sha256=TIMELINE_SHA,
        extraction_receipt_sha256=sha(MEDIA / 'extraction_receipt_R1.json'),
        producer_sha256=sha(Path(__file__)), source_annotation_seconds=['45.3025', '50.7600'],
        source_crop_half_open_samples=[FIRST, END], source_crop_sample_rate=RATE,
        source_interval_rational_seconds=[str(CLIP_START), str(CLIP_END)], source_interval_seconds=[float(CLIP_START), float(CLIP_END)],
        pyav_version=av.__version__, library_versions=av.library_versions,
        selected_audio=audio, audio=dict(file=AUDIO_NAME, bytes=audio_path.stat().st_size, sha256=sha(audio_path),
            PCM_sha256=audio['original_PCM_sha256'], duration_seconds=float(DURATION), sample_rate=RATE, samples=len(clip_pcm) // 2),
        video=video, explicit_audio_and_identity_read_bytes=budget.total,
        model_inference_calls=0, physical_lip_synchrony_verified=False, global_AV_alignment_verified=False,
        source_video_origin_independently_verified=False, ROI_identity_verified=False, trained_visual_parent_bound=False,
        elapsed_seconds=time.monotonic() - started)
    write_json(OUTPUT / 'preview_receipt.json', receipt)
    require(json.loads((OUTPUT / 'preview_receipt.json').read_bytes())['video']['sha256'] == sha(video_path),
            'Media receipt readback mismatch')
    members = {path.name: dict(bytes=path.stat().st_size, sha256=sha(path)) for path in OUTPUT.iterdir()}
    write_json(OUTPUT / 'manifest_R1.json', dict(schema_version=1, files=members))
    print(json.dumps(dict(video=str(video_path), frames=video['frame_count'], duration_seconds=video['track_duration_seconds'],
        audio_clock=audio['status'], channels=audio['selected_channels'], manifest_sha256=sha(OUTPUT / 'manifest_R1.json'))))


if __name__ == '__main__':
    av = load_av()
    if sys.argv[1:] == ['--codec-check']:
        codec_check(av)
    elif sys.argv[1:] == ['--run']:
        run(av)
    else:
        raise SystemExit('Use --codec-check or --run')
