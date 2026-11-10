"""Build bounded, video-only previews for six frozen validation windows."""

import argparse
from fractions import Fraction
import gzip
import hashlib
import io
import json
from math import lcm
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from analysis.interpretability import f007_real_media_preview as media


require = media.require
SOURCE = HERE / 'source_media'
TIMELINES = ROOT / 'control_web/.local/iemocap_divx_presentation_all_20261104R1'
ACCOUNTING = TIMELINES / 'per_AVI.jsonl'
ACCOUNTING_SHA = 'dcea936c558ecc5469aae99ac6efe3f670957f30e11e7605f430edc47506bcbe'
CAMERAS = ROOT / 'control_web/.local/iemocap_speaker_camera_review_20261104R1/camera_identity_review.json'
CAMERAS_SHA = '93a1d404304c61f8ea82f168ccfbc032962432c07e6622cc6e21510b39f4beb1'
REGISTRATION = HERE / 'audio_clock_registration_R1.json'
REGISTRATION_SHA = 'c2a498aa792fd0561a43c497826f37d48f53c0db1eff20e564198eeaf3d59a83'
RATE = 16000
PERIOD = Fraction(100, 2997)
GEOMETRY = (480, 320)
MAX_PACKETS_PER_CASE = 7600
MAX_OUTPUT_BYTES = 250_000
MAX_SECONDS = 95
HARD_TIMEOUT_SECONDS = 105
OUTPUT = HERE / 'video_receipts_R1.json'


def pinned(path, digest):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, f'File identity differs for {path.name}')
    return raw


def load_cases(registration):
    queue = json.loads(pinned(media.QUEUE, media.QUEUE_SHA))
    samples = [row['sample_id'] for row in registration['cases']]
    cases = [case for case in queue['cases'] if case['sample_id'] in samples]
    require([case['sample_id'] for case in cases] == samples and len(cases) == 6, 'Frozen validation rows or order differ')
    for case, row in zip(cases, registration['cases']):
        require(case['partition'] == 'val' and case['sample_rate'] == RATE and not case['launch_authorized']
                and case['model_or_gradient_or_control_status'] == 'not_executed'
                and case['source_audio_sha256'] == row['utterance_sha256']
                and [case['source_crop_first_sample'], case['source_crop_end_sample_exclusive']] == row['crop']
                and all(case[key] == row[key] for key in ('case_id', 'partition', 'fixed_target_class', 'speaker')),
                'Validation gate, class or frozen crop identity differs')
    return cases


def load_sources(registration):
    extraction_path = SOURCE / 'extraction_receipt_R1.json'
    extraction = json.loads(extraction_path.read_bytes())
    by_name = {record['member']: record for record in extraction['members']}
    require(len(by_name) == len(extraction['members']) == 8, 'Eight exact local archive members required')
    history = {row['member']: row for row in map(json.loads, pinned(ACCOUNTING, ACCOUNTING_SHA).splitlines())}
    cameras = {row['dialog_id']: row for row in json.loads(pinned(CAMERAS, CAMERAS_SHA))['reviews']}
    sources = {}
    for dialogue in sorted({case['dialogue'] for case in registration['cases']}):
        member = f'IEMOCAP_full_release/Session2/dialog/avi/DivX/{dialogue}.avi'
        expected = by_name[member]
        path = SOURCE / f'{dialogue}.avi'
        registered = registration['source_members'][path.name]
        require(expected['path'] == path.name and path.resolve().parent == SOURCE.resolve()
                and all(expected[key] == registered[key] for key in ('member', 'bytes', 'sha256')), 'Source path or pin differs')
        identity = media.stat(path)
        require(identity['bytes'] == expected['bytes'] and media.sha(path) == expected['sha256']
                and media.stat(path) == identity, 'Extracted original AVI identity differs')
        accounting = history[member]
        require(accounting['passed'] and accounting['source_sha256'] == expected['sha256']
                and accounting['source_bytes'] == expected['bytes']
                and accounting['coded_bitstream_images_fully_decoded']
                and accounting['decoder_presentation_order_matches_VOP_types']
                and accounting['relative_AVI_frame_period'] == str(PERIOD), 'Prior VOP accounting differs')
        timeline_path = TIMELINES / f'{dialogue}_timeline.json.gz'
        with gzip.GzipFile(fileobj=io.BytesIO(pinned(timeline_path, accounting['timeline_sha256']))) as stream:
            raw = stream.read(3 * 1024**2 + 1)
        require(len(raw) <= 3 * 1024**2, 'Presentation timeline exceeded limit')
        timeline = json.loads(raw)
        require(timeline['source_sha256'] == expected['sha256'] and timeline['member'] == member
                and len(timeline['frames']) == accounting['decoded_images']
                == accounting['coded_image_count_from_exact_accounting'], 'Presentation timeline identity differs')
        camera = cameras[dialogue]
        require(camera['camera_identity_mapping_verified'] and not camera['target_speaker_ROI_verified'],
                'Target camera mapping scope differs')
        sources[dialogue] = dict(path=path, identity=identity, member=member, sha256=expected['sha256'],
            timeline_path=timeline_path, timeline_sha256=accounting['timeline_sha256'], native=timeline['frames'],
            packet_slots=accounting['declared_AVI_packet_slots'], camera=camera['speaker_to_camera'],
            historical_tail_control=accounting['packed_tail_control_injected'])
    return sources


def frame_spans(start, end):
    denominator = lcm(start.denominator, end.denominator, PERIOD.denominator)
    spans = {}
    for ordinal in range(start // PERIOD, -(-end // PERIOD)):
        left = max(ordinal * PERIOD, start)
        right = min((ordinal + 1) * PERIOD, end)
        spans[ordinal] = int((left - start) * denominator), int((right - left) * denominator)
    ranges = list(spans.values())
    require(ranges[0][0] == 0 and all(length > 0 for _, length in ranges)
            and all(a + b == c for (a, b), (c, _) in zip(ranges, ranges[1:]))
            and sum(ranges[-1]) == (end - start) * denominator, 'Frame grid does not cover the exact clip')
    return spans, Fraction(1, denominator)


def encode(av, source, start, end, deadline):
    spans, time_base = frame_spans(start, end)
    last = max(spans)
    native = source['native']
    require(last < min(len(native), MAX_PACKETS_PER_CASE), 'Frame window exceeds registered source prefix')
    if source['historical_tail_control']:
        require(last < len(native) - 1, 'Preview cannot depend on the historical synthetic tail packet')
    timing = {pts * time_base: duration * time_base for pts, duration in spans.values()}
    timescale = str(time_base.denominator)
    buffer = io.BytesIO()
    ordinal = packet_count = 0
    frames = []
    with av.open(buffer, 'w', format='mp4', options={'video_track_timescale': timescale, 'movie_timescale': timescale}) as out:
        stream = media.output_stream(out, *GEOMETRY)
        stream.time_base = stream.codec_context.time_base = time_base
        with av.open(str(source['path']), 'r', hwaccel=None) as original:
            require(len(original.streams.video) == 1, 'Expected one source video stream')
            track = original.streams.video[0]
            require(track.codec_context.name == 'mpeg4' and track.codec_context.codec_tag == 'DX50'
                    and track.time_base == PERIOD and not track.codec_context.is_hwaccel
                    and track.frames == source['packet_slots'], 'Original codec, slot count or clock differs')
            track.codec_context.thread_count = 1
            track.codec_context.thread_type = 'NONE'
            for packet in original.demux(track):
                require(time.monotonic() < deadline, 'Video batch reached its CPU deadline')
                if not packet.size:
                    continue
                packet_count += 1
                require(packet_count <= MAX_PACKETS_PER_CASE and not packet.is_corrupt, 'Original packet limit or integrity failed')
                for frame in packet.decode():
                    if ordinal > last:
                        break
                    row = native[ordinal]
                    media.validate_frame(frame, ordinal, row)
                    exact_time = Fraction(row['relative_AVI_time_numerator'], row['relative_AVI_time_denominator'])
                    require(exact_time == ordinal * PERIOD and row['coded_VOP_clock'] == ordinal * 1000,
                            'Registered source frame grid differs')
                    if ordinal in spans:
                        pts, duration = spans[ordinal]
                        frames.append(dict(display_ordinal=ordinal, decoder_original_pts=frame.pts,
                            source_time_rational_seconds=str(exact_time), coded_VOP_clock=row['coded_VOP_clock'],
                            source_YUV_sha256=media.yuv_digest(frame), preview_pts_ticks=pts, preview_duration_ticks=duration))
                        proxy = frame.reformat(width=GEOMETRY[0], height=GEOMETRY[1], format='yuv420p')
                        proxy.pts, proxy.time_base, proxy.pict_type = pts, time_base, 0
                        media.mux_encoded(out, stream.encode(proxy), timing)
                    ordinal += 1
                if ordinal > last:
                    break
        media.mux_encoded(out, stream.encode(), timing)
    require(ordinal == last + 1 and len(frames) == len(spans) and not timing, 'Original decode or proxy coverage incomplete')
    raw = buffer.getvalue()
    require(0 < len(raw) <= MAX_OUTPUT_BYTES, 'Proxy bytes exceed limit')
    with av.open(io.BytesIO(raw), 'r', hwaccel=None) as check:
        require(len(check.streams.video) == 1 and not check.streams.audio, 'Expected a video-only preview')
        track = check.streams.video[0]
        require(track.codec_context.name == 'h264' and (track.width, track.height) == GEOMETRY
                and track.time_base == time_base and track.start_time == 0 and track.duration * time_base == end - start,
                'Reopened proxy track metadata differs')
        require([(p.pts, p.duration) for p in check.demux(track) if p.size] == list(spans.values()),
                'Reopened proxy packet intervals differ')
    with av.open(io.BytesIO(raw), 'r', hwaccel=None) as check:
        track = check.streams.video[0]
        track.codec_context.thread_count = 1
        track.codec_context.thread_type = 'NONE'
        require([f.pts for f in check.decode(track)] == [pts for pts, _ in spans.values()], 'Reopened frame clock differs')
    return raw, frames, time_base, packet_count


def run():
    started = time.monotonic()
    require(HERE == ROOT / 'artifacts/interpretability/FROZEN_VAL_REMAINING_MEDIA_20261109R1'
            and not OUTPUT.exists(), 'Expected new, independent video batch')
    registration = json.loads(pinned(REGISTRATION, REGISTRATION_SHA))
    cases = load_cases(registration)
    sources = load_sources(registration)
    av = media.load_av()
    results = []
    for case, registered in zip(cases, registration['cases']):
        sample = case['sample_id']
        source = sources[registered['dialogue']]
        duration = Fraction(case['source_crop_end_sample_exclusive'] - case['source_crop_first_sample'], RATE)
        start, end = map(Fraction, registered['reference_time_half_open'])
        require(end - start == duration and start == Fraction(registered['annotation'][0]) + Fraction(registered['crop'][0], RATE),
                'Video interval is not the frozen sample clock')
        destination = HERE / sample / 'original.mp4'
        row = dict(sample_id=sample, case_id=case['case_id'], partition='val', fixed_target_class=case['fixed_target_class'],
            reference_time_half_open=[str(start), str(end)], crop_half_open_samples=[case['source_crop_first_sample'],
                case['source_crop_end_sample_exclusive']], source_video_archive_member=source['member'],
            source_avi_sha256=source['sha256'], source_timeline_sha256=source['timeline_sha256'],
            target_camera_side=source['camera'][case['speaker']], camera_identity_verified=True,
            physical_lip_synchrony_verified=False, trained_visual_parent_bound=False, validation_inference_withheld=True)
        try:
            require(not destination.exists(), 'Preview destination exists')
            raw, frames, base, packets = encode(av, source, start, end, started + MAX_SECONDS)
            require(media.stat(source['path']) == source['identity'], 'Source AVI changed during decode')
            destination.parent.mkdir(exist_ok=True)
            with destination.open('xb') as stream:
                stream.write(raw)
            require(destination.read_bytes() == raw, 'Saved MP4 differs from checked bytes')
            row.update(status='passed', video=dict(path=destination.relative_to(HERE).as_posix(), bytes=len(raw),
                sha256=media.sha(destination), frame_count=len(frames), duration_s=float(duration), track_time_base=str(base),
                frames=frames, source_packets=packets, source_frames_checked=frames[-1]['display_ordinal'] + 1,
                source_packet_slots=source['packet_slots'], historical_decoded_images=len(source['native']),
                original_source_only=True, proxy_audio_stream_count=0, source_frames_interpolated=False))
        except (OSError, ValueError, av.error.FFmpegError) as error:
            row.update(status='failed', video=None, failure=f'{type(error).__name__}: {error}')
        results.append(row)
        print(json.dumps(dict(sample_id=sample, status=row['status'], failure=row.get('failure'),
            frames=(row['video'] or {}).get('frame_count'))), flush=True)
    media.write_json(OUTPUT, dict(schema_version=1, results=results, queue_sha256=media.QUEUE_SHA,
        extraction_receipt_sha256=media.sha(SOURCE / 'extraction_receipt_R1.json'), accounting_sha256=ACCOUNTING_SHA,
        camera_identity_receipt_sha256=CAMERAS_SHA, registration_sha256=REGISTRATION_SHA, producer_sha256=media.sha(Path(__file__)),
        model_calls=0, validation_inference_withheld=True, pyav_version=av.__version__,
        maximum_packets_per_case=MAX_PACKETS_PER_CASE, maximum_seconds=MAX_SECONDS,
        elapsed_seconds=time.monotonic() - started))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        run()
    else:
        completed = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--child'], cwd=ROOT,
                                   timeout=HARD_TIMEOUT_SECONDS, check=False)
        raise SystemExit(completed.returncode)
