"""Check the F033 exported MP4, PCM and source-frame boundaries independently."""

from fractions import Fraction
import gzip
import io
import json
import re
import runpy
import sys
import wave

from build_video import CASE, CROP, ENCODER, ENCODER_SHA, HERE, MEMBER, ORDINALS, ROOT, WINDOW, pin, require, sha


PERIOD = Fraction(100, 2997)


def check():
    raw, receipt_pin = pin(HERE / 'video_receipt_R1.json')
    receipt = json.loads(raw)
    require(receipt['case_id'] == CASE and receipt['source_video_archive_member'] == MEMBER and
            receipt['crop_half_open_samples'] == CROP and tuple(map(Fraction, receipt['reference_time_half_open'])) == WINDOW and
            receipt['camera_identity_verified'] is True and receipt['target_camera_side'] == 'right' and
            receipt['numerical_exclusion_status'] == 'excluded_quality_gate' and receipt['controls_executed'] is False and
            receipt['physical_lip_synchrony_verified'] is receipt['trained_visual_parent_bound'] is False and
            receipt['model_calls'] == 0, 'Preview scope or original source interval differs')
    video = receipt['video']
    mp4, video_pin = pin(HERE / video['path'], video['sha256'], video['bytes'])
    audio = receipt['source_pins']['playback_wav']
    wav, wav_pin = pin(ROOT / audio['path'], receipt['playback_wav_sha256'], audio['bytes'])
    with wave.open(io.BytesIO(wav), 'rb') as stream:
        require((stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes()) == (1, 2, 16000, CROP[1]),
                'Frozen original audio WAV format differs')
        pcm = stream.readframes(CROP[1])
    require(len(pcm) == CROP[1] * 2 and Fraction(CROP[1], 16000) == WINDOW[1] - WINDOW[0],
            'Audio and picture durations differ')
    timeline = receipt['source_pins']['timeline']
    timeline_gz, timeline_pin = pin(ROOT / timeline['path'], timeline['sha256'], timeline['bytes'])
    with gzip.GzipFile(fileobj=io.BytesIO(timeline_gz)) as stream:
        raw = stream.read(4 * 1024**2 + 1)
    require(len(raw) <= 4 * 1024**2, 'Source timeline exceeds its scope')
    original = json.loads(raw)
    require(original['member'] == MEMBER and original['source_sha256'] == receipt['source_avi_sha256'],
            'Original timeline differs')
    tick = Fraction(video['track_time_base'])
    spans = []
    for ordinal, frame in zip(range(ORDINALS[0], ORDINALS[1] + 1), video['frames'], strict=True):
        source = original['frames'][ordinal]
        require(frame['display_ordinal'] == ordinal and Fraction(frame['source_time_rational_seconds']) == ordinal * PERIOD and
                frame['coded_VOP_clock'] == source['coded_VOP_clock'] and
                Fraction(source['relative_AVI_time_numerator'], source['relative_AVI_time_denominator']) == ordinal * PERIOD and
                re.fullmatch('[0-9a-f]{64}', frame['source_YUV_sha256']), 'Source display frame identity differs')
        first = max(WINDOW[0], ordinal * PERIOD) - WINDOW[0]
        last = min(WINDOW[1], (ordinal + 1) * PERIOD) - WINDOW[0]
        require(last > first and frame['preview_pts_ticks'] * tick == first and
                frame['preview_duration_ticks'] * tick == last - first, 'Preview frame span differs')
        spans.append((frame['preview_pts_ticks'], frame['preview_duration_ticks']))
    require(len(spans) == video['frame_count'] == 68 and spans[0][0] == 0 and
            all(begin + width == after for (begin, width), (after, _) in zip(spans, spans[1:])) and
            sum(spans[-1]) * tick == Fraction(CROP[1], 16000), 'Picture does not cover the exact PCM duration')
    pin(ENCODER, ENCODER_SHA)
    media = runpy.run_path(str(ENCODER))['media']
    av = media.load_av()
    with av.open(io.BytesIO(mp4), 'r', hwaccel=None) as reader:
        require(len(reader.streams.video) == 1 and len(reader.streams.audio) == 0, 'Expected original-picture proxy stream only')
        track = reader.streams.video[0]
        require(track.codec_context.name == 'h264' and (track.width, track.height) == (480, 320) and
                track.time_base == tick and track.start_time == 0 and track.duration * tick == Fraction(CROP[1], 16000) and
                [(packet.pts, packet.duration) for packet in reader.demux(track) if packet.size] == spans,
                'Actual MP4 track or packet timings differ')
    return dict(schema_version=1, status='passed', case_id=CASE, video_receipt=receipt_pin, video=video_pin,
                original_timeline=timeline_pin, playback_wav=wav_pin, original_pcm_sha256=sha(pcm),
                exact_duration_s=str(Fraction(CROP[1], 16000)), picture_packets_checked=len(spans),
                original_avi_decodes_in_readback=0, model_calls=0, physical_lip_synchrony_verified=False)


def main():
    result = check()
    raw = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    file = HERE / 'video_readback_R1.json'
    if sys.argv[1:] == ['--check']:
        require(file.read_bytes() == raw, 'Saved video readback differs')
    elif not sys.argv[1:]:
        with file.open('xb') as stream:
            stream.write(raw)
    else:
        raise SystemExit('Use --check or no argument.')
    print(json.dumps(dict(status=result['status'], packets=result['picture_packets_checked'], sha256=sha(raw))))


if __name__ == '__main__':
    main()
