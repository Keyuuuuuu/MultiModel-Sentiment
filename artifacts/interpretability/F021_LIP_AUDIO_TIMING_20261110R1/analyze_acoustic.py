"""Reproduce the preregistered F021 original-PCM RMS candidates, without image reads."""

import argparse
from fractions import Fraction
import hashlib
from io import BytesIO
from itertools import accumulate
import json
from math import sqrt
from pathlib import Path
import struct
import wave


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REGISTRATION_SHA = '07d5c43e0c44e38505489cbc62694f371e4a2f72f7de516033ceddc39f9dd1f4'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_pin(pin):
    path = (ROOT / pin['path']).resolve(strict=True)
    require(path.is_relative_to(ROOT) and path.relative_to(ROOT).as_posix() == pin['path'],
            f'Noncanonical source path: {pin["path"]}')
    raw = path.read_bytes()
    require(sha(raw) == pin['sha256'] and len(raw) == pin['bytes'], f'Source pin differs: {path}')
    return raw


def source_data(registration):
    pins = registration['inputs']
    manifest = json.loads(read_pin(pins['sealed_replay_manifest']))
    receipts = {}
    for key in ('video_receipt', 'audio_clock_receipt', 'av_binding_receipt'):
        pin = pins[key]
        require(manifest['files'][Path(pin['path']).name] == {name: pin[name] for name in ('sha256', 'bytes')},
                f'Prior replay manifest does not pin {key}')
        receipt = json.loads(read_pin(pin))
        require(receipt['case_id'] == registration['case_id'] and receipt['physical_lip_synchrony_verified'] is False,
                f'Prior replay case or physical scope differs: {key}')
        receipts[key] = receipt
    source = registration['original_audio']
    video, clock, binding = (receipts[key] for key in ('video_receipt', 'audio_clock_receipt', 'av_binding_receipt'))
    wav_pin = pins['original_utterance_wav']
    require(binding['video_receipt_sha256'] == pins['video_receipt']['sha256']
            and binding['audio_clock_receipt_sha256'] == pins['audio_clock_receipt']['sha256']
            and video['sample_id'] == clock['sample_id'] == registration['sample_id']
            and video['partition'] == clock['partition'] == registration['partition'] == 'train'
            and binding['fixed_target_class'] == video['fixed_target_class'] == 'sad'
            and clock['local_source_audio_clock_agreement'] is True
            and clock['physical_offset_applied'] is video['physical_offset_applied'] is False
            and clock['selected_dialogue_pcm_exact_at_best_lag'] is True
            and clock['selected_channels'] == {'avi': 1, 'dialogue': 1}
            and clock['source_identities']['utterance']['sha256'] == binding['original_source_wav_sha256'] == wav_pin['sha256']
            and clock['crop_half_open_samples'] == video['crop_half_open_samples'] == source['crop_utterance_samples_half_open']
            and clock['reference_time_half_open'] == video['reference_time_half_open'] == source['dialogue_window_seconds_half_open'],
            'Original recording, local audio timebase or source case differs')

    first, stop = source['crop_utterance_samples_half_open']
    rate = source['rate_hz']
    with wave.open(BytesIO(read_pin(wav_pin))) as stream:
        require((stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes(), stream.getcomptype())
                == (source['channels'], source['sample_width_bytes'], rate, source['utterance_frames'], 'NONE'),
                'Original mono PCM16 waveform layout differs')
        stream.setpos(first)
        crop = stream.readframes(stop - first)
    require(len(crop) == 2 * (stop - first) == 2 * registration['limits']['registered_audio_crop_samples']
            and sha(crop) == source['crop_pcm_sha256'] == clock['original_crop_pcm_sha256'] == binding['original_crop_pcm_sha256'],
            'Frozen original PCM crop bytes differ')

    tick = Fraction(video['video']['track_time_base'])
    start, end = map(Fraction, source['dialogue_window_seconds_half_open'])
    require(tick == Fraction(registration['projection']['video_track_time_base']) and end - start == Fraction(stop - first, rate),
            'Video timebase or source utterance duration differs')
    frames = video['video']['frames']
    require(len(frames) == video['video']['frame_count'] == registration['limits']['native_video_receipt_rows'],
            'Frozen original video timing rows differ')
    cursor = 0
    for frame in frames:
        require(frame['preview_pts_ticks'] == cursor and frame['preview_duration_ticks'] > 0
                and Fraction(cursor) * tick == max(Fraction(0), Fraction(frame['source_time_rational_seconds']) - start),
                'Frozen source and replay video presentation intervals differ')
        cursor += frame['preview_duration_ticks']
    require(cursor * tick == end - start, 'Frozen video and original audio playback endpoints differ')
    return [sample for (sample,) in struct.iter_unpack('<h', crop)], frames, tick, start


def lattice(samples, feature):
    prefix = list(accumulate((sample * sample for sample in samples), initial=0))
    width = feature['window_samples']
    minimum = feature['minimum_post_rms_pcm_units'] ** 2 * width
    rise = feature['minimum_post_to_pre_square_sum_ratio']
    persist = Fraction(feature['minimum_persistence_to_post_square_sum_ratio'])
    regularizer = feature['rank_regularizer_rms_pcm_units'] ** 2 * width
    first, stop = feature['eligible_centers_half_open']
    rows = []
    for center in range(first, stop, feature['stride_samples']):
        require(0 <= center - width < center + 2 * width <= len(samples), 'Lattice support leaves original PCM crop')
        pre = prefix[center] - prefix[center - width]
        post = prefix[center + width] - prefix[center]
        persistence = prefix[center + 2 * width] - prefix[center + width]
        eligible = post >= minimum and post >= pre * rise and persistence >= persist * post
        rank = Fraction(post + regularizer, pre + regularizer)
        rows.append(dict(center_sample=center, pre_square_sum=pre, post_square_sum=post,
                         persistence_square_sum=persistence, qualifies_as_rise=eligible,
                         regularized_rank_exact=str(rank)))
    return rows


def choose_candidates(rows, feature):
    separation = feature['minimum_candidate_separation_samples']
    eligible = sorted((row for row in rows if row['qualifies_as_rise']),
                      key=lambda row: (-Fraction(row['regularized_rank_exact']),
                                       -(row['post_square_sum'] - row['pre_square_sum']), row['center_sample']))
    candidates = []
    for rank, row in enumerate(eligible, 1):
        if all(abs(row['center_sample'] - previous['center_sample']) >= separation for previous in candidates):
            candidates.append(dict(row, rank_among_eligible=rank))
        if len(candidates) == feature['max_candidates']:
            break
    return sorted(candidates, key=lambda row: row['center_sample'])


def quiet_matches(rows, candidates, controls):
    pool_size = (len(rows) + 3) // 4
    quiet = sorted(rows, key=lambda row: (row['pre_square_sum'] + row['post_square_sum'], row['center_sample']))[:pool_size]
    ratio = controls['quiet_max_post_pre_ratio_each_direction']
    separation = controls['quiet_minimum_separation_from_any_selected_onset_and_prior_quiet_samples']
    blocked = [row['center_sample'] for row in candidates]
    matches = []
    for candidate in candidates:
        eligible = [row for row in quiet if max(row['pre_square_sum'], row['post_square_sum'])
                    <= ratio * min(row['pre_square_sum'], row['post_square_sum'])
                    and all(abs(row['center_sample'] - center) >= separation for center in blocked)]
        match = min(eligible, key=lambda row: (abs(row['center_sample'] - candidate['center_sample']), row['center_sample']), default=None)
        matches.append(match)
        if match is not None:
            blocked.append(match['center_sample'])
    return matches, pool_size


def native_overlaps(bracket, frames, tick):
    low, high = bracket
    rows = []
    for frame in frames:
        pts = frame['preview_pts_ticks']
        stop = pts + frame['preview_duration_ticks']
        if pts * tick < high and low < stop * tick:
            rows.append(dict(display_ordinal=frame['display_ordinal'], decoder_original_pts=frame['decoder_original_pts'],
                             preview_pts_ticks=pts, preview_duration_ticks=frame['preview_duration_ticks'],
                             playback_frame_exact_s=[str(pts * tick), str(stop * tick)],
                             source_frame_exact_s=frame['source_time_rational_seconds']))
    require(bool(rows), 'Audio bracket does not intersect the original video timing map')
    return rows


def timing(center, rate, width, frames, tick, dialogue_start, shift=Fraction(0)):
    boundary = Fraction(center, rate) + shift
    bracket = boundary - Fraction(width, rate), boundary + Fraction(width, rate)
    require(Fraction(0) <= bracket[0] < bracket[1] <= Fraction(3), 'Bracket leaves the fixed replay window')
    return dict(playback_center_exact_s=str(boundary), playback_bracket_exact_s=list(map(str, bracket)),
                dialogue_bracket_exact_s=[str(dialogue_start + value) for value in bracket],
                native_interval_overlaps=native_overlaps(bracket, frames, tick))


def event(row, identifier, rate, width, frames, tick, start):
    center = row['center_sample']
    metrics = dict(row)
    for key in ('pre', 'post', 'persistence'):
        metrics[f'{key}_rms_pcm_units'] = sqrt(row[f'{key}_square_sum'] / width)
    return dict(id=identifier, center_sample=center, bracket_samples=[center - width, center + width],
                before_samples=[center - width, center], after_samples=[center, center + width],
                persistence_samples=[center + width, center + 2 * width], feature=metrics,
                **timing(center, rate, width, frames, tick, start))


def build():
    registration_raw = (HERE / 'acoustic_registration_R1.json').read_bytes()
    require(sha(registration_raw) == REGISTRATION_SHA, 'Acoustic protocol was changed after registration')
    registration = json.loads(registration_raw)
    samples, frames, tick, start = source_data(registration)
    feature, controls = registration['feature'], registration['controls']
    rate, width = registration['original_audio']['rate_hz'], feature['window_samples']
    rows = lattice(samples, feature)
    candidates = choose_candidates(rows, feature)
    matches, quiet_pool = quiet_matches(rows, candidates, controls)
    shifts = tuple(map(Fraction, controls['shift_offsets_exact_seconds']))
    require(len(candidates) <= registration['limits']['maximum_acoustic_candidates']
            and shifts == tuple(sign * 2 * Fraction(registration['projection']['native_frame_period_seconds']) for sign in (-1, 1)),
            'Frozen maximum candidate or placebo timing policy differs')
    events = []
    for index, (candidate, quiet) in enumerate(zip(candidates, matches, strict=True), 1):
        item = event(candidate, f'A{index:02d}', rate, width, frames, tick, start)
        item['quiet_control'] = event(quiet, f'Q{index:02d}', rate, width, frames, tick, start) if quiet is not None else None
        item['shifted_controls'] = [dict(id=f'S{index:02d}{"L" if shift < 0 else "R"}', shift_exact_s=str(shift),
                                         **timing(candidate['center_sample'], rate, width, frames, tick, start, shift))
                                    for shift in shifts]
        events.append(item)
    return dict(schema_version=1, work_package=registration['work_package'], case_id=registration['case_id'],
                sample_id=registration['sample_id'], registration_sha256=REGISTRATION_SHA, inputs=registration['inputs'],
                rate_hz=rate, original_pcm_sha256=registration['original_audio']['crop_pcm_sha256'],
                original_crop_utterance_samples_half_open=registration['original_audio']['crop_utterance_samples_half_open'],
                dialogue_window_seconds_half_open=registration['original_audio']['dialogue_window_seconds_half_open'],
                video_track_time_base=str(tick), native_frame_period_seconds=registration['projection']['native_frame_period_seconds'],
                events=events, lattice=rows, summary=dict(lattice_positions=len(rows),
                    qualifying_positions=sum(row['qualifies_as_rise'] for row in rows), selected_events=len(events),
                    quiet_pool_positions=quiet_pool, quiet_controls=sum(item['quiet_control'] is not None for item in events),
                    shifted_controls=sum(len(item['shifted_controls']) for item in events)),
                scope='Original PCM RMS-rise candidates with exact frame-interval projection. The 40 ms acoustic bracket is descriptive and is not an estimate of onset time or a phoneme boundary.',
                visual_frames_read=0, visual_reviews_read=0, model_calls=0, archive_member_reads=0,
                physical_lip_synchrony_verified=False, physical_lag_estimated=False, physical_offset_applied=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Reproduce the sealed result without writing')
    args = parser.parse_args()
    result = build()
    raw = (json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    path = HERE / 'acoustic_R1.json'
    if args.check:
        require(path.read_bytes() == raw, 'Acoustic-only readback differs')
    else:
        with path.open('xb') as stream:
            stream.write(raw)
    print(json.dumps(result['summary'], sort_keys=True))


if __name__ == '__main__':
    main()
