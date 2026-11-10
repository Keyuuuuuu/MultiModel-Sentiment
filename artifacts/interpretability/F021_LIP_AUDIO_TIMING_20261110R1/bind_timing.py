"""Compare sealed independent original-media observations on the exact F021 clock."""

import base64
from fractions import Fraction
import io
import json
import re
import sys
import wave

from register_timing import HERE, ROOT, CASE, WORK, digest, encode, require


PROTOCOL_SHA = 'c2ba030b12e6f0aea36d0204b86e4a92361a7307ec0c54d4abebb62da324c491'
ACOUSTIC_SHA = '1ee8e491dff0b33836595ac7b6ebee6b0f01bad23cf2d370a3d536f52cf4ea7f'
NATIVE_SHA = '8ea110dc29fb684dcbb1d969b8b746f3e2a61ae33f92d6f3f5f553f2682931b7'
READER_A_SHA = 'e4e7777a46bce8f169142674e79e175b6dfbc67c41c58f817bb3ab8270164906'
READER_B_SHA = '4c59711671496ed158c80769a237b75c0dd338535960192f57154a56be3c3917'
SIDES = {'left': '左侧目标', 'right': '右侧对照'}
GROUPS = {'unshifted': '原时间', 'shift_earlier': '前移两帧', 'shift_later': '后移两帧', 'quiet': '安静对照'}


def pin(path, expected=None):
    path = path.resolve(strict=True)
    require(path.is_relative_to(ROOT / 'artifacts/interpretability'), 'Evidence escaped the research output area')
    raw = path.read_bytes()
    sha = digest(raw)
    require(expected is None or sha == expected, f'Unexpected digest for {path.name}')
    return raw, dict(path=path.relative_to(ROOT).as_posix(), sha256=sha, bytes=len(raw))


def read(path, sha=None):
    raw, proof = pin(path, sha)
    return json.loads(raw), proof


def verify_wav(protocol, acoustic):
    source = protocol['sources']['base_page']
    raw, _ = pin(ROOT / source['path'], source['sha256'])
    text, = re.findall(rb'<script id="cc-payload" type="application/json">([^<]+)</script>', raw)
    model = json.loads(text)
    require(model['case_id'] == CASE and model['fixed_target_class'] == 'sad', 'Replay model scope differs')
    wav = base64.b64decode(model['original_audio']['audio_data_uri'].removeprefix('data:audio/wav;base64,'), validate=True)
    require(digest(wav) == model['original_audio']['excerpt_wav_sha256'], 'Original replay WAV identity differs')
    with wave.open(io.BytesIO(wav), 'rb') as stream:
        require((stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes()) == (1, 2, 16000, 48000),
                'Original replay WAV format differs')
        require(digest(stream.readframes(48000)) == acoustic['original_pcm_sha256'], 'Acoustic source is not the replay PCM')
    return digest(wav)


def event_row(key, label, track, kind, interval, detail, agreement=True, seek=None):
    left, right = interval
    require(0 <= left < right <= 3, f'{key} leaves the registered time window')
    return dict(id=key, label=label, track=track, kind=kind, exact_s=list(map(str, interval)), seconds=list(map(float, interval)),
                seek_s=float((left + right) / 2 if seek is None else seek), detail=detail, agreement=agreement)


def acoustic_rows(acoustic, protocol):
    require(acoustic['case_id'] == CASE and acoustic['rate_hz'] == protocol['audio_rate'] and
            acoustic['native_frame_period_seconds'] == protocol['native_frame_period_s'] and
            acoustic['video_track_time_base'] == protocol['track_tick_s'] and
            list(map(Fraction, acoustic['dialogue_window_seconds_half_open'])) ==
            list(map(Fraction, protocol['source_window_half_open_s'])) and
            acoustic['visual_frames_read'] == acoustic['visual_reviews_read'] == acoustic['model_calls'] == 0 and
            acoustic['physical_lip_synchrony_verified'] is acoustic['physical_offset_applied'] is False,
            'Acoustic scope or clock differs')
    timeline, controls = [], {key: [] for key in GROUPS}
    period = Fraction(protocol['native_frame_period_s'])
    for event in acoustic['events']:
        interval = tuple(map(Fraction, event['playback_bracket_exact_s']))
        start, stop = event['bracket_samples']
        center = Fraction(event['center_sample'], protocol['audio_rate'])
        require(interval == (Fraction(start, protocol['audio_rate']), Fraction(stop, protocol['audio_rate'])) and
                interval[0] < center < interval[1] and center == Fraction(event['playback_center_exact_s']),
                'Acoustic sample/time join differs')
        timeline.append(event_row(event['id'], f'{event["id"]} 声能上升候选', 'acoustic', 'acoustic', interval,
                                  f'原声样本 {start}–{stop}，短窗 RMS 上升。', seek=center))
        controls['unshifted'].append((event['id'], interval))
        for name, multiplier, control in zip(('shift_earlier', 'shift_later'), (-2, 2), event['shifted_controls'], strict=True):
            offset = multiplier * period
            shifted = (interval[0] + offset, interval[1] + offset)
            require(Fraction(control['shift_exact_s']) == offset and shifted == tuple(map(Fraction, control['playback_bracket_exact_s'])),
                    'Placebo interval differs from its registered shift')
            if 0 <= shifted[0] < shifted[1] <= 3:
                controls[name].append((control['id'], shifted))
        quiet = event['quiet_control']
        if quiet is not None:
            quiet_interval = tuple(map(Fraction, quiet['playback_bracket_exact_s']))
            require(quiet_interval[1] - quiet_interval[0] == interval[1] - interval[0] and
                    quiet_interval == tuple(Fraction(index, protocol['audio_rate']) for index in quiet['bracket_samples']),
                    'Quiet control differs in length or exact sample clock')
            controls['quiet'].append((quiet['id'], quiet_interval))
            timeline.append(event_row(quiet['id'], f'{quiet["id"]} 安静对照', 'quiet', 'quiet', quiet_interval,
                                      f'与 {event["id"]} 同宽的低能量控制区间。'))
    require(len(controls['unshifted']) == acoustic['summary']['selected_events'] and
            len(controls['quiet']) == acoustic['summary']['quiet_controls'], 'Acoustic event counts differ')
    return timeline, controls


def compare(controls, agreed):
    comparison = []
    for kind, label in GROUPS.items():
        rows = []
        for identifier, (left, right) in controls[kind]:
            sides = {side: [] for side in SIDES}
            for event in agreed:
                if event['event_type'] != 'opening':
                    continue
                lo, hi = map(Fraction, event['exact_s'])
                if max(left, lo) < min(right, hi):
                    sides[event['track']].append(event['id'])
            rows.append(dict(id=identifier, exact_s=[str(left), str(right)], matches=sides))
        comparison.append(dict(kind=kind, label=label, eligible=len(rows), rows=rows,
                               left_overlap=sum(bool(row['matches']['left']) for row in rows),
                               right_overlap=sum(bool(row['matches']['right']) for row in rows)))
    return comparison


def verify_local_asset(record):
    file = (HERE / record['path']).resolve(strict=True)
    require(file.is_relative_to(HERE / 'video_review'), 'Native review asset leaves its scope')
    _, proof = pin(file, record['sha256'])
    require(proof['bytes'] == record['bytes'], f'Native review asset size differs: {file.name}')
    return {key: record[key] for key in ('path', 'sha256', 'bytes')}


def verify_frames(native, original, protocol):
    frames, old = native['frames'], original['video']['frames']
    bounds = protocol['native_ordinals']
    require(native['case_id'] == original['case_id'] == CASE and native['target_camera'] == original['target_camera_side'] == 'left' and
            native['physical_lip_synchrony_verified'] is native['trained_visual_parent_bound'] is False and
            native['acoustic_input_reads'] == native['model_calls'] == 0 and native['prior_native_bgr_frames_verified'] == 16 and
            native['native_yuv_frames_verified'] == native['native_bgr_hashes_generated'] == len(frames) == len(old) == 91 and
            [frame['display_ordinal'] for frame in frames] == list(range(bounds[0], bounds[1] + 1)) and
            native['track_time_base'] == original['video']['track_time_base'] == protocol['track_tick_s'],
            'Native frame roster or verification scope differs')
    start = Fraction(protocol['source_window_half_open_s'][0])
    tick = Fraction(protocol['track_tick_s'])
    for new, prior in zip(frames, old, strict=True):
        require(all(new[key] == prior[key] for key in ('display_ordinal', 'source_time_rational_seconds', 'preview_pts_ticks',
                                                      'preview_duration_ticks')) and
                new['native_yuv_sha256'] == prior['source_YUV_sha256'] and
                new['native_decoder_pts'] == prior['decoder_original_pts'] and
                max(0, Fraction(new['source_time_rational_seconds']) - start) == new['preview_pts_ticks'] * tick,
                f'Native frame clock or pixel identity differs at {new["display_ordinal"]}')
        verify_local_asset(new['image'])
    return {frame['display_ordinal']: frame for frame in frames}


def read_visual(reader, native):
    require(reader['case_id'] == CASE and reader['target_side'] == 'left' and reader['control_side'] == 'right' and
            reader['inspected_display_ordinal_range'] == [4099, 4189] and reader['method']['blinded_to_audio'] is True and
            reader['frame_index']['sha256'] == NATIVE_SHA, 'Reader was not bound to the registered video-only material')
    sheet_map = {sheet['path']: verify_local_asset(sheet) for sheet in native['contact_sheets']}
    require(len(sheet_map) == len(reader['contact_sheets']) == 12 and
            {(entry['sha256'], entry['bytes']) for entry in reader['contact_sheets']} ==
            {(entry['sha256'], entry['bytes']) for entry in sheet_map.values()}, 'Reader contact sheets differ')
    candidates = {}
    for event in reader['candidates']:
        side, kind = event['speaker_side'], event['event_type']
        lo, hi = event['last_baseline_ordinal'], event['first_changed_ordinal']
        key = (side, kind, lo, hi)
        require(side in SIDES and kind in ('opening', 'closing', 'narrowing') and 4099 < lo < hi < 4189 and hi - lo == 1 and key not in candidates and
                event['baseline_ordinals'] == [lo - 1, lo] and event['confirmation_ordinals'] == [hi, hi + 1],
                'Visual event must have a visible adjacent bracket with baseline and continuation')
        candidates[key] = event
    for item in reader['unresolved']:
        require(item['speaker_side'] in SIDES and 4099 <= item['first_display_ordinal'] <= item['last_display_ordinal'] <= 4189 and
                bool(item['reason']), 'Unresolved range differs from the registered video-only window')
    return candidates


def visual_rows(a, b, frames, protocol):
    tick = Fraction(protocol['track_tick_s'])

    def start(ordinal):
        return frames[ordinal]['preview_pts_ticks'] * tick

    def image_ref(ordinal):
        return dict(ordinal=ordinal, time_s=float(start(ordinal)), **verify_local_asset(frames[ordinal]['image']))

    rows, agreed = [], []
    for index, key in enumerate(sorted(a.keys() | b.keys()), 1):
        side, kind, lo, hi = key
        readers = [label for label, found in (('A', a), ('B', b)) if key in found]
        consensus = len(readers) == 2 and kind in ('opening', 'closing')
        motion = {'opening': '张口', 'closing': '闭口', 'narrowing': '开口收窄'}[kind]
        agreement = '共同记录' if consensus else f'读图 {readers[0]} 单独记录'
        row = event_row(f'V{index:02d}', f'{SIDES[side]}{motion} · {agreement}', side, 'visual', (start(lo), start(hi)),
                        f'相邻原帧 {lo}→{hi}，{agreement}。', agreement=consensus,
                        seek=start(hi) + frames[hi]['preview_duration_ticks'] * tick / 2)
        row.update(event_type=kind, readers=readers, frames=[image_ref(lo), image_ref(hi)])
        rows.append(row)
        if consensus:
            agreed.append(row)
    return rows, agreed


def unresolved_rows(readers, frames, protocol):
    tick = Fraction(protocol['track_tick_s'])
    result = []
    for reader in readers:
        label = reader['reader']
        for index, item in enumerate(reader['unresolved'], 1):
            side, lo, hi = (item[key] for key in ('speaker_side', 'first_display_ordinal', 'last_display_ordinal'))
            first, last = frames[lo], frames[hi]
            interval = (first['preview_pts_ticks'] * tick, (last['preview_pts_ticks'] + last['preview_duration_ticks']) * tick)
            result.append(event_row(f'U{label}{index:02d}', f'{SIDES[side]}未确认 · 读图 {label}', side, 'uncertain',
                                    interval, f'原帧 {lo}–{hi}。{item["reason"]}', agreement=False))
    return result


def build():
    protocol, protocol_pin = read(HERE / 'protocol_R1.json', PROTOCOL_SHA)
    acoustic, acoustic_pin = read(HERE / 'acoustic_R1.json', ACOUSTIC_SHA)
    native, native_pin = read(HERE / 'video_review/native_video_R1.json', NATIVE_SHA)
    reader_a, a_pin = read(HERE / 'visual_reader_A_R1.json', READER_A_SHA)
    reader_b, b_pin = read(HERE / 'visual_reader_B_R1.json', READER_B_SHA)
    require(reader_a['reader'] == 'A' and reader_b['reader'] == 'B' and reader_b['protocol_sha256'] == PROTOCOL_SHA,
            'Two separate source-only reviews are required')
    previous, prior_pins = {}, protocol['sources']
    for name in ('video_receipt', 'source_audio_clock'):
        source = prior_pins[name]
        previous[name], proof = read(ROOT / source['path'], source['sha256'])
        require(proof == source, 'Sealed original media receipt differs')
    old, clock = previous['video_receipt'], previous['source_audio_clock']
    require(clock['case_id'] == CASE and clock['local_source_audio_clock_agreement'] is True and
            clock['original_crop_pcm_sha256'] == acoustic['original_pcm_sha256'] and
            clock['selected_reference_lag_difference_samples'] == 0, 'Source-audio clock evidence differs')
    wav_sha = verify_wav(protocol, acoustic)
    frames = verify_frames(native, old, protocol)
    a, b = read_visual(reader_a, native), read_visual(reader_b, native)
    motion, agreed = visual_rows(a, b, frames, protocol)
    events, controls = acoustic_rows(acoustic, protocol)
    uncertain = unresolved_rows((reader_a, reader_b), frames, protocol)
    timeline = events + motion + uncertain
    require(len(timeline) == len({row['id'] for row in timeline}), 'Timeline event identifiers must be unique')
    comparison = compare(controls, agreed)
    summary = dict(native_frames=len(frames), acoustic_events=len(controls['unshifted']), quiet_controls=len(controls['quiet']),
                   reader_A_candidates=len(a), reader_B_candidates=len(b), agreed_visual_candidates=len(agreed),
                   unmatched_visual_candidates=len(motion) - len(agreed), unresolved_ranges=len(uncertain),
                   left_agreed_openings=sum(row['event_type'] == 'opening' and row['track'] == 'left' for row in agreed),
                   right_agreed_openings=sum(row['event_type'] == 'opening' and row['track'] == 'right' for row in agreed))
    sources = dict(prior_pins, protocol=protocol_pin, acoustic=acoustic_pin, native=native_pin, visual_A=a_pin, visual_B=b_pin)
    labels = {'protocol': '原时间与比较规则登记', 'acoustic': '独立声能候选与控制', 'native': '91 张原帧取证',
              'visual_A': '独立读图 A', 'visual_B': '独立读图 B'}
    links = [dict(label=label, href=(ROOT / sources[key]['path']).relative_to(HERE).as_posix(),
                  sha256=sources[key]['sha256']) for key, label in labels.items()]
    links.extend(dict(label=f'{SIDES[sheet["camera"]]}原帧 {sheet["display_ordinals"][0]}–{sheet["display_ordinals"][-1]}',
                      href=sheet['path'], sha256=sheet['sha256']) for sheet in native['contact_sheets'])
    return dict(schema_version=1, work_package=WORK, case_id=CASE, fixed_target_class='sad',
                summary=summary, timeline=timeline, comparison=comparison, view_links=links, sources=sources,
                playback_wav_sha256=wav_sha, video_sha256=old['video']['sha256'], local_source_audio_clock_agreement=True,
                physical_lip_synchrony_verified=False, physical_offset_applied=False, trained_visual_parent_bound=False,
                model_calls=0, validation_tensor_reads=0)


def main():
    data = build()
    raw = encode(data)
    file = HERE / 'timing_R1.json'
    if sys.argv[1:] == ['--check']:
        require(file.read_bytes() == raw, 'Saved F021 timing join differs')
    elif not sys.argv[1:]:
        with file.open('xb') as stream:
            stream.write(raw)
    else:
        raise SystemExit('Use --check or no argument.')
    print(json.dumps(dict(sha256=digest(raw), summary=data['summary'], comparison=data['comparison']), ensure_ascii=False))


if __name__ == '__main__':
    main()
