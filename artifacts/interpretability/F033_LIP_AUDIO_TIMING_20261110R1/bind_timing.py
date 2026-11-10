"""Bind F033 visual readings and original-sound evidence on the frozen clock."""

from fractions import Fraction
import io
import json
import sys
import wave

from register_timing import CASE, HERE, ROOT, WORK, digest, encode, pin, require


PROTOCOL_SHA = '3ea6c647245770b4881e23c702f8b13109e61863f80f8634cb2a840b1d59f71a'
SIDES = {'right': '右侧目标', 'left': '左侧对照'}
MOTIONS = {'opening': '张口', 'closing': '闭口', 'narrowing': '开口收窄'}
GROUPS = {'original': '原时间', 'early': '前移两帧', 'late': '后移两帧', 'quiet': '低能量对照'}


def read(path, expected=None, size=None):
    raw, proof = pin(path, expected, size)
    return json.loads(raw), proof


def local_asset(record):
    file = (HERE / record['path']).resolve(strict=True)
    require(file.is_relative_to(HERE / 'video_review'), 'Native frame asset left its scope')
    pin(file, record['sha256'], record['bytes'])
    return {key: record[key] for key in ('path', 'bytes', 'sha256')}


def original_sources(protocol, native, acoustic):
    pins = protocol['sources']
    picture, readback, clock = (read(ROOT / pins[key]['path'], pins[key]['sha256'], pins[key]['bytes'])[0]
                                for key in ('video_receipt', 'video_readback', 'source_audio_clock'))
    require(picture['case_id'] == readback['case_id'] == clock['case_id'] == native['case_id'] == acoustic['case_id'] == CASE and
            picture['target_camera_side'] == native['target_camera'] == 'right' and picture['camera_identity_verified'] is True and
            picture['numerical_exclusion_status'] == 'excluded_quality_gate' and picture['controls_executed'] is False and
            clock['local_source_audio_clock_agreement'] is True and
            picture['reference_time_half_open'] == protocol['source_window_half_open_s'] and
            list(map(Fraction, acoustic['dialogue_window_seconds_half_open'])) == list(map(Fraction, protocol['source_window_half_open_s'])) and
            native['track_time_base'] == acoustic['video_track_time_base'] == protocol['track_tick_s'] and
            acoustic['rate_hz'] == protocol['audio_rate'] and acoustic['native_frame_period_seconds'] == protocol['native_frame_period_s'] and
            native['acoustic_input_reads'] == acoustic['visual_frames_read'] == acoustic['visual_reviews_read'] == 0 and
            native['model_calls'] == acoustic['model_calls'] == 0, 'Original case, clock or evidence separation differs')
    wav = picture['source_pins']['playback_wav']
    raw, _ = pin(ROOT / wav['path'], wav['sha256'], wav['bytes'])
    with wave.open(io.BytesIO(raw), 'rb') as stream:
        count, rate = protocol['clip_length_samples'], protocol['audio_rate']
        require((stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes()) == (1, 2, rate, count),
                'Frozen original waveform format differs')
        pcm = stream.readframes(count)
    require(digest(pcm) == acoustic['original_pcm_sha256'] == readback['original_pcm_sha256'] == clock['original_crop_pcm_sha256'],
            'Acoustic candidates use different PCM')
    return picture


def original_frames(protocol, native, picture):
    frames = {}
    old = picture['video']['frames']
    start, stop = protocol['native_ordinals']
    tick = Fraction(protocol['track_tick_s'])
    origin = Fraction(protocol['source_window_half_open_s'][0])
    require(len(native['frames']) == native['native_yuv_frames_verified'] == len(old) == stop - start + 1,
            'Expected all registered original frames')
    for ordinal, fresh, saved in zip(range(start, stop + 1), native['frames'], old, strict=True):
        require(fresh['display_ordinal'] == saved['display_ordinal'] == ordinal and
                all(fresh[key] == saved[key] for key in ('source_time_rational_seconds', 'preview_pts_ticks', 'preview_duration_ticks')) and
                fresh['native_decoder_pts'] == saved['decoder_original_pts'] and
                fresh['native_yuv_sha256'] == saved['source_YUV_sha256'] and
                fresh['preview_pts_ticks'] * tick == max(0, Fraction(fresh['source_time_rational_seconds']) - origin),
                f'Original frame {ordinal} differs')
        local_asset(fresh['image'])
        frames[ordinal] = fresh
    return frames


def event(key, track, kind, label, interval, note, duration, seek=None, **fields):
    lo, hi = interval
    require(0 <= lo < hi <= duration, f'{key} is outside the registered clip')
    return dict(id=key, track=track, kind=kind, label=label, exact_s=[str(lo), str(hi)], seconds=[float(lo), float(hi)],
                seek_s=float((lo + hi) / 2 if seek is None else seek), note=note, **fields)


def acoustic_events(acoustic, duration, period, rate):
    marks, groups = [], {name: [] for name in GROUPS}

    def bounds(row):
        interval = tuple(map(Fraction, row['playback_bracket_exact_s']))
        require(interval == tuple(Fraction(sample, rate) for sample in row['bracket_samples']), 'Acoustic sample clock differs')
        return interval

    for row in acoustic['events']:
        key, interval = row['id'], bounds(row)
        marks.append(event(key, 'acoustic', 'acoustic', f'{key} 声能上升', interval, '相邻原声短窗的声能变化。', duration,
                           seek=Fraction(row['center_sample'], rate)))
        groups['original'].append((key, interval))
        for name, sign, shift in zip(('early', 'late'), (-2, 2), row['shifted_controls'], strict=True):
            offset = sign * period
            shifted = tuple(value + offset for value in interval)
            require(Fraction(shift['shift_exact_s']) == offset and shifted == tuple(map(Fraction, shift['playback_bracket_exact_s'])),
                    'Time-shift control differs from the registered two-frame shift')
            if 0 <= shifted[0] < shifted[1] <= duration:
                groups[name].append((shift['id'], shifted))
        quiet = row['quiet_control']
        if quiet is not None:
            quiet_interval = bounds(quiet)
            require(quiet_interval[1] - quiet_interval[0] == interval[1] - interval[0], 'Quiet control width differs')
            groups['quiet'].append((quiet['id'], quiet_interval))
            marks.append(event(quiet['id'], 'quiet', 'quiet', f'{quiet["id"]} 低能量对照', quiet_interval,
                               f'与 {key} 同宽的原声对照。', duration))
    return marks, groups


def visual_events(readers, native_pin, sheets, frames, tick, duration):
    marks, candidates = [], {}
    for reader in readers:
        label = reader['reader']
        require(reader['case_id'] == CASE and reader['method']['blinded_to_audio'] is True and
                reader['frame_index']['sha256'] == native_pin['sha256'] and reader['target_side'] == 'right' and
                reader['control_side'] == 'left' and reader['inspected_display_ordinal_range'] == [min(frames), max(frames)] and
                sorted((sheet['sha256'], sheet['bytes']) for sheet in reader['contact_sheets']) ==
                sorted((sheet['sha256'], sheet['bytes']) for sheet in sheets), 'Video-only reader evidence differs')
        seen = set()
        for value in reader['candidates']:
            side, motion, lo, hi = (value[key] for key in ('speaker_side', 'event_type', 'last_baseline_ordinal', 'first_changed_ordinal'))
            key = (side, motion, lo, hi)
            require(key not in seen and side in SIDES and motion in MOTIONS and hi == lo + 1 and
                    min(frames) < lo < hi < max(frames) and value['baseline_ordinals'] == [lo - 1, lo] and
                    value['confirmation_ordinals'] == [hi, hi + 1], 'Candidate lacks adjacent readable evidence')
            seen.add(key)
            candidates.setdefault(key, []).append((label, value['note']))
        for number, value in enumerate(reader['unresolved'], 1):
            side, lo, hi = (value[key] for key in ('speaker_side', 'first_display_ordinal', 'last_display_ordinal'))
            require(side in SIDES and lo in frames and hi in frames and lo <= hi and value['reason'], 'Uncertain range differs')
            end = frames[hi]['preview_pts_ticks'] + frames[hi]['preview_duration_ticks']
            marks.append(event(f'U{label}{number:02d}', side, 'uncertain', f'{SIDES[side]}未确认 · 读图 {label}',
                               (frames[lo]['preview_pts_ticks'] * tick, end * tick),
                               f'原帧 {lo}–{hi}。{value["reason"]}', duration))
    agreed = []
    for index, ((side, motion, lo, hi), evidence) in enumerate(sorted(candidates.items(), key=lambda item: item[0][2]), 1):
        before, after = frames[lo], frames[hi]
        participants = [label for label, _ in evidence]
        matches = participants == ['A', 'B']
        mark = event(f'V{index:02d}', side, 'visual', f'{SIDES[side]}{MOTIONS[motion]} · ' + ('两次读图' if matches else f'读图 {participants[0]}'),
                     (before['preview_pts_ticks'] * tick, after['preview_pts_ticks'] * tick),
                     f'原帧 {lo}→{hi}。' + ' '.join(note for _, note in evidence), duration,
                     seek=(after['preview_pts_ticks'] + Fraction(after['preview_duration_ticks'], 2)) * tick,
                     agreement=matches, readers=participants, motion=motion,
                     frames=[dict(ordinal=row['display_ordinal'], **local_asset(row['image'])) for row in (before, after)])
        marks.append(mark)
        if matches and motion == 'opening':
            agreed.append(mark)
    return marks, agreed


def compare(groups, agreed):
    summaries = []
    for key, label in GROUPS.items():
        rows = []
        for sound, (first, last) in groups[key]:
            matches = []
            for picture in agreed:
                lo, hi = map(Fraction, picture['exact_s'])
                start, end = max(first, lo), min(last, hi)
                if start < end:
                    matches.append(dict(camera=picture['track'], acoustic_id=sound, visual_id=picture['id'],
                                        exact_s=[str(start), str(end)], duration_s=str(end - start)))
            rows.append(dict(id=sound, exact_s=[str(first), str(last)], matches=matches))
        summaries.append(dict(kind=key, label=label, eligible=len(rows), rows=rows,
                              right_overlap=sum(any(hit['camera'] == 'right' for hit in row['matches']) for row in rows),
                              left_overlap=sum(any(hit['camera'] == 'left' for hit in row['matches']) for row in rows)))
    return summaries


def build():
    protocol, protocol_pin = read(HERE / 'protocol_R1.json', PROTOCOL_SHA)
    acoustic, acoustic_pin = read(HERE / 'acoustic_R1.json')
    native, native_pin = read(HERE / 'video_review/native_video_R1.json')
    a, a_pin = read(HERE / 'visual_reader_A_R1.json')
    b, b_pin = read(HERE / 'visual_reader_B_R1.json')
    require(a['reader'] == 'A' and b['reader'] == 'B' and b['protocol_sha256'] == PROTOCOL_SHA, 'Two independent readers required')
    picture = original_sources(protocol, native, acoustic)
    frames = original_frames(protocol, native, picture)
    tick, period = Fraction(protocol['track_tick_s']), Fraction(protocol['native_frame_period_s'])
    duration = Fraction(protocol['clip_length_samples'], protocol['audio_rate'])
    sheets = native['contact_sheets']
    for sheet in sheets:
        local_asset(sheet)
    audio_marks, controls = acoustic_events(acoustic, duration, period, protocol['audio_rate'])
    video_marks, agreed = visual_events((a, b), native_pin, sheets, frames, tick, duration)
    comparison = compare(controls, agreed)
    timeline = sorted(audio_marks + video_marks, key=lambda row: (row['seconds'][0], row['id']))
    require(len(timeline) == len({row['id'] for row in timeline}), 'Timeline keys differ')
    local_links = [('protocol_R1.json', protocol_pin, '核验规则'), ('acoustic_R1.json', acoustic_pin, '原声候选和对照'),
                   ('video_review/native_video_R1.json', native_pin, '68 张原帧来源'), ('visual_reader_A_R1.json', a_pin, '独立读图 A'),
                   ('visual_reader_B_R1.json', b_pin, '独立读图 B')]
    links = [dict(href=name, sha256=proof['sha256'], label=label) for name, proof, label in local_links]
    links.extend(dict(href=sheet['path'], sha256=sheet['sha256'],
                      label=f'{SIDES[sheet["camera"]]}原帧 {sheet["display_ordinals"][0]}–{sheet["display_ordinals"][-1]}') for sheet in sheets)
    summary = dict(native_frames=len(frames), acoustic_events=len(controls['original']), quiet_controls=len(controls['quiet']),
                   reader_A_candidates=len(a['candidates']), reader_B_candidates=len(b['candidates']),
                   right_agreed_openings=sum(item['track'] == 'right' for item in agreed),
                   left_agreed_openings=sum(item['track'] == 'left' for item in agreed),
                   single_reader_events=sum(row['kind'] == 'visual' and not row['agreement'] for row in video_marks),
                   uncertain_ranges=sum(row['kind'] == 'uncertain' for row in video_marks),
                   right_original_overlaps=comparison[0]['right_overlap'])
    return dict(schema_version=1, case_id=CASE, work_package=WORK, fixed_target_class='neu', duration_s=float(duration),
                summary=summary, timeline=timeline, comparison=comparison, links=links, source_pins=dict(
                    **protocol['sources'], protocol=protocol_pin, acoustic=acoustic_pin, native=native_pin, visual_A=a_pin, visual_B=b_pin),
                visual_handoff=protocol['visual_handoff'], numerical_exclusion_status='excluded_quality_gate', controls_executed=False,
                physical_lip_synchrony_verified=False, trained_visual_parent_bound=False, model_calls=0)


def main():
    result = build()
    raw = encode(result)
    file = HERE / 'timing_R1.json'
    if sys.argv[1:] == ['--check']:
        require(file.read_bytes() == raw, 'Saved timing readback differs')
    elif not sys.argv[1:]:
        with file.open('xb') as stream:
            stream.write(raw)
    else:
        raise SystemExit('Use --check or no argument.')
    print(json.dumps(dict(sha256=digest(raw), summary=result['summary'], comparison=result['comparison']), ensure_ascii=False))


if __name__ == '__main__':
    main()
