"""Independent stdlib verification of the sealed F021 timing comparison."""

import argparse
import base64
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import wave


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CASE = 'fold0:train:Ses03F_impro02_F021:sad'
SOURCES = {
    'protocol': ('protocol_R1.json', 'c2ba030b12e6f0aea36d0204b86e4a92361a7307ec0c54d4abebb62da324c491'),
    'acoustic_registration': ('acoustic_registration_R1.json', '07d5c43e0c44e38505489cbc62694f371e4a2f72f7de516033ceddc39f9dd1f4'),
    'acoustic': ('acoustic_R1.json', '1ee8e491dff0b33836595ac7b6ebee6b0f01bad23cf2d370a3d536f52cf4ea7f'),
    'native': ('video_review/native_video_R1.json', '8ea110dc29fb684dcbb1d969b8b746f3e2a61ae33f92d6f3f5f553f2682931b7'),
    'visual_A': ('visual_reader_A_R1.json', 'e4e7777a46bce8f169142674e79e175b6dfbc67c41c58f817bb3ab8270164906'),
    'visual_B': ('visual_reader_B_R1.json', '4c59711671496ed158c80769a237b75c0dd338535960192f57154a56be3c3917'),
    'timing': ('timing_R1.json', 'b9d49fd1303713afe0e100e3e45c1ca71e4794ba9d74ae92414a18fd1f0a95f8'),
}
OLD_NATIVE_SHA = '7cfeaf88f4f27b305ce5825c22e9d6c7767c8544f435b1ea303c9e0ac469c654'
SIDES = ('left', 'right')
F = Fraction


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def read(path, pin, size=None):
    path = path.resolve(strict=True)
    require(path.is_file() and path.is_relative_to(ROOT / 'artifacts' / 'interpretability'),
            f'Evidence path outside scope: {path}')
    observed = path.stat().st_size
    require(0 < observed <= 3 * 1024**2 and (size is None or observed == size), f'Unexpected size: {path.name}')
    raw = path.read_bytes()
    require(len(raw) == observed and digest(raw) == pin, f'Unexpected bytes: {path.name}')
    return raw


def read_pin(pin):
    return read(ROOT / pin['path'], pin['sha256'], pin.get('bytes'))


def exact(values):
    return tuple(map(F, values))


def strict_intersection(a, b):
    start, stop = max(a[0], b[0]), min(a[1], b[1])
    return (start, stop) if start < stop else None


def crop_asset(record):
    relative = record['path']
    path = (HERE / relative if relative.startswith('video_review/') else ROOT / relative).resolve(strict=True)
    require(path.is_relative_to(HERE / 'video_review'), 'Native image link escapes review assets')
    return path


def pin_asset(record):
    raw = read(crop_asset(record), record['sha256'], record['bytes'])
    require(raw[:16] == b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR' and
            struct.unpack('>II', raw[16:24]) == (record['width'], record['height']),
            'Native image PNG header differs from receipt')
    return crop_asset(record)


def media_clocks(protocol, acoustic, timing):
    sources = protocol['sources']
    old = json.loads(read_pin(sources['video_receipt']))
    clock = json.loads(read_pin(sources['source_audio_clock']))
    page = read_pin(sources['base_page'])
    read_pin(sources['previous_camera_review'])
    payload, = re.findall(rb'<script id="cc-payload" type="application/json">([^<]+)</script>', page)
    model = json.loads(payload)
    require(model['case_id'] == old['case_id'] == clock['case_id'] == acoustic['case_id'] == timing['case_id'] == CASE and
            model['fixed_target_class'] == 'sad' and old['target_camera_side'] == 'left', 'Frozen media case differs')
    origin, stop = exact(protocol['source_window_half_open_s'])
    require((origin, stop) == exact(old['reference_time_half_open']) == exact(clock['reference_time_half_open']) ==
            exact(acoustic['dialogue_window_seconds_half_open']) == (F(684,5),F(699,5)), 'Original clip clock differs')
    require(old['crop_half_open_samples'] == clock['crop_half_open_samples'] ==
            acoustic['original_crop_utterance_samples_half_open'] == [28960,76960], 'Utterance crop sample range differs')
    channels = clock['selected_channels']
    avi = clock['pairs'][f"avi{channels['avi']}_utterance"]
    dialogue = clock['pairs'][f"dialogue{channels['dialogue']}_utterance"]
    require(clock['local_source_audio_clock_agreement'] is True and clock['selected_dialogue_pcm_exact_at_best_lag'] is True and
            clock['selected_reference_lag_difference_samples'] == 0 and
            avi['best_lag_samples'] == dialogue['best_lag_samples'] == 0 and
            avi['thresholds_pass'] is dialogue['thresholds_pass'] is True,
            'Frozen local source audio clock evidence differs')
    recorded = model['original_audio']
    prefix, encoded = recorded['audio_data_uri'].split(',', 1)
    require(prefix == 'data:audio/wav;base64', 'Replay WAV type differs')
    wav = base64.b64decode(encoded, validate=True)
    with wave.open(BytesIO(wav),'rb') as stream:
        require((stream.getnchannels(),stream.getsampwidth(),stream.getframerate(),stream.getnframes()) ==
                (1,2,16000,48000), 'Original PCM format differs')
        pcm_sha = digest(stream.readframes(48000))
    require(pcm_sha == recorded['excerpt_pcm_sha256'] == clock['original_crop_pcm_sha256'] == acoustic['original_pcm_sha256'] and
            digest(wav) == recorded['excerpt_wav_sha256'] == timing['playback_wav_sha256'], 'Original replay PCM identity differs')
    video = old['video']
    read((ROOT / sources['video_receipt']['path']).parent / video['path'], video['sha256'], video['bytes'])
    require(video['sha256'] == timing['video_sha256'] and timing['local_source_audio_clock_agreement'] is True,
            'Original replay picture or clock scope differs')
    return old, dict(source_interval_s=list(map(str,(origin,stop))), original_pcm_sha256=pcm_sha,
                     original_wav_sha256=digest(wav), original_video_sha256=video['sha256'],
                     source_audio_lag_samples=[avi['best_lag_samples'],dialogue['best_lag_samples']])


def verify_native(protocol, native, old):
    frame_period = F(protocol['native_frame_period_s'])
    tick = F(protocol['track_tick_s'])
    origin, end = exact(protocol['source_window_half_open_s'])
    lower, upper = protocol['native_ordinals']
    prior_path = HERE.parent / 'F021_NATIVE_FACE_READBACK_20261109R1' / 'native' / 'native_receipt_R1.json'
    prior = json.loads(read(prior_path, OLD_NATIVE_SHA))
    prior_bgr = {row['display_ordinal']: row['native_bgr_sha256'] for row in prior['frames']}
    require(native['case_id'] == CASE and native['track_time_base'] == old['video']['track_time_base'] == str(tick) and
            native['source_avi']['sha256'] == old['source_avi_sha256'] and
            native['prior_native_receipt_sha256'] == OLD_NATIVE_SHA and native['acoustic_input_reads'] == native['model_calls'] == 0 and
            len(prior_bgr) == 16 and native['prior_native_bgr_frames_verified'] == 16 and
            native['native_yuv_frames_verified'] == native['native_bgr_hashes_generated'] == 91,
            'Native review source scope differs')
    index = {}
    for ordinal, frame, sealed in zip(range(lower,upper+1),native['frames'],old['video']['frames'],strict=True):
        begin = max(F(0), ordinal*frame_period-origin)
        finish = min(end-origin, (ordinal+1)*frame_period-origin)
        require(frame['display_ordinal'] == sealed['display_ordinal'] == ordinal and
                F(frame['source_time_rational_seconds']) == F(sealed['source_time_rational_seconds']) == ordinal*frame_period and
                frame['native_decoder_pts'] == sealed['decoder_original_pts'] and
                frame['native_yuv_sha256'] == sealed['source_YUV_sha256'] and
                re.fullmatch('[a-f0-9]{64}',frame['native_bgr_sha256']) and
                frame['preview_pts_ticks'] == sealed['preview_pts_ticks'] == begin/tick and
                frame['preview_duration_ticks'] == sealed['preview_duration_ticks'] == (finish-begin)/tick and
                F(frame['preview_time_rational_seconds']) == begin and frame['time_s'] == float(begin) and
                frame['clipped_carry_in'] == (ordinal==lower) and frame['prior_native_bgr_match'] == (ordinal in prior_bgr),
                f'Native frame clock differs at {ordinal}')
        if ordinal in prior_bgr:
            require(frame['native_bgr_sha256'] == prior_bgr[ordinal], f'Prior BGR evidence differs at {ordinal}')
        pin_asset(frame['image'])
        index[ordinal] = (begin,finish,frame)
    sheets = {pin_asset(sheet):sheet for sheet in native['contact_sheets']}
    require(len(sheets)==12 and len(index)==91, 'Review asset cardinality differs')
    for side in SIDES:
        coverage = [ordinal for sheet in native['contact_sheets'] if sheet['camera']==side for ordinal in sheet['display_ordinals']]
        require(coverage==list(index), f'Contact sheet order differs for {side}')
    return index,sheets


def frame_projection(record, interval, frames):
    actual = record['native_interval_overlaps']
    expected = [ordinal for ordinal,(lo,hi,_) in frames.items() if strict_intersection(interval,(lo,hi))]
    require([row['display_ordinal'] for row in actual] == expected, 'Acoustic native interval projection differs')
    for row in actual:
        lo,hi,source = frames[row['display_ordinal']]
        require(exact(row['playback_frame_exact_s']) == (lo,hi) and
                row['decoder_original_pts'] == source['native_decoder_pts'] and
                F(row['source_frame_exact_s']) == F(source['source_time_rational_seconds']) and
                all(row[key] == source[key] for key in ('preview_pts_ticks','preview_duration_ticks')),
                'Projected acoustic frame metadata differs')


def acoustic_intervals(protocol, registration, acoustic, frames):
    rate = protocol['audio_rate']
    duration = F(protocol['clip_length_samples'], rate)
    origin = F(protocol['source_window_half_open_s'][0])
    period = F(protocol['native_frame_period_s'])
    require(acoustic['registration_sha256'] == SOURCES['acoustic_registration'][1] and
            registration['case_id'] == CASE and acoustic['rate_hz'] == rate == 16000 and duration == 3 and
            F(acoustic['native_frame_period_seconds']) == period and acoustic['visual_frames_read'] ==
            acoustic['visual_reviews_read'] == acoustic['model_calls'] == 0, 'Acoustic evidence clock or blinding differs')
    comparison = {name:{} for name in ('unshifted','shift_earlier','shift_later','quiet')}
    timeline = {}

    def verify_event(record, interval, center):
        require(exact(record['playback_bracket_exact_s'])==interval and F(record['playback_center_exact_s'])==center and
                exact(record['dialogue_bracket_exact_s'])==tuple(origin+time for time in interval),
                'Acoustic sample or source clock differs')
        frame_projection(record,interval,frames)

    for event in acoustic['events']:
        span = tuple(F(sample,rate) for sample in event['bracket_samples'])
        center = F(event['center_sample'],rate)
        require(F(0)<=span[0]<center<span[1]<=duration, 'Original acoustic interval out of scope')
        verify_event(event,span,center)
        comparison['unshifted'][event['id']]=span
        timeline[event['id']]=('acoustic','acoustic',span,center)
        for role, step, shifted in zip(('shift_earlier','shift_later'),(-2,2),event['shifted_controls'],strict=True):
            shift = step*period
            require(F(shifted['shift_exact_s'])==shift, 'Shift is not exactly two native periods')
            moved = tuple(time+shift for time in span)
            verify_event(shifted,moved,center+shift)
            if F(0)<=moved[0]<moved[1]<=duration:
                comparison[role][shifted['id']]=moved
        quiet=event['quiet_control']
        if quiet is not None:
            bounds=tuple(F(sample,rate) for sample in quiet['bracket_samples'])
            quiet_center=F(quiet['center_sample'],rate)
            require(F(0)<=bounds[0]<quiet_center<bounds[1]<=duration and bounds[1]-bounds[0]==span[1]-span[0],
                    'Quiet comparison is not same-width and in scope')
            verify_event(quiet,bounds,quiet_center)
            comparison['quiet'][quiet['id']]=bounds
            timeline[quiet['id']]=('quiet','quiet',bounds,(bounds[0]+bounds[1])/2)
    return comparison,timeline


def reader_evidence(reader, letter, frames, sheets):
    require(reader['case_id']==CASE and reader['reader']==letter and reader['frame_index']['sha256']==SOURCES['native'][1] and
            reader['method']['blinded_to_audio'] is True and reader['target_side']=='left' and reader['control_side']=='right' and
            reader['inspected_display_ordinal_range']==[min(frames),max(frames)] and
            (reader['acoustic_inputs_opened']==0 if letter=='A' else reader['audio_read'] is False and
             reader['method']['blinded_to_reader_A'] is True), 'Reader provenance or blinding differs')
    require({crop_asset(row) for row in reader['contact_sheets']}==set(sheets), 'Reader used different sheets')
    for asset in reader['contact_sheets']:
        expected=sheets[crop_asset(asset)]
        require(all(asset[key]==expected[key] for key in ('bytes','sha256')), 'Reader contact sheet pin differs')
    keys=set()
    for event in reader['candidates']:
        side,kind=event['speaker_side'],event['event_type']
        lo,hi=event['last_baseline_ordinal'],event['first_changed_ordinal']
        key=(side,kind,lo,hi)
        require(side in SIDES and kind in ('opening','closing','narrowing') and hi==lo+1 and
                event['baseline_ordinals']==[lo-1,lo] and event['confirmation_ordinals']==[hi,hi+1] and
                lo-1 in frames and hi+1 in frames and key not in keys, 'Reader candidate lacks exact adjacent evidence')
        keys.add(key)
        for frame in event.get('evidence_frames',[]):
            ordinal=frame['display_ordinal']
            stored=frames[ordinal][2]
            require(frame['preview_pts_ticks']==stored['preview_pts_ticks'] and
                    F(frame['source_time_rational_seconds'])==F(stored['source_time_rational_seconds']) and
                    F(frame['preview_time_rational_seconds'])==frames[ordinal][0] and
                    crop_asset(frame['image'])==crop_asset(stored['image']) and
                    all(frame['image'][name]==stored['image'][name] for name in ('sha256','bytes')),
                    'Reader bracket evidence points to a different native frame')
    return keys


def visual_and_seek(timing, a, b, candidates, frames, expected_audio):
    rows=timing['timeline']
    require(len(rows)==len({row['id'] for row in rows}),'Duplicate timing timeline identifier')
    visuals={}
    for row in rows:
        if row['kind']!='visual':
            continue
        lo,hi=(frame['ordinal'] for frame in row['frames'])
        key=(row['track'],row['event_type'],lo,hi)
        sides=[label for label in ('A','B') if key in candidates[label]]
        require(key not in visuals and sides==row['readers'] and
                row['agreement']==(len(sides)==2 and key[1] in ('opening','closing')),
                'Visual agreement or source candidate differs')
        interval=(frames[lo][0],frames[hi][0])
        seek=(frames[hi][0]+frames[hi][1])/2
        require(exact(row['exact_s'])==interval and row['seconds']==list(map(float,interval)) and row['seek_s']==float(seek),
                'Visual bracket or exact first-changed-frame midpoint seek differs')
        for entry in row['frames']:
            current=frames[entry['ordinal']]
            require(entry['time_s']==float(current[0]) and crop_asset(entry)==crop_asset(current[2]['image']) and
                    all(entry[name]==current[2]['image'][name] for name in ('bytes','sha256')),
                    'Visual seek image does not bind to the exact native frame')
        visuals[key]=row
    require(set(visuals)==candidates['A']|candidates['B'], 'Timeline lost a visual candidate')
    for reader in (a,b):
        for i,item in enumerate(reader['unresolved'],1):
            lo,hi=item['first_display_ordinal'],item['last_display_ordinal']
            require(lo<=hi and item['speaker_side'] in SIDES and bool(item['reason']), 'Unresolved review interval differs')
            span=(frames[lo][0],frames[hi][1])
            expected_audio[f"U{reader['reader']}{i:02d}"]=('uncertain',item['speaker_side'],span,(span[0]+span[1])/2)
    ordinary={row['id']:row for row in rows if row['kind']!='visual'}
    require(set(ordinary)==set(expected_audio),'Acoustic or unresolved timeline row differs')
    for key,(kind,track,span,seek) in expected_audio.items():
        row=ordinary[key]
        require((row['kind'],row['track'],exact(row['exact_s']),row['seek_s'])==(kind,track,span,float(seek)) and
                row['seconds']==list(map(float,span)) and row['agreement']==(kind!='uncertain'),
                f'Nonvisual timeline interval or seek differs for {key}')
    return {row['id']:row for row in visuals.values() if row['agreement'] and row['event_type']=='opening'}, visuals


def compare(timing, intervals, openings):
    result=[]
    for role, groups in intervals.items():
        previous, = (entry for entry in timing['comparison'] if entry['kind']==role)
        by_side={side:0 for side in SIDES}
        matches=[]
        recorded={row['id']:row for row in previous['rows']}
        require(set(recorded)==set(groups) and len(recorded)==previous['eligible'], 'Comparison eligibility differs')
        for source_id,span in groups.items():
            hits={side:[] for side in SIDES}
            for id,opening in openings.items():
                joint=strict_intersection(span,exact(opening['exact_s']))
                if joint is not None:
                    hits[opening['track']].append(id)
                    matches.append(dict(acoustic_id=source_id,visual_id=id,camera=opening['track'],
                                        exact_interval_s=list(map(str,joint)),exact_length_s=str(joint[1]-joint[0])))
            require(exact(recorded[source_id]['exact_s'])==span and recorded[source_id]['matches']==hits,
                    f'Saved strict overlap differs for {source_id}')
            for side in SIDES:
                by_side[side]+=bool(hits[side])
        require(all(previous[side+'_overlap']==count for side,count in by_side.items()), 'Saved overlap total differs')
        result.append(dict(kind=role,eligible=len(groups),left_overlap=by_side['left'],right_overlap=by_side['right'],
                           strict_matches=matches))
    return result


def build():
    raw={name:read(HERE / file, pin) for name,(file,pin) in SOURCES.items()}
    evidence={name:json.loads(value) for name,value in raw.items()}
    p,t=evidence['protocol'],evidence['timing']
    require(t['case_id']==CASE and t['model_calls']==t['validation_tensor_reads']==0 and
            t['physical_lip_synchrony_verified'] is t['physical_offset_applied'] is t['trained_visual_parent_bound'] is False,
            'Timing report attempts to exceed nominal observed scope')
    old,clock=media_clocks(p,evidence['acoustic'],t)
    native,sheets=verify_native(p,evidence['native'],old)
    intervals,timeline=acoustic_intervals(p,evidence['acoustic_registration'],evidence['acoustic'],native)
    a,b=(evidence['visual_'+label] for label in ('A','B'))
    candidates={label:reader_evidence(reader,label,native,sheets) for label,reader in (('A',a),('B',b))}
    openings,visuals=visual_and_seek(t,a,b,candidates,native,timeline)
    result=compare(t,intervals,openings)
    derived=dict(native_frames=len(native),acoustic_events=len(intervals['unshifted']),quiet_controls=len(intervals['quiet']),
                 reader_A_candidates=len(candidates['A']),reader_B_candidates=len(candidates['B']),
                 agreed_visual_candidates=sum(row['agreement'] for row in visuals.values()),
                 unmatched_visual_candidates=sum(not row['agreement'] for row in visuals.values()),
                 unresolved_ranges=len(a['unresolved'])+len(b['unresolved']),
                 left_agreed_openings=sum(row['track']=='left' for row in openings.values()),
                 right_agreed_openings=sum(row['track']=='right' for row in openings.values()))
    require(derived==t['summary'] and len(t['comparison'])==len(result),'Primary timing summary differs')
    for name,pin in p['sources'].items():
        require(t['sources'][name]==pin, 'Primary source pin differs')
    for name in ('protocol','acoustic','native','visual_A','visual_B'):
        require(t['sources'][name]['sha256']==SOURCES[name][1] and t['sources'][name]['bytes']==len(raw[name]),
                'Primary receipt pin differs')
    return dict(schema_version=1,status='passed',all_checks_passed=True,case_id=CASE,
                timing_sha256=SOURCES['timing'][1],
                inputs={name:{'path':file,'sha256':pin,'bytes':len(raw[name])} for name,(file,pin) in SOURCES.items()},
                clock=clock,summary=derived|{'assets_hash_readback':len(native)+len(sheets),'prior_bgr_hashes_checked':16,
                                             'timeline_seek_rows_checked':len(t['timeline'])},
                agreed_openings=[dict(id=id,camera=row['track'],ordinals=[frame['ordinal'] for frame in row['frames']],
                                      exact_s=row['exact_s'],first_changed_frame_seek_s=row['seek_s'])
                                  for id,row in openings.items()],
                comparison=result,physical_lip_synchrony_verified=False,physical_offset_applied=False,
                trained_visual_parent_bound=False,media_codec_decodes=0,acoustic_feature_recomputations=0,model_calls=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    report=build()
    raw=(json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    target=HERE/'independent_R1.json'
    if args.check:
        require(target.read_bytes()==raw,'Saved independent timing readback differs')
    else:
        with target.open('xb') as stream:
            stream.write(raw)
    print(json.dumps(dict(sha256=digest(raw),summary=report['summary'],comparison=report['comparison'])))


if __name__=='__main__':
    main()
