"""Independently audit fixed A000 position scores and exact A/V replay mapping."""

import argparse
import base64
from fractions import Fraction
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
import struct
import wave


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACTS = ROOT / 'artifacts/interpretability'
POSITION = ARTIFACTS / 'FROZEN_AUDIO_HEAD_POSITION_COHORT_20261110R1'
POSITION_MANIFEST_SHA = 'a17c1cf8ad150e47718583e426cb89f048a41ea045bc801431b6afbac0782368'
POSITION_RESULT_SHA = '59f29ba37570167b060a8efd66342493f916a039119b2b12304878e510c52752'
POSITION_AUDIT_SHA = '7d851c89ed7bfc4758b91e4ef88f4b83c6de4ed49e639e9d88e9ec61a47ee130'
BINDING_SHA = '53be11e6b2648254ad59f55e6ef47fb3053b5aa22f4f51bd717bea41f8562aa7'
CASES = {
    'F007': ('fold0:train:Ses03F_impro02_F007:hap', 'hap', 1,
             '7d97b1d04f3e2ec0afd458c04a8f340e2360d543617349e6ca8aa5356e5091cd'),
    'F021': ('fold0:train:Ses03F_impro02_F021:sad', 'sad', 3,
             '10dc4bf6073a5423edf167761d3aed9b2dbe4f817b236de854482dc3dbe4935a'),
}
ROLES = ('target_zero', 'low_zero', 'random_zero')
RATE = 16000
STRIDE = 320
WIDTH = 400
TIME_TOLERANCE_SECONDS = 2e-15


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pin_for(path, digest, length=None):
    pin = dict(path=path.relative_to(ROOT).as_posix(), sha256=digest)
    return pin if length is None else dict(pin, bytes=length)


def read_pin(pin):
    path = (ROOT / pin['path']).resolve(strict=True)
    require(path.is_relative_to(ROOT) and path.relative_to(ROOT).as_posix() == pin['path'],
            f'Noncanonical source path: {pin["path"]}')
    raw = path.read_bytes()
    require(sha(raw) == pin['sha256'] and len(raw) == pin.get('bytes', len(raw)), f'Source pin differs: {path}')
    return raw


def member_pin(directory, manifest, member):
    item = manifest['files'][member]
    return pin_for(directory / member, item['sha256'], item['bytes'])


def sources():
    manifest_pin = pin_for(POSITION / 'manifest_R1.json', POSITION_MANIFEST_SHA)
    manifest_raw = read_pin(manifest_pin)
    manifest_pin['bytes'] = len(manifest_raw)
    manifest = json.loads(manifest_raw)
    report_pin = member_pin(POSITION, manifest, 'head_position_R1.json')
    audit_pin = member_pin(POSITION, manifest, 'independent_R1.json')
    require(report_pin['sha256'] == POSITION_RESULT_SHA and audit_pin['sha256'] == POSITION_AUDIT_SHA,
            'Previously sealed position report or audit identity differs')
    report = json.loads(read_pin(report_pin))
    audit = json.loads(read_pin(audit_pin))
    require(report['status'] == 'complete' and audit['all_checks_passed'] is True
            and audit['rows_reconciled'] is True and audit['primary_report_sha256'] == report_pin['sha256']
            and audit['protocol_sha256'] == report['protocol_sha256'], 'Previously sealed position audit differs')
    inputs = report['inputs']
    spread, spread_verify = (json.loads(read_pin(inputs[name])) for name in ('spread', 'spread_independent'))
    require(spread_verify['rows_reconciled'] is True
            and spread_verify['primary_report_sha256'] == inputs['spread']['sha256'], 'Previous convolution audit differs')
    documents = (report, audit, spread, spread_verify)
    return [{row['case_id']: row for row in doc['rows']} for doc in documents], (report_pin, audit_pin, manifest_pin)


def same_time(observed, expected, name, timing_errors):
    require(type(observed) in (int, float) and math.isfinite(observed), f'Invalid time at {name}')
    error = abs(observed - float(expected))
    require(error <= TIME_TOLERANCE_SECONDS, f'Wrong replay coordinate at {name}: {observed} != {expected}')
    timing_errors.append(error)


def embedded_payload(page):
    match = re.search(br'<script id="cc-payload" type="application/json">([^<]+)</script>', page)
    require(match is not None, 'Source page has no pinned trained-audio model payload')
    return match[1]


def wave_pcm(raw, sample_count):
    with wave.open(BytesIO(raw)) as stream:
        require((stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes())
                == (1, 2, RATE, sample_count), 'Original replay WAV sample count or encoding differs')
        return stream.readframes(sample_count)


def verify_video_clock(video, duration):
    clock = Fraction(video['track_time_base'])
    frames = video['frames']
    require(clock > 0 and len(frames) == video['frame_count'] > 0, 'Frozen video clock or frame count differs')
    cursor = 0
    for row in frames:
        require(row['preview_pts_ticks'] == cursor and type(row['preview_duration_ticks']) is int
                and row['preview_duration_ticks'] > 0, 'Original video presentation intervals are not contiguous')
        cursor += row['preview_duration_ticks']
    require(clock * cursor == duration, 'Independent video clock does not end at original audio playback duration')
    return clock, cursor


def media_and_offsets(short, case, layer, payload):
    source = layer['source_inputs']
    original = payload['original_audio']
    clip = original['first_source_sample'], original['last_source_sample_exclusive']
    require(list(clip) == layer['utterance_crop_samples'] and clip[1] - clip[0] == 48000,
            'Source utterance sample crop differs from trained model input')
    excerpt = base64.b64decode(original['audio_data_uri'].split(',', 1)[1], validate=True)
    excerpt_pcm = wave_pcm(excerpt, 48000)
    require(sha(excerpt) == original['excerpt_wav_sha256'] and sha(excerpt_pcm) == original['excerpt_pcm_sha256']
            == layer['original_crop_pcm_sha256'], 'Exact original trained input excerpt differs')
    if short == 'F007':
        media_pin = source['full_media_receipt']
        media = json.loads(read_pin(media_pin))
        dialogue_start, dialogue_end = map(Fraction, media['source_interval_rational_seconds'])
        start_sample = clip[0]
        sample_count = media['audio']['samples']
        duration = Fraction(sample_count, RATE)
        require(dialogue_end - dialogue_start == duration and sample_count == 87320
                and layer['replay_model_window_samples'] == list(clip), 'F007 full utterance/model window differs')
        wave_pin = source['full_audio']
        full_wav = read_pin(wave_pin)
        full_pcm = wave_pcm(full_wav, sample_count)
        require(sha(full_wav) == media['audio']['sha256'] and sha(full_pcm) == media['audio']['PCM_sha256']
                and full_pcm[2 * clip[0]:2 * clip[1]] == excerpt_pcm, 'F007 full WAV does not bind the exact model crop')
        require(case['sources']['audio'] == wave_pin, 'F007 playback WAV file binding differs')
        video_pin = source['full_video']
        wav_sha = sha(full_wav)
    else:
        media_pin = source['video_receipt']
        media = json.loads(read_pin(media_pin))
        dialogue_start, dialogue_end = map(Fraction, media['reference_time_half_open'])
        duration = dialogue_end - dialogue_start
        require(duration == 3 and media['crop_half_open_samples'] == list(clip)
                and layer['dialogue_reference_window_s'] == media['reference_time_half_open'],
                'F021 clip clock or model window differs')
        start_sample = 0
        sample_count = 48000
        wav_sha = sha(excerpt)
        video = media['video']
        original_media_dir = (ROOT / media_pin['path']).parent
        video_pin = pin_for(original_media_dir / video['path'], video['sha256'], video['bytes'])
    require(media['case_id'] == case['case_id'] and media['sample_id'] == case['sample_id']
            and media['physical_lip_synchrony_verified'] is False and media['physical_offset_applied'] is False
            and media['video']['sha256'] == video_pin['sha256'] and media['video']['bytes'] == video_pin['bytes'],
            'Original A/V evidence scope or video identity differs')
    require(case['sources']['video'] == video_pin and case['sources']['media_receipt'] == media_pin
            and case['playback_wav_sha256'] == wav_sha, 'Bound playback asset pins differ')
    read_pin(video_pin)
    clock, ticks = verify_video_clock(media['video'], duration)
    require(Fraction(case['dialogue_origin_exact_s']) == dialogue_start and Fraction(case['video_track_time_base']) == clock,
            'Bound dialogue origin or source video clock differs')
    return dict(origin=Fraction(start_sample, RATE), origin_samples=start_sample, duration=duration,
                duration_samples=sample_count, video_clock=clock, video_end_ticks=ticks,
                dialogue_replay_origin=dialogue_start, model_dialogue_start=dialogue_start + Fraction(start_sample, RATE),
                utterance_crop_samples=clip)


def verify_tokens(case, layer, clock, timing_errors):
    require(case['sample_rate'] == layer['sample_rate'] == RATE and layer['clip_end_sample'] == 48000
            and layer['convolution_stride_samples'] == STRIDE and layer['convolution_width_samples'] == WIDTH,
            'A000 source sample rate or convolution geometry differs')
    offset = clock['origin']
    clip = Fraction(layer['clip_end_sample'], RATE)
    count = (layer['clip_end_sample'] - WIDTH) // STRIDE + 1
    require(len(case['tokens']) == len(layer['tokens']) == count == 149
            and 0 <= offset < offset + clip <= clock['duration'], 'Model interval or token count differs')
    same_time(case['replay_duration_s'], clock['duration'], 'duration', timing_errors)
    require(len(case['model_window_replay_s']) == 2, 'Model replay interval must be half open')
    for index, expected in enumerate((offset, offset + clip)):
        same_time(case['model_window_replay_s'][index], expected, f'model playback bound {index}', timing_errors)
    crop_start = clock['utterance_crop_samples'][0]
    for index, (shown, sealed) in enumerate(zip(case['tokens'], layer['tokens'], strict=True)):
        start = index * STRIDE
        end = start + WIDTH
        midpoint = Fraction(start + end - 1, 2)
        require(shown['index'] == sealed['index'] == index
                and shown['start_sample'] == sealed['start_sample'] == start
                and shown['end_sample_exclusive'] == sealed['end_sample_exclusive'] == end
                and sealed['utterance_start_sample'] == crop_start + start
                and sealed['utterance_end_sample_exclusive'] == crop_start + end
                and Fraction(sealed['center_sample_exact']) == midpoint, 'Token index, support or sample midpoint differs')
        same_time(sealed['time_s'], midpoint / RATE, f'token {index} local midpoint', timing_errors)
        f32_anchor, = struct.unpack('<f', struct.pack('<f', float(midpoint / RATE)))
        require(sealed['saved_anchor_s'] == f32_anchor, 'Saved FP32 anchor words differ from A000 centers')
        coordinates = dict(start_replay_s=offset + Fraction(start, RATE),
                           end_replay_s_exclusive=offset + Fraction(end, RATE),
                           center_replay_s=offset + midpoint / RATE)
        require(coordinates['start_replay_s'] <= coordinates['center_replay_s'] < coordinates['end_replay_s_exclusive'],
                'Token midpoint outside sample support')
        for key, expected in coordinates.items():
            same_time(shown[key], expected, f'token {index} {key}', timing_errors)
        if 'replay_time_s' in sealed:
            same_time(sealed['replay_time_s'], coordinates['center_replay_s'], f'token {index} sealed replay', timing_errors)
            same_time(sealed['dialogue_time_s'], clock['model_dialogue_start'] + midpoint / RATE,
                      f'token {index} sealed dialogue', timing_errors)
    final_end = (count - 1) * STRIDE + WIDTH
    require(final_end == layer['covered_end_sample_exclusive'] == 47760, 'Last nominal convolution support differs')
    same_time(case['coverage_end_replay_s'], offset + Fraction(final_end, RATE), 'last covered model time', timing_errors)
    return count


def exact_group_scores(group, known, displayed, baseline, target):
    require(group['corners'] == known['corners'] and set(group['corners']) == {
        'original', 'replaced_inside', 'replaced_outside', 'edited'}, 'Exact source FP32 group corners differ')
    start, inside, outside, end = (Fraction(value) for value in (group['corners'][key] for key in
                                 ('original', 'replaced_inside', 'replaced_outside', 'edited')))
    require(start == Fraction(baseline['logits'][target]) and end == Fraction(displayed['logits'][target]),
            'Group endpoints changed the fixed-class source score')
    mean_inside = ((start - inside) + (outside - end)) / 2
    mean_outside = ((start - outside) + (inside - end)) / 2
    require(Fraction(group['inside_component']) == Fraction(known['inside_component']) == mean_inside
            and Fraction(group['outside_component']) == Fraction(known['outside_component']) == mean_outside
            and Fraction(group['logit_drop']) == start - end == mean_inside + mean_outside
            and group['logit_drop'] == known['observed_saved_logit_drop'] == known['replayed_logit_drop']
            == displayed['logit_drop'] and group['residual'] == known['residual'] == 0,
            'Fixed-class score, components or exact additivity differs')


def verify_condition(role, group, known, proof, displayed, baseline, layer, spread, spread_independent,
                     clock, token_count, target, timing_errors):
    require(role == known['path'] == proof['path'] == displayed['path'] == layer['path']
            and layer['fixed_target_index'] == target, 'Archived condition role or fixed target differs')
    require(group['npz'] == known['npz'] == proof['npz'] == layer['npz'] == spread['npz'] == spread_independent['npz']
            and displayed['source_npz_sha256'] == group['npz']['sha256']
            and group['observation'] == known['observation'] == layer['observation']
            == spread['observation'] == spread_independent['observation'], 'Raw condition/observation pins differ')
    for key, tensor in (('sequence_sha256', 'sequence'), ('mask_sha256', 'mask')):
        require(group[key] == known[key] == spread['tensor_records'][tensor]['sha256'], f'Raw {tensor} tensor SHA differs')
    require(group['mask_sha256'] == layer['feature_mask_sha256'], 'Saved validity mask differs from time layer evidence')
    for key in ('inside_hybrid_sequence_sha256', 'outside_hybrid_sequence_sha256'):
        require(group[key] == known[key] == proof[key], f'Raw verified hybrid SHA differs: {key}')

    window = layer['window']
    a, b = window['start_sample'], window['end_sample_exclusive']
    require(0 <= a < b <= 48000 and b - a == 3200
            and group['edit_samples'] == spread['assigned_sample_window'] == spread_independent['assigned_sample_window'] == [a, b]
            and spread['changed_input_sample_runs'] == spread_independent['changed_input_sample_runs'] == [[a, b]]
            and window == displayed['window'], 'Actual source changed-input words or edit window differs')
    first = max(0, (a - WIDTH) // STRIDE + 1)
    stop = min(token_count, (b - 1) // STRIDE + 1)
    indices = list(range(first, stop))
    require(group['inside_indices'] == known['nominal_overlap_indices'] == proof['nominal_overlap_indices']
            == layer['nominally_overlapping_token_indices'] == spread['nominal_overlap_indices'] == indices
            and known['valid_token_count'] == token_count
            and group['inside_count'] == known['inside_token_count'] == len(indices)
            and group['outside_count'] == known['outside_token_count'] == token_count - len(indices),
            'Half-open convolution overlap set or complement denominator differs')
    require(len(group['edit_replay_s']) == 2, 'Edit replay interval must be half open')
    for observed, sample in zip(group['edit_replay_s'], (a, b), strict=True):
        same_time(observed, clock['origin'] + Fraction(sample, RATE), f'{role} replay edit', timing_errors)
    exact_group_scores(group, known, displayed, baseline, target)
    support_a, support_b = first * STRIDE, (stop - 1) * STRIDE + WIDTH
    return dict(role=role, input_edit_samples=[a, b], overlapping_indices=indices,
                receptive_support_union_samples=[support_a, support_b],
                edit_replay_exact_s=[str(clock['origin'] + Fraction(s, RATE)) for s in (a, b)],
                support_replay_exact_s=[str(clock['origin'] + Fraction(s, RATE)) for s in (support_a, support_b)],
                overlap_center_range_replay_exact_s=[str(clock['origin'] + Fraction(2 * token * STRIDE + WIDTH - 1, 2 * RATE))
                                                     for token in (first, stop - 1)],
                logit_drop=group['logit_drop'], inside_component=group['inside_component'], outside_component=group['outside_component'],
                raw_source_sequence_sha256=group['sequence_sha256'], raw_mask_sha256=group['mask_sha256'],
                raw_inside_hybrid_sha256=group['inside_hybrid_sequence_sha256'], raw_outside_hybrid_sha256=group['outside_hybrid_sequence_sha256'])


def verify_case(case, previous_rows, timing_errors):
    short = case['short_id']
    case_id, target_class, target, layer_manifest_sha = CASES[short]
    require(case['case_id'] == case_id and case['target_class'] == target_class and case['target_index'] == target
            and case['sample_id'] == case_id.split(':')[2]
            and case['physical_lip_synchrony_verified'] is False and case['trained_visual_parent_bound'] is False,
            'Fixed target, real source case or evidence scope differs')
    known, verified, spread, spread_verified = [rows[case_id] for rows in previous_rows]
    require(all(row['status'] == 'complete' and row['partition'] == 'train' and row['target_class'] == target_class
                and row['sample_id'] == case['sample_id'] for row in (known, verified, spread, spread_verified))
            and known['head_readback_status'] == verified['head_readback_status'] == 'complete_new'
            and known['readback']['target_index'] == verified['readback']['target_index'] == target,
            'Previously sealed position case differs')

    directory = ARTIFACTS / f'{short}_AUDIO_LAYER_TIME_REPLAY_20261110R1'
    layer_manifest = read_pin(pin_for(directory / 'manifest_R1.json', layer_manifest_sha))
    manifest = json.loads(layer_manifest)
    layer_pin = member_pin(directory, manifest, 'layer_time_R1.json')
    page_pin = member_pin(directory, manifest, 'index.html')
    require(case['sources']['base_manifest'] == pin_for(directory / 'manifest_R1.json', layer_manifest_sha, len(layer_manifest))
            and case['sources']['layer_time'] == layer_pin and case['sources']['base_page'] == page_pin,
            'New replay references different original page or time evidence')
    layer = json.loads(read_pin(layer_pin))
    raw_payload = embedded_payload(read_pin(page_pin))
    model = json.loads(raw_payload)
    require(sha(raw_payload) == layer['model_payload_sha256'] == case['model_payload_sha256']
            and model['actual_trained_parent_bound'] is True and model['case_id'] == layer['case_id'] == case_id
            and model['sample_id'] == layer['sample_id'] == case['sample_id']
            and model['fixed_target_class'] == target_class and model['fixed_target_index'] == target
            and model['audio']['sample_rate'] == RATE and model['audio']['valid_samples'] == 48000,
            'Exact trained model payload, case or fixed class differs')
    clock = media_and_offsets(short, case, layer, model)
    token_count = verify_tokens(case, layer, clock, timing_errors)
    roles = ('original', 'identity', *ROLES)
    require(model['path_order'] == [row['path'] for row in model['paths']] == [row['path'] for row in layer['conditions']]
            == list(roles) and set(case['conditions']) == set(roles), 'Frozen condition order or membership differs')
    saved = {row['path']: row for row in model['paths']}
    layer_conditions = {row['path']: row for row in layer['conditions']}
    raw_spread, proof_spread = spread['readback']['conditions'], spread_verified['readback']['conditions']
    for role in ('original', 'identity'):
        entry = layer_conditions[role]
        require(case['conditions'][role] is None and entry['window'] is None and entry['changed_input_samples'] == 0
                and entry['nominally_overlapping_token_indices'] == [] and saved[role]['window'] is None
                and raw_spread[role]['changed_input_sample_runs'] == proof_spread[role]['changed_input_sample_runs'] == [],
                'Original or identity has a fabricated window or group result')
        require(entry['npz']['sha256'] == saved[role]['source_npz_sha256'] == raw_spread[role]['npz']['sha256'],
                'Original or identity condition source differs')
    require(layer_conditions['original']['npz']['sha256'] == layer_conditions['identity']['npz']['sha256']
            and saved['original']['logits'] == saved['identity']['logits'], 'Source identity does not equal original')
    checks = [verify_condition(role, case['conditions'][role], group, proof, saved[role], saved['original'],
                               layer_conditions[role], raw_spread[role], proof_spread[role], clock, token_count,
                               target, timing_errors)
              for role, group, proof in zip(ROLES, known['readback']['groups'], verified['readback']['groups'], strict=True)]
    return dict(short_id=short, case_id=case_id, fixed_target_class=target_class, fixed_target_index=target,
                player_duration_exact_s=str(clock['duration']), player_sample_count=clock['duration_samples'],
                player_model_offset_samples=clock['origin_samples'], player_model_offset_exact_s=str(clock['origin']),
                model_dialogue_start_exact_s=str(clock['model_dialogue_start']),
                dialogue_playback_origin_exact_s=str(clock['dialogue_replay_origin']),
                video_tick_exact_s=str(clock['video_clock']), video_end_ticks=clock['video_end_ticks'],
                token_count=token_count, original_identity_null=True, original_pcm_binding_verified=True,
                model_payload_sha256=case['model_payload_sha256'], playback_wav_sha256=case['playback_wav_sha256'],
                conditions=checks)


def build():
    previous, pins = sources()
    binding_raw = (HERE / 'binding_R1.json').read_bytes()
    require(sha(binding_raw) == BINDING_SHA, 'Sealed replay binding differs')
    binding = json.loads(binding_raw)
    require(binding['work_package'] == 'A000-FROZEN-POSITION-ORIGINAL-AV-REPLAY-001'
            and binding['model_calls'] == binding['backbone_forwards'] == binding['validation_tensor_reads'] == 0
            and binding['source_inputs'] == dict(zip(('position', 'independent', 'position_manifest'), pins, strict=True))
            and [case['short_id'] for case in binding['cases']] == list(CASES), 'Replay inputs, scope or cases differ')
    timing_errors = []
    cases = [verify_case(case, previous, timing_errors) for case in binding['cases']]
    return dict(schema_version=1, work_package=binding['work_package'], binding_sha256=BINDING_SHA,
                all_checks_passed=True, cases=cases, prior_position_sources=binding['source_inputs'],
                summary=dict(cases=len(cases), edit_groups=sum(len(case['conditions']) for case in cases),
                             token_supports=sum(case['token_count'] for case in cases),
                             time_coordinates_checked=len(timing_errors), max_abs_coordinate_error_s=max(timing_errors)),
                model_calls=0, media_regenerated=0, video_decodes=0, validation_tensor_reads=0,
                clocks_snapped_or_offset_corrected=False, physical_lip_synchrony_verified=False,
                trained_visual_parent_bound=False,
                scope='Original A/V clocks and saved trained audio head evidence. Group scores describe internal sequence recombinations.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Reproduce the sealed audit without writing')
    args = parser.parse_args()
    result = build()
    raw = (json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    path = HERE / 'independent_R1.json'
    if args.check:
        require(path.read_bytes() == raw, 'Independent A/V position replay binding differs')
    else:
        with path.open('xb') as stream:
            stream.write(raw)
    print(json.dumps(result['summary'], sort_keys=True))


if __name__ == '__main__':
    main()
