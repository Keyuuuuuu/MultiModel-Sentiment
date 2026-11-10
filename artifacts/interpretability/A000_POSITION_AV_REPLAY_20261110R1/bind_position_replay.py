"""Join sealed A000 position contrasts to the two exact original replay clocks."""

import base64
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parent
ROOT = HERE.parents[2]
POSITION = ARTIFACTS / 'FROZEN_AUDIO_HEAD_POSITION_COHORT_20261110R1'
ROLES = ('target_zero', 'low_zero', 'random_zero')
CONDITIONS = ('original', 'identity', *ROLES)
SPECS = {
    'F007': dict(case_id='fold0:train:Ses03F_impro02_F007:hap', target_index=1, target_class='hap',
        base_sha='60d0b56c1f279aa7d0469c0b195e2c2590be513c7de67629d5a4a390f809df97',
        manifest_sha='7d97b1d04f3e2ec0afd458c04a8f340e2360d543617349e6ca8aa5356e5091cd',
        layer_sha='fda37e6da14d6f1c7d4f806a963f9f9185cdeee5e6df99de2c620d0665426d2d',
        media='F007_FULL_UTTERANCE_20261109R1/media/full_media_receipt_R1.json',
        media_sha='33fce1fc12f4a0da49d923b4f3d953233769d3423b674a27058eef44d4fa25d3',
        payload_sha='74fd14fdeedd7b3d97d7626ab6f1073dafc24bdb15fc95481c2d3f3c74a5fd08',
        replay_samples=87320, offset_samples=19660, dialogue_origin='18121/400'),
    'F021': dict(case_id='fold0:train:Ses03F_impro02_F021:sad', target_index=3, target_class='sad',
        base_sha='bcc03a919f5602422bd9f4e5bf9d911eb3b146ae7dc91782fd5d22d19826b37f',
        manifest_sha='10dc4bf6073a5423edf167761d3aed9b2dbe4f817b236de854482dc3dbe4935a',
        layer_sha='f129bbeb65ccdb093591d2df4bf9175ee15d3c59d487700164bd586f129f361d',
        media='F021_FROZEN_TRAIN_AV_REPLAY_20261109R1/video_receipt_R1.json',
        media_sha='96aaf614a62516bd38af16faa85eb8ff8aa2cb2acfe51e18358925bd321944a7',
        payload_sha='6e0b5e8a8d3b05cb5c7fc657a61c8e158b09fd0c3cd8e57d67b79c0881615b9d',
        replay_samples=48000, offset_samples=0, dialogue_origin='684/5'),
}


def read(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f'Input pin differs: {path}')
    return raw, dict(path=path.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=digest)


def payload(page, name):
    expression = rb'<script id="' + name.encode() + rb'" type="application/json">(.*?)</script>'
    match, = re.findall(expression, page, flags=re.S)
    return match


def normalize_clock(short, spec, layer, media, page, model, sources):
    rate = layer['sample_rate']
    assert rate == model['audio']['sample_rate'] == 16000
    assert layer['clip_end_sample'] == model['audio']['valid_samples'] == 48000
    assert layer['convolution_width_samples'] == 400 and layer['convolution_stride_samples'] == 320
    offset = spec['offset_samples']
    model_range = [float(Fraction(i, rate)) for i in (offset, offset + 48000)]
    duration = float(Fraction(spec['replay_samples'], rate))
    if short == 'F007':
        full = json.loads(payload(page, 'f007-full-evidence'))
        assert layer['replay_model_window_samples'] == [offset, offset + 48000]
        assert full['model_crop_s'] == layer['replay_model_window_s'] == model_range
        assert full['duration_s'] == duration == media['duration_seconds']
        assert media['source_interval_rational_seconds'][0] == spec['dialogue_origin']
        wav_sha = media['audio']['sha256']
        assert wav_sha == full['audio_sha256'] == model['original_audio']['source_audio_sha256']
        _, sources['audio'] = read((ARTIFACTS / spec['media']).parent / media['audio']['file'], wav_sha)
        video_sha = full['video_sha256']
        video_file = media['video']['file']
    else:
        preview = json.loads(payload(page, 'f021-media-data'))
        assert preview['case_id'] == spec['case_id'] and preview['duration_s'] == duration == 3
        assert preview['source_interval'] == layer['dialogue_reference_window_s'] == media['reference_time_half_open']
        assert preview['source_interval'][0] == spec['dialogue_origin']
        original = model['original_audio']
        prefix, encoded = original['audio_data_uri'].split(',', 1)
        assert prefix == 'data:audio/wav;base64'
        wav_sha = sha256(base64.b64decode(encoded, validate=True)).hexdigest()
        assert wav_sha == original['excerpt_wav_sha256']
        assert preview['original_pcm_sha256'] == layer['original_crop_pcm_sha256'] == original['excerpt_pcm_sha256']
        video_sha, video_file = preview['video_sha256'], media['video']['path']
    assert video_sha == media['video']['sha256']
    _, sources['video'] = read((ARTIFACTS / spec['media']).parent / video_file, video_sha)
    tokens = []
    for index, prior in enumerate(layer['tokens']):
        start, end = index * 320, index * 320 + 400
        center = Fraction(start + end - 1, 2)
        assert prior['index'] == index and (prior['start_sample'], prior['end_sample_exclusive']) == (start, end)
        assert Fraction(prior['center_sample_exact']) == center
        assert prior['time_s'] == float(center / rate)
        result = dict(index=index, start_sample=start, end_sample_exclusive=end,
            start_replay_s=float(Fraction(offset + start, rate)), end_replay_s_exclusive=float(Fraction(offset + end, rate)),
            center_replay_s=float((offset + center) / rate))
        if short == 'F007':
            assert result['center_replay_s'] == prior['replay_time_s']
        tokens.append(result)
    assert len(tokens) == 149 and tokens[-1]['end_sample_exclusive'] == layer['covered_end_sample_exclusive'] == 47760
    return rate, model_range, duration, wav_sha, tokens


def bind_case(short, spec, position, independent):
    directory = ARTIFACTS / f'{short}_AUDIO_LAYER_TIME_REPLAY_20261110R1'
    page, page_pin = read(directory / 'index.html', spec['base_sha'])
    layer_raw, layer_pin = read(directory / 'layer_time_R1.json', spec['layer_sha'])
    manifest_raw, manifest_pin = read(directory / 'manifest_R1.json', spec['manifest_sha'])
    inventory = json.loads(manifest_raw)['files']
    for record in (page_pin, layer_pin):
        assert inventory[Path(record['path']).name] == {key: record[key] for key in ('bytes', 'sha256')}
    media_raw, media_pin = read(ARTIFACTS / spec['media'], spec['media_sha'])
    layer, media = json.loads(layer_raw), json.loads(media_raw)
    payload_raw = payload(page, 'cc-payload')
    assert sha256(payload_raw).hexdigest() == spec['payload_sha'] == layer['model_payload_sha256']
    model = json.loads(payload_raw)
    assert model['actual_trained_parent_bound'] is True and model['path_order'] == list(CONDITIONS)
    assert spec['case_id'] == position['case_id'] == independent['case_id'] == model['case_id'] == layer['case_id'] == media['case_id']
    assert position['status'] == independent['status'] == 'complete'
    assert position['head_readback_status'] == independent['head_readback_status'] == 'complete_new'
    assert model['fixed_target_index'] == spec['target_index'] == position['readback']['target_index'] == independent['readback']['target_index']
    assert model['fixed_target_class'] == spec['target_class'] == position['target_class'] == independent['target_class']
    sources = dict(base_page=page_pin, base_manifest=manifest_pin, layer_time=layer_pin, media_receipt=media_pin)
    rate, model_range, duration, wav_sha, tokens = normalize_clock(short, spec, layer, media, page, model, sources)
    source_conditions = {row['path']: row for row in layer['conditions']}
    displayed = {row['path']: row for row in model['paths']}
    assert source_conditions['original']['npz'] == position['readback']['original_npz'] == independent['readback']['original_npz']
    assert displayed['original']['source_npz_sha256'] == source_conditions['original']['npz']['sha256']
    result = dict(original=None, identity=None)
    for path, group, proof in zip(ROLES, position['readback']['groups'], independent['readback']['groups'], strict=True):
        layer_condition, shown = source_conditions[path], displayed[path]
        assert group['path'] == proof['path'] == layer_condition['path'] == shown['path'] == path
        assert group['npz'] == proof['npz'] == layer_condition['npz'] and shown['source_npz_sha256'] == group['npz']['sha256']
        assert group['observation'] == layer_condition['observation'] and group['mask_sha256'] == layer_condition['feature_mask_sha256']
        assert all(group[k] == proof[k] for k in ('inside_hybrid_sequence_sha256', 'outside_hybrid_sequence_sha256'))
        start, end = (layer_condition['window'][k] for k in ('start_sample', 'end_sample_exclusive'))
        assert shown['window'] == layer_condition['window'] and end - start == layer_condition['changed_input_samples'] == 3200
        inside = [t['index'] for t in tokens if t['start_sample'] < end and start < t['end_sample_exclusive']]
        assert inside == group['nominal_overlap_indices'] == proof['nominal_overlap_indices'] == layer_condition['nominally_overlapping_token_indices']
        assert len(inside) == group['inside_token_count'] and len(tokens) - len(inside) == group['outside_token_count']
        assert group['valid_token_count'] == len(tokens) and group['residual'] == 0
        target = spec['target_index']
        assert group['corners']['original'] == displayed['original']['logits'][target] and group['corners']['edited'] == shown['logits'][target]
        assert group['replayed_logit_drop'] == group['observed_saved_logit_drop'] == shown['logit_drop']
        offset = spec['offset_samples']
        result[path] = dict(inside_indices=inside, inside_count=len(inside), outside_count=len(tokens) - len(inside),
            logit_drop=group['observed_saved_logit_drop'], inside_component=group['inside_component'], outside_component=group['outside_component'],
            corners=group['corners'], edit_samples=[start, end], edit_replay_s=[float(Fraction(i + offset, rate)) for i in (start, end)],
            residual=group['residual'], npz=group['npz'], observation=group['observation'], sequence_sha256=group['sequence_sha256'],
            mask_sha256=group['mask_sha256'], inside_hybrid_sequence_sha256=group['inside_hybrid_sequence_sha256'],
            outside_hybrid_sequence_sha256=group['outside_hybrid_sequence_sha256'])
    return dict(short_id=short, case_id=spec['case_id'], sample_id=model['sample_id'], target_class=spec['target_class'], target_index=spec['target_index'],
        sample_rate=rate, replay_duration_s=duration, model_window_replay_s=model_range, coverage_end_replay_s=tokens[-1]['end_replay_s_exclusive'],
        dialogue_origin_exact_s=spec['dialogue_origin'], video_track_time_base=media['video']['track_time_base'], tokens=tokens,
        conditions=result, sources=sources, model_payload_sha256=spec['payload_sha'], playback_wav_sha256=wav_sha,
        physical_lip_synchrony_verified=False, trained_visual_parent_bound=False)


def build():
    head_raw, head_pin = read(POSITION / 'head_position_R1.json', '59f29ba37570167b060a8efd66342493f916a039119b2b12304878e510c52752')
    proof_raw, proof_pin = read(POSITION / 'independent_R1.json', '7d851c89ed7bfc4758b91e4ef88f4b83c6de4ed49e639e9d88e9ec61a47ee130')
    _, manifest_pin = read(POSITION / 'manifest_R1.json', 'a17c1cf8ad150e47718583e426cb89f048a41ea045bc801431b6afbac0782368')
    position, independent = json.loads(head_raw), json.loads(proof_raw)
    assert independent['all_checks_passed'] is True and independent['primary_report_sha256'] == head_pin['sha256']
    rows = {row['case_id']: row for row in position['rows']}
    proofs = {row['case_id']: row for row in independent['rows']}
    return dict(schema_version=1, work_package='A000-FROZEN-POSITION-ORIGINAL-AV-REPLAY-001',
                cases=[bind_case(short, spec, rows[spec['case_id']], proofs[spec['case_id']]) for short, spec in SPECS.items()],
                source_inputs=dict(position=head_pin, independent=proof_pin, position_manifest=manifest_pin),
                scope='Real source audio/video clocks and saved A000 position recombinations. Sequence positions can contain full-window context.',
                model_calls=0, backbone_forwards=0, validation_tensor_reads=0)


if __name__ == '__main__':
    result = build()
    raw = (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    path = HERE / 'binding_R1.json'
    if sys.argv[1:] == ['--check']:
        assert path.read_bytes() == raw
    elif not sys.argv[1:]:
        with path.open('xb') as stream:
            stream.write(raw)
    else:
        raise SystemExit('Use --check to read back the saved binding.')
    print(json.dumps(dict(cases=len(result['cases']), sha256=sha256(raw).hexdigest())))
