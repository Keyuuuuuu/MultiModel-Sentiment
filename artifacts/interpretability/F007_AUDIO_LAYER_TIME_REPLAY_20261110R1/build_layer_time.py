"""Bind the five saved F007 A000 conditions to their offset in the complete recording."""

import ast
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
import sys
import wave

import numpy as np


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parent
ROOT = HERE.parents[2]
BASE = ARTIFACTS / 'F007_YUNET_NATIVE_DIAGNOSTIC_20261109R1'
MEDIA = ARTIFACTS / 'F007_FULL_UTTERANCE_20261109R1/media'
CASE = ARTIFACTS / 'COHORT_ENGINEERING_PHASE_B_001_20261105/execution_R1/case'
PARENT = ARTIFACTS / 'A000_LOCAL_PARENT_READINESS_001_20261105/parent_R1'
COMMON_PATH = ARTIFACTS / 'F021_AUDIO_LAYER_TIME_REPLAY_20261110R1/build_layer_time.py'
COMMON_SHA = '23e88ff4cf8474c28a81b99c0ca0cdd91fb23ceea00fda201d5a1d29c748d038'
assert sha256(COMMON_PATH.read_bytes()).hexdigest() == COMMON_SHA
COMMON = runpy.run_path(str(COMMON_PATH))
pin, digest, find_payload = (COMMON[key] for key in ('pin', 'digest', 'find_payload'))
ORDER, LAYERS = (COMMON[key] for key in ('ORDER', 'LAYERS'))
CASE_ID = 'fold0:train:Ses03F_impro02_F007:hap'
CASE_SHA = 'a2a8a1830b52287fdf55cc9197d4325ef40d00a2ec4b8f2d6c6d9202739f0f5f'
BASE_SHA = '1b236ec13a6788f754902ec09b8b629cd59796b48c658bb503af3e18f3e8ea7e'
PAYLOAD_SHA = '74fd14fdeedd7b3d97d7626ab6f1073dafc24bdb15fc95481c2d3f3c74a5fd08'
MEDIA_SHA = '33fce1fc12f4a0da49d923b4f3d953233769d3423b674a27058eef44d4fa25d3'


def read_member(manifest, name):
    record = manifest['files'][name]
    assert 0 < record['bytes'] <= 4 * 1024**2
    return pin(CASE / name, record['sha256'], record['bytes'])


def raw_condition(read, shown, index):
    path = ORDER[index]
    observation, observation_pin = read(f'controls/observation_{index + 1:02d}.json')
    obs = json.loads(observation)
    assert obs['condition'] == shown['path'] == path
    assert obs['fixed_target_class'] == 'hap' and obs['fixed_target_index'] == 1
    assert obs['npz_file'] == shown['source_npz'] == f'condition_{index + 1:02d}_{path}.npz'
    packed, npz_pin = read('controls/' + obs['npz_file'])
    assert npz_pin['sha256'] == obs['npz_sha256'] == shown['source_npz_sha256']
    with np.load(BytesIO(packed), allow_pickle=False) as archive:
        assert set(archive.files) == set(obs['tensor_records'])
        arrays = {key: archive[key] for key in archive.files}
    for key, value in arrays.items():
        record = obs['tensor_records'][key]
        assert list(value.shape) == record['shape'] and digest(value.tobytes()) == record['sha256'], key
    assert arrays['audio'].shape == (1, 48000) and arrays['audio'].dtype == np.float32
    assert arrays['audio_mask'].dtype == arrays['mask'].dtype == np.bool_
    assert arrays['audio_mask'].shape == (1, 48000) and arrays['audio_mask'].all()
    assert arrays['mask'].shape == (1, 149) and arrays['mask'].all()
    assert arrays['anchor_times'].shape == (149,) and arrays['anchor_times'].dtype == np.float32
    assert arrays['sequence'].shape == (1, 149, 1024)
    assert arrays['logits'][0].tolist() == shown['logits'] and arrays['probabilities'][0].tolist() == shown['probabilities']
    assert obs['tensor_records']['audio']['sha256'] == shown['input_tensor_sha256']
    assert obs['tensor_records']['sequence']['sha256'] == shown['sequence']['sha256']
    modules = []
    for j, ((name, selector), hook, preview) in enumerate(zip(LAYERS, obs['module_records'], shown['modules'], strict=True)):
        key = f'module_{j:02d}'
        value = arrays[key]
        temporal = j < 2
        assert name == hook['name'] == preview['name'] and hook['selector'] == selector and hook['array_key'] == key
        assert hook['time_axis'] is None and preview['time_axis'] is None
        assert hook['sha256'] == preview['sha256'] == obs['tensor_records'][key]['sha256']
        assert hook['shape'] == preview['shape'] == list(value.shape)
        assert value.dtype == np.float32 and np.isfinite(value).all()
        assert value.shape == ((1, 149, 1024) if temporal else (1, 4))
        if not temporal:
            assert value.tobytes() == arrays['logits'].tobytes()
        assert COMMON['preview_equal'](value[0] if temporal else value, preview)
        rms = np.sqrt(np.square(value[0].astype(np.float64)).mean(axis=-1)).tolist() if temporal else None
        modules.append(dict(name=name, temporal=temporal, raw_tensor_sha256=hook['sha256'], shape=hook['shape'],
                            preview_row_index_ranges=preview['row_index_ranges'] if temporal else None,
                            token_rms=rms, coordinate_axis=1 if temporal else None, selector=selector))
    return (dict(path=path, modules=modules, fixed_target_index=1, fixed_target_class='hap', window=obs['selected_window'],
                 anchor_sha256=obs['tensor_records']['anchor_times']['sha256'],
                 feature_mask_sha256=obs['tensor_records']['mask']['sha256'], input_sha256=shown['input_tensor_sha256'],
                 npz=npz_pin, observation=observation_pin), arrays)


def replay_clock(page, payload, pins):
    evidence = json.loads(find_payload(page, 'f007-full-evidence'))
    receipt_raw, pins['full_media_receipt'] = pin(MEDIA / 'full_media_receipt_R1.json', MEDIA_SHA)
    receipt = json.loads(receipt_raw)
    assert receipt['case_id'] == CASE_ID and evidence['sample_id'] == receipt['sample_id'] == payload['sample_id']
    rate = receipt['audio']['sample_rate']
    assert rate == payload['audio']['sample_rate'] == 16000
    source_start, source_end = map(Fraction, receipt['source_interval_rational_seconds'])
    duration = source_end - source_start
    assert float(duration) == evidence['duration_s'] == receipt['duration_seconds'] == 5.4575
    assert float(source_start) == evidence['source_start_s'] == 45.3025
    attachment = payload['original_audio']
    first, end = (attachment[key] for key in ('first_source_sample', 'last_source_sample_exclusive'))
    assert (first, end) == (19660, 67660)
    window = [Fraction(i, rate) for i in (first, end)]
    assert list(map(float, window)) == evidence['model_crop_s'] == [1.22875, 4.22875]
    assert receipt['source_crop_half_open_samples'] == [0, 87320] and receipt['audio']['samples'] == 87320
    assert evidence['audio_sha256'] == receipt['audio']['sha256'] == attachment['source_audio_sha256']
    raw, pins['full_audio'] = pin(MEDIA / receipt['audio']['file'], evidence['audio_sha256'], receipt['audio']['bytes'])
    with wave.open(BytesIO(raw), 'rb') as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getnframes()) == (1, 2, rate, 87320)
        pcm = audio.readframes(87320)
    assert digest(pcm) == receipt['audio']['PCM_sha256']
    assert digest(pcm[2 * first:2 * end]) == attachment['excerpt_pcm_sha256']
    assert receipt['video']['sha256'] == evidence['video_sha256']
    _, pins['full_video'] = pin(MEDIA / receipt['video']['file'], evidence['video_sha256'], receipt['video']['bytes'])
    return rate, first, end, window, duration, source_start


def build():
    page, page_pin = pin(BASE / 'index.html', BASE_SHA)
    payload_raw = find_payload(page, 'cc-payload')
    assert digest(payload_raw) == PAYLOAD_SHA
    payload = json.loads(payload_raw)
    assert payload['case_id'] == CASE_ID and payload['actual_trained_parent_bound'] is True
    assert payload['fixed_target_index'] == 1 and payload['fixed_target_class'] == 'hap'
    assert payload['phase_b_manifest_sha256'] == CASE_SHA and payload['path_order'] == list(ORDER)
    manifest_raw, case_pin = pin(CASE / 'manifest.json', CASE_SHA)
    manifest = json.loads(manifest_raw)
    pins = dict(base_page=page_pin, actual_case=case_pin)

    def read(name):
        return read_member(manifest, name)

    for key, name in (('phase_b_report', 'phase_b_report.json'), ('controls_report', 'controls/report.json'),
                      ('controls_manifest', 'controls/manifest.json'), ('frozen_model_source', COMMON['MODEL_SOURCE']),
                      ('frozen_capture_source', COMMON['CAPTURE_SOURCE']), ('frozen_hook_source', COMMON['HOOK_SOURCE']),
                      ('frozen_dataset_source', COMMON['DATASET_SOURCE']), ('backbone_config', COMMON['BACKBONE_CONFIG'])):
        _, pins[key] = read(name)
    phase = json.loads((ROOT / pins['phase_b_report']['path']).read_bytes())
    controls = json.loads((ROOT / pins['controls_report']['path']).read_bytes())
    parent = phase['parent_binding']
    assert phase['sample_id'] == payload['sample_id'] and phase['actual_trained_parent_bound'] is True and phase['controls_executed'] is True
    assert parent['checkpoint_sha256'] == payload['provenance']['checkpoint_sha256'] and parent['run_id'] == payload['provenance']['parent_run_id']
    assert pins['controls_manifest']['sha256'] == phase['controls_manifest_sha256'] == payload['provenance']['controls_manifest_sha256']
    assert controls['status'] == 'complete' and controls['total_forward_count'] == 5 and controls['identity_all_saved_tensors_exact'] is True
    assert pins['frozen_model_source']['sha256'] == controls['source_fingerprints_before']['model_implementation']
    assert pins['frozen_capture_source']['sha256'] == controls['source_fingerprints_before']['executor']
    assert pins['backbone_config']['sha256'] == parent['analysis_loading_profile']['backbone_config_sha256']
    config_raw, pins['parent_config'] = pin(PARENT / 'fit/config.json', parent['config_sha256'])
    config = json.loads(config_raw)['model']
    assert config['variant'] == 'a0' and config['revision'] == parent['analysis_loading_profile']['backbone_revision']
    hook_tree = ast.parse((ROOT / pins['frozen_hook_source']['path']).read_bytes())
    hook_node, = [node.value for node in hook_tree.body if isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'HOOKS' for t in node.targets)]
    assert ast.literal_eval(hook_node) == list(LAYERS)
    _, pins['local_wavlm_source'] = pin(COMMON['WAVLM_SOURCE'], COMMON['WAVLM_SOURCE_SHA'])
    _, pins['geometry_and_readback_helpers'] = pin(COMMON_PATH, COMMON_SHA)
    rate, first, end, window, duration, source_start = replay_clock(page, payload, pins)
    assert rate == config['sample_rate'] and end - first == payload['audio']['valid_samples'] == 48000
    bb = json.loads((ROOT / pins['backbone_config']['path']).read_bytes())
    width, stride, tokens = COMMON['fixed_geometry'](bb, rate, end - first, first)
    for token in tokens:
        clip = Fraction(token['center_sample_exact']) / rate
        token['replay_time_s'] = float(window[0] + clip)
        token['dialogue_time_s'] = float(source_start + window[0] + clip)
    ideal = np.asarray([t['time_s'] for t in tokens], dtype=np.float32)
    conditions = []
    for index, shown in enumerate(payload['paths']):
        condition, arrays = raw_condition(read, shown, index)
        assert arrays['anchor_times'].tobytes() == ideal.tobytes()
        if index == 0:
            original = arrays
            pcm_sha = COMMON['verify_normalized_original'](payload, original['audio'])
            assert phase['input_sha256'] == condition['input_sha256']
            for token, actual in zip(tokens, arrays['anchor_times'].tolist(), strict=True):
                token['saved_anchor_s'] = actual
        COMMON['compare_activations'](condition, arrays, original, tokens)
        conditions.append(condition)
    assert len(conditions) == 5 and conditions[0]['modules'] == conditions[1]['modules']
    return dict(schema_version=1, case_id=CASE_ID, sample_id=payload['sample_id'], model_payload_sha256=PAYLOAD_SHA,
                parent_run_id=parent['run_id'], checkpoint_sha256=parent['checkpoint_sha256'], sample_rate=rate,
                clip_duration_s=3, clip_end_sample=end - first, replay_duration_s=float(duration),
                replay_model_window_s=list(map(float, window)), replay_model_window_samples=[first, end],
                covered_end_sample_exclusive=tokens[-1]['end_sample_exclusive'],
                replay_covered_end_s=(first + tokens[-1]['end_sample_exclusive']) / rate,
                conversation_source_start_s=float(source_start),
                utterance_crop_samples=[first, end], convolution_width_samples=width, convolution_stride_samples=stride,
                tokens=tokens, conditions=conditions, supported_modules=[name for name, _ in LAYERS[:2]],
                clip_level_module=LAYERS[2][0], original_crop_pcm_sha256=pcm_sha, source_inputs=pins,
                model_calls=0, physical_lip_synchrony_verified=False, trained_visual_parent_bound=False)


if __name__ == '__main__':
    report = build()
    raw = (json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    path = HERE / 'layer_time_R1.json'
    if sys.argv[1:] == ['--check']:
        assert path.read_bytes() == raw
    elif not sys.argv[1:]:
        with path.open('xb') as stream:
            stream.write(raw)
    else:
        raise SystemExit('Use --check to verify the saved mapping.')
    print(json.dumps(dict(tokens=len(report['tokens']), changed=[[(m['name'], len(m['changed_token_indices']))
          for m in row['modules'][:2]] for row in report['conditions']], sha256=digest(raw))))
