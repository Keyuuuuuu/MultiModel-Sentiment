"""Map two saved A000 hook outputs to the verified F021 audio replay clock."""

from fractions import Fraction
import ast
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import wave

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = HERE.parent / 'F021_YUNET_NATIVE_DIAGNOSTIC_20261109R1'
MEDIA = HERE.parent / 'F021_FROZEN_TRAIN_AV_REPLAY_20261109R1'
CASE = HERE.parent / 'ENDPOINT_COHORT_TRAIN_EXECUTION_001_20261105/p/18'
CASE_ID = 'fold0:train:Ses03F_impro02_F021:sad'
CASE_SHA = '16d355905621a39d3f44d9a76e4b9b62fa864c6acf84f376921ce043c19c8492'
BASE_SHA = '1f613394e032e7b3bfe47b0ff57b649b271f73a9b299ae7d6e2ed7d3fa8e7f3e'
PAYLOAD_SHA = '6e0b5e8a8d3b05cb5c7fc657a61c8e158b09fd0c3cd8e57d67b79c0881615b9d'
ORDER = ('original', 'identity', 'target_zero', 'low_zero', 'random_zero')
LAYERS = (('backbone.feature_projection.projection', []), ('backbone.encoder.layers.0', [0]), ('classifier', []))
MODEL_SOURCE = 'source_before_execution/src/avemotion/models.py'
CAPTURE_SOURCE = 'source_before_execution/analysis/interpretability/endpoint_cohort_control_execution.py'
HOOK_SOURCE = 'source_before_execution/analysis/interpretability/endpoint_control_execution.py'
DATASET_SOURCE = 'source_before_execution/src/avemotion/datasets.py'
BACKBONE_CONFIG = ('source_before_execution/artifacts/interpretability/A000_LOCAL_PARENT_READINESS_001_20261105/'
                   'assets/wavlm_large_c142_config_R2.json')
WAVLM_SOURCE = ROOT / '.venv/Lib/site-packages/transformers/models/wavlm/modeling_wavlm.py'
WAVLM_SOURCE_SHA = '2d876ea90e1df2e049149a248b47c9f8ab496dbf5a95ee5da9222ed439b62cdf'


def digest(raw):
    return sha256(raw).hexdigest()


def pin(path, expected, expected_size=None):
    raw = path.read_bytes()
    if digest(raw) != expected or (expected_size is not None and len(raw) != expected_size):
        raise ValueError(f'Evidence digest or size differs: {path}')
    return raw, {'path': path.relative_to(ROOT).as_posix(), 'bytes': len(raw), 'sha256': expected}


def case_reader(manifest):
    def read(name):
        info = manifest['files'][name]
        if not 0 < info['bytes'] <= 4 * 1024**2:
            raise ValueError(f'Unexpected member size: {name}')
        return pin(CASE / name, info['sha256'], info['bytes'])
    return read


def find_payload(raw, name):
    pattern = rb'<script id="' + name.encode() + rb'" type="application/json">(.*?)</script>'
    result, = re.findall(pattern, raw, re.S)
    return result


def fixed_geometry(config, sample_rate, samples, utterance_first):
    kernels, strides = config['conv_kernel'], config['conv_stride']
    assert config['feat_extract_norm'] == 'layer' and config.get('add_adapter', False) is False
    assert config['do_stable_layer_norm'] is True
    assert kernels == [10, 3, 3, 3, 3, 2, 2] and strides == [5, 2, 2, 2, 2, 2, 2]
    width, stride, length = 1, 1, samples
    for kernel, step in zip(kernels, strides, strict=True):
        width += (kernel - 1) * stride
        stride *= step
        length = (length - kernel) // step + 1
    assert (width, stride, length) == (400, 320, 149)
    tokens = []
    for index in range(length):
        start = index * stride
        center = Fraction(2 * start + width - 1, 2)
        tokens.append(dict(index=index, time_s=float(center / sample_rate), center_sample_exact=str(center),
                           start_sample=start, end_sample_exclusive=start + width,
                           utterance_start_sample=utterance_first + start,
                           utterance_end_sample_exclusive=utterance_first + start + width))
    return width, stride, tokens


def preview_equal(matrix, shown):
    rows, columns = shown['row_index_ranges'], shown['column_index_ranges']
    for spans, stop in ((rows, matrix.shape[0]), (columns, matrix.shape[1])):
        assert spans[0][0] == 0 and spans[-1][1] == stop
        assert all(0 <= a < b <= stop for a, b in spans)
        assert all(b == c for (_, b), (c, _) in zip(spans, spans[1:]))
    means = [[float(f'{matrix[a:b, c:d].mean(dtype=np.float64):.7g}') for c, d in columns] for a, b in rows]
    return means == shown['rows']


def condition(read, path, expected, index, tokens):
    name = expected['path']
    observation, observation_pin = read(f'controls/observation_{index + 1:02d}.json')
    obs = json.loads(observation)
    assert obs['condition'] == name and obs['npz_file'] == expected['source_npz']
    assert obs['npz_sha256'] == expected['source_npz_sha256']
    assert obs['fixed_target_class'] == 'sad' and obs['fixed_target_index'] == 3
    npz, npz_pin = read('controls/' + obs['npz_file'])
    assert npz_pin['sha256'] == obs['npz_sha256']
    with np.load(BytesIO(npz), allow_pickle=False) as saved:
        assert set(saved.files) == set(obs['tensor_records'])
        arrays = {key: saved[key] for key in saved.files}
    for key, value in arrays.items():
        recorded = obs['tensor_records'][key]
        assert list(value.shape) == recorded['shape'] and digest(value.tobytes()) == recorded['sha256'], key
    assert arrays['audio'].shape == (1, 48000) and arrays['audio'].dtype == np.float32
    assert arrays['audio_mask'].dtype == arrays['mask'].dtype == np.bool_
    assert arrays['audio_mask'].shape == (1, 48000) and arrays['audio_mask'].all()
    assert arrays['mask'].shape == (1, len(tokens)) and arrays['mask'].all()
    assert arrays['anchor_times'].dtype == np.float32 and arrays['anchor_times'].shape == (len(tokens),)
    assert arrays['sequence'].shape == (1, len(tokens), 1024)
    assert np.array_equal(arrays['anchor_times'], np.asarray([token['time_s'] for token in tokens], dtype=np.float32))
    assert arrays['logits'][0].tolist() == expected['logits'] and arrays['probabilities'][0].tolist() == expected['probabilities']
    assert obs['tensor_records']['audio']['sha256'] == expected['input_tensor_sha256']
    assert obs['tensor_records']['sequence']['sha256'] == expected['sequence']['sha256']
    assert expected['path'] == ORDER[index] == path
    modules = []
    for i, ((layer, selector), hook, shown) in enumerate(zip(LAYERS, obs['module_records'], expected['modules'], strict=True)):
        key = f'module_{i:02d}'
        value = arrays[key]
        temporal = i < 2
        assert hook['name'] == shown['name'] == layer and hook['array_key'] == key and hook['selector'] == selector
        assert hook['time_axis'] is None and shown['time_axis'] is None
        assert hook['sha256'] == shown['sha256'] == obs['tensor_records'][key]['sha256']
        assert value.dtype == np.float32 and np.isfinite(value).all()
        assert value.shape == ((1, len(tokens), 1024) if temporal else (1, 4))
        if not temporal:
            assert np.array_equal(value, arrays['logits'])
        assert preview_equal(value.reshape((-1, value.shape[-1])), shown)
        rms = np.sqrt(np.square(value[0].astype(np.float64)).mean(axis=-1)).tolist() if temporal else None
        modules.append(dict(name=layer, temporal=temporal, raw_tensor_sha256=hook['sha256'], shape=hook['shape'],
                            preview_row_index_ranges=shown['row_index_ranges'] if temporal else None, token_rms=rms,
                            coordinate_axis=1 if temporal else None, selector=selector))
    return (dict(path=name, modules=modules, fixed_target_index=3, fixed_target_class='sad', window=obs['selected_window'],
                 anchor_sha256=obs['tensor_records']['anchor_times']['sha256'],
                 feature_mask_sha256=obs['tensor_records']['mask']['sha256'],
                 input_sha256=obs['tensor_records']['audio']['sha256'], npz=npz_pin, observation=observation_pin),
            arrays)


def compare_activations(row, arrays, original, tokens):
    window = row['window']
    start, end = (window['start_sample'], window['end_sample_exclusive']) if window else (0, 0)
    changed_input = np.flatnonzero(arrays['audio'][0].view('<u4') != original['audio'][0].view('<u4'))
    assert changed_input.tolist() == list(range(start, end))
    support = [t['index'] for t in tokens if start < end and t['start_sample'] < end and start < t['end_sample_exclusive']]
    row['changed_input_samples'] = len(changed_input)
    row['nominally_overlapping_token_indices'] = support
    for index, module in enumerate(row['modules'][:2]):
        name = f'module_{index:02d}'
        unequal = arrays[name][0].view('<u4') != original[name][0].view('<u4')
        module['changed_token_indices'] = np.flatnonzero(unequal.any(axis=-1)).tolist()
    assert row['modules'][0]['changed_token_indices'] == support


def verify_normalized_original(payload, raw_model_audio):
    prefix, data = payload['original_audio']['audio_data_uri'].split(',', 1)
    assert prefix == 'data:audio/wav;base64'
    with wave.open(BytesIO(base64.b64decode(data, validate=True)), 'rb') as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getnframes()) == (1, 2, 16000, 48000)
        pcm = audio.readframes(48000)
    assert digest(pcm) == payload['original_audio']['excerpt_pcm_sha256']
    samples = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / np.float32(32768)
    normalized = (samples - samples.mean()) / np.sqrt(samples.var() + np.float32(1e-7))
    assert normalized.tobytes() == raw_model_audio[0].tobytes()
    return digest(pcm)


def build():
    raw, page_pin = pin(BASE / 'index.html', BASE_SHA)
    payload_raw = find_payload(raw, 'cc-payload')
    assert digest(payload_raw) == PAYLOAD_SHA
    payload = json.loads(payload_raw)
    assert payload['case_id'] == CASE_ID and payload['actual_trained_parent_bound'] is True
    assert payload['fixed_target_class'] == 'sad' and payload['path_order'] == list(ORDER)
    case_manifest, case_pin = pin(CASE / 'manifest.json', CASE_SHA)
    assert CASE_SHA == payload['case_manifest_sha256']
    read = case_reader(json.loads(case_manifest))
    report_raw, report_pin = read('case_report.json')
    report = json.loads(report_raw)
    assert report['case_id'] == CASE_ID and report['actual_trained_parent_bound'] is True and report['controls_executed'] is True
    parent = report['parent_binding']
    assert parent['checkpoint_sha256'] == payload['provenance']['checkpoint_sha256'] and parent['run_id'] == payload['provenance']['parent_run_id']
    controls_raw, controls_pin = read('controls/report.json')
    controls = json.loads(controls_raw)
    assert controls['status'] == 'complete' and controls['total_forward_count'] == 5 and controls['identity_all_saved_tensors_exact'] is True
    config_raw, config_pin = read('parent_evidence/config.json')
    config = json.loads(config_raw)['model']
    assert config_pin['sha256'] == parent['config_sha256'] and config['variant'] == 'a0'
    bb_raw, bb_pin = read(BACKBONE_CONFIG)
    assert bb_pin['sha256'] == parent['analysis_loading_profile']['backbone_config_sha256']
    assert config['revision'] == parent['analysis_loading_profile']['backbone_revision']
    model_raw, model_pin = read(MODEL_SOURCE)
    capture_raw, capture_pin = read(CAPTURE_SOURCE)
    hook_raw, hook_pin = read(HOOK_SOURCE)
    dataset_raw, dataset_pin = read(DATASET_SOURCE)
    assert model_pin['sha256'] == controls['source_fingerprints_before']['model_implementation']
    assert capture_pin['sha256'] == controls['source_fingerprints_before']['executor']
    assert b'(receptive_field - 1) / 2' in model_raw and b'pooled = masked_stats(sequence, feature_mask)' in model_raw
    assert b'common.HOOKS' in capture_raw and b'audio.var() + 1e-7' in dataset_raw
    hooks, = [node.value for node in ast.parse(hook_raw).body if isinstance(node, ast.Assign)
              and any(isinstance(target, ast.Name) and target.id == 'HOOKS' for target in node.targets)]
    assert ast.literal_eval(hooks) == list(LAYERS)
    _, wavlm_pin = pin(WAVLM_SOURCE, WAVLM_SOURCE_SHA)
    video_raw, video_pin = pin(MEDIA / 'video_receipt_R1.json', '96aaf614a62516bd38af16faa85eb8ff8aa2cb2acfe51e18358925bd321944a7')
    video = json.loads(video_raw)
    assert video['case_id'] == CASE_ID and video['crop_half_open_samples'] == [28960, 76960]
    assert [payload['original_audio'][k] for k in ('first_source_sample', 'last_source_sample_exclusive')] == video['crop_half_open_samples']
    assert payload['original_audio']['source_audio_sha256'] == video['original_crop_wave_sha256']
    sample_rate = config['sample_rate']
    assert sample_rate == report['sample_rate'] == payload['audio']['sample_rate'] == 16000
    samples = report['valid_samples']
    assert samples == payload['audio']['valid_samples'] == 48000
    assert Fraction(video['reference_time_half_open'][1]) - Fraction(video['reference_time_half_open'][0]) == Fraction(samples, sample_rate)
    width, stride, tokens = fixed_geometry(json.loads(bb_raw), sample_rate, samples, video['crop_half_open_samples'][0])
    conditions = []
    for i, (path, observed) in enumerate(zip(ORDER, payload['paths'], strict=True)):
        row, arrays = condition(read, path, observed, i, tokens)
        if i == 0:
            original = arrays
            pcm_sha = verify_normalized_original(payload, original['audio'])
        compare_activations(row, arrays, original, tokens)
        conditions.append(row)
        for token, exact in zip(tokens, arrays['anchor_times'].tolist(), strict=True):
            assert token.get('saved_anchor_s', exact) == exact
            token['saved_anchor_s'] = exact
    assert conditions[0]['modules'] == conditions[1]['modules']
    return dict(schema_version=1, case_id=CASE_ID, sample_id=payload['sample_id'], model_payload_sha256=PAYLOAD_SHA,
                parent_run_id=parent['run_id'], checkpoint_sha256=parent['checkpoint_sha256'], sample_rate=sample_rate,
                clip_duration_s=3, clip_end_sample=samples, covered_end_sample_exclusive=tokens[-1]['end_sample_exclusive'],
                convolution_width_samples=width, convolution_stride_samples=stride,
                dialogue_reference_window_s=video['reference_time_half_open'], utterance_crop_samples=video['crop_half_open_samples'],
                tokens=tokens, conditions=conditions, supported_modules=[layer for layer, _ in LAYERS[:2]],
                clip_level_module=LAYERS[2][0], source_inputs=dict(base_page=page_pin, actual_case=case_pin, case_report=report_pin,
                    controls_report=controls_pin, parent_config=config_pin, backbone_config=bb_pin, frozen_model_source=model_pin,
                    frozen_capture_source=capture_pin, frozen_hook_source=hook_pin, frozen_dataset_source=dataset_pin,
                    local_wavlm_source=wavlm_pin, video_receipt=video_pin), original_crop_pcm_sha256=pcm_sha,
                model_calls=0, physical_lip_synchrony_verified=False, trained_visual_parent_bound=False,
                semantics=dict(anchor='Position on the original replay clock using the saved model convolution lattice.',
                               range='Nominal convolutional input support on the model sample clock, not a contextual causal boundary.',
                               layer_0='Encoder tokens retain their index and can use other time positions.',
                               classifier='The saved four outputs describe the full clip after pooling.',
                               rms='Square root of the mean of the 1,024 squared saved activation values for a token.'))


if __name__ == '__main__':
    result = build()
    raw = (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    path = HERE / 'layer_time_R1.json'
    if sys.argv[1:] == ['--check']:
        assert path.read_bytes() == raw
    elif not sys.argv[1:]:
        with path.open('xb') as stream:
            stream.write(raw)
    else:
        raise SystemExit('Use --check to verify the saved mapping.')
    print(json.dumps(dict(tokens=len(result['tokens']), supported_modules=result['supported_modules'], sha256=digest(raw))))
