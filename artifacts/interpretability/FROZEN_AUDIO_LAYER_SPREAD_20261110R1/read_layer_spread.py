"""Read archived A000 tensor words for the completed, frozen train cases."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZIP_STORED, ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACTS = HERE.parent
PROTOCOL_SHA = '6432a4086aeefff6fa65f27405d63cec70d0ef10f4c392a7a5f49bfcd894c834'
F007 = 'fold0:train:Ses03F_impro02_F007:hap'
ENGINEERING = ARTIFACTS / 'COHORT_ENGINEERING_PHASE_B_001_20261105/execution_R1/case'
GENERIC = ARTIFACTS / 'ENDPOINT_COHORT_TRAIN_EXECUTION_001_20261105/p'
ORDER = ('original', 'identity', 'target_zero', 'low_zero', 'random_zero')
MODULES = ('backbone.feature_projection.projection', 'backbone.encoder.layers.0', 'classifier')
MODULE_KEYS = ('module_00', 'module_01', 'module_02')
TENSORS = {'audio', 'audio_mask', 'anchor_times', 'mask', 'labels', 'sequence',
           'logits', 'probabilities', *MODULE_KEYS}
LIMIT = 4 * 1024**2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, expected_sha, expected_bytes=None):
    path = path.resolve(strict=True)
    relative = path.relative_to(ROOT).as_posix()
    size = path.stat().st_size
    require(0 < size <= LIMIT and expected_bytes in (None, size), f'Size mismatch: {relative}')
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    require(len(raw) == size and digest == expected_sha, f'SHA-256 mismatch: {relative}')
    return raw, dict(path=relative, sha256=digest, bytes=size)


def member(directory, manifest, name):
    record = manifest['files'][name]
    return read(directory / name, record['sha256'], record['bytes'])


def geometry(config, samples):
    width, hop, length = 1, 1, samples
    require(config['feat_extract_norm'] == 'layer' and config.get('add_adapter') is False,
            'Unsupported WavLM front-end')
    for kernel, stride in zip(config['conv_kernel'], config['conv_stride'], strict=True):
        width += (kernel - 1) * hop
        hop *= stride
        length = (length - kernel) // stride + 1
    require(width == 400 and hop == 320 and length > 0, 'Frozen temporal geometry differs')
    return width, hop, length


def load_arrays(raw):
    with ZipFile(BytesIO(raw)) as container:
        members = container.infolist()
        require(len(members) == len(TENSORS) and {r.filename for r in members} ==
                {key + '.npy' for key in TENSORS}, 'Unexpected tensor archive members')
        require(all(r.compress_type == ZIP_STORED and 0 < r.file_size <= LIMIT for r in members),
                'Unexpected tensor archive storage')
    with np.load(BytesIO(raw), allow_pickle=False) as arrays:
        return {key: arrays[key] for key in sorted(TENSORS)}


def validate_arrays(arrays, obs, shown, config, rate, valid_audio):
    records = obs['tensor_records']
    require(set(records) == TENSORS and arrays['audio'].ndim == 2, 'Unexpected tensor records')
    samples = arrays['audio'].shape[1]
    require(400 <= valid_audio <= samples <= 48000, 'Unexpected audio sample count')
    width, hop, tokens = geometry(config, samples)
    valid_tokens = geometry(config, valid_audio)[2]
    hidden = config['hidden_size']
    specs = {'audio': ('<f4', (1, samples)), 'audio_mask': ('?', (1, samples)),
             'anchor_times': ('<f4', (tokens,)), 'mask': ('?', (1, tokens)),
             'labels': ('<i8', (1,)), 'sequence': ('<f4', (1, tokens, hidden)),
             'logits': ('<f4', (1, 4)), 'probabilities': ('<f4', (1, 4)),
             'module_00': ('<f4', (1, tokens, hidden)), 'module_01': ('<f4', (1, tokens, hidden)),
             'module_02': ('<f4', (1, 4))}
    torch_types = {'<f4': 'torch.float32', '?': 'torch.bool', '<i8': 'torch.int64'}
    for key, (dtype, shape) in specs.items():
        value, record = arrays[key], records[key]
        require(value.dtype == np.dtype(dtype) and value.shape == shape and np.isfinite(value).all()
                and record['array_key'] == key and record['dtype'] == torch_types[dtype]
                and record['shape'] == list(shape) and record['sha256'] == sha256(value.tobytes()).hexdigest(),
                f'Tensor record mismatch: {key}')
    require(np.array_equal(arrays['audio_mask'][0], np.arange(samples) < valid_audio)
            and np.array_equal(arrays['mask'][0], np.arange(tokens) < valid_tokens), 'Invalid prefix masks')
    anchors = ((np.arange(tokens) * hop + (width - 1) / 2) / rate).astype('<f4')
    require(np.array_equal(arrays['anchor_times'].view('<u4'), anchors.view('<u4')), 'Anchor words differ')
    require(obs['input_tensor_identity'] == {key: records[key] for key in ('audio', 'audio_mask', 'labels')}
            and records['audio']['sha256'] == shown['input_tensor_sha256']
            and records['sequence']['sha256'] == shown['sequence']['sha256']
            and records['sequence']['shape'] == shown['sequence']['original_shape'], 'Replay input or sequence differs')
    for name, key, selector, record, displayed in zip(
            MODULES, MODULE_KEYS, ([], [0], []), obs['module_records'], shown['modules'], strict=True):
        expected = records[key]
        require(record['name'] == displayed['name'] == name and record['selector'] == selector
                and record['array_key'] == key and record['time_axis'] == displayed['time_axis'] is None
                and record['shape'] == displayed['shape'] == expected['shape']
                and record['sha256'] == displayed['sha256'] == expected['sha256']
                and record['dtype'] == expected['dtype'], f'Replay hook mismatch: {name}')
    require(arrays['module_02'].tobytes() == arrays['logits'].tobytes()
            and arrays['logits'][0].tolist() == shown['logits'] == obs['logits']
            and arrays['probabilities'][0].tolist() == shown['probabilities'] == obs['probabilities'],
            'Replay classifier differs')
    return width, hop, valid_tokens


def changed_metrics(arrays, original, obs, valid_audio, valid_tokens, width, hop):
    for key in ('audio_mask', 'mask', 'anchor_times', 'labels'):
        require(arrays[key].tobytes() == original[key].tobytes(), f'Condition changed invariant: {key}')
    input_words = arrays['audio'][0].view('<u4')
    changed = input_words != original['audio'][0].view('<u4')
    require(not changed[valid_audio:].any(), 'Condition changed padded samples')
    count = int(changed.sum())
    require(count == obs['changed_samples_by_original_bits'], 'Changed input count differs')
    window = obs['selected_window']
    interval = None
    if obs['condition'] in ORDER[:2]:
        require(window is None and not count and obs['assigned_support_samples'] == 0,
                'Original or identity declares a sample edit')
    else:
        first, end = window['start_sample'], window['end_sample_exclusive']
        require(0 <= first < end <= valid_audio and end - first == obs['assigned_support_samples']
                and count == window['zeroing_actual_changed_samples_by_bits']
                and not changed[:first].any() and not changed[end:].any() and not input_words[first:end].any(),
                'Zeroed condition disagrees with assigned sample window')
        interval = [first, end]
    edges = np.flatnonzero(np.diff(np.r_[False, changed[:valid_audio], False])).tolist()
    prefix = np.r_[0, np.cumsum(changed[:valid_audio], dtype=np.int64)]
    starts = np.arange(valid_tokens) * hop
    overlap = prefix[starts + width] != prefix[starts]
    result = dict(changed_input_count=count, assigned_sample_window=interval,
                  changed_input_sample_runs=[edges[i:i + 2] for i in range(0, len(edges), 2)],
                  nominal_overlap_count=int(overlap.sum()), nominal_overlap_indices=np.flatnonzero(overlap).tolist())
    for key, name in zip(MODULE_KEYS[:2], ('projection', 'encoder0'), strict=True):
        words = arrays[key][0, :valid_tokens].view('<u4')
        reference = original[key][0, :valid_tokens].view('<u4')
        differences = (words != reference).any(axis=-1)
        result.update({f'{name}_changed_count': int(differences.sum()),
                       f'{name}_changed_indices': np.flatnonzero(differences).tolist(),
                       f'{name}_changed_outside_nominal_indices': np.flatnonzero(differences & ~overlap).tolist(),
                       f'{name}_unchanged_inside_overlap_indices': np.flatnonzero(overlap & ~differences).tolist()})
        result['projection_nominal_exact' if name == 'projection' else 'encoder0_all_tokens_changed'] = bool(
            np.array_equal(differences, overlap) if name == 'projection' else differences.all())
    return result


def read_case(row, queued, replay, browser, browser_manifest, planned, config, parent, protocol_pins):
    case_id = row['case_id']
    proof = row['proof']
    view = replay['view']
    require(view is not None and (view['case_manifest_sha256'], view['reader_verdict_sha256'], view['source_sha256'])
            == (proof['case_manifest_sha256'], proof['reader_verdict_sha256'], proof['replay_source_sha256']),
            'Comparison and replay proofs differ')
    raw, replay_page = member(browser, browser_manifest, view['bundled_page'])
    payloads = re.findall(rb'<script\b[^>]*\bid=["\x27]cc-payload["\x27][^>]*>(.*?)</script>', raw, re.DOTALL)
    require(len(payloads) == 1, 'Expected exactly one sealed replay payload')
    payload = json.loads(payloads[0])
    provenance = payload['provenance']
    rate, valid_audio = queued['sample_rate'], queued['valid_samples']
    require(payload['sample_id'] == row['sample_id'] and payload['case_id'] == case_id
            and payload['partition'] == 'train' and payload['fold'] == 0
            and payload['fixed_target_class'] == row['target_class'] == queued['fixed_target_class']
            and payload['fixed_target_index'] == queued['fixed_target_index']
            and payload['classes'][payload['fixed_target_index']] == row['target_class']
            and payload['actual_trained_parent_bound'] is True and payload['controls_executed'] is True
            and payload['audio']['sample_rate'] == rate == parent['sample_rate']
            and payload['audio']['valid_samples'] == valid_audio and payload['path_order'] == list(ORDER),
            'Replay input identity differs')
    require(provenance['parent_run_id'] == parent['run_id']
            and provenance['checkpoint_sha256'] == parent['checkpoint_sha256']
            and provenance['frozen_cohort_record_sha256'] == queued['frozen_cohort_record_sha256']
            and payload['phase_b_manifest_sha256'] == proof['case_manifest_sha256'], 'Replay parent identity differs')
    directory = ENGINEERING
    if case_id != F007:
        directory = Path(provenance['published_case_directory']).resolve(strict=True)
        require(directory.parent == GENERIC and re.fullmatch(r'\d{2}', directory.name) is not None
                and payload['case_manifest_sha256'] == proof['case_manifest_sha256']
                and provenance['reader_verdict_sha256'] == proof['reader_verdict_sha256'], 'Generic case path differs')
        if 'case_directory' in planned:
            require(directory == Path(planned['case_directory']).resolve(strict=True), 'Plan case directory differs')
    require(planned['case_manifest_sha256'] == proof['case_manifest_sha256']
            and planned['reader_verdict_sha256'] == proof['reader_verdict_sha256'], 'Input plan case identity differs')
    manifest_raw, case_manifest = read(directory / 'manifest.json', proof['case_manifest_sha256'])
    manifest = json.loads(manifest_raw)
    controls_raw, controls_manifest = member(directory, manifest, 'controls/manifest.json')
    require(controls_manifest['sha256'] == provenance['controls_manifest_sha256'], 'Replay controls manifest differs')
    controls = json.loads(controls_raw)
    binding_raw, binding_pin = member(directory, manifest, 'parent_input_binding.json')
    binding = json.loads(binding_raw)
    bound_parent, prepared = binding['parent_binding'], binding['prepared_metadata']
    require(bound_parent['run_id'] == parent['run_id'] and bound_parent['checkpoint_sha256'] == parent['checkpoint_sha256']
            and bound_parent['analysis_loading_profile']['backbone_config_sha256'] == protocol_pins['backbone_config']['sha256']
            and bound_parent['synthetic'] is False and binding['frozen_record_sha256'] == queued['frozen_cohort_record_sha256']
            and binding['identities']['prepared_sha256'] == queued['prepared_file_sha256']
            and prepared['sample_id'] == row['sample_id'] and prepared['source_rate'] == rate
            and prepared['first_source_sample'] == queued['source_crop_first_sample']
            and prepared['last_source_sample_exclusive'] == queued['source_crop_end_sample_exclusive']
            and prepared['source_audio_sha256'] == queued['source_audio_sha256'], 'Parent prepared input differs')
    original = None
    conditions = {}
    for i, (condition, shown) in enumerate(zip(ORDER, payload['paths'], strict=True), start=1):
        obs_name = f'observation_{i:02d}.json'
        obs_raw, observation = member(directory / 'controls', controls, obs_name)
        obs = json.loads(obs_raw)
        npz_name = f'condition_{i:02d}_{condition}.npz'
        require(obs['condition'] == shown['path'] == condition and obs['index'] == i - 1
                and obs['npz_file'] == shown['source_npz'] == npz_name
                and obs['selected_window'] == shown['window']
                and obs['fixed_target_class'] == row['target_class']
                and obs['fixed_target_index'] == payload['fixed_target_index'], 'Condition identity differs')
        packed, npz = member(directory / 'controls', controls, npz_name)
        for name, pin in ((obs_name, observation), (npz_name, npz)):
            require(manifest['files']['controls/' + name] == {key: pin[key] for key in ('sha256', 'bytes')},
                    f'Outer and controls member pins differ: {name}')
        require(npz['sha256'] == obs['npz_sha256'] == shown['source_npz_sha256'], 'Replay NPZ differs')
        arrays = load_arrays(packed)
        width, hop, valid_tokens = validate_arrays(arrays, obs, shown, config, rate, valid_audio)
        if original is None:
            original = arrays
            require(obs['tensor_records']['audio']['sha256'] == queued['normalized_model_input_sha256']
                    == payload['audio']['normalized_input_sha256'], 'Frozen normalized input differs')
        elif condition == 'identity':
            require(all(arrays[key].tobytes() == original[key].tobytes() for key in TENSORS),
                    'Identity condition differs from original')
        metrics = changed_metrics(arrays, original, obs, valid_audio, valid_tokens, width, hop)
        conditions[condition] = dict(npz=npz, observation=observation, tensor_records=obs['tensor_records'], **metrics)
    return dict(token_count=valid_tokens, valid_audio_samples=valid_audio, case_manifest=case_manifest,
                controls_manifest=controls_manifest, parent_input_binding=binding_pin, replay_page=replay_page,
                replay_payload_sha256=sha256(payloads[0]).hexdigest(), conditions=conditions)


def summary(rows, membership):
    complete = [row['readback'] for row in rows if row['readback'] is not None]
    by_condition = {}
    for condition in ORDER:
        values = [row['conditions'][condition] for row in complete]
        by_condition[condition] = dict(cases=len(values), token_count=sum(row['token_count'] for row in complete),
            nominal_overlap_count=sum(row['nominal_overlap_count'] for row in values),
            projection_changed_count=sum(row['projection_changed_count'] for row in values),
            projection_nominal_exact_cases=sum(row['projection_nominal_exact'] for row in values),
            projection_changed_outside_nominal_count=sum(len(row['projection_changed_outside_nominal_indices']) for row in values),
            encoder0_changed_count=sum(row['encoder0_changed_count'] for row in values),
            encoder0_all_tokens_changed_cases=sum(row['encoder0_all_tokens_changed'] for row in values),
            encoder0_changed_outside_nominal_count=sum(len(row['encoder0_changed_outside_nominal_indices']) for row in values))
    edits = [row['conditions'][condition] for row in complete for condition in ORDER[2:]]
    tokens = [row['token_count'] for row in complete]
    return dict(total_rows=len(rows), train_total=membership['complete_train'] + membership['excluded_train'],
                train_complete=membership['complete_train'], train_excluded=membership['excluded_train'],
                val_withheld=membership['withheld_val'], by_condition=by_condition,
                edited_conditions=len(edits), projection_nominal_exact_edited_conditions=sum(row['projection_nominal_exact'] for row in edits),
                encoder0_all_tokens_changed_edited_conditions=sum(row['encoder0_all_tokens_changed'] for row in edits),
                token_count_range=[min(tokens), max(tokens)],
                projection_changed_count_range=[min(row['projection_changed_count'] for row in edits), max(row['projection_changed_count'] for row in edits)],
                encoder0_changed_count_range=[min(row['encoder0_changed_count'] for row in edits), max(row['encoder0_changed_count'] for row in edits)])


def build():
    raw, protocol_pin = read(HERE / 'protocol_R1.json', PROTOCOL_SHA)
    protocol = json.loads(raw)
    require(protocol['conditions'] == list(ORDER) and protocol['modules'] == list(MODULES[:2]), 'Frozen criteria differ')
    inputs, pins = {}, {}
    for name, record in protocol['inputs'].items():
        raw, pins[name] = read(ROOT / record['path'], record['sha256'])
        inputs[name] = json.loads(raw)
    c_pin = pins['comparison']
    require(inputs['comparison_manifest']['files'][Path(c_pin['path']).name] ==
            {key: c_pin[key] for key in ('sha256', 'bytes')}, 'Comparison manifest pin differs')
    require(inputs['comparison']['validation_execution_authorized'] is False, 'Validation gate differs')
    replay_directory = (ROOT / pins['replay_manifest']['path']).parent
    raw, pins['replay_input_plan'] = member(replay_directory, inputs['replay_manifest'], 'input_plan_R1.json')
    plan = json.loads(raw)
    require(plan['original_queue_sha256'] == pins['queue']['sha256']
            and plan['validation_execution_authorized'] is False, 'Replay queue or validation gate differs')
    planned = {row['case_id']: row for row in plan['new_exports']}
    require(not planned.keys() & plan['reused_views'].keys(), 'Duplicate planned case')
    planned.update(plan['reused_views'])
    browser = replay_directory / 'browser_R1'
    raw, pins['browser_manifest'] = member(replay_directory, inputs['replay_manifest'], 'browser_R1/manifest.json')
    browser_manifest = json.loads(raw)
    raw, pins['browser_catalogue'] = member(browser, browser_manifest, 'catalogue.json')
    catalogue = json.loads(raw)
    require(catalogue['validation_execution_authorized'] is False, 'Replay validation gate differs')
    comparison = inputs['comparison']['rows']
    membership = protocol['expected_membership']
    counts = Counter((row['partition'], row['status']) for row in comparison)
    require(counts == {('train', 'complete'): membership['complete_train'],
                       ('train', 'excluded_quality_gate'): membership['excluded_train'],
                       ('val', 'withheld'): membership['withheld_val']}, 'Frozen membership differs')
    expected_partitions = ['train'] * (membership['complete_train'] + membership['excluded_train']) + ['val'] * membership['withheld_val']
    require([row['partition'] for row in comparison] == expected_partitions, 'Frozen partition order differs')
    ids = [row['case_id'] for row in comparison]
    require(len(set(ids)) == len(ids) and ids == [row['case_id'] for row in catalogue['rows']], 'Catalogue order differs')
    queue = {row['case_id']: row for row in inputs['queue']['cases']}
    require(set(queue) == set(ids) and len(queue) == len(inputs['queue']['cases']), 'Frozen queue membership differs')
    require(set(planned) == {row['case_id'] for row in comparison if row['status'] == 'complete'}, 'Planned membership differs')
    require(len(planned) * len(ORDER) == protocol['max_condition_archives'], 'Archive bound differs')
    rows = []
    for source, replay in zip(comparison, catalogue['rows'], strict=True):
        case_id = source['case_id']
        queued = queue[case_id]
        require(source['partition'] == replay['partition'] == queued['partition']
                and source['sample_id'] == replay['sample_id'] == queued['sample_id']
                and source['target_class'] == replay['target_class'] == queued['fixed_target_class'], 'Frozen row identity differs')
        row = {key: source[key] for key in ('case_id', 'sample_id', 'partition', 'target_class', 'status', 'reason', 'link')}
        row['readback'] = None
        if row['status'] == 'complete':
            try:
                row['readback'] = read_case(source, queued, replay, browser, browser_manifest, planned[case_id],
                                            inputs['backbone_config'], protocol['expected_parent'], pins)
            except (KeyError, OSError, ValueError) as error:
                raise ValueError(f'{case_id}: {error}') from error
        else:
            require(source['proof'] is None and replay['view'] is None, 'Unexpected incomplete case evidence')
            row['reason_zh'] = source['reason_zh']
        rows.append(row)
    return dict(schema_version=1, work_package=protocol['work_package'], protocol=protocol_pin, inputs=pins,
                parent=protocol['expected_parent'], rows=rows, summary=summary(rows, membership),
                summary_scope=protocol['summary_scope'], condition_archives_read=len(planned) * len(ORDER),
                model_calls=0, checkpoint_reads=0, validation_tensor_reads=0)


if __name__ == '__main__':
    output = HERE / 'layer_spread_R1.json'
    require(not output.exists(), 'Sealed result already exists')
    report = build()
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8') + b'\n'
    with output.open('xb') as target:
        target.write(encoded)
    print(sha256(encoded).hexdigest(), len(encoded))
    print(json.dumps(report['summary'], separators=(',', ':')))
