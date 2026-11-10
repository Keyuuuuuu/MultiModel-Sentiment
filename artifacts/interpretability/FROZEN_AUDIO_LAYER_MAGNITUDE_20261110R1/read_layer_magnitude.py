"""Summarize A000's saved token-wise squared layer responses for the frozen edits."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from math import fsum
from pathlib import Path
from statistics import median

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL_SHA = '5669c080a98260f46b10b23164a7d125e927796ae10863169ca6c3e6c7becc20'
CONDITIONS = ('target_zero', 'low_zero', 'random_zero')
LAYERS = {'projection': 'backbone.feature_projection.projection',
          'encoder0': 'backbone.encoder.layers.0'}
ARRAYS = {'module_00': '<f4', 'module_01': '<f4', 'audio_mask': '?', 'mask': '?'}
ROW_KEYS = ('case_id', 'sample_id', 'partition', 'target_class', 'status')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(record):
    path = (ROOT / record['path']).resolve(strict=True)
    relative = path.relative_to(ROOT).as_posix()
    size = path.stat().st_size
    require(relative == record['path'] and 0 < size <= 4 * 1024**2
            and record.get('bytes', size) == size, f'Unexpected file path/size: {relative}')
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    require(len(data) == size and digest == record['sha256'], f'Pin mismatch: {relative}')
    return data, dict(path=relative, bytes=size, sha256=digest)


def activation_arrays(condition, independent, token_count, valid_audio):
    npz = condition['npz']
    require(npz == independent['npz'] and condition['observation'] == independent['observation'],
            'Primary and independent condition pins differ')
    packed, _ = read(npz)
    with np.load(BytesIO(packed), allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ARRAYS}
    for key, dtype in ARRAYS.items():
        array, record = arrays[key], condition['tensor_records'][key]
        require(array.dtype == np.dtype(dtype) and list(array.shape) == record['shape']
                and record['sha256'] == sha256(array.tobytes()).hexdigest() and np.isfinite(array).all(),
                f'Archived tensor differs: {key}')
    mask, audio_mask = arrays['mask'], arrays['audio_mask']
    require(mask.ndim == audio_mask.ndim == 2 and mask.shape[0] == audio_mask.shape[0] == 1
            and int(mask.sum()) == token_count and int(audio_mask.sum()) == valid_audio,
            'Archived valid sample/token counts differ')
    for key in ('module_00', 'module_01'):
        require(arrays[key].shape == (*mask.shape, 1024), f'Activation shape differs: {key}')
    return arrays


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def layer_magnitude(name, base, edited, exposed, positions, changed_indices):
    changed = (base.view('<u4') != edited.view('<u4')).any(axis=-1)
    require(positions[changed].tolist() == changed_indices, f'Archived changed positions differ: {name}')
    delta = edited.astype(np.float64) - base.astype(np.float64)
    squared = np.sum(np.square(delta), axis=-1, dtype=np.float64)
    inside = float(np.sum(squared[exposed], dtype=np.float64))
    outside = float(np.sum(squared[~exposed], dtype=np.float64))
    total = inside + outside
    inside_count = int(exposed.sum())
    outside_count = int(exposed.size) - inside_count
    require(np.isfinite(squared).all() and np.isfinite(total), f'Nonfinite magnitude: {name}')
    return dict(name=name, token_squared_l2=squared.tolist(), energy_total=total, energy_inside=inside,
                energy_outside=outside, outside_energy_fraction=fraction(outside, total),
                inside_token_count=inside_count, outside_token_count=outside_count,
                mean_squared_l2_inside=fraction(inside, inside_count),
                mean_squared_l2_outside=fraction(outside, outside_count))


def read_case(spread, independent, baseline):
    source, other = spread['conditions'], independent['conditions']
    token_count, valid_audio = spread['token_count'], spread['valid_audio_samples']
    require(token_count == independent['token_count'] and valid_audio == independent['valid_audio_samples']
            and spread['case_manifest'] == independent['case_manifest'], 'Independent case binding differs')
    original = activation_arrays(source[baseline], other[baseline], token_count, valid_audio)
    valid = original['mask'][0]
    positions = np.flatnonzero(valid)
    conditions = {}
    for role in CONDITIONS:
        entry, verified = source[role], other[role]
        indices = entry['nominal_overlap_indices']
        require(indices == verified['nominal_overlap_indices'] == sorted(set(indices))
                and entry['nominal_overlap_count'] == verified['nominal_overlap_count'] == len(indices)
                and all(type(index) is int and 0 <= index < valid.size and valid[index] for index in indices),
                f'Independent overlap positions differ: {role}')
        exposed = np.isin(positions, indices)
        edited = activation_arrays(entry, verified, token_count, valid_audio)
        require(np.array_equal(edited['mask'], original['mask'])
                and np.array_equal(edited['audio_mask'], original['audio_mask']), f'Condition changed validity: {role}')
        layers = {}
        for key, (layer, name) in zip(('module_00', 'module_01'), LAYERS.items(), strict=True):
            changed = entry[f'{layer}_changed_indices']
            require(changed == verified[f'{layer}_changed_indices'], f'Independent changed positions differ: {role}/{layer}')
            layers[layer] = layer_magnitude(name, original[key][0, valid], edited[key][0, valid],
                                            exposed, positions, changed)
        conditions[role] = dict(npz=entry['npz'], nominal_overlap_indices=indices, layers=layers)
    return dict(token_count=token_count, valid_audio_samples=valid_audio,
                original_npz=source[baseline]['npz'], conditions=conditions)


def aggregate(values, cases):
    available = [value['outside_energy_fraction'] for value in values if value['outside_energy_fraction'] is not None]
    inside = fsum(value['energy_inside'] for value in values)
    outside = fsum(value['energy_outside'] for value in values)
    total = fsum(value['energy_total'] for value in values)
    return dict(cases=cases, edit_rows=len(values), available_case_outside_fractions=len(available),
                case_outside_fraction_median=median(available) if available else None,
                case_outside_fraction_min=min(available, default=None), case_outside_fraction_max=max(available, default=None),
                pooled_energy_inside=inside, pooled_energy_outside=outside, pooled_energy_total=total,
                pooled_outside_energy_fraction=fraction(outside, total))


def summarize(rows, membership):
    complete = [row['readback'] for row in rows if row['readback'] is not None]
    by_condition = {role: {layer: aggregate([row['conditions'][role]['layers'][layer] for row in complete], len(complete))
                           for layer in LAYERS} for role in CONDITIONS}
    overall = {layer: aggregate([row['conditions'][role]['layers'][layer]
                                for row in complete for role in CONDITIONS], len(complete)) for layer in LAYERS}
    return dict(total_rows=len(rows), train_total=membership['complete_train'] + membership['excluded_train'],
                train_complete=membership['complete_train'], train_excluded=membership['excluded_train'],
                val_withheld=membership['withheld_val'], edited_conditions=len(complete) * len(CONDITIONS),
                by_condition=by_condition, overall=overall)


def build():
    raw, protocol_pin = read(dict(path=(HERE / 'protocol_R1.json').relative_to(ROOT).as_posix(), sha256=PROTOCOL_SHA))
    protocol = json.loads(raw)
    baseline = protocol['baseline']
    require(baseline == 'original' and protocol['conditions'] == list(CONDITIONS) and protocol['layers'] == LAYERS,
            'Frozen activation rules differ')
    inputs, pins = {}, {}
    for key, record in protocol['inputs'].items():
        raw, pins[key] = read(record)
        inputs[key] = json.loads(raw)
    manifest = inputs['spread_manifest']['files']
    for key in ('spread', 'spread_independent'):
        record = pins[key]
        require(manifest[Path(record['path']).name] == {field: record[field] for field in ('bytes', 'sha256')},
                f'Spread manifest pin differs: {key}')
    spread, independent = inputs['spread'], inputs['spread_independent']
    require(independent['primary_report_sha256'] == pins['spread']['sha256']
            and independent['protocol_sha256'] == spread['protocol']['sha256']
            and independent['rows_reconciled'] is True
            and len(independent['rows']) == len(spread['rows']), 'Prior spread reconciliation differs')
    membership = protocol['expected_membership']
    counts = Counter((row['partition'], row['status']) for row in spread['rows'])
    require(counts == {('train', 'complete'): membership['complete_train'],
                       ('train', 'excluded_quality_gate'): membership['excluded_train'],
                       ('val', 'withheld'): membership['withheld_val']}, 'Frozen membership differs')
    archives = membership['complete_train'] * (1 + len(CONDITIONS))
    require(archives == protocol['max_condition_archives'], 'Archive read bound differs')
    rows = []
    for source, verified in zip(spread['rows'], independent['rows'], strict=True):
        row = {key: source[key] for key in (*ROW_KEYS, 'reason', 'link')}
        require(all(source[key] == verified[key] for key in ROW_KEYS), 'Independent row identity differs')
        row['readback'] = None
        if row['status'] == 'complete':
            try:
                row['readback'] = read_case(source['readback'], verified['readback'], baseline)
            except (KeyError, OSError, ValueError) as error:
                raise ValueError(f"{row['case_id']}: {error}") from error
        else:
            require(source['readback'] is verified['readback'] is None, 'Incomplete source has readback')
            row['reason_zh'] = source['reason_zh']
        rows.append(row)
    return dict(schema_version=1, work_package=protocol['work_package'], protocol=protocol_pin, inputs=pins,
                parent=spread['parent'], rows=rows, summary=summarize(rows, membership),
                summary_scope=protocol['scope'], condition_archives_read=archives,
                model_calls=0, checkpoint_reads=0, validation_tensor_reads=0)


if __name__ == '__main__':
    output = HERE / 'layer_magnitude_R1.json'
    require(not output.exists(), 'Sealed result already exists')
    report = build()
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8') + b'\n'
    with output.open('xb') as target:
        target.write(encoded)
    print(sha256(encoded).hexdigest(), len(encoded))
    print(json.dumps(report['summary'], separators=(',', ':')))
