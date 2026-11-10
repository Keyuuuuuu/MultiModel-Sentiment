"""Independently read back magnitudes with Python float64 and math.fsum."""

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import median
import struct

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL_SHA = '5669c080a98260f46b10b23164a7d125e927796ae10863169ca6c3e6c7becc20'
PRIMARY_SHA = '8a78d5b7a35efb43829eed4f70704618a8d6c72a93c3fb63c76af48d947566a8'
CHANNELS = struct.Struct('<1024f')
KEYS = {'projection': 'module_00', 'encoder0': 'module_01'}
ORDER = ('target_zero', 'low_zero', 'random_zero')
IDENTITY = ('case_id', 'sample_id', 'partition', 'target_class', 'status')
RELATIVE = 2e-12
ABSOLUTE = 1e-14


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_pin(pin):
    path = (ROOT / pin['path']).resolve(strict=True)
    require(path.is_relative_to(ROOT) and path.relative_to(ROOT).as_posix() == pin['path'],
            f'Noncanonical source path: {pin["path"]}')
    raw = path.read_bytes()
    require(sha(raw) == pin['sha256'] and len(raw) == pin.get('bytes', len(raw)), f'Source pin differs: {path}')
    return raw


def sources():
    protocol_raw = (HERE / 'protocol_R1.json').read_bytes()
    require(sha(protocol_raw) == PROTOCOL_SHA, 'Frozen magnitude protocol differs')
    protocol = json.loads(protocol_raw)
    require(protocol['conditions'] == list(ORDER) and protocol['baseline'] == 'original'
            and set(protocol['layers']) == set(KEYS)
            and protocol['independent_tolerance'] == {'relative': RELATIVE, 'absolute': ABSOLUTE}
            and protocol['model_calls'] == protocol['validation_tensor_reads'] == 0,
            'Magnitude scope, layers or tolerance differs')
    pins = protocol['inputs']
    manifest = json.loads(read_pin(pins['spread_manifest']))
    raw = {role: read_pin(pins[role]) for role in ('spread', 'spread_independent')}
    for role, file in (('spread', 'layer_spread_R1.json'), ('spread_independent', 'independent_R1.json')):
        require(manifest['files'][file] == {'sha256': sha(raw[role]), 'bytes': len(raw[role])},
                f'Upstream layer-spread manifest differs: {role}')
    spread, readback = (json.loads(raw[role]) for role in ('spread', 'spread_independent'))
    require(readback['rows_reconciled'] is True and readback['primary_report_sha256'] == pins['spread']['sha256']
            and spread['model_calls'] == spread['validation_tensor_reads'] == 0,
            'Prior layer-spread readback is not reconciled')
    require(len(spread['rows']) == len(readback['rows']) == 32
            and len({row['case_id'] for row in spread['rows']}) == 32, 'Frozen case identities differ')
    counts = Counter((row['partition'], row['status']) for row in spread['rows'])
    expected = protocol['expected_membership']
    require(counts == {('train', 'complete'): expected['complete_train'],
                       ('train', 'excluded_quality_gate'): expected['excluded_train'],
                       ('val', 'withheld'): expected['withheld_val']}, 'Frozen eligibility differs')
    return protocol, spread['rows'], readback['rows']


def activations(record, prior_independent, tokens, layers):
    pin = record['npz']
    require(pin == prior_independent['npz'] and 0 < pin['bytes'] <= 3 * 1024**2,
            'Condition archive pin disagrees with independent spread readback')
    result = {}
    with np.load(BytesIO(read_pin(pin)), allow_pickle=False) as data:
        for layer, key in KEYS.items():
            values = data[key]
            require(values.dtype == np.dtype('<f4') and values.shape == (1, tokens, 1024),
                    f'Valid-token tensor shape or dtype differs: {layer}')
            raw = values.tobytes(order='C')
            trace = record['tensor_records'][key]
            require(trace['array_key'] == key and trace['shape'] == list(values.shape)
                    and trace['dtype'] == 'torch.float32' and trace['sha256'] == sha(raw),
                    f'Prior layer-spread activation pin differs: {layers[layer]}')
            result[layer] = raw
    return result


def token_energies(original, current):
    energies = []
    for before, after in zip(CHANNELS.iter_unpack(original), CHANNELS.iter_unpack(current), strict=True):
        diffs = (right - left for left, right in zip(before, after, strict=True))
        energy = math.fsum(delta * delta for delta in diffs)
        require(math.isfinite(energy) and energy >= 0, 'Nonfinite saved activation difference')
        energies.append(energy)
    return energies


def layer_magnitudes(name, original, current, overlap, expected_changed):
    values = token_energies(original, current)
    # This byte test preserves signed-zero changes that disappear in squared L2.
    before, after = memoryview(original), memoryview(current)
    size = CHANNELS.size
    changed = [i for i in range(len(values)) if before[i * size:(i + 1) * size] != after[i * size:(i + 1) * size]]
    require(changed == expected_changed, 'Magnitude source bytes differ from the independently verified spread')
    inside = frozenset(overlap)
    energy_inside = math.fsum(value for i, value in enumerate(values) if i in inside)
    energy_outside = math.fsum(value for i, value in enumerate(values) if i not in inside)
    total = math.fsum((energy_inside, energy_outside))
    count_outside = len(values) - len(inside)
    return dict(name=name, token_squared_l2=values, energy_total=total, energy_inside=energy_inside,
                energy_outside=energy_outside, outside_energy_fraction=energy_outside / total if total else None,
                inside_token_count=len(inside), outside_token_count=count_outside,
                mean_squared_l2_inside=energy_inside / len(inside) if inside else None,
                mean_squared_l2_outside=energy_outside / count_outside if count_outside else None)


def compare_float(expected, actual, context, errors):
    if expected is None:
        require(actual is None, f'Null quantity differs: {context}')
        return
    require(type(actual) in (int, float) and math.isfinite(actual), f'Invalid numeric result: {context}')
    distance = abs(expected - actual)
    scale = max(abs(expected), abs(actual))
    require(distance <= ABSOLUTE + RELATIVE * scale, f'Numeric reduction differs: {context}')
    errors['checks'] += 1
    errors['max_absolute_error'] = max(errors['max_absolute_error'], distance)
    if scale:
        errors['max_relative_error'] = max(errors['max_relative_error'], distance / scale)


def compare_layer(independent, primary, context, errors):
    for key in ('name', 'inside_token_count', 'outside_token_count'):
        require(primary[key] == independent[key], f'Different layer label or token denominator: {context} {key}')
    require(len(primary['token_squared_l2']) == len(independent['token_squared_l2']), f'Token count differs: {context}')
    for index, (expected, recorded) in enumerate(zip(independent['token_squared_l2'], primary['token_squared_l2'], strict=True)):
        compare_float(expected, recorded, f'{context} token {index}', errors['tokens'])
    for key in ('energy_total', 'energy_inside', 'energy_outside', 'outside_energy_fraction',
                'mean_squared_l2_inside', 'mean_squared_l2_outside'):
        compare_float(independent[key], primary[key], f'{context} {key}', errors['reductions'])


def read_case(source, prior, primary, protocol, errors):
    previous = source['readback']
    old = prior['readback']
    stated = primary['readback']
    if source['status'] != 'complete':
        require(previous is None and old is None and stated is None, 'Excluded or withheld case has tensor readback')
        return None
    require(source['partition'] == 'train' and all(row is not None for row in (previous, old, stated)),
            'Only complete training case layers may be read')
    tokens = previous['token_count']
    for key in ('token_count', 'valid_audio_samples'):
        require(previous[key] == old[key] == stated[key], f'Case denominator differs: {source["case_id"]}')
    baseline = previous['conditions']['original']
    require(stated['original_npz'] == baseline['npz'], 'Primary baseline pin differs')
    layers = protocol['layers']
    original = activations(baseline, old['conditions']['original'], tokens, layers)
    require(set(stated['conditions']) == set(ORDER), 'Primary edited-condition set differs')
    conditions = {}
    for condition in ORDER:
        record = previous['conditions'][condition]
        prior_check = old['conditions'][condition]
        observed = stated['conditions'][condition]
        overlap = record['nominal_overlap_indices']
        require(observed['npz'] == record['npz'] and overlap == prior_check['nominal_overlap_indices']
                == observed['nominal_overlap_indices'] and overlap == sorted(set(overlap))
                and all(type(i) is int and 0 <= i < tokens for i in overlap), 'Nominal source partition differs')
        current = activations(record, prior_check, tokens, layers)
        values = {}
        for layer, name in layers.items():
            changed = prior_check[f'{layer}_changed_indices']
            independent = layer_magnitudes(name, original[layer], current[layer], overlap, changed)
            compare_layer(independent, observed['layers'][layer], f'{source["case_id"]} {condition} {layer}', errors)
            values[layer] = {key: value for key, value in independent.items() if key != 'token_squared_l2'}
        conditions[condition] = dict(npz=record['npz'], nominal_overlap_indices=overlap, layers=values)
    return dict(token_count=tokens, valid_audio_samples=previous['valid_audio_samples'],
                original_npz=baseline['npz'], conditions=conditions)


def aggregate(layer_rows, case_count):
    fractions = [row['outside_energy_fraction'] for row in layer_rows if row['outside_energy_fraction'] is not None]
    inside = math.fsum(row['energy_inside'] for row in layer_rows)
    outside = math.fsum(row['energy_outside'] for row in layer_rows)
    total = math.fsum((inside, outside))
    inside_count = sum(row['inside_token_count'] for row in layer_rows)
    outside_count = sum(row['outside_token_count'] for row in layer_rows)
    stronger_outside = sum(row['mean_squared_l2_outside'] > row['mean_squared_l2_inside']
                           for row in layer_rows if row['mean_squared_l2_inside'] is not None
                           and row['mean_squared_l2_outside'] is not None)
    return dict(cases=case_count, edit_rows=len(layer_rows), available_case_outside_fractions=len(fractions),
                case_outside_fraction_median=median(fractions) if fractions else None,
                case_outside_fraction_min=min(fractions, default=None), case_outside_fraction_max=max(fractions, default=None),
                pooled_energy_inside=inside, pooled_energy_outside=outside, pooled_energy_total=total,
                pooled_outside_energy_fraction=outside / total if total else None,
                pooled_inside_token_count=inside_count, pooled_outside_token_count=outside_count,
                pooled_mean_squared_l2_inside=inside / inside_count if inside_count else None,
                pooled_mean_squared_l2_outside=outside / outside_count if outside_count else None,
                outside_energy_fraction_gt_half=sum(value > 0.5 for value in fractions),
                outside_mean_squared_l2_gt_inside_count=stronger_outside)


def compare_aggregate(independent, primary, context, errors):
    for key in ('cases', 'edit_rows', 'available_case_outside_fractions'):
        require(primary[key] == independent[key], f'Primary aggregate count differs: {context} {key}')
    for key in ('case_outside_fraction_median', 'case_outside_fraction_min', 'case_outside_fraction_max',
                'pooled_energy_inside', 'pooled_energy_outside', 'pooled_energy_total', 'pooled_outside_energy_fraction'):
        compare_float(independent[key], primary[key], f'{context} {key}', errors)


def summarize(rows, primary, errors):
    complete = [row['readback'] for row in rows if row['readback'] is not None]
    count = len(complete)
    withheld = sum(row['status'] == 'withheld' for row in rows)
    excluded = sum(row['status'] == 'excluded_quality_gate' for row in rows)
    totals = dict(total_rows=len(rows), train_total=count + excluded, train_complete=count, train_excluded=excluded,
                  val_withheld=withheld, edited_conditions=count * len(ORDER))
    require(all(primary[key] == value for key, value in totals.items()), 'Primary summary membership differs')
    by_condition = {}
    for condition in ORDER:
        by_condition[condition] = {}
        for layer in KEYS:
            values = [case['conditions'][condition]['layers'][layer] for case in complete]
            item = aggregate(values, count)
            compare_aggregate(item, primary['by_condition'][condition][layer], f'{condition} {layer}', errors)
            by_condition[condition][layer] = item
    overall = {}
    for layer in KEYS:
        values = [case['conditions'][condition]['layers'][layer] for case in complete for condition in ORDER]
        item = aggregate(values, count)
        compare_aggregate(item, primary['overall'][layer], f'overall {layer}', errors)
        overall[layer] = item
    return dict(totals, overall=overall, by_condition=by_condition)


def build():
    protocol, spread, previous = sources()
    primary_raw = (HERE / 'layer_magnitude_R1.json').read_bytes()
    require(sha(primary_raw) == PRIMARY_SHA, 'Sealed primary magnitude report differs')
    primary = json.loads(primary_raw)
    require(primary['protocol']['sha256'] == PROTOCOL_SHA and primary['work_package'] == protocol['work_package']
            and primary['model_calls'] == primary['validation_tensor_reads'] == primary['checkpoint_reads'] == 0
            and len(primary['rows']) == len(spread) and all(primary['inputs'][key]['sha256'] == pin['sha256']
                                                           for key, pin in protocol['inputs'].items()),
            'Primary magnitude protocol, provenance or readback scope differs')
    errors = {key: dict(checks=0, max_absolute_error=0., max_relative_error=0.)
              for key in ('tokens', 'reductions', 'aggregates')}
    rows = []
    for source, prior, observed in zip(spread, previous, primary['rows'], strict=True):
        require(all(source[key] == prior[key] == observed[key] for key in IDENTITY), 'Frozen row identity differs')
        readback = read_case(source, prior, observed, protocol, errors)
        rows.append(dict({key: source[key] for key in IDENTITY}, readback=readback))
    summary = summarize(rows, primary['summary'], errors['aggregates'])
    archives = summary['train_complete'] + summary['edited_conditions']
    require(archives == primary['condition_archives_read'] == protocol['max_condition_archives'] == 68,
            'Magnitude tensor read bound differs')
    expected_tokens = 2 * len(ORDER) * sum(row['readback']['token_count'] for row in rows if row['readback'] is not None)
    require(errors['tokens']['checks'] == expected_tokens, 'Missing per-token comparisons')
    return dict(schema_version=1, work_package=protocol['work_package'], protocol_sha256=PROTOCOL_SHA,
                primary_report_sha256=sha(primary_raw), rows_reconciled=True, rows_reconciled_count=len(rows),
                condition_archives_read=archives, model_calls=0, validation_tensor_reads=0, checkpoint_reads=0,
                original_source_audio_reads=0, normalized_input_tensor_reads=0, rows=rows,
                summary=summary, errors=errors, tolerance=protocol['independent_tolerance'],
                calculation='FP32 channel bytes via struct, binary64 subtraction/square, math.fsum per token and region.',
                scope='Descriptive activation magnitudes for fixed completed train cases only; no attribution inference.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Reproduce the sealed audit without writing')
    args = parser.parse_args()
    result = build()
    raw = (json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    path = HERE / 'independent_R1.json'
    if args.check:
        require(path.read_bytes() == raw, 'Independent magnitude readback differs')
    else:
        with path.open('xb') as out:
            out.write(raw)
    print(json.dumps({'summary': result['summary']['overall'], 'errors': result['errors']}, sort_keys=True))


if __name__ == '__main__':
    main()
