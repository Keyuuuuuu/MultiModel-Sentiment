"""Independently verify the frozen training-cohort audio layer readback."""

import argparse
from bisect import bisect_left
from collections import Counter
from fractions import Fraction
import hashlib
from io import BytesIO
from itertools import groupby
import json
from pathlib import Path
import re
import struct

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL_SHA = '6432a4086aeefff6fa65f27405d63cec70d0ef10f4c392a7a5f49bfcd894c834'
PRIMARY_SHA = '34041d80587eb15cabecccdf81f6d9c06a6d49352420751ca282024e133c4846'
NUMERIC_PATH = 'artifacts/interpretability/FROZEN_AUDIO_NUMERIC_AUDIT_20261109R1/numeric_R1.json'
NUMERIC_SHA = 'b7eaf0aaa1a1b3b642c032a094fa0debf96462b73e057da93cec944a7b9fcbe6'
ORDER = ('original', 'identity', 'target_zero', 'low_zero', 'random_zero')
IDENTITY = ('case_id', 'sample_id', 'partition', 'target_class')
HOOKS = (('module_00', 'backbone.feature_projection.projection', []),
         ('module_01', 'backbone.encoder.layers.0', [0]), ('module_02', 'classifier', []))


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


def manifest_pin(directory, manifest, member):
    return dict(manifest['files'][member], path=(directory / member).relative_to(ROOT).as_posix())


def members(directory, manifest, member):
    return read_pin(manifest_pin(directory, manifest, member))


def shape_bytes(tensor, dtype, shape):
    require(tensor.dtype == np.dtype(dtype) and tensor.shape == shape, f'Expected {dtype} {shape}')
    return tensor.tobytes(order='C')


def frontend(config):
    require(config['model_type'] == 'wavlm' and config['feat_extract_norm'] == 'layer'
            and config['add_adapter'] is False and config['hidden_size'] == 1024,
            'Expected the sealed layer-normalized WavLM without adapters')
    field = hop = 1
    for kernel, stride in zip(config['conv_kernel'], config['conv_stride'], strict=True):
        field += (kernel - 1) * hop
        hop *= stride
    require((field, hop) == (400, 320), 'Unexpected WavLM convolution geometry')
    return field, hop


def prefix_count(mask):
    valid = mask.count(b'\x01')
    require(valid > 0 and mask == b'\x01' * valid + b'\x00' * (len(mask) - valid),
            'Mask must be a nonempty contiguous valid prefix')
    return valid


def run_ranges(indices):
    runs = []
    for _, group in groupby(enumerate(indices), key=lambda pair: pair[1] - pair[0]):
        sequence = [value for _, value in group]
        runs.append([sequence[0], sequence[-1] + 1])
    return runs


def changed_rows(original, current, row_bytes, valid):
    before, after = memoryview(original), memoryview(current)
    return [i for i in range(valid) if before[i * row_bytes:(i + 1) * row_bytes]
            != after[i * row_bytes:(i + 1) * row_bytes]]


def read_condition(directory, case_manifest, controls_manifest, record, payload, field, hop, rate, valid_queue):
    index = record['index']
    observation = f'controls/observation_{index + 1:02d}.json'
    file = f'controls/condition_{index + 1:02d}_{record["condition"]}.npz'
    require(file == 'controls/' + record['npz_file'], 'Condition archive name differs')
    for member in (file, observation):
        require(case_manifest['files'][member] == controls_manifest['files'][member.split('/', 1)[1]],
                f'Nested controls manifest differs for {member}')
    npz_pin = manifest_pin(directory, case_manifest, file)
    observation_pin = manifest_pin(directory, case_manifest, observation)
    require(json.loads(read_pin(observation_pin)) == record, 'Condition observation differs from controls report')
    require(npz_pin['sha256'] == record['npz_sha256'] == payload['source_npz_sha256']
            and payload['source_npz'] == record['npz_file'] and npz_pin['bytes'] <= 3 * 1024**2,
            'Condition archive binding differs')
    with np.load(BytesIO(read_pin(npz_pin)), allow_pickle=False) as archive:
        waveform = archive['audio']
        require(waveform.ndim == 2 and waveform.shape[0] == 1 and field <= waveform.shape[1] <= 48000,
                'Unexpected waveform dimensions')
        samples = waveform.shape[1]
        tokens = (samples - field) // hop + 1
        values = dict(audio=shape_bytes(waveform, '<f4', (1, samples)),
                      audio_mask=shape_bytes(archive['audio_mask'], '?', (1, samples)),
                      mask=shape_bytes(archive['mask'], '?', (1, tokens)),
                      anchor_times=shape_bytes(archive['anchor_times'], '<f4', (tokens,)))
        audio_valid, feature_valid = prefix_count(values['audio_mask']), prefix_count(values['mask'])
        require(audio_valid == valid_queue and feature_valid == (audio_valid - field) // hop + 1,
                'Saved validity differs from source count or convolution')
        expected_anchors = b''.join(struct.pack('<f', float(Fraction(2 * hop * i + field - 1, 2 * rate)))
                                    for i in range(tokens))
        require(values['anchor_times'] == expected_anchors, 'Saved anchor words differ from convolution centers')
        require(archive['sequence'].shape == (1, tokens, 1024), 'Saved output sequence axis differs')
        for (key, name, selector), hook, replay in zip(HOOKS, record['module_records'], payload['modules'], strict=True):
            dims = (1, 4) if key == 'module_02' else (1, tokens, 1024)
            tensor = archive[key]
            require(np.isfinite(tensor).all(), f'Nonfinite hook output: {name}')
            raw = shape_bytes(tensor, '<f4', dims)
            require(hook['array_key'] == key and hook['selector'] == selector and hook['name'] == replay['name'] == name
                    and hook['shape'] == replay['shape'] == list(dims) and hook['time_axis'] is None
                    and sha(raw) == hook['sha256'] == replay['sha256'], f'Hook or replay pin differs: {name}')
            values[key] = raw
        require(values['module_02'] == shape_bytes(archive['logits'], '<f4', (1, 4)), 'Classifier output differs from logits')
        require(all(sha(raw) == record['tensor_records'][key]['sha256'] for key, raw in values.items())
                and sha(values['audio']) == payload['input_tensor_sha256'], 'Saved tensor hashes differ')
    return values, audio_valid, feature_valid, npz_pin, observation_pin


def calculate(record, current, original, audio_valid, tokens, field, hop):
    require(all(current[key] == original[key] for key in ('audio_mask', 'mask', 'anchor_times')),
            'Condition changed validity masks or anchor words')
    changed_samples = [i for i, (a, b) in enumerate(zip(struct.iter_unpack('<I', original['audio']),
                                                       struct.iter_unpack('<I', current['audio']), strict=True)) if a != b]
    window = record['selected_window']
    assigned = None if window is None else [window['start_sample'], window['end_sample_exclusive']]
    if assigned is None:
        require(not changed_samples and current == original, 'Original/identity must have identical stored tensors')
    else:
        left, right = assigned
        require(0 <= left < right <= audio_valid and right - left == record['assigned_support_samples']
                and all(left <= i < right for i in changed_samples)
                and not any(current['audio'][4 * left:4 * right]), 'Zero intervention input or window differs')
    require(len(changed_samples) == record['changed_samples_by_original_bits'], 'Changed input word count differs')

    overlap = []
    for token in range(tokens):
        start = token * hop
        k = bisect_left(changed_samples, start)
        if k < len(changed_samples) and changed_samples[k] < start + field:
            overlap.append(token)
    projection = changed_rows(original['module_00'], current['module_00'], 4096, tokens)
    encoder = changed_rows(original['module_01'], current['module_01'], 4096, tokens)
    exposed = set(overlap)
    projection_set = set(projection)
    encoder_set = set(encoder)
    return dict(assigned_sample_window=assigned, changed_input_count=len(changed_samples),
                changed_input_sample_runs=run_ranges(changed_samples), nominal_overlap_indices=overlap,
                nominal_overlap_count=len(overlap), projection_changed_indices=projection,
                projection_changed_count=len(projection), encoder0_changed_indices=encoder,
                encoder0_changed_count=len(encoder),
                projection_changed_outside_nominal_indices=sorted(projection_set - exposed),
                encoder0_changed_outside_nominal_indices=sorted(encoder_set - exposed),
                projection_unchanged_inside_overlap_indices=sorted(exposed - projection_set),
                encoder0_unchanged_inside_overlap_indices=sorted(exposed - encoder_set),
                projection_nominal_exact=projection == overlap, encoder0_all_tokens_changed=len(encoder) == tokens)


def cohort():
    raw = (HERE / 'protocol_R1.json').read_bytes()
    require(sha(raw) == PROTOCOL_SHA, 'Frozen layer-spread protocol differs')
    protocol = json.loads(raw)
    sources = protocol['inputs']
    comparison_raw = read_pin(sources['comparison'])
    comparison = json.loads(comparison_raw)
    comparison_manifest = json.loads(read_pin(sources['comparison_manifest']))
    require(comparison_manifest['files']['comparison_R1.json'] ==
            {'sha256': sha(comparison_raw), 'bytes': len(comparison_raw)}, 'Frozen comparison manifest differs')
    numeric = json.loads(read_pin(dict(path=NUMERIC_PATH, sha256=NUMERIC_SHA)))
    queue = json.loads(read_pin(sources['queue']))['cases']
    replay_manifest = json.loads(read_pin(sources['replay_manifest']))
    replay_dir = (ROOT / sources['replay_manifest']['path']).parent
    catalogue = json.loads(members(replay_dir, replay_manifest, 'browser_R1/catalogue.json'))['rows']
    by_id = {row['case_id']: row for row in queue}
    require(len(queue) == len(by_id) == len(comparison['rows']) == len(numeric['rows']) == len(catalogue) == 32
            and len({row['case_id'] for row in comparison['rows']}) == 32, 'Frozen 32-case membership differs')
    observed = Counter((row['partition'], row['status']) for row in comparison['rows'])
    locked = protocol['expected_membership']
    require(observed == {('train', 'complete'): locked['complete_train'],
                         ('train', 'excluded_quality_gate'): locked['excluded_train'],
                         ('val', 'withheld'): locked['withheld_val']}, 'Frozen training/validation counts differ')
    require(list(ORDER) == protocol['conditions'] and [name for _, name, _ in HOOKS[:2]] == protocol['modules']
            and protocol['model_calls'] == protocol['validation_tensor_reads'] == 0,
            'Protocol condition or execution scope differs')
    field, hop = frontend(json.loads(read_pin(sources['backbone_config'])))
    return protocol, comparison['rows'], numeric['rows'], by_id, replay_dir, replay_manifest, catalogue, field, hop


def audit_case(row, numeric, queue, replay_dir, replay_manifest, catalogue, protocol, field, hop):
    proof = numeric['proof']
    source = proof['case_manifest']
    directory = (ROOT / source['path']).parent
    source_raw = read_pin(source)
    case_pin = dict(source, bytes=len(source_raw))
    case_manifest = json.loads(source_raw)
    require(sha(source_raw) == row['proof']['case_manifest_sha256'] == catalogue['view']['case_manifest_sha256'],
            'Frozen comparison does not pin actual case')
    verdict_pin = proof['reader_verdict']
    verdict = json.loads(read_pin(verdict_pin))
    require(verdict['status'] == 'passed' and verdict['controls_executed'] is True
            and verdict.get('case_manifest_sha256', verdict.get('manifest_sha256')) == case_pin['sha256']
            and verdict_pin['sha256'] == row['proof']['reader_verdict_sha256'] == catalogue['view']['reader_verdict_sha256'],
            'Prior actual case reader verdict differs')
    report_name = 'phase_b_report.json' if 'phase_b_report.json' in case_manifest['files'] else 'case_report.json'
    outer = json.loads(members(directory, case_manifest, report_name))
    parent = outer['parent_binding']
    expected = protocol['expected_parent']
    rate = expected['sample_rate']
    require(outer['actual_trained_parent_bound'] is True and outer['controls_executed'] is True
            and outer['sample_id'] == row['sample_id'] and outer['partition'] == row['partition'] == 'train'
            and outer.get('fixed_target_class', outer.get('target_class')) == row['target_class']
            and outer.get('fixed_target_index', outer.get('target_index')) == queue['fixed_target_index']
            and parent['run_id'] == expected['run_id'] and parent['checkpoint_sha256'] == expected['checkpoint_sha256']
            and parent['synthetic'] is False and queue['sample_rate'] == rate,
            'Frozen train actual A000 parent, input or class differs')
    control_pin = manifest_pin(directory, case_manifest, 'controls/manifest.json')
    controls = json.loads(read_pin(control_pin))
    require(outer['controls_manifest_sha256'] == control_pin['sha256'], 'Actual controls manifest differs')
    require(case_manifest['files']['controls/report.json'] == controls['files']['report.json'], 'Control report pin differs')
    report = json.loads(members(directory, case_manifest, 'controls/report.json'))
    require(report['case_id'] == row['case_id'] and report['sample_id'] == row['sample_id']
            and report['fixed_target_class'] == row['target_class'] and report['fixed_target_index'] == queue['fixed_target_index']
            and report['status'] == 'complete' and report['identity_all_saved_tensors_exact'] is True
            and report['renormalization_performed'] is False, 'Five-control report identity differs')

    replay_pin = manifest_pin(replay_dir, replay_manifest, 'browser_R1/' + catalogue['view']['bundled_page'])
    replay = read_pin(replay_pin)
    raw_payload = re.search(br'<script id="cc-payload" type="application/json">([^<]+)</script>', replay)[1]
    payload = json.loads(raw_payload)
    require(payload['case_id'] == row['case_id'] and payload['sample_id'] == row['sample_id']
            and payload['fixed_target_class'] == row['target_class'] and payload['fixed_target_index'] == queue['fixed_target_index']
            and payload['phase_b_manifest_sha256'] == case_pin['sha256'] and payload['path_order'] == list(ORDER)
            and payload['actual_trained_parent_bound'] is True
            and payload['provenance']['controls_manifest_sha256'] == control_pin['sha256']
            and payload['provenance']['checkpoint_sha256'] == expected['checkpoint_sha256'], 'Replay payload differs')
    require(len(report['conditions']) == len(payload['paths']) == len(ORDER), 'Expected five condition archives')
    condition_rows = {}
    original = None
    for index, (condition, record, display) in enumerate(zip(ORDER, report['conditions'], payload['paths'], strict=True)):
        require(index == record['index'] and condition == record['condition'] == display['condition'],
                'Frozen five-condition order differs')
        tensors, samples, tokens, npz, observation = read_condition(directory, case_manifest, controls, record, display,
                                                                   field, hop, rate, queue['valid_samples'])
        if original is None:
            original = tensors
            require(sha(original['audio']) == queue['normalized_model_input_sha256'], 'Frozen normalized input differs')
        if condition == 'identity':
            require(npz['sha256'] == condition_rows['original']['npz']['sha256'], 'Original and identity archives differ')
        condition_rows[condition] = dict(npz=npz, observation=observation,
                                         **calculate(record, tensors, original, samples, tokens, field, hop))
    return dict(token_count=tokens, valid_audio_samples=samples, case_manifest=case_pin,
                controls_manifest=control_pin, replay_page=replay_pin, replay_payload_sha256=sha(raw_payload),
                conditions=condition_rows)


def compute():
    protocol, comparison, numeric, queue, replay_dir, replay_manifest, catalogue, field, hop = cohort()
    rows = []
    for row, assessment, displayed in zip(comparison, numeric, catalogue, strict=True):
        locked = queue[row['case_id']]
        catalogue_status = 'not_executed' if row['status'] == 'withheld' else row['status']
        require(all(row[key] == assessment[key] == displayed[key] for key in IDENTITY)
                and row['status'] == assessment['status'] and displayed['status'] == catalogue_status
                and all(row[key] == locked[key] for key in ('case_id', 'sample_id', 'partition'))
                and row['target_class'] == locked['fixed_target_class'], 'Cohort row identity differs')
        readback = None
        if row['status'] == 'complete':
            readback = audit_case(row, assessment, locked, replay_dir, replay_manifest, displayed, protocol, field, hop)
        rows.append(dict({key: row[key] for key in (*IDENTITY, 'status')}, readback=readback))
    return protocol, rows


def reconcile(rows, primary):
    require(len(rows) == len(primary['rows']) == 32, 'Primary case denominator differs')
    for expected, recorded in zip(rows, primary['rows'], strict=True):
        require(all(recorded[key] == expected[key] for key in (*IDENTITY, 'status')), 'Primary case identity differs')
        independent, observed = expected['readback'], recorded['readback']
        if independent is None:
            require(observed is None, 'Excluded or withheld case has primary layer output')
            continue
        for key in independent.keys() - {'conditions'}:
            require(observed[key] == independent[key], f'Primary readback {key} differs for {expected["case_id"]}')
        require(set(observed['conditions']) == set(ORDER), 'Primary condition set differs')
        for condition, independent_result in independent['conditions'].items():
            for key, value in independent_result.items():
                require(observed['conditions'][condition][key] == value,
                        f'Primary {expected["case_id"]} {condition} {key} differs')


def summarize(rows):
    complete = [row['readback'] for row in rows if row['readback'] is not None]
    interventions = [case['conditions'][condition] for case in complete for condition in ORDER[2:]]
    return dict(case_rows=len(rows), complete_train=len(complete),
                excluded_train=sum(row['status'] == 'excluded_quality_gate' for row in rows),
                withheld_val=sum(row['status'] == 'withheld' for row in rows),
                condition_archives=sum(len(case['conditions']) for case in complete), interventions=len(interventions),
                projection_exact_interventions=sum(row['projection_nominal_exact'] for row in interventions),
                projection_outside_overlap_tokens=sum(len(row['projection_changed_outside_nominal_indices']) for row in interventions),
                projection_inside_overlap_unchanged_tokens=sum(len(row['projection_unchanged_inside_overlap_indices']) for row in interventions),
                encoder_all_tokens_changed_interventions=sum(row['encoder0_all_tokens_changed'] for row in interventions),
                encoder_changed_outside_overlap_tokens=sum(len(row['encoder0_changed_outside_nominal_indices']) for row in interventions),
                encoder_inside_overlap_unchanged_tokens=sum(len(row['encoder0_unchanged_inside_overlap_indices']) for row in interventions),
                valid_token_counts=sorted(Counter(case['token_count'] for case in complete).items()))


def verify_primary_summary(rows, primary, summary):
    complete = [row['readback'] for row in rows if row['readback'] is not None]
    counts = primary['summary']
    expected_totals = dict(total_rows=summary['case_rows'], train_complete=summary['complete_train'],
                           train_total=summary['complete_train'] + summary['excluded_train'],
                           train_excluded=summary['excluded_train'], val_withheld=summary['withheld_val'],
                           edited_conditions=summary['interventions'],
                           projection_nominal_exact_edited_conditions=summary['projection_exact_interventions'],
                           encoder0_all_tokens_changed_edited_conditions=summary['encoder_all_tokens_changed_interventions'])
    require(all(counts[key] == value for key, value in expected_totals.items()), 'Primary aggregate counts differ')
    for condition in ORDER:
        case_rows = [case['conditions'][condition] for case in complete]
        expected = dict(cases=len(case_rows), token_count=sum(case['token_count'] for case in complete),
                        projection_nominal_exact_cases=sum(row['projection_nominal_exact'] for row in case_rows),
                        encoder0_all_tokens_changed_cases=sum(row['encoder0_all_tokens_changed'] for row in case_rows),
                        projection_changed_outside_nominal_count=sum(len(row['projection_changed_outside_nominal_indices'])
                                                                     for row in case_rows),
                        encoder0_changed_outside_nominal_count=sum(len(row['encoder0_changed_outside_nominal_indices'])
                                                                   for row in case_rows))
        for key in ('nominal_overlap_count', 'projection_changed_count', 'encoder0_changed_count'):
            expected[key] = sum(row[key] for row in case_rows)
        require(counts['by_condition'][condition] == expected, f'Primary aggregate {condition} differs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    protocol, rows = compute()
    primary_raw = (HERE / 'layer_spread_R1.json').read_bytes()
    require(sha(primary_raw) == PRIMARY_SHA, 'Sealed primary layer-spread report differs')
    primary = json.loads(primary_raw)
    require(primary['protocol']['sha256'] == PROTOCOL_SHA
            and primary['condition_archives_read'] == protocol['max_condition_archives']
            and primary['model_calls'] == primary['checkpoint_reads'] == primary['validation_tensor_reads'] == 0,
            'Primary registration, archive count or readback scope differs')
    reconcile(rows, primary)
    summary = summarize(rows)
    verify_primary_summary(rows, primary, summary)
    require(summary['condition_archives'] == protocol['max_condition_archives'] == 85
            and summary['interventions'] == 51, 'Independent scope changed')
    result = dict(schema_version=1, work_package=protocol['work_package'], protocol_sha256=PROTOCOL_SHA,
                  primary_report_sha256=sha(primary_raw), numeric_receipt_sha256=NUMERIC_SHA,
                  rows_reconciled=True, summary=summary, rows=rows, model_calls=0, validation_tensor_reads=0,
                  training_weights_read=False, attribution_or_local_dependence_inferred=False,
                  scope='Stored binary32 comparisons and normalized convolution exposure only, for complete train cases.')
    encoded = (json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    output = HERE / 'independent_R1.json'
    if args.check:
        require(output.read_bytes() == encoded, 'Independent readback differs')
    else:
        with output.open('xb') as stream:
            stream.write(encoded)
    print(json.dumps(summary, sort_keys=True))


if __name__ == '__main__':
    main()
