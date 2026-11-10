"""Recompute the 15 new frozen-case heads in float64, preserving sealed prior cases."""

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from runpy import run_path
from statistics import median

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL_SHA = '63a42e3bbf4b9e692b2bd87f2cc2340fbbd8665af7ce1706787715accca70cfa'
PRIMARY_SHA = 'a8417c6e5356f8c21909b7fecbbbcbb7224e90b8c3b91d33c94aec2f962f971b'
ORDER = ('original', 'identity', 'target_zero', 'low_zero', 'random_zero')
IDENTITY = ('case_id', 'sample_id', 'partition', 'target_class', 'status')
CLASSES = ('ang', 'hap', 'neu', 'sad')


def require(condition, message):
    if not condition:
        raise ValueError(message)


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
    raw = (HERE / 'protocol_R1.json').read_bytes()
    require(sha(raw) == PROTOCOL_SHA, 'Sealed cohort head protocol differs')
    plan = json.loads(raw)
    require(plan['condition_order'] == list(ORDER) and plan['edited_roles'] == list(ORDER[2:]),
            'Frozen cohort condition order differs')
    pins = plan['inputs']
    roles = ('spread', 'spread_independent', 'previous_manifest', 'previous_protocol', 'previous_head',
             'previous_independent', 'previous_head_code', 'previous_verifier_code')
    sources = {role: read_pin(pins[role]) for role in roles}
    files = json.loads(sources['previous_manifest'])['files']
    for role in roles[3:]:
        pin = pins[role]
        require(files[Path(pin['path']).name] == {'sha256': pin['sha256'], 'bytes': len(sources[role])},
                f'Previous head manifest member differs: {role}')
    for role in ('weights', 'extraction'):
        pin = pins[role]
        require(files[Path(pin['path']).name]['sha256'] == pin['sha256'], f'Previous weight evidence differs: {role}')
    spread = json.loads(sources['spread'])
    spread_verify = json.loads(sources['spread_independent'])
    previous_head = json.loads(sources['previous_head'])
    previous_verify = json.loads(sources['previous_independent'])
    previous_protocol = json.loads(sources['previous_protocol'])
    require(spread_verify['rows_reconciled'] is True and spread_verify['primary_report_sha256'] == pins['spread']['sha256']
            and previous_verify['all_checks_passed'] is True
            and previous_verify['primary_report_sha256'] == pins['previous_head']['sha256']
            and previous_verify['protocol_sha256'] == previous_head['protocol_sha256'] == pins['previous_protocol']['sha256']
            and previous_head['classes'] == previous_verify['classes'] == list(CLASSES), 'Previous sealed proof differs')
    parent = previous_protocol['parent']
    require(spread['parent']['run_id'] == previous_verify['parent_run_id'] == parent['run_id']
            and spread['parent']['checkpoint_sha256'] == previous_verify['parent_checkpoint_sha256'] == parent['checkpoint_sha256'],
            'Previous trained A000 parent differs')
    counts = Counter((row['partition'], row['status']) for row in spread['rows'])
    expected = plan['expected_membership']
    require(len(spread['rows']) == len(spread_verify['rows']) == 32
            and len({row['case_id'] for row in spread['rows']}) == 32
            and counts == {('train', 'complete'): expected['complete_train'],
                           ('train', 'excluded_quality_gate'): expected['excluded_train'],
                           ('val', 'withheld'): expected['withheld_val']}, 'Frozen 32-case identity or membership differs')
    helpers = run_path(str(ROOT / pins['previous_verifier_code']['path']))
    weights, weight_pin, extraction_sha = helpers['load_weights'](previous_protocol)
    require(weight_pin['path'] == pins['weights']['path'] and weight_pin['sha256'] == pins['weights']['sha256']
            and weight_pin == previous_head['parameters'] == previous_verify['parameters']
            and extraction_sha == pins['extraction']['sha256'] == previous_verify['extraction_receipt_sha256'],
            'Exact six-parameter A000 weight source differs')
    return plan, spread, spread_verify, previous_head, previous_verify, previous_protocol, helpers, weights


def member_pin(parent, manifest, key):
    return dict(manifest['files'][key], path=(parent / key).relative_to(ROOT).as_posix())


def verify_case_source(source, independent, previous_protocol):
    case_pin = source['case_manifest']
    require(case_pin == independent['case_manifest'] and source['controls_manifest'] == independent['controls_manifest'],
            'Prior spread case or controls pins differ')
    case_manifest = json.loads(read_pin(case_pin))
    directory = (ROOT / case_pin['path']).parent
    control_pin = member_pin(directory, case_manifest, 'controls/manifest.json')
    require(control_pin == source['controls_manifest'], 'Controls pin differs from case manifest')
    control_manifest = json.loads(read_pin(control_pin))
    require(control_manifest['files']['report.json'] == case_manifest['files']['controls/report.json'],
            'Nested control report metadata differs')
    actual = json.loads(read_pin(member_pin(directory, case_manifest, 'case_report.json')))
    expected = previous_protocol['parent']
    require(actual['actual_trained_parent_bound'] is True and actual['controls_executed'] is True
            and actual['partition'] == 'train' and actual['controls_manifest_sha256'] == control_pin['sha256']
            and all(actual['parent_binding'][name] == expected[name] for name in ('run_id', 'checkpoint_sha256'))
            and actual['parent_binding']['config_sha256'] == expected['fit_config_sha256']
            and actual['parent_binding']['synthetic'] is False, 'Actual case parent or execution differs')
    report = json.loads(read_pin(member_pin(directory, case_manifest, 'controls/report.json')))
    require(report['status'] == 'complete' and report['identity_all_saved_tensors_exact'] is True
            and len(report['conditions']) == len(ORDER), 'Actual five-condition controls differ')
    return directory, case_manifest, control_manifest, actual, report


def condition_arrays(locked, prior, observation, archive_pin, primary, token_count):
    with np.load(BytesIO(read_pin(archive_pin)), allow_pickle=False) as archive:
        sequence, mask, logits = (archive[key] for key in ('sequence', 'mask', 'logits'))
        require(sequence.dtype == np.dtype('<f4') and sequence.ndim == 3 and sequence.shape[0] == 1
                and sequence.shape[-1] == 1024 and 0 < sequence.shape[1] <= 149
                and mask.dtype == np.bool_ and mask.shape == sequence.shape[:2] and int(mask.sum()) == token_count
                and logits.dtype == np.dtype('<f4') and logits.shape == (1, 4)
                and np.isfinite(sequence[mask]).all() and np.isfinite(logits).all(), 'Invalid saved sequence, mask or logits')
        for key, value in zip(('sequence', 'mask', 'logits'), (sequence, mask, logits), strict=True):
            tensor = locked['tensor_records'][key]
            require(tensor == observation['tensor_records'][key] and tensor['shape'] == list(value.shape)
                    and tensor['sha256'] == sha(value.tobytes(order='C')), f'Saved tensor bytes differ: {key}')
        require(logits[0].tolist() == observation['logits'] == primary['saved_logits']
                and locked['npz'] == prior['npz'] == primary['npz'] == archive_pin, 'Saved logits or NPZ pin differs')
    return sequence[mask].astype(np.float64), mask.tobytes(order='C'), logits[0].tolist()


def verify_new_case(row, spread, spread_verify, previous_protocol, helpers, weights):
    source, independent, primary = spread['readback'], spread_verify['readback'], row['readback']
    directory, case_manifest, control_manifest, actual, report = verify_case_source(source, independent, previous_protocol)
    require(row['partition'] == 'train' and primary['source_kind'] == 'new_head_replay'
            and primary['case_manifest'] == source['case_manifest']
            and row['case_id'] == actual['case_id'] == report['case_id'] and row['sample_id'] == actual['sample_id']
            and row['target_class'] == actual['target_class'] == report['fixed_target_class']
            and primary['target_index'] == actual['target_index'] == report['fixed_target_index'] == CLASSES.index(row['target_class'])
            and len(primary['conditions']) == len(ORDER) and len(primary['groups']) == len(ORDER[2:]),
            'Fixed class or new actual case identity differs')
    tokens = source['token_count']
    require(tokens == independent['token_count'] > 0, 'Previously verified valid-token count differs')
    require(source['valid_audio_samples'] == independent['valid_audio_samples'] == actual['valid_samples'],
            'Previously verified audio length differs')
    compare = helpers['compare']
    tolerance = previous_protocol['independent_float64_tolerance']
    ordinary, pool, primary_conditions, first_mask = {}, {}, {}, None
    for index, (condition, observation, display) in enumerate(zip(ORDER, report['conditions'], primary['conditions'], strict=True)):
        locked = source['conditions'][condition]
        prior = independent['conditions'][condition]
        require(condition == observation['condition'] == display['path'] and observation['index'] == index,
                'Condition identity or order differs')
        name = observation['npz_file']
        archive = member_pin(directory, case_manifest, 'controls/' + name)
        observation_name = f'observation_{index + 1:02d}.json'
        observation_pin = member_pin(directory, case_manifest, 'controls/' + observation_name)
        require(locked['observation'] == prior['observation'] == display['observation'] == observation_pin
                and json.loads(read_pin(observation_pin)) == observation
                and observation['npz_sha256'] == archive['sha256']
                and control_manifest['files'][name] == {key: archive[key] for key in ('bytes', 'sha256')}
                and 0 < archive['bytes'] <= 3 * 1024**2, 'Source condition archive or observation differs')
        valid, mask, saved = condition_arrays(locked, prior, observation, archive, display, tokens)
        if first_mask is None:
            first_mask = mask
        require(first_mask == mask and len(display['replayed_logits']) == 4, 'Mask or class axis changes by condition')
        pooled = helpers['masked_statistics'](valid, previous_protocol['pooling']['variance_clamp_min'])
        calculated = helpers['classify'](*pooled, weights, previous_protocol['classifier']['layer_norm_epsilon'])
        vs_saved, vs_primary, primary_saved = [], [], []
        for i, (value, reference, replayed) in enumerate(zip(calculated, saved, display['replayed_logits'], strict=True)):
            label = f'{row["case_id"]} {condition} class {i}'
            vs_saved.append(compare(value, reference, tolerance, label + ' saved'))
            vs_primary.append(compare(value, replayed, tolerance, label + ' primary'))
            primary_saved.append(compare(reference, replayed, previous_protocol['replay_tolerance'], label + ' primary replay'))
        compare(max(primary_saved), display['max_abs_error'], dict(absolute=1e-12, relative=0), 'Primary error summary')
        for key in ('pooled_sha256', 'mean_sha256', 'std_sha256'):
            require(re.fullmatch('[a-f0-9]{64}', display[key]) is not None, f'Invalid primary pooled hash: {key}')
        ordinary[condition] = dict(path=condition, npz=archive, valid_tokens=tokens, independent_logits=calculated,
                                   saved_logits=saved, primary_logits=display['replayed_logits'],
                                   absolute_errors_vs_saved=vs_saved, absolute_errors_vs_primary=vs_primary)
        pool[condition] = pooled
        primary_conditions[condition] = display
    require(ordinary['original']['npz']['sha256'] == ordinary['identity']['npz']['sha256']
            and all(primary_conditions['original'][key] == primary_conditions['identity'][key]
                    for key in ('replayed_logits', 'pooled_sha256', 'mean_sha256', 'std_sha256')),
            'Saved original and identity differ')
    groups = [helpers['verify_group'](group, role, pool, ordinary, primary_conditions, weights,
                                      primary['target_index'], previous_protocol)
              for role, group in zip(ORDER[2:], primary['groups'], strict=True)]
    return dict(conditions=list(ordinary.values()), groups=groups, valid_tokens=tokens)


def verify_reused(row, spread, old, verified, plan):
    current = row['readback']
    require(row['head_readback_status'] == 'reused_sealed' and current['source_kind'] == 'sealed_previous'
            and current['layer_time'] == old['layer_time'] and current['case_manifest'] == spread['readback']['case_manifest']
            and all(row[key] == old[key] == verified[key] for key in ('case_id', 'sample_id', 'target_class'))
            and current['target_index'] == old['target_index'] == verified['target_index'] == CLASSES.index(row['target_class'])
            and current['conditions'] == old['conditions'] and current['groups'] == old['groups']
            and len(verified['conditions']) == len(ORDER) and len(verified['groups']) == len(ORDER[2:]),
            'Reused case differs from its sealed two-case head result')
    return dict(previous_head=plan['inputs']['previous_head'], previous_independent=plan['inputs']['previous_independent'],
                old_condition_npz_reads=0)


def signed_counts(values):
    counts = Counter(1 if value > 0 else -1 if value < 0 else 0 for value in values)
    return dict(positive=counts[1], negative=counts[-1], zero=counts[0])


def contrast_statistics(groups):
    means = [row['mean_component'] for row in groups]
    stds = [row['std_component'] for row in groups]
    drops = [row['observed_saved_logit_drop'] for row in groups]
    pairs = list(zip(means, stds, strict=True))
    return dict(comparisons=len(groups), opposite_sign_count=sum((m > 0 > s) or (s > 0 > m) for m, s in pairs),
                abs_mean_greater_count=sum(abs(m) > abs(s) for m, s in pairs),
                mean_sign_counts=signed_counts(means), std_sign_counts=signed_counts(stds),
                mean_component_median=median(means), std_component_median=median(stds),
                observed_saved_logit_drop_median=median(drops))


def reconcile_descriptive(primary):
    groups = [group for row in primary['rows'] if row['readback'] is not None for group in row['readback']['groups']]
    require(len(groups) == 51, 'Descriptive denominator differs from the 17 complete cases')
    by_role = {role: contrast_statistics([group for group in groups if group['path'] == role]) for role in ORDER[2:]}
    overall = contrast_statistics(groups)
    require(all(value['comparisons'] == 17 for value in by_role.values())
            and primary['summary']['by_role'] == by_role and primary['summary']['overall'] == overall,
            'Primary descriptive signs, counts or medians differ')
    return dict(by_role=by_role, overall=overall)


def build():
    plan, spread, spread_verify, old, old_verify, previous_protocol, helpers, weights = sources()
    primary_raw = (HERE / 'head_cohort_R1.json').read_bytes()
    require(sha(primary_raw) == PRIMARY_SHA, 'Sealed primary cohort head result differs')
    primary = json.loads(primary_raw)
    require(primary['status'] == 'complete' and primary['protocol_sha256'] == primary['protocol']['sha256'] == PROTOCOL_SHA
            and primary['work_package'] == plan['work_package'] and primary['classes'] == list(CLASSES)
            and primary['parent_run_id'] == previous_protocol['parent']['run_id']
            and primary['checkpoint_sha256'] == previous_protocol['parent']['checkpoint_sha256']
            and primary['parameters'] == old['parameters'] and primary['extraction_receipt'] == old['extraction_receipt']
            and all(primary['inputs'][key]['path'] == pin['path'] and primary['inputs'][key]['sha256'] == pin['sha256']
                    for key, pin in plan['inputs'].items()), 'Primary cohort protocol or exact source pins differ')
    limits = plan['new_execution']
    execution_keys = ('saved_condition_npz_reads', 'hybrid_head_forwards', 'primary_head_forwards', 'checkpoint_reads',
                      'backbone_forwards', 'backward_calls', 'validation_tensor_reads', 'gpu_calls')
    require(all(primary[key] == limits[key] for key in execution_keys)
            and primary['ordinary_head_forwards'] * len(CLASSES) == limits['saved_logits'], 'Primary cohort execution counts differ')
    previous = {case['case_id']: case for case in old['cases']}
    previous_checks = {case['case_id']: case for case in old_verify['cases']}
    require(set(plan['reused_case_ids']) == set(previous) == set(previous_checks), 'Unexpected reused cases')
    records = []
    new_cases = []
    reused = []
    for original, independent, observed in zip(spread['rows'], spread_verify['rows'], primary['rows'], strict=True):
        require(all(original[key] == independent[key] == observed[key] for key in IDENTITY)
                and original['reason'] == observed['reason'] and original['link'] == observed['link'],
                'Frozen primary row identity, reason or evidence link differs')
        status = observed['head_readback_status']
        readback = None
        case_id = observed['case_id']
        if observed['status'] != 'complete':
            require(status is None and observed['readback'] is original['readback'] is independent['readback'] is None,
                    'Excluded or withheld case has a head result')
        elif case_id in previous:
            readback = verify_reused(observed, original, previous[case_id], previous_checks[case_id], plan)
            reused.append(case_id)
        else:
            require(status == 'complete_new' and observed['readback'] is not None,
                    f'New primary head execution did not complete: {case_id}')
            readback = verify_new_case(observed, original, independent, previous_protocol, helpers, weights)
            new_cases.append(readback)
        records.append(dict({key: observed[key] for key in IDENTITY}, head_readback_status=status, readback=readback))
    require(len(records) == 32 and len(new_cases) == plan['new_execution']['cases'] == 15
            and len(reused) == len(set(reused)) == 2, 'Independent frozen scope differs')
    summary = helpers['summarize'](new_cases)
    require(summary.pop('cases') == len(new_cases) and summary['ordinary_conditions'] == plan['new_execution']['saved_condition_npz_reads']
            and summary['ordinary_class_logits'] == plan['new_execution']['saved_logits']
            and summary['hybrid_target_logits'] == plan['new_execution']['hybrid_head_forwards'], 'New readback counts differ')
    report_summary = primary['summary']
    require(report_summary['new_cases'] == len(new_cases) and report_summary['reused_cases'] == len(reused)
            and report_summary['new_failed_cases'] == 0 and report_summary['saved_conditions'] == 85
            and report_summary['saved_logit_values_checked_new'] == summary['ordinary_class_logits']
            and report_summary['total_rows'] == len(records)
            and report_summary['train_complete'] == plan['expected_membership']['complete_train']
            and report_summary['train_excluded'] == plan['expected_membership']['excluded_train']
            and report_summary['val_withheld'] == plan['expected_membership']['withheld_val'], 'Primary cohort summary counts differ')
    summary.update(new_cases=len(new_cases), reused_cases=len(reused), **reconcile_descriptive(primary))
    return dict(schema_version=1, work_package=plan['work_package'], protocol_sha256=PROTOCOL_SHA,
                primary_report_sha256=sha(primary_raw), all_checks_passed=True, rows_reconciled=True,
                rows_reconciled_count=len(records), rows=records, summary=summary,
                parent_checkpoint_sha256=previous_protocol['parent']['checkpoint_sha256'],
                parameters=old['parameters'], input_pins=plan['inputs'], saved_condition_npz_reads=75,
                reused_condition_npz_reads=0, torch_model_forwards=0, checkpoint_reads=0, backbone_forwards=0,
                backward_calls=0, gpu_calls=0, validation_tensor_reads=0,
                numeric_reference='Sealed float64 NumPy/statistics and erf classifier helpers, applied only to 15 new cases.',
                scope=previous_protocol['group_comparison']['scope'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Reproduce the sealed audit without writing')
    args = parser.parse_args()
    result = build()
    raw = (json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    output = HERE / 'independent_R1.json'
    if args.check:
        require(output.read_bytes() == raw, 'Independent cohort head readback differs')
    else:
        with output.open('xb') as stream:
            stream.write(raw)
    print(json.dumps(result['summary'], sort_keys=True))


if __name__ == '__main__':
    main()
