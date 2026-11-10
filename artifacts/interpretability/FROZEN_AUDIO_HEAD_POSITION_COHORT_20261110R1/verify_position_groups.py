"""Independently verify fixed A000 head sequence hybrids in float64."""

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from math import fsum
from pathlib import Path
import re
from runpy import run_path
from statistics import median

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL_SHA = '218514df566f80b75c0644e457dad87730290ccf2262b153193f67053c627cfb'
PRIMARY_SHA = '59f29ba37570167b060a8efd66342493f916a039119b2b12304878e510c52752'
ROLES = ('target_zero', 'low_zero', 'random_zero')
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
    require(sha(raw) == PROTOCOL_SHA, 'Sealed position-group protocol differs')
    plan = json.loads(raw)
    require(plan['baseline'] == 'original' and plan['edited_roles'] == list(ROLES)
            and plan['sequence_member'] == 'sequence', 'Saved sequence or registered edited roles differ')
    pins = plan['inputs']
    roles = ('spread', 'spread_independent', 'head_cohort', 'head_cohort_independent',
             'head_cohort_manifest', 'head_protocol', 'frozen_comparison')
    raw = {role: read_pin(pins[role]) for role in roles}
    documents = {role: json.loads(raw[role]) for role in roles}
    manifest = documents['head_cohort_manifest']
    for role in ('head_cohort', 'head_cohort_independent'):
        pin = pins[role]
        require(manifest['files'][Path(pin['path']).name] == {'sha256': pin['sha256'], 'bytes': len(raw[role])},
                f'Prior head cohort manifest member differs: {role}')
    head = documents['head_cohort']
    head_verified = documents['head_cohort_independent']
    spread = documents['spread']
    spread_verified = documents['spread_independent']
    prior = documents['head_protocol']
    require(head['status'] == 'complete' and head_verified['all_checks_passed'] is True
            and head_verified['primary_report_sha256'] == pins['head_cohort']['sha256']
            and head_verified['rows_reconciled'] is True
            and spread_verified['rows_reconciled'] is True
            and spread_verified['primary_report_sha256'] == pins['spread']['sha256']
            and head['classes'] == prior['classes'] == list(CLASSES)
            and head['parent_run_id'] == spread['parent']['run_id'] == prior['parent']['run_id']
            and head['checkpoint_sha256'] == spread['parent']['checkpoint_sha256'] == prior['parent']['checkpoint_sha256'],
            'Prior verified case scope or trained A000 identity differs')
    previous = head['inputs']['previous_independent']
    require(manifest['external_pins'][previous['path']] == previous['sha256']
            and head_verified['input_pins']['previous_independent']['sha256'] == previous['sha256'],
            'Old two-case FP64 endpoint proof differs from cohort manifest')
    prior_pair = json.loads(read_pin(previous))
    require(prior_pair['all_checks_passed'] is True
            and prior_pair['primary_report_sha256'] == head['inputs']['previous_head']['sha256']
            and prior_pair['protocol_sha256'] == pins['head_protocol']['sha256'], 'Old FP64 endpoint proof identity differs')
    sealed_pair = {row['case_id']: row for row in prior_pair['cases']}
    sealed_cohort = {row['case_id']: row['readback'] for row in head_verified['rows']
                     if row['head_readback_status'] == 'complete_new'}
    require(len(sealed_pair) == 2 and len(sealed_cohort) == 15 and not sealed_pair.keys() & sealed_cohort.keys(),
            'Expected disjoint sealed FP64 endpoint proofs for all 17 complete cases')
    require(pins['head_independent_code']['sha256'] == head['inputs']['previous_verifier_code']['sha256'],
            'Independent classifier helper pin differs')
    read_pin(pins['head_independent_code'])
    read_pin(pins['head_code'])
    helpers = run_path(str(ROOT / pins['head_independent_code']['path']))
    weights, weight_pin, extraction_sha = helpers['load_weights'](prior)
    require(weight_pin == head['parameters'] == head_verified['parameters']
            and weight_pin['sha256'] == pins['weights']['sha256']
            and extraction_sha == head['extraction_receipt']['sha256'] == pins['extraction']['sha256'],
            'Six exported A000 parameter identities differ')
    return plan, documents, (sealed_pair | sealed_cohort), helpers, weights


def read_sequence(record, independent, known, previous_fp64, token_count):
    pin = record['npz']
    require(pin == independent['npz'] == known['npz'] == previous_fp64['npz']
            and 0 < pin['bytes'] <= 3 * 1024**2, 'Saved sequence NPZ pin differs')
    with np.load(BytesIO(read_pin(pin)), allow_pickle=False) as archive:
        sequence, mask = archive['sequence'], archive['mask']
        require(sequence.dtype == np.dtype('<f4') and sequence.ndim == 3 and sequence.shape[0] == 1
                and sequence.shape[-1] == 1024 and 0 < sequence.shape[1] <= 149
                and mask.dtype == np.bool_ and mask.shape == sequence.shape[:2] and int(mask.sum()) == token_count
                and np.isfinite(sequence[mask]).all(), 'Invalid saved contextual sequence or mask')
        for key, array in (('sequence', sequence), ('mask', mask)):
            descriptor = record['tensor_records'][key]
            require(descriptor['array_key'] == key and descriptor['shape'] == list(array.shape)
                    and descriptor['sha256'] == sha(array.tobytes(order='C')), f'Actual saved {key} bytes differ')
    return sequence[0], mask[0]


def position_components(corners):
    start, inside, outside, end = (corners[key] for key in ('original', 'replaced_inside', 'replaced_outside', 'edited'))
    first = ((start - inside) + (outside - end)) / 2
    second = ((start - outside) + (inside - end)) / 2
    total = start - end
    return dict(replayed_logit_drop=total, inside_component=first, outside_component=second,
                residual=total - (first + second))


def verify_group(group, role, context, plan, prior, helpers, weights):
    original, valid_mask, target, current_record, spread_check, old, old_fp64, baseline, baseline_fp64 = context
    require(group['path'] == role and group['npz'] == current_record['npz']
            and group['observation'] == current_record['observation'] == spread_check['observation'] == old['observation'],
            'Position-group edited condition or observation differs')
    edited, edit_mask = read_sequence(current_record, spread_check, old, old_fp64, int(valid_mask.sum()))
    require(np.array_equal(edit_mask, valid_mask), 'Edited contextual sequence changed the shared validity mask')
    indices = current_record['nominal_overlap_indices']
    require(indices == spread_check['nominal_overlap_indices'] == group['nominal_overlap_indices'] == sorted(set(indices))
            and all(type(i) is int and 0 <= i < len(valid_mask) and valid_mask[i] for i in indices),
            'Registered nominal overlap set differs')
    inside = np.zeros_like(valid_mask)
    inside[indices] = True
    outside = valid_mask & ~inside
    require(group['valid_token_count'] == int(valid_mask.sum()) and original.shape == edited.shape
            and group['inside_token_count'] == int(inside.sum()) > 0
            and group['outside_token_count'] == int(outside.sum()) > 0,
            'Inside/outside token denominator differs')
    require(group['sequence_sha256'] == current_record['tensor_records']['sequence']['sha256']
            and group['mask_sha256'] == current_record['tensor_records']['mask']['sha256'],
            'Primary edited sequence or shared mask pin differs')

    # Preserve baseline bytes for all masked-out rows and replace only the
    # indicated valid rows, independently of the worker's tensor assembly.
    hybrid_inside = original.copy()
    hybrid_inside[inside] = edited[inside]
    hybrid_outside = original.copy()
    hybrid_outside[outside] = edited[outside]
    require(sha(hybrid_inside.tobytes(order='C')) == group['inside_hybrid_sequence_sha256']
            and sha(hybrid_outside.tobytes(order='C')) == group['outside_hybrid_sequence_sha256'],
            'Hybrid sequence bytes differ')
    reference = {}
    for label, hybrid in (('replaced_inside', hybrid_inside), ('replaced_outside', hybrid_outside)):
        pooled = helpers['masked_statistics'](hybrid[valid_mask].astype(np.float64), prior['pooling']['variance_clamp_min'])
        reference[label] = helpers['classify'](*pooled, weights, prior['classifier']['layer_norm_epsilon'])[target]
    reference.update(original=baseline_fp64['independent_logits'][target], edited=old_fp64['independent_logits'][target])
    corners = group['corners']
    require(set(corners) == set(reference) and corners['original'] == baseline['replayed_logits'][target]
            == baseline_fp64['primary_logits'][target] and corners['edited'] == old['replayed_logits'][target]
            == old_fp64['primary_logits'][target], 'Exact sealed FP32 head endpoint scores differ')
    require(baseline['saved_logits'] == baseline_fp64['saved_logits'] and old['saved_logits'] == old_fp64['saved_logits'],
            'Previous archived endpoint scores differ from sealed independent receipt')
    require(group['observed_saved_logit_drop'] == baseline['saved_logits'][target] - old['saved_logits'][target],
            'Original-minus-edited saved endpoint drop differs')
    compare = helpers['compare']
    tolerance = plan['independent_float64_tolerance']
    errors = {label: compare(value, corners[label], tolerance, f'{role} {label} score') for label, value in reference.items()}
    exact = {'absolute': plan['absolute_additivity_tolerance'], 'relative': 0.0}
    fp32_components = position_components(corners)
    for key, value in fp32_components.items():
        compare(value, group[key], exact, f'{role} primary {key} arithmetic')
    fp64_components = position_components(reference)
    component_errors = {key: compare(value, group[key], tolerance, f'{role} independent {key}')
                        for key, value in fp64_components.items() if key != 'residual'}
    require(max(abs(group['residual']), abs(fp64_components['residual'])) <= exact['absolute'],
            'Complementary sequence-group sum does not close')
    for key in ('inside_hybrid_pooled_sha256', 'outside_hybrid_pooled_sha256'):
        require(re.fullmatch('[a-f0-9]{64}', group[key]) is not None, f'Invalid primary hybrid hash: {key}')
    return dict(path=role, npz=group['npz'], nominal_overlap_indices=indices,
                inside_token_count=group['inside_token_count'], outside_token_count=group['outside_token_count'],
                inside_hybrid_sequence_sha256=group['inside_hybrid_sequence_sha256'],
                outside_hybrid_sequence_sha256=group['outside_hybrid_sequence_sha256'],
                fp64_corners=reference, fp64_components=fp64_components, abs_errors_vs_primary=errors,
                abs_component_errors_vs_primary=component_errors, primary_additivity_residual=group['residual'])


def verify_case(observed, spread, spread_verify, head, previous_fp64, plan, prior, helpers, weights):
    primary = observed['readback']
    source, independent, old = (row['readback'] for row in (spread, spread_verify, head))
    target = CLASSES.index(observed['target_class'])
    require(primary['target_index'] == old['target_index'] == target
            and primary['case_manifest'] == source['case_manifest'] == independent['case_manifest'] == old['case_manifest']
            and len(primary['groups']) == len(ROLES), 'Exact case manifest or fixed target differs')
    conditions = {row['path']: row for row in old['conditions']}
    reference = {row['path']: row for row in previous_fp64['conditions']}
    require(set(conditions) == set(reference) == {'original', 'identity', *ROLES}, 'Sealed endpoint conditions differ')
    baseline = conditions['original']
    baseline_fp64 = reference['original']
    require(primary['original_npz'] == baseline['npz'] and source['token_count'] == independent['token_count'],
            'Original sequence archive or valid-token count differs')
    original, valid_mask = read_sequence(source['conditions']['original'], independent['conditions']['original'],
                                         baseline, baseline_fp64, source['token_count'])
    verified = []
    for role, group in zip(ROLES, primary['groups'], strict=True):
        context = (original, valid_mask, target, source['conditions'][role], independent['conditions'][role],
                   conditions[role], reference[role], baseline, baseline_fp64)
        verified.append(verify_group(group, role, context, plan, prior, helpers, weights))
    return dict(original_npz=primary['original_npz'], target_index=target, groups=verified)


def signed_counts(values):
    signs = Counter(1 if value > 0 else -1 if value < 0 else 0 for value in values)
    return dict(positive=signs[1], negative=signs[-1], zero=signs[0])


def descriptives(groups):
    insides = [row['inside_component'] for row in groups]
    outsides = [row['outside_component'] for row in groups]
    drops = [row['observed_saved_logit_drop'] for row in groups]
    pairs = list(zip(insides, outsides, strict=True))
    return dict(comparisons=len(groups), opposite_sign_count=sum((a > 0 > b) or (b > 0 > a) for a, b in pairs),
                abs_inside_greater_count=sum(abs(a) > abs(b) for a, b in pairs),
                inside_sign_counts=signed_counts(insides), outside_sign_counts=signed_counts(outsides),
                inside_component_median=median(insides), outside_component_median=median(outsides),
                observed_saved_logit_drop_median=median(drops))


def summarize(rows, primary):
    cases = [row['readback'] for row in rows if row['readback'] is not None]
    group_evidence = [group for case in cases for group in case['groups']]
    official = [group for row in primary['rows'] if row['readback'] is not None for group in row['readback']['groups']]
    by_role = {role: descriptives([row for row in official if row['path'] == role]) for role in ROLES}
    overall = descriptives(official)
    require(len(group_evidence) == len(official) == 51 and all(item['comparisons'] == 17 for item in by_role.values())
            and primary['summary']['by_role'] == by_role and primary['summary']['overall'] == overall,
            'Primary positional group descriptive counts or medians differ')
    return dict(cases=len(cases), groups_checked=len(group_evidence), hybrid_target_logits=2 * len(group_evidence),
                hybrid_sequence_hashes_verified=2 * len(group_evidence), ordinary_endpoint_scores_reused=2 * len(group_evidence),
                max_abs_hybrid_vs_primary=max(item['abs_errors_vs_primary'][label] for item in group_evidence
                                              for label in ('replaced_inside', 'replaced_outside')),
                max_abs_component_vs_primary=max(item['abs_component_errors_vs_primary'][label] for item in group_evidence
                                                  for label in ('inside_component', 'outside_component')),
                max_abs_additivity_residual=max(max(abs(item['fp64_components']['residual']),
                                                     abs(item['primary_additivity_residual'])) for item in group_evidence),
                by_role=by_role, overall=overall)


def matched_case(primary, frozen, tolerance):
    groups = {group['path']: group for group in primary['groups']}
    target, random = (groups[role] for role in ('target_zero', 'random_zero'))
    observed = target['observed_saved_logit_drop'] - random['observed_saved_logit_drop']
    replayed = target['replayed_logit_drop'] - random['replayed_logit_drop']
    inside = target['inside_component'] - random['inside_component']
    outside = target['outside_component'] - random['outside_component']
    require(observed == frozen['logit']['target_minus_random'] == replayed,
            'Frozen saved target-minus-random logit differs from group endpoints')
    residual = replayed - (inside + outside)
    require(abs(residual) <= tolerance, 'Matched position-group components do not close')
    metrics = dict(observed_logit=observed, replayed_logit=replayed, inside_component=inside,
                   outside_component=outside, closure_residual=residual, saved_replayed_abs_error=abs(replayed - observed))
    require(primary['matched_target_minus_random'] == metrics, 'Primary matched case row differs')
    return dict(metrics, speaker=frozen['speaker'])


def matched_summary(values, primary, frozen, tolerance):
    speakers = sorted({value['speaker'] for value in values})
    keys = ('observed_logit', 'replayed_logit', 'inside_component', 'outside_component')
    speaker_means = {}
    for speaker in speakers:
        items = [value for value in values if value['speaker'] == speaker]
        speaker_means[speaker] = {key: fsum(value[key] for value in items) / len(items) for key in keys}
    macro = {key: fsum(item[key] for item in speaker_means.values()) / len(speakers) for key in keys}
    require(abs(macro['replayed_logit'] - (macro['inside_component'] + macro['outside_component'])) <= tolerance,
            'Matched speaker macro components do not close')
    signs = signed_counts([value['observed_logit'] for value in values])
    require(all(frozen[key] == value for key, value in signs.items())
            and abs(frozen['speaker_macro_mean'] - macro['observed_logit']) <= tolerance,
            'Frozen comparison signs or observed speaker macro differs')
    stats = dict(complete_cases=len(values), speakers=len(speakers), observed_sign_counts=signs,
                 speaker_means=speaker_means, speaker_macro_mean=macro,
                 case_median={key: median(value[key] for value in values) for key in keys},
                 max_closure_residual=max(abs(value['closure_residual']) for value in values),
                 frozen_coverage_reconciled=True)
    require(primary == stats, 'Primary matched speaker, sign or median summary differs')
    return stats


def build():
    plan, docs, old_fp64, helpers, weights = sources()
    primary_raw = (HERE / 'head_position_R1.json').read_bytes()
    require(sha(primary_raw) == PRIMARY_SHA, 'Sealed primary position-group report differs')
    primary = json.loads(primary_raw)
    head = docs['head_cohort']
    prior = docs['head_protocol']
    require(primary['status'] == 'complete' and primary['protocol_sha256'] == PROTOCOL_SHA
            and primary['work_package'] == plan['work_package'] and primary['classes'] == list(CLASSES)
            and primary['parent_run_id'] == head['parent_run_id'] and primary['checkpoint_sha256'] == head['checkpoint_sha256']
            and primary['parameters'] == head['parameters'] and primary['extraction_receipt'] == head['extraction_receipt']
            and all(primary['inputs'][key]['path'] == pin['path'] and primary['inputs'][key]['sha256'] == pin['sha256']
                    for key, pin in plan['inputs'].items()), 'Primary position-group inputs or parent differ')
    scope = ('saved_condition_npz_reads', 'primary_head_forwards', 'ordinary_head_forwards', 'checkpoint_reads',
             'backbone_forwards', 'backward_calls', 'validation_tensor_reads', 'gpu_calls')
    require(all(primary[key] == plan['limits'][key] for key in scope), 'Primary position-group execution scope differs')
    records, matched_rows = [], []
    for observed, spread, independent, before, frozen in zip(
            primary['rows'], docs['spread']['rows'], docs['spread_independent']['rows'],
            head['rows'], docs['frozen_comparison']['rows'], strict=True):
        require(all(observed[key] == spread[key] == independent[key] == before[key] == frozen[key] for key in IDENTITY)
                and observed['reason'] == spread['reason'] and observed['link'] == spread['link'],
                'Frozen position-group case identity, reason or link differs')
        status = observed['head_readback_status']
        verified = None
        if observed['status'] == 'complete':
            require(observed['partition'] == 'train' and status == 'complete_new', 'Complete train case hybrid replay differs')
            verified = verify_case(observed, spread, independent, before, old_fp64[observed['case_id']],
                                   plan, prior, helpers, weights)
            match = matched_case(observed['readback'], frozen, plan['absolute_additivity_tolerance'])
            verified['matched_target_minus_random'] = match
            matched_rows.append(match)
        else:
            require(status is None and all(row['readback'] is None for row in (observed, spread, independent, before)),
                    'Excluded or withheld case has position-group tensors')
        records.append(dict({key: observed[key] for key in IDENTITY}, head_readback_status=status, readback=verified))
    counts = Counter((row['partition'], row['status']) for row in records)
    expected = plan['expected_membership']
    require(len(records) == len({row['case_id'] for row in records}) == 32
            and counts == {('train', 'complete'): expected['complete_train'],
                           ('train', 'excluded_quality_gate'): expected['excluded_train'],
                           ('val', 'withheld'): expected['withheld_val']}, 'Frozen position-group membership differs')
    summary = summarize(records, primary)
    summary['matched_target_minus_random'] = matched_summary(
        matched_rows, primary['summary']['matched_target_minus_random'], docs['frozen_comparison']['summaries']['logit'],
        plan['absolute_additivity_tolerance'])
    reads = summary['cases'] + summary['groups_checked']
    require(reads == plan['limits']['saved_condition_npz_reads'] == 68
            and summary['hybrid_target_logits'] == plan['limits']['primary_head_forwards'] == 102,
            'Independent position-group execution counts differ')
    return dict(schema_version=1, work_package=plan['work_package'], protocol_sha256=PROTOCOL_SHA,
                primary_report_sha256=sha(primary_raw), all_checks_passed=True, rows_reconciled=True,
                rows_reconciled_count=len(records), rows=records, summary=summary,
                parent_checkpoint_sha256=head['checkpoint_sha256'], parameters=head['parameters'],
                saved_condition_npz_reads=reads, ordinary_head_recalculations=0, checkpoint_reads=0,
                torch_model_forwards=0, backbone_forwards=0, backward_calls=0, gpu_calls=0, validation_tensor_reads=0,
                scope=plan['scope_limit'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Reproduce the sealed audit without writing')
    args = parser.parse_args()
    result = build()
    raw = (json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    output = HERE / 'independent_R1.json'
    if args.check:
        require(output.read_bytes() == raw, 'Independent position-group readback differs')
    else:
        with output.open('xb') as stream:
            stream.write(raw)
    print(json.dumps(result['summary'], sort_keys=True))


if __name__ == '__main__':
    main()
