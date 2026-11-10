"""Independently reconcile the frozen magnitude and position evidence join."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from math import fsum, isfinite
from pathlib import Path
import re
from statistics import median


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACTS = ROOT / 'artifacts/interpretability'
MAGNITUDE = ARTIFACTS / 'FROZEN_AUDIO_LAYER_MAGNITUDE_20261110R1'
POSITION = ARTIFACTS / 'FROZEN_AUDIO_HEAD_POSITION_COHORT_20261110R1'
REPLAY = ARTIFACTS / 'A000_POSITION_AV_REPLAY_20261110R1'
ENTRY = ARTIFACTS / 'FROZEN_EVIDENCE_ENTRY_20261109R1'
MAGNITUDE_MANIFEST_SHA = '718ef87a9b243cdfe53d26ef19b5dc9adf879b23ce09d70c39ec9a12e4ab9d08'
POSITION_MANIFEST_SHA = 'a17c1cf8ad150e47718583e426cb89f048a41ea045bc801431b6afbac0782368'
REPLAY_MANIFEST_SHA = '8abfb01c45086c7f152504e475623519373f26df1f3cf3166f9b2d7ea3dc074b'
ENTRY_MANIFEST_SHA = '35ef879adbfa6126c111262e001e89014675ac9cd0f7cdfeb39418361327d9af'
JOINED_SHA = 'e9ace104b1a1270202f866b328dfd97828574b941b468ec0ebe2ee532940d2a9'
IDENTITY = ('case_id', 'sample_id', 'partition', 'target_class', 'status')
ROLES = ('target_zero', 'low_zero', 'random_zero')
AV_CASES = {'fold0:train:Ses03F_impro02_F007:hap': 'f007.html',
            'fold0:train:Ses03F_impro02_F021:sad': 'f021.html'}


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


def manifest(directory, expected_sha):
    path = directory / 'manifest_R1.json'
    raw = read_pin(dict(path=path.relative_to(ROOT).as_posix(), sha256=expected_sha))
    return json.loads(raw)


def member_pin(directory, inventory, relative):
    return dict(inventory['files'][relative], path=(directory / relative).relative_to(ROOT).as_posix())


def sources(joined_inputs):
    mag_manifest = manifest(MAGNITUDE, MAGNITUDE_MANIFEST_SHA)
    head_manifest = manifest(POSITION, POSITION_MANIFEST_SHA)
    replay_manifest = manifest(REPLAY, REPLAY_MANIFEST_SHA)
    entry_manifest = manifest(ENTRY, ENTRY_MANIFEST_SHA)
    groups = {
        'entry': (ENTRY, ENTRY_MANIFEST_SHA, entry_manifest,
                  {'evidence_R1.json', 'index.html', 'validation.html', 'coverage_readback_R1.json'}),
        'layer': (MAGNITUDE, MAGNITUDE_MANIFEST_SHA, mag_manifest,
                  {'layer_magnitude_R1.json', 'independent_R1.json', 'index.html'}),
        'head': (POSITION, POSITION_MANIFEST_SHA, head_manifest,
                 {'head_position_R1.json', 'independent_R1.json', 'matched_position_R1.json', 'index.html'}),
        'av': (REPLAY, REPLAY_MANIFEST_SHA, replay_manifest,
               {'binding_R1.json', 'independent_R1.json', 'browser_qa_R1.json', *AV_CASES.values()}),
    }
    require(set(joined_inputs) == set(groups), 'Joined source pin groups differ')
    raw = {}
    for group, (directory, expected, inventory, names) in groups.items():
        pins = joined_inputs[group]
        require(set(pins) == names | {'manifest_R1.json'} and pins['manifest_R1.json']['sha256'] == expected
                and pins['manifest_R1.json']['path'] == (directory / 'manifest_R1.json').relative_to(ROOT).as_posix(),
                f'Joined source manifest differs: {group}')
        require(len(read_pin(pins['manifest_R1.json'])) == pins['manifest_R1.json']['bytes'], 'Manifest size differs')
        for name in names:
            require(pins[name] == member_pin(directory, inventory, name), f'Unpinned prior source: {group}/{name}')
            raw[group, name] = read_pin(pins[name])
    docs = {
        'magnitude': json.loads(raw['layer', 'layer_magnitude_R1.json']),
        'magnitude_independent': json.loads(raw['layer', 'independent_R1.json']),
        'head_position': json.loads(raw['head', 'head_position_R1.json']),
        'head_position_independent': json.loads(raw['head', 'independent_R1.json']),
        'entry': json.loads(raw['entry', 'evidence_R1.json']),
        'coverage': json.loads(raw['entry', 'coverage_readback_R1.json']),
        'av_binding': json.loads(raw['av', 'binding_R1.json']),
        'av_independent': json.loads(raw['av', 'independent_R1.json']),
    }
    for group, primary, name in (('layer', 'magnitude', 'layer_magnitude_R1.json'),
                                 ('head', 'head_position', 'head_position_R1.json')):
        audit = docs[primary + '_independent']
        require(audit['primary_report_sha256'] == joined_inputs[group][name]['sha256']
                and audit['rows_reconciled'] is True, f'Sealed independent source does not bind {primary}')
    require(docs['head_position']['status'] == 'complete' and docs['head_position_independent']['all_checks_passed'] is True
            and docs['av_independent']['all_checks_passed'] is True
            and docs['av_independent']['binding_sha256'] == joined_inputs['av']['binding_R1.json']['sha256'],
            'Sealed head position result is incomplete')
    return docs, {name: raw['av', name] for name in AV_CASES.values()}


def compare_float(expected, observed, label):
    require(type(observed) in (float, int) and isfinite(observed), f'Invalid numeric value for {label}')
    error = abs(observed - expected)
    require(error <= 1e-14 + 2e-12 * abs(expected), f'Numeric mismatch for {label}: {error}')
    return error


def squared_l2_fractions(encoder, previous, overlap, valid_tokens):
    values = encoder['token_squared_l2']
    require(encoder['name'] == previous['name'] == 'backbone.encoder.layers.0'
            and len(values) == valid_tokens and all(type(v) in (float, int) and isfinite(v) and v >= 0 for v in values),
            'Expected nonnegative saved first encoder token squared differences')
    inside_indices = set(overlap)
    inside = fsum(value for index, value in enumerate(values) if index in inside_indices)
    outside = fsum(value for index, value in enumerate(values) if index not in inside_indices)
    count_inside, count_outside = len(inside_indices), valid_tokens - len(inside_indices)
    total = fsum((inside, outside))
    require(count_inside > 0 and count_outside > 0 and total > 0, 'Empty or zero activation comparison')
    values = dict(energy_inside=inside, energy_outside=outside, energy_total=total, outside_energy_fraction=outside / total,
                  mean_squared_l2_inside=inside / count_inside, mean_squared_l2_outside=outside / count_outside)
    errors = []
    for source in (encoder, previous):
        require(source['inside_token_count'] == count_inside and source['outside_token_count'] == count_outside,
                'Encoder position denominators differ')
        for key, value in values.items():
            errors.append(compare_float(value, source[key], key))
    return values, max(errors)


def exact_head_parts(group):
    original, inside, outside, edited = (Fraction(group['corners'][key]) for key in
                                         ('original', 'replaced_inside', 'replaced_outside', 'edited'))
    component_inside = ((original - inside) + (outside - edited)) / 2
    component_outside = ((original - outside) + (inside - edited)) / 2
    drop = original - edited
    require(component_inside + component_outside == drop and group['residual'] == 0
            and Fraction(group['inside_component']) == component_inside
            and Fraction(group['outside_component']) == component_outside
            and Fraction(group['observed_saved_logit_drop']) == Fraction(group['replayed_logit_drop']) == drop,
            'Saved head groups do not close exactly to the fixed logit drop')
    return component_inside, component_outside, drop


def check_pair(role, joined, magnitude, magnitude_independent, head, head_independent, valid_tokens):
    require(head['path'] == head_independent['path'] == role and valid_tokens == head['valid_token_count']
            and magnitude['npz'] == magnitude_independent['npz'] == head['npz'] == head_independent['npz'],
            'Condition identity or exact source archive pin differs')
    overlap = magnitude['nominal_overlap_indices']
    require(overlap == magnitude_independent['nominal_overlap_indices'] == head['nominal_overlap_indices']
            == head_independent['nominal_overlap_indices'] == sorted(set(overlap))
            and all(type(i) is int and 0 <= i < valid_tokens for i in overlap), 'Nominal overlap partition differs')
    count_inside, count_outside = len(overlap), valid_tokens - len(overlap)
    require(joined['inside_count'] == head['inside_token_count'] == head_independent['inside_token_count'] == count_inside
            and joined['outside_count'] == head['outside_token_count'] == head_independent['outside_token_count'] == count_outside,
            'Joined position denominators differ')
    values, magnitude_error = squared_l2_fractions(magnitude['layers']['encoder0'], magnitude_independent['layers']['encoder0'],
                                                  overlap, valid_tokens)
    require(joined['encoder_outside_fraction'] == magnitude['layers']['encoder0']['outside_energy_fraction'],
            'Joined encoder fraction differs from the sealed primary value')
    error = compare_float(values['outside_energy_fraction'], joined['encoder_outside_fraction'], 'joined outside fraction')
    inside, outside, drop = exact_head_parts(head)
    require(Fraction(joined['inside_component']) == inside and Fraction(joined['outside_component']) == outside
            and Fraction(joined['saved_logit_drop']) == drop, 'Joined signed logit components differ')
    expected_larger = 'inside' if abs(inside) > abs(outside) else 'outside' if abs(outside) > abs(inside) else 'tie'
    opposite = (inside > 0 > outside) or (outside > 0 > inside)
    reversal = (inside > 0 > drop) or (drop > 0 > inside)
    require(joined['abs_larger'] == expected_larger and joined['opposite_components'] is opposite
            and joined['outside_reverses_inside'] is reversal, 'Joined absolute dominance or strict sign comparison differs')
    return dict(role=role, encoder_outside_fraction=values['outside_energy_fraction'],
                sealed_encoder_outside_fraction=joined['encoder_outside_fraction'],
                mean_encoder_inside=values['mean_squared_l2_inside'], mean_encoder_outside=values['mean_squared_l2_outside'],
                inside_component=float(inside), outside_component=float(outside), saved_logit_drop=float(drop),
                abs_larger=expected_larger, inside_count=count_inside, outside_count=count_outside,
                opposite_components=opposite, outside_reverses_inside=reversal,
                max_abs_magnitude_error=max(magnitude_error, error), npz_sha256=head['npz']['sha256'])


def check_av(row, docs, pages, source):
    case_id = row['case_id']
    filename = AV_CASES.get(case_id)
    latest = row['latest_av']
    if filename is None:
        require(latest is None, 'Unregistered case has an original A/V promotion')
        return
    require(row['partition'] == 'train' and row['status'] == 'complete'
            and latest['href'] == f'../{REPLAY.name}/{filename}'
            and (HERE / latest['href']).resolve() == REPLAY / filename
            and latest['sha256'] == source['av'][filename]['sha256'] == sha(pages[filename])
            and type(latest['label']) is str and bool(latest['label']), 'Latest real A/V link differs from sealed page')
    bound = next(case for case in docs['av_binding']['cases'] if case['case_id'] == case_id)
    verified = next(case for case in docs['av_independent']['cases'] if case['case_id'] == case_id)
    match = re.search(br'<script id="cc-payload" type="application/json">([^<]+)</script>', pages[filename])
    require(match is not None, 'Linked A/V page does not carry the saved A000 payload')
    raw = match[1]
    model = json.loads(raw)
    require(sha(raw) == bound['model_payload_sha256'] == verified['model_payload_sha256']
            and bound['target_class'] == verified['fixed_target_class'] == model['fixed_target_class'] == row['target_class']
            and model['case_id'] == case_id and model['actual_trained_parent_bound'] is True,
            'Linked original A/V playback carries a different saved model or target')


def check_row(row, magnitude, magnitude_independent, head, head_independent, entry, docs, pages, inputs):
    sources = (magnitude, magnitude_independent, head, head_independent, entry)
    require(all(all(row[key] == source[key] for key in IDENTITY) for source in sources)
            and row['reason'] == magnitude['reason'] == head['reason'] == entry['reason'],
            f'Frozen row identity, order or exclusion reason differs: {row["case_id"]}')
    check_av(row, docs, pages, inputs)
    a, b, c, d = (source['readback'] for source in sources[:4])
    if row['status'] != 'complete':
        require(row['conditions'] is a is b is c is d is None, 'Excluded or withheld case has joined values')
        return None
    require(row['partition'] == 'train' and set(row['conditions']) == set(ROLES)
            and set(a['conditions']) == set(b['conditions']) == set(ROLES)
            and a['original_npz'] == b['original_npz'] == c['original_npz'] == d['original_npz']
            and a['token_count'] == b['token_count'] and c['target_index'] == d['target_index']
            and [group['path'] for group in c['groups']] == [group['path'] for group in d['groups']] == list(ROLES),
            'Original archive, target index or complete condition membership differs')
    records = []
    for role, group, proof in zip(ROLES, c['groups'], d['groups'], strict=True):
        result = check_pair(role, row['conditions'][role], a['conditions'][role], b['conditions'][role],
                            group, proof, a['token_count'])
        key = role.removesuffix('_zero')
        require(result['saved_logit_drop'] == entry['logit'][key], 'Frozen saved target score differs from joined evidence')
        records.append(result)
    return records


def dominance(values):
    fractions = [value['sealed_encoder_outside_fraction'] for value in values]
    counts = Counter(value['abs_larger'] for value in values)
    return dict(joined_conditions=len(values), outside_larger=counts['outside'], inside_larger=counts['inside'], ties=counts['tie'],
                outside_fraction_min=min(fractions), outside_fraction_max=max(fractions),
                outside_fraction_median=median(fractions),
                outside_reverses_inside=sum(value['outside_reverses_inside'] for value in values))


def summarize(rows, joined, docs):
    pairs = [record for row in rows if row['conditions'] is not None for record in row['conditions']]
    counts = Counter((row['partition'], row['status']) for row in rows)
    require(counts == {('train', 'complete'): 17, ('train', 'excluded_quality_gate'): 7, ('val', 'withheld'): 8}
            and len(pairs) == 51, 'Fixed cohort membership or condition denominator differs')
    by_role = {role: dominance([record for record in pairs if record['role'] == role]) for role in ROLES}
    base = dict(joined_cases=counts['train', 'complete'], **dominance(pairs), by_condition=by_role)
    require(joined['summary'] == base, 'Published joined summary differs from verified row evidence')
    opposite = sum(value['opposite_components'] for value in pairs)
    require(opposite == docs['head_position']['summary']['overall']['opposite_sign_count']
            and base['inside_larger'] == docs['head_position']['summary']['overall']['abs_inside_greater_count'],
            'Joined head components differ from the sealed head-position summary')
    outside_fractions = [value['encoder_outside_fraction'] for value in pairs if value['abs_larger'] == 'outside']
    require(all(value['mean_encoder_outside'] < value['mean_encoder_inside'] for value in pairs)
            and all(value['abs_larger'] == 'outside' for value in pairs if value['outside_reverses_inside']),
            'Expected strict per-token mean and head sign relationships differ')
    return dict(base, opposite_components=opposite, row_count=len(rows), npz_pins_paired=len(pairs),
                latest_real_av_links=sum(row['latest_av_verified'] for row in rows),
                outside_larger_encoder_fraction_min=min(outside_fractions),
                outside_larger_encoder_fraction_median=median(outside_fractions),
                outside_larger_encoder_fraction_max=max(outside_fractions),
                max_abs_magnitude_reduction_error=max(value['max_abs_magnitude_error'] for value in pairs),
                max_abs_encoder_fraction_error=max(abs(value['encoder_outside_fraction'] - value['sealed_encoder_outside_fraction'])
                                                   for value in pairs))


def build():
    raw = (HERE / 'joined_R1.json').read_bytes()
    require(sha(raw) == JOINED_SHA, 'Joined evidence file differs from its reviewed identity')
    joined = json.loads(raw)
    docs, pages = sources(joined['source_inputs'])
    entry = docs['entry']
    require(joined['coverage_gate'] == entry['coverage_gate'] and joined['coverage_gate']['coverage_conditions_met'] is False
            and docs['coverage']['original_coverage_conditions_met'] is False
            and joined['validation_execution_authorized'] is entry['validation_execution_authorized'] is False
            and joined['physical_lip_synchrony_verified'] is joined['trained_visual_parent_bound'] is False
            and joined['model_calls'] == joined['validation_tensor_reads'] == 0, 'Original evidence qualification scope differs')
    parent = joined['parent']
    require(parent == docs['magnitude']['parent'] and parent['run_id'] == docs['head_position']['parent_run_id']
            and parent['checkpoint_sha256'] == docs['head_position']['checkpoint_sha256'], 'Joined trained A000 parent differs')
    originals = (docs[key]['rows'] for key in ('magnitude', 'magnitude_independent', 'head_position', 'head_position_independent', 'entry'))
    rows = []
    for row, *source_rows in zip(joined['rows'], *originals, strict=True):
        values = check_row(row, *source_rows, docs, pages, joined['source_inputs'])
        rows.append(dict({key: row[key] for key in IDENTITY}, conditions=values, latest_av_verified=row['latest_av'] is not None))
    require(len(rows) == len({row['case_id'] for row in rows}) == 32, 'Duplicate or missing frozen case identity')
    summary = summarize(rows, joined, docs)
    require(summary['latest_real_av_links'] == len(AV_CASES), 'Latest real replay coverage differs')
    return dict(schema_version=1, work_package=joined['work_package'], joined_sha256=JOINED_SHA,
                all_checks_passed=True, rows_reconciled=True, rows_reconciled_count=len(rows), rows=rows,
                summary=summary, source_inputs=joined['source_inputs'], model_calls=0, raw_tensor_reads=0,
                validation_tensor_reads=0, trained_visual_parent_bound=False, physical_lip_synchrony_verified=False,
                scope='Descriptive join of first-encoder activation magnitudes and fixed-class head responses to final mixed-sequence position replacements.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Reproduce the sealed audit without writing')
    args = parser.parse_args()
    result = build()
    raw = (json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    output = HERE / 'independent_R1.json'
    if args.check:
        require(output.read_bytes() == raw, 'Independent evidence join differs')
    else:
        with output.open('xb') as stream:
            stream.write(raw)
    print(json.dumps(result['summary'], sort_keys=True))


if __name__ == '__main__':
    main()
