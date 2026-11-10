"""Independently check the original frozen coverage and signed comparison summaries."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parent
POLICY = ARTIFACTS / 'ENDPOINT_COHORT_PROTOCOL_001_20261105/registration_R1/policy.json'
POLICY_SHA = '927934f1aa583b51159897ebcff5b849e7a93bf4dcead3fb6aaea319e289aad1'
COMPARISON = ARTIFACTS / 'FROZEN_COHORT_COMPARISON_20261109R1'
NUMERIC = ARTIFACTS / 'FROZEN_AUDIO_NUMERIC_AUDIT_20261109R1'
SUMMARY = ARTIFACTS / 'RUNTIME_V4_PROGRESS_20261106R1/summary_70_R1/summary.json'
SUMMARY_SHA = '1a94d6599528273ac723204b9987af06f1a83e971a48ec703f5b53ac955efc24'
OUTPUT = HERE / 'coverage_readback_R1.json'


def read(path, digest):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest, path.name
    return json.loads(raw)


def member(directory, manifest_sha, name):
    manifest = read(directory / 'manifest_R1.json', manifest_sha)
    return read(directory / name, manifest['files'][name]['sha256'])


def effects(rows, unit):
    values, groups = [], defaultdict(list)
    for row in rows:
        detail = row[unit]
        value = detail['target_minus_random']
        assert math.isclose(value, detail['target'] - detail['random'], abs_tol=1e-12, rel_tol=0)
        values.append(value)
        groups[row['speaker']].append(value)
    return dict(positive=sum(x > 0 for x in values), negative=sum(x < 0 for x in values), zero=values.count(0),
                mean=mean(values), median=median(values), speaker_macro_mean=mean(mean(group) for group in groups.values()))


def build():
    comp = member(COMPARISON, 'a62debc1c1fcc3dca0ba8703e7a5ff9a4b23dbf99465f0a186182e1faef004a8', 'comparison_R1.json')
    numeric = member(NUMERIC, '9309ff54bae38d0a68c0d3274112ea1ff2a1f3c50adfaa7279bc0dc857871b35', 'numeric_R1.json')
    summary = read(SUMMARY, SUMMARY_SHA)
    policy = read(POLICY, POLICY_SHA)
    bounds = policy['progression']['validation_gate']
    c_rows, n_rows = (dict((row['case_id'], row) for row in document['rows']) for document in (comp, numeric))
    assert len(c_rows) == len(n_rows) == len(comp['rows']) == len(numeric['rows']) == 32
    assert set(c_rows) == set(n_rows)
    for case, row in c_rows.items():
        assert all(n_rows[case][key] == row[key] for key in ('partition', 'sample_id', 'target_class', 'status'))
    completed = [row for row in c_rows.values() if row['status'] == 'complete']
    excluded = [row for row in c_rows.values() if row['status'] == 'excluded_quality_gate']
    withheld = [row for row in c_rows.values() if row['status'] == 'withheld']
    assert len(completed) == 17 and len(excluded) == 7 and len(withheld) == 8
    assert all(row['partition'] == 'train' for row in completed + excluded)
    assert all(row['partition'] == 'val' and not n_rows[row['case_id']]['pairs'] for row in withheld)
    assert all(row['logit'] is None and row['probability'] is None for row in excluded + withheld)

    all_speakers = {row['speaker'] for row in completed + excluded}
    per_speaker = Counter(row['speaker'] for row in completed)
    per_target = Counter(row['target_class'] for row in completed)
    failures = {speaker: per_speaker[speaker] for speaker in sorted(all_speakers)
                if per_speaker[speaker] < bounds['minimum_complete_per_train_speaker']}
    assert failures == {'Ses03M': 1, 'Ses04F': 2, 'Ses05M': 2}
    gate = summary['statistics']['progression_gate']
    assert gate['total_train_coverage_pass'] == (len(completed) >= bounds['minimum_complete_train_cases']) is False
    assert gate['every_speaker_coverage_pass'] is False
    assert gate['every_target_coverage_pass'] == all(per_target[label] >= bounds['minimum_complete_per_target_class']
                                                    for label in policy['classes']) is True
    assert not summary['validation_execution_authorized'] and not gate['coverage_conditions_met']

    results = {unit: effects(completed, unit) for unit in ('logit', 'probability')}
    for unit, values in results.items():
        for key, value in values.items():
            assert math.isclose(value, comp['summaries'][unit][key], rel_tol=0, abs_tol=1e-12)
    opposite = [row['case_id'] for row in completed
                if row['logit']['target_minus_random'] * row['probability']['target_minus_random'] < 0]
    assert len(opposite) == 3
    comparisons = [pair for row in completed + excluded for pair in n_rows[row['case_id']]['pairs']]
    assert len(comparisons) == 96 and sum(not pair['agreement'] for pair in comparisons) == 9
    assert all(any(not pair['agreement'] for pair in n_rows[row['case_id']]['pairs']) for row in excluded)
    return dict(schema_version=1, frozen_train=24, complete_train=17, excluded_train=7, withheld_val=8,
        validation_gate=bounds, complete_by_speaker=dict(per_speaker), complete_by_target=dict(per_target),
        below_speaker_minimum=failures, original_coverage_conditions_met=False, validation_execution_authorized=False,
        effects=results, opposite_direction_case_ids=opposite, numeric_assessment_pairs=96, numeric_error_exceedances=9,
        original_policy_sha256=POLICY_SHA, original_summary_sha256=SUMMARY_SHA, model_calls=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    data = build()
    raw = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    if args.check:
        assert OUTPUT.read_bytes() == raw
    else:
        with OUTPUT.open('xb') as stream:
            stream.write(raw)
    print(json.dumps(dict(complete=17, excluded=7, withheld=8, opposite=len(data['opposite_direction_case_ids']))))
