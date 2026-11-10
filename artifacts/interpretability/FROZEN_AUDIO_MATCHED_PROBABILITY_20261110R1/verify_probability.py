"""Independently read back the matched-condition probability algebra in Decimal."""

from collections import Counter, defaultdict
from decimal import Decimal, localcontext
import hashlib
from itertools import combinations
import json
from pathlib import Path
import struct
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = 'FROZEN-A000-MATCHED-CONTROL-PROBABILITY-001'
CLASSES = ('ang', 'hap', 'neu', 'sad')
ROLES = ('original', 'target_zero', 'low_zero', 'random_zero')
OUTCOMES = {'complete': 17, 'excluded_quality_gate': 7, 'withheld': 8}
HEAD = ('FROZEN_AUDIO_HEAD_COHORT_20261110R1', '045c1bbfaa4d25b99657ca832770f718aae25f51b4cb7d2d9ec588f835cea474',
        'head_cohort_R1.json')
FROZEN = ('FROZEN_COHORT_COMPARISON_20261109R1', 'a62debc1c1fcc3dca0ba8703e7a5ff9a4b23dbf99465f0a186182e1faef004a8',
          'comparison_R1.json')
FLIPS = {'Ses04F_impro06_M010', 'Ses05F_script03_1_F007', 'Ses05F_impro04_M039'}
TOLERANCE = Decimal('5e-13')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(data):
    return (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + '\n').encode()


def read(path, expected=None, size=None):
    path = path.resolve(strict=True)
    require(path.is_relative_to(HERE.parent) and path.is_file(), f'Readback file leaves the interpretation scope: {path}')
    measured = path.stat().st_size
    require(0 < measured <= 2 * 1024**2, f'Readback file exceeds size limit: {path.name}')
    raw = path.read_bytes()
    digest = sha(raw)
    require(len(raw) == measured and (size is None or size == measured) and
            (expected is None or digest == expected), f'Readback source differs: {path.name}')
    return json.loads(raw), dict(path=path.relative_to(ROOT).as_posix(), sha256=digest, bytes=len(raw))


def sealed(spec):
    name, expected, member = spec
    folder = HERE.parent / name
    manifest, pin = read(folder / 'manifest_R1.json', expected)
    item = manifest['files'][member]
    value, pin_member = read(folder / member, item['sha256'], item['bytes'])
    return value, dict(manifest=pin, member=pin_member)


def decimal(value):
    require(type(value) in (float, int), 'Expected a numeric saved value')
    result = Decimal(value)
    require(result.is_finite(), 'Expected finite saved value')
    return result


def observe(record, target):
    item = record['observation']
    data, pin = read(ROOT / item['path'], item['sha256'], item['bytes'])
    require(data['condition'] == record['path'] and data['fixed_target_index'] == target and
            data['fixed_target_class'] == CLASSES[target] and
            data['logits'] == record['saved_logits'] == record['replayed_logits'] and
            data['npz_sha256'] == record['npz']['sha256'], 'Original saved observation differs from head readback')
    for field in ('logits', 'probabilities'):
        raw = struct.pack('<4f', *data[field])
        require(list(struct.unpack('<4f', raw)) == data[field] and
                sha(raw) == data['tensor_records'][field]['sha256'], f'Saved {field} do not match their recorded FP32 words')
    return data, pin


def logsumexp(values):
    pivot = max(values)
    return pivot + sum((value - pivot).exp() for value in values).ln()


def count_sign(value):
    return 'positive' if value > 0 else 'negative' if value < 0 else 'zero'


def competitors(target_logits, random_logits, target):
    indices = tuple(i for i in range(len(CLASSES)) if i != target)
    levels = {}
    for size in range(len(indices) + 1):
        for subset in combinations(indices, size):
            levels[frozenset(subset)] = logsumexp([random_logits[i] if i in subset else target_logits[i] for i in indices])
    parts = {}
    for index in indices:
        others = tuple(i for i in indices if i != index)
        contributions = []
        for size in range(len(others) + 1):
            weight = Decimal(1) / (6 if size == 1 else 3)
            for subset in combinations(others, size):
                subset = frozenset(subset)
                contributions.append(weight * (levels[subset | {index}] - levels[subset]))
        parts[index] = sum(contributions)
    return levels, parts


def evaluate(source, head):
    target = head['readback']['target_index']
    require(CLASSES[target] == source['target_class'] and source['partition'] == 'train' and
            head['readback']['case_manifest']['sha256'] == source['proof']['case_manifest_sha256'], 'Frozen training target differs')
    records = {row['path']: row for row in head['readback']['conditions']}
    observations, pins = {}, {}
    for role in ROLES:
        observations[role], pins[role] = observe(records[role], target)
    original, t, r = (observations[role] for role in ('original', 'target_zero', 'random_zero'))
    require(t['assigned_support_samples'] == r['assigned_support_samples'] > 0, 'Target and random control support size differs')
    saved_p = [decimal(item['probabilities'][target]) for item in (original, t, r)]
    saved_z = [decimal(item['logits'][target]) for item in (original, t, r)]
    for role in ('target', 'low', 'random'):
        endpoint = observations[role + '_zero']
        p = decimal(endpoint['probabilities'][target])
        z = decimal(endpoint['logits'][target])
        require(float((saved_p[0] - p) * 100) == source['probability'][role] and
                float(saved_z[0] - z) == source['logit'][role], 'Original probability or fixed-class logit drop differs')
    target_logits, random_logits = ([decimal(x) for x in row['logits']] for row in (t, r))
    levels, parts = competitors(target_logits, random_logits, target)
    lse_t, lse_r = levels[frozenset()], levels[frozenset(parts)]
    odds_t, odds_r = target_logits[target] - lse_t, random_logits[target] - lse_r
    # Compute softmax directly from all four logits independently of the odds identity.
    computed_t = (target_logits[target] - logsumexp(target_logits)).exp()
    computed_r = (random_logits[target] - logsumexp(random_logits)).exp()
    dz, dl, do = saved_z[2] - saved_z[1], lse_r - lse_t, odds_r - odds_t
    saved_delta = 100 * (saved_p[2] - saved_p[1])
    computed_delta = 100 * (computed_r - computed_t)
    require(float(dz) == source['logit']['target_minus_random'] and
            abs(saved_delta - decimal(source['probability']['target_minus_random'])) <= TOLERANCE and
            abs(do - (dz - dl)) <= Decimal('1e-52') and abs(sum(parts.values()) - dl) <= Decimal('1e-52'),
            'Matched contrast or independent Decimal closure differs')
    signs = {key: count_sign(value) for key, value in [('fixed_logit', dz), ('saved_probability', saved_delta),
                                                     ('computed_probability', computed_delta), ('log_odds', do)]}
    reversal = signs['fixed_logit'] != signs['saved_probability']
    require(signs['saved_probability'] == signs['computed_probability'] == signs['log_odds'] and
            (not reversal or count_sign(dz) == count_sign(dl) and abs(dl) > abs(dz)), 'The sign mechanism differs')
    return dict(target_index=target, target_zero=t, random_zero=r, logits=(target_logits, random_logits),
                lse=(lse_t, lse_r), odds=(odds_t, odds_r), probability=(computed_t, computed_r),
                saved_probability_delta_pp=saved_delta, computed_probability_delta_pp=computed_delta,
                computed_logit_delta=dz, other_lse_delta=dl, log_odds_delta=do, signs=signs,
                sign_disagreement=reversal, competitor_contributions=parts, observation_pins=pins)


def verify_produced(actual, expected, source):
    errors = []

    def same(value, predicted):
        error = abs(decimal(value) - predicted)
        require(error <= TOLERANCE, f'Producer and independent Decimal calculation differ by {error}')
        errors.append(error)

    require(actual['target_index'] == expected['target_index'] and actual['signs'] == expected['signs'] and
            actual['sign_disagreement'] is expected['sign_disagreement'] and
            actual['saved_logit_delta'] == source['logit']['target_minus_random'] and
            actual['saved_probability_delta_pp'] == source['probability']['target_minus_random'], 'Producer target or observed metric differs')
    for idx, role in enumerate(('target_zero', 'random_zero')):
        row = actual[role]
        require(row['logits'] == expected[role]['logits'] and row['saved_probabilities'] == expected[role]['probabilities'] and
                row['saved_probability'] == expected[role]['probabilities'][expected['target_index']] and
                row['observation'] == expected['observation_pins'][role], 'Published scores differ from original saved observation')
        same(row['target_logit'], expected['logits'][idx][expected['target_index']])
        same(row['other_lse'], expected['lse'][idx])
        same(row['log_odds'], expected['odds'][idx])
        same(row['computed_probability'], expected['probability'][idx])
    for key in ('computed_probability_delta_pp', 'computed_logit_delta', 'other_lse_delta', 'log_odds_delta'):
        same(actual[key], expected[key])
    same(actual['log_odds_closure_residual'], Decimal(0))
    same(actual['competitor_closure_residual'], Decimal(0))
    same(actual['probability_reconstruction_error_pp'], abs(expected['computed_probability_delta_pp'] -
                                                            decimal(source['probability']['target_minus_random'])))
    parts = expected['competitor_contributions']
    require({item['index'] for item in actual['competitor_contributions']} == parts.keys() and
            len(actual['competitor_contributions']) == len(parts), 'Producer competitor set differs')
    for item in actual['competitor_contributions']:
        require(item['class'] == CLASSES[item['index']], 'Competitor class order differs')
        same(item['contribution'], parts[item['index']])
    return max(errors)


def build(producer):
    head, pin_head = sealed(HEAD)
    frozen, pin_frozen = sealed(FROZEN)
    require(head['classes'] == producer['classes'] == list(CLASSES) and len(frozen['rows']) == 32 and
            producer['model_calls'] == producer['validation_tensor_reads'] == 0 and
            frozen['validation_execution_authorized'] is False and
            Counter(row['status'] for row in frozen['rows']) == OUTCOMES, 'Frozen cohort shape differs')
    rows, by_speaker, flips = [], defaultdict(list), set()
    probability_errors, independent_errors = [], []
    for source, head_row, published in zip(frozen['rows'], head['rows'], producer['rows'], strict=True):
        keys = ('case_id', 'sample_id', 'partition', 'target_class', 'status', 'reason')
        require(all(source[key] == head_row[key] == published[key] for key in keys), 'Frozen case identity or order differs')
        report = dict((key, source[key]) for key in keys)
        if source['status'] != 'complete':
            require(head_row['readback'] is published['comparison'] is source['logit'] is source['probability'] is None,
                    'Excluded or withheld case gained a model result')
            rows.append(dict(report, comparison=None))
            continue
        expected = evaluate(source, head_row)
        independent_errors.append(verify_produced(published['comparison'], expected, source))
        probability_errors.append(abs(expected['computed_probability_delta_pp'] - decimal(source['probability']['target_minus_random'])))
        if expected['sign_disagreement']:
            flips.add(source['sample_id'])
        by_speaker[source['speaker']].append([decimal(source['logit']['target_minus_random']),
                                              decimal(source['probability']['target_minus_random'])])
        rows.append(dict(report, comparison=dict(
            signs=expected['signs'], logit_delta=str(expected['computed_logit_delta']),
            computed_probability_delta_pp=str(expected['computed_probability_delta_pp']),
            other_lse_delta=str(expected['other_lse_delta']), log_odds_delta=str(expected['log_odds_delta']),
            competitor_contributions={CLASSES[key]: str(value) for key, value in expected['competitor_contributions'].items()},
            sign_disagreement=expected['sign_disagreement'], observation_pins=expected['observation_pins'])))
    require(flips == FLIPS and len(by_speaker) == 6 and max(probability_errors) <= Decimal('0.00002'),
            'Frozen sign-disagreement roster or probability precision differs')
    speaker_means = [tuple(sum(values) / len(pairs) for values in zip(*pairs, strict=True)) for pairs in by_speaker.values()]
    macro = [sum(values) / len(speaker_means) for values in zip(*speaker_means, strict=True)]
    require(all(abs(value - decimal(frozen['summaries'][key]['speaker_macro_mean'])) <= TOLERANCE
                for key, value in zip(('logit', 'probability'), macro, strict=True)), 'Frozen speaker-macro contrast differs')
    return dict(schema_version=1, work_package=WORK, all_checks_passed=True, rows=rows,
                sources=dict(head=pin_head, frozen_comparison=pin_frozen), summary=dict(
                    cases=len(rows), complete_cases=len(probability_errors), sign_disagreement_count=len(flips),
                    sign_disagreement_samples=sorted(flips), speakers=len(by_speaker),
                    speaker_macro_logit=float(macro[0]), speaker_macro_probability_pp=float(macro[1]),
                    max_abs_probability_readback_error_pp=float(max(probability_errors)),
                    max_abs_fp64_vs_independent_error=float(max(independent_errors)), decimal_digits=60,
                    saved_condition_observations_verified=4 * len(probability_errors)),
                model_calls=0, validation_tensor_reads=0)


def main():
    producer, pin = read(HERE / 'probability_R1.json')
    with localcontext() as context:
        context.prec = 60
        result = build(producer)
    result['probability_sha256'] = pin['sha256']
    raw = encode(result)
    path = HERE / 'independent_R1.json'
    if sys.argv[1:] == ['--check']:
        require(path.read_bytes() == raw, 'Independent probability readback differs')
    elif not sys.argv[1:]:
        with path.open('xb') as stream:
            stream.write(raw)
    else:
        raise SystemExit('Use --check or no argument.')
    print(json.dumps(dict(sha256=sha(raw), summary=result['summary'])))


if __name__ == '__main__':
    main()
