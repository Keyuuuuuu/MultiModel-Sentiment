"""Read the frozen target-versus-random contrast through the classifier groups."""

from collections import defaultdict
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from statistics import median
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL_SHA = '63cc3772dd6b0b5287b64a1cd7492b30a08c5d04df5204430cd25b3839daacd1'
QUANTITIES = ('observed_logit', 'replayed_logit', 'mean_component', 'std_component')


def read(path, digest=None):
    raw = path.read_bytes()
    observed = sha256(raw).hexdigest()
    if digest is not None and observed != digest:
        raise ValueError(f'Pinned evidence differs: {path}')
    return json.loads(raw), {'path': path.relative_to(ROOT).as_posix(), 'bytes': len(raw), 'sha256': observed}


def averages(items):
    return {name: fsum(item[name] for item in items) / len(items) for name in QUANTITIES}


def matched_contrast(row, source, protocol):
    groups = {group['path']: group for group in row['readback']['groups']}
    high, random = groups['target_zero'], groups['random_zero']
    observed = source['logit']['target_minus_random']
    assert abs(observed - (high['observed_saved_logit_drop'] - random['observed_saved_logit_drop'])) <= 1e-12
    replayed = high['replayed_logit_drop'] - random['replayed_logit_drop']
    mean = high['mean_component'] - random['mean_component']
    std = high['std_component'] - random['std_component']
    closure = replayed - (mean + std)
    error = abs(replayed - observed)
    tol = protocol['observed_agreement_tolerance']
    assert error <= tol['absolute'] + abs(observed) * tol['relative']
    assert abs(closure) <= protocol['max_group_closure_error']
    return dict(observed_logit=observed, replayed_logit=replayed, mean_component=mean, std_component=std,
                closure_residual=closure, saved_replayed_abs_error=error)


def build():
    protocol, protocol_pin = read(HERE / 'matched_difference_protocol_R1.json', PROTOCOL_SHA)
    original, original_pin = read(ROOT / protocol['frozen_comparison_path'], protocol['frozen_comparison_sha256'])
    cohort, cohort_pin = read(HERE / 'head_cohort_R1.json')
    assert cohort['protocol_sha256'] == protocol['parent_protocol_sha256'] and len(cohort['rows']) == 32
    by_speaker = defaultdict(list)
    rows = []
    for source, row in zip(original['rows'], cohort['rows'], strict=True):
        assert all(row[k] == source[k] for k in ('case_id', 'sample_id', 'partition', 'target_class', 'status'))
        contrast = None
        if row['status'] == 'complete':
            assert source['partition'] == 'train' and row['head_readback_status'] in ('complete_new', 'reused_sealed')
            contrast = matched_contrast(row, source, protocol)
            by_speaker[source['speaker']].append(contrast)
        else:
            assert row['readback'] is None and source['logit'] is None
        rows.append(dict(case_id=row['case_id'], status=row['status'], speaker=source['speaker'], contrast=contrast))
    complete = [row['contrast'] for row in rows if row['contrast'] is not None]
    assert len(complete) == 17 and len(by_speaker) == 6
    speaker_means = {speaker: averages(values) for speaker, values in sorted(by_speaker.items())}
    macro = averages(list(speaker_means.values()))
    signs = dict(positive=sum(row['observed_logit'] > 0 for row in complete), negative=sum(row['observed_logit'] < 0 for row in complete),
                 zero=sum(row['observed_logit'] == 0 for row in complete))
    saved = original['summaries']['logit']
    assert abs(saved['speaker_macro_mean'] - macro['observed_logit']) <= 1e-12
    assert signs == {name: saved[name] for name in signs}
    assert abs(macro['replayed_logit'] - (macro['mean_component'] + macro['std_component'])) <= protocol['max_group_closure_error']
    return dict(schema_version=1, protocol=protocol_pin, source_comparison=original_pin, source_head_cohort=cohort_pin,
                rows=rows, speaker_means=speaker_means,
                summary=dict(**signs, complete_cases=len(complete), speakers=len(speaker_means), speaker_macro_mean=macro,
                             case_median={name: median([item[name] for item in complete]) for name in QUANTITIES},
                             max_closure_residual=max(abs(item['closure_residual']) for item in complete),
                             max_saved_replayed_abs_error=max(item['saved_replayed_abs_error'] for item in complete)),
                scope=protocol['scope_limit'], model_calls=0, validation_tensor_reads=0)


if __name__ == '__main__':
    result = build()
    raw = (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    target = HERE / 'matched_difference_R1.json'
    if sys.argv[1:] == ['--check']:
        assert target.read_bytes() == raw
    elif not sys.argv[1:]:
        with target.open('xb') as stream:
            stream.write(raw)
    else:
        raise SystemExit('Use --check to read back the comparison.')
    print(json.dumps(result['summary']))
