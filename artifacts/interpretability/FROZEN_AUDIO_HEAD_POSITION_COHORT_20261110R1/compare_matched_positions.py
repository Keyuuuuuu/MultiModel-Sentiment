"""Read the saved target-versus-random contrast with final-sequence groups."""

from collections import defaultdict
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from statistics import median
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL_SHA = '218514df566f80b75c0644e457dad87730290ccf2262b153193f67053c627cfb'
QUANTITIES = ('observed_logit', 'replayed_logit', 'inside_component', 'outside_component')


def read(path, expected=None):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if expected is not None and expected != digest:
        raise ValueError(f'Source pin differs: {path}')
    return json.loads(raw), dict(path=path.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=digest)


def averages(rows):
    return {key: fsum(row[key] for row in rows) / len(rows) for key in QUANTITIES}


def contrast(head, original, tolerance):
    groups = {group['path']: group for group in head['readback']['groups']}
    target, random = groups['target_zero'], groups['random_zero']
    observed = original['logit']['target_minus_random']
    assert observed == target['observed_saved_logit_drop'] - random['observed_saved_logit_drop']
    replayed = target['replayed_logit_drop'] - random['replayed_logit_drop']
    inside = target['inside_component'] - random['inside_component']
    outside = target['outside_component'] - random['outside_component']
    residual = replayed - (inside + outside)
    assert abs(residual) <= tolerance and replayed == observed
    return dict(observed_logit=observed, replayed_logit=replayed, inside_component=inside, outside_component=outside,
                closure_residual=residual, saved_replayed_abs_error=abs(replayed - observed))


def build():
    protocol, protocol_pin = read(HERE / 'protocol_R1.json', PROTOCOL_SHA)
    source = protocol['inputs']['frozen_comparison']
    previous, source_pin = read(ROOT / source['path'], source['sha256'])
    result, result_pin = read(HERE / 'head_position_R1.json')
    assert result['protocol_sha256'] == PROTOCOL_SHA and len(result['rows']) == 32
    tolerance = protocol['absolute_additivity_tolerance']
    speakers = defaultdict(list)
    rows = []
    for head, original in zip(result['rows'], previous['rows'], strict=True):
        assert all(head[key] == original[key] for key in ('case_id', 'sample_id', 'partition', 'target_class', 'status'))
        value = None
        if original['status'] == 'complete':
            assert original['partition'] == 'train' and head['head_readback_status'] == 'complete_new'
            value = contrast(head, original, tolerance)
            speakers[original['speaker']].append(value)
        else:
            assert head['readback'] is None and original['logit'] is None
        rows.append(dict(case_id=head['case_id'], status=head['status'], speaker=original['speaker'], contrast=value))
    complete = [row['contrast'] for row in rows if row['contrast'] is not None]
    assert len(complete) == 17 and len(speakers) == 6
    by_speaker = {speaker: averages(values) for speaker, values in sorted(speakers.items())}
    macro = averages(list(by_speaker.values()))
    signs = dict(positive=sum(value['observed_logit'] > 0 for value in complete),
                 negative=sum(value['observed_logit'] < 0 for value in complete),
                 zero=sum(value['observed_logit'] == 0 for value in complete))
    frozen = previous['summaries']['logit']
    assert signs == {name: frozen[name] for name in signs}
    assert abs(macro['observed_logit'] - frozen['speaker_macro_mean']) <= tolerance
    assert abs(macro['replayed_logit'] - (macro['inside_component'] + macro['outside_component'])) <= tolerance
    return dict(schema_version=1, protocol=protocol_pin, source_comparison=source_pin, source_head_position=result_pin,
                rows=rows, speaker_means=by_speaker,
                summary=dict(**signs, complete_cases=len(complete), speakers=len(speakers), speaker_macro_mean=macro,
                             case_median={key: median(item[key] for item in complete) for key in QUANTITIES},
                             max_closure_residual=max(abs(item['closure_residual']) for item in complete),
                             max_saved_replayed_abs_error=max(item['saved_replayed_abs_error'] for item in complete)),
                scope=protocol['scope_limit'], model_calls=0, validation_tensor_reads=0)


if __name__ == '__main__':
    result = build()
    raw = (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    target = HERE / 'matched_position_R1.json'
    if sys.argv[1:] == ['--check']:
        assert target.read_bytes() == raw
    elif not sys.argv[1:]:
        with target.open('xb') as stream:
            stream.write(raw)
    else:
        raise SystemExit('Use --check to verify the sealed comparison.')
    print(json.dumps(result['summary']))
