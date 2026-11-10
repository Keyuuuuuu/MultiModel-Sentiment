"""Join sealed, frozen case evidence without reading model weights or tensors."""

from collections import Counter
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = 'FROZEN-A000-LAYER-HEAD-EVIDENCE-JOIN-001'
CONDITIONS = {'target_zero': 'target', 'low_zero': 'low', 'random_zero': 'random'}
OUTCOMES = {'complete': 17, 'excluded_quality_gate': 7, 'withheld': 8}
SOURCES = {
    'entry': ('FROZEN_EVIDENCE_ENTRY_20261109R1', '35ef879adbfa6126c111262e001e89014675ac9cd0f7cdfeb39418361327d9af',
              ('evidence_R1.json', 'index.html', 'validation.html', 'coverage_readback_R1.json')),
    'layer': ('FROZEN_AUDIO_LAYER_MAGNITUDE_20261110R1', '718ef87a9b243cdfe53d26ef19b5dc9adf879b23ce09d70c39ec9a12e4ab9d08',
              ('layer_magnitude_R1.json', 'independent_R1.json', 'index.html')),
    'head': ('FROZEN_AUDIO_HEAD_POSITION_COHORT_20261110R1', 'a17c1cf8ad150e47718583e426cb89f048a41ea045bc801431b6afbac0782368',
             ('head_position_R1.json', 'independent_R1.json', 'matched_position_R1.json', 'index.html')),
    'av': ('A000_POSITION_AV_REPLAY_20261110R1', '8abfb01c45086c7f152504e475623519373f26df1f3cf3166f9b2d7ea3dc074b',
           ('binding_R1.json', 'independent_R1.json', 'browser_qa_R1.json', 'f007.html', 'f021.html')),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_pin(path):
    raw = path.read_bytes()
    return raw, dict(path=path.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def pinned_sources():
    inputs, values = {}, {}
    for key, (name, manifest_sha, members) in SOURCES.items():
        folder = HERE.parent / name
        raw, manifest = read_pin(folder / 'manifest_R1.json')
        require(manifest['sha256'] == manifest_sha, f'{key} manifest changed')
        files = json.loads(raw)['files']
        inputs[key], values[key] = {'manifest_R1.json': manifest}, {}
        for member in members:
            raw, pin = read_pin(folder / member)
            require({field: pin[field] for field in ('bytes', 'sha256')} == files[member], f'{key} {member} changed')
            inputs[key][member] = pin
            if member.endswith('.json'):
                values[key][member] = json.loads(raw)
    return inputs, values


def identity(row):
    return tuple(row[key] for key in ('case_id', 'sample_id', 'partition', 'target_class', 'status', 'reason'))


def join_case(entry, layer, head):
    case = entry['case_id']
    require(layer['original_npz'] == head['original_npz'], f'{case}: different original condition archive')
    groups = {group['path']: group for group in head['groups']}
    require(len(head['groups']) == len(CONDITIONS) and groups.keys() == layer['conditions'].keys() == CONDITIONS.keys(),
            f'{case}: different condition inventory')
    output = {}
    for condition, role in CONDITIONS.items():
        measured, classified = layer['conditions'][condition], groups[condition]
        encoder = measured['layers']['encoder0']
        indices = measured['nominal_overlap_indices']
        inside_count, outside_count = encoder['inside_token_count'], encoder['outside_token_count']
        require(measured['npz'] == classified['npz'] and indices == classified['nominal_overlap_indices'],
                f'{case} {condition}: different edited archive or convolution partition')
        require(indices == sorted(set(indices)) and indices and 0 <= indices[0] <= indices[-1] < layer['token_count'] and
                inside_count == classified['inside_token_count'] == len(indices) and
                outside_count == classified['outside_token_count'] == layer['token_count'] - len(indices) and
                inside_count + outside_count == classified['valid_token_count'], f'{case} {condition}: invalid group counts')
        fraction = encoder['outside_energy_fraction']
        inside, outside = classified['inside_component'], classified['outside_component']
        observed = classified['observed_saved_logit_drop']
        require(all(map(isfinite, (fraction, inside, outside, observed))) and 0 <= fraction <= 1 and
                encoder['energy_total'] > 0 and fraction == encoder['energy_outside'] / encoder['energy_total'] and
                measured['layers']['projection']['outside_energy_fraction'] == 0, f'{case} {condition}: invalid layer summary')
        require(observed == classified['replayed_logit_drop'] == entry['logit'][role] == inside + outside and
                classified['residual'] == 0, f'{case} {condition}: fixed-class values do not close')
        larger = 'inside' if abs(inside) > abs(outside) else 'outside' if abs(outside) > abs(inside) else 'tie'
        output[condition] = dict(encoder_outside_fraction=fraction, inside_component=inside, outside_component=outside,
                                 saved_logit_drop=observed, inside_count=inside_count, outside_count=outside_count,
                                 abs_larger=larger, opposite_components=inside * outside < 0,
                                 outside_reverses_inside=inside * observed < 0)
    return output


def latest_av_links(binding, qa, pins, heads):
    require(binding['model_calls'] == binding['validation_tensor_reads'] == 0 and
            qa['status'] == 'passed' and qa['binding_sha256'] == pins['binding_R1.json']['sha256'] and
            qa['checks'] and all(row['passed'] is True for row in qa['checks']), 'AV replay acceptance differs')
    require([case['short_id'] for case in binding['cases']] == ['F007', 'F021'], 'Unexpected AV replay roster')
    links = {}
    for case in binding['cases']:
        short = case['short_id'].lower()
        head = heads[case['case_id']]
        require(head['status'] == 'complete' and head['sample_id'] == case['sample_id'] and
                head['target_class'] == case['target_class'] and head['readback']['target_index'] == case['target_index'] and
                case['physical_lip_synchrony_verified'] is case['trained_visual_parent_bound'] is False, 'AV case scope differs')
        for group in head['readback']['groups']:
            saved = case['conditions'][group['path']]
            require((saved['npz'], saved['inside_indices'], saved['logit_drop'], saved['inside_component'], saved['outside_component']) ==
                    (group['npz'], group['nominal_overlap_indices'], group['observed_saved_logit_drop'],
                     group['inside_component'], group['outside_component']), 'AV comparison differs from joined result')
        name = short + '.html'
        digest = pins[name]['sha256']
        require(digest == qa[short + '_html_sha256'], 'AV replay page differs from browser receipt')
        links[case['case_id']] = dict(href=f'../{SOURCES["av"][0]}/{name}', sha256=digest,
                                     label='F007 整句原音画与位置' if short == 'f007' else 'F021 原音画与位置')
    return links


def summary_values(groups):
    fractions = [group['encoder_outside_fraction'] for group in groups]
    return dict(joined_conditions=len(groups), outside_larger=sum(group['abs_larger'] == 'outside' for group in groups),
                inside_larger=sum(group['abs_larger'] == 'inside' for group in groups),
                ties=sum(group['abs_larger'] == 'tie' for group in groups),
                outside_fraction_min=min(fractions), outside_fraction_max=max(fractions),
                outside_fraction_median=median(fractions),
                outside_reverses_inside=sum(group['outside_reverses_inside'] for group in groups))


def build():
    pins, sources = pinned_sources()
    entry = sources['entry']['evidence_R1.json']
    layer = sources['layer']['layer_magnitude_R1.json']
    head = sources['head']['head_position_R1.json']
    rows = entry['rows']
    roster = list(map(identity, rows))
    require(roster == list(map(identity, layer['rows'])) == list(map(identity, head['rows'])) and
            len({row[0] for row in roster}) == 32 and Counter(row['status'] for row in rows) == OUTCOMES,
            'Frozen case identities, order or results differ')
    require(layer['parent']['run_id'] == head['parent_run_id'] and
            layer['parent']['checkpoint_sha256'] == head['checkpoint_sha256'], 'Audio parents differ')
    require(entry['validation_execution_authorized'] is entry['coverage_gate']['coverage_conditions_met'] is False and
            entry['trained_visual_parent_bound'] is entry['physical_lip_synchrony_verified'] is False, 'Frozen gates differ')
    links = latest_av_links(sources['av']['binding_R1.json'], sources['av']['browser_qa_R1.json'],
                            pins['av'], {row['case_id']: row for row in head['rows']})
    output = []
    for base, magnitude, position in zip(rows, layer['rows'], head['rows'], strict=True):
        complete = base['status'] == 'complete'
        require(complete == (magnitude['readback'] is not None) == (position['readback'] is not None) and
                (base['partition'] == 'val') == (base['status'] == 'withheld'), 'Case availability differs')
        row = {key: base[key] for key in ('case_id', 'sample_id', 'partition', 'target_class', 'status', 'reason')}
        row['conditions'] = join_case(base, magnitude['readback'], position['readback']) if complete else None
        row['latest_av'] = links.get(base['case_id'])
        output.append(row)
    completed = [row['conditions'] for row in output if row['conditions'] is not None]
    groups = [group for conditions in completed for group in conditions.values()]
    summary = dict(joined_cases=len(completed), **summary_values(groups), by_condition={
        condition: summary_values([conditions[condition] for conditions in completed]) for condition in CONDITIONS})
    return dict(schema_version=1, work_package=WORK, rows=output, summary=summary, source_inputs=pins,
                scope='Descriptive join of the first encoder layer and final mixed sequence head on the frozen training cohort',
                parent=layer['parent'], coverage_gate=entry['coverage_gate'], validation_execution_authorized=False,
                physical_lip_synchrony_verified=False, trained_visual_parent_bound=False, model_calls=0, validation_tensor_reads=0)


def main():
    data = build()
    raw = (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    path = HERE / 'joined_R1.json'
    if sys.argv[1:] == ['--check']:
        require(path.read_bytes() == raw, 'Saved evidence join differs')
    elif not sys.argv[1:]:
        with path.open('xb') as stream:
            stream.write(raw)
    else:
        raise SystemExit('Use --check or no argument.')
    print(json.dumps({'sha256': hashlib.sha256(raw).hexdigest(), 'summary': data['summary']}))


if __name__ == '__main__':
    main()
