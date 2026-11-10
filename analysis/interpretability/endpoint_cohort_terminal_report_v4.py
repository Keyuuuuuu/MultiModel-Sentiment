"""Closed V4 endpoint-cohort metadata report and two descriptive Matplotlib figures.

Only an externally pinned summary inventory is consumed. Model code, scientific
readers, arrays, media and weights are never imported or opened. Rendering is an
explicit final action, after all metadata/null/source checks have passed.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath

SUMMARY_SOURCE_PIN = '8f89ed18aa40d3343f097454a7bc4d80d5ba14a9dab9e784f1068487bbdf020d'
METHOD_PIN = '927934f1aa583b51159897ebcff5b849e7a93bf4dcead3fb6aaea319e289aad1'
RUNTIME_PINS = {
    'b8': 'b8ad68cef7709b8d8178136e891942f8db37adf8f6a5538f0e5c442136bf8eea',
    '17': '17e6b9d2e702b43fd88154d9df419d32eab10728151f81d921bf32684ffd459e',
    '6226': '6226f0233b9cb842eee9bbd13af80ac23abc62ecca67004419f8a445ade1830b',
    'engineering_unknown': None,
}
CLASSES = ('ang', 'hap', 'neu', 'sad')
SPEAKERS = dict(train=('Ses03F', 'Ses03M', 'Ses04F', 'Ses04M', 'Ses05F', 'Ses05M'),
                val=('Ses02F', 'Ses02M'))
# Original frozen queue identities; prefixes in sample names are not speaker IDs.
# Speaker/session/partition/class are preserved from the accepted catalogue.
ROSTER = (
    ('fold0:train:Ses03F_script02_2_F005:ang', 'train', 'Ses03F', 'Session3', 'ang'),
    ('fold0:train:Ses03F_impro02_F007:hap', 'train', 'Ses03F', 'Session3', 'hap'),
    ('fold0:train:Ses03F_script03_2_F004:neu', 'train', 'Ses03F', 'Session3', 'neu'),
    ('fold0:train:Ses03F_impro02_F021:sad', 'train', 'Ses03F', 'Session3', 'sad'),
    ('fold0:train:Ses03M_script03_2_M006:ang', 'train', 'Ses03M', 'Session3', 'ang'),
    ('fold0:train:Ses03F_script01_3_M011:hap', 'train', 'Ses03M', 'Session3', 'hap'),
    ('fold0:train:Ses03F_impro06_M001:neu', 'train', 'Ses03M', 'Session3', 'neu'),
    ('fold0:train:Ses03F_script01_3_M041:sad', 'train', 'Ses03M', 'Session3', 'sad'),
    ('fold0:train:Ses04F_script01_1_F029:ang', 'train', 'Ses04F', 'Session4', 'ang'),
    ('fold0:train:Ses04M_script01_3_F014:hap', 'train', 'Ses04F', 'Session4', 'hap'),
    ('fold0:train:Ses04M_script01_1_F033:neu', 'train', 'Ses04F', 'Session4', 'neu'),
    ('fold0:train:Ses04M_script02_2_F021:sad', 'train', 'Ses04F', 'Session4', 'sad'),
    ('fold0:train:Ses04F_script01_2_M017:ang', 'train', 'Ses04M', 'Session4', 'ang'),
    ('fold0:train:Ses04F_impro07_M043:hap', 'train', 'Ses04M', 'Session4', 'hap'),
    ('fold0:train:Ses04F_script02_1_M017:neu', 'train', 'Ses04M', 'Session4', 'neu'),
    ('fold0:train:Ses04F_impro06_M010:sad', 'train', 'Ses04M', 'Session4', 'sad'),
    ('fold0:train:Ses05F_script03_2_F018:ang', 'train', 'Ses05F', 'Session5', 'ang'),
    ('fold0:train:Ses05F_script03_1_F007:hap', 'train', 'Ses05F', 'Session5', 'hap'),
    ('fold0:train:Ses05M_impro02_F012:neu', 'train', 'Ses05F', 'Session5', 'neu'),
    ('fold0:train:Ses05F_script02_2_F017:sad', 'train', 'Ses05F', 'Session5', 'sad'),
    ('fold0:train:Ses05F_script03_2_M004:ang', 'train', 'Ses05M', 'Session5', 'ang'),
    ('fold0:train:Ses05F_impro07_M033:hap', 'train', 'Ses05M', 'Session5', 'hap'),
    ('fold0:train:Ses05F_impro04_M039:neu', 'train', 'Ses05M', 'Session5', 'neu'),
    ('fold0:train:Ses05F_script01_3_M032:sad', 'train', 'Ses05M', 'Session5', 'sad'),
    ('fold0:val:Ses02F_impro01_F020:ang', 'val', 'Ses02F', 'Session2', 'ang'),
    ('fold0:val:Ses02F_impro07_F037:hap', 'val', 'Ses02F', 'Session2', 'hap'),
    ('fold0:val:Ses02M_impro01_F015:neu', 'val', 'Ses02F', 'Session2', 'neu'),
    ('fold0:val:Ses02F_script01_3_F022:sad', 'val', 'Ses02F', 'Session2', 'sad'),
    ('fold0:val:Ses02M_script01_1_M012:ang', 'val', 'Ses02M', 'Session2', 'ang'),
    ('fold0:val:Ses02F_impro07_M017:hap', 'val', 'Ses02M', 'Session2', 'hap'),
    ('fold0:val:Ses02F_impro05_M009:neu', 'val', 'Ses02M', 'Session2', 'neu'),
    ('fold0:val:Ses02F_script01_3_M028:sad', 'val', 'Ses02M', 'Session2', 'sad'),
)
IDENTITY_FIELDS = ('case_id', 'partition', 'speaker', 'session', 'target_class')
LOGIT_FIELDS = ('target_logit_drop', 'low_logit_drop', 'random_logit_drop',
                'target_minus_random_logit_drop', 'target_minus_low_logit_drop')
PP_FIELDS = ('target_probability_drop_pp', 'low_probability_drop_pp', 'random_probability_drop_pp',
             'target_minus_random_probability_drop_pp', 'target_minus_low_probability_drop_pp')
FIELDS = LOGIT_FIELDS + PP_FIELDS
QUALITY = ('excluded_quality_gate',)
ELIGIBILITY = ('excluded_insufficient_complete_blocks', 'excluded_no_positive_support')
FAILED = ('media_binding_failure', 'reference_drift', 'identity_clone_drift',
          'execution_failure', 'parent_protocol_or_source_drift')
STATUSES = ('complete', *QUALITY, *ELIGIBILITY, *FAILED, 'not_executed')
CATEGORIES = ('complete', 'quality_excluded', 'eligibility_excluded', 'execution_or_binding_failure', 'unexecuted')


def _require(value, message):
    if not value:
        raise ValueError(message)


def _sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _mean(values):
    return sum(values) / len(values) if values else None


def _same_number(actual, expected):
    return actual is None if expected is None else _finite(actual) and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12)


def _json(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, 'Duplicate metadata JSON key refused')
            result[key] = value
        return result
    def bad_number(value):
        raise ValueError('Nonfinite JSON metadata refused: ' + value)
    return json.loads(raw.decode('utf-8'), object_pairs_hook=unique, parse_constant=bad_number)


def _category(row):
    status = row['status']
    return ('complete' if status == 'complete' else 'quality_excluded' if status in QUALITY else
            'eligibility_excluded' if status in ELIGIBILITY else 'execution_or_binding_failure' if status in FAILED else 'unexecuted')


def _counts(rows):
    counts = Counter(_category(row) for row in rows)
    return dict(selected_n=len(rows), processed_n=len(rows) - counts['unexecuted'],
                **{key: counts[key] for key in CATEGORIES})


def _check_metric(saved, complete_rows, partition, metric):
    primary, secondary = (LOGIT_FIELDS[3:5] if metric == 'logit' else PP_FIELDS[3:5])
    groups = saved['speakers']
    _require([g['speaker'] for g in groups] == list(SPEAKERS[partition]), 'Every original speaker must remain visible in saved order')
    for group in groups:
        members = [r for r in complete_rows if r['speaker'] == group['speaker']]
        _require(type(group['selected_n']) is int and group['selected_n'] == 4
                 and type(group['complete_n']) is int and group['complete_n'] == len(members), 'Saved speaker denominator differs')
        for field, name in ((primary, 'primary_target_minus_random_mean'), (secondary, 'secondary_target_minus_low_mean')):
            _require(_same_number(group[name], _mean([r[field] for r in members])), 'Saved speaker mean differs; empty means must be null')
    for field, name in ((primary, 'primary_target_minus_random'), (secondary, 'secondary_target_minus_low')):
        means = [_mean([r[field] for r in complete_rows if r['speaker'] == speaker]) for speaker in SPEAKERS[partition]]
        _require(_same_number(saved[name]['speaker_macro_mean'], _mean([x for x in means if x is not None])),
                 'Saved equal-speaker macro differs; empty means must be null')


def validate_snapshot_metadata(snapshot):
    """Pure V4 source, fixed roster, unit, denominator, runtime and null checks."""
    _require(isinstance(snapshot, dict) and snapshot.get('source_sha256') == SUMMARY_SOURCE_PIN
             and snapshot.get('work_package') == 'ENDPOINT-COHORT-BATCH-SUMMARY-001'
             and snapshot.get('status') == 'pinned_reader_registration_snapshot_described', 'Exact frozen V4 summary source required')
    for key, expected in (('validation_execution_authorized', False), ('coverage_is_not_validation_authorization', True),
                          ('confidence_intervals', None), ('p_values', None), ('ranking_IG_faithfulness_or_AV_certificate', False),
                          ('overall_statistics_are_combined_descriptive_only', True)):
        _require(snapshot.get(key) is expected, 'Frozen descriptive scope differs: ' + key)
    body, outer = snapshot['statistics'], snapshot['outer']
    _require(body.get('policy_sha256') == METHOD_PIN, 'Original frozen method policy required')
    for key, expected in (('authenticity_verified', False), ('failed_or_missing_effects_imputed', False),
                          ('confidence_intervals', None), ('p_values', None), ('cohort_faithfulness_or_population_claim', False)):
        _require(body.get(key) is expected, 'Statistics claims or null handling differ: ' + key)
    for key in ('validation_execution_authorized', 'numeric_environment_equivalence_verified', 'same_interpreter_claim',
                'model_or_case_array_or_raw_media_or_weight_read', 'actual_reader_rerun'):
        _require(outer.get(key) is False, 'Outer metadata-only/non-equivalence scope differs: ' + key)
    _require(outer.get('statistical_authenticity_flags_preserved_false') is True
             and outer.get('negative_effects_preserved_complete') is True, 'Original limitations and negative complete cases required')
    rows = body['case_rows']
    _require(isinstance(rows, list) and [tuple(r.get(k) for k in IDENTITY_FIELDS) for r in rows] == list(ROSTER),
             'Exact original ordered32 identities/24train/8val required')
    for row in rows:
        _require(row.get('status') in STATUSES and (isinstance(row.get('reason'), str)
                 or (row['status'] == 'complete' and row.get('reason') is None)), 'Unknown case outcome/reason refused')
        if row['status'] == 'complete':
            _require(all(_finite(row.get(k)) for k in FIELDS), 'Complete effects require finite non-boolean numbers')
            pp = [row[k] for k in PP_FIELDS[:3]]
            _require(all(-100 <= x <= 100 for x in pp) and max([0, *pp]) - min([0, *pp]) <= 100 + 1e-10,
                     'Percentage-point drops require a feasible common baseline')
            for fields in (LOGIT_FIELDS, PP_FIELDS):
                for difference, control in ((fields[3], fields[2]), (fields[4], fields[1])):
                    _require(_same_number(row[difference], row[fields[0]] - row[control]), 'Saved within-unit difference differs')
        else:
            _require(all(row.get(k) is None for k in FIELDS), 'Noncomplete effects must remain null, never zero')
    _require(all(r['status'] == 'not_executed' for r in rows if r['partition'] == 'val'), 'This V4 train-only scope must preserve all8 val as unexecuted')
    for partition in ('train', 'val'):
        selected = [r for r in rows if r['partition'] == partition]
        complete = [r for r in selected if r['status'] == 'complete']
        saved, counts = body['partitions'][partition], _counts(selected)
        for key, expected in (('selected_n', len(selected)), ('complete_n', counts['complete']),
                              ('excluded_n', counts['quality_excluded'] + counts['eligibility_excluded']),
                              ('execution_or_binding_failure_n', counts['execution_or_binding_failure']),
                              ('not_executed_n', counts['unexecuted']), ('evaluated_n', counts['processed_n'])):
            _require(type(saved.get(key)) is int and saved[key] == expected, 'Saved partition denominator differs: ' + key)
        _require(saved['units'] == dict(logit='raw_fixed_target_logit_difference', probability_pp='percentage_points'), 'Explicit logit/pp units required')
        for metric in ('logit', 'probability_pp'):
            _check_metric(saved[metric], complete, partition, metric)
    train = [r for r in rows if r['partition'] == 'train']
    gate = body['progression_gate']
    expected_gate = dict(engineering_first_case_complete=rows[1]['status'] == 'complete',
                         total_train_coverage_pass=sum(r['status'] == 'complete' for r in train) >= 20,
                         every_speaker_coverage_pass=all(sum(r['status'] == 'complete' and r['speaker'] == s for r in train) >= 3 for s in SPEAKERS['train']),
                         every_target_coverage_pass=all(sum(r['status'] == 'complete' and r['target_class'] == c for r in train) >= 4 for c in CLASSES))
    expected_gate['coverage_conditions_met'] = all(expected_gate.values())
    _require(gate.get('engineering_first_case_id') == ROSTER[1][0]
             and all(gate.get(k) is v for k, v in expected_gate.items()), 'Original20/3/4 coverage gate differs')
    environments = outer['execution_environment_by_case']
    _require(isinstance(environments, dict) and set(environments) <= {r['case_id'] for r in train}, 'Only fixed train request identities allowed')
    for identity in environments.values():
        _require(identity.get('python_executable_sha256') in set(RUNTIME_PINS.values()) - {None}
                 and _hex(identity.get('request_sha256'))
                 and identity.get('evidence_basis') == 'original_request_bytes_pinned_by_dispatch_and_strict_reader', 'Unknown or unbound request environment refused')
    strata = snapshot['interpreter_strata']
    _require(isinstance(strata, list) and len(strata) == 4
             and {g['python_executable_sha256'] for g in strata} == set(RUNTIME_PINS.values()), 'Exact b8/17/6226/engineering-unknown strata required')
    seen = set()
    by_id = {r['case_id']: r for r in rows}
    for group in strata:
        members = group['member_case_ids']
        _require(isinstance(members, list) and len(set(members)) == len(members) and not (seen & set(members))
                 and set(members) <= set(by_id), 'Runtime outcome members must be unique original rows')
        seen.update(members)
        selected = [by_id[cid] for cid in members]
        _require(all(r['partition'] == 'train' and r['status'] != 'not_executed' for r in selected), 'Runtime groups contain only accepted train outcomes')
        key = group['python_executable_sha256']
        if key is None:
            _require(members == [ROSTER[1][0]], 'Only the preserved engineering first-case environment may remain unknown')
        else:
            _require(all(environments.get(cid, {}).get('python_executable_sha256') == key for cid in members), 'Runtime stratum differs from original request identity')
        counts = _counts(selected)
        for name, expected in (('complete_n', counts['complete']), ('excluded_n', counts['quality_excluded'] + counts['eligibility_excluded']),
                               ('execution_or_binding_failure_n', counts['execution_or_binding_failure'])):
            _require(type(group.get(name)) is int and group[name] == expected, 'Saved runtime outcome denominator differs')
        _require(group.get('numeric_environment_equivalence_verified') is False and group.get('confidence_intervals') is None
                 and group.get('p_values') is None and group.get('statistical_authenticity_flags_preserved_false') is True,
                 'Runtime group must retain descriptive/non-equivalence limits')
        for metric in ('logit', 'probability_pp'):
            _check_metric(group[metric], [r for r in selected if r['status'] == 'complete'], 'train', metric)
    _require(seen == {r['case_id'] for r in train if r['status'] != 'not_executed'}, 'Every accepted outcome must be reported once by runtime')
    _require(set(outer['execution_states']) == set(by_id)
             and all(isinstance(state, str) for state in outer['execution_states'].values()), 'Original32 execution-state labels required')
    return snapshot


def _load_snapshot(directory, expected_manifest_sha256):
    directory = Path(directory).resolve()
    _require(directory.is_dir() and not directory.is_symlink() and _hex(expected_manifest_sha256), 'Closed pinned summary directory required')
    manifest_path = directory / 'manifest.json'
    _require(manifest_path.is_file() and not manifest_path.is_symlink() and manifest_path.stat().st_size <= 1024 * 1024,
             'Bounded regular summary manifest required')
    manifest_raw = manifest_path.read_bytes()
    _require(_sha_bytes(manifest_raw) == expected_manifest_sha256, 'External frozen summary manifest pin differs')
    manifest = _json(manifest_raw)
    files = manifest['files']
    _require(isinstance(files, dict) and 1 <= len(files) <= 256 and 'summary.json' in files, 'Closed finite summary metadata inventory required')
    actual = set()
    for number, path in enumerate(directory.rglob('*'), 1):
        _require(number <= 768 and not path.is_symlink() and path.resolve().is_relative_to(directory), 'Linked/escaping/unbounded source inventory refused')
        if path.is_file():
            actual.add(path.relative_to(directory).as_posix())
    _require(actual == set(files) | {'manifest.json'}, 'Closed summary inventory has missing/extra members')
    blobs, total = {}, 0
    for name, item in files.items():
        relative = PurePosixPath(name)
        _require(not relative.is_absolute() and '..' not in relative.parts and ':' not in name and '\\' not in name
                 and relative.suffix in ('.json', '.jsonl', '.csv', '.md', '.txt'), 'Only safe metadata source paths allowed')
        path = directory / name
        _require(type(item.get('bytes')) is int and 0 <= item['bytes'] <= 4 * 1024 * 1024
                 and path.stat().st_size == item['bytes'] and _hex(item.get('sha256')), 'Bounded summary member metadata required')
        total += item['bytes']
        _require(total <= 32 * 1024 * 1024, 'Finite metadata-only source budget required')
        raw = path.read_bytes()
        _require(len(raw) == item['bytes'] and _sha_bytes(raw) == item['sha256'], 'Frozen summary member bytes differ')
        blobs[name] = raw
    blobs['manifest.json'] = manifest_raw
    return directory, blobs, validate_snapshot_metadata(_json(blobs['summary.json']))


def describe_snapshot(snapshot):
    """Derive display tables only; never render synthetic or unpinned input here."""
    validate_snapshot_metadata(snapshot)
    outer = snapshot['outer']
    labels = {digest: name for name, digest in RUNTIME_PINS.items()}
    rows = []
    for source in snapshot['statistics']['case_rows']:
        identity = outer['execution_environment_by_case'].get(source['case_id'])
        runtime = labels[identity['python_executable_sha256']] if identity else ('engineering_unknown' if source['case_id'] == ROSTER[1][0] else 'no_registered_request')
        complete = source['status'] == 'complete'
        rows.append(dict(source, display_category=_category(source), execution_state=outer['execution_states'][source['case_id']],
                         runtime=runtime, python_executable_sha256=None if identity is None else identity['python_executable_sha256'],
                         request_sha256=None if identity is None else identity['request_sha256'],
                         logit_units='raw_fixed_target_logit_difference', probability_units='percentage_points',
                         primary_logit_negative=source[LOGIT_FIELDS[3]] < 0 if complete else None,
                         probability_pp_negative=source[PP_FIELDS[3]] < 0 if complete else None,
                         opposite_logit_probability_sign=source[LOGIT_FIELDS[3]] * source[PP_FIELDS[3]] < 0 if complete else None))
    coverage = []
    for partition in ('train', 'val'):
        selected = [r for r in rows if r['partition'] == partition]
        for dimension, names in (('partition', (partition,)), ('speaker', SPEAKERS[partition]), ('target_class', CLASSES)):
            for name in names:
                members = selected if dimension == 'partition' else [r for r in selected if r[dimension] == name]
                counts = _counts(members)
                required = (20 if dimension == 'partition' else 3 if dimension == 'speaker' else 4) if partition == 'train' else None
                maximum = counts['complete'] + counts['unexecuted'] if partition == 'train' else None
                coverage.append(dict(partition=partition, dimension=dimension, group=name, **counts,
                                     required_complete=required, optimistic_complete_upper_bound=maximum,
                                     gate_unreachable_from_remaining=(maximum < required) if required is not None else None))
    runtimes = []
    for name, digest in RUNTIME_PINS.items():
        group = next(g for g in snapshot['interpreter_strata'] if g['python_executable_sha256'] == digest)
        selected = [r for r in rows if r['case_id'] in group['member_case_ids']]
        runtimes.append(dict(runtime=name, python_executable_sha256=digest, accepted_outcome_n=len(selected), **_counts(selected),
                             complete_speakers_n=len({r['speaker'] for r in selected if r['status'] == 'complete'}),
                             denominator_note='accepted_outcomes_bound_to_this_original_request_environment_only',
                             logit_speaker_macro_mean=group['logit']['primary_target_minus_random']['speaker_macro_mean'],
                             probability_pp_speaker_macro_mean=group['probability_pp']['primary_target_minus_random']['speaker_macro_mean'],
                             numeric_environment_equivalence_verified=False))
    return dict(rows=rows, coverage=coverage, runtimes=runtimes,
                negative_primary_cases=[r for r in rows if r['primary_logit_negative'] is True],
                negative_probability_pp_cases=[r for r in rows if r['probability_pp_negative'] is True],
                opposite_sign_cases=[r for r in rows if r['opposite_logit_probability_sign'] is True],
                excluded_cases=[r for r in rows if r['status'] in QUALITY + ELIGIBILITY],
                failed_cases=[r for r in rows if r['status'] in FAILED],
                unexecuted_cases=[r for r in rows if r['status'] == 'not_executed'])


def _dump_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def _dump_csv(path, rows, fieldnames):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _readme(snapshot, display, manifest_sha256):
    train = next(r for r in display['coverage'] if r['partition'] == 'train' and r['dimension'] == 'partition')
    val = next(r for r in display['coverage'] if r['partition'] == 'val' and r['dimension'] == 'partition')
    impossible = [r for r in display['coverage'] if r['gate_unreachable_from_remaining'] is True]
    lines = ['# 固定32例 V4 终态快照报告', '',
             f"train：processed {train['processed_n']}/24，其中 complete {train['complete']}、quality excluded {train['quality_excluded']}、eligibility excluded {train['eligibility_excluded']}、执行/绑定失败 {train['execution_or_binding_failure']}；尚无 accepted terminal {train['unexecuted']}。", '',
             f"val：processed {val['processed_n']}/8，未执行 {val['unexecuted']}/8；只显示覆盖状态，没有构造验证模型数值。", '',
             'processed 只指已有登记终态（complete、质量/可匹配资格排除或执行/绑定失败）；不表示每例都跑完全部干预。unexecuted 指本快照尚无 accepted terminal，不证明物理零次前向。', '',
             '## 冻结覆盖门槛', '',
             '原门槛固定为 train complete ≥20、每位 train speaker ≥3、每个固定类别 ≥4。上界假设所有剩余未执行例都 complete；已登记排除不补零、不改为完整结果。覆盖条件不能授权 val 执行。', '',
             '| 组 | complete | 尚无终态 | 最乐观上界 | 原门槛 | 剩余不可达 |', '|---|---:|---:|---:|---:|---|']
    for row in display['coverage']:
        if row['partition'] == 'train':
            lines.append(f"| {row['dimension']}:{row['group']} | {row['complete']} | {row['unexecuted']} | {row['optimistic_complete_upper_bound']} | {row['required_complete']} | {row['gate_unreachable_from_remaining']} |")
    lines += ['', f"当前存在 {len(impossible)} 项剩余不可达条件；原 coverage_conditions_met={snapshot['statistics']['progression_gate']['coverage_conditions_met']}。", '',
              '## 完整案例的固定类别干预比较', '',
              '主终点是固定真类 target−random logit-drop difference；补充终点是同一案例的概率下降差，单位 pp。正值表示 target 窗的下降大于匹配随机窗。每个负值仍是 complete 结果，两个终点严格异号单列；零不算异号。两图中的状态与点来自全部原32行，没有按好坏筛选。', '',
              f"主终点 logit 负值 {len(display['negative_primary_cases'])} 例；补充概率 pp 负值 {len(display['negative_probability_pp_cases'])} 例；logit/pp 严格异号 {len(display['opposite_sign_cases'])} 例；质量/资格排除 {len(display['excluded_cases'])} 例。", '',
              'complete_case_paired_effects.png：同一案例在两个单位面板保留相同 speaker/class 位置；颜色表示固定类别，形状表示原请求解释器版本。菱形仅表示该 speaker 所有完整案例的合并描述均值。没有 val 效应点。', '',
              '## 原请求运行环境分层', '',
              '| 原请求环境 | accepted outcomes | complete | quality/eligibility excluded | failure | speaker宏均值 logit | speaker宏均值 pp |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for row in display['runtimes']:
        lines.append(f"| {row['runtime']} | {row['accepted_outcome_n']} | {row['complete']} | {row['quality_excluded'] + row['eligibility_excluded']} | {row['execution_or_binding_failure']} | {row['logit_speaker_macro_mean']} | {row['probability_pp_speaker_macro_mean']} |")
    train_saved = snapshot['statistics']['partitions']['train']
    lines += ['', '工程首例未知环境保持 unknown；磁盘当前 exe 摘要不代替历史进程 image。空组均值保留 null（上表 None），不是零效应。跨环境数值等价未核验，各环境组不作可比性或优劣结论。', '',
              f"整体只作 combined descriptive：train speaker宏均值 logit={train_saved['logit']['primary_target_minus_random']['speaker_macro_mean']}；概率={train_saved['probability_pp']['primary_target_minus_random']['speaker_macro_mean']} pp。它们条件于数值合格、正支持、可匹配且执行完整的子集，不能代表被排除样本或总体。", '',
              'all32_case_rows.csv 保留全部32行；negative_primary_cases.csv、negative_probability_pp_cases.csv、opposite_logit_probability_sign_cases.csv、excluded_cases.csv、failed_cases.csv、unexecuted_cases.csv 保留原标识、原因、状态、单位和空值。coverage.csv 与 runtime_strata.csv 为纯元数据描述。failure_history.json 原样保存 unknown/null、历史失败和有据修复，不把未知次数填零。', '',
              '原统计真实性标记仍为 False；本报告只读取闭合摘要元数据。无模型/科学 reader 重跑，无数组/媒体/权重读取，无 CI、p 值、显著性、排序/IG/faithfulness、AV 或形式化证明。没有新增 val 授权，也未声称整项研究完成。', '',
              f'输入 summary source SHA256：`{SUMMARY_SOURCE_PIN}`。', f'外部固定输入 manifest SHA256：`{manifest_sha256}`。',
              '完整输入快照存于 source_summary/，包括原 manifest 和历史证明文本；本次派生文件由 manifest.json 逐项记录大小与 SHA256。', '']
    return '\n'.join(lines)


def _render(output, snapshot, display):
    # Lazy import after all input validation. No renderer is invoked by metadata tests.
    config = output / '.matplotlib'
    config.mkdir()
    os.environ['MPLCONFIGDIR'] = str(config)
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    matplotlib.rcParams['font.family'] = 'DejaVu Sans'
    colours = dict(complete='#238b45', quality_excluded='#fdae61', eligibility_excluded='#d95f02',
                   execution_or_binding_failure='#b2182b', unexecuted='#d9d9d9')
    labels = dict(complete='Complete', quality_excluded='Quality excluded', eligibility_excluded='Eligibility excluded',
                  execution_or_binding_failure='Execution/binding failure', unexecuted='No accepted terminal')
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6), layout='constrained')
    try:
        for column, partition in enumerate(('train', 'val')):
            for line, dimension in enumerate(('speaker', 'target_class')):
                ax = axes[line, column]
                groups = [r for r in display['coverage'] if r['partition'] == partition and r['dimension'] == dimension]
                bottom = [0] * len(groups)
                for category in CATEGORIES:
                    heights = [r[category] for r in groups]
                    ax.bar(range(len(groups)), heights, bottom=bottom, color=colours[category], label=labels[category], width=.7)
                    for i, (height, base) in enumerate(zip(heights, bottom)):
                        if height:
                            ax.text(i, base + height / 2, str(height), ha='center', va='center', fontsize=9)
                    bottom = [a + b for a, b in zip(bottom, heights)]
                ax.set_xticks(range(len(groups)), [r['group'] for r in groups])
                ax.set_ylim(0, max(r['selected_n'] for r in groups) + .7)
                ax.set_yticks(range(max(r['selected_n'] for r in groups) + 1))
                ax.set_ylabel('Original selected cases (count)')
                ax.set_title(f"{partition.upper()}: by {dimension.replace('_', ' ')}")
                ax.spines[['top', 'right']].set_visible(False)
        axes[0, 0].legend(loc='upper center', bbox_to_anchor=(1.08, 1.36), ncol=3, frameon=False, fontsize=8)
        total = next(r for r in display['coverage'] if r['dimension'] == 'partition' and r['partition'] == 'train')
        fig.suptitle(f"Frozen32 | train processed {total['processed_n']}/24, complete {total['complete']}/24 | val 0/8 processed\n"
                     f"Original train gate: total20 / each speaker3 / each class4; optimistic total {total['optimistic_complete_upper_bound']}/20",
                     fontsize=12)
        fig.savefig(output / 'coverage_and_quality.png', dpi=180)
    finally:
        plt.close(fig)
    class_colours = dict(zip(CLASSES, ('#377eb8', '#e66101', '#4daf4a', '#984ea3')))
    markers = dict(b8='o', **{'17': 's', '6226': '^'}, engineering_unknown='X')
    offsets = dict(zip(CLASSES, (-.21, -.07, .07, .21)))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, layout='constrained')
    try:
        for ax, metric, field, title, ylabel in zip(axes, ('logit', 'probability_pp'), (LOGIT_FIELDS[3], PP_FIELDS[3]),
                ('Primary: fixed-target logit', 'Supplementary: same-case probability'),
                ('Target - random logit-drop difference', 'Target - random probability-drop difference (pp)')):
            ax.axhline(0, color='0.5', linewidth=.8, zorder=0)
            for row in display['rows']:
                if row['partition'] == 'train' and row['status'] == 'complete':
                    x = SPEAKERS['train'].index(row['speaker']) + offsets[row['target_class']]
                    ax.scatter([x], [row[field]], color=class_colours[row['target_class']], marker=markers[row['runtime']], s=48, zorder=3)
            groups = snapshot['statistics']['partitions']['train'][metric]['speakers']
            for i, group in enumerate(groups):
                if group['primary_target_minus_random_mean'] is not None:
                    ax.scatter([i], [group['primary_target_minus_random_mean']], marker='D', facecolors='none', edgecolors='black', s=52, zorder=4)
            ax.set_xticks(range(6), [f"{g['speaker']}\n{g['complete_n']}/4 complete" for g in groups])
            ax.set_xlabel('Original train speaker (all six retained)')
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(axis='y', color='0.9', linewidth=.6)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
        class_legend = [Line2D([0], [0], marker='o', color='none', markerfacecolor=class_colours[c], markeredgecolor=class_colours[c], label=c) for c in CLASSES]
        runtime_legend = [Line2D([0], [0], marker=marker, color='none', markerfacecolor='0.3', markeredgecolor='0.3', label=runtime) for runtime, marker in markers.items()]
        runtime_legend.append(Line2D([0], [0], marker='D', color='none', markerfacecolor='none', markeredgecolor='black', label='combined descriptive speaker mean'))
        axes[0].legend(handles=class_legend, title='Fixed target class', ncol=4, fontsize=8, loc='upper left', frameon=False)
        axes[1].legend(handles=runtime_legend, title='Original request runtime', ncol=2, fontsize=8, loc='upper left', frameon=False)
        fig.suptitle('Same complete cases in both unit panels | negative effects retained | val unexecuted\n'
                     'Conditional combined description; runtime equivalence unverified; no CI or p-values', fontsize=11)
        fig.savefig(output / 'complete_case_paired_effects.png', dpi=180)
    finally:
        plt.close(fig)
    return matplotlib.__version__


def export_endpoint_cohort_terminal_report(summary_directory, output_directory, *, expected_summary_manifest_sha256):
    """Validate one real pinned V4 snapshot, then export two figures and metadata."""
    source, blobs, snapshot = _load_snapshot(summary_directory, expected_summary_manifest_sha256)
    display = describe_snapshot(snapshot)
    output = Path(output_directory).resolve()
    _require(not output.exists() and not output.is_relative_to(source) and not source.is_relative_to(output), 'New disjoint report directory required')
    output.mkdir(parents=True)
    version = _render(output, snapshot, display)
    columns = list(display['rows'][0])
    for name, rows in (('all32_case_rows', display['rows']), ('negative_primary_cases', display['negative_primary_cases']),
                       ('negative_probability_pp_cases', display['negative_probability_pp_cases']),
                       ('opposite_logit_probability_sign_cases', display['opposite_sign_cases']), ('excluded_cases', display['excluded_cases']),
                       ('failed_cases', display['failed_cases']), ('unexecuted_cases', display['unexecuted_cases'])):
        _dump_csv(output / (name + '.csv'), rows, columns)
    _dump_csv(output / 'coverage.csv', display['coverage'], list(display['coverage'][0]))
    _dump_csv(output / 'runtime_strata.csv', display['runtimes'], list(display['runtimes'][0]))
    _dump_json(output / 'failure_history.json', {k: snapshot['outer'][k] for k in ('failure_history', 'resolved_infrastructure_failures', 'failures', 'execution_environment_revisions')})
    (output / 'README.md').write_text(_readme(snapshot, display, expected_summary_manifest_sha256), encoding='utf-8')
    evidence = output / 'source_summary'
    for name, raw in blobs.items():
        target = evidence / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(raw)
    report = dict(schema_version=1, work_package='ENDPOINT-COHORT-TERMINAL-REPORT-V4',
                  source_sha256=_sha_bytes(Path(__file__).read_bytes()), summary_source_sha256=SUMMARY_SOURCE_PIN,
                  source_summary_manifest_sha256=expected_summary_manifest_sha256,
                  source_event_count=snapshot['outer']['event_count'], source_last_event_sha256=snapshot['outer']['last_event_sha256'],
                  partitions={p: snapshot['statistics']['partitions'][p] for p in ('train', 'val')},
                  coverage=display['coverage'], runtime_strata=display['runtimes'],
                  negative_primary_case_ids=[r['case_id'] for r in display['negative_primary_cases']],
                  negative_probability_pp_case_ids=[r['case_id'] for r in display['negative_probability_pp_cases']],
                  opposite_sign_case_ids=[r['case_id'] for r in display['opposite_sign_cases']],
                  original_gate=snapshot['statistics']['progression_gate'], matplotlib_version=version,
                  figures=['coverage_and_quality.png', 'complete_case_paired_effects.png'], all_figures_closed=True,
                  overall_statistics_are_combined_descriptive_only=True, numeric_environment_equivalence_verified=False,
                  missing_or_failed_effects_imputed=False, statistical_authenticity_preserved_false=True,
                  model_calls=0, actual_reader_calls=0, case_array_media_or_weight_reads=0,
                  validation_execution_authorized=False, confidence_intervals=None, p_values=None,
                  ranking_IG_faithfulness_AV_or_formal_certificate=False, whole_research_complete=False)
    _dump_json(output / 'report.json', report)
    _, checked, _ = _load_snapshot(source, expected_summary_manifest_sha256)
    _require(checked == blobs, 'Frozen metadata source changed during export')
    files = {p.relative_to(output).as_posix(): dict(bytes=p.stat().st_size, sha256=_sha_bytes(p.read_bytes()))
             for p in sorted(output.rglob('*')) if p.is_file()}
    _dump_json(output / 'manifest.json', dict(schema_version=1, files=files))
    return dict(directory=str(output), manifest_sha256=_sha_bytes((output / 'manifest.json').read_bytes()),
                report_source_sha256=report['source_sha256'], summary_manifest_sha256=expected_summary_manifest_sha256,
                figures=report['figures'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary-directory', required=True)
    parser.add_argument('--output-directory', required=True)
    parser.add_argument('--expected-summary-manifest-sha256', required=True)
    args = parser.parse_args(argv)
    print(json.dumps(export_endpoint_cohort_terminal_report(args.summary_directory, args.output_directory,
          expected_summary_manifest_sha256=args.expected_summary_manifest_sha256)))


if __name__ == '__main__':
    main()
