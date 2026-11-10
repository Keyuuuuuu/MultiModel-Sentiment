"""Independent float64 readback of the recorded A000 pooling and head."""

import argparse
from binascii import crc32
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL_SHA = 'e4a3656501b3f3352b3faefdc977114a1ac9330d2023f17f459934ec4dc00376'
EXTRACTION_SHA = 'd622f784e7b0f89186e73c46d0c1816f9aac147dfefd8fe66fe4577ac27afa7f'
WEIGHTS_SHA = '2fc734a983290028eee4a321739ebd2dc67da3e57a6066348a2a431f2df59ab3'
PRIMARY_SHA = '7583773436a91dd086fe681728fc0c7415ad0d679a310242122b0b033e7bf383'
ORDER = ('original', 'identity', 'target_zero', 'low_zero', 'random_zero')
PARAMS = {
    'classifier.0.weight': (512, 2048), 'classifier.0.bias': (512,),
    'classifier.1.weight': (512,), 'classifier.1.bias': (512,),
    'classifier.4.weight': (4, 512), 'classifier.4.bias': (4,),
}
SQRT_TWO = math.sqrt(2.0)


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


def sibling_pin(directory, manifest, relative):
    return dict(manifest['files'][relative], path=(directory / relative).relative_to(ROOT).as_posix())


def protocol_and_parent():
    raw = (HERE / 'protocol_R1.json').read_bytes()
    require(sha(raw) == PROTOCOL_SHA, 'Sealed A000 head protocol differs')
    protocol = json.loads(raw)
    require(protocol['classes'] == ['ang', 'hap', 'neu', 'sad'] and protocol['conditions'] == list(ORDER)
            and protocol['group_comparison']['roles'] == list(ORDER[2:])
            and protocol['group_comparison']['orientation'] == 'original minus edited fixed-class logit'
            and protocol['parameters'] == {key: list(dims) for key, dims in PARAMS.items()}
            and protocol['pooling']['sequence_channels'] == 1024 and protocol['pooling']['groups'] == ['mean', 'std']
            and protocol['classifier']['gelu_approximation'] == 'none' and protocol['classifier']['dropout'] == 'eval identity',
            'Sealed A000 pooling, head or group semantics differ')
    parent = protocol['parent']
    config = json.loads(read_pin(dict(path=parent['fit_config_path'], sha256=parent['fit_config_sha256'])))
    readiness = json.loads(read_pin(dict(path=parent['parent_readiness_path'], sha256=parent['parent_readiness_sha256'])))
    require(config['model']['variant'] == 'a0' and config['model']['branch'] == 'audio'
            and config['model']['sample_rate'] == 16000 and readiness['run_id'] == parent['run_id']
            and readiness['checkpoint_bytes'] == parent['checkpoint_bytes']
            and readiness['checkpoint_sha256'] == parent['checkpoint_sha256']
            and readiness['checkpoint_original_stream_sha_verified'] is True,
            'Archived A000 config or checkpoint readiness identity differs')
    return protocol


def load_weights(protocol):
    extraction_raw = (HERE / 'head_extraction_R1.json').read_bytes()
    require(sha(extraction_raw) == EXTRACTION_SHA, 'Sealed head extraction receipt differs')
    receipt = json.loads(extraction_raw)
    parent = protocol['parent']
    require(receipt['protocol_sha256'] == PROTOCOL_SHA
            and receipt['status'] == 'selective_head_storages_verified'
            and receipt['parent_run_id'] == parent['run_id'] and receipt['parent_checkpoint_sha256'] == parent['checkpoint_sha256']
            and receipt['model_source']['sha256'] == parent['model_source_sha256']
            and receipt['parameter_tensors_materialized'] == len(PARAMS) == 6
            and receipt['materialized_parameter_bytes'] == 4_208_656
            and set(receipt['tensors']) == set(PARAMS)
            and receipt['backbone_storage_members_materialized'] == receipt['torch_load_calls'] == 0,
            'Bound six-parameter extraction identity differs')
    weight_path = HERE / 'head_weights_R1.npz'
    pin = dict(path=weight_path.relative_to(ROOT).as_posix(), sha256=WEIGHTS_SHA, bytes=receipt['weights_npz_bytes'])
    require(pin['path'] == receipt['weights_npz_path'] and pin['sha256'] == receipt['weights_npz_sha256'],
            'Exact weight export path or SHA differs')
    raw = read_pin(pin)
    require(0 < len(raw) <= 4_300_000, 'Head weight export exceeds its bounded shape')
    weights = {}
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        require(set(archive.files) == set(PARAMS), 'Head weight archive does not contain the exact six parameters')
        for key, dims in PARAMS.items():
            values = archive[key]
            record = receipt['tensors'][key]
            parameter_raw = values.tobytes(order='C')
            require(values.dtype == np.dtype('<f4') and values.shape == dims and np.isfinite(values).all()
                    and record['shape'] == list(dims) and record['dtype'] == 'float32'
                    and len(parameter_raw) == record['bytes'] and sha(parameter_raw) == record['sha256']
                    and f'{crc32(parameter_raw):08x}' == record['source_member_crc32'], f'Parameter bytes differ: {key}')
            weights[key] = values.astype(np.float64)
    return weights, dict(pin, bytes=len(raw)), sha(extraction_raw)


def source_case(registered, parent):
    layer_time = json.loads(read_pin(dict(path=registered['layer_time_path'], sha256=registered['layer_time_sha256'])))
    source = layer_time['source_inputs']
    require(layer_time['case_id'] == registered['case_id'] and layer_time['parent_run_id'] == parent['run_id']
            and layer_time['checkpoint_sha256'] == parent['checkpoint_sha256'] and layer_time['sample_rate'] == 16000
            and source['frozen_model_source']['sha256'] == parent['model_source_sha256'],
            'Saved case, source or A000 parent differs')
    read_pin(source['frozen_model_source'])
    case_manifest = json.loads(read_pin(source['actual_case']))
    directory = (ROOT / source['actual_case']['path']).parent
    report_name = 'phase_b_report.json' if 'phase_b_report.json' in case_manifest['files'] else 'case_report.json'
    case_report = json.loads(read_pin(sibling_pin(directory, case_manifest, report_name)))
    actual = case_report['parent_binding']
    require(case_report['actual_trained_parent_bound'] is True and case_report['controls_executed'] is True
            and case_report['partition'] == 'train' and case_report['sample_id'] == layer_time['sample_id']
            and case_report.get('fixed_target_class', case_report.get('target_class')) == registered['target_class']
            and case_report.get('fixed_target_index', case_report.get('target_index')) == registered['target_index']
            and actual['run_id'] == parent['run_id'] and actual['config_sha256'] == parent['fit_config_sha256']
            and actual['checkpoint_sha256'] == parent['checkpoint_sha256'] and actual['synthetic'] is False,
            'Actual saved train-case parent lineage differs')
    control_pin = sibling_pin(directory, case_manifest, 'controls/manifest.json')
    controls = json.loads(read_pin(control_pin))
    require(case_report['controls_manifest_sha256'] == control_pin['sha256']
            and source['controls_report'] == sibling_pin(directory, case_manifest, 'controls/report.json'),
            'Source case controls differ from the frozen manifest')
    report = json.loads(read_pin(source['controls_report']))
    require(report['case_id'] == registered['case_id'] and report['fixed_target_index'] == registered['target_index']
            and report['identity_all_saved_tensors_exact'] is True and len(report['conditions']) == len(ORDER)
            and len(layer_time['conditions']) == len(ORDER), 'Controls case or identity evidence differs')
    return layer_time, directory, case_manifest, controls, report


def read_condition(directory, case_manifest, controls, condition, record, display):
    npz = condition['npz']
    name = record['npz_file']
    expected = sibling_pin(directory, case_manifest, 'controls/' + name)
    require(npz == expected == display['npz'] and npz['sha256'] == record['npz_sha256']
            and controls['files'][name] == {key: npz[key] for key in ('bytes', 'sha256')}
            and 0 < npz['bytes'] <= 3 * 1024**2, 'Saved sequence archive pin differs')
    observation = condition['observation']
    observation_name = f'observation_{record["index"] + 1:02d}.json'
    require(observation == display['observation'] == sibling_pin(directory, case_manifest, 'controls/' + observation_name)
            and controls['files'][observation_name] == {key: observation[key] for key in ('bytes', 'sha256')}
            and json.loads(read_pin(observation)) == record, 'Saved observation differs')
    with np.load(BytesIO(read_pin(npz)), allow_pickle=False) as archive:
        sequence, mask, logits = (archive[name] for name in ('sequence', 'mask', 'logits'))
        require(sequence.dtype == np.dtype('<f4') and sequence.ndim == 3 and sequence.shape[0] == 1
                and sequence.shape[-1] == 1024 and 0 < sequence.shape[1] <= 149
                and mask.dtype == np.bool_ and mask.shape == sequence.shape[:2] and mask.any()
                and logits.dtype == np.dtype('<f4') and logits.shape == (1, 4)
                and np.isfinite(sequence[mask]).all() and np.isfinite(logits).all(), 'Invalid saved sequence, mask or logits')
        for key, value in zip(('sequence', 'mask', 'logits'), (sequence, mask, logits), strict=True):
            tensor = record['tensor_records'][key]
            require(tensor['shape'] == list(value.shape) and tensor['sha256'] == sha(value.tobytes(order='C')),
                    f'Saved tensor bytes differ: {key}')
        require(sha(mask.tobytes(order='C')) == condition['feature_mask_sha256']
                and logits[0].tolist() == record['logits'] == display['saved_logits'], 'Actual valid mask or saved logits differ')
    return sequence[mask].astype(np.float64), mask.tobytes(order='C'), logits[0].tolist()


def masked_statistics(valid, floor):
    mean = valid.mean(axis=0, dtype=np.float64)
    centered = valid - mean
    variance = np.square(centered).mean(axis=0, dtype=np.float64)
    return mean, np.sqrt(np.maximum(variance, floor))


def classify(mean, std, weights, epsilon):
    pooled = np.concatenate((mean, std))
    hidden = np.sum(weights['classifier.0.weight'] * pooled, axis=1, dtype=np.float64) + weights['classifier.0.bias']
    average = math.fsum(hidden) / len(hidden)
    centered = hidden - average
    variance = math.fsum(value * value for value in centered) / len(hidden)
    norm = (centered / math.sqrt(variance + epsilon)) * weights['classifier.1.weight'] + weights['classifier.1.bias']
    gelu = np.array([0.5 * value * (1 + math.erf(value / SQRT_TWO)) for value in norm], dtype=np.float64)
    result = np.sum(weights['classifier.4.weight'] * gelu, axis=1, dtype=np.float64) + weights['classifier.4.bias']
    require(np.isfinite(result).all(), 'Nonfinite independent classifier output')
    return result.tolist()


def compare(expected, recorded, tolerance, label):
    require(type(recorded) in (float, int) and math.isfinite(recorded), f'Nonfinite or invalid {label}')
    delta = abs(expected - recorded)
    require(delta <= tolerance['absolute'] + tolerance['relative'] * abs(expected), f'Mismatch for {label}: {delta}')
    return delta


def corners_to_groups(corners):
    base, m, s, edited = (corners[key] for key in ('original', 'replaced_mean', 'replaced_std', 'edited'))
    drop = base - edited
    mean = ((base - m) + (s - edited)) / 2.0
    std = ((base - s) + (m - edited)) / 2.0
    return dict(replayed_logit_drop=drop, mean_component=mean, std_component=std, residual=drop - (mean + std))


def verify_group(group, condition, pool, ordinary, observed, weights, target, protocol):
    require(group['path'] == condition and set(group['corners']) == {'original', 'replaced_mean', 'replaced_std', 'edited'},
            'Group condition or corners differ')
    independent_tolerance = protocol['independent_float64_tolerance']
    exact_tolerance = dict(absolute=protocol['group_comparison']['absolute_additivity_tolerance'], relative=0.0)
    base_mean, base_std = pool['original']
    edit_mean, edit_std = pool[condition]
    epsilon = protocol['classifier']['layer_norm_epsilon']
    independent = dict(original=ordinary['original']['independent_logits'][target],
                       replaced_mean=classify(edit_mean, base_std, weights, epsilon)[target],
                       replaced_std=classify(base_mean, edit_std, weights, epsilon)[target],
                       edited=ordinary[condition]['independent_logits'][target])
    primary = group['corners']
    for key, role in (('original', 'original'), ('edited', condition)):
        require(primary[key] == observed[role]['replayed_logits'][target], 'Actual group endpoint differs from replay')
    errors = {key: compare(value, primary[key], independent_tolerance, f'{condition} {key} corner')
              for key, value in independent.items()}
    saved_drop = ordinary['original']['saved_logits'][target] - ordinary[condition]['saved_logits'][target]
    compare(saved_drop, group['observed_saved_logit_drop'], exact_tolerance, f'{condition} original saved drop')
    primary_formula = corners_to_groups(primary)
    for key, value in primary_formula.items():
        compare(value, group[key], exact_tolerance, f'{condition} primary {key}')
    group_reduction = corners_to_groups(independent)
    component_errors = {key: compare(value, group[key], independent_tolerance, f'{condition} independent {key}')
                        for key, value in group_reduction.items() if key != 'residual'}
    require(abs(group_reduction['residual']) <= exact_tolerance['absolute']
            and abs(group['residual']) <= exact_tolerance['absolute'], 'Group sum does not close to the signed drop')
    return dict(path=condition, independent_corners=independent, primary_corners=primary, absolute_corner_errors=errors,
                independent_groups=group_reduction, absolute_group_errors=component_errors,
                observed_saved_logit_drop=saved_drop, primary_additivity_residual=group['residual'])


def verify_case(registered, observed, protocol, weights):
    layer_time, directory, case_manifest, controls, report = source_case(registered, protocol['parent'])
    require(observed['case_id'] == registered['case_id'] and observed['sample_id'] == layer_time['sample_id']
            and observed['target_index'] == registered['target_index'] and observed['target_class'] == registered['target_class']
            and len(observed['conditions']) == len(ORDER) and len(observed['groups']) == 3, 'Primary case identity differs')
    require(observed['layer_time']['path'] == registered['layer_time_path']
            and observed['layer_time']['sha256'] == registered['layer_time_sha256']
            and observed['model_source'] == layer_time['source_inputs']['frozen_model_source'],
            'Primary source role pins differ')
    ordinary, pool, saved_mask = {}, {}, None
    actual_conditions = {}
    for role, condition, record, display in zip(ORDER, layer_time['conditions'], report['conditions'],
                                                 observed['conditions'], strict=True):
        require(role == condition['path'] == record['condition'] == display['path'], 'Saved condition order differs')
        valid, mask, saved = read_condition(directory, case_manifest, controls, condition, record, display)
        if saved_mask is None:
            saved_mask = mask
        require(mask == saved_mask and len(display['replayed_logits']) == 4, 'Condition changed the validity mask or class axis')
        pooled = masked_statistics(valid, protocol['pooling']['variance_clamp_min'])
        pool[role] = pooled
        actual_conditions[role] = display
        independent = classify(*pooled, weights, protocol['classifier']['layer_norm_epsilon'])
        tolerance = protocol['independent_float64_tolerance']
        vs_saved = [compare(value, original, tolerance, f'{role} class {index} saved')
                    for index, (value, original) in enumerate(zip(independent, saved, strict=True))]
        vs_primary = [compare(value, replayed, tolerance, f'{role} class {index} primary')
                      for index, (value, replayed) in enumerate(zip(independent, display['replayed_logits'], strict=True))]
        primary_saved = [compare(original, replayed, protocol['replay_tolerance'], f'{role} actual replay class {index}')
                         for index, (original, replayed) in enumerate(zip(saved, display['replayed_logits'], strict=True))]
        compare(max(primary_saved), display['max_abs_error'], dict(absolute=1e-12, relative=0), f'{role} replay error summary')
        for key in ('pooled_sha256', 'mean_sha256', 'std_sha256'):
            require(re.fullmatch('[a-f0-9]{64}', display[key]) is not None, f'Invalid primary pooled tensor hash {key}')
        ordinary[role] = dict(path=role, npz=condition['npz'], valid_tokens=valid.shape[0],
                              independent_logits=independent, saved_logits=saved, primary_logits=display['replayed_logits'],
                              absolute_errors_vs_saved=vs_saved, absolute_errors_vs_primary=vs_primary)
    require(ordinary['original']['npz']['sha256'] == ordinary['identity']['npz']['sha256']
            and ordinary['original']['independent_logits'] == ordinary['identity']['independent_logits']
            and all(actual_conditions['original'][key] == actual_conditions['identity'][key]
                    for key in ('pooled_sha256', 'mean_sha256', 'std_sha256', 'replayed_logits')),
            'Original and identity outcomes differ')
    groups = [verify_group(group, role, pool, ordinary, actual_conditions, weights, registered['target_index'], protocol)
              for role, group in zip(ORDER[2:], observed['groups'], strict=True)]
    return dict(case_id=registered['case_id'], sample_id=layer_time['sample_id'], target_index=registered['target_index'],
                target_class=registered['target_class'], conditions=list(ordinary.values()), groups=groups)


def summarize(cases):
    conditions = [condition for case in cases for condition in case['conditions']]
    groups = [group for case in cases for group in case['groups']]
    return dict(cases=len(cases), ordinary_conditions=len(conditions), ordinary_class_logits=4 * len(conditions),
                hybrid_target_logits=2 * len(groups), group_decompositions=len(groups),
                max_abs_ordinary_vs_saved=max(value for condition in conditions for value in condition['absolute_errors_vs_saved']),
                max_abs_ordinary_vs_primary=max(value for condition in conditions for value in condition['absolute_errors_vs_primary']),
                max_abs_hybrid_vs_primary=max(group['absolute_corner_errors'][key] for group in groups
                                              for key in ('replaced_mean', 'replaced_std')),
                max_abs_component_vs_primary=max(group['absolute_group_errors'][key] for group in groups
                                                 for key in ('mean_component', 'std_component')),
                max_abs_additivity_residual=max(max(abs(group['independent_groups']['residual']),
                                                    abs(group['primary_additivity_residual'])) for group in groups))


def build():
    protocol = protocol_and_parent()
    weights, weight_pin, extraction_sha = load_weights(protocol)
    primary_raw = (HERE / 'head_readback_R1.json').read_bytes()
    require(sha(primary_raw) == PRIMARY_SHA, 'Sealed primary A000 head report differs')
    primary = json.loads(primary_raw)
    parent = protocol['parent']
    require(primary['protocol_sha256'] == PROTOCOL_SHA and primary['parent_run_id'] == parent['run_id']
            and primary['checkpoint_sha256'] == parent['checkpoint_sha256'] and primary['classes'] == protocol['classes']
            and primary['primary_head_forwards'] == protocol['limits']['primary_head_forwards'] == 22
            and primary['scope'] == protocol['group_comparison']['scope'], 'Primary protocol or parent differs')
    require(primary['parameters'] == weight_pin
            and primary['extraction_receipt']['path'] == (HERE / 'head_extraction_R1.json').relative_to(ROOT).as_posix()
            and primary['extraction_receipt']['sha256'] == extraction_sha, 'Primary parameter extraction pin differs')
    require(all(primary[key] == 0 for key in ('backbone_forwards', 'backward_calls', 'validation_tensor_reads', 'gpu_calls')),
            'Primary head replay execution scope differs')
    cases = [verify_case(registered, observed, protocol, weights)
             for registered, observed in zip(protocol['cases'], primary['cases'], strict=True)]
    summary = summarize(cases)
    require(summary['ordinary_conditions'] == protocol['limits']['saved_condition_npz_reads'] == 10
            and summary['hybrid_target_logits'] == 12, 'Independent readback count differs')
    return dict(schema_version=1, work_package=protocol['work_package'], protocol_sha256=PROTOCOL_SHA,
                primary_report_sha256=sha(primary_raw), extraction_receipt_sha256=extraction_sha,
                parameters=weight_pin, all_checks_passed=True, parent_run_id=parent['run_id'],
                parent_checkpoint_sha256=parent['checkpoint_sha256'], classes=protocol['classes'],
                cases=cases, summary=summary, tolerances=dict(logits=protocol['independent_float64_tolerance'],
                  additivity=protocol['group_comparison']['absolute_additivity_tolerance']),
                numeric_reference='float64 masked population statistics, affine LayerNorm, erf GELU, eval dropout identity',
                saved_condition_npz_reads=10, checkpoint_reads=0, backbone_forwards=0, backward_calls=0,
                torch_model_forwards=0, gpu_calls=0, validation_tensor_reads=0,
                scope=protocol['group_comparison']['scope'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Reproduce the sealed audit without writing')
    args = parser.parse_args()
    result = build()
    raw = (json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    path = HERE / 'independent_R1.json'
    if args.check:
        require(path.read_bytes() == raw, 'Independent A000 head readback differs')
    else:
        with path.open('xb') as stream:
            stream.write(raw)
    print(json.dumps(result['summary'], sort_keys=True))


if __name__ == '__main__':
    main()
