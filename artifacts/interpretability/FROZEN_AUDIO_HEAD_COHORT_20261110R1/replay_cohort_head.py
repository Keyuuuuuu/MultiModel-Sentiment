"""Reconstruct A000's classifier on the 15 previously untested saved train cases."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import runpy
from statistics import median
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SITE = ROOT / '.venv/Lib/site-packages'
OUTPUT = HERE / 'head_cohort_R1.json'
PROTOCOL_SHA = '63a42e3bbf4b9e692b2bd87f2cc2340fbbd8665af7ce1706787715accca70cfa'
HANDSHAKE = 'REGISTERED FROZEN AUDIO HEAD COHORT ' + PROTOCOL_SHA
ORDER = ('original', 'identity', 'target_zero', 'low_zero', 'random_zero')
ROLES = ORDER[2:]
ROW_KEYS = ('case_id', 'sample_id', 'partition', 'target_class', 'status')
SAVED = {'sequence': '<f4', 'mask': '?', 'logits': '<f4', 'module_02': '<f4'}
MAX_CAPTURE = 1024**2
JOB_SHA = '7cc5f042558541a08b7312ada6f068831e0b32681c9a963105cc3f29dd9dd815'
RESOURCE_SHA = '52c1c2a7b8a9852c9ce6570a4e939026852d265f142526e62d14072d423b0bc9'


def sha(data):
    return sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(pin):
    path = (ROOT / pin['path']).resolve(strict=True)
    relative = path.relative_to(ROOT).as_posix()
    size = path.stat().st_size
    require(relative == pin['path'] and 0 < size <= 8 * 1024**2 and pin.get('bytes', size) == size,
            f'Unexpected path/size: {relative}')
    raw = path.read_bytes()
    require(len(raw) == size and sha(raw) == pin['sha256'], f'Input SHA differs: {relative}')
    return raw, dict(path=relative, sha256=pin['sha256'], bytes=size)


def read_protocol():
    raw, pin = read(dict(path=(HERE / 'protocol_R1.json').relative_to(ROOT).as_posix(), sha256=PROTOCOL_SHA))
    plan = json.loads(raw)
    require(plan['condition_order'] == list(ORDER) and plan['edited_roles'] == list(ROLES), 'Frozen condition rules differ')
    return plan, pin


def validate_inputs(plan, np):
    raw_inputs, pins = {}, {}
    for name, spec in plan['inputs'].items():
        if name not in ('weights', 'extraction'):
            raw_inputs[name], pins[name] = read(spec)
    data = {name: json.loads(raw) for name, raw in raw_inputs.items() if pins[name]['path'].endswith('.json')}
    manifest = data['previous_manifest']['files']
    for name, spec in plan['inputs'].items():
        if (name.startswith('previous_') and name != 'previous_manifest') or name in ('weights', 'extraction'):
            member = manifest[Path(spec['path']).name]
            require(member['sha256'] == spec['sha256'] and (name not in pins or pins[name]['bytes'] == member['bytes']),
                    f'Old sealed head member differs: {name}')
    old, old_independent, prior_protocol = (data[name] for name in ('previous_head', 'previous_independent', 'previous_protocol'))
    spread, spread_independent = (data[name] for name in ('spread', 'spread_independent'))
    parent = prior_protocol['parent']
    require(spread_independent['primary_report_sha256'] == pins['spread']['sha256']
            and spread_independent['rows_reconciled'] is True
            and old_independent['primary_report_sha256'] == pins['previous_head']['sha256']
            and old_independent['all_checks_passed'] is True
            and old['protocol_sha256'] == old_independent['protocol_sha256'] == pins['previous_protocol']['sha256']
            and old['parent_run_id'] == old_independent['parent_run_id'] == spread['parent']['run_id'] == parent['run_id']
            and old['checkpoint_sha256'] == old_independent['parent_checkpoint_sha256']
            == spread['parent']['checkpoint_sha256'] == parent['checkpoint_sha256'], 'Frozen parent/readback chain differs')
    require(prior_protocol['conditions'] == list(ORDER) and prior_protocol['group_comparison']['roles'] == list(ROLES)
            and old['classes'] == old_independent['classes'] == prior_protocol['classes'] == ['ang', 'hap', 'neu', 'sad'],
            'Frozen head classes or conditions differ')
    helpers = runpy.run_path(str(ROOT / pins['previous_head_code']['path']))
    weights, pins['weights'], pins['extraction'] = helpers['read_weights'](prior_protocol, np)
    require(pins['weights'] == old['parameters'] and pins['extraction'] == old['extraction_receipt']
            and all(pins[name]['sha256'] == plan['inputs'][name]['sha256']
                    and pins[name]['bytes'] == manifest[Path(pins[name]['path']).name]['bytes']
                    for name in ('weights', 'extraction')), 'Classifier weight source differs')
    source = old['cases'][0]['model_source']
    require(all(case['model_source']['sha256'] == parent['model_source_sha256']
                and case['model_source']['bytes'] == source['bytes'] for case in old['cases']),
            'Frozen model definition differs')
    code, pins['model_source'] = read(source)
    return data, pins, helpers, weights, code


def read_saved(condition, independent, role, target_index, target_class, token_count, np, ledger, cap):
    require(condition['npz'] == independent['npz'] and condition['observation'] == independent['observation'],
            f'Independent sequence pins differ: {role}')
    obs = json.loads(read(condition['observation'])[0])
    require(obs['condition'] == role and obs['fixed_target_index'] == target_index
            and obs['fixed_target_class'] == target_class and obs['npz_sha256'] == condition['npz']['sha256'],
            f'Saved observation identity differs: {role}')
    require(ledger['saved_condition_npz_reads'] < cap, 'Saved condition NPZ read cap reached')
    ledger['saved_condition_npz_reads'] += 1
    raw, _ = read(condition['npz'])
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in SAVED}
    for key, dtype in SAVED.items():
        array, record = arrays[key], obs['tensor_records'][key]
        require(record == condition['tensor_records'][key] and list(array.shape) == record['shape']
                and array.dtype == np.dtype(dtype) and np.isfinite(array).all()
                and sha(array.tobytes()) == record['sha256'], f'Saved tensor differs: {role}/{key}')
    sequence, mask, logits, hook = (arrays[key] for key in SAVED)
    require(sequence.ndim == 3 and sequence.shape[0] == 1 and sequence.shape[2] == 1024
            and mask.shape == sequence.shape[:2] and 0 < token_count <= sequence.shape[1]
            and np.array_equal(mask[0], np.arange(sequence.shape[1]) < token_count), f'Unexpected valid sequence shape: {role}')
    require(logits.shape == hook.shape == (1, 4) and logits.tobytes() == hook.tobytes()
            and logits[0].tolist() == obs['logits'], f'Saved classifier hook differs: {role}')
    return sequence, mask, logits[0].tolist()


def new_case(row, other, result, prior, limits, pool, head, split_contrast, np, torch, ledger):
    target = result['target_index']
    spread = row['readback']
    independent = other['readback']
    require(spread['case_manifest'] == independent['case_manifest']
            and spread['token_count'] == independent['token_count'], 'Independent sequence membership differs')
    manifest = json.loads(read(spread['case_manifest'])[0])
    source_member = manifest['files']['source_before_execution/src/avemotion/models.py']
    require(source_member['sha256'] == prior['parent']['model_source_sha256'], 'Archived model definition differs')

    def forward(vector, kind):
        require(ledger['primary_head_forwards'] < limits['primary_head_forwards'], 'Classifier forward cap reached')
        ledger['primary_head_forwards'] += 1
        ledger[f'{kind}_head_forwards'] += 1
        scores = head(vector)[0]
        require(scores.shape == (4,) and scores.dtype == torch.float32 and bool(torch.isfinite(scores).all()),
                'Invalid reconstructed classifier logits')
        return scores.tolist()

    pooled, scores = {}, {}
    tolerance = prior['replay_tolerance']
    failed = []
    with torch.inference_mode():
        for role in ORDER:
            control = spread['conditions'][role]
            seq, mask, saved = read_saved(control, independent['conditions'][role], role, target, row['target_class'],
                                          spread['token_count'], np, ledger, limits['saved_condition_npz_reads'])
            vector = pool(torch.from_numpy(seq), torch.from_numpy(mask))
            require(vector.shape == (1, 2048) and vector.dtype == torch.float32 and bool(torch.isfinite(vector).all()),
                    f'Invalid pooled features: {role}')
            replayed = forward(vector, 'ordinary')
            errors = [abs(actual - expected) for actual, expected in zip(replayed, saved, strict=True)]
            within = all(error <= tolerance['absolute'] + tolerance['relative'] * abs(expected)
                         for error, expected in zip(errors, saved, strict=True))
            if not within:
                failed.append(role)
            values = vector.numpy()
            result['conditions'].append(dict(path=role, npz=control['npz'], observation=control['observation'],
                saved_logits=saved, replayed_logits=replayed, max_abs_error=max(errors), within_tolerance=within,
                pooled_sha256=sha(values.tobytes()), mean_sha256=sha(values[0, :1024].tobytes()),
                std_sha256=sha(values[0, 1024:].tobytes())))
            pooled[role], scores[role] = vector, replayed
        require(not failed, f'Replay tolerance missed: {failed}')
        require(torch.equal(pooled['identity'], pooled['original']) and scores['identity'] == scores['original'],
                'Identity condition did not reconstruct identically')
        observed = {condition['path']: condition['saved_logits'][target] for condition in result['conditions']}
        mean0, std0 = pooled['original'].split(1024, dim=1)
        for role in ROLES:
            mean1, std1 = pooled[role].split(1024, dim=1)
            mean_only = forward(torch.cat((mean1, std0), dim=1), 'hybrid')[target]
            std_only = forward(torch.cat((mean0, std1), dim=1), 'hybrid')[target]
            corners = dict(original=scores['original'][target], replaced_mean=mean_only, replaced_std=std_only,
                           edited=scores[role][target])
            mean, std, drop, residual = split_contrast(corners)
            require(abs(residual) <= prior['group_comparison']['absolute_additivity_tolerance'],
                    f'Group additivity tolerance missed: {role}')
            result['groups'].append(dict(path=role, corners=corners, observed_saved_logit_drop=observed['original'] - observed[role],
                                         replayed_logit_drop=drop, mean_component=mean, std_component=std, residual=residual))


def reuse_case(row, old, verified, target):
    for key in ('case_id', 'sample_id', 'target_class'):
        require(old[key] == verified[key] == row[key], f'Reused row identity differs: {key}')
    require(old['target_index'] == verified['target_index'] == target
            and [condition['path'] for condition in old['conditions']] == list(ORDER)
            and [group['path'] for group in old['groups']] == list(ROLES), 'Reused conditions differ')
    for item in old['conditions']:
        expected = row['readback']['conditions'][item['path']]
        require(item['npz'] == expected['npz'] and item['observation'] == expected['observation'],
                'Reused saved source pin differs from frozen spread')
    return dict(source_kind='sealed_previous', target_index=target, conditions=old['conditions'], groups=old['groups'],
                case_manifest=row['readback']['case_manifest'], layer_time=old['layer_time'])


def sign_counts(values):
    return dict(positive=sum(value > 0 for value in values), negative=sum(value < 0 for value in values),
                zero=sum(value == 0 for value in values))


def group_summary(groups):
    mean = [row['mean_component'] for row in groups]
    std = [row['std_component'] for row in groups]
    drop = [row['observed_saved_logit_drop'] for row in groups]
    pairs = list(zip(mean, std, strict=True))
    return dict(comparisons=len(groups), opposite_sign_count=sum(a < 0 < b or b < 0 < a for a, b in pairs),
                abs_mean_greater_count=sum(abs(a) > abs(b) for a, b in pairs),
                mean_sign_counts=sign_counts(mean), std_sign_counts=sign_counts(std),
                mean_component_median=median(mean) if mean else None, std_component_median=median(std) if std else None,
                observed_saved_logit_drop_median=median(drop) if drop else None)


def summarize(rows, membership, ledger):
    reused = [row['readback'] for row in rows if row['head_readback_status'] == 'reused_sealed']
    new = [row['readback'] for row in rows if row['head_readback_status'] == 'complete_new']
    failed = [row for row in rows if row['head_readback_status'] == 'failed']
    observations = [item for row in reused + new for item in row['conditions']]
    groups = [item for row in reused + new for item in row['groups']]
    return dict(total_rows=len(rows), train_total=membership['complete_train'] + membership['excluded_train'],
                train_complete=membership['complete_train'], train_excluded=membership['excluded_train'],
                val_withheld=membership['withheld_val'], reused_cases=len(reused), new_cases=len(new),
                new_failed_cases=len(failed), saved_conditions=len(observations),
                saved_logit_values_checked_new=ledger['ordinary_head_forwards'] * 4,
                max_saved_logit_absolute_error=max((item['max_abs_error'] for item in observations), default=None),
                max_additivity_residual=max((abs(item['residual']) for item in groups), default=None),
                by_role={role: group_summary([item for item in groups if item['path'] == role]) for role in ROLES},
                overall=group_summary(groups))


def replay(plan, pin, ledger):
    import numpy as np
    import torch

    started = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.set_default_dtype(torch.float32)
    data, pins, helpers, weights, code = validate_inputs(plan, np)
    prior = data['previous_protocol']
    parent = prior['parent']
    classes = prior['classes']
    runtime = data['previous_head']['cpu_runtime']
    require(torch.__version__ == runtime['torch_version'] and np.__version__ == runtime['numpy_version'],
            'Pinned CPU runtime versions differ')
    pool, head = helpers['load_head'](prior, code, weights, torch)
    split_contrast = helpers['split_contrast']
    old = {case['case_id']: case for case in data['previous_head']['cases']}
    old_independent = {case['case_id']: case for case in data['previous_independent']['cases']}
    require(set(old) == set(old_independent) == set(plan['reused_case_ids']) and len(old) == 2, 'Reused cohort differs')
    spread_rows = data['spread']['rows']
    membership = plan['expected_membership']
    counts = Counter((row['partition'], row['status']) for row in spread_rows)
    require(counts == {('train', 'complete'): membership['complete_train'],
                       ('train', 'excluded_quality_gate'): membership['excluded_train'],
                       ('val', 'withheld'): membership['withheld_val']}, 'Frozen membership differs')
    limits = plan['new_execution']
    require(membership['complete_train'] - len(old) == limits['cases']
            and limits['saved_condition_npz_reads'] == limits['cases'] * len(ORDER)
            and limits['hybrid_head_forwards'] == limits['cases'] * len(ROLES) * 2
            and limits['primary_head_forwards'] == limits['saved_condition_npz_reads'] + limits['hybrid_head_forwards'],
            'Registered call scope differs')
    rows = []
    for source, other in zip(spread_rows, data['spread_independent']['rows'], strict=True):
        require(all(source[key] == other[key] for key in ROW_KEYS), 'Independent row identity differs')
        row = {key: source[key] for key in (*ROW_KEYS, 'reason', 'link')}
        row.update(head_readback_status=None, readback=None)
        case_id = row['case_id']
        if row['status'] == 'complete':
            target = classes.index(row['target_class'])
            if case_id in old:
                row['readback'] = reuse_case(source, old[case_id], old_independent[case_id], target)
                row['head_readback_status'] = 'reused_sealed'
            else:
                evidence = dict(source_kind='new_head_replay', target_index=target, conditions=[], groups=[],
                                case_manifest=source['readback']['case_manifest'])
                row['readback'] = evidence
                try:
                    new_case(source, other, evidence, prior, limits, pool, head, split_contrast, np, torch, ledger)
                    row['head_readback_status'] = 'complete_new'
                except (KeyError, OSError, ValueError) as error:
                    evidence['failure'] = dict(error_type=type(error).__name__, reason=str(error))
                    row['head_readback_status'] = 'failed'
        else:
            require(source['readback'] is other['readback'] is None and case_id not in old, 'Incomplete row has replay evidence')
            row['reason_zh'] = source['reason_zh']
        rows.append(row)
    summary = summarize(rows, membership, ledger)
    if not summary['new_failed_cases']:
        require(summary['new_cases'] == limits['cases'] and summary['reused_cases'] == len(old)
                and summary['saved_logit_values_checked_new'] == limits['saved_logits']
                and all(ledger[key] == limits[key] for key in ('primary_head_forwards', 'hybrid_head_forwards', 'saved_condition_npz_reads')),
                'Completed call count differs')
    return dict(schema_version=1, work_package=plan['work_package'], protocol_sha256=PROTOCOL_SHA, protocol=pin,
                status='complete' if not summary['new_failed_cases'] else 'partial', parent_run_id=parent['run_id'],
                checkpoint_sha256=parent['checkpoint_sha256'], classes=classes, rows=rows, inputs=pins,
                parameters=pins['weights'], extraction_receipt=pins['extraction'], summary=summary,
                cpu_runtime=dict(torch_version=torch.__version__, numpy_version=np.__version__, threads=torch.get_num_threads(),
                    interop_threads=torch.get_num_interop_threads(), mkldnn_enabled=torch.backends.mkldnn.enabled,
                    worker_seconds=time.monotonic() - started), **ledger,
                checkpoint_reads=0, backbone_forwards=0, backward_calls=0, gpu_calls=0, validation_tensor_reads=0,
                scope=prior['group_comparison']['scope'])


def worker():
    require(sys.stdin.readline().strip() == HANDSHAKE, 'Missing registered head worker handshake')
    plan, pin = read_protocol()
    ledger = dict(primary_head_forwards=0, ordinary_head_forwards=0, hybrid_head_forwards=0, saved_condition_npz_reads=0)
    try:
        result = replay(plan, pin, ledger)
    except Exception as error:
        result = dict(schema_version=1, status='failed', protocol_sha256=pin['sha256'], error_type=type(error).__name__,
                      reason=str(error), **ledger, checkpoint_reads=0, backbone_forwards=0, backward_calls=0,
                      validation_tensor_reads=0, gpu_calls=0)
    print(json.dumps(result, allow_nan=False), flush=True)
    return int(result['status'] == 'failed')


def dispatch():
    require(not OUTPUT.exists(), 'The registered cohort head attempt already has a receipt')
    plan, pin = read_protocol()
    _, job_pin = read(dict(path='analysis/interpretability/windows_memory_job.py', sha256=JOB_SHA))
    _, resource_pin = read(dict(path='analysis/interpretability/endpoint_cohort_cpu_scope.py', sha256=RESOURCE_SHA))
    sys.path.insert(0, str(ROOT))
    from analysis.interpretability.endpoint_cohort_cpu_scope import probe
    from analysis.interpretability.windows_memory_job import WindowsMemoryJob

    budget = plan['new_execution']
    resources = probe(HERE)
    require(not resources['errors'] and min(resources['physical_available_bytes'], resources['system_commit_headroom_bytes'])
            >= budget['max_private_commit_bytes'], 'Insufficient bounded worker resources')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT), str(SITE))), PYTHONNOUSERSITE='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    process, job_receipt, released = None, None, False
    try:
        with WindowsMemoryJob(budget['max_private_commit_bytes']) as job:
            process = subprocess.Popen([str(Path(sys._base_executable)), '-B', str(Path(__file__).resolve()), '--child'],
                cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding='utf-8')
            job.assign(process)
            released = True
            stdout, stderr = process.communicate(HANDSHAKE + '\n', timeout=budget['max_worker_seconds'])
            job_receipt = job.observation()
            require(len(stdout) <= MAX_CAPTURE and len(stderr) <= MAX_CAPTURE, 'Unexpectedly large worker log')
            result = json.loads(stdout)
            require(result['protocol_sha256'] == pin['sha256']
                    and (process.returncode == 0) == (result['status'] in ('complete', 'partial')), 'Worker receipt differs')
    except Exception as error:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        result = dict(schema_version=1, status='failed', protocol_sha256=pin['sha256'], error_type=type(error).__name__, reason=str(error))
        stderr = ''
    result['process'] = dict(worker_reaped=process is None or process.poll() is not None,
        job_assigned_before_handshake=released, job=job_receipt, hard_seconds=budget['max_worker_seconds'],
        resource_check=resources, windows_job_helper=job_pin, resource_probe_helper=resource_pin, stderr=stderr)
    raw = (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    with OUTPUT.open('xb') as target:
        target.write(raw)
    require(OUTPUT.read_bytes() == raw, 'Report readback differs')
    print(json.dumps(dict(sha256=sha(raw), bytes=len(raw), status=result['status'], reason=result.get('reason'),
                          summary=result.get('summary'))), flush=True)
    return int(result['status'] == 'failed')


if __name__ == '__main__':
    if sys.argv[1:] == ['--run']:
        raise SystemExit(dispatch())
    if sys.argv[1:] == ['--child']:
        raise SystemExit(worker())
    raise SystemExit('Use --run for the registered cohort head replay')
