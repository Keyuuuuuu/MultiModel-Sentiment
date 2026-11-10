"""Evaluate the trained A000 head on crossed positions of saved mixed sequences."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import fsum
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
OUTPUT = HERE / 'head_position_R1.json'
PROTOCOL_SHA = '218514df566f80b75c0644e457dad87730290ccf2262b153193f67053c627cfb'
COHORT_CODE_SHA = '2ac9b313e33b424c2402e72c233fac2e222ffc2af673c60641ab61b90fd40ace'
JOB_SHA = '7cc5f042558541a08b7312ada6f068831e0b32681c9a963105cc3f29dd9dd815'
RESOURCE_SHA = '52c1c2a7b8a9852c9ce6570a4e939026852d265f142526e62d14072d423b0bc9'
HANDSHAKE = 'REGISTERED A000 POSITION COHORT ' + PROTOCOL_SHA
BASE = 'original'
ROLES = ('target_zero', 'low_zero', 'random_zero')
ROW_KEYS = ('case_id', 'sample_id', 'partition', 'target_class', 'status')
MATCHED_VALUES = ('observed_logit', 'replayed_logit', 'inside_component', 'outside_component')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return sha256(data).hexdigest()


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
    require(plan['baseline'] == BASE and plan['edited_roles'] == list(ROLES) and plan['sequence_member'] == 'sequence',
            'Frozen position rules differ')
    return plan, pin


def bind_sources(plan, np):
    data, pins = {}, {}
    for name, pin in plan['inputs'].items():
        if name not in ('weights', 'extraction'):
            raw, pins[name] = read(pin)
            if pin['path'].endswith('.json'):
                data[name] = json.loads(raw)
    cohort, cohort_check, manifest = (data[name] for name in ('head_cohort', 'head_cohort_independent', 'head_cohort_manifest'))
    spread, spread_check, head_plan = (data[name] for name in ('spread', 'spread_independent', 'head_protocol'))
    parent = head_plan['parent']
    require(cohort['status'] == 'complete' and cohort_check['all_checks_passed'] is True
            and cohort_check['rows_reconciled'] is True and spread_check['rows_reconciled'] is True
            and cohort_check['primary_report_sha256'] == pins['head_cohort']['sha256']
            and spread_check['primary_report_sha256'] == pins['spread']['sha256']
            and cohort['inputs']['spread'] == pins['spread'] and cohort['inputs']['spread_independent'] == pins['spread_independent']
            and cohort['inputs']['previous_protocol'] == pins['head_protocol']
            and cohort['inputs']['previous_head_code'] == pins['head_code']
            and cohort['inputs']['previous_verifier_code'] == pins['head_independent_code'], 'Sealed evidence chain differs')
    for name in ('head_cohort', 'head_cohort_independent'):
        pin = pins[name]
        require(manifest['files'][Path(pin['path']).name] == {key: pin[key] for key in ('sha256', 'bytes')},
                f'Cohort manifest pin differs: {name}')
    require(cohort['parent_run_id'] == spread['parent']['run_id'] == parent['run_id']
            and cohort['checkpoint_sha256'] == cohort_check['parent_checkpoint_sha256']
            == spread['parent']['checkpoint_sha256'] == parent['checkpoint_sha256']
            and cohort['classes'] == head_plan['classes'] == ['ang', 'hap', 'neu', 'sad']
            and cohort['summary']['max_saved_logit_absolute_error'] == 0.0,
            'Frozen parent or endpoint equality differs')
    comparison = data['frozen_comparison']
    require(spread['inputs']['comparison'] == pins['frozen_comparison'] and comparison['validation_execution_authorized'] is False
            and comparison['frozen_primary'] == 'target_minus_random_logit_drop', 'Frozen comparison gate differs')
    cohort_directory = Path(pins['head_cohort_manifest']['path']).parent
    code_name = 'replay_cohort_head.py'
    record = manifest['files'][code_name]
    require(record['sha256'] == COHORT_CODE_SHA, 'Sealed variable-shape reader differs')
    _, pins['head_cohort_code'] = read(dict(path=(cohort_directory / code_name).as_posix(), **record))
    read_saved = runpy.run_path(str(ROOT / pins['head_cohort_code']['path']))['read_saved']
    head = runpy.run_path(str(ROOT / pins['head_code']['path']))
    weights, pins['weights'], pins['extraction'] = head['read_weights'](head_plan, np)
    require(pins['weights'] == cohort['parameters'] and pins['extraction'] == cohort['extraction_receipt']
            and all(pins[key]['sha256'] == plan['inputs'][key]['sha256']
                    and pins[key]['path'] == plan['inputs'][key]['path'] for key in ('weights', 'extraction')),
            'Sealed head weight evidence differs')
    source = cohort['inputs']['model_source']
    require(source['sha256'] == parent['model_source_sha256'], 'Frozen model definition differs')
    model_source, pins['model_source'] = read(source)
    return data, pins, read_saved, head, weights, model_source


def matched(groups, frozen, tolerance):
    target, _, random = groups
    observed = frozen['logit']['target_minus_random']
    replayed = target['replayed_logit_drop'] - random['replayed_logit_drop']
    inside = target['inside_component'] - random['inside_component']
    outside = target['outside_component'] - random['outside_component']
    residual = replayed - (inside + outside)
    require(abs(observed - (target['observed_saved_logit_drop'] - random['observed_saved_logit_drop'])) <= tolerance
            and abs(observed - replayed) <= tolerance and abs(residual) <= tolerance,
            'Matched contrast differs from frozen saved comparison')
    return dict(observed_logit=observed, replayed_logit=replayed, inside_component=inside,
                outside_component=outside, closure_residual=residual, saved_replayed_abs_error=abs(observed - replayed))


def replay_case(row, spread, independent, cohort, frozen, outcome, read_saved, head, plan, torch, np, ledger):
    target = outcome['target_index']
    limits = plan['limits']
    tol = plan['absolute_additivity_tolerance']
    source, checked = spread['conditions'], independent['conditions']
    token_count = spread['token_count']
    require(spread['case_manifest'] == independent['case_manifest'] == cohort['case_manifest']
            and token_count == independent['token_count'], 'Sealed sequence case binding differs')
    endpoints = {condition['path']: condition for condition in cohort['conditions']}
    require(list(endpoints) == [BASE, 'identity', *ROLES], 'Sealed head endpoint order differs')

    def load(role):
        old, control = endpoints[role], source[role]
        require(old['npz'] == control['npz'] and old['observation'] == control['observation']
                and old['saved_logits'] == old['replayed_logits'] and old['max_abs_error'] == 0.0,
                f'Sealed baseline or endpoint evidence differs: {role}')
        sequence, mask, saved = read_saved(control, checked[role], role, target, row['target_class'], token_count,
                                           np, ledger, limits['saved_condition_npz_reads'])
        require(saved == old['saved_logits'], f'Sealed saved logits differ: {role}')
        return sequence, mask, saved[target]

    def evaluate(sequence, mask):
        pool, classifier, _ = head
        vector = pool(torch.from_numpy(sequence), torch.from_numpy(mask))
        require(vector.shape == (1, 2048) and vector.dtype == torch.float32 and bool(torch.isfinite(vector).all()),
                'Invalid hybrid pooled features')
        require(ledger['primary_head_forwards'] < limits['primary_head_forwards'], 'Position classifier forward cap reached')
        ledger['primary_head_forwards'] += 1
        scores = classifier(vector)[0]
        require(scores.shape == (4,) and scores.dtype == torch.float32 and bool(torch.isfinite(scores).all()),
                'Invalid reconstructed position hybrid logits')
        return scores[target].item(), sha(vector.numpy().tobytes())

    original, mask, original_score = load(BASE)
    original_mask_sha = source[BASE]['tensor_records']['mask']['sha256']
    outcome['original_observation'] = source[BASE]['observation']
    outcome['original_sequence_sha256'] = source[BASE]['tensor_records']['sequence']['sha256']
    outcome['mask_sha256'] = original_mask_sha
    with torch.inference_mode():
        for role in ROLES:
            edited, edit_mask, edited_score = load(role)
            control, verified = source[role], checked[role]
            indices = control['nominal_overlap_indices']
            require(edited.shape == original.shape and np.array_equal(mask, edit_mask)
                    and indices == verified['nominal_overlap_indices'] == sorted(set(indices))
                    and control['nominal_overlap_count'] == verified['nominal_overlap_count'] == len(indices)
                    and all(type(index) is int and 0 <= index < mask.shape[1] and mask[0, index] for index in indices),
                    f'Frozen valid overlap differs: {role}')
            inside = np.zeros(mask.shape, dtype=np.bool_)
            inside[0, indices] = True
            outside = mask & ~inside
            inside_count, outside_count = int(inside.sum()), int(outside.sum())
            require(inside_count > 0 and outside_count > 0 and inside_count + outside_count == token_count,
                    f'Invalid two-group partition: {role}')
            inside_seq = np.where(inside[..., None], edited, original)
            outside_seq = np.where(outside[..., None], edited, original)
            inside_logit, inside_pooled = evaluate(inside_seq, mask)
            outside_logit, outside_pooled = evaluate(outside_seq, mask)
            corners = dict(original=original_score, replaced_inside=inside_logit, replaced_outside=outside_logit, edited=edited_score)
            split = head[2]
            inside_component, outside_component, drop, residual = split(dict(original=original_score, replaced_mean=inside_logit,
                replaced_std=outside_logit, edited=edited_score))
            require(abs(residual) <= tol, f'Position decomposition closure differs: {role}')
            outcome['groups'].append(dict(path=role, npz=control['npz'], observation=control['observation'],
                valid_token_count=token_count, nominal_overlap_indices=indices, inside_token_count=inside_count,
                outside_token_count=outside_count, corners=corners, observed_saved_logit_drop=original_score - edited_score,
                replayed_logit_drop=drop, inside_component=inside_component, outside_component=outside_component, residual=residual,
                sequence_sha256=control['tensor_records']['sequence']['sha256'], mask_sha256=original_mask_sha,
                inside_hybrid_sequence_sha256=sha(inside_seq.tobytes()), outside_hybrid_sequence_sha256=sha(outside_seq.tobytes()),
                inside_hybrid_pooled_sha256=inside_pooled, outside_hybrid_pooled_sha256=outside_pooled))
    outcome['matched_target_minus_random'] = matched(outcome['groups'], frozen, tol)


def signs(values):
    return dict(positive=sum(value > 0 for value in values), negative=sum(value < 0 for value in values),
                zero=sum(value == 0 for value in values))


def describe(groups):
    inside = [row['inside_component'] for row in groups]
    outside = [row['outside_component'] for row in groups]
    observed = [row['observed_saved_logit_drop'] for row in groups]
    pairs = list(zip(inside, outside, strict=True))
    return dict(comparisons=len(groups), opposite_sign_count=sum(a < 0 < b or b < 0 < a for a, b in pairs),
                abs_inside_greater_count=sum(abs(a) > abs(b) for a, b in pairs),
                inside_sign_counts=signs(inside), outside_sign_counts=signs(outside),
                inside_component_median=median(inside) if inside else None,
                outside_component_median=median(outside) if outside else None,
                observed_saved_logit_drop_median=median(observed) if observed else None)


def averages(rows):
    return {key: fsum(row[key] for row in rows) / len(rows) for key in MATCHED_VALUES} if rows else None


def summarize(rows, membership, frozen, tol):
    complete = [row for row in rows if row['head_readback_status'] == 'complete_new']
    failed = [row for row in rows if row['head_readback_status'] == 'failed']
    groups = [group for row in complete for group in row['readback']['groups']]
    by_speaker = defaultdict(list)
    for row in complete:
        by_speaker[row['speaker']].append(row['readback']['matched_target_minus_random'])
    contrasts = [value for values in by_speaker.values() for value in values]
    speaker_means = {speaker: averages(values) for speaker, values in sorted(by_speaker.items())}
    macro = averages(list(speaker_means.values()))
    observed_signs = signs([value['observed_logit'] for value in contrasts])
    if not failed:
        frozen_summary = frozen['summaries']['logit']
        require(len(complete) == membership['complete_train'] and len(by_speaker) == 6
                and observed_signs == {key: frozen_summary[key] for key in observed_signs}
                and abs(macro['observed_logit'] - frozen_summary['speaker_macro_mean']) <= tol
                and abs(macro['replayed_logit'] - (macro['inside_component'] + macro['outside_component'])) <= tol,
                'Matched speaker aggregation differs from frozen coverage')
    matched_summary = dict(complete_cases=len(complete), speakers=len(by_speaker), observed_sign_counts=observed_signs,
        speaker_means=speaker_means, speaker_macro_mean=macro,
        case_median={key: median([item[key] for item in contrasts]) if contrasts else None for key in MATCHED_VALUES},
        max_closure_residual=max((abs(item['closure_residual']) for item in contrasts), default=None),
        frozen_coverage_reconciled=not failed)
    return dict(total_rows=len(rows), train_total=membership['complete_train'] + membership['excluded_train'],
                train_complete=membership['complete_train'], train_excluded=membership['excluded_train'],
                val_withheld=membership['withheld_val'], new_cases=len(complete), new_failed_cases=len(failed),
                max_additivity_residual=max((abs(group['residual']) for group in groups), default=None),
                by_role={role: describe([group for group in groups if group['path'] == role]) for role in ROLES},
                overall=describe(groups), matched_target_minus_random=matched_summary)


def replay(plan, pin, ledger):
    import numpy as np
    import torch

    started = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.set_default_dtype(torch.float32)
    data, pins, read_saved, helpers, weights, model_source = bind_sources(plan, np)
    spread, independent = data['spread'], data['spread_independent']
    prior, frozen, head_plan = data['head_cohort'], data['frozen_comparison'], data['head_protocol']
    runtime = prior['cpu_runtime']
    require(torch.__version__ == runtime['torch_version'] and np.__version__ == runtime['numpy_version'],
            'Pinned CPU runtime versions differ')
    pool, classifier = helpers['load_head'](head_plan, model_source, weights, torch)
    head = (pool, classifier, helpers['split_contrast'])
    membership, limits = plan['expected_membership'], plan['limits']
    counts = Counter((row['partition'], row['status']) for row in spread['rows'])
    require(counts == {('train', 'complete'): membership['complete_train'],
                       ('train', 'excluded_quality_gate'): membership['excluded_train'],
                       ('val', 'withheld'): membership['withheld_val']}
            and limits['saved_condition_npz_reads'] == membership['complete_train'] * (1 + len(ROLES))
            and limits['primary_head_forwards'] == membership['complete_train'] * len(ROLES) * 2
            and limits['ordinary_head_forwards'] == 0, 'Frozen membership or resource scope differs')
    rows = []
    for source, other, cohort, comparison in zip(spread['rows'], independent['rows'], prior['rows'], frozen['rows'], strict=True):
        require(all(source[key] == other[key] == cohort[key] == comparison[key] for key in ROW_KEYS),
                'Sealed case identity differs')
        row = {key: source[key] for key in (*ROW_KEYS, 'reason', 'link')}
        row.update(speaker=comparison['speaker'], head_readback_status=None, readback=None)
        if row['status'] == 'complete':
            require(cohort['head_readback_status'] in ('complete_new', 'reused_sealed'), 'Sealed endpoint case incomplete')
            target = prior['classes'].index(row['target_class'])
            require(cohort['readback']['target_index'] == target, 'Sealed fixed class differs')
            evidence = dict(target_index=target, case_manifest=source['readback']['case_manifest'],
                            original_npz=source['readback']['conditions'][BASE]['npz'], groups=[])
            row['readback'] = evidence
            try:
                replay_case(row, source['readback'], other['readback'], cohort['readback'], comparison, evidence,
                            read_saved, head, plan, torch, np, ledger)
                row['head_readback_status'] = 'complete_new'
            except (KeyError, OSError, ValueError) as error:
                evidence['failure'] = dict(error_type=type(error).__name__, reason=str(error))
                row['head_readback_status'] = 'failed'
        else:
            require(source['readback'] is other['readback'] is cohort['readback'] is comparison['logit'] is None,
                    'Incomplete row has sequence evidence')
            row['reason_zh'] = source['reason_zh']
        rows.append(row)
    summary = summarize(rows, membership, frozen, plan['absolute_additivity_tolerance'])
    if not summary['new_failed_cases']:
        require(all(ledger[key] == limits[key] for key in ('primary_head_forwards', 'saved_condition_npz_reads')),
                'Completed position call counts differ')
    return dict(schema_version=1, work_package=plan['work_package'], protocol_sha256=pin['sha256'], protocol=pin,
                status='complete' if not summary['new_failed_cases'] else 'partial', parent_run_id=prior['parent_run_id'],
                checkpoint_sha256=prior['checkpoint_sha256'], classes=prior['classes'], rows=rows, inputs=pins,
                parameters=pins['weights'], extraction_receipt=pins['extraction'], summary=summary,
                cpu_runtime=dict(torch_version=torch.__version__, numpy_version=np.__version__, threads=torch.get_num_threads(),
                    interop_threads=torch.get_num_interop_threads(), mkldnn_enabled=torch.backends.mkldnn.enabled,
                    worker_seconds=time.monotonic() - started), **ledger, ordinary_head_forwards=0,
                hybrid_head_forwards=ledger['primary_head_forwards'], checkpoint_reads=0, backbone_forwards=0,
                backward_calls=0, gpu_calls=0, validation_tensor_reads=0, scope=plan['scope_limit'])


def worker():
    require(sys.stdin.readline().strip() == HANDSHAKE, 'Missing registered position worker handshake')
    plan, pin = read_protocol()
    ledger = dict(primary_head_forwards=0, saved_condition_npz_reads=0)
    try:
        result = replay(plan, pin, ledger)
    except Exception as error:
        result = dict(schema_version=1, status='failed', protocol_sha256=pin['sha256'], error_type=type(error).__name__,
                      reason=str(error), **ledger, ordinary_head_forwards=0, checkpoint_reads=0, backbone_forwards=0,
                      backward_calls=0, validation_tensor_reads=0, gpu_calls=0)
    print(json.dumps(result, allow_nan=False), flush=True)
    return int(result['status'] == 'failed')


def dispatch():
    require(not OUTPUT.exists(), 'The registered position head attempt already has a receipt')
    plan, pin = read_protocol()
    _, job_pin = read(dict(path='analysis/interpretability/windows_memory_job.py', sha256=JOB_SHA))
    _, resource_pin = read(dict(path='analysis/interpretability/endpoint_cohort_cpu_scope.py', sha256=RESOURCE_SHA))
    sys.path.insert(0, str(ROOT))
    from analysis.interpretability.endpoint_cohort_cpu_scope import probe
    from analysis.interpretability.windows_memory_job import WindowsMemoryJob

    limits = plan['limits']
    resources = probe(HERE)
    require(not resources['errors'] and min(resources['physical_available_bytes'], resources['system_commit_headroom_bytes'])
            >= limits['max_private_commit_bytes'], 'Insufficient bounded worker resources')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT), str(SITE))), PYTHONNOUSERSITE='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    process, job_receipt, released = None, None, False
    try:
        with WindowsMemoryJob(limits['max_private_commit_bytes']) as job:
            process = subprocess.Popen([str(Path(sys._base_executable)), '-B', str(Path(__file__).resolve()), '--child'],
                cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding='utf-8')
            job.assign(process)
            released = True
            stdout, stderr = process.communicate(HANDSHAKE + '\n', timeout=limits['max_worker_seconds'])
            job_receipt = job.observation()
            require(len(stdout) <= 1024**2 and len(stderr) <= 1024**2, 'Unexpectedly large worker log')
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
        job_assigned_before_handshake=released, job=job_receipt, hard_seconds=limits['max_worker_seconds'],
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
    raise SystemExit('Use --run for the registered cohort position head replay')
