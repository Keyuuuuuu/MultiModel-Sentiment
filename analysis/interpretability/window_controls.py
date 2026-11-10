"""Predeclared, matched temporal input interventions; no training or power.

Zero in normalized audio = the clip-normalization mean, not physical silence.
Zero in CLIP-normalized RGB = CLIP channel means, not absence/neutral faces.
These are model-input interventions, never a claim about human emotion causes.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from .trace_recorder import CLASSES, _class_definition, _contract_context, _context, _raw, canonical, sha


def _write(path, data):
    # Exclusive output plus a persistent claim prevents reusing an uncertain run.
    with Path(path).open('xb') as stream:
        stream.write(canonical(data) + b'\n')
        stream.flush()
        import os
        os.fsync(stream.fileno())


def prepare_windows(batch, model, branch, context, plan, *, class_contract=None):
    """Validate the complete fixed comparison before any model forward."""
    _, classes = _class_definition(class_contract, branch)
    _contract_context(context, class_contract)
    if _context(context, batch, classes=classes) != 1:
        raise ValueError('Window controls require exactly one explicit sample')
    expected = {'schema_version','plan_id','partition','branch','sample_id','target_class',
                'selection_policy','baseline_domain','target_window_s','control_windows_s'}
    if (set(plan) != expected or plan['schema_version'] != 1
            or not isinstance(plan['plan_id'], str) or not plan['plan_id']
            or plan['partition'] != context['partition'] or plan['sample_id'] != batch['ids'][0]
            or plan['branch'] != branch or plan['selection_policy'] != 'predeclared_before_forward'
            or plan['baseline_domain'] != 'zero_in_normalized_model_input'
            or plan['target_class'] not in classes):
        raise ValueError('Exact train/val identity, target and predeclared input-domain contract required')
    if branch not in {'audio','visual'} or model.variant != ('a0' if branch == 'audio' else 'v1'):
        raise ValueError('Current A0/V1 architecture required')
    windows = [plan['target_window_s']] + plan['control_windows_s']
    if not 2 <= len(windows) <= 3:
        raise ValueError('One or two explicitly matched control windows required')
    duration = context['windows'][0]['end_s'] - context['windows'][0]['start_s']
    for window in windows:
        if (not isinstance(window, list) or len(window) != 2
                or not all(type(t) in (int,float) and math.isfinite(t) for t in window)
                or not 0 <= window[0] < window[1] <= duration + 1e-9):
            raise ValueError('Finite relative windows within the prepared observation required')
    width = windows[0][1] - windows[0][0]
    if any(abs((w[1]-w[0])-width) > 1e-9 for w in windows):
        raise ValueError('Control physical durations must match')
    for i, a in enumerate(windows):
        if any(max(a[0], b[0]) < min(a[1], b[1]) - 1e-12 for b in windows[i+1:]):
            raise ValueError('Target/control windows must not overlap')
    if branch == 'audio':
        data_name, mask_name = 'audio','audio_mask'
        mask = batch[mask_name]
        if mask.dtype != torch.bool or mask.ndim != 2 or batch[data_name].shape != mask.shape:
            raise ValueError('Audio mask shape/dtype differs')
        lengths = mask.sum(-1)
        if not torch.equal(mask, torch.arange(mask.shape[1], device=mask.device)[None] < lengths[:,None]):
            raise ValueError('Contiguous right-padded audio required')
        if abs(int(lengths[0]) / model.sample_rate - duration) > 1e-6:
            raise ValueError('Audio window duration differs')
        times = torch.arange(mask.shape[1], device=mask.device, dtype=torch.float64)[None] / model.sample_rate
    else:
        data_name, mask_name = 'frames','frame_mask'
        mask, times = batch[mask_name], batch['frame_times_s']
        if (mask.dtype != torch.bool or mask.ndim != 2 or times.shape != mask.shape
                or batch[data_name].shape[:2] != mask.shape or not mask.any(-1).all()):
            raise ValueError('Visual mask/time/input shape differs')
        t = times[mask]
        if not torch.isfinite(t).all() or (t[1:] < t[:-1]).any() or (t < 0).any() or (t > duration).any():
            raise ValueError('Invalid prepared visual times')
    selected = [(times >= a) & (times < b) & mask for a,b in windows]
    counts = [int(m.sum()) for m in selected]
    if not counts[0] or len(set(counts)) != 1:
        raise ValueError('Every control must match the nonzero valid input count')
    return data_name, selected, counts


def run_window_controls(model, batch, branch, context, plan, directory, *,
                        precision='fp32', max_seconds=120, max_input_bytes=64*1024*1024,
                        class_contract=None):
    """Original + identity clone + target + <=2 matched controls, once each.

    Direct model identity remains unverified; a registered checkpoint/trace
    loader is required before real-parent scientific use. Synthetic fixtures
    are explicitly tagged. The fixed plan is persisted before inference and
    no outcome-driven window search exists.
    """
    directory = Path(directory)
    if directory.exists(): raise FileExistsError('One immutable directory per plan execution')
    started = time.monotonic()
    if (not math.isfinite(max_seconds) or not 0 < max_seconds <= 120
            or type(max_input_bytes) is not int or not 0 < max_input_bytes <= 64*1024*1024):
        raise ValueError('Finite input/time bounds required')
    if precision not in {'fp32','bf16'}: raise ValueError('Unknown precision')
    _, classes = _class_definition(class_contract, branch)
    name, selections, counts = prepare_windows(batch, model, branch, context, plan, class_contract=class_contract)
    tensors = {k:v for k,v in batch.items() if isinstance(v,torch.Tensor)}
    if any(v.is_floating_point() and not torch.isfinite(v).all() for v in tensors.values()):
        raise ValueError('Nonfinite input is not an intervention baseline')
    if sum(v.numel()*v.element_size() for v in tensors.values()) > max_input_bytes:
        raise ValueError('Input byte bound exceeded')
    device = next(model.parameters()).device
    if any(p.device != device for p in model.parameters()): raise ValueError('Single-device model required')
    if precision == 'bf16' and device.type != 'cuda': raise ValueError('BF16 requires actual CUDA')
    input_sha = {k:hashlib.sha256(_raw(v)).hexdigest() for k,v in tensors.items()}
    if time.monotonic() - started >= max_seconds:
        raise TimeoutError('Validation consumed original cooperative deadline; no claim')
    directory.mkdir(parents=True, exist_ok=False)
    _write(directory/'plan.json', plan)
    execution_claim = dict(plan_sha256=sha(directory/'plan.json'),
        context=context, branch=branch, precision=precision, input_sha256=input_sha,
        source_sha256=sha(__file__), max_seconds=max_seconds,
        torch_version=torch.__version__, cuda_runtime=torch.version.cuda, model_type=type(model).__name__,
        model_variant=model.variant, device=str(device),
        tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32), tf32_cudnn=bool(torch.backends.cudnn.allow_tf32),
        created_at=datetime.now(timezone.utc).isoformat(), identity='provided_model_unverified',
        input_baseline='normalized_audio_mean' if branch=='audio' else 'CLIP_normalization_channel_means')
    if class_contract is not None:
        execution_claim['class_contract'] = class_contract
    _write(directory/'execution_claim.json', execution_claim)
    flags = [(m,m.training) for m in model.modules()]
    observations = []

    def forward(label, selection=None):
        if time.monotonic()-started >= max_seconds:
            raise TimeoutError('Original cooperative window-control deadline exceeded')
        inputs = {k:v.detach().clone().to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
        if selection is not None:
            inputs[name][selection.to(device)] = 0
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision=='bf16'):
            output = model(inputs)['logits']
        if output.shape != (1,len(classes)) or not torch.isfinite(output).all():
            raise ValueError('Finite output with the declared class width required')
        logits = output.detach().float().cpu()
        probabilities = logits.softmax(-1)
        observations.append(dict(condition=label, logits=logits[0].tolist(), probabilities=probabilities[0].tolist(),
                                 prediction=classes[int(probabilities.argmax(-1))],
                                 altered_valid_inputs=0 if selection is None else int(selection.sum())))
        _write(directory/f'observation_{len(observations):02d}.json', observations[-1])
        return logits

    try:
        model.eval()
        with torch.random.fork_rng(devices=[device.index or 0] if device.type=='cuda' else []), torch.inference_mode():
            original = forward('original')
            repeat = forward('identity_clone_control')
            repeat_exact = torch.equal(original, repeat)
            if repeat_exact:
                forward('target_window', selections[0])
                for i, selection in enumerate(selections[1:]): forward(f'matched_window_{i+1}',selection)
        if time.monotonic()-started >= max_seconds:
            raise TimeoutError('Deadline exceeded before complete report')
        target = classes.index(plan['target_class'])
        drops = [observations[0]['probabilities'][target]-o['probabilities'][target] for o in observations[2:]]
        effects = None if not repeat_exact else dict(target_probability_drop=drops[0],
            matched_probability_drops=drops[1:],
            target_drop_minus_control_mean=drops[0]-sum(drops[1:])/len(drops[1:]))
        result = dict(work_package='WINDOW-CONTROLS-001', status='complete' if repeat_exact else 'inconclusive_repeat_drift',
            origin=context['origin'], model_identity='provided_model_unverified', actual_trained_parent_bound=False,
            plan_sha256=sha(directory/'plan.json'), classes=classes, fixed_target_class=plan['target_class'],
            valid_counts=counts, observations=observations, effects=effects, baseline_repeat_exact=repeat_exact,
            comparisons_are_descriptive=True, human_emotion_causality_verified=False,
            explanation_faithfulness_verified=False, window_search_performed=False,
            modality_absence_simulated=False, test_or_fit_performed=False,
            intervention_domain='post_preprocessing_normalized_model_input', masks_preserved=True,
            future_context='full_prepared_clip_available', elapsed_seconds=time.monotonic()-started)
        if class_contract is not None:
            result['class_contract'] = class_contract
        _write(directory/'report.json',result)
        return result
    except BaseException as error:
        _write(directory/'failure.json',dict(error_type=type(error).__name__,message=str(error),
            completed_forward_conditions=[r['condition'] for r in observations], retry_same_directory_allowed=False))
        raise
    finally:
        for module,flag in flags: module.training=flag


def verify_controls(directory):
    directory=Path(directory)
    if (directory/'failure.json').exists():
        raise ValueError('Failed control execution cannot be verified')
    manifest=json.loads((directory/'manifest.json').read_text('utf-8'))
    report=json.loads((directory/'report.json').read_text('utf-8'))
    claim=json.loads((directory/'execution_claim.json').read_text('utf-8'))
    contract=report.get('class_contract')
    _, classes = _class_definition(contract, claim['branch'])
    _contract_context(claim['context'], contract)
    if claim.get('class_contract') != contract:
        raise ValueError('Control claim/class contract differs')
    expected={'plan.json','execution_claim.json','report.json'} | {f'observation_{i+1:02d}.json' for i in range(len(report['observations']))}
    if len(manifest['files'])!=len(expected) or {x['path'] for x in manifest['files']}!=expected:
        raise ValueError('Incomplete or duplicate control manifest')
    for item in manifest['files']:
        if Path(item['path']).name != item['path'] or (directory/item['path']).is_symlink():
            raise ValueError('Only original flat control files accepted')
        if sha(directory/item['path'])!=item['sha256']: raise ValueError('Control bytes changed')
    if report['plan_sha256']!=sha(directory/'plan.json') or report['classes']!=classes:
        raise ValueError('Report plan/class identity differs')
    for i, observation in enumerate(report['observations']):
        if observation!=json.loads((directory/f'observation_{i+1:02d}.json').read_text('utf-8')):
            raise ValueError('Raw observations differ from report')
    return report


def seal_controls(directory):
    directory=Path(directory)
    if not (directory/'report.json').is_file() or (directory/'failure.json').exists():
        raise ValueError('Incomplete execution cannot be sealed')
    _write(directory/'manifest.json',dict(files=[dict(path=p.name,sha256=sha(p),bytes=p.stat().st_size)
        for p in sorted(directory.iterdir()) if p.is_file()]))
    return verify_controls(directory)
