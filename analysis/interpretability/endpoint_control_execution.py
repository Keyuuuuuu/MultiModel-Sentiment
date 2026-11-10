"""Five bounded endpoint-window forwards on an unauthenticated provided model.

This executor captures real tensors but authenticates no trained parent, source
media, gradient provenance, cohort, IG, ranking or explanation faithfulness.
No backward, model construction, device transfer or model-sized snapshot exists.
"""
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from . import endpoint_window_plan as planner
from . import input_attribution as ia
from .fixed_target_gradient_probe import _parameter_guards, _stamp
from .trace_recorder import canonical, sha, _raw

WORK_PACKAGE = 'ENDPOINT-CONTROL-EXECUTION-001'
ORDER = ['original', 'identity', 'target_zero', 'low_zero', 'random_zero']
HOOKS = [('backbone.feature_projection.projection', []),
         ('backbone.encoder.layers.0', [0]), ('classifier', [])]
MAX_CONDITION_BYTES = 8 * 1024 * 1024
MAX_TOTAL_BYTES = 40 * 1024 * 1024
POLICY_PATH = Path(__file__).resolve().parents[2] / 'configs/interpretability_forward_equivalence_v1.json'


def _write(path, value):
    with Path(path).open('xb') as stream:
        stream.write(canonical(value) + b'\n')


def _identities(tensors):
    return {name: dict(dtype=str(value.dtype), shape=list(value.shape),
                      sha256=hashlib.sha256(_raw(value)).hexdigest(), array_key=name)
            for name, value in tensors.items()}


def _state(model, check):
    return dict(model_state_sha256=ia.model_state_sha256(model, check),
                model_buffers_sha256=ia.model_buffers_sha256(model, check),
                model_computation_sha256=ia.model_computation_sha256(model, check))


def _threads():
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise ValueError('One intra-op and one inter-op CPU Torch thread required')


def _validate(model, batch, saved, reference, max_seconds):
    if (type(max_seconds) not in (int, float) or not math.isfinite(max_seconds)
            or not 0 < max_seconds <= 120):
        raise ValueError('Finite cooperative cutoff at most120 seconds required')
    _threads()
    if (not isinstance(batch, dict) or set(batch) != {'audio', 'audio_mask', 'labels', 'ids'}
            or not isinstance(batch['ids'], list) or len(batch['ids']) != 1
            or not isinstance(batch['ids'][0], str) or not 1 <= len(batch['ids'][0]) <= 256):
        raise ValueError('Exactly one named provided-model audio batch required')
    x, mask, labels = (batch[k] for k in ('audio', 'audio_mask', 'labels'))
    if (not isinstance(x, torch.Tensor) or x.device.type != 'cpu' or x.dtype != torch.float32
            or x.ndim != 2 or x.shape[0] != 1 or not 9600 <= x.shape[1] <= 48000
            or not torch.isfinite(x).all() or not isinstance(mask, torch.Tensor)
            or mask.device.type != 'cpu' or mask.dtype != torch.bool or mask.shape != x.shape
            or not isinstance(labels, torch.Tensor) or labels.device.type != 'cpu'
            or labels.dtype != torch.int64 or labels.shape != (1,) or labels.tolist() != [2]):
        raise ValueError('Finite CPU FP32 audio, aligned bool mask and fixed int64 neu2 label required')
    valid = int(mask.sum())
    if (not valid or not mask[0, :valid].all() or mask[0, valid:].any()
            or torch.count_nonzero(x[~mask])):
        raise ValueError('Contiguous valid prefix and zero input padding required')
    plan = saved['plan']
    if (plan.get('eligible') is not True or plan.get('condition_order') != ORDER
            or plan.get('target_index') != 2 or plan.get('target_class') != 'neu'
            or saved['conditions'].shape != (5,) + tuple(x.shape)
            or hashlib.sha256(_raw(x)).hexdigest() != plan['input_tensor_sha256']
            or hashlib.sha256(_raw(mask)).hexdigest() != plan['mask_sha256']):
        raise ValueError('Eligible exact five-condition source-input window plan required')
    if (not isinstance(reference, torch.Tensor) or reference.device.type != 'cpu'
            or reference.dtype != torch.float32 or reference.shape != (1, 4)
            or not torch.isfinite(reference).all()):
        raise ValueError('Saved finite CPU FP32 four-class reference logits required')
    if (getattr(model, 'variant', None) != 'a0' or getattr(model, 'sample_rate', None) != 16000
            or type(getattr(model, 'backbone_frozen', None)) is not bool
            or not callable(getattr(model, '_times', None))):
        raise ValueError('A0/16k provided model with explicit backbone flag and native times required')
    parameters = list(model.parameters())
    if not parameters or any(p.device.type != 'cpu' or p.dtype != torch.float32
                             or p.requires_grad or p.is_inference() for p in parameters):
        raise ValueError('Frozen ordinary non-inference CPU FP32 parameters required')
    if any(v.device.type != 'cpu' or v.is_inference()
           or (v.is_floating_point() and v.dtype != torch.float32) for v in model.buffers()):
        raise ValueError('Ordinary CPU buffers with FP32 floating values required')
    modules = dict(model.named_modules())
    if any(name not in modules for name, _ in HOOKS):
        raise ValueError('All three explicitly named modules must exist before any forward')
    return modules


def _effects(records):
    baseline = records[0]
    edits = {record['condition']: record for record in records[2:]}
    drops = {role: float(baseline['logits'][2]) - float(edits[role + '_zero']['logits'][2])
             for role in ('target', 'low', 'random')}
    pp = {role: 100 * (float(baseline['probabilities'][2])
                      - float(edits[role + '_zero']['probabilities'][2])) for role in drops}
    return dict(target_logit_drop=drops, target_probability_drop_pp=pp,
                target_minus_low_logit_drop=drops['target'] - drops['low'],
                target_minus_random_logit_drop=drops['target'] - drops['random'],
                target_minus_low_probability_drop_pp=pp['target'] - pp['low'],
                target_minus_random_probability_drop_pp=pp['target'] - pp['random'],
                original_and_identity_logit_drop=0., original_and_identity_probability_drop_pp=0.,
                comparisons_are_descriptive=True, negative_results_preserved=True)


def run_endpoint_window_controls(model, batch, window_plan_directory, directory, *,
                                 expected_window_plan_manifest_sha256, reference_logits,
                                 max_seconds=120):
    """Capture at most five fixed forwards; a real-source outer wrapper is mandatory.

    Original-reference drift stops after one call; identity drift stops after two.
    A state mutation fails the run and requires discarding the owned model, since
    this low-memory executor cannot restore weight bytes without a snapshot.
    """
    started = time.monotonic()
    def check():
        if time.monotonic() - started >= max_seconds:
            raise TimeoutError('Original endpoint-control cooperative deadline exceeded')
    saved = planner.verify_endpoint_window_plan(window_plan_directory,
        expected_manifest_sha256=expected_window_plan_manifest_sha256)
    modules = _validate(model, batch, saved, reference_logits, max_seconds)
    check()
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError('Endpoint execution directories cannot be reused')
    if directory.resolve().is_relative_to(Path(window_plan_directory).resolve()) or Path(window_plan_directory).resolve().is_relative_to(directory.resolve()):
        raise ValueError('Execution and immutable window-plan directories must be disjoint')
    policy_bytes = POLICY_PATH.read_bytes()
    policy = json.loads(policy_bytes)
    if policy != ia.FORWARD_EQUIVALENCE_POLICY:
        raise ValueError('Only the existing fixed002 equivalence policy is accepted')
    directory.mkdir(parents=True)
    training = [(name, module, module.training) for name, module in model.named_modules()]
    module_ids = {name: id(module) for name, module, _ in training}
    original_frozen = model.backbone_frozen
    caller_ids = list(batch['ids'])
    parameter_objects = [(value, value.requires_grad, value.grad) for value in model.parameters()]
    caller_inputs = _identities({k: v for k, v in batch.items() if isinstance(v, torch.Tensor)})
    before = after = before_parameters = before_buffers = None
    conditions, records, handles = [], [], []
    status = 'failed'; error = None; gate = None; identity_exact = None
    guard_errors = []; forward_count = 0; active = None

    def capture(value, key):
        if not isinstance(value, torch.Tensor) or value.device.type != 'cpu':
            raise ValueError('Explicit capture selector must return a CPU tensor')
        if key.startswith('module_') and value.dtype != torch.float32:
            raise ValueError('Named CPU FP32 model activations required')
        size = value.numel() * value.element_size()
        if size + active['bytes'] > MAX_CONDITION_BYTES - 65536:
            raise ValueError('Endpoint condition tensor capture exceeds8MiB bound')
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError('Nonfinite condition activation or output')
        active['bytes'] += size
        active['tensors'][key] = value.detach().contiguous().clone()

    def make_hook(name, selector, key):
        def hook(_module, _args, output):
            if active is None or name in active['seen']:
                raise ValueError('Each named module must run exactly once per declared condition')
            value = output
            for index in selector:
                value = value[index]
            capture(value, key)
            active['seen'].add(name)
        return hook

    try:
        check(); before_parameters = _parameter_guards(model)
        before_buffers = {name: _stamp(v) for name, v in model.named_buffers()}
        before = _state(model, check)
        implementation = inspect.getsourcefile(type(model))
        _write(directory / 'execution_claim.json', dict(schema_version=1, work_package=WORK_PACKAGE,
            created_at=datetime.now(timezone.utc).isoformat(), ids=batch['ids'], classes=planner.CLASSES,
            fixed_target_class='neu', fixed_target_index=2, source_sha256=sha(__file__),
            planner_source_sha256=sha(planner.__file__), input_attribution_source_sha256=sha(ia.__file__),
            model_type=type(model).__name__, model_implementation_sha256=sha(implementation) if implementation else None,
            model_variant='a0', sample_rate=16000, device='cpu', precision='fp32',
            torch_version=torch.__version__, torch_threads=1, torch_interop_threads=1,
            model_state_before=before, window_plan_manifest_sha256=expected_window_plan_manifest_sha256,
            condition_order=ORDER, maximum_model_forwards=5, maximum_backward_calls=0,
            forward_equivalence_policy=policy, reference_logits_tensor_sha256=hashlib.sha256(_raw(reference_logits)).hexdigest(),
            input_tensor_identity=caller_inputs, max_seconds=max_seconds,
            max_condition_bytes=MAX_CONDITION_BYTES, max_total_bytes=MAX_TOTAL_BYTES,
            execution_route='eval_frozen_parameters_input_requires_grad_backbone_no_grad_bypass_no_backward',
            provided_model_provenance_authenticated=False, actual_trained_parent_bound=False,
            IG_or_power8_qualification=False, ranking_eligible=False, entire_weight_snapshot_cloned=False))
        (directory / 'forward_equivalence_policy.json').write_bytes(policy_bytes)
        with torch.inference_mode(False):
            reference = reference_logits.detach().clone()
        ia._save_npz(directory / 'saved_reference_logits.npz', dict(reference_logits=reference))
        _write(directory / 'window_plan.json', saved['plan'])
        model.eval(); model.backbone_frozen = False
        for index, (name, selector) in enumerate(HOOKS):
            handles.append(modules[name].register_forward_hook(make_hook(name, selector, f'module_{index:02d}')))
        with torch.inference_mode(False), torch.enable_grad(), torch.autocast('cpu', enabled=False):
            for index, condition in enumerate(ORDER):
                _threads(); check()
                if any(module.training for module in model.modules()) or any(p.requires_grad for p in model.parameters()) or model.backbone_frozen is not False:
                    raise ValueError('Frozen eval differentiable route changed before a condition')
                current = dict(ids=list(batch['ids']), labels=batch['labels'].detach().clone(),
                    audio_mask=batch['audio_mask'].detach().clone(),
                    audio=torch.from_numpy(saved['conditions'][index].copy()).requires_grad_(True))
                input_identity = _identities({k: v for k, v in current.items() if isinstance(v, torch.Tensor)})
                if input_identity['audio']['sha256'] != saved['plan']['conditions'][index]['input_tensor_sha256']:
                    raise ValueError('Actual condition differs from frozen planned bytes')
                active = dict(tensors={}, seen=set(), bytes=0)
                for key in ('audio', 'audio_mask', 'labels'):
                    capture(current[key], key)
                forward_count += 1
                _write(directory / f'attempt_{index + 1:02d}.json', dict(index=index, condition=condition,
                    input_tensor_identity=input_identity, input_requires_grad=current['audio'].requires_grad,
                    backbone_frozen=model.backbone_frozen, all_eval=True, all_parameters_frozen=True))
                at = time.monotonic(); output = model(current); duration = time.monotonic() - at
                if (not isinstance(output, dict) or not {'logits', 'sequence', 'mask'} <= set(output)
                        or output['logits'].shape != (1, 4) or output['logits'].dtype != torch.float32
                        or output['sequence'].ndim != 3 or output['sequence'].shape[0] != 1
                        or output['sequence'].dtype != torch.float32 or output['mask'].dtype != torch.bool
                        or output['mask'].shape != output['sequence'].shape[:2] or not output['mask'].any()):
                    raise ValueError('Finite FP32 four-class output with actual sequence and bool mask required')
                if active['seen'] != {name for name, _ in HOOKS}:
                    raise ValueError('All three named modules must be observed exactly once')
                if current['ids'] != batch['ids'] or _identities({k: v for k, v in current.items() if isinstance(v, torch.Tensor)}) != input_identity:
                    raise ValueError('Model mutated selected or unselected input/mask/labels/identity')
                for key in ('logits', 'sequence', 'mask'):
                    capture(output[key], key)
                capture(output['logits'].detach().softmax(-1), 'probabilities')
                times = model._times(output['sequence'].shape[1], output['sequence'].device)
                if (not isinstance(times, torch.Tensor) or times.ndim != 1
                        or times.shape[0] != output['sequence'].shape[1] or not times.is_floating_point()
                        or (times.numel() > 1 and not (times[1:] > times[:-1]).all()) or (times < 0).any()):
                    raise ValueError('Actual model native monotonic anchor times required')
                capture(times, 'anchor_times')
                tensors = active['tensors']; identities = _identities(tensors)
                module_records = [dict(name=name, selector=selector, time_axis=None, **identities[f'module_{i:02d}'])
                                  for i, (name, selector) in enumerate(HOOKS)]
                filename = f'condition_{index + 1:02d}_{condition}.npz'
                ia._save_npz(directory / filename, tensors)
                if (directory / filename).stat().st_size > MAX_CONDITION_BYTES:
                    raise ValueError('Saved endpoint condition exceeds8MiB bound')
                if sum(p.stat().st_size for p in directory.iterdir() if p.is_file()) > MAX_TOTAL_BYTES - 262144:
                    raise ValueError('Saved endpoint evidence exceeds40MiB finite bound')
                record = dict(index=index, condition=condition, input_tensor_identity=input_identity,
                    tensor_records=identities, module_records=module_records, npz_file=filename,
                    npz_sha256=sha(directory / filename), logits=tensors['logits'][0].tolist(),
                    probabilities=tensors['probabilities'][0].tolist(), forward_seconds=duration,
                    input_requires_grad=True, backward_called=False, time_axis_inferred_for_modules=False,
                    selected_window=saved['plan']['conditions'][index]['edited_window'],
                    assigned_support_samples=saved['plan']['conditions'][index]['assigned_support_samples'],
                    changed_samples_by_original_bits=saved['plan']['conditions'][index]['changed_samples_by_original_bits'])
                records.append(record)
                conditions.append(dict(record, tensors=tensors))
                _write(directory / f'observation_{index + 1:02d}.json', record)
                # Neither the returned dictionaries nor saved tensors retain an autograd graph.
                del output, current, times
                active = None
                if index == 0:
                    gate, _, _ = ia._forward_gate(reference, tensors['logits'], policy)
                    if not gate['accepted']:
                        status = 'inconclusive_reference_drift'; break
                elif index == 1:
                    identity_exact = identities == records[0]['tensor_records']
                    if not identity_exact:
                        status = 'inconclusive_identity_drift'; break
                check()
            else:
                status = 'complete'
    except BaseException as caught:
        error = caught; status = 'failed'
    finally:
        for handle in handles:
            handle.remove()
        active = None
        # Guard parameter flags/grad objects before restoring any changed flags.
        try:
            if before_parameters is not None and _parameter_guards(model) != before_parameters:
                guard_errors.append('parameter_identity_version_requires_grad_or_grad_changed')
            if before_buffers is not None and {n: _stamp(v) for n, v in model.named_buffers()} != before_buffers:
                guard_errors.append('buffer_identity_or_version_changed')
        except BaseException as caught:
            guard_errors.append(type(caught).__name__ + ': ' + str(caught))
        model.backbone_frozen = original_frozen
        for _name, module, flag in training:
            module.training = flag
        for value, requires_grad, grad in parameter_objects:
            if value.requires_grad != requires_grad:
                value.requires_grad_(requires_grad)
            if value.grad is not grad:
                value.grad = grad
        try:
            _threads(); check()
            if module_ids != {name: id(module) for name, module in model.named_modules()}:
                guard_errors.append('module_identity_changed')
            if before is not None:
                after = _state(model, check)
                if after != before:
                    guard_errors.append('model_state_buffers_or_computation_changed')
            if caller_inputs != _identities({k: v for k, v in batch.items() if isinstance(v, torch.Tensor)}):
                guard_errors.append('caller_input_changed')
            if batch['ids'] != caller_ids:
                guard_errors.append('caller_sample_identity_changed')
            planner.verify_endpoint_window_plan(window_plan_directory,
                expected_manifest_sha256=expected_window_plan_manifest_sha256)
        except BaseException as caught:
            guard_errors.append(type(caught).__name__ + ': ' + str(caught))
        if guard_errors:
            status = 'failed'
            if error is None:
                error = ValueError('Endpoint model/input integrity failed: ' + '; '.join(guard_errors))
        report = dict(schema_version=1, work_package=WORK_PACKAGE, status=status, classes=planner.CLASSES,
            fixed_target_class='neu', fixed_target_index=2, ids=caller_ids, total_forward_count=forward_count,
            completed_conditions=[r['condition'] for r in records], input_backward_calls=0,
            forward_equivalence_gate=gate, identity_exact=identity_exact,
            identity_all_saved_tensors_exact=identity_exact,
            effects=_effects(records) if status == 'complete' else None, conditions=records,
            model_state_before=before, model_state_after=after, model_integrity_guard_errors=guard_errors,
            model_integrity_verified=before is not None and after == before and not guard_errors,
            original_training_flags_restored=all(module.training is flag for _, module, flag in training),
            backbone_frozen_restored=model.backbone_frozen is original_frozen,
            entire_weight_snapshot_cloned=False, weights_mutation_cannot_be_restored_without_snapshot=True,
            intervention_domain='already_normalized_model_input_selected_window_positive_zero',
            renormalization_performed=False, source_audio_edited=False, edited_audio_available=False,
            module_outputs_are_activations_not_class_attributions=True, module_time_axes_inferred=False,
            provided_model_provenance_authenticated=False, actual_trained_parent_bound=False,
            gradient_or_quality_source_authenticated=False, IG_or_power8_qualification=False,
            ranking_eligible=False, cohort_protocol_pass=False, paired_AV_parent=False,
            explanation_faithfulness_verified=False, human_emotion_causality_verified=False,
            comparisons_are_descriptive=True, formal_method_proven=False,
            elapsed_seconds=time.monotonic() - started,
            error=None if error is None else dict(type=type(error).__name__, message=str(error)),
            no_same_directory_retry=True)
        _write(directory / 'report.json', report)
        inventory = {p.name: dict(bytes=p.stat().st_size, sha256=sha(p))
                     for p in sorted(directory.iterdir()) if p.is_file()}
        _write(directory / 'manifest.json', dict(schema_version=1, files=inventory))
    if error is not None:
        raise error
    return dict(report=report, conditions=conditions, manifest_sha256=sha(directory / 'manifest.json'))


def _read_json(path):
    path = Path(path)
    if path.stat().st_size > 1024 * 1024:
        raise ValueError('Bounded endpoint-control JSON required')
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate endpoint-control JSON field')
            result[key] = value
        return result
    result = json.loads(path.read_text('utf-8'), object_pairs_hook=pairs)
    canonical(result)
    return result


def _arrays(path, keys):
    path = Path(path)
    if path.stat().st_size > MAX_CONDITION_BYTES:
        raise ValueError('Endpoint-control NPZ file exceeds8MiB bound')
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if ({item.filename for item in members} != {key + '.npy' for key in keys}
                or len(members) != len(keys) or sum(item.file_size for item in members) > MAX_CONDITION_BYTES):
            raise ValueError('Endpoint-control NPZ inventory or byte bound differs')
        for member in members:
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, _fortran, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError('Unsupported endpoint-control NPY version')
                size = math.prod(shape) * dtype.itemsize
                if dtype.hasobject or size > MAX_CONDITION_BYTES or size != member.file_size - stream.tell():
                    raise ValueError('Endpoint-control NPY shape/dtype/byte count differs')
    with np.load(path, allow_pickle=False) as saved:
        return {key: np.array(saved[key], copy=True, order='C') for key in keys}


def _array_identities(arrays):
    names = {np.dtype('float32'): 'torch.float32', np.dtype('float64'): 'torch.float64',
             np.dtype('bool'): 'torch.bool', np.dtype('int64'): 'torch.int64'}
    if any(value.dtype not in names for value in arrays.values()):
        raise ValueError('Unsupported endpoint-control saved dtype')
    return {key: dict(dtype=names[value.dtype], shape=list(value.shape),
                      sha256=hashlib.sha256(value.tobytes(order='C')).hexdigest(), array_key=key)
            for key, value in arrays.items()}


def verify_endpoint_window_controls(directory, *, expected_manifest_sha256, window_plan_directory=None):
    """Recompute saved finite artifacts with no model construction or forward.

    An optional external window plan additionally recomputes the frozen selection
    arithmetic. Neither mode authenticates a trained parent or source derivative.
    Consistent inconclusive results are readable but cannot become complete.
    """
    directory = Path(directory)
    if (not isinstance(expected_manifest_sha256, str) or len(expected_manifest_sha256) != 64
            or any(c not in '0123456789abcdef' for c in expected_manifest_sha256)
            or sha(directory / 'manifest.json') != expected_manifest_sha256):
        raise ValueError('Externally fixed endpoint-control manifest differs')
    manifest = _read_json(directory / 'manifest.json')
    report = _read_json(directory / 'report.json')
    claim = _read_json(directory / 'execution_claim.json')
    plan = _read_json(directory / 'window_plan.json')
    status = report.get('status')
    required_count = {'complete': 5, 'inconclusive_reference_drift': 1, 'inconclusive_identity_drift': 2}.get(status)
    if required_count is None:
        raise ValueError('Failed endpoint-control execution cannot be verified')
    records = report.get('conditions')
    if not isinstance(records, list) or len(records) != required_count:
        raise ValueError('Endpoint-control condition inventory differs from its status')
    expected = {'execution_claim.json', 'forward_equivalence_policy.json', 'saved_reference_logits.npz',
                'window_plan.json', 'report.json'}
    for index, name in enumerate(ORDER[:required_count]):
        expected |= {f'attempt_{index + 1:02d}.json', f'observation_{index + 1:02d}.json',
                     f'condition_{index + 1:02d}_{name}.npz'}
    if (manifest.get('schema_version') != 1 or set(manifest.get('files', {})) != expected
            or {p.name for p in directory.iterdir()} != expected | {'manifest.json'}):
        raise ValueError('Endpoint-control closed artifact inventory differs')
    if sum(p.stat().st_size for p in directory.iterdir()) > MAX_TOTAL_BYTES:
        raise ValueError('Endpoint-control evidence exceeds40MiB bound')
    for name, item in manifest['files'].items():
        path = directory / name
        if path.is_symlink() or path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
            raise ValueError('Endpoint-control evidence bytes changed')
    policy = _read_json(directory / 'forward_equivalence_policy.json')
    if policy != ia.FORWARD_EQUIVALENCE_POLICY or claim.get('forward_equivalence_policy') != policy:
        raise ValueError('Endpoint-control fixed002 policy differs')
    source_plan = None
    if window_plan_directory is not None:
        source_plan = planner.verify_endpoint_window_plan(window_plan_directory,
            expected_manifest_sha256=claim['window_plan_manifest_sha256'])
        if source_plan['plan'] != plan:
            raise ValueError('External endpoint-window plan differs from saved snapshot')
    if (plan.get('eligible') is not True or plan.get('condition_order') != ORDER
            or plan.get('target_index') != 2 or plan.get('target_class') != 'neu'
            or plan.get('block_size_samples') != 3200 or plan.get('sample_rate') != 16000):
        raise ValueError('Saved eligible fixed-target window plan differs')
    keys = {'audio', 'audio_mask', 'labels', 'logits', 'probabilities', 'sequence', 'mask', 'anchor_times',
            'module_00', 'module_01', 'module_02'}
    reference = _arrays(directory / 'saved_reference_logits.npz', {'reference_logits'})['reference_logits']
    if (reference.dtype != np.float32 or reference.shape != (1, 4) or not np.isfinite(reference).all()
            or hashlib.sha256(reference.tobytes()).hexdigest() != claim.get('reference_logits_tensor_sha256')):
        raise ValueError('Saved endpoint-control reference differs')
    conditions = []; baseline = None; intervals = []
    for index, (name, record) in enumerate(zip(ORDER, records)):
        filename = f'condition_{index + 1:02d}_{name}.npz'
        arrays = _arrays(directory / filename, keys)
        identities = _array_identities(arrays)
        x, mask, labels = (arrays[k] for k in ('audio', 'audio_mask', 'labels'))
        sequence, feature_mask, times = (arrays[k] for k in ('sequence', 'mask', 'anchor_times'))
        if (x.dtype != np.float32 or x.ndim != 2 or x.shape[0] != 1 or not 9600 <= x.shape[1] <= 48000
                or mask.dtype != np.bool_ or mask.shape != x.shape or not mask.any()
                or labels.dtype != np.int64 or labels.tolist() != [2]
                or sequence.dtype != np.float32 or sequence.ndim != 3 or sequence.shape[0] != 1
                or feature_mask.dtype != np.bool_ or feature_mask.shape != sequence.shape[:2] or not feature_mask.any()
                or times.dtype not in (np.float32, np.float64) or times.shape != (sequence.shape[1],)
                or (np.diff(times) <= 0).any() or (times < 0).any()
                or any(value.dtype.kind == 'f' and not np.isfinite(value).all() for value in arrays.values())):
            raise ValueError('Saved endpoint-control input/sequence/times differ')
        valid = int(mask.sum())
        if not np.array_equal(mask[0], np.arange(x.shape[1]) < valid) or np.count_nonzero(x[~mask]):
            raise ValueError('Saved endpoint-control padding differs')
        if arrays['logits'].dtype != np.float32 or arrays['logits'].shape != (1, 4):
            raise ValueError('Saved four-class FP32 endpoint-control logits required')
        probability = torch.from_numpy(arrays['logits'].copy()).softmax(-1).numpy()
        if (arrays['probabilities'].dtype != np.float32 or arrays['probabilities'].shape != (1, 4)
                or arrays['probabilities'].tobytes() != probability.tobytes()
                or any(arrays[f'module_{i:02d}'].dtype != np.float32 for i in range(3))):
            raise ValueError('Saved endpoint-control probabilities differ from CPU FP32 softmax')
        modules = [dict(name=module, selector=selector, time_axis=None, **identities[f'module_{i:02d}'])
                   for i, (module, selector) in enumerate(HOOKS)]
        input_identity = {key: identities[key] for key in ('audio', 'audio_mask', 'labels')}
        row = plan['conditions'][index]
        if (record.get('index') != index or record.get('condition') != name
                or record.get('tensor_records') != identities or record.get('module_records') != modules
                or record.get('input_tensor_identity') != input_identity or record.get('npz_file') != filename
                or record.get('npz_sha256') != sha(directory / filename)
                or record.get('logits') != arrays['logits'][0].tolist()
                or record.get('probabilities') != arrays['probabilities'][0].tolist()
                or record.get('selected_window') != row['edited_window']
                or record.get('assigned_support_samples') != row['assigned_support_samples']
                or record.get('changed_samples_by_original_bits') != row['changed_samples_by_original_bits']
                or row['condition'] != name or row['input_tensor_sha256'] != identities['audio']['sha256']
                or row['mask_sha256'] != identities['audio_mask']['sha256']
                or row.get('target_index') != 2 or row.get('target_class') != 'neu'
                or _read_json(directory / f'observation_{index + 1:02d}.json') != record):
            raise ValueError('Saved endpoint-control observation metadata differs')
        attempt = _read_json(directory / f'attempt_{index + 1:02d}.json')
        if attempt != dict(index=index, condition=name, input_tensor_identity=input_identity,
                           input_requires_grad=True, backbone_frozen=False, all_eval=True, all_parameters_frozen=True):
            raise ValueError('Saved actual endpoint-control attempt differs')
        if baseline is None:
            baseline = arrays
        expected_x = baseline['audio'].copy()
        if name.endswith('_zero'):
            window = row['edited_window']; left, right = window['start_sample'], window['end_sample_exclusive']
            if (type(left) is not int or type(right) is not int or left % 3200
                    or not 0 <= left < right <= valid or right - left != 3200):
                raise ValueError('Three full integer3200-point input windows required')
            intervals.append((left, right)); expected_x[:, left:right] = np.float32(0)
        if (x.tobytes() != expected_x.tobytes() or mask.tobytes() != baseline['audio_mask'].tobytes()
                or labels.tobytes() != baseline['labels'].tobytes()
                or int(np.count_nonzero(x.view(np.uint32) != baseline['audio'].view(np.uint32))) != row['changed_samples_by_original_bits']):
            raise ValueError('Saved selected/nonselected input or fixed mask/label changed')
        if source_plan is not None and x.tobytes() != source_plan['conditions'][index].tobytes():
            raise ValueError('Saved input differs from externally verified endpoint-window condition')
        conditions.append(dict(record, tensors=arrays))
    if any(max(a, c) < min(b, e) for i, (a, b) in enumerate(intervals) for c, e in intervals[i + 1:]):
        raise ValueError('Saved endpoint-control windows overlap')
    gate, _, _ = ia._forward_gate(torch.from_numpy(reference.copy()), torch.from_numpy(baseline['logits'].copy()), policy)
    identity = None if required_count == 1 else records[0]['tensor_records'] == records[1]['tensor_records']
    expected_status = ('inconclusive_reference_drift' if not gate['accepted'] else
                       'inconclusive_identity_drift' if identity is False else 'complete')
    forbidden = ['provided_model_provenance_authenticated', 'actual_trained_parent_bound',
                 'gradient_or_quality_source_authenticated', 'IG_or_power8_qualification', 'ranking_eligible',
                 'cohort_protocol_pass', 'paired_AV_parent', 'explanation_faithfulness_verified',
                 'human_emotion_causality_verified', 'formal_method_proven']
    state_keys = {'model_state_sha256', 'model_buffers_sha256', 'model_computation_sha256'}
    state = report.get('model_state_before')
    if (not isinstance(state, dict) or set(state) != state_keys
            or any(not isinstance(v, str) or len(v) != 64 or any(c not in '0123456789abcdef' for c in v) for v in state.values())):
        raise ValueError('Explicit model state/buffer/computation fingerprint descriptors required')
    if (status != expected_status or (status == 'complete' and required_count != 5)
            or report.get('schema_version') != 1 or report.get('work_package') != WORK_PACKAGE
            or claim.get('schema_version') != 1 or claim.get('work_package') != WORK_PACKAGE
            or report.get('classes') != planner.CLASSES or claim.get('classes') != planner.CLASSES
            or report.get('fixed_target_index') != 2 or type(report.get('fixed_target_index')) is not int
            or report.get('fixed_target_class') != 'neu' or claim.get('fixed_target_index') != 2
            or type(claim.get('fixed_target_index')) is not int or claim.get('fixed_target_class') != 'neu'
            or report.get('ids') != claim.get('ids') or claim.get('input_tensor_identity') != records[0]['input_tensor_identity']
            or report.get('total_forward_count') != required_count or report.get('input_backward_calls') != 0
            or report.get('completed_conditions') != ORDER[:required_count]
            or report.get('forward_equivalence_gate') != gate or report.get('identity_exact') is not identity
            or report.get('identity_all_saved_tensors_exact') is not identity
            or report.get('effects') != (_effects(records) if status == 'complete' else None)
            or report.get('model_state_before') != report.get('model_state_after')
            or report.get('model_state_before') != claim.get('model_state_before')
            or report.get('model_integrity_verified') is not True or report.get('model_integrity_guard_errors') != []
            or report.get('original_training_flags_restored') is not True or report.get('backbone_frozen_restored') is not True
            or any(report.get(key) is not False for key in forbidden)
            or claim.get('actual_trained_parent_bound') is not False
            or claim.get('provided_model_provenance_authenticated') is not False
            or claim.get('condition_order') != ORDER or claim.get('device') != 'cpu' or claim.get('precision') != 'fp32'
            or claim.get('model_variant') != 'a0' or claim.get('sample_rate') != 16000
            or claim.get('torch_threads') != 1 or claim.get('torch_interop_threads') != 1
            or report.get('source_audio_edited') is not False or report.get('edited_audio_available') is not False
            or report.get('renormalization_performed') is not False
            or report.get('module_outputs_are_activations_not_class_attributions') is not True
            or report.get('module_time_axes_inferred') is not False
            or claim.get('maximum_model_forwards') != 5 or claim.get('maximum_backward_calls') != 0):
        raise ValueError('Saved endpoint-control gate/status/effects/scope or integrity differs')
    return dict(report=report, conditions=conditions, manifest_sha256=sha(directory / 'manifest.json'),
                window_selection_recomputed=source_plan is not None,
                provided_model_provenance_authenticated=False)
