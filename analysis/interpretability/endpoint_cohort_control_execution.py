"""Four frozen-label endpoint controls with generic capture/I/O helpers shared.

No global/class remapping, model construction, backward or trained-source claim.
The old neu-only executor remains unchanged and is never called by this module.
"""
from datetime import datetime, timezone
import hashlib
import inspect
from pathlib import Path
import math
import time

import numpy as np
import torch

from . import endpoint_control_execution as common
from . import endpoint_cohort_plan as planner
from . import endpoint_cohort_protocol as protocol
from . import input_attribution as ia
from .fixed_target_gradient_probe import _parameter_guards, _stamp
from .trace_recorder import canonical, sha, _raw

WORK_PACKAGE = 'ENDPOINT-COHORT-CONTROL-EXECUTION-001'
ORDER = common.ORDER.copy()
HOOKS = [(name, selector.copy()) for name, selector in common.HOOKS]
POLICY_PATH = Path(__file__).resolve().parents[2] / 'configs/interpretability_endpoint_cohort_v1.json'
ARRAY_KEYS = {'audio', 'audio_mask', 'labels', 'logits', 'probabilities', 'sequence', 'mask',
              'anchor_times', 'module_00', 'module_01', 'module_02'}
BINDING_KEYS = ('sample_id', 'case_id', 'partition', 'target_index', 'target_class',
                'provided_frozen_cohort_record', 'provided_frozen_cohort_record_sha256',
                'provided_cohort_manifest_sha256', 'provided_cohort_json_sha256')


def _sources(model):
    source = inspect.getsourcefile(type(model))
    return dict(executor=sha(__file__), generic_capture_io=sha(common.__file__),
                cohort_planner=sha(planner.__file__), cohort_protocol=sha(protocol.__file__),
                input_attribution=sha(ia.__file__),
                trace_io=sha(inspect.getsourcefile(sha)),
                parameter_guards=sha(inspect.getsourcefile(_parameter_guards)),
                model_implementation=None if source is None else sha(source))


def _binding(plan, valid, expected_cohort, expected_record):
    if expected_cohort != protocol.COHORT_MANIFEST_SHA256:
        raise ValueError('This method fixes the original cohort manifest')
    binding = planner._binding(plan.get('sample_id'), plan.get('target_index'),
        plan.get('provided_frozen_cohort_record'), expected_cohort, protocol.COHORT_JSON_SHA256, valid)
    if (not isinstance(expected_record, str) or len(expected_record) != 64
            or any(c not in '0123456789abcdef' for c in expected_record)
            or binding['provided_frozen_cohort_record_sha256'] != expected_record
            or any(plan.get(k) != binding[k] for k in BINDING_KEYS)):
        raise ValueError('Frozen cohort row/true target differs from external binding')
    return binding


def _model_batch(model, batch, saved, reference, binding):
    common._threads()
    if not isinstance(batch, dict) or set(batch) != {'audio', 'audio_mask', 'labels', 'ids'}:
        raise ValueError('One complete standalone audio batch required')
    x, mask, label = (batch[k] for k in ('audio', 'audio_mask', 'labels'))
    if (not isinstance(x, torch.Tensor) or x.device.type != 'cpu' or x.dtype != torch.float32
            or x.ndim != 2 or x.shape[0] != 1 or not 9600 <= x.shape[1] <= 48000
            or not torch.isfinite(x).all() or not isinstance(mask, torch.Tensor)
            or mask.device.type != 'cpu' or mask.dtype != torch.bool or mask.shape != x.shape
            or not isinstance(label, torch.Tensor) or label.device.type != 'cpu'
            or label.dtype != torch.int64 or label.shape != (1,)
            or label.tolist() != [binding['target_index']] or batch['ids'] != [binding['sample_id']]):
        raise ValueError('CPU FP32 input and actual label/ID must equal frozen cohort target')
    valid = int(mask.sum())
    if (not valid or not mask[0, :valid].all() or mask[0, valid:].any()
            or torch.count_nonzero(x[~mask]) or saved['plan']['valid_samples'] != valid):
        raise ValueError('Exact contiguous valid input with zero padding required')
    if (saved['plan'].get('eligible') is not True or saved['plan']['condition_order'] != ORDER
            or _raw(x) != saved['inputs']['x'].tobytes() or _raw(mask) != saved['inputs']['mask'].tobytes()):
        raise ValueError('Eligible same-input fixed five-condition cohort plan required')
    if (not isinstance(reference, torch.Tensor) or reference.device.type != 'cpu'
            or reference.dtype != torch.float32 or reference.shape != (1, 4) or not torch.isfinite(reference).all()):
        raise ValueError('Finite CPU FP32 full-four-class reference required')
    if (getattr(model, 'variant', None) != 'a0' or getattr(model, 'sample_rate', None) != 16000
            or type(getattr(model, 'backbone_frozen', None)) is not bool or not callable(getattr(model, '_times', None))):
        raise ValueError('Original A0/16k model geometry required')
    parameters = list(model.parameters())
    if not parameters or any(p.device.type != 'cpu' or p.dtype != torch.float32 or p.requires_grad or p.is_inference() for p in parameters):
        raise ValueError('Frozen ordinary CPU FP32 parameters required')
    if any(v.device.type != 'cpu' or v.is_inference() or v.is_floating_point() and v.dtype != torch.float32 for v in model.buffers()):
        raise ValueError('Ordinary CPU buffers and FP32 floating values required')
    modules = dict(model.named_modules())
    if any(name not in modules for name, _ in HOOKS):
        raise ValueError('Three actual named modules required')
    return modules


def _effects(rows, target):
    original = rows[0]
    edits = {r['condition'].removesuffix('_zero'): r for r in rows[2:]}
    drops = {role: original['logits'][target] - row['logits'][target] for role, row in edits.items()}
    pp = {role: 100 * (original['probabilities'][target] - row['probabilities'][target]) for role, row in edits.items()}
    return dict(target_logit_drop=drops, target_probability_drop_pp=pp,
        target_minus_low_logit_drop=drops['target'] - drops['low'],
        target_minus_random_logit_drop=drops['target'] - drops['random'],
        target_minus_low_probability_drop_pp=pp['target'] - pp['low'],
        target_minus_random_probability_drop_pp=pp['target'] - pp['random'],
        original_and_identity_logit_drop=0., original_and_identity_probability_drop_pp=0.,
        comparisons_are_descriptive=True, negative_results_preserved=True)


def run_endpoint_cohort_window_controls(model, batch, window_plan_directory, directory, *,
        expected_window_plan_manifest_sha256, expected_cohort_manifest_sha256,
        expected_frozen_cohort_record_sha256, reference_logits, max_seconds=120):
    """At most five native forwards, fixed provided cohort row, no backward."""
    if type(max_seconds) not in (int, float) or not math.isfinite(max_seconds) or not 0 < max_seconds <= 120:
        raise ValueError('Finite cooperative limit at most120 seconds required')
    started = time.monotonic()
    def check():
        if time.monotonic() - started >= max_seconds:
            raise TimeoutError('Original cohort-control cooperative deadline exceeded')
    policy = protocol.read_endpoint_cohort_policy(POLICY_PATH, expected_policy_sha256=protocol.POLICY_SHA256)
    saved = planner.verify_endpoint_cohort_plan(window_plan_directory,
        expected_manifest_sha256=expected_window_plan_manifest_sha256,
        expected_cohort_manifest_sha256=expected_cohort_manifest_sha256,
        expected_cohort_json_sha256=protocol.COHORT_JSON_SHA256,
        expected_frozen_cohort_record_sha256=expected_frozen_cohort_record_sha256)
    binding = _binding(saved['plan'], int(saved['inputs']['mask'].sum()),
                       expected_cohort_manifest_sha256, expected_frozen_cohort_record_sha256)
    modules = _model_batch(model, batch, saved, reference_logits, binding); check()
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError('Cohort-control execution directories cannot be reused')
    if directory.resolve().is_relative_to(Path(window_plan_directory).resolve()) or Path(window_plan_directory).resolve().is_relative_to(directory.resolve()):
        raise ValueError('Cohort control execution and plan directories must be disjoint')
    directory.mkdir(parents=True)
    flags = [(n, m, m.training) for n, m in model.named_modules()]
    module_ids = {n: id(m) for n, m, _ in flags}; frozen = model.backbone_frozen
    parameter_objects = [(p, p.requires_grad, p.grad) for p in model.parameters()]
    inputs_identity = common._identities({k: v for k, v in batch.items() if isinstance(v, torch.Tensor)})
    before = after = guards = buffers = source_before = source_after = None
    conditions = []; rows = []; handles = []; active = None; forward_count = 0
    gate = identity = None; status = 'failed'; error = None; integrity = []

    def capture(value, key):
        if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
                or key.startswith('module_') and value.dtype != torch.float32):
            raise ValueError('Explicit native CPU tensor capture required')
        count = value.numel() * value.element_size()
        if active['bytes'] + count > common.MAX_CONDITION_BYTES - 65536:
            raise ValueError('Condition capture exceeds8MiB bound')
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError('Nonfinite model output or activation')
        active['bytes'] += count; active['tensors'][key] = value.detach().contiguous().clone()

    def hook_for(name, selector, key):
        def hook(_module, _args, value):
            if active is None or name in active['seen']:
                raise ValueError('Named module must be called exactly once per condition')
            for item in selector:
                value = value[item]
            capture(value, key); active['seen'].add(name)
        return hook

    try:
        check(); source_before = _sources(model); before = common._state(model, check)
        guards = _parameter_guards(model); buffers = {n: _stamp(v) for n, v in model.named_buffers()}
        with (directory / 'cohort_policy.json').open('xb') as stream:
            stream.write(POLICY_PATH.read_bytes())
        common._write(directory / 'window_plan.json', saved['plan'])
        common._write(directory / 'execution_claim.json', dict(schema_version=1, work_package=WORK_PACKAGE,
            created_at=datetime.now(timezone.utc).isoformat(), **binding,
            fixed_target_index=binding['target_index'], fixed_target_class=binding['target_class'],
            policy_sha256=protocol.POLICY_SHA256, source_fingerprints=source_before,
            window_plan_manifest_sha256=expected_window_plan_manifest_sha256,
            classes=planner.CLASSES, model_state_before=before, input_tensor_identity=inputs_identity,
            device='cpu', precision='fp32', model_variant='a0', sample_rate=16000,
            torch_version=torch.__version__, torch_threads=1, torch_interop_threads=1,
            condition_order=ORDER, maximum_model_forwards=5, maximum_backward_calls=0,
            full_class_forward_equivalence_policy=ia.FORWARD_EQUIVALENCE_POLICY,
            reference_logits_sha256=hashlib.sha256(_raw(reference_logits)).hexdigest(),
            max_seconds=max_seconds, entire_weight_snapshot_cloned=False,
            provided_model_provenance_authenticated=False, frozen_cohort_source_authenticated=False,
            actual_trained_parent_bound=False, gradient_target_or_execution_source_authenticated=False))
        with torch.inference_mode(False):
            reference = reference_logits.detach().clone()
        ia._save_npz(directory / 'saved_reference_logits.npz', dict(reference_logits=reference))
        model.eval(); model.backbone_frozen = False
        for i, (name, selector) in enumerate(HOOKS):
            handles.append(modules[name].register_forward_hook(hook_for(name, selector, f'module_{i:02d}')))
        with torch.inference_mode(False), torch.enable_grad(), torch.autocast('cpu', enabled=False):
            for index, condition in enumerate(ORDER):
                common._threads(); check()
                if any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()) or model.backbone_frozen is not False:
                    raise ValueError('Frozen eval differentiable route changed')
                current = dict(ids=[binding['sample_id']], labels=batch['labels'].detach().clone(),
                    audio_mask=batch['audio_mask'].detach().clone(),
                    audio=torch.from_numpy(saved['conditions'][index].copy()).requires_grad_(True))
                input_identity = common._identities({k: v for k, v in current.items() if isinstance(v, torch.Tensor)})
                planned = saved['plan']['conditions'][index]
                if input_identity['audio']['sha256'] != planned['input_tensor_sha256']:
                    raise ValueError('Actual input differs from frozen cohort condition')
                active = dict(bytes=0, seen=set(), tensors={})
                for key in ('audio', 'audio_mask', 'labels'):
                    capture(current[key], key)
                attempt = dict(index=index, condition=condition, target_index=binding['target_index'],
                    target_class=binding['target_class'], input_tensor_identity=input_identity,
                    input_requires_grad=True, grad_enabled=torch.is_grad_enabled(),
                    inference_mode=torch.is_inference_mode_enabled(), backbone_frozen=False,
                    all_eval=True, all_parameters_frozen=True)
                common._write(directory / f'attempt_{index+1:02d}.json', attempt)
                forward_count += 1; at = time.monotonic(); output = model(current); seconds = time.monotonic() - at
                if (not isinstance(output, dict) or not {'logits', 'sequence', 'mask'} <= set(output)
                        or output['logits'].shape != (1, 4) or output['logits'].dtype != torch.float32
                        or output['sequence'].ndim != 3 or output['sequence'].shape[0] != 1
                        or output['sequence'].dtype != torch.float32 or output['mask'].dtype != torch.bool
                        or output['mask'].shape != output['sequence'].shape[:2] or not output['mask'].any()
                        or active['seen'] != {name for name, _ in HOOKS}):
                    raise ValueError('Four-class output, actual sequence/mask and three module captures required')
                if current['ids'] != [binding['sample_id']] or common._identities({k:v for k,v in current.items() if isinstance(v,torch.Tensor)}) != input_identity:
                    raise ValueError('Model mutated an actual input/mask/label/ID')
                for key in ('logits', 'sequence', 'mask'):
                    capture(output[key], key)
                capture(output['logits'].detach().softmax(-1), 'probabilities')
                times = model._times(output['sequence'].shape[1], output['sequence'].device)
                if (not isinstance(times, torch.Tensor) or times.ndim != 1 or times.shape != (output['sequence'].shape[1],)
                        or not times.is_floating_point() or (times < 0).any()
                        or times.numel() > 1 and not (times[1:] > times[:-1]).all()):
                    raise ValueError('Actual one-dimensional model anchor times required')
                capture(times, 'anchor_times'); tensors = active['tensors']; identities = common._identities(tensors)
                module_records = [dict(name=n, selector=s, time_axis=None, **identities[f'module_{i:02d}']) for i,(n,s) in enumerate(HOOKS)]
                filename = f'condition_{index+1:02d}_{condition}.npz'; ia._save_npz(directory / filename, tensors)
                if (directory / filename).stat().st_size > common.MAX_CONDITION_BYTES or sum(p.stat().st_size for p in directory.iterdir()) > common.MAX_TOTAL_BYTES - 1024*1024:
                    raise ValueError('Saved cohort-control evidence exceeds finite output bound')
                row = dict(index=index, condition=condition, fixed_target_index=binding['target_index'],
                    fixed_target_class=binding['target_class'], input_tensor_identity=input_identity,
                    tensor_records=identities, module_records=module_records, npz_file=filename,
                    npz_sha256=sha(directory / filename), logits=tensors['logits'][0].tolist(),
                    probabilities=tensors['probabilities'][0].tolist(), forward_seconds=seconds,
                    selected_window=planned['edited_window'], assigned_support_samples=planned['assigned_support_samples'],
                    changed_samples_by_original_bits=planned['changed_samples_by_original_bits'])
                rows.append(row); conditions.append(dict(row, tensors=tensors))
                common._write(directory / f'observation_{index+1:02d}.json', row)
                del output, current, times; active = None
                if index == 0:
                    gate, _, _ = ia._forward_gate(reference, tensors['logits'], ia.FORWARD_EQUIVALENCE_POLICY)
                    if not gate['accepted']:
                        status = 'inconclusive_reference_drift'; break
                elif index == 1:
                    identity = rows[0]['tensor_records'] == identities
                    if not identity:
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
        try:
            if guards is not None and _parameter_guards(model) != guards:
                integrity.append('parameter_identity_version_requires_grad_or_grad_changed')
            if buffers is not None and {n:_stamp(v) for n,v in model.named_buffers()} != buffers:
                integrity.append('buffer_identity_or_version_changed')
        except BaseException as caught:
            integrity.append(type(caught).__name__ + ': ' + str(caught))
        model.backbone_frozen = frozen
        for _n, module, flag in flags:
            module.training = flag
        for value, requires, grad in parameter_objects:
            if value.requires_grad != requires:value.requires_grad_(requires)
            if value.grad is not grad:value.grad = grad
        try:
            common._threads(); check()
            if module_ids != {n:id(m) for n,m in model.named_modules()}:integrity.append('module_identity_changed')
            if before is not None:
                after = common._state(model, check)
                if after != before:integrity.append('model_state_buffers_or_computation_changed')
            if source_before is not None:
                source_after = _sources(model)
                if source_after != source_before:integrity.append('source_changed')
            if inputs_identity != common._identities({k:v for k,v in batch.items() if isinstance(v,torch.Tensor)}) or batch['ids'] != [binding['sample_id']]:
                integrity.append('caller_input_or_ID_changed')
            protocol.read_endpoint_cohort_policy(POLICY_PATH, expected_policy_sha256=protocol.POLICY_SHA256)
            planner.verify_endpoint_cohort_plan(window_plan_directory, expected_manifest_sha256=expected_window_plan_manifest_sha256,
                expected_cohort_manifest_sha256=expected_cohort_manifest_sha256,
                expected_cohort_json_sha256=protocol.COHORT_JSON_SHA256,
                expected_frozen_cohort_record_sha256=expected_frozen_cohort_record_sha256)
        except BaseException as caught:
            integrity.append(type(caught).__name__ + ': ' + str(caught))
        if integrity:
            status = 'failed'
            if error is None:error = ValueError('Cohort-control model/input/source integrity failed: ' + '; '.join(integrity))
        report = dict(schema_version=1, work_package=WORK_PACKAGE, status=status, **binding,
            fixed_target_index=binding['target_index'], fixed_target_class=binding['target_class'],
            classes=planner.CLASSES, policy_sha256=protocol.POLICY_SHA256,
            total_forward_count=forward_count, input_backward_calls=0,
            completed_conditions=[r['condition'] for r in rows], conditions=rows,
            forward_equivalence_gate=gate, identity_exact=identity,
            identity_all_saved_tensors_exact=identity, effects=_effects(rows, binding['target_index']) if status=='complete' else None,
            model_state_before=before, model_state_after=after, model_integrity_guard_errors=integrity,
            source_fingerprints_before=source_before, source_fingerprints_after=source_after,
            model_integrity_verified=before is not None and before==after and not integrity,
            original_training_flags_restored=all(m.training is flag for _,m,flag in flags),
            backbone_frozen_restored=model.backbone_frozen is frozen,
            entire_weight_snapshot_cloned=False, weights_mutation_cannot_be_restored_without_snapshot=True,
            provided_model_provenance_authenticated=False, frozen_cohort_source_authenticated=False,
            actual_trained_parent_bound=False, gradient_target_or_execution_source_authenticated=False,
            numerical_gradient_quality_authenticated=False, ranking_eligible=False,
            IG_or_power8_qualification=False, cohort_protocol_pass=False, paired_AV_parent=False,
            explanation_faithfulness_verified=False, formal_method_proven=False,
            module_outputs_are_activations_not_class_attributions=True, module_time_axes_inferred=False,
            renormalization_performed=False, source_audio_edited=False, edited_audio_available=False,
            error=None if error is None else dict(type=type(error).__name__, message=str(error)),
            elapsed_seconds=time.monotonic()-started, no_same_directory_retry=True)
        common._write(directory / 'report.json', report)
        inventory = {p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(directory.iterdir()) if p.is_file()}
        common._write(directory / 'manifest.json', dict(schema_version=1, files=inventory))
    if error is not None:raise error
    return dict(report=report, conditions=conditions, manifest_sha256=sha(directory/'manifest.json'))


def _saved_arrays(arrays, target):
    x, mask, labels = (arrays[k] for k in ('audio', 'audio_mask', 'labels'))
    seq, feature_mask, times = (arrays[k] for k in ('sequence', 'mask', 'anchor_times'))
    if (x.dtype != np.float32 or x.ndim != 2 or x.shape[0] != 1 or not 9600 <= x.shape[1] <= 48000
            or mask.dtype != np.bool_ or mask.shape != x.shape or not mask.any()
            or labels.dtype != np.int64 or labels.shape != (1,) or labels.tolist() != [target]
            or seq.dtype != np.float32 or seq.ndim != 3 or seq.shape[0] != 1
            or feature_mask.dtype != np.bool_ or feature_mask.shape != seq.shape[:2] or not feature_mask.any()
            or times.dtype not in (np.float32, np.float64) or times.shape != (seq.shape[1],)
            or (times < 0).any() or (np.diff(times) <= 0).any()
            or arrays['logits'].dtype != np.float32 or arrays['logits'].shape != (1, 4)
            or arrays['probabilities'].dtype != np.float32 or arrays['probabilities'].shape != (1, 4)
            or any(arrays[f'module_{i:02d}'].dtype != np.float32 for i in range(3))
            or any(v.dtype.kind == 'f' and not np.isfinite(v).all() for v in arrays.values())):
        raise ValueError('Saved class/input/sequence/anchors or capture dtype/shape differs')
    valid = int(mask.sum())
    if not np.array_equal(mask[0], np.arange(x.shape[1]) < valid) or np.count_nonzero(x[~mask]):
        raise ValueError('Saved input valid-prefix or padding differs')
    probabilities = torch.from_numpy(arrays['logits'].copy()).softmax(-1).numpy()
    if probabilities.tobytes() != arrays['probabilities'].tobytes():
        raise ValueError('Saved probabilities differ from native CPU FP32 softmax')
    return valid


def verify_endpoint_cohort_window_controls(directory, *, expected_manifest_sha256,
        expected_cohort_manifest_sha256, expected_frozen_cohort_record_sha256,
        window_plan_directory=None):
    """Zero-model readback with externally pinned fixed cohort row and manifest.

    With an external planner directory, selection arithmetic is also recomputed.
    Provided source/gradient/model authenticity remains false in either mode.
    """
    directory = Path(directory)
    if (not isinstance(expected_manifest_sha256, str) or len(expected_manifest_sha256) != 64
            or any(c not in '0123456789abcdef' for c in expected_manifest_sha256)
            or sha(directory / 'manifest.json') != expected_manifest_sha256):
        raise ValueError('External cohort-control manifest pin differs')
    manifest = common._read_json(directory / 'manifest.json')
    report = common._read_json(directory / 'report.json')
    claim = common._read_json(directory / 'execution_claim.json')
    count = {'complete':5, 'inconclusive_reference_drift':1, 'inconclusive_identity_drift':2}.get(report.get('status'))
    if count is None:
        raise ValueError('Failed cohort-control execution cannot be verified')
    expected = {'report.json','execution_claim.json','cohort_policy.json','window_plan.json','saved_reference_logits.npz'}
    for i, name in enumerate(ORDER[:count]):
        expected |= {f'attempt_{i+1:02d}.json', f'observation_{i+1:02d}.json', f'condition_{i+1:02d}_{name}.npz'}
    if (manifest.get('schema_version') != 1 or set(manifest.get('files', {})) != expected
            or {p.name for p in directory.iterdir()} != expected | {'manifest.json'}
            or sum(p.stat().st_size for p in directory.iterdir()) > common.MAX_TOTAL_BYTES):
        raise ValueError('Closed cohort-control evidence inventory/budget differs')
    for name, item in manifest['files'].items():
        path = directory / name
        if path.is_symlink() or path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
            raise ValueError('Saved cohort-control evidence changed')
    if sha(directory / 'cohort_policy.json') != protocol.POLICY_SHA256:
        raise ValueError('Frozen four-class endpoint method policy differs')
    plan = common._read_json(directory / 'window_plan.json')
    rows = report.get('conditions')
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError('Status and condition count differ')
    external = None
    if window_plan_directory is not None:
        external = planner.verify_endpoint_cohort_plan(window_plan_directory,
            expected_manifest_sha256=claim['window_plan_manifest_sha256'],
            expected_cohort_manifest_sha256=expected_cohort_manifest_sha256,
            expected_cohort_json_sha256=protocol.COHORT_JSON_SHA256,
            expected_frozen_cohort_record_sha256=expected_frozen_cohort_record_sha256)
        if external['plan'] != plan:
            raise ValueError('External cohort-window plan differs from saved snapshot')
    if (plan.get('eligible') is not True or plan.get('condition_order') != ORDER
            or plan.get('work_package') != planner.WORK_PACKAGE or plan.get('sample_rate') != 16000
            or plan.get('block_size_samples') != 3200 or type(plan.get('target_index')) is not int
            or plan['target_index'] not in range(4)):
        raise ValueError('Eligible frozen-label cohort-window plan required')
    target = plan['target_index']; baseline = None; conditions = []; intervals = []; binding = None
    for i, (name, row) in enumerate(zip(ORDER, rows)):
        filename = f'condition_{i+1:02d}_{name}.npz'
        arrays = common._arrays(directory / filename, ARRAY_KEYS)
        valid = _saved_arrays(arrays, target)
        if binding is None:
            binding = _binding(plan, valid, expected_cohort_manifest_sha256, expected_frozen_cohort_record_sha256)
        identities = common._array_identities(arrays)
        inputs = {key:identities[key] for key in ('audio','audio_mask','labels')}
        modules = [dict(name=n,selector=s,time_axis=None,**identities[f'module_{j:02d}']) for j,(n,s) in enumerate(HOOKS)]
        declared = plan['conditions'][i]
        if (row.get('index') != i or row.get('condition') != name
                or row.get('fixed_target_index') != target or type(row.get('fixed_target_index')) is not int
                or row.get('fixed_target_class') != binding['target_class']
                or row.get('tensor_records') != identities or row.get('module_records') != modules
                or row.get('input_tensor_identity') != inputs or row.get('npz_file') != filename
                or row.get('npz_sha256') != sha(directory / filename)
                or row.get('logits') != arrays['logits'][0].tolist() or row.get('probabilities') != arrays['probabilities'][0].tolist()
                or row.get('selected_window') != declared['edited_window']
                or row.get('assigned_support_samples') != declared['assigned_support_samples']
                or row.get('changed_samples_by_original_bits') != declared['changed_samples_by_original_bits']
                or declared['condition'] != name or declared['target_index'] != target
                or declared['target_class'] != binding['target_class']
                or declared['input_tensor_sha256'] != identities['audio']['sha256']
                or declared['mask_sha256'] != identities['audio_mask']['sha256']
                or common._read_json(directory/f'observation_{i+1:02d}.json') != row):
            raise ValueError('Saved cohort condition/target/capture/metadata differs')
        attempt = dict(index=i, condition=name, target_index=target, target_class=binding['target_class'],
            input_tensor_identity=inputs, input_requires_grad=True, grad_enabled=True,
            inference_mode=False, backbone_frozen=False, all_eval=True, all_parameters_frozen=True)
        if common._read_json(directory/f'attempt_{i+1:02d}.json') != attempt:
            raise ValueError('Actual frozen-target route observation differs')
        if baseline is None:
            baseline = arrays
        expected_x = baseline['audio'].copy()
        if name.endswith('_zero'):
            left,right = declared['edited_window']['start_sample'],declared['edited_window']['end_sample_exclusive']
            if type(left) is not int or type(right) is not int or left%3200 or not 0<=left<right<=valid or right-left!=3200:
                raise ValueError('Actual edit must select one full valid integer block')
            expected_x[:,left:right] = np.float32(0); intervals.append((left,right))
        if (arrays['audio'].tobytes()!=expected_x.tobytes() or arrays['audio_mask'].tobytes()!=baseline['audio_mask'].tobytes()
                or arrays['labels'].tobytes()!=baseline['labels'].tobytes()
                or int(np.count_nonzero(arrays['audio'].view(np.uint32)!=baseline['audio'].view(np.uint32)))!=declared['changed_samples_by_original_bits']
                or external is not None and arrays['audio'].tobytes()!=external['conditions'][i].tobytes()):
            raise ValueError('Selected/nonselected input, label or mask differs')
        conditions.append(dict(row,tensors=arrays))
    if any(max(a,c)<min(b,e) for i,(a,b) in enumerate(intervals) for c,e in intervals[i+1:]):
        raise ValueError('Cohort-control windows overlap')
    reference = common._arrays(directory/'saved_reference_logits.npz', {'reference_logits'})['reference_logits']
    if (reference.dtype!=np.float32 or reference.shape!=(1,4) or not np.isfinite(reference).all()
            or hashlib.sha256(reference.tobytes()).hexdigest()!=claim.get('reference_logits_sha256')):
        raise ValueError('Saved full-class reference differs')
    gate,_,_ = ia._forward_gate(torch.from_numpy(reference.copy()),torch.from_numpy(baseline['logits'].copy()),ia.FORWARD_EQUIVALENCE_POLICY)
    identity = None if count==1 else rows[0]['tensor_records']==rows[1]['tensor_records']
    status = 'inconclusive_reference_drift' if not gate['accepted'] else 'inconclusive_identity_drift' if identity is False else 'complete'
    forbidden = ('provided_model_provenance_authenticated','frozen_cohort_source_authenticated',
        'actual_trained_parent_bound','gradient_target_or_execution_source_authenticated',
        'numerical_gradient_quality_authenticated','ranking_eligible','IG_or_power8_qualification',
        'cohort_protocol_pass','paired_AV_parent','explanation_faithfulness_verified','formal_method_proven')
    state = report.get('model_state_before')
    if (not isinstance(state,dict) or set(state)!={'model_state_sha256','model_buffers_sha256','model_computation_sha256'}
            or any(not isinstance(v,str) or len(v)!=64 or any(c not in '0123456789abcdef' for c in v) for v in state.values())):
        raise ValueError('Complete state/buffer/computation fingerprint descriptors required')
    fingerprints = report.get('source_fingerprints_before')
    if (not isinstance(fingerprints, dict) or set(fingerprints) != {'executor','generic_capture_io',
            'cohort_planner','cohort_protocol','input_attribution','trace_io','parameter_guards','model_implementation'}
            or any((value is None and key!='model_implementation') or value is not None and
                   (not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value))
                   for key,value in fingerprints.items())):
        raise ValueError('Explicit source fingerprint descriptors required')
    if (report.get('schema_version')!=1 or claim.get('schema_version')!=1
            or report.get('work_package')!=WORK_PACKAGE or claim.get('work_package')!=WORK_PACKAGE
            or any(canonical(report.get(k))!=canonical(binding[k]) or canonical(claim.get(k))!=canonical(binding[k]) for k in BINDING_KEYS)
            or report.get('fixed_target_index')!=target or claim.get('fixed_target_index')!=target
            or type(report.get('fixed_target_index')) is not int or type(claim.get('fixed_target_index')) is not int
            or report.get('fixed_target_class')!=binding['target_class'] or claim.get('fixed_target_class')!=binding['target_class']
            or report.get('classes')!=planner.CLASSES or claim.get('classes')!=planner.CLASSES
            or report.get('policy_sha256')!=protocol.POLICY_SHA256 or claim.get('policy_sha256')!=protocol.POLICY_SHA256
            or report.get('status')!=status or report.get('total_forward_count')!=count or report.get('input_backward_calls')!=0
            or type(report.get('total_forward_count')) is not int or type(report.get('input_backward_calls')) is not int
            or report.get('completed_conditions')!=ORDER[:count] or report.get('forward_equivalence_gate')!=gate
            or report.get('identity_exact') is not identity or report.get('identity_all_saved_tensors_exact') is not identity
            or report.get('effects')!=(_effects(rows,target) if status=='complete' else None)
            or state!=report.get('model_state_after') or state!=claim.get('model_state_before')
            or report.get('model_integrity_verified') is not True or report.get('model_integrity_guard_errors')!=[]
            or report.get('source_fingerprints_before')!=report.get('source_fingerprints_after')
            or report.get('source_fingerprints_before')!=claim.get('source_fingerprints')
            or any(report.get(k) is not False for k in forbidden)
            or any(claim.get(k) is not False for k in forbidden if k in claim)
            or report.get('original_training_flags_restored') is not True or report.get('backbone_frozen_restored') is not True
            or claim.get('input_tensor_identity')!=rows[0]['input_tensor_identity']
            or claim.get('full_class_forward_equivalence_policy')!=ia.FORWARD_EQUIVALENCE_POLICY
            or claim.get('condition_order')!=ORDER or claim.get('maximum_model_forwards')!=5 or claim.get('maximum_backward_calls')!=0
            or claim.get('device')!='cpu' or claim.get('precision')!='fp32' or claim.get('model_variant')!='a0'
            or claim.get('sample_rate')!=16000 or claim.get('torch_threads')!=1 or claim.get('torch_interop_threads')!=1
            or report.get('module_outputs_are_activations_not_class_attributions') is not True
            or report.get('module_time_axes_inferred') is not False or report.get('renormalization_performed') is not False
            or report.get('source_audio_edited') is not False or report.get('edited_audio_available') is not False):
        raise ValueError('Cohort-control status/effects/target/route/integrity or scope differs')
    return dict(report=report,conditions=conditions,manifest_sha256=sha(directory/'manifest.json'),
                window_selection_recomputed=external is not None, provided_model_provenance_authenticated=False)
