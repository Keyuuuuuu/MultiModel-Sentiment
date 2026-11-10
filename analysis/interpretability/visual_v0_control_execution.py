"""Finite six-forward supplied-model V0 control execution in a separate worker.

Importing this module is stdlib-only. Calling the executor imports Torch and the
unchanged reference capture. An external admitted worker supplies the model,
native-call deadline and memory/CPU limits. No weight/input loader lives here.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import struct
import sys
import time

from .visual_v0_control_comparison_contract import (
    SOURCE_NAMES, build_visual_v0_control_comparison,
)
from .visual_v0_control_edit import edit_visual_v0_control_bytes
from .visual_v0_control_plan import (
    CONDITIONS, canonical_control_json, validate_visual_v0_control_plan,
)
from .visual_v0_trace_contract import TENSOR_NAMES, validate_descriptor

MAX_TOTAL_BYTES = 256 * 1024 * 1024
DEFAULT_TOTAL_BYTES = 192 * 1024 * 1024
METADATA_ALLOWANCE = 2 * 1024 * 1024


def _require(value, message):
    if not value:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _write(path, value):
    raw = canonical_control_json(value) + b'\n'
    with Path(path).open('xb') as stream:
        stream.write(raw)
    return raw


def _linked(path):
    return path.is_symlink() or bool(getattr(path, 'is_junction', lambda: False)())


def _source_pins():
    root = Path(__file__).resolve().parents[2]
    return {name: _sha((root / name).read_bytes()) for name in SOURCE_NAMES}


def _directory_bytes(directory):
    total = 0
    for path in directory.rglob('*'):
        _require(not _linked(path), 'Linked executor output refused')
        if path.is_file():
            total += path.stat().st_size
    return total


def _read_capture(directory):
    """Read only a just-written new capture; no old reader or prior case."""
    trace_raw = (directory / 'trace.json').read_bytes()
    trace = validate_descriptor(json.loads(trace_raw))
    _require(trace_raw == canonical_control_json(trace) + b'\n', 'Capture trace must be canonical with one newline')
    manifest_raw = (directory / 'manifest.json').read_bytes()
    manifest = json.loads(manifest_raw)
    _require(manifest_raw == canonical_control_json(manifest) + b'\n', 'Capture manifest must be canonical')
    expected_files = {'trace.json': dict(bytes=len(trace_raw), sha256=_sha(trace_raw))}
    raws = {}
    for row in trace['records']:
        raw = (directory / row['key']).read_bytes()
        _require(len(raw) == row['bytes'] and _sha(raw) == row['sha256'], 'New capture tensor differs from its trace binding')
        raws[row['name']] = raw
        expected_files[row['key']] = dict(bytes=row['bytes'], sha256=row['sha256'])
    _require(manifest == dict(schema_version=1, files=expected_files), 'New capture manifest differs')
    expected_inventory = set(expected_files) | {'manifest.json'}
    actual_inventory = {path.relative_to(directory).as_posix() for path in directory.rglob('*') if path.is_file()}
    _require(actual_inventory == expected_inventory, 'New capture inventory must be closed')
    return trace, raws, _sha(trace_raw), _sha(manifest_raw)


def execute_visual_v0_controls(model, batch, plan, new_directory, *, partition,
        origin, prepared_duration_s, max_seconds=90, max_total_bytes=DEFAULT_TOTAL_BYTES):
    """Capture original, clone and four edits once each; fail closed on drift.

    This is cooperative work inside a separately supervised CPU-only worker.
    A failed directory is an immutable attempt claim and is never retried here.
    """
    plan = validate_visual_v0_control_plan(plan)
    inputs = plan['inputs']
    _require(partition in ('train', 'val') and partition == inputs['partition'], 'Partition must bind the train/val plan')
    _require(origin in ('synthetic_fixture', 'provided_model_unverified') and origin == inputs['origin'], 'Origin must bind the unverified plan')
    _require(type(prepared_duration_s) in (int, float) and math.isfinite(prepared_duration_s)
        and prepared_duration_s == inputs['prepared_duration_s'], 'Prepared duration must bind the plan')
    _require(type(max_seconds) in (int, float) and math.isfinite(max_seconds) and 0 < max_seconds <= 120,
        'Finite cooperative total deadline at most120 seconds required')
    _require(type(max_total_bytes) is int and METADATA_ALLOWANCE < max_total_bytes <= MAX_TOTAL_BYTES,
        'Finite total case budget at most256MiB required')
    directory = Path(new_directory).absolute()
    _require(not directory.exists() and not _linked(directory), 'Immutable new execution directory required')
    _require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', directory.name) is not None,
        'Bounded new case directory identity required')
    _require(directory.parent.is_dir() and not _linked(directory.parent)
        and not any(_linked(parent) for parent in directory.parents), 'Existing unlinked output parent required')
    started = time.monotonic()
    directory.mkdir(exist_ok=False)
    _write(directory / 'plan.json', plan)
    traces_directory = directory / 'traces'
    traces_directory.mkdir()
    pins = _source_pins()
    attempts = 0
    completed = 0
    capture_calls_started = 0
    current_trace = None
    guard_before = None
    guard_after = None
    identity_passed = False
    observations = []
    pending_capture = False

    def deadline():
        if time.monotonic() - started > max_seconds:
            raise TimeoutError('Cooperative total visual-control deadline exceeded; discard worker')

    def budget():
        deadline()
        _require(_directory_bytes(directory) <= max_total_bytes, 'Actual total saved case bytes exceed budget')

    try:
        # Heavy imports occur only inside the explicitly invoked worker action.
        import torch
        from .visual_v0_reference_capture import capture_visual_v0_reference, _validate
        from .input_attribution import model_state_sha256, model_buffers_sha256
        from .trace_recorder import _raw

        shapes = _validate(model, batch, partition, origin, prepared_duration_s, max_seconds, 32 * 1024 * 1024)
        _require(batch['ids'] == [inputs['sample_id']], 'Supplied sample identity differs from plan')
        _require(batch['frame_mask'].tolist() == [inputs['frame_mask']], 'Supplied original frame mask differs from plan')
        expected_time_raw = b''.join(struct.pack('<f', value) for value in inputs['frame_times_s'])
        _require(_raw(batch['frame_times_s']) == expected_time_raw, 'Supplied timestamps must bind exact plan F32 bytes')
        _require(_raw(batch['labels']) == struct.pack('<q', inputs['label_index']), 'Supplied fixed label differs from plan')
        _require(list(batch['frames'].shape) == plan['frame_shape'], 'Supplied original frame shape differs from plan')
        original_raw = _raw(batch['frames'])
        _require(_sha(original_raw) == inputs['input_frames_sha256'], 'Supplied original frame bytes differ from plan')
        expected_tensor_bytes = sum(math.prod(shape) * (4 if dtype == torch.float32 else 8 if dtype == torch.int64 else 1)
            for shape, dtype in shapes.values())
        _require(6 * expected_tensor_bytes + METADATA_ALLOWANCE <= max_total_bytes,
            'Six complete captures plus metadata exceed total budget before any forward')
        edits = [edit_visual_v0_control_bytes(original_raw, plan, name) for name in CONDITIONS]

        def tensor_digest(values):
            digest = hashlib.sha256()
            for name, value in values:
                deadline()
                if value is None:
                    raw = b''
                    meta = dict(name=name, present=False)
                else:
                    _require(isinstance(value, torch.Tensor) and value.device.type == 'cpu'
                        and value.layout == torch.strided, 'Dense CPU-only guard tensors required')
                    raw = _raw(value)
                    meta = dict(name=name, present=True, dtype=str(value.dtype), shape=list(value.shape),
                        requires_grad=value.requires_grad)
                digest.update(canonical_control_json(meta) + b'\n')
                digest.update(len(raw).to_bytes(8, 'little'))
                digest.update(raw)
            return digest.hexdigest()

        def guard():
            deadline()
            modules = list(model.named_modules())
            parameters = list(model.named_parameters())
            module_rows = []
            hooks = []
            for name, module in modules:
                forward = module.forward
                function = getattr(forward, '__func__', forward)
                module_rows.append(dict(name=name, identity=id(module),
                    kind=type(module).__module__ + '.' + type(module).__qualname__,
                    forward_identity=id(function),
                    children=[(key, id(child)) for key, child in module._modules.items()]))
                local = {}
                for key in ('_forward_hooks', '_forward_pre_hooks', '_backward_hooks', '_backward_pre_hooks',
                        '_forward_hooks_with_kwargs', '_forward_hooks_always_called', '_forward_pre_hooks_with_kwargs'):
                    value = getattr(module, key, {})
                    local[key] = [(str(hook_id), id(hook)) for hook_id, hook in value.items()]
                local['_is_full_backward_hook'] = getattr(module, '_is_full_backward_hook', None)
                hooks.append(dict(name=name, entries=local))
            global_hooks = []
            module_namespace = torch.nn.modules.module
            for key in ('_global_forward_hooks', '_global_forward_pre_hooks', '_global_backward_hooks',
                    '_global_backward_pre_hooks', '_global_forward_hooks_always_called'):
                values = getattr(module_namespace, key, {})
                global_hooks.append((key, [(str(hook_id), id(hook)) for hook_id, hook in values.items()]))
            hooks.append(dict(global_hooks=global_hooks,
                global_is_full_backward_hook=getattr(module_namespace, '_global_is_full_backward_hook', None)))
            rng = hashlib.sha256(_raw(torch.random.get_rng_state()))
            rng.update(repr(random.getstate()).encode('ascii'))
            numpy = sys.modules.get('numpy')
            if numpy is not None:
                numpy_state = numpy.random.get_state()
                rng.update(str(numpy_state[0]).encode('ascii'))
                rng.update(numpy_state[1].tobytes())
                rng.update(repr(numpy_state[2:]).encode('ascii'))
            original_batch = tensor_digest((key, batch[key]) for key in ('frames', 'frame_mask', 'frame_times_s', 'labels'))
            original_batch = _sha(canonical_control_json(dict(keys=sorted(batch), ids=batch.get('ids'),
                tensors_sha256=original_batch)))
            return dict(state_sha256=model_state_sha256(model, deadline),
                buffers_sha256=model_buffers_sha256(model, deadline),
                parameter_gradients_sha256=tensor_digest((name, value.grad) for name, value in parameters),
                requires_grad_sha256=_sha(canonical_control_json(dict(
                    parameters=[(name, id(value), value.requires_grad) for name, value in parameters],
                    grad_enabled=torch.is_grad_enabled(), inference_mode=torch.is_inference_mode_enabled(),
                    cpu_autocast=torch.is_autocast_enabled('cpu')))),
                backbone_frozen_sha256=_sha(canonical_control_json(dict(value=getattr(model, 'backbone_frozen', None)))),
                module_graph_sha256=_sha(canonical_control_json(module_rows)),
                training_flags_sha256=_sha(canonical_control_json([(name, module.training) for name, module in modules])),
                hooks_sha256=_sha(canonical_control_json(hooks)), cpu_rng_sha256=rng.hexdigest(),
                original_batch_sha256=original_batch)

        guard_before = guard()
        original_tensor_raws = None
        identity_hashes = None
        for index, (name, edit) in enumerate(zip(CONDITIONS, edits)):
            deadline()
            _require(index < 2 or identity_passed, 'Original/clone identity must pass before edited calls')
            variant = dict(batch)
            variant['ids'] = list(batch['ids'])
            variant['frames'] = torch.frombuffer(bytearray(edit['raw']), dtype=torch.float32).reshape(plan['frame_shape']).clone()
            current_trace = traces_directory / f'c{index:02d}'
            remaining = max_seconds - (time.monotonic() - started)
            _require(remaining > 0, 'No cooperative time remains before capture')
            capture_calls_started += 1
            pending_capture = True
            captured = capture_visual_v0_reference(model, variant, current_trace, partition=partition,
                origin=origin, prepared_duration_s=prepared_duration_s,
                max_seconds=min(120., remaining), max_bytes=32 * 1024 * 1024)
            pending_capture = False
            attempts += captured['reported_forward_attempts']
            completed += 1
            guard_after = guard()
            _require(guard_after == guard_before, 'Global model/gradient/flags/hooks/RNG/original-batch drift; discard worker')
            trace, raws, trace_sha, manifest_sha = _read_capture(current_trace)
            _require(trace['source_sha256'] == pins['analysis/interpretability/visual_v0_reference_capture.py'],
                'New capture source pin differs from locked dependency')
            _require(trace['state_guards']['state_before_sha256'] == guard_before['state_sha256']
                and trace['state_guards']['buffers_before_sha256'] == guard_before['buffers_sha256'],
                'Capture model state/buffers differ from global baseline')
            _require(raws['input/frames'] == edit['raw'], 'Capture does not bind the intended edited frame bytes')
            for key in ('frame_mask', 'frame_times_s', 'labels'):
                _require(raws['input/' + key] == _raw(batch[key]), 'Capture changed fixed input metadata bytes')
            if index == 0:
                original_tensor_raws = raws
            elif index == 1:
                _require(all(raws[tensor] == original_tensor_raws[tensor] for tensor in TENSOR_NAMES),
                    'Original/clone eleven-tensor byte identity gate failed; no edited forwards allowed')
                identity_passed = True
                identity_hashes = {tensor: _sha(original_tensor_raws[tensor]) for tensor in TENSOR_NAMES}
                original_tensor_raws = None
            observations.append(dict(name=name, trace_directory=f'traces/c{index:02d}',
                trace_manifest_sha256=manifest_sha, trace_json_sha256=trace_sha,
                input_frames_sha256=edit['record']['output_sha256'],
                requested_support_spatial_pixels=edit['record']['requested_support_spatial_pixels'],
                requested_support_scalars=edit['record']['requested_support_scalars'],
                actual_changed_scalars=edit['record']['actual_changed_scalars'],
                logits=list(struct.unpack('<4f', raws['output/logits'])),
                probabilities=list(struct.unpack('<4f', raws['output/probabilities']))))
            budget()
            current_trace = None
        guard_after = guard()
        _require(guard_after == guard_before, 'Final global guard differs; discard worker')
        _require(_source_pins() == pins, 'Control execution dependency source changed during attempt')
        comparison = build_visual_v0_control_comparison(plan=plan, observations=observations,
            identity_tensor_sha256=identity_hashes,
            global_guard=dict(before=guard_before, after=guard_after, unchanged=True), source_sha256=pins,
            reported_forward_attempts=attempts, completed_reference_captures=completed)
        _write(directory / 'comparison.json', comparison)
        budget()
        members = {}
        for path in sorted(directory.rglob('*')):
            if path.is_file():
                raw = path.read_bytes()
                members[path.relative_to(directory).as_posix()] = dict(bytes=len(raw), sha256=_sha(raw))
        _require(len(members) == 80, 'Complete execution must close exactly eighty saved members')
        manifest_raw = _write(directory / 'manifest.json', dict(schema_version=1, files=members))
        budget()
        _require(_source_pins() == pins, 'Control execution source changed before completion')
        return dict(status='supplied_visual_v0_controls_captured_not_parent_verified',
            directory=str(directory.resolve()), manifest_sha256=_sha(manifest_raw),
            reported_forward_attempts=attempts, completed_reference_captures=completed,
            input_backward_calls=0, identity_eleven_tensor_gate_passed=identity_passed,
            saved_bytes=_directory_bytes(directory), elapsed_seconds=time.monotonic() - started,
            real_visual_numeric_admission=False, parent_bound=False, execution_authorized=False)
    except Exception as error:
        failed_capture_report_available = None
        attempt_count_unknown = False
        known_attempts_lower_bound = attempts
        if pending_capture:
            failed_capture_report_available = False
            try:
                failed_capture = json.loads((current_trace / 'failure.json').read_bytes())
                count = failed_capture['reported_forward_attempts']
                _require(type(count) is int and 0 <= count <= 1,
                    'Failed single capture must report zero or one attempts')
                known_attempts_lower_bound += count
                attempts = known_attempts_lower_bound
                failed_capture_report_available = True
            except Exception:
                # A failed forward may also fail while writing its own receipt.
                # Missing/invalid evidence is unknown, never an assumed zero.
                attempts = None
                attempt_count_unknown = True
        # No global mutation is repaired here. The isolated worker is discarded.
        failure = dict(schema_version=1, status='failed_incomplete_no_complete_manifest',
            at=datetime.now(timezone.utc).isoformat(), error_type=type(error).__name__, error=str(error),
            reported_forward_attempts=attempts, capture_calls_started=capture_calls_started,
            known_reported_forward_attempts_lower_bound=known_attempts_lower_bound,
            attempt_count_unknown=attempt_count_unknown,
            failed_capture_report_available=failed_capture_report_available,
            completed_reference_captures=completed, input_backward_calls=0,
            identity_eleven_tensor_gate_passed=identity_passed,
            global_guard_before=guard_before, global_guard_after_last_completed_capture=guard_after,
            source_sha256=pins, existing_traces_preserved=True,
            same_request_automatic_retry_allowed=False, discard_worker_required=True,
            parent_bound=False, real_visual_numeric_admission=False, execution_authorized=False)
        # If a post-manifest check fails, revoke the outer completion marker;
        # keep its bytes under an unmistakably incomplete failure name.
        manifest_path = directory / 'manifest.json'
        if manifest_path.exists():
            manifest_path.rename(directory / 'incomplete_manifest.json')
        _write(directory / 'failure.json', failure)
        raise
