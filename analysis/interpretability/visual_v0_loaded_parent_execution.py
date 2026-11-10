"""Bind a privately loaded candidate to new trace state, inside a future worker.

No launcher or OS admission is implemented here. The required worker callback
checks caller declarations, not OS ownership. This module remains stdlib-only
until that callback and the model-free file preflight have passed. Actual use
requires a separately verified finite CPU worker; this package grants none.
"""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import math
import os
import time

from .visual_v0_loaded_parent_contract import (
    SOURCE_NAMES, build_loaded_parent_receipt, build_loaded_parent_failure,
)
from .visual_v0_pipeline_contract import canonical_pipeline_json, load_visual_v0_pipeline_plan
from .visual_v0_pipeline_preflight import (
    ROOT, _directory, _identity, _json, _linked, _pinned, _regular, _under,
    preflight_visual_v0_pipeline,
)
from .visual_v0_parent_contract import validate_visual_v0_parent_spec, parent_spec_sha256
from .visual_v0_rgb_export_contract import validate_visual_v0_rgb_export_descriptor
from .visual_v0_control_plan import validate_visual_v0_control_plan
from .visual_v0_trace_contract import validate_descriptor
from .visual_v0_control_comparison_contract import validate_visual_v0_control_comparison
from .visual_v0_mmap_contract import REAL_MODE, validate_materializer_report


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _write(path, value):
    raw = canonical_pipeline_json(value) + b'\n'
    with path.open('xb') as stream:
        stream.write(raw)
    return raw


def _pins():
    return {name: _sha((ROOT / name).read_bytes()) for name in SOURCE_NAMES}


def _hash_file(path, expected_sha, expected_bytes, deadline):
    before = _regular(path, expected_bytes)
    digest = hashlib.sha256()
    count = 0
    with path.open('rb') as stream:
        first = os.fstat(stream.fileno())
        opened = (first.st_dev, first.st_ino, first.st_size, first.st_mtime_ns, first.st_ctime_ns)
        _require(opened[:4] == before[:4], 'Pinned stream changed before open')
        while True:
            deadline()
            raw = stream.read(1024**2)
            if not raw:
                break
            count += len(raw)
            _require(count <= expected_bytes, 'Pinned source grew while hashed')
            digest.update(raw)
        last = os.fstat(stream.fileno())
        _require((last.st_dev, last.st_ino, last.st_size, last.st_mtime_ns, last.st_ctime_ns) == opened,
                 'Pinned stream changed while hashed')
    _require(count == expected_bytes and digest.hexdigest() == expected_sha
             and _regular(path, expected_bytes) == before, 'Original source SHA or identity differs')
    return before, digest.hexdigest()


def _runtime():
    # Only a separately admitted future worker may reach these imports.
    import torch
    from .input_attribution import model_state_sha256, model_buffers_sha256
    from .visual_v0_mmap_parent import load_mmap_visual_v0_parent
    from .visual_v0_reference_capture import capture_visual_v0_reference
    from .visual_v0_control_execution import execute_visual_v0_controls
    _require(torch.get_num_threads() == 1 and torch.get_default_dtype() == torch.float32,
             'Future isolated one-thread FP32 worker required')
    return SimpleNamespace(torch=torch, load_parent=load_mmap_visual_v0_parent,
        capture=capture_visual_v0_reference, controls=execute_visual_v0_controls,
        state_sha=model_state_sha256, buffers_sha=model_buffers_sha256)


def _guard(model, runtime, deadline):
    deadline()
    state, buffers = runtime.state_sha(model, deadline), runtime.buffers_sha(model, deadline)
    _require(all(type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)
                 for value in (state, buffers)), 'Actual state/buffer hash helpers must return complete SHA256 values')
    return dict(model_identity_token=id(model), state_sha256=state, buffers_sha256=buffers)


def _prepare(plan, plan_path, plan_sha, roots, bundle, directory, deadline):
    deadline()
    result = preflight_visual_v0_pipeline(plan_path, expected_plan_sha256=plan_sha,
        roots=roots, bundle_root=bundle, new_directory=directory / 'preflight', max_seconds=60)
    snapshot = directory / 'preflight/plan_snapshot.json'
    _require(_sha(snapshot.read_bytes()) == plan_sha, 'Internal preflight plan snapshot differs')
    inputs = {}
    for role in ('parent_spec', 'architecture', 'control_plan'):
        fixed = plan['bindings'][role]
        if fixed is None:
            continue
        path = _under(bundle, fixed['path'])
        raw, identity = _pinned(path, digest=fixed['sha256'], size=fixed['bytes'],
            maximum=128 * 1024, deadline=deadline)
        inputs[role] = dict(path=path, raw=raw, identity=identity, sha256=fixed['sha256'], bytes=fixed['bytes'])
    spec = validate_visual_v0_parent_spec(_json(inputs['parent_spec']['raw']))
    rgb = _directory(_under(bundle, plan['bindings']['rgb_export']['directory']))
    rgb_raw, _ = _pinned(rgb / 'manifest.json', digest=plan['bindings']['rgb_export']['manifest_sha256'],
        size=plan['bindings']['rgb_export']['manifest_bytes'], maximum=65536, deadline=deadline)
    manifest = _json(rgb_raw)
    guards = []
    for name, fixed in manifest['files'].items():
        path = rgb / name
        guards.append(dict(path=path, bytes=fixed['bytes'], sha256=fixed['sha256'], identity=_regular(path, fixed['bytes'])))
    for fixed in spec['artifacts'].values():
        path = _under(roots[fixed['root']], fixed['path'])
        guards.append(dict(path=path, bytes=fixed['bytes'], sha256=fixed['sha256'], identity=_regular(path, fixed['bytes'])))
    for item in inputs.values():
        guards.append(dict(path=item['path'], bytes=item['bytes'], sha256=item['sha256'], identity=item['identity']))
    for path, raw in [(plan_path, plan_path.read_bytes()), (rgb / 'manifest.json', rgb_raw)]:
        guards.append(dict(path=path, bytes=len(raw), sha256=_sha(raw), identity=_regular(path, len(raw))))
    inventory = _json((directory / 'preflight/resource_inventory.json').read_bytes())
    for source in inventory['source_pins']:
        path = _under(ROOT, source['path'])
        guards.append(dict(path=path, bytes=source['bytes'], sha256=source['sha256'], identity=_regular(path, source['bytes'])))
    raw_export = (rgb / 'export.json').read_bytes()
    fixed_export = manifest['files']['export.json']
    _require(len(raw_export) == fixed_export['bytes'] and _sha(raw_export) == fixed_export['sha256'], 'Pinned RGB descriptor changed')
    descriptor = validate_visual_v0_rgb_export_descriptor(_json(raw_export))
    control = None if plan['mode'] == 'single_reference' else validate_visual_v0_control_plan(_json(inputs['control_plan']['raw']))
    checkpoint_fixed = spec['artifacts']['checkpoint']
    checkpoint_path = _under(roots[checkpoint_fixed['root']], checkpoint_fixed['path'])
    return dict(inputs=inputs, spec=spec, rgb=rgb, descriptor=descriptor, control=control,
        checkpoint_path=checkpoint_path, guards=guards, preflight=result,
        preflight_report_sha256=_sha((directory / 'preflight/preflight_report.json').read_bytes()))


def _batch(prepared, plan, runtime, deadline):
    values = {'ids': [plan['sample']['sample_id']]}
    torch = runtime.torch
    dtypes = dict(frames=torch.float32, frame_mask=torch.bool, frame_times_s=torch.float32, labels=torch.int64)
    for row in prepared['descriptor']['records']:
        if row['name'] not in dtypes:
            continue
        raw, _ = _pinned(prepared['rgb'] / row['key'], digest=row['sha256'], size=row['bytes'],
            maximum=16 * 1024**2, deadline=deadline)
        # New writable bytearray owns the storage. Invalid-frame normalized
        # bytes stay exact; the mask does not trigger zero replacement here.
        values[row['name']] = torch.frombuffer(bytearray(raw), dtype=dtypes[row['name']]).reshape(row['shape'])
    _require(set(values) == {'ids', 'frames', 'frame_mask', 'frame_times_s', 'labels'}, 'Complete file-bound raw batch required')
    return values


def _records(output, plan, expected_guard, control_plan, prepared, pins):
    directories = [output] if plan['mode'] == 'single_reference' else [output / 'traces' / f'c{i:02d}' for i in range(6)]
    records = []
    for directory in directories:
        raw = (directory / 'trace.json').read_bytes()
        trace = validate_descriptor(_json(raw))
        _require(raw == canonical_pipeline_json(trace) + b'\n', 'Canonical new trace required')
        _require(trace['context']['sample_id'] == plan['sample']['sample_id']
                 and trace['context']['partition'] == plan['sample']['partition'], 'New trace sample or partition differs')
        context = prepared['descriptor']['context']
        expected_origin = 'synthetic_fixture' if plan['evidence_origin'] == 'synthetic_fixture' else 'provided_model_unverified'
        _require(trace['context']['origin'] == expected_origin
                 and trace['source_sha256'] == pins['analysis/interpretability/visual_v0_reference_capture.py']
                 and trace['context']['frame_mask'] == [context['frame_mask']]
                 and trace['context']['frame_times_s'] == [context['frame_times_s']]
                 and trace['context']['prepared_duration_s'] == context['prepared_duration_s'],
                 'New trace source/origin or prepared coordinates differ')
        trace_rows = {r['name']: r for r in trace['records']}
        original_rows = {r['name']: r for r in prepared['descriptor']['records']}
        _require(all(trace_rows['input/'+name]['sha256'] == original_rows[name]['sha256']
                     for name in ('frame_mask', 'frame_times_s', 'labels')), 'New trace fixed sidebuffer SHA differs')
        if len(records) < 2:
            _require(trace_rows['input/frames']['sha256'] == original_rows['frames']['sha256'],
                     'Original/clone new trace does not bind the fixed RGB input')
        state = trace['state_guards']
        row = dict(trace_id=trace['trace_id'], manifest_sha256=_sha((directory / 'manifest.json').read_bytes()),
            **{key: state[key] for key in ('state_before_sha256', 'state_after_sha256', 'buffers_before_sha256', 'buffers_after_sha256')})
        _require(all(row[key] == expected_guard['state_sha256'] for key in ('state_before_sha256', 'state_after_sha256'))
                 and all(row[key] == expected_guard['buffers_sha256'] for key in ('buffers_before_sha256', 'buffers_after_sha256')),
                 'New trace does not bind the loaded state and nonpersistent buffers')
        records.append(row)
    global_guard = None
    if plan['mode'] == 'six_manual_controls':
        comparison = validate_visual_v0_control_comparison(_json((output / 'comparison.json').read_bytes()), control_plan)
        _require(all(comparison['source_sha256'][name] == pins[name] for name in comparison['source_sha256']),
                 'New comparison source chain differs')
        before, after = comparison['global_guard']['before'], comparison['global_guard']['after']
        global_guard = dict(state_before_sha256=before['state_sha256'], state_after_sha256=after['state_sha256'],
            buffers_before_sha256=before['buffers_sha256'], buffers_after_sha256=after['buffers_sha256'])
    return records, global_guard


def execute_visual_v0_loaded_parent(plan_path, *, expected_plan_sha256, roots,
        bundle_root, new_directory, worker_check, max_seconds=120):
    """Prepare future worker orchestration; no OS launch/admission is provided.

    worker_check must raise if the separately owned worker is not admitted. Its
    exact profile/PID/count/limit return value is a caller declaration only.
    Tests replace private dependencies; their reported 1/6 calls are not native.
    """
    _require(callable(worker_check), 'Required independent worker guard callback')
    _require(type(max_seconds) in (int, float) and math.isfinite(max_seconds)
             and 0 < max_seconds <= 120, 'Finite total cooperative deadline required')
    started = time.monotonic()
    plan_path = Path(plan_path).absolute()
    plan = load_visual_v0_pipeline_plan(plan_path, expected_sha256=expected_plan_sha256)
    _require(max_seconds <= plan['resource']['cooperative_worker_seconds'], 'Cooperative duration exceeds fixed plan')
    bundle = _directory(bundle_root)
    _require(type(roots) is dict and set(roots) == {'run', 'protocol', 'sources', 'prepared'}, 'Four original roots required')
    roots = {name: _directory(path) for name, path in roots.items()}
    directory = Path(new_directory).absolute()
    _require(not directory.exists() and directory.parent.is_dir() and not _linked(directory)
             and not any(_linked(p) for p in directory.parents)
             and directory.resolve().is_relative_to((ROOT / 'artifacts/interpretability').resolve())
             and not any(directory.resolve().is_relative_to(p.resolve()) or p.resolve().is_relative_to(directory.resolve())
                         for p in [bundle, *roots.values()]), 'New disjoint independent execution output required')
    directory.mkdir(exist_ok=False)
    raw_plan = plan_path.read_bytes()
    _require(_sha(raw_plan) == expected_plan_sha256, 'Plan changed before attempt claim')
    with (directory / 'pipeline_plan.json').open('xb') as stream:
        stream.write(raw_plan)
    pins = _pins()
    phase = 'preflight'
    n = 1 if plan['mode'] == 'single_reference' else 6
    counts = dict(loader_dispatch_attempts=0, checkpoint_loads=0, meta_constructions=0,
        forward_attempts=0, forward_attempts_known_lower_bound=0, completed_capture_count=0, input_backward_calls=0)
    prepared = checkpoint = loaded = before = after = None
    records, global_guard = [], None
    materializer_sha = None
    child_output = None
    pending_child = False

    def deadline():
        if time.monotonic() - started > max_seconds:
            raise TimeoutError('Loaded-parent pipeline cooperative deadline exceeded')
        declaration = worker_check()
        _require(type(declaration) is dict and canonical_pipeline_json(declaration) == canonical_pipeline_json(dict(plan['resource'], worker_pid=os.getpid())),
                 'Exact independent mode/PID/count/finite worker declarations required')

    try:
        deadline()  # Before preflight or any heavy import; not OS authentication.
        prepared = _prepare(plan, plan_path, expected_plan_sha256, roots, bundle, directory, deadline)
        fixed = prepared['spec']['artifacts']['checkpoint']
        initial_identity, initial_sha = _hash_file(prepared['checkpoint_path'], fixed['sha256'], fixed['bytes'], deadline)
        checkpoint = dict(sha256=fixed['sha256'], bytes=fixed['bytes'], identity_before=list(initial_identity),
            identity_after=None, final_sha256=None)
        phase = 'heavy_import'
        deadline()
        runtime = _runtime()
        phase = 'parent_loader'
        deadline()
        counts['loader_dispatch_attempts'] = 1
        counts['checkpoint_loads'] = counts['meta_constructions'] = None
        model, materializer = runtime.load_parent(prepared['inputs']['parent_spec']['path'],
            prepared['inputs']['architecture']['path'], expected_spec_sha256=plan['bindings']['parent_spec']['sha256'],
            roots=roots, expected_architecture_sha256=plan['bindings']['architecture']['sha256'],
            expected_architecture_bytes=plan['bindings']['architecture']['bytes'], max_seconds=min(90., max_seconds - (time.monotonic() - started)))
        materializer = validate_materializer_report(materializer)
        _require(all(materializer['source_sha256'][name] == pins[name] for name in materializer['source_sha256']),
                 'Materializer project source chain differs')
        _require(materializer['mode'] == REAL_MODE and materializer['checkpoint']['sha256'] == fixed['sha256']
                 and materializer['checkpoint']['bytes'] == fixed['bytes']
                 and materializer['architecture']['sha256'] == plan['bindings']['architecture']['sha256']
                 and materializer['architecture']['bytes'] == plan['bindings']['architecture']['bytes'],
                 'Materialized candidate does not bind the original checkpoint/architecture files')
        _require(materializer['materialization']['torch_load_calls'] == 1
                 and materializer['materialization']['materialized_meta_branch_constructions'] == 1,
                 'One strict parent load and one meta branch required')
        counts['checkpoint_loads'] = counts['meta_constructions'] = 1
        materializer_sha = _sha(_write(directory / 'materializer_report.json', materializer))
        loaded = _guard(model, runtime, deadline)
        batch = _batch(prepared, plan, runtime, deadline)
        before = _guard(model, runtime, deadline)
        _require(before == loaded, 'Loaded model identity/state/buffers drifted before capture')
        (directory / 'output').mkdir(exist_ok=False)
        child_output = directory / 'output' / plan['outputs']['case_id']
        phase = 'capture_or_controls'
        deadline()
        pending_child = True
        origin = 'synthetic_fixture' if plan['evidence_origin'] == 'synthetic_fixture' else 'provided_model_unverified'
        remaining = min(120., max_seconds - (time.monotonic() - started))
        if n == 1:
            result = runtime.capture(model, batch, child_output, partition=plan['sample']['partition'], origin=origin,
                prepared_duration_s=prepared['descriptor']['context']['prepared_duration_s'], max_seconds=remaining)
        else:
            current_bytes = sum(q.stat().st_size for q in directory.rglob('*') if q.is_file())
            result = runtime.controls(model, batch, prepared['control'], child_output, partition=plan['sample']['partition'], origin=origin,
                prepared_duration_s=prepared['descriptor']['context']['prepared_duration_s'], max_seconds=remaining,
                max_total_bytes=min(256 * 1024**2, plan['resource']['maximum_output_bytes'] - current_bytes - 256 * 1024))
        _require(type(result.get('reported_forward_attempts')) is int and result['reported_forward_attempts'] == n,
                 'New child forward declaration differs from frozen mode')
        counts.update(forward_attempts=n, forward_attempts_known_lower_bound=n, completed_capture_count=n)
        pending_child = False
        _require(_sha((child_output / 'manifest.json').read_bytes()) == result['manifest_sha256'], 'New child manifest differs')
        after = _guard(model, runtime, deadline)
        _require(after == loaded, 'Loaded model identity/state/buffers drifted after calls')
        records, global_guard = _records(child_output, plan, loaded, prepared['control'], prepared, pins)
        phase = 'final_original_file_guards'
        final_identity, final_sha = _hash_file(prepared['checkpoint_path'], fixed['sha256'], fixed['bytes'], deadline)
        checkpoint.update(identity_after=list(final_identity), final_sha256=final_sha)
        _require(initial_identity == final_identity and initial_sha == final_sha, 'Mapped original checkpoint changed through all calls')
        for source in prepared['guards']:
            identity, _ = _hash_file(source['path'], source['sha256'], source['bytes'], deadline)
            _require(identity == source['identity'], 'Original input identity changed across the whole pipeline')
        _require(_pins() == pins and plan_path.read_bytes() == raw_plan, 'Pipeline source or raw plan changed')
        receipt = build_loaded_parent_receipt(plan=plan, plan_file_sha256=expected_plan_sha256,
            preflight_manifest_sha256=prepared['preflight']['manifest_sha256'],
            preflight_report_sha256=prepared['preflight_report_sha256'], materializer_report_sha256=materializer_sha,
            parent_spec_file_sha256=plan['bindings']['parent_spec']['sha256'],
            parent_spec_semantic_sha256=parent_spec_sha256(prepared['spec']), checkpoint=checkpoint,
            loaded_guard=loaded, before_call_guard=before, after_calls_guard=after,
            records=records, control_global_guard=global_guard, reported_counts=counts,
            source_sha256=pins, elapsed_seconds=time.monotonic() - started, max_seconds=max_seconds)
        _write(directory / 'pipeline_receipt.json', receipt)
        members = {}
        for path in directory.rglob('*'):
            _require(not _linked(path), 'Linked execution output refused')
            if path.is_file():
                _require(len(members) < 128, 'Finite output member limit exceeded')
                raw = path.read_bytes()
                members[path.relative_to(directory).as_posix()] = dict(bytes=len(raw), sha256=_sha(raw))
        _require(sum(v['bytes'] for v in members.values()) + 65536 <= plan['resource']['maximum_output_bytes'], 'Outer output budget exceeded')
        deadline()
        _require(_pins() == pins, 'Source drift during final publication')
        for source in prepared['guards']:
            _require(_regular(source['path'], source['bytes']) == source['identity'], 'Original input changed before publication')
        raw = _write(directory / 'manifest.json', dict(schema_version=1, files=members))
        deadline()
        return dict(status='loaded_candidate_state_to_fresh_trace_declarations_bound_not_real_parent_verified',
            manifest_sha256=_sha(raw), reported_counts=dict(counts), physical_execution_independently_authenticated=False,
            trained_parent_bound=False, execution_authorized=False)
    except Exception as error:
        if pending_child:
            counts['forward_attempts'] = None
            try:
                failure = _json((child_output / 'failure.json').read_bytes())
                attempts = failure.get('reported_forward_attempts')
                lower = failure.get('known_reported_forward_attempts_lower_bound', attempts if type(attempts) is int else 0)
                completed = failure.get('completed_reference_captures', 0)
                _require((attempts is None or type(attempts) is int and 0 <= attempts <= n)
                         and type(lower) is int and type(completed) is int and 0 <= completed <= lower <= n,
                         'Child failure count is invalid or unknown')
                counts.update(forward_attempts=attempts, forward_attempts_known_lower_bound=lower, completed_capture_count=completed)
            except Exception:
                pass  # Unknown is retained; never assume a missing receipt means0.
        marker = directory / 'manifest.json'
        if marker.exists():
            marker.rename(directory / 'incomplete_manifest.json')
        error_text = str(error)
        encoded_error = error_text.encode('utf-8', errors='replace')
        _write(directory / 'failure_error_details.json', dict(error_type=type(error).__name__,
            original_message_bytes=len(encoded_error), retained_message=encoded_error[:2*1024**2].decode('utf-8', errors='replace'),
            message_truncated=len(encoded_error)>2*1024**2))
        summary = error_text[:4096] or type(error).__name__ + ' (empty message)'
        failure_receipt = build_loaded_parent_failure(plan=plan, plan_file_sha256=expected_plan_sha256,
            phase=phase, error_type=type(error).__name__[:128], error=summary, reported_counts=counts,
            source_sha256=pins, preflight_manifest_sha256=None if prepared is None else prepared['preflight']['manifest_sha256'],
            preflight_report_sha256=None if prepared is None else prepared['preflight_report_sha256'],
            materializer_report_sha256=materializer_sha, parent_spec_semantic_sha256=None if prepared is None else parent_spec_sha256(prepared['spec']),
            checkpoint=checkpoint, loaded_guard=loaded, before_call_guard=before, after_calls_guard=after,
            records=records, control_global_guard=global_guard)
        _write(directory / 'failure.json', failure_receipt)
        raise
