"""Stdlib same-loaded pixel-case and two-gate scope saved-evidence reader.

Ten saved tensors can establish exact score bytes and rounded GxI products,
not that the gradient is a derivative or that numerical quality has passed.
No model, native broker, weight deserializer or old case is imported/executed.
"""
from __future__ import annotations

import math
from pathlib import Path, PureWindowsPath
import struct
import time

from .visual_v0_loaded_scope_readback import (
    BASE_PIN, JOB_PIN, FORCED_ENV, _require, _hex, _sha, _json, _same,
    canonical_loaded_scope_json as canonical, _stable, _inventory, _unlinked,
    _jsonl, _snapshot, _admission, _memory, _events, validate_loaded_scope_job_observation,
)
from .visual_v0_loaded_parent_readback import (
    PREFLIGHT_MEMBERS, _checkpoint, _join_preflight, _join_source_map, PREFLIGHT_SOURCE_NAMES,
)
from .visual_v0_loaded_pixel_contract import (
    validate_loaded_pixel_plan, loaded_pixel_plan_sha256, join_file_preflight_plan,
    validate_loaded_pixel_receipt,
)
from .visual_v0_mmap_contract import REAL_MODE, validate_materializer_report
from .visual_v0_pipeline_contract import validate_visual_v0_pipeline_plan, pipeline_plan_sha256
from .visual_v0_pixel_contract import validate_pixel_descriptor
from .visual_v0_pixel_readback import EXPECTED_MEMBERS as PIXEL_MEMBERS, verify_visual_v0_pixel_probe
from .visual_v0_loaded_pixel_scope_contract import (
    PHASE_ID, WORKER_SOURCE, BASE_SOURCE, JOB_SOURCE, INSTALLED_SOURCES,
    validate_loaded_scope_request, loaded_scope_request_sha256,
    validate_loaded_scope_handshake, validate_loaded_scope_permit,
)

WORK_PACKAGE = 'VISUAL-V0-LOADED-PIXEL-SAVED-READBACK-001'
POLICY_SOURCE = 'configs/interpretability_loaded_pixel_scope_v1.json'
MAX_JSON_BYTES = 1024 * 1024
MAX_MANIFEST_BYTES = 256 * 1024
MAX_CASE_BYTES = 66 * 1024**2
MAX_SCOPE_BYTES = 74 * 1024**2
CASE_TOP = {'pixel_plan.json', 'materializer_report.json', 'pixel_receipt.json'}
SCOPE_JSON = {'request_snapshot.json', 'candidate_readiness.json', 'source_before.json', 'source_after.json',
    'supervisor_claim.json', 'admission.json', 'permit_admission.json', 'OS_job_assigned_before_handshake.json',
    'worker_ready.json', 'execution_permit.json', 'worker_receipt.json', 'process_receipt.json', 'cleanup_receipt.json'}
SCOPE_TOP = SCOPE_JSON | {'stdout.log', 'stderr.log', 'events.jsonl', 'resource_observations.jsonl'}


def _manifest(raw, *, maximum=MAX_SCOPE_BYTES):
    value = _json(raw)
    _require(type(value) is dict and set(value) == {'schema_version', 'files'}
        and type(value['schema_version']) is int and value['schema_version'] == 1
        and type(value['files']) is dict and 1 <= len(value['files']) <= 64, 'Bounded loaded-pixel schema1 manifest required')
    total = 0
    for name, row in value['files'].items():
        _require(type(name) is str and name and not name.startswith('/') and '\\' not in name and ':' not in name
            and all(part not in ('', '.', '..') for part in name.split('/')), 'Safe relative pixel member required')
        _require(type(row) is dict and set(row) == {'bytes', 'sha256'} and type(row['bytes']) is int
            and 0 <= row['bytes'] <= maximum and _hex(row['sha256']), 'Exact pixel member bytes/SHA required')
        total += row['bytes']
    _require(total <= maximum and len({name.casefold() for name in value['files']}) == len(value['files']),
        'Pixel manifest total byte limit or case aliases refused')
    return value['files']


def _case_members(plan):
    prefix = 'output/' + plan['outputs']['probe_id']
    return CASE_TOP | {'preflight/' + name for name in PREFLIGHT_MEMBERS | {'manifest.json'}} | {
        prefix + '/' + name for name in PIXEL_MEMBERS | {'manifest.json'}}


def _pixel_request(raw, plan_raw, expected_request_sha256):
    _require(_hex(expected_request_sha256) and _sha(raw) == expected_request_sha256, 'Explicit raw loaded-pixel request SHA differs')
    value = _json(raw)
    _require(type(value) is dict and value.get('action') == 'execute_pixel', 'Pixel scope refuses score-only, probe and FD actions')
    plan = validate_loaded_pixel_plan(_json(plan_raw))
    request = validate_loaded_scope_request(value, pipeline_plan=plan)
    _require(loaded_scope_request_sha256(request, pipeline_plan=plan) == expected_request_sha256
        and request['pipeline']['plan_sha256'] == _sha(plan_raw) and request['pipeline']['plan_bytes'] == len(plan_raw),
        'Loaded-pixel request/plan canonical-LF byte binding differs')
    _require((set(INSTALLED_SOURCES) | {POLICY_SOURCE}) <= set(request['source_sha256'])
        and request['source_sha256'][BASE_SOURCE] == BASE_PIN and request['source_sha256'][JOB_SOURCE] == JOB_PIN,
        'Original shared-lease/Job and complete installed/policy source declarations required')
    return request, plan


def _join_pixel_probe(probe, *, plan, receipt, rgb, expected_manifest_sha256, expected_probe_sha256):
    probe = validate_pixel_descriptor(probe)
    context, guard = probe['context'], receipt['loaded_guard']
    origin = 'synthetic_fixture' if plan['evidence_origin'] == 'synthetic_fixture' else 'provided_model_unverified'
    _require(probe['trace_id'] == plan['outputs']['probe_id']
        and context['sample_id'] == plan['sample']['sample_id'] and context['partition'] == plan['sample']['partition']
        and context['origin'] == origin and context['target_index'] == plan['sample']['label_index']
        and context['target_class'] == plan['target']['name'], 'Pixel child fixed sample/origin/initial label differs')
    _same(context['frame_mask'], [rgb['frame_mask']], 'Pixel child/original RGB mask differs')
    _same(context['frame_times_s'], [rgb['frame_times_s']], 'Pixel exact FP32 times differ')
    _same(context['prepared_duration_s'], rgb['prepared_duration_s'], 'Pixel prepared duration differs')
    record = receipt['probe_record']
    _require(record['manifest_sha256'] == expected_manifest_sha256 and record['probe_sha256'] == expected_probe_sha256
        and record['source_sha256'] == probe['source_sha256'] == receipt['source_sha256']['analysis/interpretability/visual_v0_pixel_probe.py'],
        'Pixel child raw metadata/source pins differ')
    guards = probe['state_guards']
    for key in ('state_before_sha256', 'state_after_sha256'):
        _require(guards[key] == record[key] == guard['state_sha256'], 'Same-loaded pixel state guard differs')
    for key in ('buffers_before_sha256', 'buffers_after_sha256'):
        _require(guards[key] == record[key] == guard['buffers_sha256'], 'Same-loaded pixel all-buffer guard differs')
    # Parameter-grad/requires hashes have DIFFERENT preimage schemas in the old
    # pixel producer and new outer guard. Their before/after pairs are validated
    # within each schema, never falsely compared across the two implementations.
    records = {row['name']: row for row in probe['records']}
    inputs = {name.split('/', 1)[1]: row['sha256'] for name, row in records.items() if name.startswith('input/')}
    _same(inputs, record['input_records_sha256'], 'Pixel receipt/input record pins differ')
    _require(inputs['frames'] == rgb['normalized_frames_sha256'], 'Pixel original normalized frame SHA differs')
    sides = {'frame_mask': bytes(rgb['frame_mask']),
        'frame_times_s': b''.join(struct.pack('<f', value) for value in rgb['frame_times_s']),
        'labels': struct.pack('<q', plan['sample']['label_index'])}
    for name, raw in sides.items():
        _require(inputs[name] == _sha(raw), 'Pixel original fixed sidebuffer differs: ' + name)
    return probe


def verify_visual_v0_loaded_pixel_case(directory, *, expected_manifest_sha256, checkpoint_path,
        expected_checkpoint_sha256, expected_checkpoint_bytes, max_seconds=90):
    """One new pixel child reader and one external checkpoint byte stream, no load."""
    _require(_hex(expected_manifest_sha256) and _hex(expected_checkpoint_sha256)
        and type(expected_checkpoint_bytes) is int and 0 < expected_checkpoint_bytes <= 4 * 1024**3,
        'Explicit loaded-pixel case and checkpoint file pins required')
    _require(type(max_seconds) in (int, float) and math.isfinite(max_seconds) and 0 < max_seconds <= 120,
        'Finite cooperative loaded-pixel readback deadline required')
    started = time.monotonic()
    def deadline():
        if time.monotonic() - started > max_seconds:
            raise TimeoutError('Loaded-pixel case saved readback deadline exceeded')
    try:
        root = Path(directory).absolute(); _unlinked(root, directory=True)
        marker, marker_id = _stable(root / 'manifest.json', MAX_MANIFEST_BYTES, deadline)
        _require(_sha(marker) == expected_manifest_sha256, 'External loaded-pixel case manifest SHA differs')
        files = _manifest(marker, maximum=MAX_CASE_BYTES); consumed = {'manifest.json': marker_id}
        def member(name):
            _require(name in files, 'Loaded-pixel saved member missing: ' + name)
            row = files[name]; raw, identity = _stable(root / name, min(MAX_JSON_BYTES, row['bytes']), deadline)
            _require(len(raw) == row['bytes'] and _sha(raw) == row['sha256'], 'Loaded-pixel metadata bytes/SHA differ: ' + name)
            consumed[name] = identity
            return raw
        plan_raw = member('pixel_plan.json'); plan = validate_loaded_pixel_plan(_json(plan_raw))
        materializer_raw = member('materializer_report.json'); materializer = validate_materializer_report(_json(materializer_raw))
        _require(materializer['mode'] == REAL_MODE, 'Original B16 REAL_MODE materializer declaration required')
        receipt_raw = member('pixel_receipt.json'); receipt = validate_loaded_pixel_receipt(_json(receipt_raw), plan)
        _require(receipt['plan_file_sha256'] == _sha(plan_raw) and receipt['plan_semantic_sha256'] == loaded_pixel_plan_sha256(plan)
            and receipt['materializer_report_sha256'] == _sha(materializer_raw), 'Pixel raw-file/semantic plan or materializer pin differs')
        expected = _case_members(plan)
        _require(set(files) == expected, 'Exact21-member loaded pixel case closure required')
        initial = _inventory(root, expected | {'manifest.json'})
        _require(all(initial[name] == identity for name, identity in consumed.items())
            and all(initial[name][2] == row['bytes'] for name, row in files.items()), 'Pixel initial member identities/bytes differ')
        def bind_inner(prefix, keys):
            raw = member(prefix + '/manifest.json'); inner = _manifest(raw, maximum=MAX_CASE_BYTES)
            _require(set(inner) == keys, 'Exact loaded-pixel child manifest members required')
            for name, row in inner.items():_same(row, files[prefix + '/' + name], 'Pixel inner/outer manifest row differs')
            return raw
        preflight_marker = bind_inner('preflight', PREFLIGHT_MEMBERS)
        pixel_prefix = 'output/' + plan['outputs']['probe_id']
        pixel_marker = bind_inner(pixel_prefix, PIXEL_MEMBERS)
        _require(receipt['preflight_manifest_sha256'] == _sha(preflight_marker)
            and receipt['preflight_report_sha256'] == files['preflight/preflight_report.json']['sha256'], 'Pixel preflight report/marker file pins differ')
        preflight = {}
        for name in PREFLIGHT_MEMBERS:
            raw = member('preflight/' + name); preflight[name] = raw if name == 'plan_snapshot.json' else _json(raw)
        file_plan_raw = preflight['plan_snapshot.json']; file_plan = validate_visual_v0_pipeline_plan(_json(file_plan_raw))
        join_file_preflight_plan(plan, file_plan)
        _require(receipt['file_preflight_plan_file_sha256'] == _sha(file_plan_raw)
            and receipt['file_preflight_plan_semantic_sha256'] == pipeline_plan_sha256(file_plan)
            and receipt['parent_spec_file_sha256'] == file_plan['bindings']['parent_spec']['sha256'],
            'Zero-call file-preflight raw/semantic/parent spec pins differ')
        _require(receipt['checkpoint']['sha256'] == expected_checkpoint_sha256 and receipt['checkpoint']['bytes'] == expected_checkpoint_bytes,
            'Loaded-pixel explicit external checkpoint pins differ before IO')
        joined = _join_preflight(file_plan, file_plan_raw, preflight, materializer, expected_checkpoint_sha256, expected_checkpoint_bytes)
        _require(receipt['parent_spec_semantic_sha256'] == joined['parent']['parent_spec_sha256'], 'Pixel parent semantic pin differs')
        _join_source_map(joined['report'].get('source_sha256'), receipt['source_sha256'], PREFLIGHT_SOURCE_NAMES, 'pixel zero-call file preflight')
        for name, pin in materializer['source_sha256'].items():
            _require(receipt['source_sha256'].get(name) == pin, 'Pixel materializer/runtime source pin differs')
        _require(receipt['source_sha256']['src/avemotion/models.py'] == materializer['model_source_sha256'], 'Original model source declaration differs')
        checkpoint, checkpoint_id = _checkpoint(checkpoint_path, sha256=expected_checkpoint_sha256, size=expected_checkpoint_bytes, deadline=deadline)
        deadline()
        child = verify_visual_v0_pixel_probe(root / pixel_prefix, expected_manifest_sha256=_sha(pixel_marker))
        _require(child['expected_manifest_sha256'] == _sha(pixel_marker)
            and child['probe_sha256'] == files[pixel_prefix + '/probe.json']['sha256']
            and child['recorded_model_forward_calls'] == 2 and child['recorded_input_backward_calls'] == 1,
            'Pixel child saved metadata/count declarations differ')
        probe = _join_pixel_probe(child['probe'], plan=plan, receipt=receipt, rgb=joined['rgb'],
            expected_manifest_sha256=_sha(pixel_marker), expected_probe_sha256=child['probe_sha256'])
        _require(_inventory(root, expected | {'manifest.json'}) == initial, 'Pixel saved case identity or closure changed')
        _require(_stable(root / 'manifest.json', MAX_MANIFEST_BYTES, deadline)[0] == marker, 'Loaded-pixel manifest changed')
        checkpoint_path = Path(checkpoint_path).absolute(); _unlinked(checkpoint_path)
        from .visual_v0_loaded_parent_readback import _identity
        _require(_identity(checkpoint_path.stat()) == checkpoint_id, 'Checkpoint current file identity changed during pixel readback')
        deadline()
        return dict(schema_version=1, work_package=WORK_PACKAGE, status='saved_same_loaded_pixel_case_and_GxI_product_consistent_not_gradient_quality_authenticated',
            expected_manifest_sha256=expected_manifest_sha256, pixel_plan_file_sha256=_sha(plan_raw), pixel_plan_semantic_sha256=loaded_pixel_plan_sha256(plan),
            file_preflight_plan_file_sha256=_sha(file_plan_raw), file_preflight_calls_are_zero_model_declarations=True,
            saved_member_count=len(files), total_saved_member_bytes=sum(row['bytes'] for row in files.values()),
            sample=plan['sample'], fixed_target=plan['target'], declared_loaded_guard=receipt['loaded_guard'],
            outer_global_guard_declarations=receipt['outer_global_guard'], reported_producer_counts=receipt['reported_counts'],
            checkpoint_current_file_readback=checkpoint, checkpoint_stream_hash_passes=1, pixel_reader_invocations=1,
            pixel_readback=child, saved_same_loaded_state_buffer_and_input_pins_joined=True,
            parameter_grad_requires_hashes_checked_within_each_schema_not_cross_compared=True,
            named_layer_activations_captured=False, gradient_is_model_derivative_independently_verified=False,
            gradient_numerical_quality_verified=False, FD_IG_or_ranking_quality_verified=False,
            trained_parent_bound=False, media_ROI_AV_authenticated=False, real_model_capacity_admitted=False,
            execution_or_scientific_admission=False, model_or_OS_execution_independently_attested=False,
            new_checkpoint_loads=0, new_model_constructions=0, new_model_forwards=0, new_input_backwards=0,
            reader_imported_Torch_NumPy_or_native_broker=False, elapsed_seconds=time.monotonic() - started)
    except (OSError, UnicodeError, KeyError, TypeError, IndexError, OverflowError, RecursionError, struct.error) as error:
        raise ValueError('Stable bounded complete same-loaded pixel saved case required') from error


def validate_visual_v0_loaded_pixel_scope_evidence(request_raw, plan_raw, metadata, pixel_receipt, *,
        expected_request_sha256, file_sha256, case_manifest_sha256):
    """Pure declaration join; native/model execution and same-object claims stay unverified."""
    request, plan = _pixel_request(request_raw, plan_raw, expected_request_sha256)
    loaded = validate_loaded_pixel_receipt(pixel_receipt, plan)
    _require(type(metadata) is dict and set(metadata) == SCOPE_JSON - {'request_snapshot.json'}
        and type(file_sha256) is dict and set(file_sha256) == SCOPE_TOP
        and all(_hex(value) for value in file_sha256.values()) and _hex(case_manifest_sha256),
        'Exact candidate scope metadata and top-file SHA map required')
    _require(file_sha256['request_snapshot.json'] == expected_request_sha256, 'Manifest/raw request pin differs')
    for name, value in metadata.items():
        _require(_sha(canonical(value) + b'\n') == file_sha256[name], 'Saved metadata/raw file SHA differs: ' + name)
    sources, policy = request['source_sha256'], request['resource_policy']
    for name in ('source_before.json', 'source_after.json'):
        _same(metadata[name], sources, 'Saved candidate before/after source map differs')
    _same(metadata['candidate_readiness.json'], dict(original_role_locators_and_sizes_present=True,
        checkpoint_payload_or_training_not_authenticated=True, actual_model_calls=0, parent_or_resource_capacity_verified=False),
        'Pre-dispatch candidate locator readiness cannot authenticate payload, training or capacity')
    _require(all(sources.get(name) == pin for name, pin in loaded['source_sha256'].items()),
        'Loaded-case and broker source declarations differ')
    counts = dict(checkpoint_loads=1, meta_constructions=1,
        forward_attempts=plan['resource']['maximum_model_forwards'], input_backward_calls=1)
    process = metadata['process_receipt.json']
    fields = {'status', 'action', 'request_sha256', 'worker_spawned', 'worker_pid', 'supervisor_pid', 'worker_reaped',
        'exit_code', 'termination_reason', 'elapsed_seconds', 'job', 'memory_observations', 'maximum_observations',
        'stdout_sha256', 'stderr_sha256', 'reported_worker_counts', 'source_before_after_equal',
        'model_capacity_or_scientific_qualification', 'disk_limits_are_polling_not_OS_quota', 'resource_peaks_are_commit_not_RAM_capacity'}
    _require(type(process) is dict and set(process) == fields and process['status'] == 'completed'
        and process['action'] == 'execute_pixel' and process['request_sha256'] == expected_request_sha256
        and process['worker_spawned'] is True and process['worker_reaped'] is True
        and type(process['exit_code']) is int and process['exit_code'] == 0 and process['termination_reason'] is None,
        'Completed exact owned candidate process/reaping declarations required')
    pid, ppid = process['worker_pid'], process['supervisor_pid']
    assignment = metadata['OS_job_assigned_before_handshake.json']
    _require(type(assignment) is dict and set(assignment) == {'handshake', 'job', 'seq'}
        and type(assignment['seq']) is int and assignment['seq'] > 0, 'Exact saved candidate Job/first-handshake assignment required')
    handshake = assignment['handshake']
    _require(type(handshake) is dict and _hex(handshake.get('nonce')), 'Saved candidate nonce required')
    nonce = handshake['nonce']
    validate_loaded_scope_handshake(handshake, request, expected_request_sha256=expected_request_sha256,
        expected_nonce=nonce, worker_pid=pid, supervisor_pid=ppid, pipeline_plan=plan)
    for job in (assignment['job'], process['job']):
        validate_loaded_scope_job_observation(job, worker_pid=pid, process_commit_limit_bytes=policy['maximum_process_commit_bytes'])
    ready = dict(schema_version=1, phase_id=PHASE_ID, action='execute_pixel', request_sha256=expected_request_sha256,
        nonce=nonce, worker_pid=pid, supervisor_pid=ppid, profile_id=policy['profile_id'], source_before_verified=True, heavy_imports_before_ready=0)
    _same(metadata['worker_ready.json'], ready, 'Candidate must be zero-heavy at its first ready gate')
    validate_loaded_scope_permit(metadata['execution_permit.json'], expected_request_sha256=expected_request_sha256,
        expected_nonce=nonce, worker_pid=pid, supervisor_pid=ppid)
    _admission(metadata['admission.json'], policy); _admission(metadata['permit_admission.json'], policy)
    worker = dict(schema_version=1, phase_id=PHASE_ID, status='completed', action='execute_pixel', request_sha256=expected_request_sha256,
        worker_pid=pid, supervisor_pid=ppid, nonce=nonce, profile_id=policy['profile_id'], ready_sha256=file_sha256['worker_ready.json'],
        permit_sha256=file_sha256['execution_permit.json'], source_before_after_equal=True, reported_counts=counts,
        heavy_runtime_imported=True, pixel_job_does_not_establish_FD_numerical_quality_or_parent=True, actual_parent_or_scientific_admission=False,
        torch_thread_settings=dict(intra_op=1, inter_op=1),
        result=dict(status='same_loaded_fixed_logit_pixel_candidate_saved_not_numeric_quality_or_parent_verified',
            manifest_sha256=case_manifest_sha256, reported_counts=counts, detailed_reported_counts=loaded['reported_counts'],
            trained_parent_bound=False, real_visual_numeric_admission=False, execution_authorized=False))
    _same(metadata['worker_receipt.json'], worker, 'Candidate worker terminal/gates/case-manifest/count declarations differ')
    _same(process['reported_worker_counts'], counts, 'Candidate count projection differs from mode-specific loaded case')
    for key, expected in (('source_before_after_equal', True), ('model_capacity_or_scientific_qualification', False),
            ('disk_limits_are_polling_not_OS_quota', True), ('resource_peaks_are_commit_not_RAM_capacity', True)):
        _require(process[key] is expected, 'Candidate process cannot promote scientific or capacity authority')
    _require(type(process['elapsed_seconds']) in (int, float) and math.isfinite(process['elapsed_seconds'])
        and 0 <= process['elapsed_seconds'] < policy['maximum_worker_seconds']
        and type(process['maximum_observations']) is int and process['maximum_observations'] == 2500
        and type(process['memory_observations']) is list and 1 <= len(process['memory_observations']) <= 2501,
        'Saved finite successful candidate time/observation count required')
    unavailable = sum(not _memory(value, pid) for value in process['memory_observations'])
    _require(process['stdout_sha256'] == file_sha256['stdout.log'] and process['stderr_sha256'] == file_sha256['stderr.log'],
        'Candidate stdout/stderr saved hashes differ')
    _same(metadata['cleanup_receipt.json'], dict(lease_acquired=True, lease_released=True, worker_reaped=True,
        original_lease_bytes_matched=True, unknown_spawn_does_not_release_lease=False, cleanup_errors=[]),
        'Candidate child must be reaped before successful original lease cleanup')
    claim = metadata['supervisor_claim.json']
    claim_fields = {'request_sha256', 'supervisor_pid', 'command', 'python_executable_FILE_sha256', 'loaded_process_image_sha256',
        'source_sha256', 'controlled_paths_after_stdlib', 'import_contract', 'forced_worker_environment', 'isolated_no_site_no_bytecode'}
    _require(type(claim) is dict and set(claim) == claim_fields and claim['request_sha256'] == expected_request_sha256
        and type(claim['supervisor_pid']) is int and claim['supervisor_pid'] == ppid
        and claim['python_executable_FILE_sha256'] == request['python_executable_sha256']
        and claim['loaded_process_image_sha256'] is None and claim['isolated_no_site_no_bytecode'] is True,
        'Candidate supervisor PID/request/executable FILE declaration differs')
    _same(claim['source_sha256'], sources, 'Supervisor/candidate source map differs')
    _same(claim['forced_worker_environment'], FORCED_ENV, 'Declared offline CPU environment differs')
    command, paths, imports = claim['command'], claim['controlled_paths_after_stdlib'], claim['import_contract']
    _require(type(command) is list and len(command) == 8 and command[0] == request['python_executable']
        and command[1:5] == ['-I', '-S', '-B', '-u'] and command[6] == '--worker'
        and type(command[5]) is str and command[5].replace('\\', '/').endswith('/' + WORKER_SOURCE)
        and type(command[7]) is str and command[7] and type(paths) is list and len(paths) == 3
        and all(type(path) is str for path in paths), 'Exact standalone candidate command and controlled paths required')
    base = PureWindowsPath(paths[0])
    _require(base.is_absolute() and PureWindowsPath(paths[1]) == base / 'src'
        and PureWindowsPath(paths[2]) == base / '.venv/Lib/site-packages' and PureWindowsPath(command[5]) == base / WORKER_SOURCE,
        'Candidate worker and controlled imports must share the declared project root')
    origins = {name: str(base / relative) for name, relative in (
        ('torch', '.venv/Lib/site-packages/torch/__init__.py'), ('numpy', '.venv/Lib/site-packages/numpy/__init__.py'),
        ('transformers', '.venv/Lib/site-packages/transformers/__init__.py'), ('avemotion', 'src/avemotion/__init__.py'))}
    _require(type(imports) is dict and set(imports) == {'package_spec_origins', 'package_imports_performed'}
        and imports['package_imports_performed'] is False and type(imports['package_spec_origins']) is dict
        and set(imports['package_spec_origins']) == set(origins)
        and all(PureWindowsPath(imports['package_spec_origins'][key]) == PureWindowsPath(path) for key, path in origins.items()),
        'Package origins at readiness must remain find-spec declarations without imports')
    return dict(request=request, plan=plan, pixel_receipt=loaded, worker_pid=pid, supervisor_pid=ppid, nonce=nonce,
        reported_counts=counts, unavailable_final_memory_observations=unavailable)


def verify_visual_v0_loaded_pixel_scope(directory, *, expected_manifest_sha256, expected_request_sha256,
        checkpoint_path, expected_checkpoint_sha256, expected_checkpoint_bytes, max_seconds=120):
    """One complete new pixel scope; its case streams weights and reads probe once."""
    _require(_hex(expected_manifest_sha256) and _hex(expected_request_sha256) and _hex(expected_checkpoint_sha256)
        and type(expected_checkpoint_bytes) is int and 0 < expected_checkpoint_bytes <= 4 * 1024**3,
        'Explicit scope/request/checkpoint file pins required')
    _require(type(max_seconds) in (int, float) and math.isfinite(max_seconds) and 0 < max_seconds <= 120,
        'Finite saved-pixel-scope cooperative deadline required')
    started = time.monotonic()
    def deadline():
        if time.monotonic() - started > max_seconds:
            raise TimeoutError('Loaded-pixel scope saved-readback deadline exceeded')
    try:
        root = Path(directory).absolute(); _unlinked(root, directory=True)
        marker, marker_id = _stable(root / 'manifest.json', MAX_MANIFEST_BYTES, deadline)
        _require(_sha(marker) == expected_manifest_sha256, 'External loaded-pixel scope manifest differs')
        files = _manifest(marker); consumed = {'manifest.json': marker_id}
        def member(name):
            _require(name in files, 'Pixel scope metadata missing: ' + name)
            row = files[name]; raw, identity = _stable(root / name, min(MAX_JSON_BYTES, row['bytes']), deadline)
            _require(len(raw) == row['bytes'] and _sha(raw) == row['sha256'], 'Pixel scope metadata bytes/SHA differ: ' + name)
            consumed[name] = identity
            return raw
        request_raw = member('request_snapshot.json'); plan_raw = member('case/pixel_plan.json')
        request, plan = _pixel_request(request_raw, plan_raw, expected_request_sha256)
        case_members = _case_members(plan)
        expected = SCOPE_TOP | {'case/manifest.json'} | {'case/' + name for name in case_members}
        _require(set(files) == expected, 'Exact39-member loaded-pixel scope closure required')
        initial = _inventory(root, expected | {'manifest.json'})
        _require(all(initial[name] == identity for name, identity in consumed.items())
            and all(initial[name][2] == row['bytes'] for name, row in files.items()), 'Pixel scope initial member identity/size differs')
        case_marker = member('case/manifest.json'); case_files = _manifest(case_marker, maximum=MAX_CASE_BYTES)
        _require(set(case_files) == case_members, 'Exact21-member child pixel case manifest required')
        for name, row in case_files.items():_same(row, files['case/' + name], 'Pixel scope/case manifest rows differ')
        metadata = {name: _json(member(name)) for name in sorted(SCOPE_JSON - {'request_snapshot.json'})}
        receipt = _json(member('case/pixel_receipt.json'))
        pins = {name: files[name]['sha256'] for name in SCOPE_TOP}
        joined = validate_visual_v0_loaded_pixel_scope_evidence(request_raw, plan_raw, metadata, receipt,
            expected_request_sha256=expected_request_sha256, file_sha256=pins, case_manifest_sha256=_sha(case_marker))
        _require(receipt['checkpoint']['sha256'] == expected_checkpoint_sha256 and receipt['checkpoint']['bytes'] == expected_checkpoint_bytes,
            'Pixel scope/case external checkpoint declarations differ before IO')
        policy = request['resource_policy']
        _require(sum(row['bytes'] for name, row in files.items() if name.startswith('case/')) <= policy['maximum_output_bytes']
            and sum(row['bytes'] for row in files.values()) <= policy['maximum_output_bytes'] + 8 * 1024**2,
            'Saved pixel case/scope output exceeds fixed bounds')
        logs = {}
        for name in ('stdout.log', 'stderr.log', 'events.jsonl', 'resource_observations.jsonl'):
            row = files[name]; limit = policy['maximum_log_bytes_per_stream'] if name in ('stdout.log', 'stderr.log') else 8 * 1024**2
            raw, identity = _stable(root / name, min(limit, row['bytes']), deadline)
            _require(len(raw) == row['bytes'] and _sha(raw) == row['sha256'] and identity == initial[name], 'Pixel scope saved log differs')
            logs[name] = raw
        positions = _events(_jsonl(logs['events.jsonl'], maximum_rows=100), pid=joined['worker_pid'],
            ready_sha=pins['worker_ready.json'], permit_sha=pins['execution_permit.json'],
            assignment_seq=metadata['OS_job_assigned_before_handshake.json']['seq'])
        observations = _jsonl(logs['resource_observations.jsonl']); process = metadata['process_receipt.json']; previous = -1
        _require(len(process['memory_observations']) == len(observations) + 1, 'Pixel monitored/final memory count differs')
        for index, row in enumerate(observations):
            _require(type(row) is dict and set(row) == {'elapsed_seconds', 'resources', 'process'}
                and type(row['elapsed_seconds']) in (int, float) and math.isfinite(row['elapsed_seconds'])
                and previous <= row['elapsed_seconds'] <= process['elapsed_seconds'], 'Pixel resource observation chronology differs')
            previous = row['elapsed_seconds']
            _snapshot(row['resources'], physical_floor=policy['emergency_available_physical_bytes'],
                commit_floor=policy['emergency_system_commit_headroom_bytes'], disk_floor=1)
            _require(_memory(row['process'], joined['worker_pid']), 'Successful pixel monitored counters unavailable')
            _same(row['process'], process['memory_observations'][index], 'Pixel resource/process observations differ')
        deadline()
        child = verify_visual_v0_loaded_pixel_case(root / 'case', expected_manifest_sha256=_sha(case_marker),
            checkpoint_path=checkpoint_path, expected_checkpoint_sha256=expected_checkpoint_sha256,
            expected_checkpoint_bytes=expected_checkpoint_bytes, max_seconds=min(120., max_seconds - (time.monotonic() - started)))
        _require(child['expected_manifest_sha256'] == _sha(case_marker) and child['pixel_plan_file_sha256'] == _sha(plan_raw)
            and child['pixel_reader_invocations'] == child['checkpoint_stream_hash_passes'] == 1,
            'Delegated pixel case plan/manifest/reader-count binding differs')
        _same(child['reported_producer_counts'], receipt['reported_counts'], 'Pixel scope/case complete9 count declarations differ')
        _same(child['declared_loaded_guard'], receipt['loaded_guard'], 'Pixel scope/case loaded identity/state guard differs')
        _require(_inventory(root, expected | {'manifest.json'}) == initial, 'Pixel scope closure/identities changed')
        _require(_stable(root / 'manifest.json', MAX_MANIFEST_BYTES, deadline)[0] == marker, 'Pixel scope manifest changed')
        deadline()
        return dict(schema_version=1, work_package=WORK_PACKAGE,
            status='saved_two_gate_same_loaded_pixel_scope_and_product_consistent_not_derivative_quality_authenticated',
            expected_manifest_sha256=expected_manifest_sha256, request_file_sha256=expected_request_sha256,
            pixel_plan_file_sha256=_sha(plan_raw), phase_id=PHASE_ID, action='execute_pixel',
            profile_id=policy['profile_id'], worker_pid=joined['worker_pid'], supervisor_pid=joined['supervisor_pid'], nonce=joined['nonce'],
            saved_member_count=len(files), total_saved_member_bytes=sum(row['bytes'] for row in files.values()), event_sequence=positions,
            declared_scope_counts=joined['reported_counts'], declared_torch_thread_settings=dict(intra_op=1, inter_op=1),
            thread_settings_are_saved_producer_declarations=True, saved_Job_commit=process['job'],
            unavailable_final_process_memory_observations=joined['unavailable_final_memory_observations'],
            loaded_pixel_case_reader_invocations=1, pixel_probe_reader_invocations=1,
            checkpoint_stream_hash_passes_by_case=1, wrapper_checkpoint_hash_or_deserialization_passes=0, pixel_case_readback=child,
            named_layer_activations_captured=False, gradient_is_model_derivative_independently_verified=False,
            gradient_numerical_quality_verified=False, FD_IG_ranking_or_full_gradient_certificate=False,
            trained_parent_bound=False, media_ROI_AV_authenticated=False, general_model_capacity_admitted=False,
            model_execution_or_OS_history_independently_attested=False, resource_or_scientific_execution_authorized=False,
            reader_started_worker_or_Job=False, new_checkpoint_loads=0, new_model_constructions=0,
            new_model_forwards=0, new_input_backwards=0, reader_imported_Torch_NumPy_or_native_broker=False,
            elapsed_seconds=time.monotonic() - started)
    except (OSError, UnicodeError, KeyError, TypeError, IndexError, OverflowError, RecursionError, struct.error) as error:
        raise ValueError('Stable bounded complete new loaded-pixel scope required') from error
