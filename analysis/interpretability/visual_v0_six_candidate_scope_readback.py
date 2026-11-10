"""Stdlib joins for the new six-candidate Job and its one loaded-parent case.

The old probe reader remains unchanged.  This reader accepts execute_candidate
only; saved gates/counts/threads do not authenticate physical training or capacity.
The checkpoint file is streamed only by the one delegated loaded-case reader.
"""
from __future__ import annotations

import math
from pathlib import Path, PureWindowsPath
import time

from .visual_v0_loaded_scope_readback import (
    BASE_PIN, JOB_PIN, FORCED_ENV, _require, _hex, _sha, _json,
    canonical_loaded_scope_json, _same, _stable, _inventory, _unlinked, _jsonl,
    _snapshot, _admission, _memory, _events, validate_loaded_scope_job_observation,
)
from .visual_v0_six_candidate_scope_contract import (
    PHASE_ID, WORKER_SOURCE, BASE_SOURCE, JOB_SOURCE, INSTALLED_SOURCES,
    validate_loaded_scope_request, loaded_scope_request_sha256,
    validate_loaded_scope_handshake, validate_loaded_scope_permit,
)
from .visual_v0_pipeline_contract import validate_visual_v0_pipeline_plan
from .visual_v0_loaded_parent_contract import validate_loaded_parent_receipt
from .visual_v0_loaded_parent_readback import (
    TOP_MEMBERS as LOADED_TOP, PREFLIGHT_MEMBERS, TRACE_MEMBERS, CONTROL_MEMBERS,
    verify_visual_v0_loaded_parent_case,
)

WORK_PACKAGE = 'VISUAL-V0-SIX-CANDIDATE-SCOPE-SAVED-READBACK-001'
POLICY_SOURCE = 'configs/interpretability_native_six_candidate_scope_v1.json'
MAX_METADATA_BYTES = 1024 * 1024
MAX_MANIFEST_BYTES = 256 * 1024
MAX_SCOPE_BYTES = 266 * 1024**2
TOP_JSON = {'request_snapshot.json', 'candidate_readiness.json', 'source_before.json', 'source_after.json', 'supervisor_claim.json',
    'admission.json', 'permit_admission.json', 'OS_job_assigned_before_handshake.json', 'worker_ready.json',
    'execution_permit.json', 'worker_receipt.json', 'process_receipt.json', 'cleanup_receipt.json'}
TOP_MEMBERS = TOP_JSON | {'stdout.log', 'stderr.log', 'resource_observations.jsonl', 'events.jsonl'}


def _manifest(raw):
    value = _json(raw)
    _require(type(value) is dict and set(value) == {'schema_version', 'files'}
        and type(value['schema_version']) is int and value['schema_version'] == 1
        and type(value['files']) is dict and 1 <= len(value['files']) <= 128,
        'Bounded candidate-scope file manifest required')
    total = 0
    for name, row in value['files'].items():
        _require(type(name) is str and name and not name.startswith('/') and '\\' not in name and ':' not in name
            and all(part not in ('', '.', '..') for part in name.split('/')), 'Safe relative candidate member required')
        _require(type(row) is dict and set(row) == {'bytes', 'sha256'} and type(row['bytes']) is int
            and 0 <= row['bytes'] <= MAX_SCOPE_BYTES and _hex(row['sha256']), 'Exact bounded candidate file bytes/SHA required')
        total += row['bytes']
    _require(total <= MAX_SCOPE_BYTES and len({name.casefold() for name in value['files']}) == len(value['files']),
        'Candidate total bytes or case aliases refused')
    return value['files']


def _candidate_request(raw, plan_raw, expected_request_sha256):
    _require(_hex(expected_request_sha256) and _sha(raw) == expected_request_sha256, 'Explicit raw candidate request SHA differs')
    value = _json(raw)
    _require(type(value) is dict and value.get('action') == 'execute_candidate', 'Candidate scope refuses probe actions')
    plan = validate_visual_v0_pipeline_plan(_json(plan_raw))
    _require(plan['mode'] == 'six_manual_controls' and plan['resource']['maximum_model_forwards'] == 6,
        'This independent six-candidate phase refuses single-reference or one-forward plans')
    request = validate_loaded_scope_request(value, pipeline_plan=plan)
    _require(loaded_scope_request_sha256(request, pipeline_plan=plan) == expected_request_sha256
        and request['pipeline']['plan_sha256'] == _sha(plan_raw) and request['pipeline']['plan_bytes'] == len(plan_raw),
        'Candidate request and saved canonical-LF plan file differ')
    _require((set(INSTALLED_SOURCES) | {POLICY_SOURCE}) <= set(request['source_sha256'])
        and request['source_sha256'][BASE_SOURCE] == BASE_PIN and request['source_sha256'][JOB_SOURCE] == JOB_PIN,
        'Complete original broker lease/Job, installed and policy source declarations required')
    return request, plan


def _case_members(plan):
    prefix = 'output/' + plan['outputs']['case_id']
    child = TRACE_MEMBERS if plan['mode'] == 'single_reference' else CONTROL_MEMBERS
    return LOADED_TOP | {'preflight/' + name for name in PREFLIGHT_MEMBERS | {'manifest.json'}} | {
        prefix + '/' + name for name in child | {'manifest.json'}}


def validate_visual_v0_candidate_scope_evidence(request_raw, plan_raw, metadata, loaded_receipt, *,
        expected_request_sha256, file_sha256, case_manifest_sha256):
    """Pure declaration join; native/model execution and same-object claims stay unverified."""
    request, plan = _candidate_request(request_raw, plan_raw, expected_request_sha256)
    loaded = validate_loaded_parent_receipt(loaded_receipt, plan)
    _require(type(metadata) is dict and set(metadata) == TOP_JSON - {'request_snapshot.json'}
        and type(file_sha256) is dict and set(file_sha256) == TOP_MEMBERS
        and all(_hex(value) for value in file_sha256.values()) and _hex(case_manifest_sha256),
        'Exact candidate scope metadata and top-file SHA map required')
    _require(file_sha256['request_snapshot.json'] == expected_request_sha256, 'Manifest/raw request pin differs')
    for name, value in metadata.items():
        _require(_sha(canonical_loaded_scope_json(value) + b'\n') == file_sha256[name], 'Saved metadata/raw file SHA differs: ' + name)
    sources, policy = request['source_sha256'], request['resource_policy']
    for name in ('source_before.json', 'source_after.json'):
        _same(metadata[name], sources, 'Saved candidate before/after source map differs')
    _same(metadata['candidate_readiness.json'], dict(original_role_locators_and_sizes_present=True,
        checkpoint_payload_or_training_not_authenticated=True, actual_model_calls=0, parent_or_resource_capacity_verified=False),
        'Pre-dispatch candidate locator readiness cannot authenticate payload, training or capacity')
    _require(all(sources.get(name) == pin for name, pin in loaded['source_sha256'].items()),
        'Loaded-case and broker source declarations differ')
    counts = dict(checkpoint_loads=1, meta_constructions=1,
        forward_attempts=plan['resource']['maximum_model_forwards'], input_backward_calls=0)
    process = metadata['process_receipt.json']
    fields = {'status', 'action', 'request_sha256', 'worker_spawned', 'worker_pid', 'supervisor_pid', 'worker_reaped',
        'exit_code', 'termination_reason', 'elapsed_seconds', 'job', 'memory_observations', 'maximum_observations',
        'stdout_sha256', 'stderr_sha256', 'reported_worker_counts', 'source_before_after_equal',
        'model_capacity_or_scientific_qualification', 'disk_limits_are_polling_not_OS_quota', 'resource_peaks_are_commit_not_RAM_capacity'}
    _require(type(process) is dict and set(process) == fields and process['status'] == 'completed'
        and process['action'] == 'execute_candidate' and process['request_sha256'] == expected_request_sha256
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
    ready = dict(schema_version=1, phase_id=PHASE_ID, action='execute_candidate', request_sha256=expected_request_sha256,
        nonce=nonce, worker_pid=pid, supervisor_pid=ppid, profile_id=policy['profile_id'], source_before_verified=True, heavy_imports_before_ready=0)
    _same(metadata['worker_ready.json'], ready, 'Candidate must be zero-heavy at its first ready gate')
    validate_loaded_scope_permit(metadata['execution_permit.json'], expected_request_sha256=expected_request_sha256,
        expected_nonce=nonce, worker_pid=pid, supervisor_pid=ppid)
    _admission(metadata['admission.json'], policy); _admission(metadata['permit_admission.json'], policy)
    worker = dict(schema_version=1, phase_id=PHASE_ID, status='completed', action='execute_candidate', request_sha256=expected_request_sha256,
        worker_pid=pid, supervisor_pid=ppid, nonce=nonce, profile_id=policy['profile_id'], ready_sha256=file_sha256['worker_ready.json'],
        permit_sha256=file_sha256['execution_permit.json'], source_before_after_equal=True, reported_counts=counts,
        heavy_runtime_imported=True, probe_job_does_not_measure_candidate_capacity=True, actual_parent_or_scientific_admission=False,
        torch_thread_settings=dict(intra_op=1, inter_op=1),
        result=dict(status='loaded_candidate_state_to_fresh_trace_declarations_bound_not_real_parent_verified',
            manifest_sha256=case_manifest_sha256, reported_counts=loaded['reported_counts'],
            physical_execution_independently_authenticated=False, trained_parent_bound=False, execution_authorized=False))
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
    return dict(request=request, plan=plan, loaded_receipt=loaded, worker_pid=pid, supervisor_pid=ppid, nonce=nonce,
        reported_counts=counts, unavailable_final_memory_observations=unavailable)


def verify_visual_v0_candidate_scope(directory, *, expected_manifest_sha256, expected_request_sha256,
        checkpoint_path, expected_checkpoint_sha256, expected_checkpoint_bytes, max_seconds=120):
    """Read one new candidate scope; the delegated case reader hashes weights once."""
    _require(_hex(expected_manifest_sha256) and _hex(expected_request_sha256)
        and _hex(expected_checkpoint_sha256) and type(expected_checkpoint_bytes) is int
        and 0 < expected_checkpoint_bytes <= 4 * 1024**3, 'Explicit scope/request and external checkpoint pins required')
    _require(type(max_seconds) in (int, float) and math.isfinite(max_seconds) and 0 < max_seconds <= 120,
        'Finite cooperative saved-candidate deadline at most120 seconds required')
    started = time.monotonic()
    def deadline():
        if time.monotonic() - started > max_seconds:
            raise TimeoutError('Candidate saved-scope cooperative deadline exceeded')
    try:
        root = Path(directory).absolute(); _unlinked(root, directory=True)
        manifest_raw, manifest_identity = _stable(root / 'manifest.json', MAX_MANIFEST_BYTES, deadline)
        _require(_sha(manifest_raw) == expected_manifest_sha256, 'External candidate scope manifest SHA differs')
        files = _manifest(manifest_raw); consumed = {'manifest.json': manifest_identity}
        def member(name):
            _require(name in files, 'Candidate metadata missing: ' + name)
            row = files[name]
            raw, identity = _stable(root / name, min(MAX_METADATA_BYTES, row['bytes']), deadline)
            _require(len(raw) == row['bytes'] and _sha(raw) == row['sha256'], 'Candidate metadata bytes/SHA differ: ' + name)
            consumed[name] = identity
            return raw
        request_raw = member('request_snapshot.json'); plan_raw = member('case/pipeline_plan.json')
        request, plan = _candidate_request(request_raw, plan_raw, expected_request_sha256)
        case_members = _case_members(plan)
        expected = TOP_MEMBERS | {'case/manifest.json'} | {'case/' + name for name in case_members}
        _require(set(files) == expected, 'Exact candidate mode-specific scope/case file closure required')
        initial = _inventory(root, expected | {'manifest.json'})
        _require(all(initial[name] == identity for name, identity in consumed.items())
            and all(initial[name][2] == row['bytes'] for name, row in files.items()), 'Candidate initial file identities/sizes differ')
        case_manifest_raw = member('case/manifest.json'); case_manifest = _manifest(case_manifest_raw)
        _require(set(case_manifest) == case_members, 'Exact loaded-case child manifest required')
        for name, row in case_manifest.items():
            _same(row, files['case/' + name], 'Scope/loaded-case manifest row differs')
        metadata = {name: _json(member(name)) for name in sorted(TOP_JSON - {'request_snapshot.json'})}
        loaded_receipt = _json(member('case/pipeline_receipt.json'))
        top_pins = {name: files[name]['sha256'] for name in TOP_MEMBERS}
        joined = validate_visual_v0_candidate_scope_evidence(request_raw, plan_raw, metadata, loaded_receipt,
            expected_request_sha256=expected_request_sha256, file_sha256=top_pins, case_manifest_sha256=_sha(case_manifest_raw))
        _require(loaded_receipt['checkpoint']['sha256'] == expected_checkpoint_sha256
            and loaded_receipt['checkpoint']['bytes'] == expected_checkpoint_bytes,
            'Explicit external checkpoint and candidate case declarations differ before weight IO')
        policy = request['resource_policy']
        _require(sum(row['bytes'] for name, row in files.items() if name.startswith('case/')) <= policy['maximum_output_bytes'],
            'Saved loaded case exceeds candidate output cap')
        _require(sum(row['bytes'] for row in files.values()) <= policy['maximum_output_bytes'] + 8 * 1024**2,
            'Saved candidate scope exceeds child budget plus fixed broker overhead bound')
        raw_logs = {}
        for name in ('stdout.log', 'stderr.log', 'events.jsonl', 'resource_observations.jsonl'):
            row = files[name]
            limit = policy['maximum_log_bytes_per_stream'] if name in ('stdout.log', 'stderr.log') else 8 * 1024**2
            raw, identity = _stable(root / name, min(limit, row['bytes']), deadline)
            _require(len(raw) == row['bytes'] and _sha(raw) == row['sha256'] and identity == initial[name], 'Candidate log file differs')
            raw_logs[name] = raw
        positions = _events(_jsonl(raw_logs['events.jsonl'], maximum_rows=100), pid=joined['worker_pid'],
            ready_sha=top_pins['worker_ready.json'], permit_sha=top_pins['execution_permit.json'],
            assignment_seq=metadata['OS_job_assigned_before_handshake.json']['seq'])
        observations = _jsonl(raw_logs['resource_observations.jsonl'])
        process = metadata['process_receipt.json']; previous = -1
        _require(len(process['memory_observations']) == len(observations) + 1, 'Candidate monitored/final observation count differs')
        for index, row in enumerate(observations):
            _require(type(row) is dict and set(row) == {'elapsed_seconds', 'resources', 'process'}
                and type(row['elapsed_seconds']) in (int, float) and math.isfinite(row['elapsed_seconds'])
                and previous <= row['elapsed_seconds'] <= process['elapsed_seconds'], 'Candidate resource chronology differs')
            previous = row['elapsed_seconds']
            _snapshot(row['resources'], physical_floor=policy['emergency_available_physical_bytes'],
                commit_floor=policy['emergency_system_commit_headroom_bytes'], disk_floor=1)
            _require(_memory(row['process'], joined['worker_pid']), 'Successful candidate monitored process counters unavailable')
            _same(row['process'], process['memory_observations'][index], 'Candidate process/resource-log observations differ')
        deadline()
        child = verify_visual_v0_loaded_parent_case(root / 'case', expected_manifest_sha256=_sha(case_manifest_raw),
            checkpoint_path=checkpoint_path, expected_checkpoint_sha256=expected_checkpoint_sha256,
            expected_checkpoint_bytes=expected_checkpoint_bytes, max_seconds=min(120., max_seconds - (time.monotonic() - started)))
        _require(child['expected_manifest_sha256'] == _sha(case_manifest_raw)
            and child['pipeline_plan_file_sha256'] == _sha(plan_raw) and child['mode'] == plan['mode']
            and child['new_saved_trace_readbacks'] == plan['resource']['maximum_model_forwards'],
            'Delegated loaded-case manifest/plan/mode/trace count differs')
        _same(child['reported_producer_counts'], loaded_receipt['reported_counts'], 'Scope/loaded-case full count declaration differs')
        _same(child['declared_loaded_guard'], loaded_receipt['loaded_guard'], 'Scope/loaded-case object/state guard declaration differs')
        _require(_inventory(root, expected | {'manifest.json'}) == initial, 'Candidate scope closure or identities changed')
        _require(_stable(root / 'manifest.json', MAX_MANIFEST_BYTES, deadline)[0] == manifest_raw, 'Candidate manifest changed during readback')
        deadline()
        return dict(schema_version=1, work_package=WORK_PACKAGE,
            status='saved_candidate_Job_and_loaded_case_consistent_not_physical_training_or_capacity_authenticated',
            expected_manifest_sha256=expected_manifest_sha256, request_file_sha256=expected_request_sha256,
            pipeline_plan_file_sha256=_sha(plan_raw), phase_id=PHASE_ID, action='execute_candidate', mode=plan['mode'],
            profile_id=policy['profile_id'], worker_pid=joined['worker_pid'], supervisor_pid=joined['supervisor_pid'], nonce=joined['nonce'],
            saved_member_count=len(files), total_saved_member_bytes=sum(row['bytes'] for row in files.values()),
            event_sequence=positions, declared_scope_counts=joined['reported_counts'],
            declared_torch_thread_settings=dict(intra_op=1, inter_op=1), Torch_threads_independently_measured=False,
            saved_two_gate_Job_cleanup_and_source_declarations_consistent=True,
            saved_Job_commit=process['job'], unavailable_final_process_memory_observations=joined['unavailable_final_memory_observations'],
            loaded_case_reader_invocations=1, external_checkpoint_hash_passes_by_delegated_reader=1,
            wrapper_checkpoint_hash_or_deserialization_passes=0, loaded_case_readback=child,
            saved_OS_chronology_independently_attested=False, loaded_process_image_authenticated=False,
            recorded_counts_and_same_model_identity_are_producer_declarations=True,
            checkpoint_training_history_authenticated=False, trained_parent_bound=False, media_or_RGB_or_ROI_or_AV_authenticated=False,
            fixed_class_attribution_or_numeric_protocol_verified=False, general_real_model_capacity_admitted=False,
            resource_or_scientific_execution_authorized=False, reader_started_worker_or_Windows_Job=False,
            new_checkpoint_loads=0, new_model_constructions=0, new_model_forwards=0, new_input_backwards=0,
            reader_imported_Torch_NumPy_or_native_broker=False, elapsed_seconds=time.monotonic() - started)
    except (OSError, UnicodeError, KeyError, TypeError, IndexError, OverflowError, RecursionError) as error:
        raise ValueError('Stable bounded complete new candidate scope and loaded case required') from error
