"""Stdlib saved broker evidence checks; no native process or model operations.

Consistent saved Job/PID/nonce observations are not an independent re-observation
of their past OS lifecycle, a real-model capacity test or scientific admission.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import time

from .visual_v0_loaded_scope_contract import (
    PHASE_ID, WORKER_SOURCE, BASE_SOURCE, JOB_SOURCE, INSTALLED_SOURCES, loaded_scope_request_sha256,
    validate_loaded_scope_request, validate_loaded_scope_handshake, validate_loaded_scope_permit,
)

WORK_PACKAGE = 'VISUAL-V0-LOADED-SCOPE-SAVED-READBACK-001'
MAX_JSON_BYTES = 1024 * 1024
MAX_MANIFEST_BYTES = 128 * 1024
MAX_CASE_BYTES = 16 * 1024 * 1024
JSON_MEMBERS = {'request_snapshot.json', 'source_before.json', 'source_after.json',
    'supervisor_claim.json', 'admission.json', 'permit_admission.json',
    'OS_job_assigned_before_handshake.json', 'worker_ready.json', 'execution_permit.json',
    'worker_receipt.json', 'process_receipt.json', 'cleanup_receipt.json', 'case/probe_result.json', 'case/manifest.json'}
EXPECTED_MEMBERS = JSON_MEMBERS | {'stdout.log', 'stderr.log', 'events.jsonl', 'resource_observations.jsonl'}
REQUIRED_EVENTS = ('lease_acquired', 'resource_admitted', 'dispatch_reserved', 'child_spawned',
    'job_assigned', 'handshake_sent', 'worker_ready_observed', 'execution_permit_sent', 'child_reaped', 'lease_released')
ZERO_COUNTS = dict(checkpoint_loads=0, meta_constructions=0, forward_attempts=0, input_backward_calls=0)
FORCED_ENV = dict(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
    TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
    PYTHONUTF8='1', PYTHONNOUSERSITE='1')
POLICY_SOURCE = 'configs/interpretability_loaded_parent_scope_v1.json'
BASE_PIN = '52c1c2a7b8a9852c9ce6570a4e939026852d265f142526e62d14072d423b0bc9'
JOB_PIN = '7cc5f042558541a08b7312ada6f068831e0b32681c9a963105cc3f29dd9dd815'


def _require(value, message):
    if not value:
        raise ValueError(message)


def _hex(value):
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical_loaded_scope_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(',', ':')).encode('utf-8')


def _same(left, right, message):
    _require(canonical_loaded_scope_json(left) == canonical_loaded_scope_json(right), message)


def _json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, 'Duplicate saved scope JSON keys refused')
            result[key] = value
        return result
    def invalid(_value):
        raise ValueError('Nonfinite saved scope JSON refused')
    try:
        value = json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)
        _require(raw == canonical_loaded_scope_json(value) + b'\n', 'Saved scope JSON must be canonical with one LF')
        return value
    except (UnicodeError, json.JSONDecodeError, OverflowError, RecursionError) as error:
        raise ValueError('Bounded finite saved scope JSON required') from error


def _linked(path):
    return path.is_symlink() or bool(getattr(path, 'is_junction', lambda: False)())


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _unlinked(path, *, directory=False):
    _require((path.is_dir() if directory else path.is_file()) and not _linked(path)
        and not any(_linked(parent) for parent in path.parents), 'Regular unlinked saved scope path required')


def _stable(path, maximum, deadline):
    deadline()
    _unlinked(path)
    before = _identity(path.stat())
    _require(0 <= before[2] <= maximum, 'Saved scope member exceeds byte bound')
    with path.open('rb') as stream:
        opened = _identity(os.fstat(stream.fileno()))
        # Windows path-stat and stream-stat can expose different ctime semantics.
        _require(opened[:4] == before[:4], 'Saved scope file changed before open')
        raw = stream.read(maximum + 1)
        _require(_identity(os.fstat(stream.fileno())) == opened, 'Saved scope stream changed during read')
    _unlinked(path)
    _require(_identity(path.stat()) == before and len(raw) == before[2], 'Saved scope file changed during read')
    deadline()
    return raw, before


def _manifest(raw):
    value = _json(raw)
    _require(type(value) is dict and set(value) == {'schema_version', 'files'}
        and type(value['schema_version']) is int and value['schema_version'] == 1
        and type(value['files']) is dict and 1 <= len(value['files']) <= 128,
        'Bounded schema1 saved-scope file manifest required')
    total = 0
    for name, row in value['files'].items():
        _require(type(name) is str and name and not name.startswith('/') and '\\' not in name and ':' not in name
            and all(part not in ('', '.', '..') for part in name.split('/')), 'Safe relative saved scope member required')
        _require(type(row) is dict and set(row) == {'bytes', 'sha256'}
            and type(row['bytes']) is int and 0 <= row['bytes'] <= MAX_CASE_BYTES and _hex(row['sha256']),
            'Exact bounded saved scope byte/hash fields required')
        total += row['bytes']
    _require(total <= MAX_CASE_BYTES
        and len({name.casefold() for name in value['files']}) == len(value['files']),
        'Saved scope total bytes or case-alias members refused')
    return value['files']


def _inventory(root, expected):
    _unlinked(root, directory=True)
    directories = {''}
    for name in expected:
        parts = name.split('/')[:-1]
        for length in range(1, len(parts) + 1):
            directories.add('/'.join(parts[:length]))
    for name in sorted(directories):
        directory = root / name
        _unlinked(directory, directory=True)
        prefix = name + '/' if name else ''
        wanted = {path[len(prefix):].split('/')[0] for path in expected if path.startswith(prefix)}
        _require({path.name for path in directory.iterdir()} == wanted, 'Exact closed saved scope inventory required')
    observed = {}
    for name in expected:
        path = root / name
        _unlinked(path)
        observed[name] = _identity(path.stat())
    return observed


def validate_loaded_scope_job_observation(value, *, worker_pid, process_commit_limit_bytes):
    """Validate saved exact-PID Job fields, not re-query a live Windows handle."""
    _require(type(worker_pid) is int and 0 < worker_pid < 2**32
        and type(process_commit_limit_bytes) is int and process_commit_limit_bytes > 0,
        'Explicit positive exact worker PID and process commit limit required')
    fields = {'configured_process_commit_limit_bytes', 'peak_process_commit_bytes',
        'peak_job_commit_bytes', 'kill_on_close', 'maximum_active_processes', 'assigned_pid', 'measurement_kind'}
    _require(type(value) is dict and set(value) == fields, 'Exact saved Windows Job observation required')
    _require(type(value['assigned_pid']) is int and value['assigned_pid'] == worker_pid
        and type(value['configured_process_commit_limit_bytes']) is int
        and value['configured_process_commit_limit_bytes'] == process_commit_limit_bytes
        and value['kill_on_close'] is True
        and type(value['maximum_active_processes']) is int and value['maximum_active_processes'] == 1
        and value['measurement_kind'] == 'Windows_Job_committed_memory_not_physical_RAM_or_mapped_file_working_set',
        'Saved Job PID, limits or memory measurement semantics differ')
    for key in ('peak_process_commit_bytes', 'peak_job_commit_bytes'):
        _require(type(value[key]) is int and 0 <= value[key] <= process_commit_limit_bytes,
            'Saved Job peak must be explicit bounded commit bytes, never an unknown coerced to zero')
    return json.loads(canonical_loaded_scope_json(value))


def _probe_request(raw, expected_request_sha256):
    _require(_hex(expected_request_sha256) and _sha(raw) == expected_request_sha256,
        'Explicit external raw request-file SHA differs')
    value = _json(raw)
    _require(type(value) is dict and value.get('action') == 'probe_only',
        'This saved reader accepts only the new zero-heavy probe, not candidate capacity evidence')
    request = validate_loaded_scope_request(value)
    _require((set(INSTALLED_SOURCES) | {POLICY_SOURCE}) <= set(request['source_sha256'])
        and request['source_sha256'][BASE_SOURCE] == BASE_PIN and request['source_sha256'][JOB_SOURCE] == JOB_PIN,
        'Complete broker package/policy sources and original shared lease/Job source pins required')
    _require(loaded_scope_request_sha256(request) == expected_request_sha256,
        'Canonical-LF request-file SHA differs from saved request')
    return request


def _jsonl(raw, *, maximum_rows=2500):
    _require(type(raw) is bytes and len(raw) <= MAX_CASE_BYTES, 'Bounded saved JSONL bytes required')
    rows = raw.splitlines(keepends=True)
    _require(1 <= len(rows) <= maximum_rows, 'Nonempty bounded saved JSONL row count required')
    return [_json(row) for row in rows]


def _snapshot(value, *, physical_floor, commit_floor, disk_floor):
    _require(type(value) is dict and type(value.get('schema_version')) is int and value['schema_version'] == 1
        and value.get('platform') == 'nt' and value.get('errors') == {}
        and value.get('physical_API') == 'GlobalMemoryStatusEx' and value.get('commit_API') == 'K32GetPerformanceInfo'
        and value.get('physical_measurement_kind') == 'available_physical_RAM_bytes'
        and value.get('commit_measurement_kind') == 'global_system_CommitLimit_minus_CommitTotal_pages_times_PageSize'
        and value.get('unknown_is_not_zero') is True, 'Saved physical/commit API semantics required')
    for key, floor in (('physical_available_bytes', physical_floor), ('system_commit_headroom_bytes', commit_floor), ('free_output_disk_bytes', disk_floor)):
        _require(type(value.get(key)) is int and value[key] >= floor and value[key] > 0, 'Saved available resource is unknown or below required: ' + key)
    page, used, limit, physical = (value.get(key) for key in ('system_commit_page_size', 'system_commit_total_pages', 'system_commit_limit_pages', 'physical_total_bytes'))
    _require(type(page) is int and page > 0 and type(used) is int and 0 <= used
        and type(limit) is int and limit >= used and type(physical) is int and physical >= value['physical_available_bytes'],
        'Saved positive page/count/physical identities required')
    for key, expected in (('system_commit_total_bytes', used * page), ('system_commit_limit_bytes', limit * page), ('system_commit_headroom_bytes', (limit - used) * page)):
        _require(type(value.get(key)) is int and value[key] == expected, 'Saved global commit page arithmetic differs')
    _require(type(value.get('observed_at')) is str and value['observed_at']
        and type(value.get('observation_elapsed_seconds')) in (int, float)
        and math.isfinite(value['observation_elapsed_seconds']) and value['observation_elapsed_seconds'] >= 0,
        'Saved observation timestamp and finite duration required')
    try:
        observed = datetime.fromisoformat(value['observed_at'])
        _require(observed.tzinfo is not None and observed.utcoffset() is not None, 'Saved observation timestamp must be timezone-aware')
    except (ValueError, OverflowError) as error:
        raise ValueError('Saved observation timestamp must be a valid aware ISO time') from error


def _admission(value, policy):
    _require(type(value) is dict and set(value) == {'snapshot', 'decision'}, 'Exact saved admission snapshot/decision required')
    _snapshot(value['snapshot'], physical_floor=policy['minimum_available_physical_bytes'],
        commit_floor=policy['minimum_system_commit_headroom_bytes'], disk_floor=policy['minimum_free_output_disk_bytes'])
    _same(value['decision'], dict(admitted=True, reasons=[],
        admission_kind='finite_bounded_attempt_not_capacity_or_scientific_admission',
        actual_model_capacity_verified=False, actual_parent_verified=False), 'Saved bounded-attempt admission declaration differs')


def _memory(value, pid):
    _require(type(value) is dict and type(value.get('pid')) is int and value['pid'] == pid, 'Exact owned process PID required')
    if value.get('status') == 'unavailable':
        _require(set(value) == {'pid', 'status', 'error'} and type(value['error']) is int,
            'Unavailable process memory must remain explicit, not invented zero counters')
        return False
    fields = {'pid', 'status', 'working_set_bytes', 'peak_working_set_bytes', 'private_commit_bytes', 'peak_private_commit_bytes', 'measurement_kind'}
    _require(set(value) == fields and value.get('status') == 'observed'
        and value['measurement_kind'] == 'Windows_process_counters'
        and all(type(value[key]) is int and value[key] >= 0 for key in fields - {'pid', 'status', 'measurement_kind'}),
        'Saved explicit process working-set/commit counters required')
    return True


def _events(rows, *, pid, ready_sha, permit_sha, assignment_seq):
    _require(type(rows) is list and 10 <= len(rows) <= 100, 'Bounded saved two-gate event list required')
    positions = {}
    for index, row in enumerate(rows, 1):
        _require(type(row) is dict and type(row.get('seq')) is int and row['seq'] == index
            and type(row.get('event')) is str, 'Strict contiguous saved event sequence required')
        name = row['event']
        _require(name in REQUIRED_EVENTS and name not in positions, 'Only unique supported lifecycle events accepted')
        expected = dict(seq=index, event=name)
        if name in ('child_spawned', 'job_assigned', 'child_reaped'):
            expected['worker_pid'] = pid
        elif name == 'worker_ready_observed':
            expected['ready_sha256'] = ready_sha
        elif name == 'execution_permit_sent':
            expected['permit_sha256'] = permit_sha
        _same(row, expected, 'Saved event PID/file binding differs')
        positions[name] = index
    _require(tuple(positions) == REQUIRED_EVENTS and positions['job_assigned'] == assignment_seq,
        'Job assignment must precede handshake, ready, second permit, reaping and lease release')
    return positions


def validate_visual_v0_loaded_scope_evidence(request_raw, metadata, *, expected_request_sha256, file_sha256):
    """Validate saved probe declarations without files, processes or native APIs."""
    request = _probe_request(request_raw, expected_request_sha256)
    _require(type(metadata) is dict and set(metadata) == JSON_MEMBERS - {'request_snapshot.json', 'case/manifest.json'},
        'Exact parsed saved scope metadata set required')
    _require(type(file_sha256) is dict and set(file_sha256) == EXPECTED_MEMBERS
        and all(_hex(value) for value in file_sha256.values()), 'Complete saved member SHA map required')
    _require(file_sha256['request_snapshot.json'] == expected_request_sha256,
        'Saved manifest request-file pin differs from explicit raw request SHA')
    for name, value in metadata.items():
        _require(_sha(canonical_loaded_scope_json(value) + b'\n') == file_sha256[name],
            'Parsed saved metadata and raw-file SHA differ: ' + name)
    policy = request['resource_policy']
    for name in ('source_before.json', 'source_after.json'):
        _same(metadata[name], request['source_sha256'], 'Saved before/after source declarations differ from request')
    process = metadata['process_receipt.json']
    process_fields = {'status', 'action', 'request_sha256', 'worker_spawned', 'worker_pid', 'supervisor_pid',
        'worker_reaped', 'exit_code', 'termination_reason', 'elapsed_seconds', 'job', 'memory_observations',
        'maximum_observations', 'stdout_sha256', 'stderr_sha256', 'reported_worker_counts', 'source_before_after_equal',
        'model_capacity_or_scientific_qualification', 'disk_limits_are_polling_not_OS_quota', 'resource_peaks_are_commit_not_RAM_capacity'}
    _require(type(process) is dict and set(process) == process_fields and process['status'] == 'completed'
        and process['action'] == 'probe_only' and process['request_sha256'] == expected_request_sha256
        and process['worker_spawned'] is True and process['worker_reaped'] is True
        and type(process['exit_code']) is int and process['exit_code'] == 0 and process['termination_reason'] is None,
        'Completed exact probe process and owned-child reaping declarations required')
    pid, ppid = process['worker_pid'], process['supervisor_pid']
    assignment = metadata['OS_job_assigned_before_handshake.json']
    _require(type(assignment) is dict and set(assignment) == {'handshake', 'job', 'seq'}
        and type(assignment['seq']) is int and assignment['seq'] > 0, 'Saved Job assignment and first-handshake record required')
    handshake = assignment['handshake']
    _require(type(handshake) is dict and _hex(handshake.get('nonce')), 'Saved first handshake nonce required')
    nonce = handshake['nonce']
    validate_loaded_scope_handshake(handshake, request, expected_request_sha256=expected_request_sha256,
        expected_nonce=nonce, worker_pid=pid, supervisor_pid=ppid)
    for job in (assignment['job'], process['job']):
        validate_loaded_scope_job_observation(job, worker_pid=pid, process_commit_limit_bytes=policy['maximum_process_commit_bytes'])
    ready = dict(schema_version=1, phase_id=PHASE_ID, action='probe_only', request_sha256=expected_request_sha256,
        nonce=nonce, worker_pid=pid, supervisor_pid=ppid, profile_id=policy['profile_id'], source_before_verified=True, heavy_imports_before_ready=0)
    _same(metadata['worker_ready.json'], ready, 'Saved exact zero-heavy worker readiness differs')
    validate_loaded_scope_permit(metadata['execution_permit.json'], expected_request_sha256=expected_request_sha256,
        expected_nonce=nonce, worker_pid=pid, supervisor_pid=ppid)
    _admission(metadata['admission.json'], policy)
    _admission(metadata['permit_admission.json'], policy)
    probe = dict(kind='isolated_new_CPU_worker_two_stage_protocol_probe_only', request_sha256=expected_request_sha256,
        nonce=nonce, worker_pid=pid, supervisor_pid=ppid, reported_counts=ZERO_COUNTS,
        heavy_runtime_imported=False, isolated=True, no_site=True, bytecode_writes_disabled=True,
        candidate_model_capacity_verified=False, trained_parent_bound=False, numeric_or_scientific_admission=False)
    _same(metadata['case/probe_result.json'], probe, 'Saved probe phase counts/import flags or scientific boundary differ')
    worker = dict(schema_version=1, phase_id=PHASE_ID, status='completed', action='probe_only', request_sha256=expected_request_sha256,
        worker_pid=pid, supervisor_pid=ppid, nonce=nonce, profile_id=policy['profile_id'],
        ready_sha256=file_sha256['worker_ready.json'], permit_sha256=file_sha256['execution_permit.json'],
        source_before_after_equal=True, reported_counts=ZERO_COUNTS, heavy_runtime_imported=False,
        probe_job_does_not_measure_candidate_capacity=True, actual_parent_or_scientific_admission=False,
        result=dict(status='probe_only_complete_no_model_calls', case_manifest_sha256=file_sha256['case/manifest.json']))
    _same(metadata['worker_receipt.json'], worker, 'Saved worker completion does not bind both gates and zero native counts')
    _same(process['reported_worker_counts'], ZERO_COUNTS, 'Probe process cannot report model loads, construction or forwards')
    for key, expected in (('source_before_after_equal', True), ('model_capacity_or_scientific_qualification', False),
            ('disk_limits_are_polling_not_OS_quota', True), ('resource_peaks_are_commit_not_RAM_capacity', True)):
        _require(process[key] is expected, 'Saved process scope boundary differs')
    _require(type(process['elapsed_seconds']) in (int, float) and math.isfinite(process['elapsed_seconds'])
        and 0 <= process['elapsed_seconds'] < policy['maximum_worker_seconds']
        and type(process['maximum_observations']) is int and process['maximum_observations'] == 2500
        and type(process['memory_observations']) is list and 1 <= len(process['memory_observations']) <= 2501,
        'Saved successful finite process time and memory observation count required')
    unavailable = sum(not _memory(value, pid) for value in process['memory_observations'])
    _require(process['stdout_sha256'] == file_sha256['stdout.log'] and process['stderr_sha256'] == file_sha256['stderr.log'],
        'Saved process stdout/stderr hashes differ')
    _same(metadata['cleanup_receipt.json'], dict(lease_acquired=True, lease_released=True, worker_reaped=True,
        original_lease_bytes_matched=True, unknown_spawn_does_not_release_lease=False, cleanup_errors=[]),
        'Owned child must be reaped and original shared lease released without unknown spawn')
    claim = metadata['supervisor_claim.json']
    claim_fields = {'request_sha256', 'supervisor_pid', 'command', 'python_executable_FILE_sha256', 'loaded_process_image_sha256',
        'source_sha256', 'controlled_paths_after_stdlib', 'import_contract', 'forced_worker_environment', 'isolated_no_site_no_bytecode'}
    _require(type(claim) is dict and set(claim) == claim_fields
        and claim['request_sha256'] == expected_request_sha256 and type(claim['supervisor_pid']) is int and claim['supervisor_pid'] == ppid
        and claim['python_executable_FILE_sha256'] == request['python_executable_sha256']
        and claim['loaded_process_image_sha256'] is None and claim['isolated_no_site_no_bytecode'] is True,
        'Saved supervisor ownership/request/base-executable file declaration differs')
    _same(claim['source_sha256'], request['source_sha256'], 'Supervisor source map differs')
    _same(claim['forced_worker_environment'], FORCED_ENV, 'Forced offline CPU one-thread environment declaration differs')
    command, paths, imports = claim['command'], claim['controlled_paths_after_stdlib'], claim['import_contract']
    _require(type(command) is list and len(command) == 8 and command[0] == request['python_executable']
        and command[1:5] == ['-I', '-S', '-B', '-u'] and command[6] == '--worker'
        and type(command[5]) is str and command[5].replace('\\', '/').endswith('/' + WORKER_SOURCE)
        and type(command[7]) is str and command[7], 'Exact isolated no-site/no-bytecode standalone worker argv required')
    _require(type(paths) is list and len(paths) == 3 and all(type(path) is str for path in paths), 'Three controlled post-stdlib paths required')
    base = PureWindowsPath(paths[0])
    _require(base.is_absolute() and PureWindowsPath(paths[1]) == base / 'src'
        and PureWindowsPath(paths[2]) == base / '.venv/Lib/site-packages'
        and PureWindowsPath(command[5]) == base / WORKER_SOURCE, 'Worker and controlled paths do not share declared project root')
    expected_origins = {name: str(base / relative) for name, relative in (
        ('torch', '.venv/Lib/site-packages/torch/__init__.py'), ('numpy', '.venv/Lib/site-packages/numpy/__init__.py'),
        ('transformers', '.venv/Lib/site-packages/transformers/__init__.py'), ('avemotion', 'src/avemotion/__init__.py'))}
    _require(type(imports) is dict and set(imports) == {'package_spec_origins', 'package_imports_performed'}
        and imports['package_imports_performed'] is False and type(imports['package_spec_origins']) is dict
        and set(imports['package_spec_origins']) == set(expected_origins)
        and all(PureWindowsPath(imports['package_spec_origins'][key]) == PureWindowsPath(wanted) for key, wanted in expected_origins.items()),
        'Saved package origins must remain find-spec declarations with no imports')
    return dict(request=request, worker_pid=pid, supervisor_pid=ppid, nonce=nonce,
        unavailable_process_memory_observations=unavailable, declared_probe_counts=dict(ZERO_COUNTS),
        declared_final_Job=process['job'], elapsed_worker_seconds=process['elapsed_seconds'])


def verify_visual_v0_loaded_scope(directory, *, expected_manifest_sha256, expected_request_sha256, max_seconds=30):
    """Read one complete new zero-heavy broker probe without running any worker."""
    _require(_hex(expected_manifest_sha256) and _hex(expected_request_sha256), 'Explicit saved scope manifest and raw request-file pins required')
    _require(type(max_seconds) in (int, float) and math.isfinite(max_seconds) and 0 < max_seconds <= 60,
        'Finite cooperative saved-scope readback deadline at most60 seconds required')
    started = time.monotonic()
    def deadline():
        if time.monotonic() - started > max_seconds:
            raise TimeoutError('Saved loaded-scope readback cooperative deadline exceeded')
    try:
        root = Path(directory).absolute()
        _unlinked(root, directory=True)
        manifest_raw, manifest_stat = _stable(root / 'manifest.json', MAX_MANIFEST_BYTES, deadline)
        _require(_sha(manifest_raw) == expected_manifest_sha256, 'External saved scope manifest SHA differs')
        files = _manifest(manifest_raw)
        _require(set(files) == EXPECTED_MEMBERS, 'Exact successful two-stage probe scope files required')
        initial = _inventory(root, EXPECTED_MEMBERS | {'manifest.json'})
        _require(initial['manifest.json'] == manifest_stat
            and all(initial[name][2] == row['bytes'] for name, row in files.items()), 'Saved scope manifest/member identities differ')
        raw_files = {}
        metadata = {}
        for name in sorted(EXPECTED_MEMBERS):
            limit = MAX_JSON_BYTES if name in JSON_MEMBERS else MAX_CASE_BYTES
            raw, identity = _stable(root / name, min(limit, files[name]['bytes']), deadline)
            _require(identity == initial[name] and len(raw) == files[name]['bytes'] and _sha(raw) == files[name]['sha256'],
                'Saved scope member bytes, SHA or identity differs: ' + name)
            raw_files[name] = raw
            if name in JSON_MEMBERS and name not in ('request_snapshot.json', 'case/manifest.json'):
                metadata[name] = _json(raw)
        child = _manifest(raw_files['case/manifest.json'])
        _require(set(child) == {'probe_result.json'}, 'Probe child manifest must contain only its new result')
        _same(child['probe_result.json'], files['case/probe_result.json'], 'Child/outer probe result file bindings differ')
        pins = {name: row['sha256'] for name, row in files.items()}
        joined = validate_visual_v0_loaded_scope_evidence(raw_files['request_snapshot.json'], metadata,
            expected_request_sha256=expected_request_sha256, file_sha256=pins)
        policy = joined['request']['resource_policy']
        _require(sum(files[name]['bytes'] for name in ('case/probe_result.json', 'case/manifest.json')) <= policy['maximum_output_bytes'],
            'Saved probe child output exceeds its declared byte cap')
        for name in ('stdout.log', 'stderr.log'):
            _require(files[name]['bytes'] <= policy['maximum_log_bytes_per_stream'], 'Saved probe stream exceeds its declared log cap')
        events = _jsonl(raw_files['events.jsonl'], maximum_rows=100)
        positions = _events(events, pid=joined['worker_pid'], ready_sha=pins['worker_ready.json'],
            permit_sha=pins['execution_permit.json'], assignment_seq=metadata['OS_job_assigned_before_handshake.json']['seq'])
        observations = _jsonl(raw_files['resource_observations.jsonl'])
        process = metadata['process_receipt.json']
        _require(len(process['memory_observations']) == len(observations) + 1,
            'Every monitored process observation plus the final reaped observation must be preserved')
        previous = -1
        for index, row in enumerate(observations):
            _require(type(row) is dict and set(row) == {'elapsed_seconds', 'resources', 'process'}
                and type(row['elapsed_seconds']) in (int, float) and math.isfinite(row['elapsed_seconds'])
                and previous <= row['elapsed_seconds'] <= process['elapsed_seconds'], 'Saved resource observation chronology differs')
            previous = row['elapsed_seconds']
            _snapshot(row['resources'], physical_floor=policy['emergency_available_physical_bytes'],
                commit_floor=policy['emergency_system_commit_headroom_bytes'], disk_floor=1)
            _require(_memory(row['process'], joined['worker_pid']), 'Successful monitored process observation cannot be unavailable')
            _same(row['process'], process['memory_observations'][index], 'Resource log/process receipt observations differ')
        _require(_inventory(root, EXPECTED_MEMBERS | {'manifest.json'}) == initial,
            'Closed saved scope inventory/member identities changed during readback')
        _require(_stable(root / 'manifest.json', MAX_MANIFEST_BYTES, deadline)[0] == manifest_raw, 'Saved scope manifest changed during readback')
        deadline()
        return dict(schema_version=1, work_package=WORK_PACKAGE,
            status='saved_two_stage_zero_heavy_probe_evidence_consistent_not_OS_attestation_or_model_capacity',
            expected_manifest_sha256=expected_manifest_sha256, request_file_sha256=expected_request_sha256,
            action='probe_only', profile_id=policy['profile_id'], worker_pid=joined['worker_pid'], supervisor_pid=joined['supervisor_pid'],
            nonce=joined['nonce'], saved_member_count=len(files), total_saved_member_bytes=sum(row['bytes'] for row in files.values()),
            saved_source_before_after_matches_request=True, saved_two_gate_exact_PID_nonce_and_limits_consistent=True,
            saved_job_assignment_before_handshake_ready_permit_and_reap_order_consistent=True,
            event_sequence=positions, saved_owned_child_reaped_and_original_lease_released=True,
            saved_physical_and_commit_API_page_arithmetic_verified=True,
            actual_dispatch_freshness_is_saved_producer_claim_not_reobserved=True,
            declared_probe_counts=joined['declared_probe_counts'], declared_final_Job=joined['declared_final_Job'],
            saved_resource_observations=len(observations),
            unavailable_final_process_memory_observations=joined['unavailable_process_memory_observations'],
            actual_past_OS_lifecycle_independently_attested=False, loaded_process_image_independently_authenticated=False,
            probe_measures_real_model_capacity=False, real_candidate_capacity_verified=False,
            checkpoint_training_history_authenticated=False, trained_parent_bound=False, source_media_or_RGB_authenticated=False,
            ROI_or_physical_AV_verified=False, numeric_or_scientific_admission=False, real_model_resource_admission=False,
            candidate_execution_authorized=False, reader_started_native_worker=False,
            new_checkpoint_loads=0, new_model_constructions=0, new_model_forwards=0, new_input_backwards=0,
            reader_imported_Torch_NumPy_or_broker_worker_Windows_API=False,
            deadline_kind='cooperative_saved_file_IO_not_native_supervision', elapsed_seconds=time.monotonic() - started)
    except (OSError, UnicodeError, KeyError, TypeError, IndexError, OverflowError, RecursionError) as error:
        raise ValueError('Stable bounded complete new zero-heavy loaded-scope saved evidence required') from error
