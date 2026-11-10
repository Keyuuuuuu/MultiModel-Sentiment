"""Pure request/resource/PID metadata contracts for a finite loaded-parent scope.

These declarations neither launch a process nor authenticate OS ownership,
observations, a trained parent, real capacity or scientific execution quality.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import PureWindowsPath

from .visual_v0_loaded_parent_contract import SOURCE_NAMES as LOADED_SOURCES
from .visual_v0_parent_contract import _portable_path
from .visual_v0_pipeline_contract import canonical_pipeline_json, validate_visual_v0_pipeline_plan

PHASE_ID = 'visual_v0_six_candidate_CPU_scope_v1'
HANDSHAKE_ID = 'visual_v0_six_candidate_CPU_handshake_v1'
CONTRACT_SOURCE = 'analysis/interpretability/visual_v0_six_candidate_scope_contract.py'
SCOPE_SOURCE = 'analysis/interpretability/visual_v0_six_candidate_scope.py'
WORKER_SOURCE = 'analysis/interpretability/visual_v0_six_candidate_worker.py'
BASE_SOURCE = 'analysis/interpretability/endpoint_cohort_cpu_scope.py'
JOB_SOURCE = 'analysis/interpretability/windows_memory_job.py'
PRODUCER_ENTRYPOINT = 'analysis.interpretability.visual_v0_six_candidate_worker:main'
REQUIRED_SOURCES = set(LOADED_SOURCES) | {CONTRACT_SOURCE, SCOPE_SOURCE, WORKER_SOURCE, BASE_SOURCE, JOB_SOURCE}
INSTALLED_SOURCES = {
    '.venv/Lib/site-packages/torch/__init__.py', '.venv/Lib/site-packages/torch/serialization.py',
    '.venv/Lib/site-packages/torch/nn/modules/module.py', '.venv/Lib/site-packages/numpy/__init__.py',
    '.venv/Lib/site-packages/transformers/__init__.py', '.venv/Lib/site-packages/transformers/activations.py',
    '.venv/Lib/site-packages/transformers/models/clip/configuration_clip.py',
    '.venv/Lib/site-packages/transformers/models/clip/modeling_clip.py',
    '.venv/Lib/site-packages/transformers/modeling_utils.py',
    '.venv/Lib/site-packages/transformers/configuration_utils.py',
}
MIB = 1024**2
PROBE_PROFILE_ID = 'VISUAL_V0_SIX_CANDIDATE_UNUSED_PROBE_CPU_V1'
EXECUTE_PROFILE_IDS = dict(single_reference='VISUAL_V0_SIX_CANDIDATE_SINGLE_REFERENCE_CPU_V1',
    six_manual_controls='VISUAL_V0_SIX_CANDIDATE_SIX_MANUAL_CONTROLS_CPU_V1')
REQUEST_FIELDS = {'schema_version', 'phase_id', 'request_id', 'action', 'producer_entrypoint',
    'case_directory', 'python_executable', 'python_executable_sha256', 'source_sha256',
    'pipeline', 'resource_policy', 'scope'}
PIPELINE_FIELDS = {'plan_path', 'plan_bytes', 'plan_sha256', 'roots', 'bundle_root'}
HANDSHAKE_FIELDS = {'schema_version', 'phase_id', 'handshake_id', 'request_sha256', 'nonce',
    'worker_pid', 'supervisor_pid', 'action', 'profile_id', 'producer_source_sha256',
    'resource_policy', 'pipeline_worker_declaration', 'scope'}
PERMIT_FIELDS = {'schema_version', 'phase_id', 'request_sha256', 'nonce', 'worker_pid', 'supervisor_pid', 'kind'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_loaded_scope_json(value):
    return canonical_pipeline_json(value)


def _same(left, right, message):
    _require(canonical_loaded_scope_json(left) == canonical_loaded_scope_json(right), message)


def _hex(value):
    return type(value) is str and len(value) == 64 and all(item in '0123456789abcdef' for item in value)


def _identifier(value):
    return _portable_path(value) and '/' not in value


def _research_relative(value):
    return _portable_path(value) and value.startswith('artifacts/interpretability/')


def _local_absolute(value):
    if type(value) is not str or not 1 <= len(value) <= 1024 or value.startswith('\\\\') or '://' in value:
        return False
    if len(value) < 3 or value[0] not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz' or value[1] != ':' or value[2] not in ('/', '\\') or ':' in value[2:]:
        return False
    return all(ord(character) >= 32 for character in value) and '..' not in PureWindowsPath(value).parts


def _source(value):
    if type(value) is str and (value in INSTALLED_SOURCES or value in {
            'src/avemotion/__init__.py', 'analysis/interpretability/__init__.py'}):
        return True
    if not _portable_path(value):
        return False
    return (value.startswith(('analysis/interpretability/', 'src/avemotion/')) and value.endswith('.py')
        or value.startswith('configs/interpretability_') and value.endswith('.json'))


def scope_flags():
    return dict(metadata_contract_only=True, source_and_process_observations_are_not_authenticated_by_metadata=True,
        probe_job_does_not_measure_model_capacity=True, tiny_peak_not_transferred_to_candidate_profile=True,
        fresh_physical_commit_disk_and_shared_CPU_lease_required=True,
        unique_dispatch_and_two_stage_Job_ready_permit_required=True,
        OS_scope_independently_authenticated=False, candidate_capacity_verified=False,
        trained_parent_bound=False, actual_parent_classes_authenticated=False,
        source_ROI_identity_verified=False, physical_or_global_AV_verified=False,
        real_visual_numeric_admission=False, resource_capacity_authenticated=False,
        scientific_execution_authorized=False, historical_BF16_probabilities_reproduced=False)


def build_loaded_scope_resource_policy(action, *, pipeline_plan=None):
    _require(action in ('probe_only', 'execute_candidate'), 'Explicit probe-only or candidate action required')
    if action == 'probe_only':
        _require(pipeline_plan is None, 'Probe-only has no candidate plan or original evidence roots')
        profile = PROBE_PROFILE_ID
        physical = commit = 512 * MIB
        emergency = 256 * MIB
        memory, disk, hard, cooperative, output, log = 128 * MIB, 64 * MIB, 20, 10, MIB, MIB
        loads = constructions = forwards = 0
    else:
        plan = validate_visual_v0_pipeline_plan(pipeline_plan)
        resource = plan['resource']
        profile = EXECUTE_PROFILE_IDS[plan['mode']]
        memory, output = resource['maximum_process_commit_bytes'], resource['maximum_output_bytes']
        physical = commit = memory + 512 * MIB
        emergency, disk = 512 * MIB, output + 256 * MIB
        hard, cooperative, log = resource['maximum_worker_seconds'], resource['cooperative_worker_seconds'], 2 * MIB
        loads = constructions = 1
        forwards = resource['maximum_model_forwards']
    return dict(schema_version=1, profile_id=profile,
        minimum_available_physical_bytes=physical, minimum_system_commit_headroom_bytes=commit,
        maximum_process_commit_bytes=memory, minimum_free_output_disk_bytes=disk,
        emergency_available_physical_bytes=emergency, emergency_system_commit_headroom_bytes=emergency,
        maximum_worker_seconds=hard, cooperative_worker_seconds=cooperative,
        maximum_active_processes=1, kill_on_close=True, maximum_torch_threads=1, maximum_torch_interop_threads=1,
        maximum_checkpoint_loads=loads, maximum_meta_branch_constructions=constructions,
        maximum_model_forwards=forwards, maximum_input_backward_calls=0,
        heavy_imports_permitted=action == 'execute_candidate', maximum_output_bytes=output,
        maximum_log_bytes_per_stream=log, maximum_source_members=64, maximum_source_total_bytes=8 * MIB,
        fresh_resource_probe_before_dispatch_required=True, fresh_resource_probe_after_ready_required=True,
        shared_CPU_lease_required=True, unique_dispatch_claim_required=True,
        Job_assigned_before_first_handshake_required=True, zero_heavy_ready_before_second_permit_required=True)


def validate_loaded_scope_policy(value, *, action, pipeline_plan=None):
    expected = build_loaded_scope_resource_policy(action, pipeline_plan=pipeline_plan)
    _require(type(value) is dict, 'Explicit resource policy dictionary required')
    _same(value, expected, 'Exact independent bounded policy required; resource observations are not implied')
    return expected


def validate_loaded_scope_request(value, *, pipeline_plan=None):
    _require(type(value) is dict and set(value) == REQUEST_FIELDS, 'Exact loaded-scope request fields required')
    _require(type(value['schema_version']) is int and value['schema_version'] == 1
        and value['phase_id'] == PHASE_ID and _identifier(value['request_id']), 'Loaded-scope schema1/phase/request identity required')
    action = value['action']
    _require(action in ('probe_only', 'execute_candidate') and value['producer_entrypoint'] == PRODUCER_ENTRYPOINT,
        'Fixed worker entrypoint and explicit action required')
    _require(_research_relative(value['case_directory']) and value['case_directory'].endswith('/case'),
        'Research-relative case directory ending in supervised /case required')
    _require(_local_absolute(value['python_executable']) and _hex(value['python_executable_sha256']),
        'Explicit local absolute Python locator and file SHA required')
    sources = value['source_sha256']
    _require(type(sources) is dict and REQUIRED_SOURCES.issubset(sources) and len(sources) <= 64
        and all(_source(name) and _hex(pin) for name, pin in sources.items()),
        'Bounded safe source map including the complete new scope and runtime chain required')
    if action == 'probe_only':
        _require(value['pipeline'] is None and pipeline_plan is None, 'Probe-only refuses any model plan or evidence locators')
    else:
        plan = validate_visual_v0_pipeline_plan(pipeline_plan)
        pipeline = value['pipeline']
        _require(type(pipeline) is dict and set(pipeline) == PIPELINE_FIELDS
            and _research_relative(pipeline['plan_path']) and pipeline['plan_path'].endswith('.json'),
            'Externally pinned candidate plan under independent research artifacts required')
        plan_raw = canonical_pipeline_json(plan) + b'\n'
        _require(type(pipeline['plan_bytes']) is int and pipeline['plan_bytes'] == len(plan_raw)
            and pipeline['plan_sha256'] == hashlib.sha256(plan_raw).hexdigest(),
            'Candidate plan exact canonical-LF external bytes/hash binding differs')
        _require(type(pipeline['roots']) is dict and set(pipeline['roots']) == {'run', 'protocol', 'sources', 'prepared'}
            and all(_local_absolute(path) for path in pipeline['roots'].values())
            and _local_absolute(pipeline['bundle_root']), 'Four explicit local original roots and bundle locator required')
    policy = validate_loaded_scope_policy(value['resource_policy'], action=action, pipeline_plan=pipeline_plan)
    _same(value['scope'], scope_flags(), 'Scope metadata cannot promote capacity, OS ownership, provenance or scientific authority')
    expected = dict(schema_version=1, phase_id=PHASE_ID, request_id=value['request_id'], action=action,
        producer_entrypoint=PRODUCER_ENTRYPOINT, case_directory=value['case_directory'],
        python_executable=value['python_executable'], python_executable_sha256=value['python_executable_sha256'],
        source_sha256=dict(sources), pipeline=value['pipeline'], resource_policy=policy, scope=scope_flags())
    _same(value, expected, 'Request differs from canonical exact metadata schema')
    return json.loads(canonical_loaded_scope_json(expected))


def loaded_scope_request_sha256(request, *, pipeline_plan=None):
    request = validate_loaded_scope_request(request, pipeline_plan=pipeline_plan)
    return hashlib.sha256(canonical_loaded_scope_json(request) + b'\n').hexdigest()


def _processes(request_sha256, nonce, worker_pid, supervisor_pid):
    _require(_hex(request_sha256) and _hex(nonce), 'Exact external request SHA and unpredictable32-byte nonce declaration required')
    _require(type(worker_pid) is int and type(supervisor_pid) is int
        and 0 < worker_pid < 2**32 and 0 < supervisor_pid < 2**32 and worker_pid != supervisor_pid,
        'Two distinct exact positive worker and supervisor PIDs required')


def build_loaded_scope_handshake(request, *, request_sha256, nonce, worker_pid, supervisor_pid, pipeline_plan=None):
    request = validate_loaded_scope_request(request, pipeline_plan=pipeline_plan)
    _processes(request_sha256, nonce, worker_pid, supervisor_pid)
    _require(request_sha256 == loaded_scope_request_sha256(request, pipeline_plan=pipeline_plan), 'Handshake request-file SHA differs from canonical-LF request')
    declaration = None
    if request['action'] == 'execute_candidate':
        plan = validate_visual_v0_pipeline_plan(pipeline_plan)
        declaration = dict(plan['resource'], worker_pid=worker_pid)
    return dict(schema_version=1, phase_id=PHASE_ID, handshake_id=HANDSHAKE_ID,
        request_sha256=request_sha256, nonce=nonce, worker_pid=worker_pid, supervisor_pid=supervisor_pid,
        action=request['action'], profile_id=request['resource_policy']['profile_id'],
        producer_source_sha256=request['source_sha256'][WORKER_SOURCE], resource_policy=request['resource_policy'],
        pipeline_worker_declaration=declaration, scope=scope_flags())


def validate_loaded_scope_handshake(value, request, *, expected_request_sha256, expected_nonce,
        worker_pid, supervisor_pid, pipeline_plan=None):
    _require(type(value) is dict and set(value) == HANDSHAKE_FIELDS, 'Exact first handshake fields required')
    expected = build_loaded_scope_handshake(request, request_sha256=expected_request_sha256,
        nonce=expected_nonce, worker_pid=worker_pid, supervisor_pid=supervisor_pid, pipeline_plan=pipeline_plan)
    _same(value, expected, 'Assigned exact PID/parent/nonce/source/action/limit handshake differs')
    return expected


def build_loaded_scope_permit(*, request_sha256, nonce, worker_pid, supervisor_pid):
    _processes(request_sha256, nonce, worker_pid, supervisor_pid)
    return dict(schema_version=1, phase_id=PHASE_ID, request_sha256=request_sha256, nonce=nonce,
        worker_pid=worker_pid, supervisor_pid=supervisor_pid, kind='execute_after_ready')


def validate_loaded_scope_permit(value, *, expected_request_sha256, expected_nonce, worker_pid, supervisor_pid):
    _require(type(value) is dict and set(value) == PERMIT_FIELDS, 'Exact second after-ready permit fields required')
    expected = build_loaded_scope_permit(request_sha256=expected_request_sha256,
        nonce=expected_nonce, worker_pid=worker_pid, supervisor_pid=supervisor_pid)
    _same(value, expected, 'Second permit is not bound to the exact assigned worker/request/nonce')
    return expected
