"""Thin pure metadata contract for one untrained native-geometry generator Job.

It is a separate action/profile. No parent provenance, training result or
forward-capacity qualification follows from a metadata or generator check.
"""
from __future__ import annotations
import hashlib
from datetime import datetime
import re

from . import visual_v0_loaded_scope_contract as base

PHASE_ID = 'visual_v0_native_two_frame_CPU_scope_v1'
HANDSHAKE_ID = 'visual_v0_native_two_frame_CPU_handshake_v1'
CONTRACT_SOURCE = 'analysis/interpretability/visual_v0_native_two_frame_scope_contract.py'
SCOPE_SOURCE = 'analysis/interpretability/visual_v0_native_two_frame_scope.py'
WORKER_SOURCE = 'analysis/interpretability/visual_v0_native_two_frame_worker.py'
HELPER_SOURCE = 'analysis/interpretability/visual_v0_native_two_frame_fixture.py'
EXPORT_SOURCE = 'analysis/interpretability/visual_v0_rgb_export.py'
PRODUCER_ENTRYPOINT = 'analysis.interpretability.visual_v0_native_two_frame_worker:main'
PROFILE_ID = 'VISUAL_V0_NATIVE_TWO_FRAME_GENERATOR_CPU_V1'
LUT_SOURCE = 'artifacts/interpretability/VISUAL_V0_RGB_INPUT_20261106R1/probe_R1/normalization_lut.json'
LUT_SHA256 = '2781209c3ea475e2687dafb2851eb13c8b769e5ce4f9e16878928df867e3f31b'
REQUIRED_SOURCES = set(base.REQUIRED_SOURCES) | {CONTRACT_SOURCE, SCOPE_SOURCE, WORKER_SOURCE, HELPER_SOURCE, EXPORT_SOURCE, LUT_SOURCE}
INSTALLED_SOURCES = set(base.INSTALLED_SOURCES)
REQUEST_FIELDS = set(base.REQUEST_FIELDS)
HANDSHAKE_FIELDS = set(base.HANDSHAKE_FIELDS)
PERMIT_FIELDS = set(base.PERMIT_FIELDS)
canonical_loaded_scope_json = base.canonical_loaded_scope_json


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_native_geometry_run_id(value):
    _require(type(value) is str and re.fullmatch(r'R[0-9]{8}-[0-9a-f]{8}', value), 'Explicit synthetic run naming RYYYYMMDD-8hex required')
    try:
        datetime.strptime(value[1:9], '%Y%m%d')
    except ValueError as error:
        raise ValueError('Synthetic naming date must be a real calendar date, not a training event') from error
    return value


def scope_flags():
    return dict(metadata_contract_only=True, synthetic_untrained_tool_fixture_only=True,
        generated_epoch_and_metric_declarations_are_not_training_results=True,
        generator_peak_not_transferred_to_forward_capacity=True,
        fresh_physical_commit_disk_and_shared_CPU_lease_required=True,
        unique_dispatch_and_two_stage_Job_ready_permit_required=True,
        OS_scope_independently_authenticated=False, candidate_capacity_verified=False,
        trained_parent_bound=False, actual_parent_classes_authenticated=False,
        source_ROI_identity_verified=False, physical_or_global_AV_verified=False,
        real_visual_numeric_admission=False, resource_capacity_authenticated=False,
        scientific_execution_authorized=False, actual_training_or_evaluation_authenticated=False)


def build_loaded_scope_resource_policy(action, *, pipeline_plan=None):
    _require(action == 'generate_fixture' and pipeline_plan is None, 'Only the independent untrained generator action is supported')
    return dict(schema_version=1, profile_id=PROFILE_ID,
        minimum_available_physical_bytes=2560 * 1024**2, minimum_system_commit_headroom_bytes=2560 * 1024**2,
        maximum_process_commit_bytes=2 * 1024**3, minimum_free_output_disk_bytes=1024**3,
        emergency_available_physical_bytes=512 * 1024**2, emergency_system_commit_headroom_bytes=512 * 1024**2,
        maximum_worker_seconds=120, cooperative_worker_seconds=90, maximum_active_processes=1,
        kill_on_close=True, maximum_torch_threads=1, maximum_torch_interop_threads=1, maximum_checkpoint_loads=0,
        maximum_meta_branch_constructions=0, maximum_model_forwards=0, maximum_input_backward_calls=0,
        maximum_CPU_backbone_constructions=1, maximum_CPU_branch_constructions=1, maximum_checkpoint_saves=1,
        heavy_imports_permitted=True, maximum_output_bytes=512 * 1024**2, maximum_log_bytes_per_stream=2 * 1024**2,
        maximum_source_members=64, maximum_source_total_bytes=8 * 1024**2,
        fresh_resource_probe_before_dispatch_required=True, fresh_resource_probe_after_ready_required=True,
        shared_CPU_lease_required=True, unique_dispatch_claim_required=True,
        Job_assigned_before_first_handshake_required=True, zero_heavy_ready_before_second_permit_required=True)


def validate_loaded_scope_policy(value, *, action, pipeline_plan=None):
    expected = build_loaded_scope_resource_policy(action, pipeline_plan=pipeline_plan)
    base._same(value, expected, 'Exact independent native-geometry generator policy required')
    return expected


def validate_loaded_scope_request(value, *, pipeline_plan=None):
    _require(type(value) is dict and set(value) == REQUEST_FIELDS, 'Exact generator request fields required')
    _require(type(value['schema_version']) is int and value['schema_version'] == 1 and value['phase_id'] == PHASE_ID
        and value['action'] == 'generate_fixture' and value['producer_entrypoint'] == PRODUCER_ENTRYPOINT
        and value['pipeline'] is None and pipeline_plan is None, 'Only pipeline-free synthetic generator requests are supported')
    validate_native_geometry_run_id(value['request_id'])
    sources = value['source_sha256']
    _require(type(sources) is dict and REQUIRED_SOURCES.issubset(sources) and len(sources) <= 64
        and sources[LUT_SOURCE] == LUT_SHA256, 'Complete generator source graph and exact frozen runtime LUT input required')
    _require(all(base._hex(pin) and (name == LUT_SOURCE or base._source(name)) for name, pin in sources.items()),
        'Only safe project/exact-installed sources and the one fixed LUT input are allowed')
    # Reuse unchanged path/interpreter/source shape rules, without transferring
    # the old action, resource policy, entrypoint or qualification.
    proxy = dict(value, phase_id=base.PHASE_ID, action='probe_only', producer_entrypoint=base.PRODUCER_ENTRYPOINT,
        source_sha256={name: pin for name, pin in sources.items() if name != LUT_SOURCE},
        resource_policy=base.build_loaded_scope_resource_policy('probe_only'), scope=base.scope_flags())
    base.validate_loaded_scope_request(proxy)
    validate_loaded_scope_policy(value['resource_policy'], action='generate_fixture')
    base._same(value['scope'], scope_flags(), 'A generator declaration cannot become trained-parent, capacity or scientific evidence')
    return __import__('json').loads(canonical_loaded_scope_json(value))


def loaded_scope_request_sha256(request, *, pipeline_plan=None):
    checked = validate_loaded_scope_request(request, pipeline_plan=pipeline_plan)
    return hashlib.sha256(canonical_loaded_scope_json(checked) + b'\n').hexdigest()


def build_loaded_scope_handshake(request, *, request_sha256, nonce, worker_pid, supervisor_pid, pipeline_plan=None):
    request = validate_loaded_scope_request(request, pipeline_plan=pipeline_plan)
    base._processes(request_sha256, nonce, worker_pid, supervisor_pid)
    _require(request_sha256 == loaded_scope_request_sha256(request), 'Generator request external canonical-LF SHA differs')
    return dict(schema_version=1, phase_id=PHASE_ID, handshake_id=HANDSHAKE_ID, request_sha256=request_sha256,
        nonce=nonce, worker_pid=worker_pid, supervisor_pid=supervisor_pid, action='generate_fixture',
        profile_id=PROFILE_ID, producer_source_sha256=request['source_sha256'][WORKER_SOURCE],
        resource_policy=request['resource_policy'], pipeline_worker_declaration=None, scope=scope_flags())


def validate_loaded_scope_handshake(value, request, *, expected_request_sha256, expected_nonce,
        worker_pid, supervisor_pid, pipeline_plan=None):
    _require(type(value) is dict and set(value) == HANDSHAKE_FIELDS, 'Exact generator first handshake fields required')
    expected = build_loaded_scope_handshake(request, request_sha256=expected_request_sha256,
        nonce=expected_nonce, worker_pid=worker_pid, supervisor_pid=supervisor_pid, pipeline_plan=pipeline_plan)
    base._same(value, expected, 'Exact generator PID/parent/nonce/source/profile handshake differs')
    return expected


def build_loaded_scope_permit(*, request_sha256, nonce, worker_pid, supervisor_pid):
    base._processes(request_sha256, nonce, worker_pid, supervisor_pid)
    return dict(schema_version=1, phase_id=PHASE_ID, request_sha256=request_sha256, nonce=nonce,
        worker_pid=worker_pid, supervisor_pid=supervisor_pid, kind='execute_after_ready')


def validate_loaded_scope_permit(value, *, expected_request_sha256, expected_nonce, worker_pid, supervisor_pid):
    _require(type(value) is dict and set(value) == PERMIT_FIELDS, 'Exact generator second permit fields required')
    expected = build_loaded_scope_permit(request_sha256=expected_request_sha256, nonce=expected_nonce,
        worker_pid=worker_pid, supervisor_pid=supervisor_pid)
    base._same(value, expected, 'Generator second permit differs from assigned exact request/PID/nonce')
    return expected
