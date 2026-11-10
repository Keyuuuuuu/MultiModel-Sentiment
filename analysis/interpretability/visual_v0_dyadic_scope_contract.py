"""Pure two-gate metadata for one loaded pixel-candidate CPU scope, not FD quality."""
import hashlib
import json
from . import visual_v0_loaded_scope_contract as base
from .visual_v0_loaded_pixel_contract import SOURCE_NAMES as CORE_SOURCES
from .visual_v0_dyadic_directional import validate_dyadic_directional_plan
SOURCE_NAMES=tuple(CORE_SOURCES)+('analysis/interpretability/visual_v0_dyadic_directional.py','analysis/interpretability/visual_v0_dyadic_execution.py')

PHASE_ID='visual_v0_dyadic_CPU_scope_v1'
HANDSHAKE_ID='visual_v0_dyadic_CPU_handshake_v1'
CONTRACT_SOURCE='analysis/interpretability/visual_v0_dyadic_scope_contract.py'
SCOPE_SOURCE='analysis/interpretability/visual_v0_dyadic_scope.py'
WORKER_SOURCE='analysis/interpretability/visual_v0_dyadic_worker.py'
PRODUCER_ENTRYPOINT='analysis.interpretability.visual_v0_dyadic_worker:main'
PROFILE_ID='VISUAL_V0_DYADIC_DIAGNOSTIC_CPU_V1'
BASE_SOURCE='analysis/interpretability/endpoint_cohort_cpu_scope.py'
JOB_SOURCE='analysis/interpretability/windows_memory_job.py'
REQUIRED_SOURCES=set(SOURCE_NAMES)|{CONTRACT_SOURCE,SCOPE_SOURCE,WORKER_SOURCE,BASE_SOURCE,JOB_SOURCE,
    'analysis/interpretability/visual_v0_loaded_scope_contract.py'}
INSTALLED_SOURCES=set(base.INSTALLED_SOURCES)
REQUEST_FIELDS=set(base.REQUEST_FIELDS)
PIPELINE_FIELDS=set(base.PIPELINE_FIELDS)
HANDSHAKE_FIELDS=set(base.HANDSHAKE_FIELDS)
PERMIT_FIELDS=set(base.PERMIT_FIELDS)
canonical_loaded_scope_json=base.canonical_loaded_scope_json


def _require(ok,message):
    if not ok:raise ValueError(message)


def scope_flags():
    return dict(metadata_contract_only=True,fresh_loaded_ordinary_directional_diagnostics_only=True,
        prior_gradient_is_only_saved_unverified_candidate=True,previous_product_consumers_not_replayed=True,
        file_preflight_plan_never_executes_its_declared_reference_forward=True,
        twelve_fresh_scores_no_new_input_backward=True,all_rows_unresolved_without_model_specific_forward_and_smoothness_providers=True,
        fresh_physical_commit_disk_and_shared_CPU_lease_required=True,unique_dispatch_and_two_stage_Job_ready_permit_required=True,
        OS_scope_independently_authenticated=False,trained_parent_bound=False,actual_parent_classes_authenticated=False,
        source_ROI_identity_verified=False,physical_or_global_AV_verified=False,real_visual_numeric_admission=False,
        gradient_numerical_quality_verified=False,resource_capacity_authenticated=False,scientific_execution_authorized=False,
        full_gradient_IG_or_faithfulness_certificate=False)


def build_loaded_scope_resource_policy(action,*,pipeline_plan=None):
    _require(action=='execute_dyadic_diagnostics','Only the new loaded pixel candidate action is supported')
    if pipeline_plan is not None:
        resource=validate_dyadic_directional_plan(pipeline_plan)['resource']
        limits=dict(cooperative_worker_seconds=120,maximum_worker_seconds=150,
            maximum_process_commit_bytes=2*1024**3,maximum_output_bytes=256*1024**2)
        base._same({key:resource[key] for key in limits},limits,'This native profile is one fixed finite attempt, not arbitrary capacity')
    return dict(schema_version=1,profile_id=PROFILE_ID,
        minimum_available_physical_bytes=2560*1024**2,minimum_system_commit_headroom_bytes=2560*1024**2,
        maximum_process_commit_bytes=2*1024**3,minimum_free_output_disk_bytes=512*1024**2,
        emergency_available_physical_bytes=512*1024**2,emergency_system_commit_headroom_bytes=512*1024**2,
        maximum_worker_seconds=150,cooperative_worker_seconds=120,maximum_active_processes=1,kill_on_close=True,
        maximum_torch_threads=1,maximum_torch_interop_threads=1,maximum_checkpoint_loads=1,
        maximum_meta_branch_constructions=1,maximum_model_forwards=12,maximum_input_backward_calls=0,
        heavy_imports_permitted=True,maximum_output_bytes=256*1024**2,maximum_log_bytes_per_stream=2*1024**2,
        maximum_source_members=64,maximum_source_total_bytes=8*1024**2,
        fresh_resource_probe_before_dispatch_required=True,fresh_resource_probe_after_ready_required=True,
        shared_CPU_lease_required=True,unique_dispatch_claim_required=True,
        Job_assigned_before_first_handshake_required=True,zero_heavy_ready_before_second_permit_required=True)


def validate_loaded_scope_policy(value,*,action,pipeline_plan=None):
    expected=build_loaded_scope_resource_policy(action,pipeline_plan=pipeline_plan)
    base._same(value,expected,'Exact loaded-pixel OS policy required')
    return expected


def validate_loaded_scope_request(value,*,pipeline_plan=None):
    _require(type(value) is dict and set(value)==REQUEST_FIELDS,'Exact loaded-pixel request fields required')
    _require(type(value['schema_version']) is int and value['schema_version']==1 and value['phase_id']==PHASE_ID
        and base._identifier(value['request_id']) and value['action']=='execute_dyadic_diagnostics'
        and value['producer_entrypoint']==PRODUCER_ENTRYPOINT,'New pixel phase/action/entrypoint identity required')
    _require(base._research_relative(value['case_directory']) and value['case_directory'].endswith('/case')
        and base._local_absolute(value['python_executable']) and base._hex(value['python_executable_sha256']),
        'Research child/case and explicit local Python FILE identity required')
    sources=value['source_sha256']
    _require(type(sources) is dict and REQUIRED_SOURCES<=set(sources) and len(sources)<=64
        and all(base._source(name) and base._hex(pin) for name,pin in sources.items()),'Complete bounded new pixel/source graph required')
    plan=validate_dyadic_directional_plan(pipeline_plan)
    pipeline=value['pipeline']
    _require(type(pipeline) is dict and set(pipeline)==PIPELINE_FIELDS
        and base._research_relative(pipeline['plan_path']) and pipeline['plan_path'].endswith('.json'),
        'Externally pinned new pixel plan required')
    raw=canonical_loaded_scope_json(plan)+b'\n'
    _require(type(pipeline['plan_bytes']) is int and pipeline['plan_bytes']==len(raw)
        and pipeline['plan_sha256']==hashlib.sha256(raw).hexdigest(),'Exact canonical-LF pixel plan SHA/bytes required')
    _require(type(pipeline['roots']) is dict and set(pipeline['roots'])=={'run','protocol','sources','prepared'}
        and all(base._local_absolute(path) for path in pipeline['roots'].values())
        and base._local_absolute(pipeline['bundle_root']),'Four explicit original roots and bundle required')
    validate_loaded_scope_policy(value['resource_policy'],action='execute_dyadic_diagnostics',pipeline_plan=plan)
    base._same(value['scope'],scope_flags(),'Pixel candidate cannot claim numerical quality or trained-parent admission')
    return json.loads(canonical_loaded_scope_json(value))


def loaded_scope_request_sha256(request,*,pipeline_plan=None):
    return hashlib.sha256(canonical_loaded_scope_json(validate_loaded_scope_request(request,pipeline_plan=pipeline_plan))+b'\n').hexdigest()


def build_loaded_scope_handshake(request,*,request_sha256,nonce,worker_pid,supervisor_pid,pipeline_plan=None):
    request=validate_loaded_scope_request(request,pipeline_plan=pipeline_plan)
    base._processes(request_sha256,nonce,worker_pid,supervisor_pid)
    _require(request_sha256==loaded_scope_request_sha256(request,pipeline_plan=pipeline_plan),'Pixel request external canonical-LF SHA differs')
    return dict(schema_version=1,phase_id=PHASE_ID,handshake_id=HANDSHAKE_ID,request_sha256=request_sha256,
        nonce=nonce,worker_pid=worker_pid,supervisor_pid=supervisor_pid,action='execute_dyadic_diagnostics',profile_id=PROFILE_ID,
        producer_source_sha256=request['source_sha256'][WORKER_SOURCE],resource_policy=request['resource_policy'],
        pipeline_worker_declaration=dict(pipeline_plan['resource'],worker_pid=worker_pid),scope=scope_flags())


def validate_loaded_scope_handshake(value,request,*,expected_request_sha256,expected_nonce,worker_pid,supervisor_pid,pipeline_plan=None):
    _require(type(value) is dict and set(value)==HANDSHAKE_FIELDS,'Exact pixel first-gate fields required')
    expected=build_loaded_scope_handshake(request,request_sha256=expected_request_sha256,nonce=expected_nonce,
        worker_pid=worker_pid,supervisor_pid=supervisor_pid,pipeline_plan=pipeline_plan)
    base._same(value,expected,'Exact pixel request/PID/nonce/source/profile handshake differs')
    return expected


def build_loaded_scope_permit(*,request_sha256,nonce,worker_pid,supervisor_pid):
    base._processes(request_sha256,nonce,worker_pid,supervisor_pid)
    return dict(schema_version=1,phase_id=PHASE_ID,request_sha256=request_sha256,nonce=nonce,
        worker_pid=worker_pid,supervisor_pid=supervisor_pid,kind='execute_after_ready')


def validate_loaded_scope_permit(value,*,expected_request_sha256,expected_nonce,worker_pid,supervisor_pid):
    _require(type(value) is dict and set(value)==PERMIT_FIELDS,'Exact pixel second-gate fields required')
    expected=build_loaded_scope_permit(request_sha256=expected_request_sha256,nonce=expected_nonce,
        worker_pid=worker_pid,supervisor_pid=supervisor_pid)
    base._same(value,expected,'Pixel second permit differs from assigned exact request/PID/nonce')
    return expected
