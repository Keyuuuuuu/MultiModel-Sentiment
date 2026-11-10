"""Finite Windows supervision for one NEW synthetic V0 six-condition engineering case.

Only exact-PID process ownership, resource observations and immutable source
pins are handled here. This profile never admits a trained CLIP parent, media,
scientific gradient quality, training, a GPU or a paid session.
"""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import secrets
import subprocess
import sys
import time

from . import endpoint_cohort_cpu_scope as base

ROOT=base.ROOT
BASE_SOURCE='analysis/interpretability/endpoint_cohort_cpu_scope.py'
BASE_SOURCE_SHA256='52c1c2a7b8a9852c9ce6570a4e939026852d265f142526e62d14072d423b0bc9'
JOB_SOURCE='analysis/interpretability/windows_memory_job.py'
JOB_SOURCE_SHA256='7cc5f042558541a08b7312ada6f068831e0b32681c9a963105cc3f29dd9dd815'
SCOPE_SOURCE='analysis/interpretability/visual_v0_controls_cpu_scope.py'
WORKER_SOURCE='analysis/interpretability/visual_v0_controls_worker.py'
METHOD_POLICY_SOURCE='configs/interpretability_visual_v0_six_condition_v1.json'
RESOURCE_POLICY_SOURCE='configs/interpretability_visual_v0_controls_cpu_v1.json'
PHASE_ID='visual_v0_synthetic_six_condition_engineering'
HANDSHAKE_ID='visual_v0_six_condition_cpu_scope_v1'
FIXTURE_ID='visual_v0_six_condition_arithmetic_v1'
SAMPLE_ID='synthetic-visual-controls-009'
CLASSES=['ang','hap','neu','sad']
LOCK_PATH=base.LOCK_PATH
DISPATCH_CLAIM_ROOT=ROOT/'artifacts/interpretability/VISUAL_V0_SIX_CONDITION_CPU_20261106R1/dispatch_claims'
SITE_PACKAGES=base.SITE_PACKAGES
WORKER_ENV=dict(base.WORKER_ENV)
ENV_PREFIX='VISUAL_V0_CONTROLS_CPU'
MAX_SOURCE_BYTES=1024*1024
MAX_SOURCE_TOTAL_BYTES=4*1024*1024
MAX_SOURCE_MEMBERS=32
MAX_REQUEST_BYTES=256*1024
MAX_CASE_MEMBERS=512

ENGINEERING_POLICY=dict(schema_version=1,policy_id='VISUAL_V0_SIX_CONDITION_CPU_ENGINEERING_V1',
    scope='synthetic_arithmetic_fixture_only_not_real_visual_parent',
    minimum_available_physical_bytes=2684354560,minimum_system_commit_headroom_bytes=2684354560,
    maximum_process_commit_bytes=1073741824,minimum_free_output_disk_bytes=268435456,
    emergency_available_physical_bytes=536870912,emergency_system_commit_headroom_bytes=536870912,
    maximum_worker_seconds=90,cooperative_worker_seconds=60,maximum_active_processes=1,
    kill_on_close=True,maximum_model_forwards=6,maximum_input_backward_calls=0,
    maximum_torch_threads=1,maximum_output_bytes=268435456,maximum_log_bytes_per_stream=2097152)

METHOD_POLICY={'schema_version': 1, 'policy_id': 'VISUAL_V0_SIX_CONDITION_SYNTHETIC_ENGINEERING_V1', 'origin': 'synthetic_fixture', 'fixture_id': 'visual_v0_six_condition_arithmetic_v1', 'sample_id': 'synthetic-visual-controls-009', 'classes': ['ang', 'hap', 'neu', 'sad'], 'target_index': 1, 'target_class': 'hap', 'frame_shape': [1, 4, 3, 224, 224], 'frame_mask': [[True, False, True, True]], 'frame_times_s': [[0.125, 0.0, 0.625, 1.5]], 'prepared_duration_s': 2.0, 'target_frames': [0], 'control_frames': [3], 'target_box_xyxy': [16, 16, 32, 48], 'control_box_xyxy': [192, 176, 208, 208], 'conditions': ['original', 'identity_clone', 'target', 'temporal_control', 'spatial_control', 'joint_control'], 'maximum_model_forwards': 6, 'maximum_input_backward_calls': 0, 'identity_gate': 'all_eleven_original_clone_tensor_bytes_equal_before_effects', 'replacement': 'positive_FP32_zero_in_normalized_model_input_not_neutral_face', 'trained_parent_bound': False, 'real_visual_numeric_admission': False, 'execution_authorized': False}

REQUIRED_SOURCES={'analysis/interpretability/visual_v0_control_comparison_contract.py', 'configs/interpretability_visual_v0_controls_cpu_v1.json', 'analysis/interpretability/visual_v0_control_execution.py', 'analysis/interpretability/visual_v0_control_readback.py', 'analysis/interpretability/visual_v0_reference_capture.py', 'analysis/interpretability/visual_v0_token_layout.py', 'analysis/interpretability/windows_memory_job.py', 'analysis/interpretability/input_attribution.py', 'analysis/interpretability/visual_v0_controls_cpu_scope.py', 'tests/visual_v0_pixel_fixture.py', 'analysis/interpretability/visual_v0_controls_worker.py', 'analysis/interpretability/visual_v0_control_plan.py', 'tests/visual_v0_six_condition_fixture.py', 'analysis/interpretability/visual_v0_trace_contract.py', 'analysis/interpretability/window_controls.py', 'analysis/interpretability/visual_v0_control_comparison_readback.py', 'analysis/interpretability/visual_v0_trace_readback.py', 'analysis/interpretability/trace_recorder.py', 'src/avemotion/models.py', 'analysis/interpretability/endpoint_cohort_cpu_scope.py', 'analysis/interpretability/visual_v0_control_edit.py', 'configs/interpretability_visual_v0_six_condition_v1.json'}
DECLARATION_KEYS=('origin','fixture_id','sample_id','target_index','target_class','classes',
    'frame_shape','frame_mask','frame_times_s','prepared_duration_s')
REQUEST_KEYS={'schema_version','phase_id','producer_entrypoint','case_directory',
    'python_executable','python_executable_sha256','source_sha256','resource_policy',
    'method_policy_path','method_policy_sha256','input_file','input_file_sha256','plan_file','plan_file_sha256'}|set(DECLARATION_KEYS)

_canonical,_sha,_hex,_positive,_write,_now=base._canonical,base._sha,base._hex,base._positive,base._write,base._now
probe=base.probe
_import_contract=base._import_contract

def _require(value,message):
    if not value:raise ValueError(message)

def _heavy_import_guard():
    _require(not any(name in sys.modules for name in ('torch','transformers','numpy','avemotion.models')),
        'Visual engineering supervision/handshake must precede heavy imports')

def _pairs(items):
    result={}
    for key,value in items:
        _require(key not in result,'Duplicate request/handshake keys refused');result[key]=value
    return result

def _read_json(raw):
    value=json.loads(raw,object_pairs_hook=_pairs,
        parse_constant=lambda token:(_ for _ in ()).throw(ValueError('Nonfinite request metadata refused')))
    _canonical(value)
    return value

def _policy(value):
    _require(type(value) is dict and _canonical(value)==_canonical(ENGINEERING_POLICY),
        'Exact independent synthetic engineering resource policy required; not a real visual admission')
    return value

def _declaration(value):
    expected=dict(origin='synthetic_fixture',fixture_id=FIXTURE_ID,sample_id=SAMPLE_ID,
        target_index=1,target_class='hap',classes=CLASSES,
        frame_shape=[1,4,3,224,224],frame_mask=[[True,False,True,True]],
        frame_times_s=[[.125,0.,.625,1.5]],prepared_duration_s=2.0)
    _require(type(value) is dict and all(key in value for key in DECLARATION_KEYS)
        and _canonical({key:value[key] for key in DECLARATION_KEYS})==_canonical(expected),
        'Only the newly fixed synthetic SIX-condition input/target is supported')
    return expected

def decide(snapshot,policy):
    """Pure resource decision, distinct from scientific/real-model authority."""
    p=_policy(policy);reasons=[]
    if type(snapshot) is not dict:snapshot={}
    for key,limit in [('physical_available_bytes',p['minimum_available_physical_bytes']),
        ('system_commit_headroom_bytes',p['minimum_system_commit_headroom_bytes']),
        ('free_output_disk_bytes',p['minimum_free_output_disk_bytes'])]:
        observed=snapshot.get(key)
        if not _positive(observed):reasons.append(key+'_unknown_or_invalid')
        elif observed<limit:reasons.append(key+'_below_required')
    if (type(snapshot.get('schema_version')) is not int or snapshot.get('schema_version')!=1 or snapshot.get('platform')!='nt'
        or snapshot.get('physical_API')!='GlobalMemoryStatusEx'
        or snapshot.get('commit_API')!='K32GetPerformanceInfo' or snapshot.get('errors')!={}):
        reasons.append('observation_contract_or_errors_differ')
    total_phys=snapshot.get('physical_total_bytes');avail=snapshot.get('physical_available_bytes')
    if not _positive(total_phys) or not _positive(avail) or avail>total_phys:
        reasons.append('physical_identity_invalid')
    page,total,limit=(snapshot.get(k) for k in ['system_commit_page_size','system_commit_total_pages','system_commit_limit_pages'])
    if (not _positive(page) or type(total) is not int or total<0 or not _positive(limit) or total>limit
        or snapshot.get('system_commit_total_bytes')!=total*page
        or snapshot.get('system_commit_limit_bytes')!=limit*page
        or snapshot.get('system_commit_headroom_bytes')!=(limit-total)*page):
        reasons.append('system_commit_page_to_byte_identity_invalid')
    return dict(schema_version=1,phase_id=PHASE_ID,admitted=not reasons,
        status='resource_admitted_for_synthetic_engineering_only' if not reasons else 'deferred_resources',
        reasons=reasons,process_commit_limit_bytes=p['maximum_process_commit_bytes'],
        required_physical_available_bytes=p['minimum_available_physical_bytes'],
        required_system_commit_headroom_bytes=p['minimum_system_commit_headroom_bytes'],
        trained_visual_parent_resource_admitted=False,scientific_execution_authorized=False,
        audio_resource_policy_transferred=False,immediate_fresh_probe_required=True)

def _source(relative):
    _require(type(relative) is str and '\\' not in relative and ':' not in relative,'Relative forward-slash source path required')
    rel=PurePosixPath(relative)
    _require(not rel.is_absolute() and '..' not in rel.parts,'Unsafe source path')
    allowed=(relative.startswith(('analysis/interpretability/','tests/','src/avemotion/')) and rel.suffix=='.py')
    allowed|=(relative.startswith('configs/interpretability_') and rel.suffix=='.json')
    _require(allowed,'Independent source/config whitelist required')
    result=ROOT/relative
    _require(result.is_file() and not _linked(result) and result.resolve().is_relative_to(ROOT.resolve()),'Regular workspace source required')
    _require(not any(_linked(p) for p in result.parents if p==ROOT or ROOT in p.parents),'Linked source parent refused')
    return result

def _case_directory(relative):
    _require(type(relative) is str and '\\' not in relative and ':' not in relative,'Explicit relative case directory required')
    rel=PurePosixPath(relative)
    _require(not rel.is_absolute() and '..' not in rel.parts and relative.startswith('artifacts/interpretability/'),
        'Case output must remain in independent research artifacts')
    result=ROOT/relative
    _require(result.resolve().is_relative_to((ROOT/'artifacts/interpretability').resolve()),'Case output escaped research artifacts')
    _require(not _linked(result) and not any(_linked(p) for p in result.parents if p==ROOT or ROOT in p.parents),
        'Linked case output refused')
    _require(not result.exists() or result.is_dir(),'Case output must be a directory')
    return result

def _linked(path):
    return path.is_symlink() or getattr(path,'is_junction',lambda:False)()

def _prepared_inputs(value):
    from .visual_v0_control_plan import validate_visual_v0_control_plan,canonical_control_json
    payloads={}
    for key,bound in [('input_file',16*3*224*224*4),('plan_file',128*1024)]:
        name=value[key]
        _require(type(name) is str and ':' not in name and '\\' not in name,'Relative independent prepared input path required')
        rel=PurePosixPath(name);path=ROOT/rel
        _require(not rel.is_absolute() and '..' not in rel.parts and name.startswith('artifacts/interpretability/'), 'Prepared input scope escaped')
        _require(path.resolve().is_relative_to((ROOT/'artifacts/interpretability').resolve()) and path.is_file()
            and not _linked(path) and not any(_linked(p) for p in path.parents if p==ROOT or ROOT in p.parents)
            and 0<path.stat().st_size<=bound,'Bounded regular prepared inputs required')
        raw=path.read_bytes();_require(len(raw)<=bound and _hex(value[key+'_sha256'])
            and hashlib.sha256(raw).hexdigest()==value[key+'_sha256'],'Prepared input external pin differs')
        payloads[key]=raw
    plan=validate_visual_v0_control_plan(_read_json(payloads['plan_file']))
    _require(payloads['plan_file']==canonical_control_json(plan)+b'\n','Canonical fixed input plan required')
    declaration=_declaration(value);inputs=plan['inputs']
    _require(plan['frame_shape']==declaration['frame_shape'] and inputs['origin']=='synthetic_fixture'
        and inputs['sample_id']==declaration['sample_id'] and inputs['label_index']==declaration['target_index']
        and [inputs['frame_mask']]==declaration['frame_mask'] and [inputs['frame_times_s']]==declaration['frame_times_s']
        and inputs['prepared_duration_s']==declaration['prepared_duration_s'] and inputs['partition']=='train'
        and inputs['input_frames_sha256']==value['input_file_sha256']
        and len(payloads['input_file'])==4*3*224*224*4
        and inputs['target_frames']==[0] and inputs['control_frames']==[3]
        and inputs['target_box_xyxy']==[16,16,32,48] and inputs['control_box_xyxy']==[192,176,208,208],
        'Only new registered fixture9 manual plan/input may execute')
    return payloads,plan

def _request(path,expected):
    path=Path(path)
    _require(_hex(expected) and path.is_file() and not _linked(path) and path.stat().st_size<=MAX_REQUEST_BYTES
        and path.resolve().is_relative_to((ROOT/'artifacts/interpretability').resolve())
        and not any(_linked(p) for p in path.parents if p==ROOT or ROOT in p.parents),
        'Externally pinned finite independent request required')
    raw=path.read_bytes()
    _require(len(raw)<=MAX_REQUEST_BYTES and hashlib.sha256(raw).hexdigest()==expected,
        'Request bytes differ from their external pin')
    value=_read_json(raw)
    _require(type(value) is dict and set(value)==REQUEST_KEYS and type(value['schema_version']) is int
        and value['schema_version']==1 and value['phase_id']==PHASE_ID,
        'Exact synthetic visual engineering request fields required')
    _declaration(value);_policy(value['resource_policy']);_case_directory(value['case_directory'])
    _require(value['producer_entrypoint']==WORKER_SOURCE and value['method_policy_path']==METHOD_POLICY_SOURCE,
        'Only the frozen SIX-condition worker and independent method policy may run')
    _require(_canonical(_read_json(_source(METHOD_POLICY_SOURCE).read_bytes()))==_canonical(METHOD_POLICY),
        'Exact new six-condition method policy required; old directional profile refused')
    entry=_source(WORKER_SOURCE)
    python=Path(value['python_executable']);current=Path(getattr(sys,'_base_executable',sys.executable))
    _require(python.is_file() and not python.is_symlink() and os.path.samefile(python,current)
        and _hex(value['python_executable_sha256']) and _sha(python)==value['python_executable_sha256'],
        'Exact observed current base-Python FILE identity required')
    sources=value['source_sha256']
    _require(type(sources) is dict and REQUIRED_SOURCES<=set(sources) and len(sources)<=MAX_SOURCE_MEMBERS
        and sources[BASE_SOURCE]==BASE_SOURCE_SHA256 and sources[JOB_SOURCE]==JOB_SOURCE_SHA256,
        'Pinned independent producer/supervisor/fixture/source dependencies required')
    total=0
    for relative,pin in sources.items():
        source=_source(relative);size=source.stat().st_size;total+=size
        _require(_hex(pin) and size<=MAX_SOURCE_BYTES and _sha(source)==pin,'Frozen source differs: '+relative)
    _require(total<=MAX_SOURCE_TOTAL_BYTES,'Finite total source inventory required')
    _require(_hex(value['method_policy_sha256']) and value['method_policy_sha256']==sources[METHOD_POLICY_SOURCE],
        'Method policy SHA must match the frozen source inventory')
    _require(_canonical(_read_json(_source(RESOURCE_POLICY_SOURCE).read_bytes()))==_canonical(value['resource_policy']),
        'Embedded engineering policy differs from its immutable source file')
    _prepared_inputs(value)
    return value,entry,python

def _handshake(request,expected,nonce,worker_pid,supervisor_pid):
    return dict(schema_version=1,phase_id=PHASE_ID,handshake_id=HANDSHAKE_ID,
        request_sha256=expected,nonce=nonce,worker_pid=worker_pid,supervisor_pid=supervisor_pid,
        producer_source_sha256=request['source_sha256'][WORKER_SOURCE],
        process_commit_limit_bytes=request['resource_policy']['maximum_process_commit_bytes'],
        maximum_worker_seconds=request['resource_policy']['maximum_worker_seconds'],
        maximum_model_forwards=6,maximum_input_backward_calls=0,**_declaration(request))

def validate_visual_v0_controls_handshake(request_path):
    """Verify exact parent/PID/source before worker imports Torch or the fixture."""
    _heavy_import_guard()
    expected=os.environ.get(ENV_PREFIX+'_REQUEST_SHA256')
    request,entry,python=_request(request_path,expected)
    imports=_import_contract(sys.path)
    _require(Path(os.environ.get(ENV_PREFIX+'_REQUEST_PATH','')).resolve()==Path(request_path).resolve()
        and Path(sys.argv[0]).resolve()==entry.resolve() and sys.argv[1:]==['--worker',str(request_path)]
        and os.path.samefile(Path(getattr(sys,'_base_executable',sys.executable)),python),
        'Exact worker entry/Python/request identity differs')
    raw=sys.stdin.buffer.readline(16385)
    _require(raw.endswith(b'\n') and len(raw)<=16384,'One finite complete handshake line required')
    received=_read_json(raw)
    nonce=os.environ.get(ENV_PREFIX+'_NONCE')
    _require(_hex(nonce) and _canonical(received)==_canonical(_handshake(request,expected,nonce,os.getpid(),os.getppid())),
        'Exact assigned worker/PID/parent/nonce/source/count handshake differs')
    _require(all(os.environ.get(key)==value for key,value in WORKER_ENV.items()),'Forced offline CPU/thread environment differs')
    return dict(request=request,handshake=received,import_contract=imports,
        real_visual_parent_or_numeric_quality_authorized=False,model_calls_authenticated=False)

def _tree_bytes(directory,limit):
    total=0
    if directory.exists():
        _require(directory.is_dir() and not _linked(directory),'Regular case output directory required')
        count=0
        for path in directory.rglob('*'):
            count+=1;_require(count<=MAX_CASE_MEMBERS,'Finite case member count exceeded')
            _require(not _linked(path),'Linked output member refused')
            if path.is_file():
                total+=path.stat().st_size
                if total>limit:return total
    return total

def run_bounded_visual_v0_controls_worker(request_path,directory,*,expected_request_sha256):
    """Own one synthetic worker; reject resources/lease without starting a model."""
    _heavy_import_guard()
    _require(os.name=='nt','Windows exact-PID synthetic engineering scope required')
    from .windows_memory_job import WindowsMemoryJob,observe_owned_process_memory
    request_path=Path(request_path).absolute();request,entry,python=_request(request_path,expected_request_sha256)
    case=_case_directory(request['case_directory']);_require(not case.exists(),'New synthetic case directory required')
    directory=Path(directory)
    _require(directory.resolve().is_relative_to((ROOT/'artifacts/interpretability').resolve()) and not directory.exists()
        and not directory.resolve().is_relative_to(case.resolve()) and not case.resolve().is_relative_to(directory.resolve()),
        'New disjoint independent supervision directory required')
    directory.mkdir(parents=True)
    paths=[ROOT,ROOT/'src',SITE_PACKAGES];imports=_import_contract(paths)
    policy=request['resource_policy'];nonce=secrets.token_hex(32)
    lease=dict(schema_version=1,phase_id=PHASE_ID,supervisor_pid=os.getpid(),request_sha256=expected_request_sha256,nonce=nonce)
    LOCK_PATH.parent.mkdir(parents=True,exist_ok=True)
    try:
        with LOCK_PATH.open('xb') as stream:stream.write(_canonical(lease)+b'\n')
    except FileExistsError:
        result=dict(schema_version=1,phase_id=PHASE_ID,status='deferred_active_scope_lock',worker_spawned=False,
            worker_reaped=True,actual_model_calls=0,request_sha256=expected_request_sha256)
        _write(directory/'process_receipt.json',result);return result
    child=job=None;memory=[];reason=final_job=None;dispatch_entered=False;started=time.monotonic()
    claim_path=DISPATCH_CLAIM_ROOT/(expected_request_sha256+'.json')
    try:
        command=[str(python),'-S','-u',str(entry),'--worker',str(request_path)]
        _write(directory/'supervisor_claim.json',dict(schema_version=1,phase_id=PHASE_ID,
            supervisor_pid=os.getpid(),request_sha256=expected_request_sha256,source_sha256=request['source_sha256'],
            python_executable=str(python),declared_base_executable_FILE_sha256=request['python_executable_sha256'],
            loaded_process_image_sha256=None,command=command,controlled_PYTHONPATH=list(map(str,paths)),
            import_contract=imports,forced_worker_environment=WORKER_ENV,
            one_request_dispatch_claim=str(claim_path.relative_to(ROOT)),scientific_execution_authorized=False))
        snapshot=probe(directory);decision=decide(snapshot,policy)
        _write(directory/'admission.json',dict(snapshot=snapshot,decision=decision,request_sha256=expected_request_sha256))
        if not decision['admitted']:
            result=dict(schema_version=1,phase_id=PHASE_ID,status='deferred_resources',worker_spawned=False,
                worker_reaped=True,actual_model_calls=0,request_sha256=expected_request_sha256,decision=decision)
            _write(directory/'process_receipt.json',result);return result
        age=(_now()-datetime.fromisoformat(snapshot['observed_at'])).total_seconds()
        _require(0<=age<=5,'Immediate fresh resource observation required')
        _require(not claim_path.exists(),'This immutable request already has a dispatch claim; no automatic retry')
        env=dict(os.environ);env.update(WORKER_ENV)
        env.update({ENV_PREFIX+'_NONCE':nonce,ENV_PREFIX+'_REQUEST_PATH':str(request_path),
            ENV_PREFIX+'_REQUEST_SHA256':expected_request_sha256,'PYTHONPATH':os.pathsep.join(map(str,paths))})
        for key in ('PYTHONHOME','PYTHONINSPECT','PYTHONSTARTUP'):env.pop(key,None)
        with (directory/'stdout.log').open('xb') as stdout,(directory/'stderr.log').open('xb') as stderr:
            job=WindowsMemoryJob(policy['maximum_process_commit_bytes']);job.__enter__()
            DISPATCH_CLAIM_ROOT.mkdir(parents=True,exist_ok=True)
            _write(claim_path,dict(schema_version=1,phase_id=PHASE_ID,request_sha256=expected_request_sha256,
                supervisor_pid=os.getpid(),supervision_directory=str(directory.relative_to(ROOT)),
                status='dispatch_reserved_before_Popen_no_automatic_same_request_retry'))
            dispatch_entered=True
            child=subprocess.Popen(command,cwd=str(ROOT),env=env,stdin=subprocess.PIPE,stdout=stdout,stderr=stderr,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            job.assign(child)
            h=_handshake(request,expected_request_sha256,nonce,child.pid,os.getpid())
            _write(directory/'OS_job_assigned_before_handshake.json',dict(handshake=h,job=job.observation()))
            child.stdin.write(_canonical(h)+b'\n');child.stdin.flush();child.stdin.close()
            while child.poll() is None:
                memory.append(observe_owned_process_memory(child));current=probe(directory)
                with (directory/'resource_observations.jsonl').open('ab') as stream:
                    stream.write(_canonical(dict(elapsed_seconds=time.monotonic()-started,resources=current,process=memory[-1]))+b'\n')
                for key,floor in [('physical_available_bytes',policy['emergency_available_physical_bytes']),
                    ('system_commit_headroom_bytes',policy['emergency_system_commit_headroom_bytes'])]:
                    if not _positive(current.get(key)):reason='resource_observation_unavailable:'+key
                    elif current[key]<floor:reason='emergency_resource_floor:'+key
                if time.monotonic()-started>=policy['maximum_worker_seconds']:reason='hard_deadline'
                if any((directory/name).stat().st_size>policy['maximum_log_bytes_per_stream'] for name in ('stdout.log','stderr.log')):
                    reason='bounded_log_limit'
                try:
                    if _tree_bytes(case,policy['maximum_output_bytes'])>policy['maximum_output_bytes']:reason='case_output_byte_limit'
                    _request(request_path,expected_request_sha256)
                except (OSError,ValueError) as error:reason='source_request_or_output_drift:'+str(error)
                if reason:
                    final_job=job.observation();job.close();break
                time.sleep(.1)
            child.wait(timeout=5);memory.append(observe_owned_process_memory(child))
            if final_job is None:final_job=job.observation()
        _request(request_path,expected_request_sha256)
        if _tree_bytes(case,policy['maximum_output_bytes'])>policy['maximum_output_bytes']:reason='case_output_byte_limit'
        if any((directory/name).stat().st_size>policy['maximum_log_bytes_per_stream'] for name in ('stdout.log','stderr.log')):
            reason='bounded_log_limit'
        if time.monotonic()-started>=policy['maximum_worker_seconds']:reason='hard_deadline'
        result=dict(schema_version=1,phase_id=PHASE_ID,
            status='completed' if child.returncode==0 and reason is None else 'terminated' if reason else 'failed',
            request_sha256=expected_request_sha256,worker_pid=child.pid,supervisor_pid=os.getpid(),exit_code=child.returncode,
            worker_spawned=True,worker_reaped=child.poll() is not None,termination_reason=reason,
            elapsed_seconds=time.monotonic()-started,job=final_job,memory_observations=memory,
            stdout_sha256=_sha(directory/'stdout.log'),stderr_sha256=_sha(directory/'stderr.log'),
            maximum_declared_model_forwards=6,maximum_declared_input_backwards=0,
            model_calls_authenticated_by_runner=False,subprocess_success_is_not_scientific_success=True,
            real_visual_parent_resource_admitted=False,no_GPU_remote_download_training_or_paid_actions=True)
        _write(directory/'process_receipt.json',result);return result
    except BaseException as error:
        if job is not None:
            try:
                if job.handle is not None:final_job=job.observation()
            except OSError:pass
            job.close()
        cleanup_error=None
        if child is not None:
            try:
                if child.poll() is None:
                    try:child.wait(timeout=5)
                    except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
                else:child.wait(timeout=5)
            except BaseException as cleanup:
                cleanup_error=type(cleanup).__name__+': '+str(cleanup)
        known_reaped=child is not None and child.poll() is not None
        result=dict(schema_version=1,phase_id=PHASE_ID,status='supervision_failed',request_sha256=expected_request_sha256,
            error=type(error).__name__+': '+str(error),Popen_call_entered=dispatch_entered,
            worker_spawned=True if child is not None else None if dispatch_entered else False,
            worker_pid=None if child is None else child.pid,
            worker_reaped=known_reaped if child is not None else None if dispatch_entered else True,
            termination_reason=reason,job=final_job,elapsed_seconds=time.monotonic()-started,
            cleanup_error=cleanup_error,model_calls_authenticated_by_runner=False,
            no_automatic_same_request_retry=dispatch_entered or claim_path.exists())
        if not (directory/'process_receipt.json').exists():_write(directory/'process_receipt.json',result)
        raise
    finally:
        if job is not None:job.close()
        safe_to_release=(not dispatch_entered) or (child is not None and child.poll() is not None)
        if safe_to_release and LOCK_PATH.is_file() and LOCK_PATH.read_bytes()==_canonical(lease)+b'\n':LOCK_PATH.unlink()
