"""Independent stdlib-only19-forward/one-backward frozen-cohort case scope.

Only physical/commit probes, path/import checks and byte helpers are shared with
the sealed phaseA module. Request declarations do not authenticate membership,
true labels, validation admission, a parent or model execution.
"""
from datetime import datetime
import json
import math
import os
import re
from pathlib import Path
import secrets
import subprocess
import sys
import time

from . import endpoint_cohort_cpu_scope as base

ROOT = base.ROOT
SCOPE_SOURCE = 'analysis/interpretability/endpoint_cohort_case_cpu_scope.py'
BASE_SOURCE = base.SCOPE_SOURCE
BASE_SOURCE_SHA256 = '52c1c2a7b8a9852c9ce6570a4e939026852d265f142526e62d14072d423b0bc9'
JOB_SOURCE = base.JOB_SOURCE
LOCK_PATH = base.LOCK_PATH  # Same memory-worker exclusion as phaseA, not a new parallel lease.
PHASE_ID = 'frozen_endpoint_cohort_case'
CLASSES = ['ang', 'hap', 'neu', 'sad']
QUEUE_SHA256 = '265b00fc32a3f3b31c3fa84cbb5737f75d9c0115c01ce27152419f23f8bfd303'
METHOD_POLICY_SHA256 = '927934f1aa583b51159897ebcff5b849e7a93bf4dcead3fb6aaea319e289aad1'
CASE_KEYS = ('sample_id','partition','frozen_record_sha256','target_index','target_class','classes',
             'queue_sha256','method_policy_sha256')
HANDSHAKE_ID = 'endpoint_cohort_case_cpu_scope_v1'
SITE_PACKAGES = base.SITE_PACKAGES
WORKER_ENV = dict(base.WORKER_ENV)
MAX_LOG_BYTES = base.MAX_LOG_BYTES
MAX_SOURCE_BYTES = base.MAX_SOURCE_BYTES
GIB = 1024 ** 3
_sha, _hex, _canonical, _write, _now = base._sha, base._hex, base._canonical, base._write, base._now
_relative, _import_contract, probe = base._relative, base._import_contract, base.probe


def _policy(value):
    if not isinstance(value, dict):raise ValueError('Explicit independent cohort_case resource policy required')
    _canonical(value)
    positive = ('minimum_available_physical_bytes','minimum_process_commit_bytes','maximum_process_commit_bytes',
        'physical_reserve_bytes','system_commit_reserve_bytes','minimum_free_output_disk_bytes',
        'emergency_available_physical_bytes','emergency_system_commit_headroom_bytes')
    if (value.get('schema_version') != 1 or not isinstance(value.get('policy_id'),str) or not value['policy_id']
            or any(not base._positive(value.get(k)) for k in positive)
            or value['minimum_process_commit_bytes'] != value['maximum_process_commit_bytes']
            or value['maximum_process_commit_bytes'] != 2684354560
            or value['minimum_available_physical_bytes'] < 3758096384
            or value['physical_reserve_bytes'] < GIB or value['system_commit_reserve_bytes'] < GIB
            or value['minimum_free_output_disk_bytes'] < GIB
            or value['emergency_available_physical_bytes'] < GIB//2
            or value['emergency_system_commit_headroom_bytes'] < GIB//2
            or type(value.get('maximum_model_forwards')) is not int or value['maximum_model_forwards'] != 19
            or type(value.get('maximum_input_backward_calls')) is not int or value['maximum_input_backward_calls'] != 1
            or type(value.get('maximum_active_processes')) is not int or value['maximum_active_processes'] != 1
            or value.get('kill_on_close') is not True):
        raise ValueError('Fixed19-forward/1-backward finite cohort_case memory/one-worker policy required')
    for key, ceiling in (('maximum_worker_seconds',150),('cooperative_worker_seconds',120)):
        if type(value.get(key)) not in (int,float) or not math.isfinite(value[key]) or not 0 < value[key] <= ceiling:
            raise ValueError('Finite cohort_case hard150/cooperative120-second maxima required')
    if value['cooperative_worker_seconds'] >= value['maximum_worker_seconds']:
        raise ValueError('PhaseB requires a positive hard-deadline cleanup margin')
    return value


def decide(snapshot, policy):
    """Pure independent cohort_case physical/commit/disk admission; no source claim."""
    p = _policy(policy); cap = p['maximum_process_commit_bytes']; reasons = []
    physical = max(p['minimum_available_physical_bytes'],cap+p['physical_reserve_bytes'])
    commit = cap+p['system_commit_reserve_bytes']
    if not isinstance(snapshot,dict):snapshot = {}
    for key, threshold in (('physical_available_bytes',physical),('system_commit_headroom_bytes',commit),
                           ('free_output_disk_bytes',p['minimum_free_output_disk_bytes'])):
        value = snapshot.get(key)
        if not base._positive(value):reasons.append(key+'_unknown_or_invalid')
        elif value < threshold:reasons.append(key+'_below_required')
    if (snapshot.get('schema_version') != 1 or snapshot.get('platform') != 'nt'
            or snapshot.get('physical_API') != 'GlobalMemoryStatusEx' or snapshot.get('commit_API') != 'K32GetPerformanceInfo'):
        reasons.append('observation_API_or_platform_contract_differs')
    page,total,limit = (snapshot.get(k) for k in ('system_commit_page_size','system_commit_total_pages','system_commit_limit_pages'))
    if (not base._positive(page) or type(total) is not int or total < 0 or not base._positive(limit) or total > limit
            or snapshot.get('system_commit_total_bytes') != total*page
            or snapshot.get('system_commit_limit_bytes') != limit*page
            or snapshot.get('system_commit_headroom_bytes') != (limit-total)*page):
        reasons.append('system_commit_page_to_byte_identity_invalid')
    return dict(schema_version=1,phase_id=PHASE_ID,admitted=not reasons,
        status='resource_admitted_for_finite_unverified_cohort_case' if not reasons else 'deferred_resources',
        reasons=reasons,process_commit_limit_bytes=cap,required_physical_available_bytes=physical,
        required_system_commit_headroom_bytes=commit,
        scientific_parent_or_execution_authorization=False,frozen_cohort_evidence_authenticated=False,
        validation_gate_authenticated=False,
        old_fullcase_RAM_policy_changed=False,immediate_fresh_probe_required_by_runner=True)


def _declaration(value):
    """Validate declaration shape only; original cohort/true-label checks are outer."""
    sample = value.get('sample_id')
    target = value.get('target_index')
    if (not isinstance(sample,str) or re.fullmatch(r'Ses0[1-5][FM]_[A-Za-z0-9_]+_[FM][0-9]{3}',sample) is None
            or value.get('partition') not in ('train','val') or not _hex(value.get('frozen_record_sha256'))
            or type(target) is not int or not 0<=target<4 or value.get('classes')!=CLASSES
            or value.get('target_class')!=CLASSES[target]
            or value.get('queue_sha256')!=QUEUE_SHA256 or value.get('method_policy_sha256')!=METHOD_POLICY_SHA256):
        raise ValueError('Explicit frozen sample/partition/row/four-class target and queue/method declaration required')
    return {key:json.loads(_canonical(value[key])) for key in CASE_KEYS}


def _request(path, expected):
    path = Path(path)
    if (not _hex(expected) or path.is_symlink() or not path.is_file() or path.stat().st_size>256*1024
            or not path.resolve().is_relative_to(ROOT/'artifacts/interpretability') or _sha(path)!=expected):
        raise ValueError('Externally pinned bounded independent cohort_case request required')
    value = json.loads(path.read_text('utf-8'));_canonical(value)
    if value.get('schema_version')!=1 or value.get('phase_id')!=PHASE_ID:
        raise ValueError('Independent cohort_case request required, never a relabelled phaseA policy')
    _policy(value.get('resource_policy'))
    _declaration(value)
    entry = _relative(value.get('producer_entrypoint'))
    if (entry.suffix!='.py' or not (entry.is_relative_to(ROOT/'analysis/interpretability')
                                   or entry.is_relative_to(ROOT/'artifacts/interpretability'))):
        raise ValueError('Only a frozen independent Python producer can run')
    python = Path(value.get('python_executable','')); current = Path(getattr(sys,'_base_executable',sys.executable))
    if (not python.is_file() or python.is_symlink() or not os.path.samefile(python,current)
            or not _hex(value.get('python_executable_sha256')) or _sha(python)!=value['python_executable_sha256']):
        raise ValueError('Exact current base-Python identity required')
    sources = value.get('source_sha256'); required = {BASE_SOURCE,SCOPE_SOURCE,JOB_SOURCE,value['producer_entrypoint']}
    if (not isinstance(sources,dict) or not 4<=len(sources)<=128 or not required<=set(sources)
            or sources.get(BASE_SOURCE)!=BASE_SOURCE_SHA256):
        raise ValueError('Sealed phaseA helpers, independent cohort_case scope, Job and producer must be pinned')
    for relative,digest in sources.items():
        source = _relative(relative)
        if not _hex(digest) or source.stat().st_size>MAX_SOURCE_BYTES or _sha(source)!=digest:
            raise ValueError('Frozen cohort_case small source differs: '+relative)
    return value,entry,python


def validate_cohort_case_handshake(request_path):
    """Exact-PID/parent/nonce/source validation before any heavy package import."""
    if 'torch' in sys.modules or 'transformers' in sys.modules:
        raise ValueError('PhaseB handshake must precede heavy imports')
    expected = os.environ.get('ENDPOINT_COHORT_CASE_REQUEST_SHA256')
    request,entry,python = _request(request_path,expected)
    imports = _import_contract(sys.path)
    if (Path(os.environ.get('ENDPOINT_COHORT_CASE_REQUEST_PATH','')).resolve()!=Path(request_path).resolve()
            or Path(sys.argv[0]).resolve()!=entry.resolve() or sys.argv[1:]!=['--worker',str(request_path)]
            or not os.path.samefile(Path(getattr(sys,'_base_executable',sys.executable)),python)):
        raise ValueError('Exact cohort_case worker Python/entry/request differs')
    raw = sys.stdin.buffer.readline(16385)
    if not raw.endswith(b'\n') or len(raw)>16384:raise ValueError('Bounded complete cohort_case handshake line required')
    h = json.loads(raw)
    keys = {'schema_version','handshake_id','phase_id','request_sha256',
            'worker_pid','supervisor_pid','nonce','producer_source_sha256','process_commit_limit_bytes','maximum_worker_seconds',
            'maximum_model_forwards','maximum_input_backward_calls'} | set(CASE_KEYS)
    if (set(h)!=keys or h['schema_version']!=1 or h['handshake_id']!=HANDSHAKE_ID or h['phase_id']!=PHASE_ID
            or h['request_sha256']!=expected or _canonical(_declaration(h))!=_canonical(_declaration(request))
            or type(h['worker_pid']) is not int or h['worker_pid']!=os.getpid()
            or type(h['supervisor_pid']) is not int or h['supervisor_pid']!=os.getppid()
            or h['nonce']!=os.environ.get('ENDPOINT_COHORT_CASE_NONCE') or not _hex(h['nonce'])
            or h['producer_source_sha256']!=request['source_sha256'][request['producer_entrypoint']]
            or type(h['maximum_model_forwards']) is not int or h['maximum_model_forwards']!=19
            or type(h['maximum_input_backward_calls']) is not int or h['maximum_input_backward_calls']!=1
            or h['process_commit_limit_bytes']!=request['resource_policy']['maximum_process_commit_bytes']
            or h['maximum_worker_seconds']!=request['resource_policy']['maximum_worker_seconds']):
        raise ValueError('Exact cohort_case source/PID/nonce/import-before-work handshake differs')
    return dict(request=request,handshake=h,import_contract=imports,
                frozen_cohort_evidence_authenticated=False,validation_gate_authenticated=False,model_calls_authenticated=False)


def run_bounded_cohort_case(request_path, directory, *, expected_request_sha256):
    """Own one finite process; a successful subprocess is not scientific success."""
    if 'torch' in sys.modules or 'transformers' in sys.modules:
        raise ValueError('PhaseB supervisor must remain free of heavy imports')
    if os.name!='nt':raise RuntimeError('Windows exact-PID cohort_case scope required')
    from .windows_memory_job import WindowsMemoryJob,observe_owned_process_memory
    request_path = Path(request_path).absolute();request,entry,python = _request(request_path,expected_request_sha256)
    paths = [ROOT,ROOT/'src',SITE_PACKAGES]; imports = _import_contract(paths)
    directory = Path(directory)
    if not directory.resolve().is_relative_to(ROOT/'artifacts/interpretability'):
        raise ValueError('Output must remain in independent research artifacts')
    if directory.exists():raise FileExistsError('Immutable cohort_case supervision directory required')
    directory.mkdir(parents=True);p=request['resource_policy'];nonce=secrets.token_hex(32);declared=_declaration(request)
    lease=dict(schema_version=1,phase_id=PHASE_ID,supervisor_pid=os.getpid(),request_sha256=expected_request_sha256,nonce=nonce)
    LOCK_PATH.parent.mkdir(parents=True,exist_ok=True)
    try:
        with LOCK_PATH.open('xb') as stream:stream.write(_canonical(lease)+b'\n')
    except FileExistsError:
        result=dict(schema_version=1,phase_id=PHASE_ID,request_sha256=expected_request_sha256,**declared,
            status='deferred_active_scope_lock',worker_spawned=False,worker_reaped=True,actual_model_calls=0,
            frozen_cohort_evidence_authenticated=False,validation_gate_authenticated=False)
        _write(directory/'process_receipt.json',result);return result
    child=job=None;memory=[];reason=final_job=None;started=time.monotonic()
    try:
        command=[str(python),'-S','-u',str(entry),'--worker',str(request_path)]
        _write(directory/'supervisor_claim.json',dict(schema_version=1,phase_id=PHASE_ID,
            request_sha256=expected_request_sha256,scope_source_sha256=_sha(__file__),
            base_helpers_source_sha256=BASE_SOURCE_SHA256,**declared,
            producer_entrypoint=request['producer_entrypoint'],python_executable=str(python),
            python_executable_sha256=request['python_executable_sha256'],command=command,
            controlled_PYTHONPATH=[str(v) for v in paths],import_contract=imports,forced_worker_environment=WORKER_ENV,
            frozen_cohort_evidence_authenticated=False,validation_gate_authenticated=False,model_execution_authentication=False))
        snapshot=probe(directory);admission=decide(snapshot,p)
        _write(directory/'admission.json',dict(snapshot=snapshot,decision=admission,request_sha256=expected_request_sha256))
        if not admission['admitted']:
            result=dict(schema_version=1,phase_id=PHASE_ID,request_sha256=expected_request_sha256,**declared,
                status='deferred_resources',worker_spawned=False,worker_reaped=True,actual_model_calls=0,decision=admission,
                frozen_cohort_evidence_authenticated=False,validation_gate_authenticated=False)
            _write(directory/'process_receipt.json',result);return result
        age=(_now()-datetime.fromisoformat(snapshot['observed_at'])).total_seconds()
        if not 0<=age<=5:raise ValueError('Immediate fresh cohort_case resource observation required')
        env=dict(os.environ,ENDPOINT_COHORT_CASE_NONCE=nonce,
            ENDPOINT_COHORT_CASE_REQUEST_PATH=str(request_path),ENDPOINT_COHORT_CASE_REQUEST_SHA256=expected_request_sha256)
        env['PYTHONPATH']=os.pathsep.join(map(str,paths));env.update(WORKER_ENV)
        for key in ('PYTHONHOME','PYTHONINSPECT','PYTHONSTARTUP'):env.pop(key,None)
        with (directory/'stdout.log').open('xb') as stdout,(directory/'stderr.log').open('xb') as stderr:
            job=WindowsMemoryJob(admission['process_commit_limit_bytes']);job.__enter__()
            child=subprocess.Popen(command,cwd=str(ROOT),env=env,stdin=subprocess.PIPE,stdout=stdout,stderr=stderr,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            job.assign(child)
            h=dict(schema_version=1,handshake_id=HANDSHAKE_ID,phase_id=PHASE_ID,
                request_sha256=expected_request_sha256,**declared,maximum_model_forwards=19,maximum_input_backward_calls=1,
                worker_pid=child.pid,supervisor_pid=os.getpid(),nonce=nonce,
                producer_source_sha256=request['source_sha256'][request['producer_entrypoint']],
                process_commit_limit_bytes=admission['process_commit_limit_bytes'],maximum_worker_seconds=p['maximum_worker_seconds'])
            _write(directory/'OS_job_assigned_before_handshake.json',dict(handshake=h,job=job.observation()))
            child.stdin.write(_canonical(h)+b'\n');child.stdin.flush();child.stdin.close()
            while child.poll() is None:
                memory.append(observe_owned_process_memory(child));current=probe(directory)
                with (directory/'resource_observations.jsonl').open('ab') as stream:
                    stream.write(_canonical(dict(elapsed_seconds=time.monotonic()-started,resources=current,process=memory[-1]))+b'\n')
                for key,floor in (('physical_available_bytes',p['emergency_available_physical_bytes']),
                                  ('system_commit_headroom_bytes',p['emergency_system_commit_headroom_bytes'])):
                    if not base._positive(current.get(key)):reason='resource_observation_unavailable:'+key
                    elif current[key]<floor:reason='emergency_resource_floor:'+key
                if time.monotonic()-started>=p['maximum_worker_seconds']:reason='hard_deadline'
                if (directory/'stdout.log').stat().st_size>MAX_LOG_BYTES or (directory/'stderr.log').stat().st_size>MAX_LOG_BYTES:
                    reason='bounded_log_limit'
                try:_request(request_path,expected_request_sha256)
                except (OSError,ValueError) as error:reason='source_or_request_drift:'+str(error)
                if reason:final_job=job.observation();job.close();break
                time.sleep(.1)
            child.wait(timeout=5);memory.append(observe_owned_process_memory(child))
            if final_job is None:final_job=job.observation()
        _request(request_path,expected_request_sha256)
        result=dict(schema_version=1,phase_id=PHASE_ID,
            status='completed' if child.returncode==0 and reason is None else 'terminated' if reason else 'failed',
            request_sha256=expected_request_sha256,**declared,
            worker_pid=child.pid,supervisor_pid=os.getpid(),exit_code=child.returncode,
            worker_spawned=True,worker_reaped=child.poll() is not None,termination_reason=reason,
            elapsed_seconds=time.monotonic()-started,job=final_job,memory_observations=memory,
            stdout_sha256=_sha(directory/'stdout.log'),stderr_sha256=_sha(directory/'stderr.log'),
            subprocess_success_is_not_scientific_success=True,frozen_cohort_evidence_authenticated=False,validation_gate_authenticated=False,
            model_calls_authenticated_by_runner=False,no_GPU_remote_training_download_or_paid_action_by_runner=True)
        _write(directory/'process_receipt.json',result);return result
    except BaseException as error:
        if job is not None:
            try:
                if job.handle is not None:final_job=job.observation()
            except OSError:pass
            job.close()
        if child is not None and child.poll() is None:
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
        result=dict(schema_version=1,phase_id=PHASE_ID,status='supervision_failed',
            request_sha256=expected_request_sha256,**declared,error=type(error).__name__+': '+str(error),
            worker_spawned=child is not None,worker_pid=None if child is None else child.pid,
            worker_reaped=child is None or child.poll() is not None,termination_reason=reason,
            job=final_job,elapsed_seconds=time.monotonic()-started,model_calls_authenticated_by_runner=False)
        if not (directory/'process_receipt.json').exists():_write(directory/'process_receipt.json',result)
        raise
    finally:
        if job is not None:job.close()
        if LOCK_PATH.is_file() and LOCK_PATH.read_bytes()==_canonical(lease)+b'\n':LOCK_PATH.unlink()
