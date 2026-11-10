"""Finite local CPU resource admission, distinct from parent/scientific verification.

Only the supervisor launches a fixed source-pinned local Python producer. Its
exact child is killed and reaped on timeout. No shell, GPU, download or remote
service is involved. Saved readers verify historical claims without requesting
that their original worker or resource reservation is still alive.
"""
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
POLICY_PATH=ROOT/'configs/interpretability_power8_cpu_controls_v1.json'
PHASES={'case','before_generation','attribution','controls'}
ENV_NONCE='SER_INTERPRETABILITY_CPU_SUPERVISOR_NONCE'

def _canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')
def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _read(path):
    path=Path(path)
    if path.stat().st_size>131072:raise ValueError('Bounded CPU metadata required')
    return json.loads(path.read_text('utf-8'))
def _hex(value):return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)
def _write(path,value):
    with Path(path).open('xb') as stream:stream.write(_canonical(value)+b'\n')
def _utc():return datetime.now(timezone.utc)
def _time(value):
    result=datetime.fromisoformat(value)
    if result.tzinfo is None:raise ValueError('Timezone-aware finite CPU timestamps required')
    return result
def _positive(value):return type(value) is int and value>0

def probe_local_cpu_resources(output_directory):
    """Observe available RAM and output-disk bytes. Unknown values stay null."""
    memory=None;failure=None
    try:
        if os.name=='nt':
            class MemoryStatus(ctypes.Structure):
                _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in
                    ['total_phys','avail_phys','total_page','avail_page','total_virtual','avail_virtual','avail_extended']]
            value=MemoryStatus();value.length=ctypes.sizeof(value)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):raise OSError('GlobalMemoryStatusEx failed')
            memory=int(value.avail_phys)
        else:
            rows=Path('/proc/meminfo').read_text().splitlines()
            memory=next(int(r.split()[1])*1024 for r in rows if r.startswith('MemAvailable:'))
    except (OSError,ValueError,StopIteration,AttributeError) as error:failure=type(error).__name__
    try:disk=int(shutil.disk_usage(output_directory).free)
    except OSError as error:disk=None;failure=failure or type(error).__name__
    return dict(observed_at=_utc().isoformat(),available_memory_bytes=memory,free_output_disk_bytes=disk,
        measurement_error=failure,unknown_is_not_zero=True)

def _resource_gate(probe,policy):
    for field,threshold in [('available_memory_bytes','minimum_available_memory_bytes'),('free_output_disk_bytes','minimum_free_output_disk_bytes')]:
        if not _positive(probe.get(field)) or probe[field]<policy[threshold]:
            raise ValueError('CPU admission deferred: unknown or insufficient '+field)
    age=(_utc()-_time(probe['observed_at'])).total_seconds()
    if not 0<=age<=10:raise ValueError('Fresh local CPU resource observation required')

def _identity(binding,fold,partition,sample_id):
    if (fold!=0 or type(fold) is not int or partition not in {'train','val'} or not isinstance(sample_id,str)
            or not sample_id or binding.get('synthetic') is not False or binding.get('fold')!=fold
            or not all(_hex(binding.get(k)) for k in ['checkpoint_sha256','manifest_sha256','split_sha256'])
            or not isinstance(binding.get('run_id'),str) or not binding['run_id']):
        raise ValueError('CPU admission requires one explicit non-synthetic fold0 train/val parent identity')
    return dict(parent_binding_sha256=hashlib.sha256(_canonical(binding)).hexdigest(),run_id=binding['run_id'],
        checkpoint_sha256=binding['checkpoint_sha256'],manifest_sha256=binding['manifest_sha256'],split_sha256=binding['split_sha256'],
        fold=fold,partition=partition,sample_id=sample_id)

def verify_power8_cpu_admission(path,*,expected_sha256,phase='controls',binding,fold,partition,sample_id,execution=True):
    """Check a saved contract; live execution additionally checks this supervised process and fresh resources."""
    # Scope is checked before reading the supplied claim or probing the machine.
    expected=_identity(binding,fold,partition,sample_id)
    if phase not in PHASES or type(execution) is not bool:raise ValueError('Explicit CPU phase and verification mode required')
    if not _hex(expected_sha256) or _sha(path)!=expected_sha256:raise ValueError('Externally pinned CPU admission differs')
    claim=_read(path);policy=_read(POLICY_PATH)
    if (claim.get('schema_version')!=1 or claim.get('policy_sha256')!=_sha(POLICY_PATH)
            or claim.get('policy')!=policy or claim.get('identity')!=expected
            or claim.get('device')!='cpu' or claim.get('precision')!='fp32' or claim.get('torch_threads')!=1
            or claim.get('maximum_controls_forwards')!=5 or claim.get('max_controls_seconds')!=120
            or type(claim.get('hard_worker_seconds')) is not int or not 1<=claim['hard_worker_seconds']<=policy['maximum_worker_seconds']
            or not _positive(claim.get('supervisor_pid')) or not _positive(claim.get('worker_pid'))
            or claim['worker_pid']==claim['supervisor_pid'] or not _hex(claim.get('nonce'))
            or not _hex(claim.get('producer_sha256')) or not _hex(claim.get('request_sha256'))
            or claim.get('offline') is not True or claim.get('paid_or_remote_execution_admitted') is not False
            or claim.get('parent_authenticated') is not False or claim.get('research_protocol_execution_admitted') is not False):
        raise ValueError('Saved finite CPU contract differs from its fixed policy or parent identity')
    start,end=_time(claim['created_at']),_time(claim['deadline_at'])
    if abs((end-start).total_seconds()-claim['hard_worker_seconds'])>1e-5:raise ValueError('Finite CPU deadline duration differs')
    probe=claim.get('initial_resource_probe',{})
    if not all(_positive(probe.get(k)) and probe[k]>=policy[p] for k,p in
        [('available_memory_bytes','minimum_available_memory_bytes'),('free_output_disk_bytes','minimum_free_output_disk_bytes')]):
        raise ValueError('Saved CPU admission never observed sufficient resources')
    if not 0<=(start-_time(probe['observed_at'])).total_seconds()<=10:
        raise ValueError('Saved initial CPU resource observation was not fresh')
    result=dict(claim,admission_sha256=expected_sha256)
    if execution:
        if (os.getpid()!=claim['worker_pid'] or os.getppid()!=claim['supervisor_pid']
                or os.environ.get(ENV_NONCE)!=claim['nonce'] or not start<=_utc()<end):
            raise ValueError('Execution requires its live source-pinned supervised worker and finite deadline')
        current=probe_local_cpu_resources(Path(path).parent);_resource_gate(current,policy)
        observed=_utc()
        result['execution_resource_probe']=current
        result['remaining_hard_worker_seconds']=(end-observed).total_seconds()
        result['execution_probe']=dict(schema_version=1,admission_sha256=expected_sha256,phase=phase,identity=expected,
            observed_at=observed.isoformat(),resource_probe=current,device='cpu',precision='fp32',torch_threads=1,
            worker_pid=os.getpid(),supervisor_pid=os.getppid(),max_controls_seconds=120,maximum_controls_forwards=5,
            remaining_hard_worker_seconds=result['remaining_hard_worker_seconds'],parent_authenticated=False)
    result['verification_scope']='live_local_resource_contract_not_parent_authentication' if execution else 'historical_resource_contract_not_current_machine_or_parent_authentication'
    return result

def verify_power8_cpu_execution_probe(probe,admission):
    """Historical structural/time/resource consistency only; no current PID or RAM checks."""
    policy=admission['policy'];observed=_time(probe['observed_at'])
    if (probe.get('schema_version')!=1 or probe.get('admission_sha256')!=admission['admission_sha256']
            or probe.get('phase') not in PHASES or probe.get('identity')!=admission['identity']
            or probe.get('device')!='cpu' or probe.get('precision')!='fp32' or probe.get('torch_threads')!=1
            or probe.get('worker_pid')!=admission['worker_pid'] or probe.get('supervisor_pid')!=admission['supervisor_pid']
            or probe.get('max_controls_seconds')!=120 or probe.get('maximum_controls_forwards')!=5
            or probe.get('parent_authenticated') is not False
            or not _time(admission['created_at'])<=observed<_time(admission['deadline_at'])):
        raise ValueError('Saved CPU execution probe differs from its historical admission')
    resource=probe.get('resource_probe',{})
    if not all(_positive(resource.get(k)) and resource[k]>=policy[p] for k,p in
        [('available_memory_bytes','minimum_available_memory_bytes'),('free_output_disk_bytes','minimum_free_output_disk_bytes')]):
        raise ValueError('Saved CPU execution probe had unknown or insufficient resources')
    if not 0<=(observed-_time(resource['observed_at'])).total_seconds()<=10:
        raise ValueError('Saved CPU execution resource observation was not fresh')
    remaining=probe.get('remaining_hard_worker_seconds')
    if (type(remaining) not in (float,int) or not math.isfinite(remaining) or remaining<=0
            or abs(remaining-(_time(admission['deadline_at'])-observed).total_seconds())>1e-5):
        raise ValueError('Saved CPU remaining deadline differs')
    return dict(status='historical_cpu_probe_consistent',parent_authenticated=False,current_execution_admitted=False)

def receive_power8_cpu_handshake():
    """First action in a producer's dedicated worker branch; never infer a grant from a file alone."""
    line=sys.stdin.buffer.readline(4097)
    if len(line)>4096:raise ValueError('Bounded supervisor handshake required')
    value=json.loads(line)
    if set(value)!={'admission_path','admission_sha256'} or not _hex(value['admission_sha256']):raise ValueError('CPU handshake differs')
    if _sha(value['admission_path'])!=value['admission_sha256']:raise ValueError('CPU handshake source bytes differ')
    return value

def run_power8_cpu_producer(producer_path,request_path,directory,*,expected_producer_sha256,expected_request_sha256):
    """Run one immutable research producer with a hard, finite child-process deadline.

    The producer implements --power8-cpu-worker, receives the bounded stdin
    handshake, and passes the grant to the registered APIs. Source pinning is
    integrity, not arbitrary-code sandboxing; use reviewed project producers.
    """
    producer,request,directory=Path(producer_path).resolve(),Path(request_path).resolve(),Path(directory).resolve()
    allowed=[ROOT/'analysis/interpretability',ROOT/'artifacts/interpretability']
    if (producer.suffix!='.py' or not any(producer.is_relative_to(p) for p in allowed)
            or not any(directory.is_relative_to(p) for p in allowed) or producer.is_symlink() or directory.exists()
            or not _hex(expected_producer_sha256) or _sha(producer)!=expected_producer_sha256
            or not _hex(expected_request_sha256) or _sha(request)!=expected_request_sha256):
        raise ValueError('One new local research directory and explicitly pinned producer/request required')
    plan=_read(request);policy=_read(POLICY_PATH)
    identity=_identity(plan['binding'],plan['fold'],plan['partition'],plan['sample_id'])
    seconds=plan.get('hard_worker_seconds')
    if (plan.get('schema_version')!=1 or type(seconds) is not int or not 1<=seconds<=policy['maximum_worker_seconds']):
        raise ValueError('Explicit bounded local CPU worker plan required')
    directory.mkdir(parents=True)
    initial=probe_local_cpu_resources(directory)
    try:_resource_gate(initial,policy)
    except ValueError as error:
        _write(directory/'deferred.json',dict(status='deferred',reason=str(error),resource_probe=initial,model_execution_performed=False))
        raise
    nonce=secrets.token_hex(32);started=_utc();mono=time.monotonic()
    env=dict(os.environ,**{ENV_NONCE:nonce},CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1',PYTHONNOUSERSITE='1',
        PYTHONPATH=os.pathsep.join(dict.fromkeys([str(ROOT)]+[p for p in sys.path if p])))
    # Windows venv python.exe can be a redirector that spawns the real Python.
    # Launch the actual interpreter directly, retaining this process's explicit
    # import paths, so Popen.pid is the inference process we kill and reap.
    interpreter=str(Path(getattr(sys,'_base_executable',sys.executable)).resolve())
    # Direct file handles preserve partial stdout/stderr after a native timeout.
    with (directory/'stdout.log').open('xb') as out,(directory/'stderr.log').open('xb') as err:
        child=subprocess.Popen([interpreter,'-S',str(producer),'--power8-cpu-worker','--request',str(request)],
            cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=out,stderr=err,shell=False)
        from datetime import timedelta
        claim=dict(schema_version=1,identity=identity,policy=policy,policy_sha256=_sha(POLICY_PATH),
            device='cpu',precision='fp32',torch_threads=1,maximum_controls_forwards=5,max_controls_seconds=120,
            hard_worker_seconds=seconds,created_at=started.isoformat(),deadline_at=(started+timedelta(seconds=seconds)).isoformat(),
            supervisor_pid=os.getpid(),worker_pid=child.pid,nonce=nonce,producer_sha256=expected_producer_sha256,
            request_sha256=expected_request_sha256,initial_resource_probe=initial,offline=True,
            paid_or_remote_execution_admitted=False,parent_authenticated=False,research_protocol_execution_admitted=False)
        admission=directory/'cpu_admission.json';timed_out=False
        try:
            _write(admission,claim)
            handshake=_canonical(dict(admission_path=str(admission),admission_sha256=_sha(admission)))+b'\n'
            child.communicate(input=handshake,timeout=max(.001,seconds-(time.monotonic()-mono)))
        except subprocess.TimeoutExpired:
            timed_out=True;child.kill();child.communicate()
        except BaseException:
            if child.poll() is None:child.kill()
            child.communicate();raise
    receipt=dict(schema_version=1,status='timeout_killed' if timed_out else ('completed' if child.returncode==0 else 'failed'),
        child_pid=child.pid,exit_code=child.returncode,worker_reaped=child.poll() is not None,timeout=timed_out,
        hard_worker_seconds=seconds,elapsed_seconds=time.monotonic()-mono,producer_sha256=_sha(producer),request_sha256=_sha(request),
        interpreter=interpreter,direct_interpreter_without_venv_redirector=True,
        admission_sha256=_sha(admission),stdout_sha256=_sha(directory/'stdout.log'),stderr_sha256=_sha(directory/'stderr.log'),
        no_same_directory_retry=True,source_unchanged=_sha(producer)==expected_producer_sha256 and _sha(request)==expected_request_sha256,
        remote_or_paid_actions=False,parent_or_scientific_success_not_inferred_from_exit=True)
    _write(directory/'process_receipt.json',receipt)
    return receipt
