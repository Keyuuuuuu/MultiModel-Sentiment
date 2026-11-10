"""Independent finite native-video worker; no training or model imports.

The shared lease is acquired before the fresh admission. A new process waits
on an exact PID/nonce/request handshake; the 512MiB Windows Job is assigned
before GO and before decoder import. The cap measures commit, not physical RAM.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import secrets
import subprocess
import sys
import threading
import time

from .endpoint_cohort_cpu_scope import LOCK_PATH, WORKER_ENV, probe
from .f002_roi_native_admission import decide
from .windows_memory_job import WindowsMemoryJob, observe_owned_process_memory

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / 'artifacts/interpretability'
WORKER = ROOT / 'analysis/interpretability/f002_native3_worker.py'
CONFIG = ROOT / 'configs/interpretability_f002_native3_v1.json'
AVI = ROOT / 'control_web/.local/iemocap_crop_capacity_probe_20261104R1/source_cache/Ses03F_impro01.avi'
DECODER_ENV = ROOT / 'control_web/.local/iemocap_avi_probe_venv_20261104R1'
SCOPE = 'F002_NATIVE3_CPU_V1'
SOURCE_SHA = '759fd0a92008813403e86fcb8f70ac1e536be7ad9f73a69ec06551f762245b63'
YUV = {548: '44c3c72dc86d3e7b132e7cff19e6d5a10870934875d5a3a9ad81c3dc431fa8a2',
       574: None, 600: '0a17ce0d6cc6a532ba0de85c8fefaefbbf21b971dd6fcfeca4ed8ea3cbd3213d'}

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_new(path, value):
    with Path(path).open('xb') as f:
        f.write(canonical(value) + b'\n')

def regular(path, *, inside=None):
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise ValueError('Regular unlinked file required: ' + str(path))
    anchor = ROOT if inside is None else Path(inside)
    if not path.resolve().is_relative_to(anchor.resolve()):
        raise ValueError('File outside authorized root')
    if any(p.is_symlink() for p in path.parents if p == ROOT or ROOT in p.parents):
        raise ValueError('Linked parent refused')
    return path

def validate_policy(policy):
    fixed = dict(schema_version=1, scope_id=SCOPE, sample_id='Ses03F_impro01_F002', target_display_ordinals=[548,574,600],
        native_width_height=[720,480], maximum_worker_seconds=10,
        maximum_process_commit_bytes=536870912, maximum_active_processes=1,
        kill_on_job_close=True, minimum_available_physical_bytes=1610612736,
        minimum_system_commit_headroom_bytes=1073741824,
        emergency_available_physical_bytes=536870912,
        emergency_system_commit_headroom_bytes=536870912,
        minimum_output_disk_free_bytes=67108864, maximum_total_output_bytes=5242880,
        maximum_log_bytes_each=65536, decoder_threads=1, av_version='19.0.2',
        hardware_acceleration=None, audio_decode=False, model_or_GPU_calls=0, source_rehash=False,
        source_authentication_scope='prior_full_SHA_plus_current_size_mtime_and_native548_600_YUV_equality_574_new_pixels_only',
        claims=dict(ROI_identity_verified=False,physical_lipsync_verified=False,
            global_AV_alignment_verified=False,trained_visual_parent_bound=False,
            new_native_output_is_trained_visual_analysis=False))
    if not isinstance(policy, dict):
        raise ValueError('Explicit native3 policy required')
    for key, expected in fixed.items():
        if type(policy.get(key)) is not type(expected) or canonical(policy[key]) != canonical(expected):
            raise ValueError('Frozen native3 policy differs: ' + key)
    if set(policy) != set(fixed):
        raise ValueError('Frozen native3 policy fields differ')
    return policy

def validate_ready(value, *, pid, request, request_sha256, nonce, event='ready'):
    expected = dict(event=event, pid=pid, supervisor_pid=request['supervisor_pid'],
                    nonce=nonce, request_sha256=request_sha256, worker_sha256=request['worker_sha256'])
    if not isinstance(value, dict) or canonical(value) != canonical(expected) or type(value.get('pid')) is not int:
        raise ValueError('Exact native3 PID/request/source/nonce handshake differs')
    return expected

def prepare(directory):
    directory = Path(directory).absolute()
    if not directory.resolve().is_relative_to(ARTIFACTS.resolve()) or directory.exists():
        raise ValueError('New independent artifact directory required')
    directory.mkdir(parents=True)
    policy = validate_policy(json.loads(regular(CONFIG).read_bytes()))
    source_stat = regular(AVI).stat()
    if source_stat.st_size != 15035094:
        raise ValueError('Prior source AVI size differs')
    # Windows venv executables can be redirectors. Launch the supervisor's
    # exact current base executable directly; only the decoder site is added.
    python = Path(getattr(sys, '_base_executable', sys.executable))
    if not python.is_file() or python.is_symlink():
        raise ValueError('Exact current base interpreter file required')
    regular(WORKER)
    dependencies = [WORKER, Path(__file__).resolve(), CONFIG,
                    ROOT / 'analysis/interpretability/endpoint_cohort_cpu_scope.py',
                    ROOT / 'analysis/interpretability/windows_memory_job.py',
                    ROOT / 'analysis/interpretability/f002_roi_native_admission.py']
    request = dict(schema_version=1, scope_id=SCOPE, supervisor_pid=os.getpid(),
        worker_entrypoint=str(WORKER), worker_sha256=digest(WORKER),
        python_executable=str(python), python_executable_sha256=digest(python),
        decoder_environment_site=str(DECODER_ENV / 'Lib/site-packages'),
        supervisor_base_python_executable=str(Path(getattr(sys, '_base_executable', sys.executable))),
        supervisor_base_python_sha256=digest(Path(getattr(sys, '_base_executable', sys.executable))),
        source=dict(path=str(AVI), size_bytes=source_stat.st_size,
            mtime_ns=source_stat.st_mtime_ns, prior_verified_sha256=SOURCE_SHA),
        targets=[dict(display_ordinal=n, width=720, height=480, pixel_format='yuv420p', source_YUV_sha256=YUV[n])
                 for n in [548,574,600]],
        output_directory=str(directory / 'native_frames'),
        resource_policy=policy, source_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in dependencies},
        config_sha256=digest(CONFIG), maximum_total_output_bytes=5242880,
        maximum_process_commit_bytes=536870912, maximum_worker_seconds=10,
        maximum_active_processes=1, decoder_threads=1, av_version='19.0.2')
    request_path = directory / 'request.json'
    write_new(request_path, request)
    return request_path, request, digest(request_path)

def check_request(path, expected_sha):
    regular(path, inside=ARTIFACTS)
    if Path(path).stat().st_size > 65536 or digest(path) != expected_sha:
        raise ValueError('Pinned small request differs')
    value = json.loads(Path(path).read_bytes())
    if type(value.get('schema_version')) is not int or value['schema_version'] != 1:
        raise ValueError('Native3 request schema differs')
    validate_policy(value['resource_policy'])
    if (value['scope_id'] != SCOPE or type(value.get('supervisor_pid')) is not int
            or value['supervisor_pid'] != os.getpid()):
        raise ValueError('Current native3 supervisor differs')
    if Path(value['worker_entrypoint']) != WORKER or value['worker_sha256'] != digest(regular(WORKER)):
        raise ValueError('Exact native3 producer differs')
    base = Path(getattr(sys, '_base_executable', sys.executable))
    python = Path(value['python_executable'])
    if (not python.is_file() or python.is_symlink() or not os.path.samefile(python,base)
            or digest(python) != value['python_executable_sha256']):
        raise ValueError('Exact current base interpreter differs')
    if str(base) != value['supervisor_base_python_executable'] or digest(base) != value['supervisor_base_python_sha256']:
        raise ValueError('Supervisor interpreter bytes differ')
    if value.get('decoder_environment_site') != str(DECODER_ENV / 'Lib/site-packages'):
        raise ValueError('Fixed decoder import site differs')
    required = {p.relative_to(ROOT).as_posix() for p in [WORKER,Path(__file__).resolve(),CONFIG,
        ROOT/'analysis/interpretability/endpoint_cohort_cpu_scope.py',
        ROOT/'analysis/interpretability/windows_memory_job.py',
        ROOT/'analysis/interpretability/f002_roi_native_admission.py']}
    if set(value['source_sha256']) != required:
        raise ValueError('Exact native3 dependency set required')
    for relative, expected in value['source_sha256'].items():
        source = regular(ROOT / relative)
        if source.stat().st_size > 1048576 or digest(source) != expected:
            raise ValueError('Frozen native3 dependency differs: ' + relative)
    if digest(CONFIG) != value['config_sha256'] or json.loads(CONFIG.read_bytes()) != value['resource_policy']:
        raise ValueError('Native3 config/policy identity differs')
    for key in ['maximum_total_output_bytes','maximum_process_commit_bytes','maximum_worker_seconds',
                'maximum_active_processes','decoder_threads','av_version']:
        if type(value.get(key)) is not type(value['resource_policy'][key]) or value[key] != value['resource_policy'][key]:
            raise ValueError('Native3 top-level resource differs: ' + key)
    targets=[dict(display_ordinal=n,width=720,height=480,pixel_format='yuv420p',source_YUV_sha256=YUV[n])
             for n in [548,574,600]]
    if canonical(value['targets']) != canonical(targets):
        raise ValueError('Frozen native3 targets or YUV pins differ')
    source = value['source']
    stat = regular(source['path']).stat()
    if Path(source['path']) != AVI or source['prior_verified_sha256'] != SOURCE_SHA:
        raise ValueError('Original source identity differs')
    if stat.st_size != source['size_bytes'] or stat.st_mtime_ns != source['mtime_ns']:
        raise ValueError('Source size/mtime drift')
    if type(source['size_bytes']) is not int or source['size_bytes'] != 15035094:
        raise ValueError('Source registered size differs')
    output = Path(value['output_directory'])
    if output != Path(path).parent / 'native_frames':
        raise ValueError('Native output directory differs')
    return value

def _pump(child, log_path, first, errors):
    total = 0
    try:
        with log_path.open('xb') as log:
            while True:
                line = child.stdout.readline(16385)
                if not line:
                    break
                total += len(line)
                if len(line) > 16384 or not line.endswith(b'\n') or total > 65536:
                    errors.append('stdout_bounded_line_or_total_exceeded')
                    break
                log.write(line); log.flush()
                if first.empty():
                    first.put(json.loads(line))
    except BaseException as e:
        errors.append(type(e).__name__ + ':' + str(e))

def reap_owned(child, job, reader=None):
    """Observation/Job failures must never skip exact-handle child cleanup."""
    failures = []; final_job = None
    if job is not None:
        if job.handle is not None:
            try:
                final_job = job.observation()
            except BaseException as error:
                failures.append('job_observation:' + type(error).__name__)
        try:
            job.close()
        except BaseException as error:
            failures.append('job_close:' + type(error).__name__)
    if child is not None and child.poll() is None:
        # This exact Popen handle also covers a child whose Job assignment failed.
        try:
            child.kill()
        except BaseException as error:
            failures.append('exact_child_kill:' + type(error).__name__)
        try:
            child.wait(timeout=2)
        except BaseException as error:
            failures.append('exact_child_wait:' + type(error).__name__)
    if reader is not None:
        reader.join(timeout=1)
        if reader.is_alive():
            failures.append('stdout_reader_not_reaped')
    return final_job, failures

def run(directory):
    if os.name != 'nt' or any(name in sys.modules for name in ['torch','transformers','av']):
        raise RuntimeError('Windows stdlib-only supervisor required')
    request_path, request, request_sha = prepare(directory)
    directory = request_path.parent
    nonce = secrets.token_hex(32)
    claim_bytes = canonical(dict(scope_id=SCOPE, supervisor_pid=os.getpid(), nonce=nonce, request_sha256=request_sha)) + b'\n'
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with LOCK_PATH.open('xb') as lock:
            lock.write(claim_bytes)
    except FileExistsError:
        result = dict(status='deferred_shared_CPU_lease', worker_spawned=False, worker_reaped=True, actual_model_calls=0)
        write_new(directory / 'process_receipt.json', result)
        return result
    child = None; job = None; reader = None; reason = None; job_status = None; start = None
    ready = None; errors = []; observations = []; first = queue.Queue()
    try:
        check_request(request_path, request_sha)
        snapshot = probe(directory)
        decision = decide(snapshot)
        if type(snapshot.get('free_output_disk_bytes')) is not int or snapshot['free_output_disk_bytes'] < 67108864:
            decision['admitted_by_numerical_preflight'] = False
            decision['reasons'].append('output_disk_below_required_or_unknown')
        write_new(directory / 'admission.json', dict(snapshot=snapshot, decision=decision, request_sha256=request_sha))
        if not decision['admitted_by_numerical_preflight']:
            result = dict(status='deferred_resources', worker_spawned=False, worker_reaped=True,
                          actual_native_frames_decoded=0, actual_model_calls=0, decision=decision)
            write_new(directory / 'process_receipt.json', result)
            return result
        if not 0 <= (datetime.now(timezone.utc)-datetime.fromisoformat(snapshot['observed_at'])).total_seconds() <= 5:
            raise ValueError('Fresh resource observation required')
        env = dict(os.environ)
        env.update(WORKER_ENV)
        env['F002_NATIVE3_NONCE'] = nonce
        env['PYTHONPATH'] = os.pathsep.join([str(ROOT), str(DECODER_ENV / 'Lib/site-packages')])
        for name in ['PYTHONHOME','PYTHONSTARTUP','PYTHONINSPECT']:
            env.pop(name, None)
        command = [request['python_executable'], '-S', '-u', str(WORKER), '--request', str(request_path),
                   '--request-sha256', request_sha, '--nonce', nonce]
        write_new(directory / 'supervisor_claim.json', dict(request_sha256=request_sha, supervisor_pid=os.getpid(),
            nonce=nonce, command=command, heavy_imports=False, environment=WORKER_ENV))
        with (directory / 'stderr.log').open('xb') as stderr:
            job = WindowsMemoryJob(536870912); job.__enter__()
            start = time.monotonic()
            child = subprocess.Popen(command, cwd=str(ROOT), env=env, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=stderr, creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            job.assign(child)
            write_new(directory / 'job_assigned.json', job.observation())
            reader = threading.Thread(target=_pump, args=(child,directory/'stdout.log',first,errors), daemon=True)
            reader.start()
            while child.poll() is None:
                elapsed = time.monotonic()-start
                if elapsed >= 10:
                    reason = 'hard_10_second_deadline'
                if errors:
                    reason = 'worker_stdout_contract:' + errors[0]
                current = probe(directory)
                for key in ['physical_available_bytes','system_commit_headroom_bytes']:
                    if type(current.get(key)) is not int or current[key] < 536870912:
                        reason = 'emergency_or_unknown_resource:' + key
                observations.append(dict(elapsed_seconds=elapsed, resources=current, process=observe_owned_process_memory(child)))
                if (directory/'stderr.log').stat().st_size > 65536:
                    reason = 'stderr_quota'
                frames_dir = Path(request['output_directory'])
                if frames_dir.exists():
                    outputs = list(frames_dir.iterdir())
                    if len(outputs) > 4 or any(not p.is_file() or p.is_symlink() for p in outputs):
                        reason = 'unexpected_native_output'
                    elif sum(p.stat().st_size for p in outputs) > 5242880:
                        reason = 'native_total_output_quota'
                    elif sum(p.stat().st_size for p in outputs if p.suffix != '.png') > 131072:
                        reason = 'native_metadata_quota'
                check_request(request_path, request_sha)
                if reason:
                    job_status = job.observation(); job.close()
                    break
                if ready is None:
                    try:
                        candidate = first.get_nowait()
                    except queue.Empty:
                        candidate = None
                    if candidate is not None:
                        ready = validate_ready(candidate,pid=child.pid,request=request,request_sha256=request_sha,nonce=nonce)
                        write_new(directory/'verified_ready_before_go.json',dict(ready=ready,job=job.observation()))
                        go = dict(ready, event='go')
                        child.stdin.write(canonical(go)+b'\n'); child.stdin.flush(); child.stdin.close()
                time.sleep(min(.05, max(0,10-(time.monotonic()-start))))
            child.wait(timeout=2)
            reader.join(timeout=1)
            if reader.is_alive():
                raise RuntimeError('stdout reader did not reap')
            if errors and reason is None:
                reason = 'worker_stdout_contract:' + errors[0]
            if job_status is None:
                job_status = job.observation()
        check_request(request_path, request_sha)
        result = dict(schema_version=1, scope_id=SCOPE, request_sha256=request_sha,
            status='completed_process_only' if child.returncode==0 and reason is None and ready is not None else 'failed',
            worker_pid=child.pid, worker_spawned=True, worker_reaped=child.poll() is not None,
            exit_code=child.returncode, termination_reason=reason, elapsed_seconds=time.monotonic()-start,
            job=job_status, ready_verified=ready is not None, actual_model_calls=0,
            subprocess_success_is_not_ROI_identity_or_AV_or_visual_parent_verification=True,
            source_fresh_full_SHA_performed=False,
            stdout_sha256=digest(directory/'stdout.log'), stderr_sha256=digest(directory/'stderr.log'))
        write_new(directory/'resource_observations.json', observations)
        write_new(directory/'process_receipt.json', result)
        return result
    except BaseException as error:
        # Closing the Job kills assigned children; an unassigned exact child is
        # also killed/reaped below when assignment itself failed.
        cleanup_job, cleanup_failures = reap_owned(child, job, reader)
        if cleanup_job is not None:
            job_status = cleanup_job
        write_new(directory/'process_receipt.json',dict(schema_version=1,status='supervision_failed',
            request_sha256=request_sha,error=type(error).__name__+':'+str(error),job=job_status,
            worker_spawned=child is not None,worker_reaped=child is None or child.poll() is not None,
            cleanup_failures=cleanup_failures,actual_model_calls=0))
        raise
    finally:
        if job is not None and job.handle is not None:
            reap_owned(child, job, reader)
        reaped = child is None or child.poll() is not None
        if reaped and LOCK_PATH.is_file() and LOCK_PATH.read_bytes()==claim_bytes:
            LOCK_PATH.unlink()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(run(args.output),ensure_ascii=False))

if __name__=='__main__':
    main()
