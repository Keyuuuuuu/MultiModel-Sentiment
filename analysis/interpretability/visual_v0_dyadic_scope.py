"""Independent finite Windows Job broker with a two-stage loaded-parent gate.

The probe action starts no tensor runtime. Candidate execution is separately
file-bound and capped; admission is a bounded attempt, not a capacity estimate
or scientific qualification. This module never imports a tensor runtime.
"""
from datetime import datetime
import hashlib
import importlib.machinery
import json
import os
from pathlib import Path, PurePosixPath
import secrets
import subprocess
import sys
import time

from . import endpoint_cohort_cpu_scope as base
from . import visual_v0_dyadic_scope_contract as contract
from .visual_v0_pipeline_contract import load_visual_v0_pipeline_plan
from .visual_v0_dyadic_directional import load_dyadic_directional_plan
from .visual_v0_parent_contract import validate_visual_v0_parent_spec

ROOT = base.ROOT
SCOPE_SOURCE = 'analysis/interpretability/visual_v0_dyadic_scope.py'
WORKER_SOURCE = 'analysis/interpretability/visual_v0_dyadic_worker.py'
POLICY_SOURCE = 'configs/interpretability_dyadic_diagnostics_scope_v1.json'
BASE_SOURCE = 'analysis/interpretability/endpoint_cohort_cpu_scope.py'
JOB_SOURCE = 'analysis/interpretability/windows_memory_job.py'
BASE_PIN = '52c1c2a7b8a9852c9ce6570a4e939026852d265f142526e62d14072d423b0bc9'
JOB_PIN = '7cc5f042558541a08b7312ada6f068831e0b32681c9a963105cc3f29dd9dd815'
LOCK_PATH = base.LOCK_PATH
DISPATCH_ROOT = ROOT / 'artifacts/interpretability/VISUAL_V0_DYADIC_DIAGNOSTICS_20261107R1/dispatch_claims'
SITE_PACKAGES = base.SITE_PACKAGES
WORKER_ENV = dict(base.WORKER_ENV)
ENV_PREFIX = 'VISUAL_V0_DYADIC_SCOPE'
INSTALLED_SOURCES = {
    '.venv/Lib/site-packages/torch/__init__.py', '.venv/Lib/site-packages/torch/serialization.py',
    '.venv/Lib/site-packages/torch/nn/modules/module.py', '.venv/Lib/site-packages/numpy/__init__.py',
    '.venv/Lib/site-packages/transformers/__init__.py', '.venv/Lib/site-packages/transformers/activations.py',
    '.venv/Lib/site-packages/transformers/models/clip/configuration_clip.py',
    '.venv/Lib/site-packages/transformers/models/clip/modeling_clip.py',
    '.venv/Lib/site-packages/transformers/modeling_utils.py',
    '.venv/Lib/site-packages/transformers/configuration_utils.py',
}
MAX_OBSERVATIONS = 2500
MAX_OVERHEAD_BYTES = 8 * 1024**2
_canonical, _write, _now = base._canonical, base._write, base._now


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()
probe = base.probe


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _linked(path):
    return path.is_symlink() or bool(getattr(path, 'is_junction', lambda: False)())


def _safe(path):
    path = Path(path).absolute()
    _require(path.resolve().is_relative_to(ROOT.resolve()) and not _linked(path)
             and not any(_linked(p) for p in path.parents), 'Unlinked workspace path required')
    return path


def _heavy_guard():
    _require(not any(n == p or n.startswith(p + '.') for n in sys.modules
                     for p in ('torch', 'numpy', 'transformers', 'avemotion.models')), 'Broker/bootstrap must precede heavy imports')


def _json(raw):
    def pairs(items):
        value = {}
        for key, item in items:
            _require(key not in value, 'Duplicate JSON keys refused')
            value[key] = item
        return value
    value = json.loads(raw, object_pairs_hook=pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite JSON refused')))
    _canonical(value)
    return value


def _source(name):
    _require(type(name) is str and '\\' not in name and ':' not in name, 'Relative POSIX source path required')
    rel = PurePosixPath(name)
    _require(not rel.is_absolute() and '..' not in rel.parts, 'Unsafe source path')
    allowed = (name.startswith(('analysis/interpretability/', 'src/avemotion/', 'tests/')) and rel.suffix == '.py')
    allowed |= name.startswith('configs/interpretability_') and rel.suffix == '.json'
    _require(allowed or name in INSTALLED_SOURCES, 'Explicit project/critical-installed source whitelist required')
    path = _safe(ROOT / name)
    _require(path.is_file() and path.stat().st_size <= 1024**2, 'Finite regular source required')
    return path


def _case_path(relative):
    _require(type(relative) is str and relative.startswith('artifacts/interpretability/')
             and '\\' not in relative and ':' not in relative and '..' not in PurePosixPath(relative).parts,
             'Independent relative case path required')
    return _safe(ROOT / relative)


def _request(path, expected):
    path = _safe(path)
    _require(path.is_file() and 0 < path.stat().st_size <= 256 * 1024 and base._hex(expected), 'Externally pinned bounded request required')
    raw = path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == expected, 'Raw request pin differs')
    value = _json(raw)
    pipeline = value.get('pipeline')
    plan = None
    if pipeline is not None:
        rel = pipeline.get('plan_path') if type(pipeline) is dict else None
        plan_path = _case_path(rel)
        _require(plan_path.is_file() and plan_path.stat().st_size == pipeline.get('plan_bytes'), 'Pinned plan file size differs')
        plan = load_dyadic_directional_plan(plan_path, expected_sha256=pipeline['plan_sha256'])
    value = contract.validate_loaded_scope_request(value, pipeline_plan=plan)
    _require(raw == _canonical(value) + b'\n', 'Frozen request requires canonical JSON plus LF')
    _case_path(value['case_directory'])
    sources = value['source_sha256']
    required = set(contract.REQUIRED_SOURCES) | INSTALLED_SOURCES | {POLICY_SOURCE}
    _require(required <= set(sources) and len(sources) <= 64
             and sources[BASE_SOURCE] == BASE_PIN and sources[JOB_SOURCE] == JOB_PIN, 'Complete frozen scope/source graph required')
    total = 0
    for name, pin in sources.items():
        member = _source(name)
        total += member.stat().st_size
        _require(_sha(member) == pin, 'Frozen source changed: ' + name)
    _require(total <= 8 * 1024**2, 'Source inventory exceeds8MiB')
    policy_config = _json(_source(POLICY_SOURCE).read_bytes())
    _require(_canonical(policy_config) == _canonical(dict(schema_version=1, diagnostic_policy=contract.build_loaded_scope_resource_policy('execute_dyadic_diagnostics'),
        scope_rule='fresh_loaded_12F0B_dyadic_diagnostics_unresolved_not_numeric_admission')),
        'Independent loaded-pixel resource configuration differs')
    python = Path(value['python_executable'])
    current = Path(getattr(sys, '_base_executable', sys.executable))
    _require(python.is_file() and not _linked(python) and os.path.samefile(python, current)
             and _sha(python) == value['python_executable_sha256'], 'Current base-Python FILE identity required')
    return value, plan, _source(WORKER_SOURCE), python


def candidate_file_readiness(request, plan):
    """Cheap original-locator readiness only, no weight hash or tensor work."""
    if plan is None:
        return None
    pipeline = request['pipeline']
    bundle = Path(pipeline['bundle_root']).absolute()
    roots = {key: Path(path).absolute() for key, path in pipeline['roots'].items()}
    for path in [bundle, *roots.values()]:
        _require(path.is_dir() and not _linked(path) and not any(_linked(p) for p in path.parents), 'Original candidate roots are missing or linked')
    preflight_fixed = plan['file_preflight_plan']
    evidence_path = _safe(bundle/preflight_fixed['path'])
    _require(evidence_path.resolve().is_relative_to(bundle.resolve()) and evidence_path.is_file()
             and evidence_path.stat().st_size == preflight_fixed['bytes'], 'Pinned zero-call file plan missing or length differs')
    evidence = load_visual_v0_pipeline_plan(evidence_path, expected_sha256=preflight_fixed['sha256'])
    _require(evidence['mode']=='single_reference' and evidence['sample']=={key:plan['sample'][key] for key in ('sample_id','partition','label_index')}
             and evidence['target']['index']==plan['target']['index'] and evidence['bindings']['control_plan'] is None,
             'Separate file-preflight evidence must match the fixed pixel sample/label and never execute')
    fixed = evidence['bindings']['parent_spec']
    path = bundle/fixed['path']
    _require(path.is_file() and not _linked(path) and not any(_linked(p) for p in path.parents)
             and path.resolve().is_relative_to(bundle.resolve()) and path.stat().st_size == fixed['bytes']
             and _sha(path) == fixed['sha256'], 'Original candidate parent spec is missing or differs')
    spec = validate_visual_v0_parent_spec(_json(path.read_bytes()))
    _require(spec['sample'] == {key: plan['sample'][key] for key in ('sample_id','partition')}, 'Candidate train/val binding differs')
    for item in spec['artifacts'].values():
        source = roots[item['root']]/item['path']
        _require(source.is_file() and not _linked(source) and not any(_linked(p) for p in source.parents)
                 and source.resolve().is_relative_to(roots[item['root']].resolve()) and source.stat().st_size == item['bytes'], 'Original candidate role missing or length differs')
    for fixed in plan['prior_pixel'].values():
        source = _case_path(fixed['path'])
        _require(source.is_file() and source.stat().st_size==fixed['bytes'], 'Prior diagnostic input locator or size differs')
    return dict(original_role_locators_and_sizes_present=True, checkpoint_payload_or_training_not_authenticated=True,
        actual_model_calls=0, parent_or_resource_capacity_verified=False)


def package_contract(paths):
    _heavy_guard()
    result = {}
    expected = {'torch': SITE_PACKAGES/'torch/__init__.py', 'numpy': SITE_PACKAGES/'numpy/__init__.py',
                'transformers': SITE_PACKAGES/'transformers/__init__.py', 'avemotion': ROOT/'src/avemotion/__init__.py'}
    for name, target in expected.items():
        spec = importlib.machinery.PathFinder.find_spec(name, [str(p) for p in paths])
        _require(spec is not None and type(spec.origin) is str and Path(spec.origin).resolve() == target.resolve()
                 and target.is_file() and not _linked(target), 'Controlled package origin differs: ' + name)
        result[name] = str(target)
    return dict(package_spec_origins=result, package_imports_performed=False)


def decide(snapshot, policy):
    # Same finite API/page identities as the frozen CPU admission primitive.
    reasons = []
    if type(snapshot) is not dict:
        snapshot = {}
    for key, required in [('physical_available_bytes', policy['minimum_available_physical_bytes']),
                          ('system_commit_headroom_bytes', policy['minimum_system_commit_headroom_bytes']),
                          ('free_output_disk_bytes', policy['minimum_free_output_disk_bytes'])]:
        if not base._positive(snapshot.get(key)):
            reasons.append(key + '_unknown')
        elif snapshot[key] < required:
            reasons.append(key + '_below_required')
    page, used, limit = (snapshot.get(k) for k in ('system_commit_page_size', 'system_commit_total_pages', 'system_commit_limit_pages'))
    if (snapshot.get('platform') != 'nt' or type(snapshot.get('schema_version')) is not int or snapshot.get('schema_version') != 1 or snapshot.get('errors') != {}
        or snapshot.get('physical_API') != 'GlobalMemoryStatusEx' or snapshot.get('commit_API') != 'K32GetPerformanceInfo'
        or not base._positive(page) or type(used) is not int or used < 0 or not base._positive(limit) or used > limit
        or snapshot.get('system_commit_total_bytes') != (used or 0) * (page or 0)
        or snapshot.get('system_commit_limit_bytes') != (limit or 0) * (page or 0)
        or snapshot.get('system_commit_headroom_bytes') != ((limit or 0) - (used or 0)) * (page or 0)
        or not base._positive(snapshot.get('physical_total_bytes'))
        or not base._positive(snapshot.get('physical_available_bytes'))
        or snapshot.get('physical_available_bytes', 0) > snapshot.get('physical_total_bytes', 0)):
        reasons.append('resource_API_or_page_identity_invalid')
    return dict(admitted=not reasons, reasons=reasons, admission_kind='finite_bounded_attempt_not_capacity_or_scientific_admission',
        actual_model_capacity_verified=False, actual_parent_verified=False)


def _fresh(snapshot):
    age = (_now() - datetime.fromisoformat(snapshot['observed_at'])).total_seconds()
    _require(0 <= age <= 5, 'Fresh resource observation at most5seconds old required')


def ready_value(request, request_sha, nonce, pid, ppid):
    return dict(schema_version=1, phase_id=request['phase_id'], action=request['action'], request_sha256=request_sha,
        nonce=nonce, worker_pid=pid, supervisor_pid=ppid, profile_id=request['resource_policy']['profile_id'],
        source_before_verified=True, heavy_imports_before_ready=0)


def validate_worker_handshake(request_path):
    _heavy_guard()
    expected = os.environ.get(ENV_PREFIX+'_REQUEST_SHA256')
    request, plan, entry, _ = _request(request_path, expected)
    _require(os.environ.get(ENV_PREFIX+'_REQUEST_PATH') == str(request_path)
             and Path(sys.argv[0]).resolve() == entry.resolve() and sys.argv[1:] == ['--worker', str(request_path)]
             and sys.flags.isolated == 1 and sys.flags.no_site == 1 and sys.flags.dont_write_bytecode == 1,
             'Exact isolated worker argv/request flags required')
    nonce = os.environ.get(ENV_PREFIX+'_NONCE')
    raw = sys.stdin.buffer.readline(16385)
    _require(raw.endswith(b'\n') and len(raw) <= 16384, 'One complete bounded handshake required')
    handshake = contract.validate_loaded_scope_handshake(_json(raw), request,
        expected_request_sha256=expected, expected_nonce=nonce, worker_pid=os.getpid(), supervisor_pid=os.getppid(), pipeline_plan=plan)
    _require(all(os.environ.get(k) == v for k, v in WORKER_ENV.items()), 'Forced CPU/offline/thread environment differs')
    return dict(request=request, plan=plan, handshake=handshake, request_sha256=expected, nonce=nonce,
        worker_pid=os.getpid(), supervisor_pid=os.getppid(), started=time.monotonic())


def active_worker_declaration(context):
    _require(os.getpid() == context['worker_pid'] and os.getppid() == context['supervisor_pid'], 'Owned worker identity changed')
    _require(time.monotonic() - context['started'] < context['request']['resource_policy']['cooperative_worker_seconds'],
             'Cooperative loaded worker deadline exceeded')
    _require(all(os.environ.get(k) == v for k, v in WORKER_ENV.items()), 'Worker environment drift')
    expected = dict(schema_version=1, phase_id=context['request']['phase_id'], supervisor_pid=context['supervisor_pid'],
        request_sha256=context['request_sha256'], nonce=context['nonce'])
    _require(_safe(LOCK_PATH).read_bytes() == _canonical(expected) + b'\n', 'Original shared lease is not owned by this worker')
    return None if context['plan'] is None else dict(context['plan']['resource'], worker_pid=os.getpid())


def _tree_bytes(directory):
    total = count = 0
    for path in directory.rglob('*'):
        count += 1
        _require(count <= 512 and not _linked(path), 'Finite unlinked output inventory required')
        if path.is_file():
            try:
                total += path.stat().st_size
            except FileNotFoundError:
                _require(path == directory/'worker_ready.pending.json' and (directory/'worker_ready.json').is_file(),
                         'Output vanished outside the known atomic-ready publication')
    return total


def run_loaded_parent_scope(request_path, directory, *, expected_request_sha256):
    _heavy_guard()
    _require(os.name == 'nt', 'Independent Windows Job scope required')
    from .windows_memory_job import WindowsMemoryJob, observe_owned_process_memory
    request_path = Path(request_path).absolute()
    request, plan, entry, python = _request(request_path, expected_request_sha256)
    directory = _safe(directory)
    case = _case_path(request['case_directory'])
    _require(not directory.exists() and directory.parent.is_dir() and case == directory/'case', 'Exclusive scope directory with exact child/case required')
    _require(not request_path.resolve().is_relative_to(directory.resolve()), 'Original request must stay outside new outputs')
    if request['pipeline'] is not None:
        originals = [Path(request['pipeline']['bundle_root']), *map(Path, request['pipeline']['roots'].values())]
        _require(not any(directory.resolve().is_relative_to(p.resolve()) or p.resolve().is_relative_to(directory.resolve()) for p in originals), 'Scope must be disjoint from original evidence roots')
    readiness = candidate_file_readiness(request, plan)
    directory.mkdir(exist_ok=False)
    if readiness is not None:
        _write(directory/'candidate_readiness.json',readiness)
    _write(directory/'source_before.json', request['source_sha256'])
    with (directory/'request_snapshot.json').open('xb') as f:
        f.write(request_path.read_bytes())
    paths = [ROOT, ROOT/'src', SITE_PACKAGES]
    imports = package_contract(paths)
    policy = request['resource_policy']
    nonce = secrets.token_hex(32)
    lease = dict(schema_version=1, phase_id=request['phase_id'], supervisor_pid=os.getpid(), request_sha256=expected_request_sha256, nonce=nonce)
    _safe(LOCK_PATH);LOCK_PATH.parent.mkdir(parents=True, exist_ok=True);_safe(LOCK_PATH)
    _safe(DISPATCH_ROOT);DISPATCH_ROOT.mkdir(parents=True, exist_ok=True);_safe(DISPATCH_ROOT)
    _require(not any(directory.resolve().is_relative_to(p.resolve()) or p.resolve().is_relative_to(directory.resolve())
                     for p in (LOCK_PATH.parent,DISPATCH_ROOT)), 'Scope output overlaps control roots')
    seq = 0
    def event(name, **details):
        nonlocal seq
        seq += 1
        with (directory/'events.jsonl').open('ab') as f:
            f.write(_canonical(dict(seq=seq,event=name,**details))+b'\n')
    try:
        with LOCK_PATH.open('xb') as f:
            f.write(_canonical(lease)+b'\n')
    except FileExistsError:
        result = dict(status='deferred_active_scope_lock', worker_spawned=False, worker_reaped=True, request_sha256=expected_request_sha256)
        _write(directory/'process_receipt.json', result)
        _write(directory/'cleanup_receipt.json', dict(lease_acquired=False, lease_released=False, foreign_lease_untouched=True, worker_reaped=True))
        return result
    child = job = final_job = None
    dispatch_entered = False
    reason = None
    started = time.monotonic()
    memory = []
    result = None
    cleanup = None
    cleanup_errors = []
    def close_job_safely():
        if job is not None:
            try:job.close()
            except BaseException as error:cleanup_errors.append(type(error).__name__+': '+str(error))
    claim = DISPATCH_ROOT/(expected_request_sha256+'.json')
    try:
        event('lease_acquired')
        command = [str(python), '-I', '-S', '-B', '-u', str(entry), '--worker', str(request_path)]
        _write(directory/'supervisor_claim.json', dict(request_sha256=expected_request_sha256, supervisor_pid=os.getpid(),
            command=command, python_executable_FILE_sha256=request['python_executable_sha256'], loaded_process_image_sha256=None,
            source_sha256=request['source_sha256'], controlled_paths_after_stdlib=list(map(str,paths)),
            import_contract=imports, forced_worker_environment=WORKER_ENV, isolated_no_site_no_bytecode=True))
        snapshot = probe(directory);decision = decide(snapshot, policy)
        _write(directory/'admission.json', dict(snapshot=snapshot,decision=decision))
        if not decision['admitted']:
            result = dict(status='deferred_resources', worker_spawned=False, worker_reaped=True, request_sha256=expected_request_sha256, decision=decision)
            _write(directory/'process_receipt.json', result)
        else:
            _fresh(snapshot);event('resource_admitted')
            _require(not claim.exists(), 'Immutable request already dispatched; no automatic retry')
            env = dict(os.environ);env.update(WORKER_ENV)
            env.update({ENV_PREFIX+'_NONCE':nonce,ENV_PREFIX+'_REQUEST_PATH':str(request_path),ENV_PREFIX+'_REQUEST_SHA256':expected_request_sha256})
            for key in ('PYTHONHOME','PYTHONPATH','PYTHONINSPECT','PYTHONSTARTUP'):
                env.pop(key,None)
            with (directory/'stdout.log').open('xb') as stdout, (directory/'stderr.log').open('xb') as stderr:
                job = WindowsMemoryJob(policy['maximum_process_commit_bytes']);job.__enter__()
                _write(claim,dict(request_sha256=expected_request_sha256,supervisor_pid=os.getpid(),scope_directory=str(directory.relative_to(ROOT)),status='reserved_before_Popen_no_automatic_retry'))
                dispatch_entered = True;event('dispatch_reserved')
                child = subprocess.Popen(command,cwd=str(ROOT),env=env,stdin=subprocess.PIPE,stdout=stdout,stderr=stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                event('child_spawned',worker_pid=child.pid)
                job.assign(child);event('job_assigned',worker_pid=child.pid)
                handshake = contract.build_loaded_scope_handshake(request,request_sha256=expected_request_sha256,nonce=nonce,worker_pid=child.pid,supervisor_pid=os.getpid(),pipeline_plan=plan)
                _write(directory/'OS_job_assigned_before_handshake.json',dict(handshake=handshake,job=job.observation(),seq=seq))
                child.stdin.write(_canonical(handshake)+b'\n');child.stdin.flush();event('handshake_sent')
                permitted = False
                while child.poll() is None:
                    observation = observe_owned_process_memory(child)
                    memory.append(observation)
                    current = probe(directory)
                    with (directory/'resource_observations.jsonl').open('ab') as f:
                        f.write(_canonical(dict(elapsed_seconds=time.monotonic()-started,resources=current,process=observation))+b'\n')
                    if observation.get('status') != 'observed':reason='owned_process_memory_unknown'
                    monitor_policy = dict(policy, minimum_available_physical_bytes=policy['emergency_available_physical_bytes'],
                        minimum_system_commit_headroom_bytes=policy['emergency_system_commit_headroom_bytes'], minimum_free_output_disk_bytes=1)
                    if not decide(current,monitor_policy)['admitted']:reason='monitor_resource_API_or_unknown'
                    for key,floor in [('physical_available_bytes',policy['emergency_available_physical_bytes']),('system_commit_headroom_bytes',policy['emergency_system_commit_headroom_bytes'])]:
                        if not base._positive(current.get(key)) or current[key]<floor:reason='emergency_or_unknown:'+key
                    if time.monotonic()-started >= policy['maximum_worker_seconds']:reason='hard_deadline'
                    if len(memory)>MAX_OBSERVATIONS:reason='observation_limit'
                    if any((directory/name).stat().st_size>policy['maximum_log_bytes_per_stream'] for name in ('stdout.log','stderr.log')):reason='log_byte_limit'
                    try:
                        if case.exists() and _tree_bytes(case)>policy['maximum_output_bytes']:reason='case_output_byte_limit'
                        if _tree_bytes(directory)>policy['maximum_output_bytes']+MAX_OVERHEAD_BYTES:reason='supervision_total_byte_limit'
                        _request(request_path,expected_request_sha256)
                    except (OSError,ValueError) as error:reason='input_source_or_output_drift:'+str(error)
                    ready = directory/'worker_ready.json'
                    if not permitted and ready.is_file() and reason is None:
                        _require(not _linked(ready) and ready.stat().st_size<=16384,'Finite worker ready required')
                        ready_raw = ready.read_bytes()
                        value = _json(ready_raw)
                        _require(_canonical(value) == _canonical(ready_value(request,expected_request_sha256,nonce,child.pid,os.getpid())),'Exact worker ready differs')
                        event('worker_ready_observed',ready_sha256=hashlib.sha256(ready_raw).hexdigest())
                        snapshot2 = probe(directory);decision2 = decide(snapshot2,policy)
                        _write(directory/'permit_admission.json',dict(snapshot=snapshot2,decision=decision2))
                        _require(decision2['admitted'],'Fresh pre-permit resources deferred');_fresh(snapshot2)
                        permit = contract.build_loaded_scope_permit(request_sha256=expected_request_sha256,nonce=nonce,worker_pid=child.pid,supervisor_pid=os.getpid())
                        _write(directory/'execution_permit.json',permit)
                        child.stdin.write(_canonical(permit)+b'\n');child.stdin.flush();child.stdin.close()
                        permitted = True;event('execution_permit_sent',permit_sha256=_sha(directory/'execution_permit.json'))
                    if reason:
                        final_job=job.observation();close_job_safely();break
                    time.sleep(.1)
                child.wait(timeout=5);event('child_reaped',worker_pid=child.pid)
                memory.append(observe_owned_process_memory(child))
                if final_job is None:final_job=job.observation()
            _request(request_path,expected_request_sha256)
            if _tree_bytes(case)>policy['maximum_output_bytes'] or _tree_bytes(directory)>policy['maximum_output_bytes']+MAX_OVERHEAD_BYTES:reason='final_output_byte_limit'
            if any((directory/name).stat().st_size>policy['maximum_log_bytes_per_stream'] for name in ('stdout.log','stderr.log')):reason='final_log_byte_limit'
            if time.monotonic()-started>=policy['maximum_worker_seconds']:reason='final_hard_deadline'
            _write(directory/'source_after.json',request['source_sha256'])
            status = 'completed' if child.returncode==0 and reason is None and permitted else 'terminated' if reason else 'failed'
            worker = None
            if status=='completed':
                worker=_json((directory/'worker_receipt.json').read_bytes())
                _require(worker['request_sha256']==expected_request_sha256 and worker['worker_pid']==child.pid
                         and worker['nonce']==nonce and worker['action']==request['action']
                         and worker['supervisor_pid']==os.getpid() and worker['status']=='completed'
                         and worker['phase_id']==request['phase_id'] and worker['profile_id']==policy['profile_id']
                         and worker['ready_sha256']==_sha(directory/'worker_ready.json')
                         and worker['permit_sha256']==_sha(directory/'execution_permit.json'),'Worker terminal declaration differs')
                expected_counts=dict(checkpoint_loads=policy['maximum_checkpoint_loads'],meta_constructions=policy['maximum_meta_branch_constructions'],
                    forward_attempts=policy['maximum_model_forwards'],input_backward_calls=policy['maximum_input_backward_calls'])
                _require(_canonical(worker['reported_counts'])==_canonical(expected_counts)
                         and worker['heavy_runtime_imported'] is policy['heavy_imports_permitted'],'Worker count/runtime declaration differs')
                if request['action']=='execute_dyadic_diagnostics':
                    _require(_canonical(worker.get('torch_thread_settings'))==_canonical({'intra_op':1,'inter_op':1}),
                             'Actual candidate thread declaration differs')
            result = dict(status=status,action=request['action'],request_sha256=expected_request_sha256,
                worker_spawned=True,worker_pid=child.pid,supervisor_pid=os.getpid(),worker_reaped=child.poll() is not None,
                exit_code=child.returncode,termination_reason=reason,elapsed_seconds=time.monotonic()-started,job=final_job,
                memory_observations=memory,maximum_observations=MAX_OBSERVATIONS,
                stdout_sha256=_sha(directory/'stdout.log'),stderr_sha256=_sha(directory/'stderr.log'),
                reported_worker_counts=None if worker is None else worker['reported_counts'],
                source_before_after_equal=True,model_capacity_or_scientific_qualification=False,
                disk_limits_are_polling_not_OS_quota=True,resource_peaks_are_commit_not_RAM_capacity=True)
            _write(directory/'process_receipt.json',result)
    except BaseException as error:
        if job is not None:
            try:
                if job.handle is not None:final_job=job.observation()
            except BaseException as failure:cleanup_errors.append(type(failure).__name__+': '+str(failure))
            close_job_safely()
        cleanup_error=None
        if child is not None:
            try:
                if child.poll() is None:
                    try:child.wait(timeout=5)
                    except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
                else:child.wait(timeout=5)
            except BaseException as failure:cleanup_error=type(failure).__name__+': '+str(failure)
        result=dict(status='supervision_failed',request_sha256=expected_request_sha256,error=type(error).__name__+': '+str(error),
            Popen_call_entered=dispatch_entered,worker_spawned=True if child is not None else None if dispatch_entered else False,
            worker_pid=None if child is None else child.pid,worker_reaped=child.poll() is not None if child is not None else None if dispatch_entered else True,
            cleanup_error=cleanup_error,job=final_job,no_automatic_same_request_retry=dispatch_entered or claim.exists())
        if not (directory/'process_receipt.json').exists():_write(directory/'process_receipt.json',result)
        raise
    finally:
        close_job_safely()
        reaped=child is not None and child.poll() is not None
        safe_release=not dispatch_entered or reaped
        released=False
        try:
            if safe_release and _safe(LOCK_PATH).is_file() and LOCK_PATH.read_bytes()==_canonical(lease)+b'\n':
                LOCK_PATH.unlink();released=True;event('lease_released')
        except BaseException as failure:
            cleanup_errors.append(type(failure).__name__+': '+str(failure))
        cleanup=dict(lease_acquired=True,lease_released=released,worker_reaped=reaped if child is not None else None if dispatch_entered else True,
            original_lease_bytes_matched= released,unknown_spawn_does_not_release_lease=not safe_release,cleanup_errors=cleanup_errors)
        try:
            _write(directory/'cleanup_receipt.json',cleanup)
        except BaseException as failure:
            cleanup_errors.append(type(failure).__name__+': '+str(failure))
    if result['status']=='completed' and cleanup['lease_released'] and not cleanup_errors:
        members={path.relative_to(directory).as_posix():dict(bytes=path.stat().st_size,sha256=_sha(path)) for path in directory.rglob('*') if path.is_file()}
        _write(directory/'manifest.json',dict(schema_version=1,files=members))
    elif result['status']=='completed':
        result=dict(result,status='worker_completed_scope_cleanup_unverified')
    return result
