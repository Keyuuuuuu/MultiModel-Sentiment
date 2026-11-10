"""Resolve one source-pinned preflight failure without launching a worker.

This certifies the fixed scope's no-start control-flow branch, not runtime or
numerical equivalence. Old events, request and scientific artifacts stay intact.
"""
import ast
from datetime import datetime, timezone
import hashlib
from importlib.machinery import PathFinder
import json
import os
from pathlib import Path, PurePosixPath
import sys

ROOT=Path(__file__).resolve().parents[2]
SCOPE='analysis/interpretability/endpoint_cohort_case_cpu_scope.py'
SCOPE_PIN='19da01bf977d1d568799dbf7a6d4e390db774f87a254d8611f1aa7b4f8775c0a'
REQUEST_PIN='be190908bb9793f68ef8c5d5c2831511602b0f2f84eb917e031dd58dabf2addc'
DISPATCH_PIN='8489cde0057abf929e0ed0f9345428deea03b2f82f457886d16d4a18b9d232df'
FAILURE_PIN='f347d904e79673e501922de95af36af11281771bc9d70629c73d1c8dcb03e03e'
CASE_ID='fold0:train:Ses03F_script01_3_M011:hap'
ERROR='ValueError: Exact current base-Python identity required'
OLD_PYTHON_PIN='b8ad68cef7709b8d8178136e891942f8db37adf8f6a5538f0e5c442136bf8eea'

def require(value,message):
    if not value:raise ValueError(message)
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text('utf-8'))
def write(path,value):
    with Path(path).open('xb') as stream:stream.write(canonical(value)+b'\n')
def _relative(value):
    require(isinstance(value,str) and value and ':' not in value and '\\' not in value,'Closed relative proof member required')
    p=PurePosixPath(value);require(not p.is_absolute() and '..' not in p.parts and str(p)==value,'Closed relative proof member required')
    return value

def _events(raw):
    require(len(raw)<=4*1024*1024 and raw.endswith(b'\n'),'Finite complete event prefix required')
    result=[];previous=None
    for line in raw.splitlines():
        event=json.loads(line);digest=event.pop('event_sha256')
        require(event.get('previous_event_sha256')==previous and hashlib.sha256(canonical(event)).hexdigest()==digest,'Event hash chain differs')
        event['event_sha256']=digest;result.append(event);previous=digest
    require(len(result)==38 and result[-2]['event_sha256']==DISPATCH_PIN and result[-1]['event_sha256']==FAILURE_PIN,'Fixed failed dispatch/event prefix required')
    dispatch,failure=result[-2:]
    require(dispatch['kind']=='case_dispatch_registered' and failure['kind']=='case_execution_failed'
        and dispatch['case_id']==failure['case_id']==CASE_ID
        and dispatch['request_sha256']==failure['request_sha256']==REQUEST_PIN
        and failure.get('worker_spawned','missing') is None and failure.get('scientific_effects','missing') is None
        and failure.get('error')==ERROR and dispatch.get('admission_path')=='a/15/03','Original unknown-start failure must remain exact')
    registrations=[event for event in result if event['kind']=='case_registered']
    require(len(registrations)==14 and len({e['case_id'] for e in registrations})==14,'All14 prior accepted registrations required')
    return result,registrations

def _guard_order(source_text):
    tree=ast.parse(source_text)
    funcs={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    request,runner=funcs['_request'],funcs['run_bounded_cohort_case']
    raises=[n for n in ast.walk(request) if isinstance(n,ast.Raise) and isinstance(n.exc,ast.Call)
        and isinstance(n.exc.func,ast.Name) and n.exc.func.id=='ValueError'
        and n.exc.args and isinstance(n.exc.args[0],ast.Constant) and n.exc.args[0].value==ERROR.removeprefix('ValueError: ')]
    require(len(raises)==1,'Unique fixed base-Python guard raise required')
    calls=[n for n in ast.walk(runner) if isinstance(n,ast.Call)]
    validate=[n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='_request']
    starts=[n for n in calls if isinstance(n.func,ast.Attribute) and n.func.attr=='Popen']
    mkdirs=[n for n in calls if isinstance(n.func,ast.Attribute) and n.func.attr=='mkdir']
    require(validate and starts and mkdirs and min(n.lineno for n in validate)<min(n.lineno for n in mkdirs)<min(n.lineno for n in starts),
        'Pinned request validation must precede any directory creation and Popen')
    first=min(validate,key=lambda n:n.lineno)
    require(not any(isinstance(n,ast.Try) and n.lineno<first.lineno<=getattr(n,'end_lineno',n.lineno) for n in ast.walk(runner)),
        'Initial request preflight must be outside worker supervision try')
    return dict(fixed_scope_request_guard_line=raises[0].lineno,initial_request_call_line=first.lineno,
        first_mkdir_line=min(n.lineno for n in mkdirs),Popen_line=min(n.lineno for n in starts),
        source_pinned_branch_proves_no_worker_start=True,general_Python_control_flow_theorem=False)

def _validate_evidence(directory):
    d=Path(directory);request=read(d/'inputs/original_request.json')
    require(sha(d/'inputs/original_request.json')==REQUEST_PIN and request.get('python_executable_sha256')==OLD_PYTHON_PIN
        and request['source_sha256'].get(SCOPE)==SCOPE_PIN and len(request['source_sha256'])==31,'Frozen original request/source map differs')
    require(sha(d/'inputs/scope.py')==SCOPE_PIN,'Exact reviewed finite-scope source required')
    order=_guard_order((d/'inputs/scope.py').read_text('utf-8'))
    events,registrations=_events((d/'inputs/events_prefix.jsonl').read_bytes())
    observation=read(d/'inputs/filesystem_observation.json')
    require(observation.get('failed_admission_directory_exists') is False and observation.get('raw_case_files')==[]
        and observation.get('batch_lease_exists') is False and observation.get('previous_admission_Job_or_output_files')==[],
        'Historical no-directory/empty-raw/no-Job observations required')
    for number in [1,2]:
        receipt=read(d/f'inputs/prior_admission_{number:02d}_receipt.json')
        require(receipt.get('worker_spawned') is False and receipt.get('worker_reaped') is True
            and receipt.get('actual_model_calls')==0 and receipt.get('request_sha256')==REQUEST_PIN,
            'Earlier attempts must each be proven unstarted')
        deferred=[e for e in events if e.get('kind')=='admission_deferred' and e.get('case_id')==CASE_ID
            and e.get('process_receipt_path')==f'a/15/{number:02d}/process_receipt.json']
        require(len(deferred)==1 and deferred[0].get('process_receipt_sha256')==sha(d/f'inputs/prior_admission_{number:02d}_receipt.json'),
            'Earlier zero-start receipt must match its original event pin')
    accepted=read(d/'inputs/accepted_registrations.json')
    require(len(accepted)==14,'14 preserved registration metadata pairs required')
    for index,(event,item) in enumerate(zip(registrations,accepted),1):
        require(item['event_sha256']==event['event_sha256'] and item['case_id']==event['case_id'], 'Earlier registration identity differs')
        require(sha(d/f'inputs/accepted_{index:02d}_case_manifest.json')==event['case_manifest_sha256']
            and sha(d/f'inputs/accepted_{index:02d}_verdict.json')==event['verdict_sha256'],'Earlier accepted case/verdict pin differs')
    probe=read(d/'inputs/current_runtime_probe.json')
    require(probe['old_python_executable_sha256']==OLD_PYTHON_PIN
        and probe['new_python_executable_sha256']!=OLD_PYTHON_PIN and probe.get('samefile') is True
        and probe.get('heavy_modules_imported')==[] and probe.get('package_import_performed') is False,
        'Observed current runtime identity drift/spec-only probe required')
    return request,probe,order

def build_python_identity_resolution(batch_directory,directory,*,expected_event_prefix_sha256,expected_request_sha256):
    batch,d=Path(batch_directory).resolve(),Path(directory).resolve()
    require(not d.exists() and d.is_relative_to(ROOT/'artifacts/interpretability'),'New independent proof directory required')
    require(expected_request_sha256==REQUEST_PIN and sha(batch/'events.jsonl')==expected_event_prefix_sha256,'External event prefix/request pins required')
    request_path=batch/'q/15.json';require(sha(request_path)==REQUEST_PIN,'Original request bytes changed')
    raw=(batch/'events.jsonl').read_bytes();events,registrations=_events(raw)
    require(sha(ROOT/SCOPE)==SCOPE_PIN,'Scope source drift')
    request=read(request_path);exe=Path(request['python_executable']);current=Path(sys._base_executable)
    before=exe.stat();new_pin=sha(exe)
    require(exe.is_file() and not exe.is_symlink() and os.path.samefile(exe,current) and new_pin!=OLD_PYTHON_PIN,
        'Same-path changed base executable required for this resolution')
    site=ROOT/'.venv/Lib/site-packages'
    specs={name:PathFinder.find_spec(name,[str(site)]).origin for name in ['numpy','torch']}
    require(all(Path(specs[name]).resolve()==(site/name/'__init__.py').resolve() for name in specs),'Exact controlled venv package origins required')
    import contextlib
    probe=dict(observed_at=datetime.now(timezone.utc).isoformat(),python_executable=str(exe),old_python_executable_sha256=OLD_PYTHON_PIN,
        new_python_executable_sha256=new_pin,version=sys.version,samefile=True,executable_bytes=before.st_size,
        executable_mtime_ns=before.st_mtime_ns,executable_ctime_ns=before.st_ctime_ns,package_origins=specs,
        heavy_modules_imported=sorted(set(sys.modules)&{'numpy','torch','transformers'}),package_import_performed=False,
        contextlib_sha256=sha(Path(contextlib.__file__)),torch_sdpa_source_sha256=sha(site/'torch/nn/attention/__init__.py'),
        numeric_environment_equivalence_verified=False,replacement_cause_identified=False)
    observed=dict(observed_at=probe['observed_at'],failed_admission_directory_exists=(batch/'a/15/03').exists(),
        raw_case_files=[p.name for p in (batch/'r/15').iterdir()],batch_lease_exists=(batch/'batch_active.lock').exists(),
        previous_admission_Job_or_output_files=[str(p.relative_to(batch)) for name in ['OS_job_assigned_before_handshake.json','stdout.log','stderr.log']
            for p in (batch/'a/15').glob('*/'+name)])
    selected={'inputs/original_request.json':request_path,'inputs/scope.py':ROOT/SCOPE}
    for number in [1,2]:selected[f'inputs/prior_admission_{number:02d}_receipt.json']=batch/f'a/15/{number:02d}/process_receipt.json'
    accepted=[]
    for index,event in enumerate(registrations,1):
        accepted.append(dict(case_id=event['case_id'],event_sha256=event['event_sha256']))
        selected[f'inputs/accepted_{index:02d}_case_manifest.json']=batch/event['case_path']/'manifest.json'
        selected[f'inputs/accepted_{index:02d}_verdict.json']=batch/event['verdict_path']
    d.mkdir(parents=True);(d/'inputs').mkdir()
    for rel,p in selected.items():
        with (d/rel).open('xb') as stream:stream.write(p.read_bytes())
    with (d/'inputs/events_prefix.jsonl').open('xb') as stream:stream.write(raw)
    write(d/'inputs/current_runtime_probe.json',probe);write(d/'inputs/filesystem_observation.json',observed)
    write(d/'inputs/accepted_registrations.json',accepted)
    request,probe,order=_validate_evidence(d)
    require(sha(exe)==new_pin and exe.stat().st_mtime_ns==before.st_mtime_ns and sha(request_path)==REQUEST_PIN,'Runtime/request changed while observing')
    proof=dict(schema_version=1,status='proven_no_start_preflight_python_identity_drift',proven_no_start=True,
        case_id=CASE_ID,failed_event_sha256=FAILURE_PIN,dispatch_event_sha256=DISPATCH_PIN,failed_request_sha256=REQUEST_PIN,
        event_prefix_sha256=expected_event_prefix_sha256,old_python_executable_sha256=OLD_PYTHON_PIN,
        new_python_executable_sha256=new_pin,scope_source_sha256=SCOPE_PIN,source_model_sha256=request['source_sha256'],
        original_unknown_start_event_unchanged=True,accepted_earlier_registrations=14,accepted_earlier_cases_unchanged=True,
        control_flow=order,builder_source_sha256=sha(__file__),numeric_environment_equivalence_verified=False,
        runtime_cause_identified=False,model_worker_spawns_by_proof=0,model_calls_by_proof=0,
        request_version_patch_suggestion=dict(new_request_relative_path='q/15r2.json',replaces_request_relative_path='q/15.json',
            allowed_changed_fields=['case_directory','python_executable_sha256'],case_directory=str(batch/'r/15r2'),
            python_executable_sha256=new_pin,scientific_source_queue_method_target_unchanged=True),
        new_request_written=False,old_request_or_event_modified=False,research_or_model_execution_authorized_by_this_proof=False)
    write(d/'proof.json',proof);(d/'source').mkdir()
    with (d/'source/builder.py').open('xb') as stream:stream.write(Path(__file__).read_bytes())
    files={p.relative_to(d).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(d.rglob('*')) if p.is_file()}
    write(d/'manifest.json',dict(schema_version=1,files=files))
    return dict(proof=proof,report=proof,directory=str(d),manifest_sha256=sha(d/'manifest.json'),source_sha256=sha(__file__))

def verify_python_identity_resolution(directory,*,expected_manifest_sha256):
    d=Path(directory);require(sha(d/'manifest.json')==expected_manifest_sha256,'External resolution proof manifest pin differs')
    files=read(d/'manifest.json')['files'];require(1<=len(files)<=64,'Finite proof inventory required')
    require({p.relative_to(d).as_posix() for p in d.rglob('*') if p.is_file()}==set(files)|{'manifest.json'},'Closed proof inventory required')
    for rel,item in files.items():
        _relative(rel);p=d/rel;require(not p.is_symlink() and p.stat().st_size==item['bytes']<=4*1024*1024 and sha(p)==item['sha256'],'Proof byte pin differs')
    request,probe,order=_validate_evidence(d);proof=read(d/'proof.json')
    require(proof['status']=='proven_no_start_preflight_python_identity_drift' and proof['proven_no_start'] is True
        and proof['case_id']==CASE_ID and proof['failed_event_sha256']==FAILURE_PIN
        and proof['dispatch_event_sha256']==DISPATCH_PIN and proof['failed_request_sha256']==REQUEST_PIN
        and proof['old_python_executable_sha256']==OLD_PYTHON_PIN and proof['new_python_executable_sha256']==probe['new_python_executable_sha256']
        and proof['scope_source_sha256']==SCOPE_PIN and proof['source_model_sha256']==request['source_sha256']
        and proof['control_flow']==order and proof['numeric_environment_equivalence_verified'] is False
        and proof['original_unknown_start_event_unchanged'] is True and proof['new_request_written'] is False,
        'No-start branch proof bindings differ')
    require(sha(d/'source/builder.py')==proof['builder_source_sha256']==sha(__file__),'Reviewed proof implementation source differs')
    return dict(proof=proof,report=proof,manifest_sha256=expected_manifest_sha256,source_sha256=sha(__file__))
