"""Same-loaded original-geometry fixed-logit pixel candidate inside a NEW worker.

No launcher/admission and no Tensor import at module import. An externally
admitted 2F1B profile is required before zero-model file preflight or heavy code.
The old single-reference plan is used only for file evidence, never capture.
"""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import math
import os
import random
import sys
import time

from .visual_v0_loaded_pixel_contract import (SOURCE_NAMES, COUNTS, canonical_loaded_pixel_json as canonical,
    build_loaded_pixel_receipt, build_loaded_pixel_failure, load_loaded_pixel_plan, join_file_preflight_plan)
from .visual_v0_loaded_parent_execution import _prepare, _batch, _hash_file, _guard as _model_guard
from .visual_v0_pipeline_contract import load_visual_v0_pipeline_plan, pipeline_plan_sha256
from .visual_v0_pipeline_preflight import ROOT, _directory, _json, _linked, _pinned, _regular, _under
from .visual_v0_parent_contract import parent_spec_sha256
from .visual_v0_pixel_contract import validate_pixel_descriptor, manifest_for_pixel_probe
from .visual_v0_mmap_contract import REAL_MODE, validate_materializer_report


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(raw):return hashlib.sha256(raw).hexdigest()
def _pins():return {n:sha((ROOT/n).read_bytes()) for n in SOURCE_NAMES}


def _write(path,value):
    raw=canonical(value)+b'\n'
    with path.open('xb') as stream:stream.write(raw)
    return raw


def _runtime():
    import torch
    from .input_attribution import model_state_sha256,model_buffers_sha256
    from .visual_v0_mmap_parent import load_mmap_visual_v0_parent
    from .visual_v0_pixel_probe import probe_visual_v0_pixel_gradient
    from .trace_recorder import _raw
    require(torch.get_num_threads()==torch.get_num_interop_threads()==1 and torch.get_default_dtype()==torch.float32,
        'Separately admitted intra/inter-op1 FP32 CPU worker required')
    return SimpleNamespace(torch=torch,load_parent=load_mmap_visual_v0_parent,probe=probe_visual_v0_pixel_gradient,
        state_sha=model_state_sha256,buffers_sha=model_buffers_sha256,raw=_raw)


def _outer_guard(model,batch,runtime,deadline):
    torch=runtime.torch;raw=runtime.raw
    def tensor_digest(values):
        digest=hashlib.sha256()
        for name,value in values:
            deadline()
            if value is None:data=b'';meta=dict(name=name,present=False)
            else:
                require(isinstance(value,torch.Tensor) and value.device.type=='cpu' and value.layout==torch.strided,'Dense CPU guard tensors required')
                data=raw(value);meta=dict(name=name,present=True,dtype=str(value.dtype),shape=list(value.shape),requires_grad=value.requires_grad)
            digest.update(canonical(meta)+b'\n');digest.update(len(data).to_bytes(8,'little'));digest.update(data)
        return digest.hexdigest()
    deadline();modules=list(model.named_modules());parameters=list(model.named_parameters());graph=[];hooks=[]
    for name,module in modules:
        forward=module.forward;function=getattr(forward,'__func__',forward)
        graph.append(dict(name=name,identity=id(module),kind=type(module).__module__+'.'+type(module).__qualname__,
            forward_identity=id(function),children=[(key,id(child)) for key,child in module._modules.items()]))
        local={}
        for key in ('_forward_hooks','_forward_pre_hooks','_backward_hooks','_backward_pre_hooks','_forward_hooks_with_kwargs',
                '_forward_hooks_always_called','_forward_pre_hooks_with_kwargs'):
            local[key]=[(str(k),id(v)) for k,v in getattr(module,key,{}).items()]
        local['_is_full_backward_hook']=getattr(module,'_is_full_backward_hook',None);hooks.append(dict(name=name,entries=local))
    global_hooks=[]
    for key in ('_global_forward_hooks','_global_forward_pre_hooks','_global_backward_hooks','_global_backward_pre_hooks','_global_forward_hooks_always_called'):
        global_hooks.append((key,[(str(k),id(v)) for k,v in getattr(torch.nn.modules.module,key,{}).items()]))
    hooks.append(dict(global_hooks=global_hooks,global_is_full_backward_hook=getattr(torch.nn.modules.module,'_global_is_full_backward_hook',None)))
    rng=hashlib.sha256(raw(torch.random.get_rng_state()));rng.update(repr(random.getstate()).encode('ascii'))
    numpy=sys.modules.get('numpy')
    if numpy is not None:
        state=numpy.random.get_state();rng.update(str(state[0]).encode('ascii'));rng.update(state[1].tobytes());rng.update(repr(state[2:]).encode('ascii'))
    original=tensor_digest((key,batch[key]) for key in ('frames','frame_mask','frame_times_s','labels'))
    original=sha(canonical(dict(keys=sorted(batch),ids=batch.get('ids'),tensors_sha256=original)))
    return dict(state_sha256=runtime.state_sha(model,deadline),buffers_sha256=runtime.buffers_sha(model,deadline),
        parameter_gradients_sha256=tensor_digest((name,value.grad) for name,value in parameters),
        requires_grad_sha256=sha(canonical(dict(parameters=[(name,id(value),value.requires_grad) for name,value in parameters],
            grad_enabled=torch.is_grad_enabled(),inference_mode=torch.is_inference_mode_enabled(),cpu_autocast=torch.is_autocast_enabled('cpu')))),
        backbone_frozen_sha256=sha(canonical(dict(value=getattr(model,'backbone_frozen',None)))),module_graph_sha256=sha(canonical(graph)),
        training_flags_sha256=sha(canonical([(name,module.training) for name,module in modules])),hooks_sha256=sha(canonical(hooks)),
        cpu_rng_sha256=rng.hexdigest(),original_batch_sha256=original)


def _probe_record(directory,result,plan,prepared,pins):
    probe_raw=(directory/'probe.json').read_bytes();probe=validate_pixel_descriptor(_json(probe_raw))
    require(probe_raw==canonical(probe)+b'\n','Canonical newly saved probe required')
    manifest_raw=(directory/'manifest.json').read_bytes();manifest=_json(manifest_raw)
    require(sha(manifest_raw)==result['manifest_sha256'] and manifest_raw==canonical(manifest)+b'\n'
        and manifest==manifest_for_pixel_probe(probe,probe_raw),'New pixel manifest binding differs')
    actual={p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file()}
    require(actual==set(manifest['files'])|{'manifest.json'},'New pixel output must be closed')
    for name,fixed in manifest['files'].items():
        p=directory/name;require(not _linked(p) and p.is_file(),'Regular pixel record required')
        data=p.read_bytes();require(len(data)==fixed['bytes'] and sha(data)==fixed['sha256'],'New pixel saved bytes differ')
    ctx=probe['context'];expected=prepared['descriptor']['context'];origin='synthetic_fixture' if plan['evidence_origin']=='synthetic_fixture' else 'provided_model_unverified'
    require(probe['trace_id']==plan['outputs']['probe_id'] and ctx['sample_id']==plan['sample']['sample_id']
        and ctx['partition']==plan['sample']['partition'] and ctx['origin']==origin
        and ctx['target_index']==plan['sample']['label_index'] and ctx['frame_mask']==[expected['frame_mask']]
        and ctx['frame_times_s']==[expected['frame_times_s']] and ctx['prepared_duration_s']==expected['prepared_duration_s'],
        'Pixel probe fixed original sample/target/context differs')
    original={r['name']:r['sha256'] for r in prepared['descriptor']['records'] if r['name'] in ('frames','frame_mask','frame_times_s','labels')}
    inputs={r['name'].split('/',1)[1]:r['sha256'] for r in probe['records'] if r['name'].startswith('input/')}
    require(inputs==original and probe['source_sha256']==pins['analysis/interpretability/visual_v0_pixel_probe.py'],
        'Pixel probe does not bind original RGB bytes or frozen source')
    guard=probe['state_guards']
    return dict(probe_id=probe['trace_id'],manifest_sha256=sha(manifest_raw),probe_sha256=sha(probe_raw),source_sha256=probe['source_sha256'],
        **{k:guard[k] for k in ('state_before_sha256','state_after_sha256','buffers_before_sha256','buffers_after_sha256')},
        input_records_sha256=inputs,exact_forward_gate_accepted=True)


def execute_visual_v0_loaded_pixel(plan_path,*,expected_plan_sha256,roots,bundle_root,new_directory,worker_check,max_seconds=90):
    """One strict loaded object to one NEW exact-gated pixel probe, inside a worker.

    worker_check is mandatory, but its PID/profile/limit dictionary remains a
    declaration; this module does not implement or authenticate an OS Job.
    """
    require(callable(worker_check),'Separate admitted worker callback is mandatory')
    require(type(max_seconds) in (int,float) and math.isfinite(max_seconds) and 0<max_seconds<=90,'Finite new90s cooperative maximum required')
    started=time.monotonic();plan_path=Path(plan_path).absolute();plan=load_loaded_pixel_plan(plan_path,expected_sha256=expected_plan_sha256)
    require(max_seconds<=plan['resource']['cooperative_worker_seconds'],'Worker duration exceeds frozen pixel plan')
    bundle=_directory(bundle_root);require(plan_path.resolve().is_relative_to(bundle.resolve()),'Pixel plan must be inside its external bundle root')
    require(type(roots) is dict and set(roots)=={'run','protocol','sources','prepared'},'Four original parent roots required')
    roots={k:_directory(v) for k,v in roots.items()};directory=Path(new_directory).absolute()
    require(not directory.exists() and directory.parent.is_dir() and not _linked(directory) and not any(_linked(p) for p in directory.parents)
        and directory.resolve().is_relative_to((ROOT/'artifacts/interpretability').resolve())
        and not any(directory.resolve().is_relative_to(p.resolve()) or p.resolve().is_relative_to(directory.resolve()) for p in [bundle,*roots.values()]),
        'Exclusive disjoint independent pixel output required')
    directory.mkdir(exist_ok=False);raw_plan=plan_path.read_bytes();require(sha(raw_plan)==expected_plan_sha256,'Pixel plan changed before claim')
    with (directory/'pixel_plan.json').open('xb') as stream:stream.write(raw_plan)
    pins=_pins();phase='file_preflight_plan';counts={k:0 for k in COUNTS};prepared=None;checkpoint=None;loaded=before=after=None
    global_before=global_after=None;record=None;materializer_sha=None;file_plan=None;child=None;pending_probe=False
    def deadline():
        if time.monotonic()-started>max_seconds:raise TimeoutError('New same-loaded pixel cooperative deadline exceeded')
        value=worker_check()
        require(type(value) is dict and canonical(value)==canonical(dict(plan['resource'],worker_pid=os.getpid())),
            'Exact current-PID independent2F1B profile/count/finite worker declaration required')
    def bindings():
        return dict(plan_file_sha256=expected_plan_sha256,
            file_preflight_plan_semantic_sha256=None if file_plan is None else pipeline_plan_sha256(file_plan),
            preflight_manifest_sha256=None if prepared is None else prepared['preflight']['manifest_sha256'],
            preflight_report_sha256=None if prepared is None else prepared['preflight_report_sha256'],
            materializer_report_sha256=materializer_sha,parent_spec_file_sha256=None if file_plan is None else file_plan['bindings']['parent_spec']['sha256'],
            parent_spec_semantic_sha256=None if prepared is None else parent_spec_sha256(prepared['spec']),
            checkpoint=checkpoint,loaded_guard=loaded,before_call_guard=before,after_call_guard=after,
            outer_global_guard=None if global_before is None and global_after is None else dict(before=global_before,after=global_after),
            probe_record=record,reported_counts=dict(counts),source_sha256=pins)
    try:
        deadline()
        f=plan['file_preflight_plan'];file_path=_under(bundle,f['path'])
        raw_file,_=_pinned(file_path,digest=f['sha256'],size=f['bytes'],maximum=128*1024,deadline=deadline)
        file_plan=join_file_preflight_plan(plan,load_visual_v0_pipeline_plan(file_path,expected_sha256=f['sha256']))
        phase='zero_call_original_file_preflight'
        prepared=_prepare(file_plan,file_path,f['sha256'],roots,bundle,directory,deadline)
        fixed=prepared['spec']['artifacts']['checkpoint']
        initial_identity,initial_sha=_hash_file(prepared['checkpoint_path'],fixed['sha256'],fixed['bytes'],deadline)
        checkpoint=dict(sha256=fixed['sha256'],bytes=fixed['bytes'],identity_before=list(initial_identity),identity_after=None,final_sha256=None)
        phase='heavy_runtime_import';deadline();runtime=_runtime()
        phase='strict_parent_loader';deadline();counts['loader_dispatch_attempts']=1;counts['checkpoint_loads']=counts['meta_constructions']=None
        model,materializer=runtime.load_parent(prepared['inputs']['parent_spec']['path'],prepared['inputs']['architecture']['path'],
            expected_spec_sha256=file_plan['bindings']['parent_spec']['sha256'],roots=roots,
            expected_architecture_sha256=file_plan['bindings']['architecture']['sha256'],
            expected_architecture_bytes=file_plan['bindings']['architecture']['bytes'],max_seconds=min(90.,max_seconds-(time.monotonic()-started)))
        materializer=validate_materializer_report(materializer)
        require(materializer['mode']==REAL_MODE and materializer['checkpoint']['sha256']==fixed['sha256']
            and materializer['checkpoint']['bytes']==fixed['bytes'] and materializer['architecture']['sha256']==file_plan['bindings']['architecture']['sha256']
            and materializer['architecture']['bytes']==file_plan['bindings']['architecture']['bytes']
            and all(materializer['source_sha256'][n]==pins[n] for n in materializer['source_sha256'])
            and materializer['materialization']['torch_load_calls']==materializer['materialization']['materialized_meta_branch_constructions']==1,
            'One complete REAL_MODE strict mmap/meta materializer bound to actual original files required')
        counts['checkpoint_loads']=counts['meta_constructions']=1
        materializer_sha=sha(_write(directory/'materializer_report.json',materializer))
        loaded=_model_guard(model,runtime,deadline);batch=_batch(prepared,file_plan,runtime,deadline)
        before=_model_guard(model,runtime,deadline);require(before==loaded,'Loaded object/state/allbuffers drifted before pixel probe')
        global_before=_outer_guard(model,batch,runtime,deadline)
        require(global_before['state_sha256']==loaded['state_sha256'] and global_before['buffers_sha256']==loaded['buffers_sha256'],
            'Outer guard does not bind same loaded state/allbuffers')
        (directory/'output').mkdir(exist_ok=False);child=directory/'output'/plan['outputs']['probe_id']
        phase='exact_pair_pixel_probe';deadline();counts['pixel_probe_dispatch_attempts']=1;pending_probe=True
        result=runtime.probe(model,batch,child,partition=plan['sample']['partition'],
            origin='synthetic_fixture' if plan['evidence_origin']=='synthetic_fixture' else 'provided_model_unverified',
            prepared_duration_s=prepared['descriptor']['context']['prepared_duration_s'],target_index=plan['sample']['label_index'],
            max_seconds=min(90.,max_seconds-(time.monotonic()-started)),max_raw_bytes=32*1024**2)
        require(type(result.get('reported_forward_attempts')) is int and result['reported_forward_attempts']==2
            and type(result.get('reported_input_backward_attempts')) is int and result['reported_input_backward_attempts']==1
            and result.get('exact_forward_gate_accepted') is True,'New child did not report exact-gated2F1B')
        counts.update(forward_attempts=2,forward_attempts_known_lower_bound=2,input_backward_calls=1,input_backward_calls_known_lower_bound=1,completed_probe_count=1)
        pending_probe=False;record=_probe_record(child,result,plan,prepared,pins)
        after=_model_guard(model,runtime,deadline);global_after=_outer_guard(model,batch,runtime,deadline)
        require(after==loaded and global_before==global_after,'Model identity/state/batch/flags/grads/hooks/RNG changed; discard worker')
        phase='final_original_files'
        final_identity,final_sha=_hash_file(prepared['checkpoint_path'],fixed['sha256'],fixed['bytes'],deadline)
        checkpoint.update(identity_after=list(final_identity),final_sha256=final_sha)
        require(initial_identity==final_identity and initial_sha==final_sha,'Original checkpoint changed through pixel probe')
        for item in prepared['guards']:
            if item['path']==prepared['checkpoint_path']:continue
            identity,_=_hash_file(item['path'],item['sha256'],item['bytes'],deadline)
            require(identity==item['identity'],'Original evidence/source changed')
        require(_pins()==pins and plan_path.read_bytes()==raw_plan and file_path.read_bytes()==raw_file,'Pixel/file plan or execution source changed')
        receipt=build_loaded_pixel_receipt(plan=plan,**bindings(),elapsed_seconds=time.monotonic()-started,max_seconds=max_seconds)
        _write(directory/'pixel_receipt.json',receipt)
        members={}
        for path in directory.rglob('*'):
            require(not _linked(path),'Linked new output refused')
            if path.is_file():
                require(len(members)<64,'Finite pixel member count exceeded');data=path.read_bytes()
                members[path.relative_to(directory).as_posix()]=dict(bytes=len(data),sha256=sha(data))
        require(sum(r['bytes'] for r in members.values())+65536<=plan['resource']['maximum_output_bytes'],'Finite64MiB total output exceeded')
        deadline();require(_pins()==pins,'Source changed before publication')
        for item in prepared['guards']:require(_regular(item['path'],item['bytes'])==item['identity'],'Original evidence identity changed before publication')
        raw=_write(directory/'manifest.json',dict(schema_version=1,files=members));deadline()
        return dict(status='same_loaded_fixed_logit_pixel_candidate_saved_not_numeric_quality_or_parent_verified',manifest_sha256=sha(raw),
            reported_counts={k:counts[k] for k in ('checkpoint_loads','meta_constructions','forward_attempts','input_backward_calls')},
            detailed_reported_counts=dict(counts),trained_parent_bound=False,real_visual_numeric_admission=False,execution_authorized=False)
    except Exception as error:
        if pending_probe:
            counts['forward_attempts']=counts['input_backward_calls']=None
            try:
                failure=_json((child/'failure.json').read_bytes());forward=failure.get('reported_forward_attempts');backward=failure.get('reported_input_backward_attempts')
                require(type(forward) is int and 0<=forward<=2 and type(backward) is int and 0<=backward<=1,'Invalid child failure counts')
                counts.update(forward_attempts=forward,forward_attempts_known_lower_bound=forward,
                    input_backward_calls=backward,input_backward_calls_known_lower_bound=backward)
            except (OSError,ValueError,TypeError,KeyError):pass
        marker=directory/'manifest.json'
        if marker.exists():marker.rename(directory/'incomplete_manifest.json')
        error_text=str(error)
        _write(directory/'failure_error_details.json',dict(error_type=type(error).__name__,error=error_text[:65536],
            error_detail_truncated=len(error_text)>65536,phase=phase))
        failure=build_loaded_pixel_failure(plan=plan,phase=phase,error_type=type(error).__name__,error=str(error),**bindings())
        _write(directory/'failure.json',failure)
        raise
