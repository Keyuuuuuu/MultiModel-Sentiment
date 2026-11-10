"""One CPU/FP32 supplied-model V0 reference capture, without parent promotion.

This API does not load weights or inputs, establish a training protocol, or
control hardware. Run in an isolated single-thread worker. Its deadline is
cooperative; native calls need a separately admitted external supervisor.
"""
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import re
import time

import torch

from .input_attribution import model_state_sha256,model_buffers_sha256
from .trace_recorder import _raw
from .visual_v0_token_layout import ENCODER,POOLED,CLASSIFIER
from .visual_v0_trace_contract import canonical_json,make_tensor_record,finalize_descriptor,manifest_for_trace,DTYPE_BYTES

NAMES=['input/frames','input/frame_mask','input/frame_times_s','input/labels',
    'module/'+ENCODER,'module/'+POOLED,'module/'+CLASSIFIER,
    'output/logits','output/probabilities','output/sequence','output/mask']
RAW_LIMIT=32*1024*1024

def _require(value,message):
    if not value:raise ValueError(message)

def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _validate(model,batch,partition,origin,prepared_duration_s,max_seconds,max_bytes):
    _require(partition in ('train','val'),'Supplied-model capture refuses test before model/input work')
    _require(origin in ('synthetic_fixture','provided_model_unverified'),'This API cannot grant trained-parent provenance')
    _require(type(max_seconds) in (int,float) and math.isfinite(max_seconds) and 0<max_seconds<=120,
        'Cooperative deadline must be finite and at most120 seconds')
    _require(type(max_bytes) is int and 0<max_bytes<=RAW_LIMIT,'Finite raw byte budget at most32MiB required')
    _require(torch.get_num_threads()==1,'Isolated one-thread CPU worker required; caller owns process/thread setup')
    _require(type(batch) is dict and set(batch)=={'ids','frames','frame_mask','frame_times_s','labels'},
        'Only raw visual frames, mask, times, labels and IDs are accepted; feature caches refused')
    ids=batch['ids']
    _require(type(ids) is list and len(ids)==1 and type(ids[0]) is str
        and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',ids[0]) is not None,
        'One bounded explicit sample ID required')
    for key in ['frames','frame_mask','frame_times_s','labels']:
        value=batch[key]
        _require(isinstance(value,torch.Tensor) and value.device.type=='cpu' and value.layout==torch.strided,
            'Dense CPU input tensors required')
    frames,mask,times,labels=(batch[k] for k in ['frames','frame_mask','frame_times_s','labels'])
    _require(frames.dtype==torch.float32 and frames.ndim==5 and frames.shape[0]==1
        and 1<=frames.shape[1]<=16 and tuple(frames.shape[2:])==(3,224,224),'One to16 normalized FP32 RGB224 frames required')
    t=frames.shape[1]
    _require(mask.dtype==torch.bool and tuple(mask.shape)==(1,t) and bool(mask.any()),'Explicit nonempty boolean frame mask required')
    _require(times.dtype==torch.float32 and tuple(times.shape)==(1,t) and bool(torch.isfinite(times).all()),
        'Aligned finite FP32 prepared-frame timestamps required')
    _require(labels.dtype==torch.int64 and tuple(labels.shape)==(1,) and 0<=int(labels[0])<4,
        'One planned four-class int64 label required; actual parent class order remains unverified')
    _require(type(prepared_duration_s) in (int,float) and math.isfinite(prepared_duration_s)
        and 0<prepared_duration_s<=30,'Explicit positive prepared duration at most30 seconds required')
    valid_times=times[mask]
    _require(bool((valid_times>=0).all()) and bool((valid_times<=prepared_duration_s).all())
        and bool((valid_times[1:]>=valid_times[:-1]).all()),'Valid times must be ordered inside the prepared crop')
    _require(bool(torch.isfinite(frames).all()),'All supplied frame values must be finite')
    _require(getattr(model,'variant',None)=='v0' and getattr(model,'backbone_frozen',None) is True,
        'Only a declared frozen visual V0 supplied model is supported')
    modules=dict(model.named_modules())
    _require('temporal' not in modules and all(name in modules for name in (ENCODER,POOLED,CLASSIFIER)),
        'Three exact V0 hooks required; no temporal module')
    config=model.backbone.config
    _require(all(getattr(config,k,None)==v for k,v in [('image_size',224),('patch_size',16),('hidden_size',768)]),
        'Declared CLIP224/B16/768 geometry required; this is not a pretrained-parent identity check')
    head=model.classifier
    _require(isinstance(head,torch.nn.Sequential) and len(head)==3
        and isinstance(head[0],torch.nn.LayerNorm) and tuple(head[0].normalized_shape)==(768,)
        and isinstance(head[1],torch.nn.Dropout) and isinstance(head[2],torch.nn.Linear)
        and head[2].in_features==768 and head[2].out_features==4,
        'V0 no-hidden-MLP LayerNorm/Dropout/Linear768to4 head required')
    for module in modules.values():
        _require(not module._forward_hooks and not module._forward_pre_hooks and not module._backward_hooks,
            'Fresh supplied model without preexisting hooks required')
    for value in list(model.parameters())+list(model.buffers()):
        _require(value.device.type=='cpu' and (not value.is_floating_point() or value.dtype==torch.float32),
            'All supplied model tensors must be CPU and floating tensors FP32')
    n=int(mask.sum())
    shapes={
        'input/frames':([1,t,3,224,224],torch.float32),'input/frame_mask':([1,t],torch.bool),
        'input/frame_times_s':([1,t],torch.float32),'input/labels':([1],torch.int64),
        'module/'+ENCODER:([n,197,768],torch.float32),'module/'+POOLED:([n,768],torch.float32),
        'module/'+CLASSIFIER:([1,4],torch.float32),'output/logits':([1,4],torch.float32),
        'output/probabilities':([1,4],torch.float32),'output/sequence':([1,t,768],torch.float32),
        'output/mask':([1,t],torch.bool)}
    expected_bytes=sum(math.prod(shape)*DTYPE_BYTES[str(dtype)] for shape,dtype in shapes.values())
    _require(expected_bytes<=max_bytes,'Complete declared tensor set exceeds byte budget before forward')
    return shapes

def capture_visual_v0_reference(model,batch,directory,*,partition,origin,prepared_duration_s,
        max_seconds=30,max_bytes=RAW_LIMIT):
    """Capture exactly one ordinary eval forward, always scientifically unverified.

    The caller supplies an already loaded model and normalized input. No loader,
    protocol relabelling, automatic retry or real-parent promotion exists here.
    A failed attempt has no complete manifest and must not be retried as if it
    were unstarted. Backend/resource qualification is a separate future scope.
    """
    directory=Path(directory)
    _require(not directory.exists(),'Immutable new output directory required')
    _require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',directory.name) is not None,'Bounded trace directory identity required')
    shapes=_validate(model,batch,partition,origin,prepared_duration_s,max_seconds,max_bytes)
    original_ids=list(batch['ids']);sample_id=original_ids[0]
    started=time.monotonic();source_pin=_sha(__file__)
    flags=[(m,m.training) for m in model.modules()]
    rng_before=torch.random.get_rng_state().clone()
    handles=[];raws={};records={};forward_attempts=0
    state_before=buffer_before=state_after=buffer_after=None
    flags_restored=False;rng_preserved=False

    def deadline():
        if time.monotonic()-started>max_seconds:raise TimeoutError('Cooperative visual capture deadline exceeded')

    def add(name,value):
        deadline();_require(name not in raws and name in shapes,'Duplicate or undeclared tensor record')
        shape,dtype=shapes[name]
        _require(isinstance(value,torch.Tensor) and value.device.type=='cpu' and value.dtype==dtype
            and list(value.shape)==shape and value.layout==torch.strided,'Captured tensor dtype/device/shape differs')
        _require(not value.is_floating_point() or bool(torch.isfinite(value).all()),'Nonfinite captured tensor')
        raw=_raw(value);_require(sum(len(v) for v in raws.values())+len(raw)<=max_bytes,'Raw capture budget exceeded')
        raws[name]=raw
        records[name]=make_tensor_record(name,shape,str(dtype),hashlib.sha256(raw).hexdigest())

    try:
        state_before=model_state_sha256(model,deadline);buffer_before=model_buffers_sha256(model,deadline)
        for key in ['frames','frame_mask','frame_times_s','labels']:add('input/'+key,batch[key])
        try:
            with torch.random.fork_rng(devices=[]):
                model.eval()
                for name in (ENCODER,POOLED,CLASSIFIER):
                    module=model.get_submodule(name)
                    def hook(_module,_inputs,output,name=name):
                        selected=output[0] if name==ENCODER else output
                        add('module/'+name,selected)
                    handles.append(module.register_forward_hook(hook))
                with torch.inference_mode(),torch.autocast('cpu',enabled=False):
                    forward_attempts+=1
                    output=model(batch)
                    _require(type(output) is dict and set(output)=={'logits','sequence','mask'},'Exact V0 output dictionary required')
                    for key in ['logits','sequence','mask']:add('output/'+key,output[key])
                    add('output/probabilities',output['logits'].softmax(-1))
                deadline()
        finally:
            for h in handles:h.remove()
            for module,flag in flags:module.training=flag
            flags_restored=all(module.training==flag for module,flag in flags)
            rng_preserved=torch.equal(rng_before,torch.random.get_rng_state())
        state_after=model_state_sha256(model,deadline);buffer_after=model_buffers_sha256(model,deadline)
        _require(state_before==state_after and buffer_before==buffer_after,'Supplied model tensor state/buffers changed; discard this worker')
        _require(flags_restored and rng_preserved,'Model training flags or CPU RNG were not preserved')
        _require(set(raws)==set(NAMES),'Incomplete reference capture')
        _require(set(batch)=={'ids','frames','frame_mask','frame_times_s','labels'}
            and type(batch['ids']) is list and batch['ids']==original_ids,'Supplied input/sample identity changed during forward')
        for key in ['frames','frame_mask','frame_times_s','labels']:
            value=batch[key];shape,dtype=shapes['input/'+key]
            _require(isinstance(value,torch.Tensor) and value.device.type=='cpu' and value.dtype==dtype
                and list(value.shape)==shape and value.layout==torch.strided
                and _raw(value)==raws['input/'+key],'Supplied input tensor type/shape/bytes changed during forward')
        _require(raws['module/'+CLASSIFIER]==raws['output/logits'],'Classifier hook and output logits differ')
        _require(raws['input/frame_mask']==raws['output/mask'],'Output frame mask differs from input')
        sequence=output['sequence'].detach().contiguous()
        _require(_raw(sequence[batch['frame_mask']])==raws['module/'+POOLED],
            'V0 sequence does not equal valid-frame pooled CLIP outputs')
        _require(bool((sequence[~batch['frame_mask']]==0).all()),'Invalid-frame output sequence must be zero')
        _require(_sha(__file__)==source_pin,'Capture source changed during supplied-model execution')
        directory.mkdir(parents=True,exist_ok=False)
        for name in NAMES:
            record=records[name];target=directory/record['key'];target.parent.mkdir(exist_ok=True)
            with target.open('xb') as f:f.write(raws[name])
        deadline()
        trace=finalize_descriptor(trace_id=directory.name,sample_id=sample_id,partition=partition,origin=origin,
            frame_mask=batch['frame_mask'].tolist(),frame_times_s=batch['frame_times_s'].tolist(),
            prepared_duration_s=prepared_duration_s,records=[records[n] for n in NAMES],source_sha256=source_pin,
            elapsed_seconds=time.monotonic()-started,max_seconds=max_seconds,state_before_sha256=state_before,state_after_sha256=state_after,
            buffers_before_sha256=buffer_before,buffers_after_sha256=buffer_after,
            rng_preserved=rng_preserved,training_flags_restored=flags_restored)
        raw=canonical_json(trace)+b'\n'
        with (directory/'trace.json').open('xb') as f:f.write(raw)
        deadline()
        manifest=canonical_json(manifest_for_trace(trace,raw))+b'\n'
        with (directory/'manifest.json').open('xb') as f:f.write(manifest)
        return dict(status='supplied_visual_v0_reference_captured_not_parent_verified',directory=str(directory.resolve()),
            manifest_sha256=hashlib.sha256(manifest).hexdigest(),reported_forward_attempts=forward_attempts,
            model_forwards_independently_authenticated=False,parent_bound=False,execution_authorized=False,
            tensor_bytes=sum(len(v) for v in raws.values()),elapsed_seconds=time.monotonic()-started)
    except Exception as error:
        flags_restored=all(module.training==flag for module,flag in flags)
        rng_preserved=torch.equal(rng_before,torch.random.get_rng_state())
        if not directory.exists():directory.mkdir(parents=True)
        failure=dict(schema_version=1,status='failed_incomplete_no_complete_manifest',at=datetime.now(timezone.utc).isoformat(),
            error_type=type(error).__name__,error=str(error),reported_forward_attempts=forward_attempts,
            state_before_sha256=state_before,state_after_sha256=state_after,buffers_before_sha256=buffer_before,buffers_after_sha256=buffer_after,
            training_flags_restored=flags_restored,rng_preserved=rng_preserved,parent_bound=False,
            same_request_automatic_retry_allowed=False,source_sha256=source_pin)
        with (directory/'failure.json').open('x',encoding='utf-8') as f:json.dump(failure,f,ensure_ascii=False,indent=2);f.write('\n')
        raise
