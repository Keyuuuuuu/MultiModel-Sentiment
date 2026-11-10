"""Supplied-model V0 pixel-gradient candidate behind exact ordinary-path gate.

The differentiable path calls the same backbone, masked_mean and classifier,
omitting only encode_frames' frozen-backbone no_grad wrapper. It never changes
backbone_frozen or model parameter requires_grad. No loader or parent promotion
exists. Native execution still requires a separate finite external supervisor.
"""
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import re
import time

import torch
import avemotion.models as model_source
from avemotion.models import masked_mean

from . import visual_v0_reference_capture as reference_source
from .input_attribution import model_state_sha256,model_buffers_sha256
from .trace_recorder import _raw
from .visual_v0_pixel_contract import (
    canonical_json,make_pixel_tensor_record,finalize_pixel_descriptor,
    manifest_for_pixel_probe,expected_pixel_tensor_shapes,TENSOR_NAMES,
)

REFERENCE_SOURCE_PIN='19c0025aa9445c3b7c628fdf4c65d03bf59aa56197c4e2e05f854992bedfc39b'
MODEL_SOURCE_PIN='f8a30473570a67039c47f4a70978d2ba93106f02e135e8f38935d942d8cd0952'
MAX_RAW_BYTES=32*1024*1024

def _require(value,message):
    if not value:raise ValueError(message)

def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _requires_sha(model):
    rows=[dict(name=n,requires_grad=p.requires_grad) for n,p in model.named_parameters()]
    return hashlib.sha256(canonical_json(rows)).hexdigest()

def _parameter_gradients_sha(model,check):
    digest=hashlib.sha256()
    for name,p in model.named_parameters():
        check();gradient=p.grad
        if gradient is None:digest.update(canonical_json(dict(name=name,gradient=None)))
        else:
            _require(gradient.layout==torch.strided and gradient.device.type=='cpu','Only dense CPU existing parameter gradients supported')
            raw=_raw(gradient)
            digest.update(canonical_json(dict(name=name,dtype=str(gradient.dtype),shape=list(gradient.shape),bytes=len(raw))))
            digest.update(raw)
    return digest.hexdigest()

def differentiable_visual_v0_forward(model,frames,frame_mask):
    """Explicit V0 raw-frame computation; no mutation of module frozen flags."""
    encoded=model.backbone(pixel_values=frames[frame_mask],return_dict=True).pooler_output
    sequence=encoded.new_zeros(*frame_mask.shape,encoded.shape[-1])
    sequence[frame_mask]=encoded
    return model.classifier(masked_mean(sequence,frame_mask))

def probe_visual_v0_pixel_gradient(model,batch,directory,*,partition,origin,prepared_duration_s,
        target_index,max_seconds=30,max_raw_bytes=MAX_RAW_BYTES):
    """Two FP32 score evaluations, then at most one fixed-label input derivative.

    Exact original/differentiable logits, probabilities and argmax are mandatory
    before autograd. This is an engineering reference-path guard, not a finite-
    difference quality check, ranking test, IG or trained-parent certificate.
    """
    _require(partition in ('train','val') and origin in ('synthetic_fixture','provided_model_unverified'),
        'Train/val supplied-model scope only; no test or trained-parent promotion')
    directory=Path(directory)
    _require(not directory.exists() and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',directory.name) is not None,
        'New immutable bounded probe identity required')
    _require(_sha(reference_source.__file__)==REFERENCE_SOURCE_PIN and _sha(model_source.__file__)==MODEL_SOURCE_PIN,
        'Pinned V0 validator and model computation source required')
    reference_source._validate(model,batch,partition,origin,prepared_duration_s,max_seconds,MAX_RAW_BYTES)
    _require(type(target_index) is int and 0<=target_index<4 and target_index==int(batch['labels'][0]),
        'Target must be the fixed input label, selected before observing outputs')
    _require(type(max_raw_bytes) is int and 0<max_raw_bytes<=MAX_RAW_BYTES,'Raw probe bound at most32MiB required')
    shapes=expected_pixel_tensor_shapes(batch['frame_mask'].tolist())
    _require(sum(math.prod(shape)*(1 if name=='input/frame_mask' else 8 if name=='input/labels' else 4)
        for name,shape in shapes.items())<=max_raw_bytes,'Complete probe exceeds declared raw budget before forward')
    started=time.monotonic();source_pin=_sha(__file__)
    ids=list(batch['ids']);sample_id=ids[0]
    inputs={name:_raw(batch[name]) for name in ('frames','frame_mask','frame_times_s','labels')}
    input_layout={name:(list(batch[name].shape),batch[name].dtype) for name in inputs}
    training_flags=[(module,module.training) for module in model.modules()]
    rng_before=torch.random.get_rng_state().clone();frozen_before=model.backbone_frozen
    raw_values={};records={};forwards=backwards=0
    guards={};observations={};gate_accepted=False

    def deadline():
        if time.monotonic()-started>max_seconds:raise TimeoutError('Cooperative V0 pixel probe deadline exceeded')

    def unchanged_input():
        _require(set(batch)=={'ids','frames','frame_mask','frame_times_s','labels'}
            and type(batch['ids']) is list and batch['ids']==ids,'Input/sample identity changed during pixel probe')
        for name,(shape,dtype) in input_layout.items():
            value=batch[name]
            _require(isinstance(value,torch.Tensor) and value.device.type=='cpu' and value.layout==torch.strided
                and list(value.shape)==shape and value.dtype==dtype and _raw(value)==inputs[name],
                'Input dtype/shape/device/layout/bytes changed during pixel probe')
        _require(model.backbone_frozen is True,'Supplied model changed frozen-backbone flag; discard worker')

    def add(name,value):
        deadline();dtype=torch.bool if name=='input/frame_mask' else torch.int64 if name=='input/labels' else torch.float32
        _require(name in shapes and name not in raw_values and isinstance(value,torch.Tensor)
            and list(value.shape)==shapes[name] and value.dtype==dtype and value.device.type=='cpu'
            and value.layout==torch.strided,'Pixel probe tensor identity/shape/dtype differs')
        _require(not value.is_floating_point() or bool(torch.isfinite(value).all()),'Nonfinite pixel probe tensor')
        raw=_raw(value);_require(sum(len(v) for v in raw_values.values())+len(raw)<=max_raw_bytes,'Probe raw budget exceeded')
        raw_values[name]=raw;records[name]=make_pixel_tensor_record(name,list(value.shape),str(dtype),hashlib.sha256(raw).hexdigest())

    try:
        guards.update(state_before_sha256=model_state_sha256(model,deadline),
            buffers_before_sha256=model_buffers_sha256(model,deadline),
            parameter_gradients_before_sha256=_parameter_gradients_sha(model,deadline),requires_grad_before_sha256=_requires_sha(model))
        for name in inputs:add('input/'+name,batch[name])
        try:
            with torch.random.fork_rng(devices=[]),torch.inference_mode(False),torch.enable_grad(),torch.autocast('cpu',enabled=False):
                for module,_ in training_flags:module.training=False
                with torch.no_grad():
                    forwards+=1;ordinary=model(batch)['logits']
                add('reference/logits',ordinary);add('reference/probabilities',ordinary.softmax(-1))
                observations['reference_logits']=ordinary.detach().tolist();unchanged_input()
                endpoint=batch['frames'].detach().clone().requires_grad_(True)
                forwards+=1;differentiable=differentiable_visual_v0_forward(model,endpoint,batch['frame_mask'])
                add('differentiable/logits',differentiable);add('differentiable/probabilities',differentiable.softmax(-1))
                observations['differentiable_logits']=differentiable.detach().tolist();unchanged_input()
                gate_accepted=(raw_values['reference/logits']==raw_values['differentiable/logits']
                    and raw_values['reference/probabilities']==raw_values['differentiable/probabilities']
                    and torch.equal(ordinary.argmax(-1),differentiable.argmax(-1)))
                _require(gate_accepted,'Exact ordinary/differentiable FP32 gate failed; no input gradient attempted')
                deadline();backwards+=1
                gradient,=torch.autograd.grad(differentiable[0,target_index],endpoint,retain_graph=False,create_graph=False)
                _require(bool(torch.isfinite(gradient).all()),'Nonfinite fixed-target pixel gradient')
                _require(bool((gradient[~batch['frame_mask']]==0).all()),'Actual gradient on invalid frames must be zero')
                add('gradient/frames',gradient)
                add('attribution/signed_gradient_times_input',endpoint.detach()*gradient.detach())
                unchanged_input();deadline()
        finally:
            for module,flag in training_flags:module.training=flag
        guards.update(state_after_sha256=model_state_sha256(model,deadline),buffers_after_sha256=model_buffers_sha256(model,deadline),
            parameter_gradients_after_sha256=_parameter_gradients_sha(model,deadline),requires_grad_after_sha256=_requires_sha(model),
            rng_preserved=torch.equal(rng_before,torch.random.get_rng_state()),
            training_flags_restored=all(module.training==flag for module,flag in training_flags),
            backbone_frozen_before=frozen_before,backbone_frozen_after=model.backbone_frozen)
        for kind in ('state','buffers','parameter_gradients','requires_grad'):
            _require(guards[kind+'_before_sha256']==guards[kind+'_after_sha256'],'Model tensors/gradients/requires_grad state changed during pixel probe')
        _require(guards['rng_preserved'] and guards['training_flags_restored'] and model.backbone_frozen is True,
            'RNG/training/frozen flags were not preserved')
        _require(_sha(__file__)==source_pin and _sha(reference_source.__file__)==REFERENCE_SOURCE_PIN
            and _sha(model_source.__file__)==MODEL_SOURCE_PIN,'Probe computation source changed')
        _require(set(raw_values)==set(TENSOR_NAMES) and forwards==2 and backwards==1,'Complete exact-pair pixel probe required')
        directory.mkdir(parents=True,exist_ok=False)
        for name in TENSOR_NAMES:
            target=directory/records[name]['key'];target.parent.mkdir(exist_ok=True)
            with target.open('xb') as stream:stream.write(raw_values[name])
        deadline()
        probe=finalize_pixel_descriptor(trace_id=directory.name,sample_id=sample_id,origin=origin,partition=partition,
            frame_mask=batch['frame_mask'].tolist(),frame_times_s=batch['frame_times_s'].tolist(),
            prepared_duration_s=prepared_duration_s,target_index=target_index,records=[records[n] for n in TENSOR_NAMES],
            source_sha256=source_pin,elapsed_seconds=time.monotonic()-started,max_seconds=max_seconds,state_guards=guards)
        metadata=canonical_json(probe)+b'\n'
        with (directory/'probe.json').open('xb') as stream:stream.write(metadata)
        deadline();manifest=canonical_json(manifest_for_pixel_probe(probe,metadata))+b'\n'
        with (directory/'manifest.json').open('xb') as stream:stream.write(manifest)
        return dict(status='supplied_visual_pixel_gradient_candidate_saved_not_numeric_quality_or_parent_verified',
            directory=str(directory.resolve()),manifest_sha256=hashlib.sha256(manifest).hexdigest(),
            reported_forward_attempts=forwards,reported_input_backward_attempts=backwards,
            exact_forward_gate_accepted=True,raw_bytes=sum(len(v) for v in raw_values.values()),
            numerical_quality_verified=False,trained_parent_bound=False,execution_authorized=False)
    except Exception as error:
        if not directory.exists():directory.mkdir(parents=True)
        failure=dict(schema_version=1,at=datetime.now(timezone.utc).isoformat(),status='failed_incomplete_no_complete_manifest',
            error_type=type(error).__name__,error=str(error),sample_id=sample_id,target_index=target_index,
            reported_forward_attempts=forwards,reported_input_backward_attempts=backwards,
            exact_forward_gate_accepted=gate_accepted,observations=observations,
            training_flags_restored=all(m.training==flag for m,flag in training_flags),
            rng_preserved=torch.equal(rng_before,torch.random.get_rng_state()),
            backbone_frozen_after=model.backbone_frozen,partial_state_guards=guards,
            same_request_automatic_retry_allowed=False,source_sha256=source_pin,trained_parent_bound=False)
        with (directory/'failure.json').open('x',encoding='utf-8') as stream:json.dump(failure,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')
        raise
