"""One fixed-class normalized-audio gradient with no model-sized snapshots.

This is an unassessed finite resource/gradient-path probe. It cannot authenticate
a trained parent or stand in for IG, ranking, controls, or a complete real case.
Source/reference provenance belongs to the independently supervised caller.
"""
from datetime import datetime,timezone
import hashlib
import inspect
import json
import math
from pathlib import Path
import time

import torch

from . import input_attribution as ia
from .trace_recorder import canonical,sha,_raw

WORK_PACKAGE='FIXED-TARGET-GRADIENT-PROBE-001'
CLASSES=['ang','hap','neu','sad']
POLICY_PATH=Path(__file__).resolve().parents[2]/'configs/interpretability_forward_equivalence_v1.json'

def _write(path,value):
    with Path(path).open('xb') as stream:stream.write(canonical(value)+b'\n')
def _tensor_sha(value):return hashlib.sha256(_raw(value)).hexdigest()
def _stamp(value):
    try:version=value._version
    except RuntimeError:version=None
    return dict(object_id=id(value),data_ptr=value.data_ptr(),version=version,dtype=str(value.dtype),shape=list(value.shape),device=str(value.device))
def _parameter_guards(model):
    return {name:dict(**_stamp(value),requires_grad=value.requires_grad,grad=None if value.grad is None else dict(**_stamp(value.grad),sha256=_tensor_sha(value.grad)))
        for name,value in model.named_parameters()}
def _model_identity(model,check):
    return dict(model_state_sha256=ia.model_state_sha256(model,check),model_buffers_sha256=ia.model_buffers_sha256(model,check),
        model_computation_sha256=ia.model_computation_sha256(model,check))

def _validate(model,batch,target,reference,max_seconds):
    if type(target) is not int or not 0<=target<4:raise ValueError('Fixed four-class target_index 0..3 required')
    if type(max_seconds) not in (int,float) or not math.isfinite(max_seconds) or not 0<max_seconds<=120:
        raise ValueError('Finite cooperative probe cutoff at most 120 seconds required')
    if torch.get_num_threads()!=1:raise ValueError('One CPU Torch thread required')
    if (not isinstance(batch,dict) or not {'audio','audio_mask'}<=set(batch)
            or set(batch)-{'audio','audio_mask','labels','ids'}):raise ValueError('One actual standalone audio batch required')
    audio,mask=batch['audio'],batch['audio_mask']
    if (not isinstance(audio,torch.Tensor) or audio.dtype!=torch.float32 or audio.device.type!='cpu'
            or audio.ndim!=2 or audio.shape[0]!=1 or not 400<=audio.shape[1]<=48000 or not torch.isfinite(audio).all()
            or not isinstance(mask,torch.Tensor) or mask.dtype!=torch.bool or mask.device.type!='cpu' or mask.shape!=audio.shape or not mask.any()):
        raise ValueError('Finite FP32 CPU [1,L] audio and aligned nonempty bool mask required')
    valid=int(mask.sum())
    if not mask[0,:valid].all() or mask[0,valid:].any() or torch.count_nonzero(audio[~mask]):
        raise ValueError('Valid audio must be a prefix and padding input must be exactly zero')
    if 'labels' in batch and (not isinstance(batch['labels'],torch.Tensor) or batch['labels'].device.type!='cpu'
            or batch['labels'].dtype!=torch.long or batch['labels'].shape!=(1,) or not 0<=int(batch['labels'][0])<4):
        raise ValueError('Optional true label must be one CPU int64 four-class index')
    if 'ids' in batch and (not isinstance(batch['ids'],list) or len(batch['ids'])!=1 or not isinstance(batch['ids'][0],str) or not batch['ids'][0]):
        raise ValueError('Optional ids must name exactly one sample')
    if (not isinstance(reference,torch.Tensor) or reference.dtype!=torch.float32 or reference.device.type!='cpu'
            or reference.shape!=(1,4) or not torch.isfinite(reference).all()):raise ValueError('Saved finite CPU FP32 [1,4] reference logits required')
    if getattr(model,'variant',None)!='a0' or getattr(model,'sample_rate',None)!=16000 or type(getattr(model,'backbone_frozen',None)) is not bool:
        raise ValueError('Standalone A0/16k model with boolean backbone_frozen required')
    parameters=list(model.parameters())
    if not parameters or any(value.requires_grad or value.device.type!='cpu' or value.dtype!=torch.float32 or value.is_inference() for value in parameters):
        raise ValueError('Frozen ordinary non-inference CPU FP32 parameters required; do not clone inference weights here')
    if any(value.device.type!='cpu' or value.is_floating_point() and value.dtype!=torch.float32 for value in model.buffers()):
        raise ValueError('CPU buffers with FP32 floating values required')


def run_fixed_target_gradient_probe(model,batch,*,target_index,reference_logits,directory,max_seconds=120):
    """One differentiable forward, then at most one input-only autograd call.

    The full-class saved-reference gate precedes backward. State is guarded by
    streaming hashes and tensor/grad identities and versions, not weight clones.
    If a model mutates its state, the error is recorded and the caller must
    discard that model; this probe cannot restore mutated weight bytes.
    """
    started=time.monotonic();_validate(model,batch,target_index,reference_logits,max_seconds)
    directory=Path(directory)
    if directory.exists():raise FileExistsError('Never reuse a probe directory')
    policy_bytes=POLICY_PATH.read_bytes();policy=json.loads(policy_bytes)
    if policy!=ia.FORWARD_EQUIVALENCE_POLICY:raise ValueError('Only the existing fixed 002 forward-equivalence policy is accepted')
    def check():
        if time.monotonic()-started>=max_seconds:raise TimeoutError('Original cooperative gradient-probe deadline exceeded')
    def threads():
        if torch.get_num_threads()!=1:raise ValueError('CPU thread contract changed during the probe')
    directory.mkdir(parents=True)
    training=[(name,module,module.training) for name,module in model.named_modules()]
    module_ids={name:id(module) for name,module,_ in training}
    backbone=model.backbone_frozen
    before_guards=None;identity=None;after_identity=None;before_buffers=None
    forward_count=0;backward_count=0;backward_attempts=0;gate=None;error=None;guard_errors=[];tensors={}
    forward_seconds=0.;backward_seconds=0.;fingerprint_before_seconds=0.;fingerprint_after_seconds=0.
    grad_values={name:value.grad for name,value in model.named_parameters()}
    status='failed';input_tensor_identity={k:_tensor_sha(value) for k,value in batch.items() if isinstance(value,torch.Tensor)}
    try:
        check();before_guards=_parameter_guards(model);before_buffers={name:_stamp(v) for name,v in model.named_buffers()}
        fingerprint_started=time.monotonic()
        try:identity=_model_identity(model,check)
        finally:fingerprint_before_seconds=time.monotonic()-fingerprint_started
        with torch.inference_mode(False):
            inputs={k:value.detach().clone() if isinstance(value,torch.Tensor) else list(value) for k,value in batch.items()}
            x=inputs['audio'].detach().clone().requires_grad_(True);inputs['audio']=x
            reference=reference_logits.detach().clone()
        saved_inputs={k:value.detach().clone() for k,value in inputs.items() if isinstance(value,torch.Tensor)}
        ia._save_npz(directory/'inputs.npz',{**saved_inputs,'reference_logits':reference})
        (directory/'forward_equivalence_policy.json').write_bytes(policy_bytes)
        implementation=inspect.getsourcefile(type(model))
        _write(directory/'execution_claim.json',dict(schema_version=1,work_package=WORK_PACKAGE,created_at=datetime.now(timezone.utc).isoformat(),
            classes=CLASSES,fixed_target_index=target_index,fixed_target_class=CLASSES[target_index],method='single_input_gradient_and_gradient_x_input',
            model_identity='provided_model_unverified',actual_trained_parent_bound=False,partition_verified=False,
            source_sha256=sha(__file__),input_attribution_source_sha256=sha(ia.__file__),
            model_implementation_sha256=sha(implementation) if implementation else None,model_type=type(model).__name__,**identity,
            original_training_flags={name:flag for name,_,flag in training},original_backbone_frozen=backbone,
            input_tensor_sha256=input_tensor_identity,ids=batch.get('ids'),device='cpu',precision='fp32',torch_threads=1,
            torch_version=torch.__version__,forward_equivalence_policy_sha256=sha(POLICY_PATH),maximum_forward_count=1,
            maximum_input_gradient_calls=1,max_seconds=max_seconds,deadline_kind='cooperative_checks_not_native_operator_interrupt',
            execution_training=False,temporary_backbone_frozen=False,
            entire_weight_snapshot_cloned=False,parent_provenance_authenticated=False))
        model.eval();model.backbone_frozen=False
        with torch.inference_mode(False),torch.enable_grad(),torch.autocast('cpu',enabled=False):
            threads();check();forward_count+=1
            forward_started=time.monotonic()
            try:output=model(inputs)
            finally:forward_seconds=time.monotonic()-forward_started
            logits=output['logits']
            if logits.shape!=(1,4) or logits.dtype!=torch.float32 or logits.device.type!='cpu' or not torch.isfinite(logits).all():
                raise ValueError('One finite CPU FP32 four-class differentiable output required')
            if any(_tensor_sha(inputs[k])!=_tensor_sha(value) for k,value in saved_inputs.items()):
                raise ValueError('Model mutated an input or mask during the probe')
            tensors.update(differentiable_logits=logits.detach(),reference_logits=reference)
            gate,reference_prob,differentiable_prob=ia._forward_gate(reference,logits,policy)
            tensors.update(reference_probabilities=reference_prob,differentiable_probabilities=differentiable_prob)
            _write(directory/'forward_observation.json',dict(total_forward_count=forward_count,logits=logits.detach()[0].tolist(),
                fixed_target_index=target_index,fixed_target_class=CLASSES[target_index],forward_equivalence_gate=gate))
            if gate['accepted']:
                threads();check();backward_attempts+=1
                backward_started=time.monotonic()
                try:raw_gradient,=torch.autograd.grad(logits[0,target_index],x,create_graph=False,retain_graph=False,allow_unused=False)
                finally:backward_seconds=time.monotonic()-backward_started
                backward_count+=1
                tensors['raw_input_gradient']=raw_gradient.detach()
                if raw_gradient.dtype!=torch.float32 or raw_gradient.shape!=x.shape or not torch.isfinite(raw_gradient).all():
                    raise ValueError('Finite FP32 raw input gradient required')
                masked=raw_gradient.detach().masked_fill(~inputs['audio_mask'],0)
                product=masked*saved_inputs['audio']
                if not torch.isfinite(product).all():raise ValueError('Nonfinite signed gradient-times-input')
                tensors.update(raw_input_gradient=raw_gradient.detach(),masked_input_gradient=masked,gradient_x_input=product)
                status='complete'
            else:status='inconclusive_forward_path_drift'
            check()
    except BaseException as caught:
        error=caught;status='failed'
    finally:
        # Restore the requested flags before any potentially slow hash checks.
        model.backbone_frozen=backbone
        for _name,module,flag in training:module.training=flag
        try:
            threads();check()
            if module_ids!={name:id(module) for name,module in model.named_modules()}:guard_errors.append('module_identity_changed')
            if before_guards is not None and _parameter_guards(model)!=before_guards:guard_errors.append('parameter_tensor_version_requires_grad_or_grad_changed')
            if before_buffers is not None and {name:_stamp(value) for name,value in model.named_buffers()}!=before_buffers:guard_errors.append('buffer_tensor_identity_or_version_changed')
            if identity is not None:
                fingerprint_started=time.monotonic()
                try:after_identity=_model_identity(model,check)
                finally:fingerprint_after_seconds=time.monotonic()-fingerprint_started
                if after_identity!=identity:guard_errors.append('model_state_buffers_or_computation_changed')
            if input_tensor_identity!={k:_tensor_sha(value) for k,value in batch.items() if isinstance(value,torch.Tensor)}:
                guard_errors.append('caller_input_changed')
        except BaseException as guard_error:guard_errors.append(type(guard_error).__name__+': '+str(guard_error))
        if guard_errors:
            status='failed'
            if error is None:error=ValueError('Model state integrity guard failed: '+'; '.join(guard_errors))
        # autograd.grad does not touch parameter .grad. Restore an original grad
        # object if user model code replaced it; in-place mutations remain an
        # explicit integrity failure and require discarding the owned model.
        for name,value in model.named_parameters():
            if name in grad_values and value.grad is not grad_values[name]:value.grad=grad_values[name]
        if tensors:ia._save_npz(directory/'probe_arrays.npz',tensors)
        raw=tensors.get('raw_input_gradient');mask=batch['audio_mask'];padding=None if raw is None else raw[~mask]
        raw_finite=raw is not None and bool(torch.isfinite(raw).all());gxi=tensors.get('gradient_x_input')
        elapsed=time.monotonic()-started
        report=dict(schema_version=1,work_package=WORK_PACKAGE,status=status,scientific_status='numerically_unassessed_probe',
            fixed_target_index=target_index,fixed_target_class=CLASSES[target_index],total_forward_count=forward_count,
            gradient_backward_attempt_count=backward_attempts,gradient_backward_count=backward_count,
            gradient_generated=raw is not None,gradient_valid_for_probe=status=='complete',forward_equivalence_gate=gate,
            finite_input_gradient=raw_finite,
            original_training_flags_restored=all(module.training is flag for _,module,flag in training),
            backbone_frozen_restored=model.backbone_frozen is backbone,model_integrity_guard_errors=guard_errors,
            model_state_before=identity,model_state_after=after_identity,entire_weight_snapshot_cloned=False,
            parameter_requires_grad_changed_by_probe=False,parameter_grad_accumulated_by_probe=False,
            model_integrity_verified=identity is not None and after_identity is not None and not guard_errors,
            raw_gradient_padding_retained=raw is not None,display_gradient_padding_masked_to_zero='masked_input_gradient' in tensors,
            raw_padding_nonzero=None if padding is None else int(torch.count_nonzero(padding)),
            raw_padding_nonfinite=None if padding is None else int((~torch.isfinite(padding)).sum()),
            raw_padding_max_abs=None if padding is None or not torch.isfinite(padding).all() else (float(padding.abs().max()) if padding.numel() else 0.),
            raw_gradient_L1=None if not raw_finite else float(raw.detach().double().abs().sum()),
            signed_gradient_x_input_sum=None if gxi is None or not torch.isfinite(gxi).all() else float(gxi.double().sum()),
            target_equals_saved_true_label=None if 'labels' not in batch else target_index==int(batch['labels'][0]),
            model_identity='provided_model_unverified',actual_trained_parent_bound=False,parent_provenance_authenticated=False,
            rng_state_preservation='not_assessed_not_claimed_isolated_worker_probe',
            ranking_eligible=False,IG_computed=False,controls_executed=False,explanation_faithfulness_verified=False,formal_method_proven=False,
            forward_seconds=forward_seconds,input_backward_seconds=backward_seconds,
            fingerprint_before_seconds=fingerprint_before_seconds,fingerprint_after_seconds=fingerprint_after_seconds,
            fingerprint_total_seconds=fingerprint_before_seconds+fingerprint_after_seconds,
            non_forward_backward_fingerprint_seconds=max(0.,elapsed-forward_seconds-backward_seconds-fingerprint_before_seconds-fingerprint_after_seconds),
            elapsed_seconds=elapsed,error=None if error is None else dict(type=type(error).__name__,message=str(error)),
            no_same_directory_retry=True,weights_mutation_cannot_be_restored_without_snapshot=True)
        _write(directory/'report.json',report)
        manifest=dict(schema_version=1,files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(directory.iterdir()) if p.is_file()})
        _write(directory/'manifest.json',manifest)
    if error is not None:raise error
    return dict(report=report,tensors=tensors,directory=str(directory.resolve()),manifest_sha256=sha(directory/'manifest.json'))
