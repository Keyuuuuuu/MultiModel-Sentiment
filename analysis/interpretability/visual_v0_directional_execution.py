"""One new synthetic14-forward/1-backward visual directional experiment.

Only the Windows scope bootstrap may call this worker. It has no parent/media
loader. Normalized continuous patch perturbations are diagnostics, not edits to
original RGB bytes. Declared finite checks never certify a real trained model.
"""
from datetime import datetime,timezone
import hashlib,json,math,os
from pathlib import Path
import sys,time

import torch
from tests.visual_v0_pixel_fixture import make_pixel_fixture_model
from .visual_v0_pixel_probe import probe_visual_v0_pixel_gradient,_parameter_gradients_sha,_requires_sha
from .input_attribution import model_state_sha256,model_buffers_sha256
from .trace_recorder import _raw
from .visual_v0_directional_protocol import (
    load_visual_directional_policy,patch_rademacher_signs,normalized_channel_quantum,assess_visual_directional_points,
)
from .visual_v0_directional_readback import directional_readback_scope

ROOT=Path(__file__).resolve().parents[2]
WORK_PACKAGE='VISUAL-V0-DIRECTIONAL-ENGINEERING-001'

def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _require(value,message):
    if not value:raise ValueError(message)
def _write(path,value):
    with path.open('x',encoding='utf-8') as stream:json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')

def execute_synthetic_visual_directional(authorized):
    """Execute only the new fixture selected by the scope's closed request."""
    request=authorized['request'];handshake=authorized['handshake']
    _require(request['origin']=='synthetic_fixture' and request['fixture_id']=='visual_v0_arithmetic_v1',
        'Only fixed synthetic fixture accepted; no real parent entry point')
    _require(handshake['worker_pid']==os.getpid() and handshake['supervisor_pid']==os.getppid(),'Live handshake identity differs')
    case=ROOT/request['case_directory'];_require(not case.exists(),'Fresh immutable engineering case directory required')
    policy_path=ROOT/request['method_policy_path']
    policy=load_visual_directional_policy(policy_path,expected_sha256=request['method_policy_sha256'])
    for name,pin in request['source_sha256'].items():_require(_sha(ROOT/name)==pin,'Worker source differs before computation')
    torch.set_num_threads(1);started=time.monotonic();limit=request['resource_policy']['cooperative_worker_seconds']
    forwards=backwards=0;points=[];rows=[];point_logits=[];model=None
    def deadline():
        if time.monotonic()-started>=limit:raise TimeoutError('Cooperative visual directional budget exceeded')
    def source_check():
        for name,pin in request['source_sha256'].items():_require(_sha(ROOT/name)==pin,'Worker source changed')
    try:
        case.mkdir(parents=True)
        with (case/'method_policy.json').open('xb') as stream:stream.write(policy_path.read_bytes())
        # New input: two valid patterned frames; all bytes of the invalid frame
        # are negative zero so invalid-preservation is exercised, not assumed.
        checker=((torch.arange(224*224,dtype=torch.int64).reshape(224,224)%2)*2-1).float()/64
        frames=torch.empty(tuple(request['frame_shape']),dtype=torch.float32,device='cpu')
        frames[:,1].fill_(-0.)
        for t,mean in [(0,.0625),(2,.5625)]:
            frames[0,t,0]=mean+checker;frames[0,t,1]=.25-checker*(t+1);frames[0,t,2]=-.125+checker*(t+1)
        batch=dict(ids=[request['sample_id']],frames=frames,
            frame_mask=torch.tensor(request['frame_mask'],dtype=torch.bool,device='cpu'),
            frame_times_s=torch.tensor(request['frame_times_s'],dtype=torch.float32,device='cpu'),
            labels=torch.tensor([request['target_index']],dtype=torch.int64,device='cpu'))
        model=make_pixel_fixture_model();initial_flags=[(m,m.training) for m in model.modules()]
        rng_before=torch.random.get_rng_state().clone()
        initial_ids=list(batch['ids'])
        initial_input={name:_raw(batch[name]) for name in ('frames','frame_mask','frame_times_s','labels')}
        initial_layout={name:(list(batch[name].shape),batch[name].dtype) for name in initial_input}
        probe_result=probe_visual_v0_pixel_gradient(model,batch,case/'gradient_probe',partition='train',origin='synthetic_fixture',
            prepared_duration_s=request['prepared_duration_s'],target_index=request['target_index'],max_seconds=min(30.,limit-10.))
        forwards=probe_result['reported_forward_attempts'];backwards=probe_result['reported_input_backward_attempts']
        _require(forwards==2 and backwards==1,'New gradient probe call count differs')
        probe=json.loads((case/'gradient_probe/probe.json').read_bytes());records={row['name']:row for row in probe['records']}
        gradient_row=records['gradient/frames'];gradient_raw=(case/'gradient_probe'/gradient_row['key']).read_bytes()
        _require(hashlib.sha256(gradient_raw).hexdigest()==gradient_row['sha256'],'New saved gradient bytes differ')
        gradient=torch.frombuffer(bytearray(gradient_raw),dtype=torch.float32).reshape(batch['frames'].shape).double()
        mask=batch['frame_mask'];invalid_raw=_raw(batch['frames'][~mask])
        guards=dict(probe['state_guards']);(case/'points').mkdir()
        try:
            with torch.random.fork_rng(devices=[]),torch.no_grad(),torch.autocast('cpu',enabled=False):
                for module,_ in initial_flags:module.training=False
                for direction_index,seed in enumerate(policy['direction_seeds']):
                    bits=patch_rademacher_signs(seed,3)
                    signs=torch.tensor(list(bits),dtype=torch.float32,device='cpu').reshape(3,3,14,14)*2-1
                    direction=signs.repeat_interleave(16,2).repeat_interleave(16,3)
                    direction=direction*torch.tensor(normalized_channel_quantum(),dtype=torch.float32,device='cpu').reshape(1,3,1,1)
                    direction=direction.unsqueeze(0);direction[~mask]=0
                    nominal64=direction.double();nominal_l2=float(torch.linalg.vector_norm(nominal64))
                    for h in policy['h_values_raw_RGB_LSB']:
                        deadline();source_check()
                        offset=direction*h
                        plus=batch['frames'].clone();minus=batch['frames'].clone()
                        plus[mask]=batch['frames'][mask]+offset[mask]
                        minus[mask]=batch['frames'][mask]-offset[mask]
                        _require(_raw(plus[~mask])==invalid_raw and _raw(minus[~mask])==invalid_raw,
                            'Invalid frame bytes including negative zero must remain unchanged')
                        effective=(plus.double()-minus.double())/(2*h)
                        gdot=float((gradient*effective).sum());error_l2=float(torch.linalg.vector_norm(effective-nominal64))
                        pair=[]
                        for sign,value in [('plus',plus),('minus',minus)]:
                            raw=_raw(value);index=len(points);key=f'points/point_{index:04d}.bin'
                            with (case/key).open('xb') as stream:stream.write(raw)
                            point_batch=dict(batch,frames=value)
                            forwards+=1;logits=model(point_batch)['logits']
                            _require(logits.dtype==torch.float32 and tuple(logits.shape)==(1,4) and bool(torch.isfinite(logits).all()),
                                'Finite FP32 four-class point output required')
                            _require(model.backbone_frozen is True,'FD path changed frozen flag')
                            _require(set(point_batch)=={'ids','frames','frame_mask','frame_times_s','labels'}
                                and point_batch['ids']==initial_ids,'FD mutated point input identity')
                            point_value=point_batch['frames']
                            _require(point_value.device.type=='cpu' and point_value.dtype==torch.float32
                                and list(point_value.shape)==request['frame_shape'] and point_value.layout==torch.strided
                                and _raw(point_value)==raw,'FD mutated actual point input bytes/type/shape')
                            for name in ('frame_mask','frame_times_s','labels'):
                                shape,dtype=initial_layout[name];actual=point_batch[name]
                                _require(actual.device.type=='cpu' and actual.dtype==dtype and list(actual.shape)==shape
                                    and actual.layout==torch.strided and _raw(actual)==initial_input[name],
                                    'FD mutated point mask/time/label type/shape/bytes')
                            _require(set(batch)=={'ids','frames','frame_mask','frame_times_s','labels'} and batch['ids']==initial_ids,'FD mutated base identity')
                            for name,original in initial_input.items():
                                shape,dtype=initial_layout[name];value_now=batch[name]
                                _require(value_now.device.type=='cpu' and value_now.dtype==dtype and list(value_now.shape)==shape
                                    and value_now.layout==torch.strided and _raw(value_now)==original,'FD mutated base input type/shape/bytes')
                            record=dict(direction_index=direction_index,direction_seed=seed,h=h,sign=sign,key=key,
                                shape=list(value.shape),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
                            points.append(record);decoded=logits[0].tolist();point_logits.append(decoded)
                            pair.append((record,float(decoded[request['target_index']])))
                            deadline()
                        rows.append(dict(direction_index=direction_index,h=h,score_plus=pair[0][1],score_minus=pair[1][1],
                            gradient_dot_effective_direction=gdot,nominal_direction_l2=nominal_l2,effective_direction_error_l2=error_l2,
                            input_plus_sha256=pair[0][0]['sha256'],input_minus_sha256=pair[1][0]['sha256']))
        finally:
            for module,flag in initial_flags:module.training=flag
        guards.update(state_after_sha256=model_state_sha256(model,deadline),buffers_after_sha256=model_buffers_sha256(model,deadline),
            parameter_gradients_after_sha256=_parameter_gradients_sha(model,deadline),requires_grad_after_sha256=_requires_sha(model),
            rng_preserved=torch.equal(rng_before,torch.random.get_rng_state()),
            training_flags_restored=all(m.training==flag for m,flag in initial_flags),backbone_frozen_after=model.backbone_frozen)
        for name in ('state','buffers','parameter_gradients','requires_grad'):
            _require(guards[name+'_before_sha256']==guards[name+'_after_sha256'],'Full14-step model state or gradient flags changed')
        _require(all(guards[k] is True for k in ['rng_preserved','training_flags_restored','backbone_frozen_before','backbone_frozen_after']),
            'Full14-step flags/RNG were not preserved')
        _require(forwards==model.backbone.calls==14 and backwards==1 and len(points)==12 and len(rows)==6,'Finite directional call/point count differs')
        assessment=assess_visual_directional_points(rows,policy)
        source_check();deadline()
        report=dict(schema_version=1,work_package=WORK_PACKAGE,origin='synthetic_fixture',sample_id=request['sample_id'],
            target_index=request['target_index'],target_class=request['target_class'],policy_sha256=request['method_policy_sha256'],
            gradient_probe_manifest_sha256=probe_result['manifest_sha256'],points=points,rows=rows,assessment=assessment,
            source_sha256=request['source_sha256'],model_forward_calls=forwards,input_backward_calls=backwards,scope=directional_readback_scope())
        _write(case/'directional_report.json',report)
        _write(case/'worker_metadata.json',dict(schema_version=1,fixture_id=request['fixture_id'],worker_pid=os.getpid(),parent_pid=os.getppid(),
            request_sha256=handshake['request_sha256'],actual_backbone_call_counter=model.backbone.calls,
            torch_version=torch.__version__,python_version=sys.version,device='cpu',torch_num_threads=torch.get_num_threads(),
            state_guards=guards,point_logits=point_logits,source_checks_after=True,trained_parent_bound=False,execution_authorized=False))
        files={}
        for path in sorted(case.rglob('*')):
            if path.is_file():files[path.relative_to(case).as_posix()]=dict(bytes=path.stat().st_size,sha256=_sha(path))
        _require(sum(row['bytes'] for row in files.values())<=256*1024*1024,'Finite synthetic output-byte bound exceeded')
        _write(case/'manifest.json',dict(schema_version=1,files=files))
        print(json.dumps(dict(status='new_synthetic_directional_measurements_saved',case_manifest_sha256=_sha(case/'manifest.json'),
            model_forwards=forwards,input_backwards=backwards,actual_backbone_calls=model.backbone.calls,
            assessment=assessment,trained_parent_bound=False,real_visual_numeric_admission=False)),flush=True)
    except BaseException as error:
        base_failure=case/'gradient_probe/failure.json'
        if forwards==0 and base_failure.is_file():
            partial=json.loads(base_failure.read_bytes())
            forwards=partial.get('reported_forward_attempts');backwards=partial.get('reported_input_backward_attempts')
        elif forwards==0 and model is not None and model.backbone.calls:
            forwards=None;backwards=None
        if case.exists() and not (case/'worker_failure.json').exists():
            _write(case/'worker_failure.json',dict(schema_version=1,status='incomplete_no_accepted_manifest',
                error_type=type(error).__name__,error=str(error),reported_forward_attempts=forwards,reported_input_backward_attempts=backwards,
                actual_backbone_calls=None if model is None else model.backbone.calls,
                same_request_automatic_retry_allowed=False,trained_parent_bound=False))
        raise
