"""Stdlib-only bootstrap; new Job/PID handshake before every heavy import."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

def main():
    if len(sys.argv)!=3 or sys.argv[1]!='--worker':raise ValueError('New scope-only request invocation required')
    if any(name in sys.modules for name in ('torch','numpy','transformers')):raise ValueError('Heavy import before handshake')
    from analysis.interpretability.visual_v0_controls_cpu_scope import validate_visual_v0_controls_handshake
    authorized=validate_visual_v0_controls_handshake(sys.argv[2])
    root=Path(__file__).resolve().parents[2];request=authorized['request'];pins=request['source_sha256']
    def check_sources():
        for name,pin in pins.items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=pin:raise ValueError('Pinned source drift: '+name)
    check_sources()
    from analysis.interpretability.visual_v0_controls_cpu_scope import _prepared_inputs
    payloads,plan=_prepared_inputs(request)
    policy=json.loads((root/request['method_policy_path']).read_bytes())
    if (policy['maximum_model_forwards']!=6 or policy['maximum_input_backward_calls']!=0
        or policy['sample_id']!=plan['inputs']['sample_id'] or policy['target_index']!=plan['inputs']['label_index']
        or policy['conditions']!=[row['name'] for row in plan['conditions']]):
        raise ValueError('New method/profile/plan differ before heavy imports')
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from tests.visual_v0_six_condition_fixture import make_six_condition_fixture
    from analysis.interpretability.visual_v0_control_execution import execute_visual_v0_controls
    case=root/request['case_directory'];model=None;started=time.monotonic()
    metadata=case.parent/'worker_execution_R1.json'
    def save(value):
        with metadata.open('x',encoding='utf-8',newline='\n') as stream:
            json.dump(value,stream,ensure_ascii=False,indent=2);stream.write('\n')
    try:
        model,batch=make_six_condition_fixture(payloads['input_file'],plan)
        result=execute_visual_v0_controls(model,batch,plan,case,partition='train',origin='synthetic_fixture',
            prepared_duration_s=2.,max_seconds=request['resource_policy']['cooperative_worker_seconds'],
            max_total_bytes=request['resource_policy']['maximum_output_bytes'])
        check_sources()
        if model.backbone.calls!=6:raise ValueError('Exactly six actual backbone calls required')
        value=dict(status='new_six_condition_fixture_completed_engineering_only',
            request_sha256=authorized['handshake']['request_sha256'],worker_pid=os.getpid(),parent_pid=os.getppid(),
            actual_backbone_call_counter=model.backbone.calls,input_backwards=0,
            case_manifest_sha256=hashlib.sha256((case/'manifest.json').read_bytes()).hexdigest(),
            elapsed_worker_seconds=time.monotonic()-started,torch_version=torch.__version__,torch_threads=torch.get_num_threads(),
            execution_result=result,source_checks_after=True,trained_parent_bound=False,real_visual_numeric_admission=False,
            no_GPU_remote_download_training_or_paid_actions=True)
        save(value);print(json.dumps(value,ensure_ascii=False),flush=True)
    except BaseException as error:
        save(dict(status='failed_new_six_condition_fixture_no_automatic_retry',error_type=type(error).__name__,error=str(error),
            actual_backbone_calls=None if model is None else model.backbone.calls,input_backwards=0,
            request_sha256=authorized['handshake']['request_sha256'],worker_pid=os.getpid(),trained_parent_bound=False))
        raise

if __name__=='__main__':main()
