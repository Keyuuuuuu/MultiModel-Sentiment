"""One source-pinned real audio case from an existing verified CPU reference.

No downloads, model training, test data or GPU execution. A new reference is a
separate prerequisite. This worker runs the three declared grids and, only if
their saved quality/role checks pass, the five actual control forwards.
"""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    __package__='analysis.interpretability'
from . import power8_cpu_admission as cpu
PILOT_SHA256='f1639bae6b0a95339009efdfa77a1fdbb06ae98dbc888b5a86ea314c5285e304'
QUALITY_SHA256='65e80ee4ee16a7ffc362d68ef098c756331cb12baa0da9bd101f6f87291c2091'
METHOD=dict(method='reparameterized_integrated_gradients',parameterization='alpha_equals_t_power',power=8,
    steps=[32,64,128],model_gradient_precision='fp32',accumulation_precision='fp64',quality_policy_sha256=QUALITY_SHA256)

def validate_request(plan):
    if plan.get('schema_version')!=1:raise ValueError('One explicit CPU case request required')
    cpu._identity(plan.get('binding',{}),plan.get('fold'),plan.get('partition'),plan.get('sample_id'))
    if (type(plan.get('hard_worker_seconds')) is not int or not 1<=plan['hard_worker_seconds']<=630
            or plan.get('cooperative_stage_seconds')!=120):raise ValueError('Fixed finite CPU stage/session limits required')
    for key in ['manifest','splits','reference_directory','cohort_directory','window_policy','case_output_directory']:
        if not isinstance(plan.get(key),str) or not plan[key]:raise ValueError('Explicit local '+key+' required')
    locator=plan.get('prepared_locator')
    if (not isinstance(locator,dict) or set(locator)!={'sample_id','prepared_path','source_audio_path'}
            or locator['sample_id']!=plan['sample_id'] or not all(isinstance(v,str) and v for v in locator.values())):
        raise ValueError('One exact prepared-input/original-audio locator required')
    output=Path(plan['case_output_directory']).resolve()
    if not output.is_relative_to(cpu.ROOT/'artifacts/interpretability'):raise ValueError('Independent analysis output required')
    if output.exists():raise FileExistsError('Never overwrite or resume an uncertain case directory')
    recipe=plan.get('input_recipe',{});method=plan.get('attribution',{});execution=plan.get('execution',{})
    classes=['ang','hap','neu','sad'];target=recipe.get('fixed_truth_index')
    if (plan.get('mode')!='real_pilot' or plan.get('window_policy_sha256')!=PILOT_SHA256
            or plan.get('model_source_sha256')!=cpu._sha(cpu.ROOT/'src/avemotion/models.py')
            or recipe.get('expected_sample_id')!=plan['sample_id'] or type(target) is not int or not 0<=target<4
            or recipe.get('fixed_truth_class')!=classes[target] or type(recipe.get('valid_samples')) is not int
            or recipe['valid_samples']<9600 or recipe.get('sample_rate')!=16000
            or any(method.get(k)!=v for k,v in METHOD.items())
            or execution.get('maximum_forward_counts')!={'reference':1,'attribution':454,'controls':5,'total':460}
            or execution.get('paid_or_GPU_or_training_actions') is not False):
        raise ValueError('Existing binding scientific plan/source/input/truth/grid/count contract required')
    return plan

def worker(request_path):
    request_path=Path(request_path).resolve()
    handshake=cpu.receive_power8_cpu_handshake()
    raw=cpu._read(handshake['admission_path'])
    if raw['request_sha256']!=cpu._sha(request_path) or raw['producer_sha256']!=cpu._sha(__file__):
        raise ValueError('Worker request/source differs from the supervisor pinned bytes')
    plan=validate_request(cpu._read(request_path))
    cpu.verify_power8_cpu_admission(handshake['admission_path'],expected_sha256=handshake['admission_sha256'],
        phase='before_generation',binding=plan['binding'],fold=plan['fold'],partition=plan['partition'],sample_id=plan['sample_id'])
    # Torch import/startup is inside the independently enforced wall-clock limit.
    import torch
    torch.set_num_threads(1)
    from . import capture_iemocap_audio as audio
    from .iemocap_power8 import run_iemocap_power8
    from .iemocap_power8_controls import run_iemocap_power8_controls
    from .power8_execution_binding import begin_power8_execution_binding
    case=begin_power8_execution_binding(plan['reference_directory'],plan['window_policy'],plan['case_output_directory'],
        mode='real_pilot',producer_source_path=Path(__file__),model_source_path=Path(audio.model_source.__file__),
        execution_plan_path=request_path,cohort_directory=plan['cohort_directory'],manifest=plan['manifest'],splits=plan['splits'],
        cpu_admission_path=handshake['admission_path'],expected_cpu_admission_sha256=handshake['admission_sha256'])
    if case.claim['parent_binding']!=plan['binding']:raise ValueError('Reference parent differs from the requested parent')
    target=case.claim['target_class']
    for steps in (32,64,128):
        method=dict(schema_version=1,plan_id=f'REAL_A000_POWER8_{steps}',partition=plan['partition'],branch='audio',
            sample_id=plan['sample_id'],target_class=target,score='target_logit',baseline_domain='zero_in_normalized_model_input',
            method='reparameterized_integrated_gradients',parameterization='alpha_equals_t_power',power=8,steps=steps,
            quadrature='trapezoid_in_t',model_gradient_precision='fp32',accumulation_precision='fp64',aggregation='signed_sum_over_non_time_input_axes')
        def produce_attribution(directory,on_model_ready):
            return run_iemocap_power8(plan['binding'],plan['manifest'],plan['splits'],fold=plan['fold'],partition=plan['partition'],
                sample_id=plan['sample_id'],reference_directory=plan['reference_directory'],plan=method,directory=directory,
                prepared_locator=plan['prepared_locator'],max_seconds=120,on_model_ready=on_model_ready)
        case.run_attribution(steps,produce_attribution)
    case.seal_role_plan()
    def produce_controls(directory,derived_plan,on_model_ready,before_forward,after_forward):
        return run_iemocap_power8_controls(plan['binding'],plan['manifest'],plan['splits'],fold=plan['fold'],partition=plan['partition'],
            sample_id=plan['sample_id'],reference_directory=plan['reference_directory'],derived_plan=derived_plan,directory=directory,
            prepared_locator=plan['prepared_locator'],max_seconds=120,cpu_admission_path=handshake['admission_path'],
            expected_cpu_admission_sha256=handshake['admission_sha256'],on_model_ready=on_model_ready,
            before_forward=before_forward,after_forward=after_forward)
    result=case.run_controls(produce_controls)
    print(json.dumps(dict(status=result['binding_report']['status'],case_directory=plan['case_output_directory'],
        expected_model_forwards=459,reference_is_separate_existing_prerequisite=True,real_pilot_execution_admitted=False,
        explanation_faithfulness_verified=False),ensure_ascii=False))

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',required=True)
    parser.add_argument('--power8-cpu-worker',action='store_true')
    parser.add_argument('--directory');parser.add_argument('--expected-producer-sha256');parser.add_argument('--expected-request-sha256')
    args=parser.parse_args(argv)
    if args.power8_cpu_worker:worker(args.request);return
    if not all([args.directory,args.expected_producer_sha256,args.expected_request_sha256]):parser.error('New session directory and both external SHA256 values required')
    validate_request(cpu._read(args.request))
    result=cpu.run_power8_cpu_producer(__file__,args.request,args.directory,expected_producer_sha256=args.expected_producer_sha256,
        expected_request_sha256=args.expected_request_sha256)
    print(json.dumps(result,ensure_ascii=False))
    if result['status']!='completed':raise SystemExit(1)

if __name__=='__main__':
    main()
