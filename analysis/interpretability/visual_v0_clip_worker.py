"""Single synthetic CLIP materialization bootstrap, with zero neural forwards."""
import hashlib
import json
from pathlib import Path
import sys


def main():
    if len(sys.argv) != 3 or sys.argv[1] != '--worker':
        raise ValueError('New CLIP scope-only worker request required')
    if any(name in sys.modules for name in ('torch', 'numpy', 'transformers', 'avemotion.models')):
        raise ValueError('Heavy imports must follow the exact assigned Job handshake')
    from analysis.interpretability.visual_v0_clip_cpu_scope import validate_visual_v0_clip_handshake
    authorized = validate_visual_v0_clip_handshake(sys.argv[2])
    root = Path(__file__).resolve().parents[2]
    request = authorized['request']
    for name, pin in request['source_sha256'].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != pin:
            raise ValueError('Frozen source changed before CLIP mechanism import')
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from analysis.interpretability.visual_v0_mmap_parent import exercise_tiny_visual_v0_materializer
    from analysis.interpretability.visual_v0_mmap_contract import validate_materializer_report
    case = root / request['case_directory']
    case.parent.mkdir(parents=True, exist_ok=True)
    result = exercise_tiny_visual_v0_materializer(case, max_seconds=30)
    report = validate_materializer_report(json.loads((case / 'mechanism_report.json').read_bytes()))
    actual = report['materialization']
    policy = request['resource_policy']
    if (result['model_forwards'] != 0 or result['input_backwards'] != 0
        or result['CPU_fixture_branch_constructions'] != 1 or result['meta_branch_constructions'] != 1
        or result['torch_load_calls'] != 1 or actual['total_CLIP_backbone_constructions'] != 2
        or (actual['state_tensor_count'], actual['total_numel'], actual['total_bytes']) != (27, 8412, 33648)
        or report['checkpoint']['bytes'] > policy['maximum_checkpoint_bytes']):
        raise ValueError('Tiny materialization count, shape, file size or zero-forward bound differs')
    if any(hashlib.sha256((root / name).read_bytes()).hexdigest() != pin
           for name, pin in request['source_sha256'].items()):
        raise ValueError('Frozen source changed during CLIP mechanism exercise')
    print(json.dumps(dict(status='tiny_CLIP_materialization_complete_zero_forwards_not_trained_parent',
        result=result, torch_version=str(torch.__version__), maximum_torch_threads=torch.get_num_threads()),
        ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
