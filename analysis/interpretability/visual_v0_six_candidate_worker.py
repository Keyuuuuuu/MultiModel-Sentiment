"""Isolated stdlib-first bootstrap for the NEW two-stage loaded-parent scope."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _linked(path):
    return path.is_symlink() or bool(getattr(path, 'is_junction', lambda: False)())


def _no_heavy():
    return not any(n == p or n.startswith(p + '.') for n in sys.modules
                   for p in ('torch', 'numpy', 'transformers', 'avemotion.models'))


def _bootstrap(request_path):
    _require(sys.flags.isolated == 1 and sys.flags.no_site == 1 and sys.flags.dont_write_bytecode == 1
             and _no_heavy(), 'Isolated no-site/no-bytecode stdlib bootstrap required')
    entry = Path(__file__).absolute()
    root = entry.parents[2]
    _require(not _linked(entry) and not any(_linked(p) for p in entry.parents), 'Unlinked worker source required')
    path = Path(request_path).absolute()
    _require(path.is_file() and not _linked(path) and not any(_linked(p) for p in path.parents)
             and path.resolve().is_relative_to((root/'artifacts/interpretability').resolve())
             and 0 < path.stat().st_size <= 256*1024, 'Bounded original research request required')
    raw = path.read_bytes()
    expected = os.environ.get('VISUAL_V0_SIX_CANDIDATE_SCOPE_REQUEST_SHA256')
    _require(hashlib.sha256(raw).hexdigest() == expected, 'Initial external request SHA differs')
    def pairs(items):
        value = {}
        for key, item in items:
            _require(key not in value, 'Duplicate initial request keys refused')
            value[key] = item
        return value
    request = json.loads(raw, object_pairs_hook=pairs)
    sources = request.get('source_sha256')
    _require(type(sources) is dict and 1 <= len(sources) <= 64, 'Bounded frozen bootstrap source graph required')
    installed = {
        '.venv/Lib/site-packages/torch/__init__.py', '.venv/Lib/site-packages/torch/serialization.py',
        '.venv/Lib/site-packages/torch/nn/modules/module.py', '.venv/Lib/site-packages/numpy/__init__.py',
        '.venv/Lib/site-packages/transformers/__init__.py', '.venv/Lib/site-packages/transformers/activations.py',
        '.venv/Lib/site-packages/transformers/models/clip/configuration_clip.py',
        '.venv/Lib/site-packages/transformers/models/clip/modeling_clip.py',
        '.venv/Lib/site-packages/transformers/modeling_utils.py', '.venv/Lib/site-packages/transformers/configuration_utils.py',
    }
    required_bootstrap = {'analysis/interpretability/window_controls.py', 'analysis/interpretability/visual_v0_mmap_parent.py', 'analysis/interpretability/visual_v0_prepared_npz.py', 'analysis/interpretability/endpoint_cohort_cpu_scope.py', 'analysis/interpretability/windows_memory_job.py', 'analysis/interpretability/visual_v0_control_plan.py', 'analysis/interpretability/visual_v0_reference_capture.py', 'analysis/interpretability/visual_v0_loaded_parent_contract.py', 'analysis/interpretability/visual_v0_loaded_parent_execution.py', 'analysis/interpretability/visual_v0_rgb_export_readback.py', 'analysis/interpretability/visual_v0_pipeline_preflight.py', 'analysis/interpretability/visual_v0_trace_contract.py', 'analysis/interpretability/visual_v0_control_edit.py', 'src/avemotion/train.py', 'analysis/interpretability/visual_v0_pipeline_contract.py', 'analysis/interpretability/visual_v0_six_candidate_scope_contract.py', 'analysis/interpretability/visual_v0_control_comparison_contract.py', 'analysis/interpretability/visual_v0_control_execution.py', 'src/avemotion/datasets.py', 'analysis/interpretability/visual_v0_six_candidate_scope.py', 'analysis/interpretability/input_attribution.py', 'src/avemotion/__init__.py', 'analysis/interpretability/visual_v0_rgb_export_contract.py', 'src/avemotion/models.py', 'analysis/interpretability/visual_v0_parent_contract.py', 'analysis/interpretability/visual_v0_parent_files.py', 'analysis/interpretability/trace_recorder.py', 'analysis/interpretability/__init__.py', 'analysis/interpretability/visual_v0_checkpoint_contract.py', 'analysis/interpretability/visual_v0_six_candidate_worker.py', 'analysis/interpretability/visual_v0_clip_resource_inventory.py', 'analysis/interpretability/visual_v0_mmap_contract.py', 'analysis/interpretability/visual_v0_token_layout.py'} | installed | {'configs/interpretability_native_six_candidate_scope_v1.json'}
    _require(required_bootstrap <= set(sources), 'Complete frozen bootstrap closure required before project imports')
    _require(sources.get('analysis/interpretability/visual_v0_six_candidate_worker.py') == hashlib.sha256(entry.read_bytes()).hexdigest(),
             'Exact worker source pin required before project imports')
    total = 0
    for name, pin in sources.items():
        _require(type(name) is str and '\\' not in name and ':' not in name and not PurePosixPath(name).is_absolute()
                 and '..' not in PurePosixPath(name).parts, 'Unsafe bootstrap source locator')
        allowed = name in installed or (name.startswith(('analysis/interpretability/', 'src/avemotion/')) and name.endswith('.py'))
        allowed |= name.startswith('configs/interpretability_') and name.endswith('.json')
        source = root/name
        _require(allowed and source.is_file() and not _linked(source) and not any(_linked(p) for p in source.parents)
                 and source.resolve().is_relative_to(root.resolve()) and source.stat().st_size <= 1024**2, 'Finite unlinked allowed source required')
        total += source.stat().st_size
        _require(total <= 8*1024**2 and hashlib.sha256(source.read_bytes()).hexdigest() == pin, 'Bootstrap source bytes drifted')
    for name in (root, root/'src', root/'.venv/Lib/site-packages'):
        _require(name.is_dir() and not _linked(name) and not any(_linked(p) for p in name.parents), 'Unlinked explicit import root required')
        sys.path.append(str(name))
    return root


def main():
    _require(len(sys.argv) == 3 and sys.argv[1] == '--worker', 'Exact new worker argv required')
    root = _bootstrap(sys.argv[2])
    from analysis.interpretability import visual_v0_six_candidate_scope as scope
    from analysis.interpretability import visual_v0_six_candidate_scope_contract as contract
    context = scope.validate_worker_handshake(sys.argv[2])
    request = context['request']
    case = root/request['case_directory']
    directory = case.parent
    _require(directory.is_dir() and not case.exists(), 'New child case with existing supervisor directory required')
    scope.package_contract([root,root/'src',scope.SITE_PACKAGES])
    ready = scope.ready_value(request,context['request_sha256'],context['nonce'],os.getpid(),os.getppid())
    scope._write(directory/'worker_ready.pending.json',ready)
    _require(not (directory/'worker_ready.json').exists(), 'New ready publication required')
    (directory/'worker_ready.pending.json').rename(directory/'worker_ready.json')
    ready_sha = scope._sha(directory/'worker_ready.json')
    raw = sys.stdin.buffer.readline(16385)
    _require(raw.endswith(b'\n') and len(raw)<=16384, 'One bounded second after-ready permit required')
    permit = contract.validate_loaded_scope_permit(scope._json(raw),expected_request_sha256=context['request_sha256'],
        expected_nonce=context['nonce'],worker_pid=os.getpid(),supervisor_pid=os.getppid())
    _require(sys.stdin.buffer.read(1) == b'', 'Extra start lines refused before any action')
    permit_sha = hashlib.sha256(scope._canonical(permit)+b'\n').hexdigest()
    scope.active_worker_declaration(context)
    counts = dict(checkpoint_loads=0,meta_constructions=0,forward_attempts=0,input_backward_calls=0)
    result = None
    thread_settings = None
    try:
        if request['action'] == 'probe_only':
            _require(_no_heavy(), 'Probe cannot import any tensor/model runtime')
            case.mkdir(exist_ok=False)
            probe = dict(kind='isolated_new_CPU_worker_two_stage_protocol_probe_only',request_sha256=context['request_sha256'],
                nonce=context['nonce'],worker_pid=os.getpid(),supervisor_pid=os.getppid(),reported_counts=counts,
                heavy_runtime_imported=False,isolated=True,no_site=True,bytecode_writes_disabled=True,
                candidate_model_capacity_verified=False,trained_parent_bound=False,numeric_or_scientific_admission=False)
            scope._write(case/'probe_result.json',probe)
            scope._write(case/'manifest.json',dict(schema_version=1,files={'probe_result.json':dict(bytes=(case/'probe_result.json').stat().st_size,sha256=scope._sha(case/'probe_result.json'))}))
            result = dict(status='probe_only_complete_no_model_calls',case_manifest_sha256=scope._sha(case/'manifest.json'))
        else:
            # The new broker has assigned this exact worker and sent both gates.
            import torch
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            thread_settings = dict(intra_op=torch.get_num_threads(), inter_op=torch.get_num_interop_threads())
            _require(thread_settings == {'intra_op':1,'inter_op':1}, 'Actual intra/inter-op1 settings required')
            def candidate_worker_check():
                declaration = scope.active_worker_declaration(context)
                _require(torch.get_num_threads()==1 and torch.get_num_interop_threads()==1, 'Actual thread settings drifted')
                return declaration
            from analysis.interpretability.visual_v0_loaded_parent_execution import execute_visual_v0_loaded_parent
            pipeline = request['pipeline']
            result = execute_visual_v0_loaded_parent(root/pipeline['plan_path'],expected_plan_sha256=pipeline['plan_sha256'],
                roots=pipeline['roots'],bundle_root=pipeline['bundle_root'],new_directory=case,
                worker_check=candidate_worker_check,max_seconds=request['resource_policy']['cooperative_worker_seconds'])
            counts = {name:result['reported_counts'][name] for name in counts}
        scope.active_worker_declaration(context)
        if request['action']=='execute_candidate':
            thread_settings=dict(intra_op=torch.get_num_threads(),inter_op=torch.get_num_interop_threads())
            _require(thread_settings=={'intra_op':1,'inter_op':1},'Final actual thread settings differ')
        scope._request(Path(sys.argv[2]),context['request_sha256'])
        if request['action']=='probe_only':_require(_no_heavy(),'Probe imported a forbidden runtime')
        receipt=dict(schema_version=1,phase_id=request['phase_id'],status='completed',action=request['action'],
            request_sha256=context['request_sha256'],worker_pid=os.getpid(),supervisor_pid=os.getppid(),nonce=context['nonce'],
            profile_id=request['resource_policy']['profile_id'],ready_sha256=ready_sha,permit_sha256=permit_sha,
            source_before_after_equal=True,reported_counts=counts,heavy_runtime_imported=not _no_heavy(),
            torch_thread_settings=thread_settings,
            probe_job_does_not_measure_candidate_capacity=True,actual_parent_or_scientific_admission=False,result=result)
        scope._write(directory/'worker_receipt.json',receipt)
        print(json.dumps(dict(status='new_loaded_scope_worker_completed',action=request['action'],reported_counts=counts)),flush=True)
    except Exception as error:
        receipt=dict(schema_version=1,phase_id=request['phase_id'],status='failed',action=request['action'],
            request_sha256=context['request_sha256'],worker_pid=os.getpid(),supervisor_pid=os.getppid(),nonce=context['nonce'],
            profile_id=request['resource_policy']['profile_id'],ready_sha256=ready_sha,permit_sha256=permit_sha,
            reported_counts=counts if request['action']=='probe_only' else None,
            error_type=type(error).__name__,error=str(error)[:4096] or type(error).__name__,
            unknown_candidate_native_counts= request['action']=='execute_candidate')
        if not (directory/'worker_receipt.json').exists():scope._write(directory/'worker_receipt.json',receipt)
        raise


if __name__=='__main__':
    main()
