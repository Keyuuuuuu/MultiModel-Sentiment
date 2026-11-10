"""Scoped CPU math restriction for a separately registered paired-path probe.

This profile requests the MATH SDPA backend and disables only oneDNN's enabled
flag. It neither identifies the cause of a prior drift nor guarantees universal
determinism or numerical equivalence. Use in an isolated, single-thread worker.
"""
from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

PROFILE_ID='cpu_math_sdpa_mkldnn_disabled_v1'


def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot_cpu_math_backend_flags():
    """Read flags without writing either the new or legacy precision APIs."""
    return dict(torch_num_threads=torch.get_num_threads(),
        mkldnn_enabled=torch.backends.mkldnn.enabled,mkldnn_deterministic=torch.backends.mkldnn.deterministic,
        mkldnn_allow_tf32=torch.backends.mkldnn.allow_tf32,mkldnn_fp32_precision=torch.backends.mkldnn.fp32_precision,
        cudnn_enabled=torch.backends.cudnn.enabled,cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        cudnn_fp32_precision=torch.backends.cudnn.fp32_precision,
        cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        cuda_matmul_fp32_precision=torch.backends.cuda.matmul.fp32_precision,
        cuda_matmul_allow_fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        cuda_matmul_allow_bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        global_fp32_precision=torch.backends.fp32_precision,float32_matmul_precision=torch.get_float32_matmul_precision(),
        deterministic_algorithms_enabled=torch.are_deterministic_algorithms_enabled(),
        deterministic_algorithms_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        sdp_math_enabled=torch.backends.cuda.math_sdp_enabled(),sdp_flash_enabled=torch.backends.cuda.flash_sdp_enabled(),
        sdp_mem_efficient_enabled=torch.backends.cuda.mem_efficient_sdp_enabled(),sdp_cudnn_enabled=torch.backends.cuda.cudnn_sdp_enabled(),
        sdp_overrideable_enabled=bool(torch._C._get_overrideable_sdp_enabled()),
        math_sdp_allow_fp16_bf16_reduction=torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(),
        sdp_priority_order=list(torch._C._get_sdp_priority_order()))


@contextmanager
def controlled_cpu_math_profile():
    """Yield a mutable before/active/after record; flags restore on exceptions.

    Only mkldnn.enabled is assigned directly; sdpa_kernel owns restoration of
    the SDPA enabled flags. Deterministic, TF32 and precision APIs are observed
    without setters. Unrelated changes made by caller code are not silently
    described as restored: a post-context mismatch is recorded and rejected.
    """
    if torch.__version__.split('+')[0].split('.')[:2]!=['2','10'] or torch.version.cuda is not None:
        raise ValueError('This controlled profile is registered only for Torch 2.10 CPU builds')
    if torch.get_num_threads()!=1:raise ValueError('One CPU Torch thread required before entering the math profile')
    before=snapshot_cpu_math_backend_flags()
    record=dict(schema_version=1,profile_id=PROFILE_ID,torch_version=torch.__version__,device='cpu',
        source_sha256=_sha(__file__),torch_sdpa_context_source_sha256=_sha(inspect.getsourcefile(inspect.unwrap(sdpa_kernel))),
        python_contextmanager_wrapper_source_sha256=_sha(inspect.getsourcefile(sdpa_kernel)),
        before=before,active=None,after=None,restored=False,
        requested_sdpa_backend='SDPBackend.MATH',requested_mkldnn_enabled=False,
        deterministic_TF32_or_precision_flags_modified_by_profile=False,
        actual_model_attention_kernel_verified=False,prior_drift_cause_identified=False,
        universal_determinism_or_equivalence_claimed=False,
        scope='isolated_single_thread_CPU_process_global_backend_restriction_only')
    error=None
    try:
        torch.backends.mkldnn.enabled=False
        with sdpa_kernel(SDPBackend.MATH,set_priority=False):
            active=snapshot_cpu_math_backend_flags();record['active']=active
            allowed={'mkldnn_enabled','sdp_math_enabled','sdp_flash_enabled','sdp_mem_efficient_enabled','sdp_cudnn_enabled','sdp_overrideable_enabled'}
            if (active['mkldnn_enabled'] is not False or active['sdp_math_enabled'] is not True
                    or any(active[k] is not False for k in ['sdp_flash_enabled','sdp_mem_efficient_enabled','sdp_cudnn_enabled','sdp_overrideable_enabled'])
                    or any(active[k]!=before[k] for k in before if k not in allowed)):
                raise RuntimeError('Controlled CPU math profile changed an unregistered backend flag')
            yield record
    except BaseException as caught:
        error=caught;raise
    finally:
        torch.backends.mkldnn.enabled=before['mkldnn_enabled']
        record['after']=snapshot_cpu_math_backend_flags()
        record['restored']=record['after']==before
        record['body_error_type']=None if error is None else type(error).__name__
        if not record['restored'] and error is None:
            raise RuntimeError('Controlled CPU profile did not restore all observed flags; discard this isolated worker')


cpu_math_profile=controlled_cpu_math_profile
