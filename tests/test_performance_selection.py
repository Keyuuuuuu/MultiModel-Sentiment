from copy import deepcopy
import pytest
from avemotion.performance import select_execution
from avemotion.train import make_loader


def test_throughput_selects_safe_batch_and_preserves_small_shape_for_tiny_gains():
    rows = [dict(status='ok', batch_size=b, num_workers=w, samples_per_second=s,
                 peak_reserved_bytes=m, total_cuda_bytes=100) for b,w,s,m in
            [(8,0,10,30),(8,4,15,30),(16,4,15.4,45),(32,4,30,90)]]
    assert select_execution(rows)['batch_size'] == 8
    rows[-1]['peak_reserved_bytes'] = 70
    assert select_execution(rows)['batch_size'] == 32
    with pytest.raises(RuntimeError): select_execution([dict(status='oom')])


def test_loader_default_and_persistent_worker_options():
    # Inspect construction only: no datasets/media or child processes are opened.
    cfg = dict(batch_size=8, num_workers=0, persistent_workers=True, prefetch_factor=2)
    loader = make_loader([], 'visual', cfg, False, 2026)
    assert loader.num_workers == 0 and loader.prefetch_factor is None
    cfg['num_workers'] = 2
    loader = make_loader([], 'visual', cfg, False, 2026)
    assert loader.persistent_workers and loader.prefetch_factor == 2
