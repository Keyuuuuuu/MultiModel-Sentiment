"""One V004 job: train-only throughput probe, fresh fit, one test, closed telemetry."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

os.environ.setdefault('HF_HOME', '/root/autodl-tmp/ser-cache/huggingface')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('config', 'manifest', 'splits', 'output'):
        parser.add_argument('--'+key, required=True)
    parser.add_argument('--fold', type=int, required=True)
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists() and any(out.iterdir()): raise FileExistsError('Retain the previous output; no duplicate run')
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path(args.config).read_text())
    assert config['experiment_name'] == 'crema_v004_temporal_ft2' and args.fold == 0
    import torch
    from avemotion import train as runner
    from avemotion.performance import probe
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    stop = threading.Event(); phase = ['preflight']
    def monitor():
        with (out/'runtime_resources.jsonl').open('w', buffering=1) as stream:
            while not stop.is_set():
                record = dict(time_unix=time.time(), phase=phase[0])
                try:
                    result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,power.draw',
                                             '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=4, check=True)
                    record['gpu_util_memory_mib_total_mib_power_w'] = result.stdout.strip()
                    for name in ('memory.current', 'memory.max'):
                        path = Path('/sys/fs/cgroup')/name
                        if path.exists(): record[name] = path.read_text().strip()
                    record['process_memory'] = [l for l in Path('/proc/self/status').read_text().splitlines() if l.startswith(('VmRSS:', 'VmHWM:'))]
                except (OSError, subprocess.SubprocessError) as error:
                    record['monitor_error_type'] = type(error).__name__
                stream.write(json.dumps(record)+'\n'); stop.wait(5)
    thread = threading.Thread(target=monitor, daemon=True); thread.start()
    try:
        selected = probe(config, args.manifest, args.splits, args.fold, out/'preflight')
        # The probe model and optimizer are destroyed. run_training seeds and loads anew.
        phase[0] = 'fit'
        fitted = runner.run_training(selected, args.manifest, args.splits, args.fold, out/'fit', 'cuda')
        gc.collect(); torch.cuda.empty_cache(); phase[0] = 'test'
        tested = runner.test_checkpoint(out/'fit/best.pt', args.manifest, args.splits, out/'test', 'cuda')
        result = dict(purpose='pretrained-branch-training', config=selected, fit_summary=fitted,
                      test_result=tested, checkpoint=str(out/'fit/best.pt'),
                      model_selection='validation only; one independent test after fit; throughput uses train only')
        runner.write_json(out/'metrics.json', result)
    finally:
        stop.set(); thread.join(timeout=10)
        if thread.is_alive(): raise RuntimeError('Resource monitor did not terminate; snapshot must not be frozen')
    print('V004 fit and independent test completed; telemetry closed; ready for classified archive', flush=True)


if __name__ == '__main__':
    main()
