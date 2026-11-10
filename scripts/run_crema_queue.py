"""Run one fixed CREMA-D V002/V004 queue fold from generic pretrained weights.

This entry deliberately accepts only the original reviewed configurations and
folds 1..4. V004 reuses its previously measured execution shape; it does not run
the throughput probe again. Fitting and the single independent test retain the
normal runner's complete reporting and source/protocol snapshots.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

os.environ.setdefault("HF_HOME", "/root/autodl-tmp/ser-cache/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avemotion.reporting import record_run


# Keep the reviewed specification independent of the caller's config file, so
# editing that file cannot silently introduce a different experiment/seed.
_MODEL = {
    "branch": "visual", "variant": "v1",
    "pretrained_name": "openai/clip-vit-base-patch16",
    "revision": "57c216476eefef5ab752ec549e440a49ae4ae5f3",
    "freeze_backbone": True, "unfreeze_last_n": 0,
    "temporal_dim": 256, "temporal_layers": 1, "temporal_heads": 4,
    "position_scale": 10.0, "dropout": 0.2, "sample_rate": 16000,
    "local_files_only": True,
}
_TRAINING = {
    "batch_size": 8, "accumulation_steps": 4, "epochs": 30, "patience": 8,
    "num_workers": 0, "backbone_lr": 0.000005, "head_lr": 0.0001,
    "layer_mix_lr": 0.001, "weight_decay": 0.001, "warmup_fraction": 0.1,
    "label_smoothing": 0.1, "gradient_clip": 1.0, "precision": "bf16",
    "selection_metric": "uar", "cache_visual_features": True,
}
_NAMES = {
    "V002": "crema_v002_temporal_cached",
    "V004": "crema_v004_temporal_ft2",
}
_V004_EXECUTION = {
    "batch_size": 16, "accumulation_steps": 2, "num_workers": 4,
    "persistent_workers": True, "prefetch_factor": 2,
}


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def selected_config(experiment, config, fold):
    """Reject any experiment drift before applying the fixed execution settings."""
    if experiment not in _NAMES:
        raise ValueError("The fixed queue accepts only V002 or V004")
    if type(fold) is not int or fold not in (1, 2, 3, 4):
        raise ValueError("The fixed queue accepts folds 1..4; completed fold 0 is excluded")
    expected = {
        "schema_version": 1, "experiment_name": _NAMES[experiment],
        "dataset": "crema", "seed": 2026,
        "model": deepcopy(_MODEL), "training": deepcopy(_TRAINING),
    }
    if experiment == "V004":
        expected["model"].update(freeze_backbone=False, unfreeze_last_n=2)
        expected["training"]["cache_visual_features"] = False
    # JSON comparison also distinguishes booleans from integers (True != seed 1).
    canonical = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if canonical(config) != canonical(expected):
        raise ValueError(f"Fixed {experiment} config/seed/model mismatch; use the original reviewed config")
    selected = deepcopy(config)
    if experiment == "V004":
        selected["training"].update(_V004_EXECUTION)
    return selected


def _sample_resources(phase):
    record = {"time_unix": time.time(), "phase": phase}
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4, check=True)
        record["gpu_util_memory_mib_total_mib_power_w"] = result.stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        record["gpu_monitor_error_type"] = type(error).__name__
    try:
        for name in ("memory.current", "memory.max"):
            path = Path("/sys/fs/cgroup") / name
            if path.is_file():
                record[name] = path.read_text().strip()
        status = Path("/proc/self/status")
        if status.is_file():
            record["process_memory"] = [
                line for line in status.read_text().splitlines()
                if line.startswith(("VmRSS:", "VmHWM:"))]
    except OSError as error:
        record["process_monitor_error_type"] = type(error).__name__
    return record


class ResourceMonitor:
    """A joined, closed 5-second telemetry stream before the run can complete."""
    interval_seconds = 5

    def __init__(self, path):
        self.path = Path(path)
        self.phase = "preflight"
        self.closed = False
        self._stop = threading.Event()
        self._thread = None
        self._stream = None
        self._error = None
        self._samples = 0

    def __enter__(self):
        self._stream = self.path.open("x", encoding="utf-8", buffering=1)
        self._thread = threading.Thread(target=self._run, name="crema-resource-monitor", daemon=True)
        try:
            self._thread.start()
        except BaseException:
            self._stream.close()
            raise
        return self

    def _run(self):
        try:
            next_sample = time.monotonic()
            while not self._stop.is_set():
                self._stream.write(json.dumps(_sample_resources(self.phase), allow_nan=False) + "\n")
                self._samples += 1
                next_sample += self.interval_seconds
                self._stop.wait(max(0, next_sample - time.monotonic()))
        except BaseException as error:
            self._error = error

    def close(self):
        self._stop.set()
        self._thread.join(timeout=10)
        if self._thread.is_alive():
            raise RuntimeError("Resource monitor did not terminate; snapshot must not be frozen")
        self._stream.close()
        self.closed = True
        _write_json(self.path.with_name("telemetry_receipt.json"), {
            "closed": True, "thread_terminated": True, "samples": self._samples,
            "interval_seconds": self.interval_seconds, "finished_at_unix": time.time(),
            "status": "failed" if self._error else "closed",
            "error_type": type(self._error).__name__ if self._error else None,
        })
        if self._error:
            raise RuntimeError("Resource monitor failed; snapshot must not be frozen") from self._error

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def _load_runtime():
    # Validate the fixed queue before importing/allocating the large model stack.
    import torch
    from avemotion import train as runner
    return torch, runner


@record_run
def run_queue(experiment, config_path, manifest_path, split_path, fold, output_dir):
    """Fresh fit, then exactly one test; leave all failed output in place."""
    out = Path(output_dir)
    config_bytes = Path(config_path).read_bytes()
    original = json.loads(config_bytes.decode("utf-8"))
    config = selected_config(experiment, original, fold)
    _write_json(out / "requested_config.json", original)
    _write_json(out / "config.json", config)
    changes = {key: {"original": original["training"].get(key), "selected": value}
               for key, value in config["training"].items()
               if original["training"].get(key) != value}
    receipt = {
        "experiment": experiment, "experiment_name": config["experiment_name"],
        "dataset": "crema", "modality": "visual", "seed": 2026, "fold": fold,
        "execution_selection": "reused prior measured shape, not new benchmark",
        "shape_source": "previous V004 measured execution" if experiment == "V004" else "original V002 cached configuration",
        "benchmark_performed": False, "execution_changes": changes,
        "effective_batch_size": config["training"]["batch_size"] * config["training"]["accumulation_steps"],
        "initialization": "generic pretrained weights, freshly loaded for this fold",
        "config_file_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "model_selection": "validation only; one independent test after successful fit",
        "checkpoint_kind": "best.pt is a selection checkpoint; optimizer/RNG state is not saved",
    }
    _write_json(out / "execution_receipt.json", receipt)
    print(json.dumps({"event": "queue_configuration", **receipt}), flush=True)
    torch, runner = _load_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the fixed CREMA-D queue")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The fixed CREMA-D configuration requires CUDA bfloat16 support")
    with ResourceMonitor(out / "runtime_resources.jsonl") as monitor:
        monitor.phase = "fit"
        # No init_from: each fold loads its own generic pretrained backbone.
        fitted = runner.run_training(config, manifest_path, split_path, fold, out / "fit", "cuda")
        if fitted.get("test_evaluated") is not False:
            raise RuntimeError("Fit must finish without evaluating test")
        gc.collect()
        torch.cuda.empty_cache()
        monitor.phase = "test"
        tested = runner.test_checkpoint(out / "fit" / "best.pt", manifest_path, split_path, out / "test", "cuda")
        monitor.phase = "finalize"
    # The top-level completed status/metrics are published only after joining and
    # closing telemetry. The archive controller can then freeze this run safely.
    if not monitor.closed:
        raise RuntimeError("Resource monitor is not closed; snapshot must not be frozen")
    result = {
        "purpose": "pretrained-branch-training", "experiment": experiment, "fold": fold,
        "config": config, "fit_summary": fitted, "test_result": tested,
        "checkpoint": str(out / "fit" / "best.pt"),
        "model_selection": receipt["model_selection"], "telemetry_closed": True,
        "execution_receipt": "execution_receipt.json",
    }
    _write_json(out / "metrics.json", result)
    print(f"{experiment} fold {fold}: fit and independent test completed; telemetry closed; ready for classified archive", flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=tuple(_NAMES), required=True)
    for key in ("config", "manifest", "splits", "output"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--fold", type=int, choices=(1, 2, 3, 4), required=True)
    args = parser.parse_args(argv)
    return run_queue(args.experiment, args.config, args.manifest, args.splits, args.fold, args.output)


if __name__ == "__main__":
    main()
