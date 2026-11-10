"""C010 folds 0..4: A0 with last-two-block fine tuning; one independent test."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_crema_queue import ResourceMonitor, _load_runtime, _write_json
from avemotion.reporting import record_run

CONFIG_SHA256 = "fd0b3ee904ae92219b9a89689a5c6a80372f327f46f8bbd122e22c3de9e80d46"
MANIFEST_SHA256 = "2fa4a4d7891c6394c4ec72c9ed580433a1d39a2fd6120696dfc1779f9a18d643"
SPLITS_SHA256 = "20bfc8b380736c1a181928bf11baca962b38e2c0ef6fad3a168820883db3df29"


def preflight(config_path, manifest_path, split_path, fold, resume_from=None):
    if type(fold) is not int or fold not in (0, 1, 2, 3, 4):
        raise ValueError("C010 accepts only remaining folds 0..4")
    for path, expected in ((config_path, CONFIG_SHA256), (manifest_path, MANIFEST_SHA256),
                           (split_path, SPLITS_SHA256)):
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError("C010 fixed config/protocol hash mismatch")
    if resume_from:
        source = Path(resume_from)
        if source.name != "last_resume.pt" or not source.is_file():
            raise ValueError("Resume requires a real last_resume.pt, never best.pt")
        if (source.parent.parent / "test").exists():
            raise ValueError("Parent already entered independent test; do not automatically retest")
    return json.loads(Path(config_path).read_text(encoding="utf-8"))


@record_run
def run_audio_fold(config_path, manifest_path, split_path, fold, output_dir, resume_from=None):
    config = preflight(config_path, manifest_path, split_path, fold, resume_from)
    out = Path(output_dir)
    _write_json(out / "config.json", config)
    _write_json(out / "execution_receipt.json", {
        "experiment_id": "C010", "seed": 2026, "fold": fold, "modality": "audio",
        "model": "A0_WavLM-Large_ft2", "config_sha256": CONFIG_SHA256,
        "effective_batch_size": 32, "execution_changes": {}, "benchmark_performed": False,
        "recovery": "atomic completed-epoch state; optimizer/scheduler/scaler/RNG/loader generators",
        "resume_from": str(resume_from) if resume_from else None,
        "initialization": "verified recovery" if resume_from else "generic pinned pretrained weights",
        "model_selection": "validation UAR only; one independent test after fit",
    })
    torch, runner = _load_runtime()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("C010 requires CUDA BF16")
    with ResourceMonitor(out / "runtime_resources.jsonl") as monitor:
        monitor.phase = "fit"
        fitted = runner.run_training(config, manifest_path, split_path, fold, out / "fit", "cuda",
                                     save_resume=True, resume_from=resume_from)
        if fitted.get("test_evaluated") is not False:
            raise RuntimeError("Fit must not evaluate test")
        gc.collect()
        torch.cuda.empty_cache()
        monitor.phase = "test"
        tested = runner.test_checkpoint(out / "fit/best.pt", manifest_path, split_path, out / "test", "cuda")
        monitor.phase = "finalize"
    if not monitor.closed:
        raise RuntimeError("Telemetry must close before archival")
    result = {"purpose": "pretrained-branch-training", "experiment": "C010", "fold": fold,
              "config": config, "fit_summary": fitted, "test_result": tested,
              "checkpoint": str(out / "fit/best.pt"), "telemetry_closed": True,
              "resume_checkpoint": str(out / "fit/last_resume.pt"),
              "model_selection": "validation only; one independent test", "execution_receipt": "execution_receipt.json"}
    _write_json(out / "metrics.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "manifest", "splits", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--fold", required=True, type=int, choices=(0, 1, 2, 3, 4))
    parser.add_argument("--resume-from")
    args = parser.parse_args(argv)
    return run_audio_fold(args.config, args.manifest, args.splits, args.fold, args.output, args.resume_from)


if __name__ == "__main__":
    main()
