"""Single-device training with validation-only selection and a separate test command.

This runner deliberately has no access to a test DataLoader during fitting.
It does not implement DDP, fusion or automatic sweeps. Opt-in recovery is
restricted to audio epoch boundaries with zero loader workers.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .datasets import EmotionDataset, collate_batch
from .manifest import read_manifest
from .metrics import classification_metrics
from .models import build_model
from .reporting import (record_run, snapshot_inputs, write_classification_report,
                        write_fit_report, write_predictions)
from .splits import validate_splits


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Fail on nondeterministic operations instead of silently claiming determinism.
    torch.use_deterministic_algorithms(True)


def seed_worker(_):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def environment():
    packages = {}
    for name in ("torch", "transformers", "numpy", "scipy", "soundfile", "opencv-python-headless", "matplotlib"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not installed"
    import platform
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": packages, "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "source_sha256": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}


def load_protocol(manifest_path, split_path, fold):
    records = read_manifest(manifest_path)
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    by_id = {r["sample_id"]: r for r in records}
    if isinstance(split.get("folds"), dict):
        fold_key = str(fold)
        if fold_key not in split["folds"]:
            raise ValueError(f"Unknown fold {fold} in dict splits")
        fold_spec = dict(split["folds"][fold_key])
        fold_spec.setdefault("fold", fold)
        return by_id, split, fold_spec
    if split["manifest_sha256"].lower() != sha256(manifest_path):
        raise ValueError("Manifest changed since split creation; regenerate/review protocol")
    validate_splits(records, split)
    selected = [f for f in split["folds"] if f["fold"] == fold]
    if len(selected) != 1:
        raise ValueError(f"Unknown or duplicate fold {fold}")
    return by_id, split, selected[0]


def check_prepared(records):
    """Check only requested train/val (or explicit test) media, not other partitions."""
    for r in records:
        p = Path(r["prepared_path"])
        if not p.is_file() or not r.get("prepared_sha256"):
            raise ValueError(f"Missing prepared data or digest: {r['sample_id']}")
        if sha256(p) != r["prepared_sha256"]:
            raise ValueError(f"Prepared data changed: {r['sample_id']}")


def make_loader(records, branch, cfg, training, seed, dataset=None):
    collate = collate_batch
    if dataset is None:
        dataset = EmotionDataset(records, modality=branch, training=training)
    else:
        from .visual_cache import collate_features
        collate = collate_features
    generator = torch.Generator().manual_seed(seed)
    workers = cfg.get("num_workers", 0)
    options = {"persistent_workers": bool(cfg.get("persistent_workers", False)),
               "prefetch_factor": cfg.get("prefetch_factor", 2)} if workers else {}
    return DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=training,
                      num_workers=cfg.get("num_workers", 0), collate_fn=collate,
                      worker_init_fn=seed_worker, generator=generator,
                      pin_memory=torch.cuda.is_available(), drop_last=False, **options)


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def autocast_context(device, precision):
    if precision not in ("fp32", "bf16", "fp16"):
        raise ValueError("precision must be fp32/bf16/fp16")
    if precision != "fp32" and device.type != "cuda":
        raise ValueError("This baseline enables mixed precision only on CUDA; CPU use fp32")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("GPU does not support bfloat16; use fp16 or fp32")
    return torch.autocast(device_type=device.type, enabled=precision != "fp32",
                          dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


@torch.no_grad()
def evaluate_model(model, loader, device, num_classes, precision="fp32"):
    model.eval()
    labels, preds, rows = [], [], []
    loss_sum = 0.0
    for raw in loader:
        batch = to_device(raw, device)
        with autocast_context(device, precision):
            logits = model(batch)["logits"]
        # Metrics/softmax use float32 even when the forward used AMP.
        logits = logits.float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite evaluation logits")
        loss_sum += nn.functional.cross_entropy(logits, batch["labels"], reduction="sum").item()
        probabilities = logits.softmax(-1).cpu().tolist()
        ys = batch["labels"].cpu().tolist()
        ps = logits.argmax(-1).cpu().tolist()
        labels.extend(ys)
        preds.extend(ps)
        rows.extend({"sample_id": sid, "label": y, "prediction": p, "probabilities": prob}
                    for sid, y, p, prob in zip(raw["ids"], ys, ps, probabilities))
    metrics = classification_metrics(labels, preds, num_classes)
    metrics["loss"] = loss_sum / len(labels)
    return metrics, rows


def train_epoch(model, loader, optimizer, scheduler, scaler, device, cfg):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss, seen, pending, steps, skipped = 0.0, 0, 0, 0, 0
    labels, predictions, num_classes = [], [], None
    accumulation = cfg["accumulation_steps"]
    for index, raw in enumerate(loader):
        batch = to_device(raw, device)
        with autocast_context(device, cfg["precision"]):
            logits = model(batch)["logits"]
            loss = nn.functional.cross_entropy(logits.float(), batch["labels"],
                                               label_smoothing=cfg["label_smoothing"], reduction="sum")
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        num_classes = logits.shape[-1]
        labels.extend(batch["labels"].detach().cpu().tolist())
        predictions.extend(logits.detach().argmax(-1).cpu().tolist())
        scaler.scale(loss).backward()
        n = len(raw["ids"])
        pending += n
        seen += n
        total_loss += loss.detach().item()
        if (index + 1) % accumulation == 0 or index + 1 == len(loader):
            scaler.unscale_(optimizer)
            # Exact sample mean including a short final accumulation group.
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.div_(pending)
            nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"],
                                     error_if_nonfinite=not scaler.is_enabled())
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
                steps += 1
            else:
                skipped += 1
            optimizer.zero_grad(set_to_none=True)
            pending = 0
        if (index + 1) % cfg.get("log_every_batches", 20) == 0 or index + 1 == len(loader):
            print(json.dumps({"event": "train_progress", "batch": index + 1, "batches": len(loader),
                              "samples": seen, "running_loss": total_loss / seen,
                              "optimizer_steps": steps, "amp_skipped_steps": skipped}), flush=True)
    metrics = classification_metrics(labels, predictions, num_classes)
    metrics.update(loss=total_loss / seen, samples=seen, optimizer_steps=steps, amp_skipped_steps=skipped)
    return metrics


def schedule(optimizer, steps, warmup_fraction):
    warmup = int(steps * warmup_fraction)
    def factor(i):
        if i < warmup:
            return (i + 1) / max(1, warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (i - warmup) / max(1, steps - warmup))))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def validate_config(config):
    m, t = config["model"], config["training"]
    if m["branch"] not in ("audio", "visual"):
        raise ValueError("Independent branches only")
    if m.get("backbone_type") == "mae_dfer":
        if not str(m.get("checkpoint_path", "")).strip():
            raise ValueError("Set checkpoint_path for MAE-DFER pretrained weights")
    else:
        revision = m.get("revision", "")
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("Pin the pretrained model to an audited 40-character commit SHA")
    for key in ("batch_size", "accumulation_steps", "epochs", "patience"):
        if not isinstance(t[key], int) or t[key] < 1:
            raise ValueError(f"Invalid {key}")
    if not isinstance(t.get("num_workers", 0), int) or t.get("num_workers", 0) < 0:
        raise ValueError("num_workers must be nonnegative")
    if not isinstance(t.get("prefetch_factor", 2), int) or t.get("prefetch_factor", 2) < 1:
        raise ValueError("prefetch_factor must be positive")
    if t["selection_metric"] not in ("uar", "macro_f1"):
        raise ValueError("Select once on validation UAR or macro F1")
    if not 0 <= t["label_smoothing"] < 1 or not 0 <= t["warmup_fraction"] < 1:
        raise ValueError("Invalid smoothing/warmup")
    if not isinstance(t.get("log_every_batches", 20), int) or t.get("log_every_batches", 20) < 1:
        raise ValueError("log_every_batches must be a positive integer")
    if t.get("cache_visual_features", False) and (m["branch"] != "visual" or
            not m.get("freeze_backbone", True) or m.get("unfreeze_last_n", 0)):
        raise ValueError("Visual feature cache requires a completely frozen visual backbone")


@record_run
def run_training(config, manifest_path, split_path, fold, output_dir, device="cpu",
                 init_from=None, model_factory=build_model, save_resume=False, resume_from=None):
    validate_config(config)
    if resume_from and not save_resume:
        raise ValueError("resume_from requires save_resume=True")
    if save_resume and (init_from or config["model"]["branch"] != "audio"
                        or config["training"].get("num_workers", 0)):
        raise ValueError("Recovery requires generic audio and num_workers=0")
    out = Path(output_dir)
    write_json(out / "config.json", config)
    snapshot_inputs(out, manifest_path, split_path)
    print(json.dumps({"event": "configuration", "fold": fold, "device": device, "config": config}), flush=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(device)
    seed_everything(config["seed"])
    by_id, split, parts = load_protocol(manifest_path, split_path, fold)
    if config["dataset"] != {r["dataset"] for r in by_id.values()}.pop():
        raise ValueError("Config dataset and manifest disagree")
    training = config["training"]
    # Test IDs remain in protocol metadata; test media are neither opened nor scored here.
    train_records = [by_id[x] for x in parts["train"]]
    val_records = [by_id[x] for x in parts["val"]]
    check_prepared(train_records + val_records)
    branch = config["model"]["branch"]
    train_loader = make_loader(train_records, branch, training, True, config["seed"])
    val_loader = make_loader(val_records, branch, training, False, config["seed"])
    metadata = {"config": config, "manifest_sha256": sha256(manifest_path),
                "split_sha256": sha256(split_path), "fold": fold, "classes": split["classes"],
                "environment": environment(), "initialization": "generic pretrained weights",
                "protocol": split["protocol"], "group_assignments": parts["group_assignments"],
                "train_samples": len(train_records), "val_samples": len(val_records),
                "training_metric_mode": "online predictions during optimization with augmentation/dropout; smoothed loss",
                "validation_metric_mode": "eval mode; plain cross entropy"}
    write_json(out / "metadata.json", metadata)
    write_json(out / "environment.json", metadata["environment"])
    print(json.dumps({"event": "metadata", "metadata": metadata}), flush=True)
    model = model_factory(config["model"], len(split["classes"]))
    if init_from:
        ckpt = torch.load(init_from, map_location="cpu", weights_only=True)
        source = ckpt["metadata"]
        for key in ("manifest_sha256", "split_sha256", "fold", "classes"):
            if source[key] != metadata[key]:
                raise ValueError(f"Initialization checkpoint protocol mismatch: {key}")
        allowed = {"freeze_backbone", "unfreeze_last_n", "local_files_only"}
        old_model = {k: v for k, v in source["config"]["model"].items() if k not in allowed}
        new_model = {k: v for k, v in config["model"].items() if k not in allowed}
        if old_model != new_model:
            raise ValueError("Initialization checkpoint model topology/settings differ; only freeze policy may change")
        model.load_state_dict(ckpt["state_dict"], strict=True)
        metadata["initialization"] = {"checkpoint": str(Path(init_from).resolve()), "sha256": sha256(init_from)}
    model.to(device)
    if training.get("cache_visual_features", False):
        from .visual_cache import build_visual_cache
        receipts = {}
        train_dataset, receipts["train"] = build_visual_cache(
            model, train_records, device, training["precision"], True, training["batch_size"], config["seed"])
        val_dataset, receipts["val"] = build_visual_cache(
            model, val_records, device, training["precision"], False, training["batch_size"], config["seed"])
        train_loader = make_loader(train_records, branch, training, True, config["seed"], train_dataset)
        val_loader = make_loader(val_records, branch, training, False, config["seed"], val_dataset)
        metadata["visual_feature_cache"] = receipts
        write_json(out / "visual_feature_cache_receipt.json", receipts)
    metadata["parameters"] = {"total": sum(p.numel() for p in model.parameters()),
                               "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    (out / "model.txt").write_text(str(model) + "\n", encoding="utf-8")
    groups = model.optimizer_groups(backbone_lr=training["backbone_lr"], head_lr=training["head_lr"],
                                     layer_mix_lr=training["layer_mix_lr"], weight_decay=training["weight_decay"])
    optimizer = torch.optim.AdamW(groups)
    sched = schedule(optimizer, math.ceil(len(train_loader) / training["accumulation_steps"]) * training["epochs"],
                     training["warmup_fraction"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and training["precision"] == "fp16")
    write_json(out / "metadata.json", metadata)
    best, stale, best_epoch = -math.inf, 0, -1
    history, best_val_metrics, best_val_rows = [], None, None
    recovery, best_mutable, start_epoch = None, None, 0
    if save_resume:
        from .training_recovery import FrozenAudioRecovery, PartialAudioRecovery, preserve_parent_evidence
        recovery_class = FrozenAudioRecovery if config["model"].get("freeze_backbone") else PartialAudioRecovery
        recovery = recovery_class(model, optimizer, sched, scaler, train_loader, val_loader, metadata, device)
        if resume_from:
            saved = recovery.restore(resume_from)
            preserve_parent_evidence(out, resume_from)
            start_epoch, history = saved["epoch"], saved["history"]
            best, stale, best_epoch = saved["best"], saved["stale"], saved["best_epoch"]
            best_val_metrics, best_val_rows = saved["best_val_metrics"], saved["best_val_rows"]
            best_mutable = saved["best_mutable"]
            metadata["resume"] = {"source": str(Path(resume_from).resolve()), "sha256": sha256(resume_from),
                                  "completed_epoch": start_epoch, "scope": "epoch boundary; previous attempt retained"}
            write_json(out / "metadata.json", metadata)
            (out / "epochs.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in history), encoding="utf-8")
            torch.save({"state_dict": recovery.full_state(best_mutable), "metadata": metadata,
                        "epoch": best_epoch, "val_metrics": best_val_metrics}, out / "best.pt")
            # Keep a valid recovery file even when the parent already reached early stopping.
            recovery.save(out / "last_resume.pt", saved)
            print(json.dumps({"event": "resume_loaded", **metadata["resume"]}), flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start_epoch, training["epochs"]):
        if stale >= training["patience"]:
            break
        print(json.dumps({"event": "epoch_start", "epoch": epoch + 1, "epochs": training["epochs"]}), flush=True)
        start = time.perf_counter()
        train_metrics = train_epoch(model, train_loader, optimizer, sched, scaler, device, training)
        val_metrics, val_rows = evaluate_model(model, val_loader, device, len(split["classes"]), training["precision"])
        value = val_metrics[training["selection_metric"]]
        improved = value > best
        log = {"epoch": epoch + 1, "train": train_metrics, "val": val_metrics,
               "seconds": time.perf_counter() - start, "lr": [g["lr"] for g in optimizer.param_groups],
               "selected": improved}
        history.append(log)
        with (out / "epochs.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(log, allow_nan=False) + "\n")
        print(json.dumps({"event": "epoch_complete", **log}), flush=True)
        if improved:
            best, stale, best_epoch = value, 0, epoch + 1
            best_val_metrics, best_val_rows = val_metrics, val_rows
            # CPU tensor checkpoint; optimizer state intentionally omitted (not a resume checkpoint).
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "metadata": metadata, "epoch": best_epoch, "val_metrics": val_metrics}, out / "best.pt")
            if recovery:
                best_mutable = recovery.mutable_state()
        else:
            stale += 1
        if recovery:
            recovery.save(out / "last_resume.pt", {"epoch": epoch + 1, "history": history,
                          "best": best, "stale": stale, "best_epoch": best_epoch,
                          "best_val_metrics": best_val_metrics, "best_val_rows": best_val_rows,
                          "best_mutable": best_mutable})
            print(json.dumps({"event": "resume_saved", "completed_epoch": epoch + 1,
                              "path": "last_resume.pt", "backbone_sha256": recovery.backbone_sha256}), flush=True)
        if stale >= training["patience"]:
            print(json.dumps({"event": "early_stopping", "epoch": epoch + 1, "stale_epochs": stale}), flush=True)
            break
    result = {"best_epoch": best_epoch, "selection_metric": training["selection_metric"],
              "best_validation_value": best, "epochs_completed": len(history),
              "test_evaluated": False, "checkpoint_sha256": sha256(out / "best.pt"),
              "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
    write_json(out / "fit_summary.json", result)
    write_fit_report(out, history, result)
    validation_dir = out / "best_validation"
    write_classification_report(validation_dir, best_val_metrics, split["classes"],
                                f"Validation fold {fold}, selected epoch {best_epoch}")
    write_json(validation_dir / "metrics.json", {"fold": fold, "epoch": best_epoch,
                                                "classes": split["classes"], "metrics": best_val_metrics})
    write_predictions(validation_dir / "predictions.csv", best_val_rows, split["classes"])
    return result


@record_run
def test_checkpoint(checkpoint, manifest_path, split_path, output_dir, device="cpu", model_factory=build_model,
                    precision=None):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta = ckpt["metadata"]
    config = meta["config"]
    validate_config(config)
    out = Path(output_dir)
    snapshot_inputs(out, manifest_path, split_path)
    write_json(out / "config.json", config)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed_everything(config["seed"])
    eval_precision = precision or config["training"]["precision"]
    by_id, split, parts = load_protocol(manifest_path, split_path, meta["fold"])
    if meta["manifest_sha256"] != sha256(manifest_path) or meta["split_sha256"] != sha256(split_path):
        raise ValueError("Checkpoint and test protocol differ")
    if meta["classes"] != split["classes"]:
        raise ValueError("Checkpoint class order differs")
    records = [by_id[x] for x in parts["test"]]
    check_prepared(records)
    model = model_factory(config["model"], len(split["classes"]))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)
    loader = make_loader(records, config["model"]["branch"], config["training"], False, config["seed"])
    metrics, rows = evaluate_model(model, loader, torch.device(device), len(split["classes"]), eval_precision)
    out.mkdir(parents=True, exist_ok=True)
    result = {"fold": meta["fold"], "seed": config["seed"], "classes": split["classes"],
              "checkpoint_sha256": sha256(checkpoint), "manifest_sha256": sha256(manifest_path),
              "split_sha256": sha256(split_path), "config": config, "metrics": metrics,
              "evaluation_precision": eval_precision, "evaluation_environment": environment()}
    write_json(out / "metrics.json", result)
    write_json(out / "environment.json", result["evaluation_environment"])
    write_predictions(out / "predictions.csv", rows, split["classes"])
    write_classification_report(out, metrics, split["classes"],
                                f"Test fold {meta['fold']}, selected epoch {ckpt['epoch']}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("--config", required=True)
    fit.add_argument("--fold", required=True, type=int)
    fit.add_argument("--init-from", default=None)
    test = sub.add_parser("test")
    test.add_argument("--checkpoint", required=True)
    test.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default=None)
    for p in (fit, test):
        p.add_argument("--manifest", required=True)
        p.add_argument("--splits", required=True)
        p.add_argument("--output", required=True)
        p.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "fit":
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        result = run_training(config, args.manifest, args.splits, args.fold, args.output,
                              args.device, init_from=args.init_from)
    else:
        result = test_checkpoint(args.checkpoint, args.manifest, args.splits, args.output, args.device,
                                 precision=args.precision)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
