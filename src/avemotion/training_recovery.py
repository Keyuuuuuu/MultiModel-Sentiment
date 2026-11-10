"""Atomic epoch-boundary recovery for frozen/last-N audio, with zero workers.

The immutable backbone prefix is reconstructed from the pinned revision and
hashed. Mutable heads and unfrozen blocks are duplicated in last_resume.pt.
This is separate from the standalone inference/selection file best.pt.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import shutil

import numpy as np
import torch


def cpu_copy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_copy(v) for v in value)
    return value


def frozen_digest(model, mutable_names=frozenset()):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.backbone.state_dict().items()):
        if "backbone." + name in mutable_names:
            continue
        tensor = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def preserve_parent_evidence(out, resume_path):
    """Retain the interrupted text history and previous resume ancestry."""
    parent = Path(resume_path).resolve().parent
    destination = Path(out) / "resume_parent"
    destination.mkdir()
    receipts = []
    sources = [parent / name for name in ("run.log", "run_status.json", "epochs.jsonl", "metadata.json")]
    sources += list((parent / "resume_parent").rglob("*")) if (parent / "resume_parent").is_dir() else []
    for source in sources:
        if not source.is_file() or source.suffix not in (".log", ".json", ".jsonl"):
            continue
        relative = source.relative_to(parent)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        before = hashlib.sha256(source.read_bytes()).hexdigest()
        shutil.copyfile(source, target)
        if before != hashlib.sha256(source.read_bytes()).hexdigest() or before != hashlib.sha256(target.read_bytes()).hexdigest():
            raise ValueError("Parent evidence changed during recovery snapshot")
        receipts.append({"source": str(relative), "sha256": before, "bytes": target.stat().st_size})
    (destination / "evidence_manifest.json").write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")


class FrozenAudioRecovery:
    kind = "frozen-audio-epoch-boundary-v1"

    def __init__(self, model, optimizer, scheduler, scaler, train_loader, val_loader, metadata, device):
        config = metadata["config"]
        if (config["model"]["branch"] != "audio" or not config["model"].get("freeze_backbone")
                or config["model"].get("unfreeze_last_n", 0) or config["training"].get("num_workers", 0)
                or any(p.requires_grad for p in model.backbone.parameters())):
            raise ValueError("Recovery requires frozen audio backbone and num_workers=0")
        if metadata["initialization"] != "generic pretrained weights":
            raise ValueError("Recovery cannot be combined with init_from")
        self.model, self.optimizer, self.scheduler, self.scaler = model, optimizer, scheduler, scaler
        self.loaders = (train_loader, val_loader)
        self.device = torch.device(device)
        self.backbone_sha256 = frozen_digest(model)
        environment = metadata["environment"]
        self.identity = {k: metadata[k] for k in ("config", "manifest_sha256", "split_sha256", "fold", "classes")}
        self.identity["runtime"] = {k: environment[k] for k in ("packages", "cuda_runtime", "gpu", "source_sha256")}
        self.identity["device_type"] = self.device.type
        self.names = set(model.state_dict()) - {"backbone." + k for k in model.backbone.state_dict()}

    def mutable_state(self):
        return {k: cpu_copy(v) for k, v in self.model.state_dict().items() if k in self.names}

    def full_state(self, mutable):
        if set(mutable) != self.names:
            raise ValueError("Recovery mutable parameter names differ")
        return {k: mutable[k] if k in mutable else v.detach().cpu()
                for k, v in self.model.state_dict().items()}

    def save(self, path, training_state):
        self.validate_policy()
        numpy_state = np.random.get_state()
        state = {
            "kind": self.kind, "identity": self.identity, "backbone_sha256": self.backbone_sha256,
            "mutable_state": self.mutable_state(), "optimizer": cpu_copy(self.optimizer.state_dict()),
            "scheduler": cpu_copy(self.scheduler.state_dict()), "scaler": cpu_copy(self.scaler.state_dict()),
            "training_state": cpu_copy(training_state),
            "rng": {"python": random.getstate(), "numpy": [numpy_state[0], numpy_state[1].tolist(),
                    int(numpy_state[2]), int(numpy_state[3]), float(numpy_state[4])],
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else [],
                    "loaders": [loader.generator.get_state() for loader in self.loaders]},
        }
        path = Path(path)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)

    def validate_policy(self):
        if self.model.backbone.training or any(p.requires_grad for p in self.model.backbone.parameters()):
            raise RuntimeError("Frozen backbone policy changed during training")

    def restore(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("kind") != self.kind or state.get("identity") != self.identity:
            raise ValueError("Resume config/protocol/source/runtime identity differs")
        if state.get("backbone_sha256") != self.backbone_sha256:
            raise ValueError("Resume pretrained backbone bytes differ")
        saved = state["training_state"]
        history = saved["history"]
        if ([row["epoch"] for row in history] != list(range(1, saved["epoch"] + 1))
                or not 1 <= saved["best_epoch"] <= saved["epoch"]
                or saved["epoch"] > self.identity["config"]["training"]["epochs"]):
            raise ValueError("Resume epoch/history invalid")
        self.model.load_state_dict(self.full_state(state["mutable_state"]), strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        rng = state["rng"]
        random.setstate(rng["python"])
        ns = rng["numpy"]
        np.random.set_state((ns[0], np.array(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
        torch.set_rng_state(rng["torch"])
        if self.device.type == "cuda":
            if len(rng["cuda"]) != torch.cuda.device_count():
                raise ValueError("Resume CUDA device count differs")
            torch.cuda.set_rng_state_all(rng["cuda"])
        for loader, generator_state in zip(self.loaders, rng["loaders"], strict=True):
            loader.generator.set_state(generator_state)
        return saved


class PartialAudioRecovery(FrozenAudioRecovery):
    """Save the unfrozen suffix too; reconstruct and hash only immutable bytes.

    The configured last N encoder blocks are the only trainable backbone
    modules. FrozenAudioRecovery and its existing on-disk format stay unchanged.
    Worker processes and warm starts remain outside this recovery contract.
    """

    kind = "partial-audio-epoch-boundary-v1"

    def __init__(self, model, optimizer, scheduler, scaler, train_loader, val_loader, metadata, device):
        config = metadata["config"]
        count = config["model"].get("unfreeze_last_n", 0)
        layers = model.backbone.encoder.layers
        if (config["model"]["branch"] != "audio" or config["model"].get("freeze_backbone", True)
                or type(count) is not int or not 1 <= count <= len(layers)
                or config["training"].get("num_workers", 0)):
            raise ValueError("Partial recovery requires last-N audio fine tuning and num_workers=0")
        if metadata["initialization"] != "generic pretrained weights":
            raise ValueError("Recovery cannot be combined with init_from")
        prefixes = tuple(f"backbone.encoder.layers.{i}." for i in range(len(layers) - count, len(layers)))
        self.trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
        expected = {n for n, _ in model.named_parameters() if not n.startswith("backbone.") or n.startswith(prefixes)}
        if self.trainable_names != expected:
            raise ValueError("Actual trainability differs from configured audio suffix")
        self.names = {n for n in model.state_dict() if not n.startswith("backbone.") or n.startswith(prefixes)}
        self.model, self.optimizer, self.scheduler, self.scaler = model, optimizer, scheduler, scaler
        self.loaders, self.device = (train_loader, val_loader), torch.device(device)
        self.backbone_sha256 = frozen_digest(model, self.names)
        environment = metadata["environment"]
        self.identity = {k: metadata[k] for k in ("config", "manifest_sha256", "split_sha256", "fold", "classes")}
        self.identity["runtime"] = {k: environment[k] for k in ("packages", "cuda_runtime", "gpu", "source_sha256")}
        self.identity["device_type"] = self.device.type
        self.identity["mutable_names"] = sorted(self.names)
        self.validate_policy()

    def validate_policy(self):
        actual = {n for n, p in self.model.named_parameters() if p.requires_grad}
        if self.model.backbone.training or actual != self.trainable_names:
            raise RuntimeError("Partial backbone policy changed during training")
