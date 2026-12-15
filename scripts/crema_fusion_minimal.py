"""Minimalist CREMA-D fusion extraction, Fold 0/2 val screening, and 5-fold confirmation.

Reuses parent checkpoints (C010 audio WavLM-Large ft2, V004 visual CLIP temporal256 ft2)
and strict train/val selection before once-only independent test evaluation.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

if os.path.exists("/root/autodl-tmp/ser-cache/huggingface"):
    os.environ.setdefault("HF_HOME", "/root/autodl-tmp/ser-cache/huggingface")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from avemotion.datasets import EmotionDataset, collate_batch  # noqa: E402
from avemotion.fusion_cache import collate_fusion  # noqa: E402
from avemotion.learned_fusion import LearnedFusion  # noqa: E402
from avemotion.metrics import classification_metrics  # noqa: E402
from avemotion.models import build_model, masked_mean, masked_stats  # noqa: E402
from avemotion.reporting import (  # noqa: E402
    write_classification_report,
    write_fit_report,
    write_predictions,
)
from avemotion.train import (  # noqa: E402
    autocast_context,
    evaluate_model,
    load_protocol,
    schedule,
    train_epoch,
)

CLASSES = ["ang", "dis", "fea", "hap", "neu", "sad"]
NUM_CLASSES = 6
EPS = 1e-12

C010_RUNS = {
    0: "R20261018-45124e47",
    1: "R20261018-699d4756",
    2: "R20261018-42feec88",
    3: "R20261018-54293886",
    4: "R20261018-395d9eef",
}
V004_RUNS = {
    0: "R20261016-411095d6",
    1: "R20261017-19d4204e",
    2: "R20261017-0a8c3161",
    3: "R20261018-eb9587f0",
    4: "R20261017-94cb77df",
}

DEFAULT_SEQ_CACHE_ROOT = Path(
    "/root/autodl-tmp/ser-research/SER_AV_RESEARCH_20261019/features/"
    "migration-feb89aebf18151c62c626cc8dae47b5923e313698a90071af968b25acb7aca5a/"
    "source-0d0f0e32025fd1de29d9c1c5c7c2e5c612fe2fd67434b399e89056cad28bb914/float32"
)
DEFAULT_SIDECAR_ROOT = Path(
    "/root/autodl-tmp/ser-data-tools/av007-direct/SER_CREMA_AV007_DIRECT_20261115R7/bindings/linux"
)


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def seed_all(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def _first_existing(candidates: list[Path | None]) -> Path | None:
    for p in candidates:
        if p is not None and p.exists():
            return p
    return None


def resolve_crema_paths(
    manifest: str | None = None,
    splits: str | None = None,
    runs_root: str | None = None,
    seq_cache_root: str | None = None,
    sidecar_root: str | None = None,
) -> dict[str, Path | None]:
    proto_dir = ROOT / "results/CREMA-D/audio/C010/A0_WavLM-Large_ft2/seed2026/fold0" / C010_RUNS[0] / "fit/protocol"
    manifest_p = _first_existing([
        Path(manifest) if manifest else None,
        Path("/root/autodl-tmp/ser-projects/MultiModel-Sentiment/data/crema_prepared_v2.jsonl"),
        ROOT / "data/crema_prepared_v2.jsonl",
        proto_dir / "manifest.jsonl",
    ])
    splits_p = _first_existing([
        Path(splits) if splits else None,
        Path("/root/autodl-tmp/ser-projects/MultiModel-Sentiment/data/crema_splits_v2.json"),
        ROOT / "data/crema_splits_v2.json",
        proto_dir / "splits.json",
    ])
    runs_p = _first_existing([
        Path(runs_root) if runs_root else None,
        Path("/root/autodl-tmp/ser-runs/CREMA-D"),
        ROOT / "results/CREMA-D",
    ])
    seq_p = _first_existing([
        Path(seq_cache_root) if seq_cache_root else None,
        DEFAULT_SEQ_CACHE_ROOT,
    ])
    side_p = _first_existing([
        Path(sidecar_root) if sidecar_root else None,
        DEFAULT_SIDECAR_ROOT,
        ROOT / "results/AV007D7/bindings/linux",
    ])
    return {
        "manifest": manifest_p,
        "splits": splits_p,
        "runs_root": runs_p,
        "seq_cache_root": seq_p,
        "sidecar_root": side_p,
    }


def parent_ckpt_path(runs_root: Path, modality: str, fold: int) -> Path:
    if modality == "audio":
        return runs_root / "audio/C010/A0_WavLM-Large_ft2/seed2026" / f"fold{fold}" / C010_RUNS[fold] / "fit/best.pt"
    return runs_root / "visual/V004/V1_CLIP_temporal256_ft2/seed2026" / f"fold{fold}" / V004_RUNS[fold] / "fit/best.pt"


def _compute_reference_baselines(
    labels: Tensor,
    pa: Tensor,
    pv: Tensor,
) -> dict[str, Any]:
    y = labels.cpu().numpy()
    pa_np = pa.float().cpu().numpy()
    pv_np = pv.float().cpu().numpy()
    log_pa = np.log(np.clip(pa_np, EPS, 1.0))
    log_pv = np.log(np.clip(pv_np, EPS, 1.0))
    specs = {
        "C010_audio_only": pa_np,
        "V004_visual_only": pv_np,
        "AV003_linear_060_040": 0.6 * pa_np + 0.4 * pv_np,
        "PoE_fixed_060_040": 0.6 * log_pa + 0.4 * log_pv,
    }
    out = {}
    for name, scores in specs.items():
        preds = scores.argmax(axis=1)
        m = classification_metrics(y, preds, NUM_CLASSES)
        out[name] = {
            "uar": m["uar"],
            "wa": m["wa"],
            "macro_f1": m["macro_f1"],
            "per_class_recall": {c: m["recall"][i] for i, c in enumerate(CLASSES)},
            "confusion_matrix": m["confusion_matrix"],
        }
    return out


# ---------------------------------------------------------------------------
# Compact feature extraction (2048/256 pooled + 512 penult + 6 logits per split)
# ---------------------------------------------------------------------------

def _load_parent_model(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt["metadata"]["config"]
    model_cfg = dict(cfg["model"])
    try:
        model = build_model(model_cfg, NUM_CLASSES)
    except Exception:
        model_cfg["local_files_only"] = True
        model = build_model(model_cfg, NUM_CLASSES)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, cfg


@torch.inference_mode()
def _extract_audio_split(
    model: nn.Module,
    records: list[dict[str, Any]],
    device: torch.device,
    precision: str,
    batch_size: int,
    num_workers: int,
) -> dict[str, Any]:
    ds = EmotionDataset(records, "audio", training=False)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_batch,
        pin_memory=(device.type == "cuda"),
    )
    ids, labels_list, pooled_list, penult_list, logits_list = [], [], [], [], []
    for raw in loader:
        audio = raw["audio"].to(device, non_blocking=True)
        mask = raw["audio_mask"].to(device, non_blocking=True)
        with autocast_context(device, precision):
            lengths = mask.sum(dim=1)
            feat_lengths = model.backbone._get_feat_extract_output_lengths(lengths)
            out = model.backbone(
                input_values=audio.masked_fill(~mask, 0),
                attention_mask=mask.long(),
                output_hidden_states=True,
                return_dict=True,
            )
            weights = model.layer_mix_logits.softmax(dim=0)
            seq = sum(w.to(s.dtype) * s for w, s in zip(weights, out.hidden_states))
            fmask = torch.arange(seq.shape[1], device=audio.device)[None] < feat_lengths[:, None]
            seq = seq.masked_fill(~fmask.unsqueeze(-1), 0)
            if model.variant == "a1":
                times = model._times(seq.shape[1], audio.device)[None].expand(audio.shape[0], -1)
                seq = model.temporal(seq, fmask, times)
                pooled = model.pooled_projection(model.pool(seq, fmask))
            else:
                pooled = masked_stats(seq, fmask)
            penult = model.classifier[:3](pooled)
            logits = model.classifier(pooled)
        ids.extend(raw["ids"])
        labels_list.append(raw["labels"].cpu())
        pooled_list.append(pooled.float().cpu())
        penult_list.append(penult.float().cpu())
        logits_list.append(logits.float().cpu())
    return {
        "sample_ids": ids,
        "labels": torch.cat(labels_list, dim=0),
        "audio_pooled": torch.cat(pooled_list, dim=0),
        "audio_penult": torch.cat(penult_list, dim=0),
        "audio_logits": torch.cat(logits_list, dim=0),
    }


@torch.inference_mode()
def _extract_visual_split(
    model: nn.Module,
    records: list[dict[str, Any]],
    device: torch.device,
    precision: str,
    batch_size: int,
    num_workers: int,
) -> dict[str, Any]:
    ds = EmotionDataset(records, "visual", training=False)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_batch,
        pin_memory=(device.type == "cuda"),
    )
    ids, labels_list, pooled_list, penult_list, logits_list = [], [], [], [], []
    for raw in loader:
        batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in raw.items()}
        with autocast_context(device, precision):
            seq = model.encode_frames(batch)
            if model.variant == "v1":
                seq = model.temporal(seq, batch["frame_mask"], batch["frame_times_s"])
            pooled = masked_mean(seq, batch["frame_mask"])
            penult = model.classifier[:3](pooled)
            logits = model.classifier(pooled)
        ids.extend(raw["ids"])
        labels_list.append(raw["labels"].cpu())
        pooled_list.append(pooled.float().cpu())
        penult_list.append(penult.float().cpu())
        logits_list.append(logits.float().cpu())
    return {
        "sample_ids": ids,
        "labels": torch.cat(labels_list, dim=0),
        "visual_pooled": torch.cat(pooled_list, dim=0),
        "visual_penult": torch.cat(penult_list, dim=0),
        "visual_logits": torch.cat(logits_list, dim=0),
    }


def extract_compact_fold(
    paths: dict[str, Path | None],
    fold: int,
    cache_dir: Path,
    partitions: list[str],
    device: torch.device,
    precision: str = "bf16",
    audio_batch_size: int = 16,
    visual_batch_size: int = 32,
    num_workers: int = 2,
    overwrite: bool = False,
) -> dict[str, Any]:
    fold_dir = cache_dir / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    needed = [p for p in partitions if overwrite or not (fold_dir / f"{p}.pt").is_file()]
    if not needed:
        print(f"[extract-compact] Fold {fold} partitions {partitions} already cached in {fold_dir}", flush=True)
        return {"fold": fold, "skipped": True, "cache_dir": str(fold_dir)}

    by_id, split, fold_spec = load_protocol(paths["manifest"], paths["splits"], fold)
    assert paths["runs_root"] is not None
    audio_ckpt = parent_ckpt_path(paths["runs_root"], "audio", fold)
    visual_ckpt = parent_ckpt_path(paths["runs_root"], "visual", fold)

    part_records = {p: [by_id[sid] for sid in fold_spec[p]] for p in needed}

    print(f"[extract-compact] Fold {fold}: loading C010 from {audio_ckpt}", flush=True)
    t0 = time.perf_counter()
    audio_model, _ = _load_parent_model(audio_ckpt, device)
    audio_data = {
        p: _extract_audio_split(audio_model, part_records[p], device, precision, audio_batch_size, num_workers)
        for p in needed
    }
    del audio_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[extract-compact] Fold {fold}: loading V004 from {visual_ckpt}", flush=True)
    visual_model, _ = _load_parent_model(visual_ckpt, device)
    visual_data = {
        p: _extract_visual_split(visual_model, part_records[p], device, precision, visual_batch_size, num_workers)
        for p in needed
    }
    del visual_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    summary = {"fold": fold, "seconds": round(time.perf_counter() - t0, 2), "partitions": {}}
    for p in needed:
        ad, vd = audio_data[p], visual_data[p]
        if ad["sample_ids"] != vd["sample_ids"] or not torch.equal(ad["labels"], vd["labels"]):
            raise ValueError(f"Audio/visual sample ID or label mismatch on fold {fold} {p}")
        pa = ad["audio_logits"].softmax(dim=-1)
        pv = vd["visual_logits"].softmax(dim=-1)
        bundle = {
            "fold": fold,
            "partition": p,
            "classes": list(CLASSES),
            "sample_ids": ad["sample_ids"],
            "labels": ad["labels"],
            "audio_pooled": ad["audio_pooled"],
            "audio_penult": ad["audio_penult"],
            "audio_logits": ad["audio_logits"],
            "visual_pooled": vd["visual_pooled"],
            "visual_penult": vd["visual_penult"],
            "visual_logits": vd["visual_logits"],
        }
        torch.save(bundle, fold_dir / f"{p}.pt")
        refs = _compute_reference_baselines(ad["labels"], pa, pv)
        summary["partitions"][p] = {
            "n": len(ad["sample_ids"]),
            "C010_uar": refs["C010_audio_only"]["uar"],
            "V004_uar": refs["V004_visual_only"]["uar"],
            "AV003_uar": refs["AV003_linear_060_040"]["uar"],
            "PoE_fixed_uar": refs["PoE_fixed_060_040"]["uar"],
        }
        print(
            f"[extract-compact] Fold {fold} {p} (n={len(ad['sample_ids'])}): "
            f"C010={refs['C010_audio_only']['uar']:.4f}, V004={refs['V004_visual_only']['uar']:.4f}, "
            f"AV003={refs['AV003_linear_060_040']['uar']:.4f}, PoE={refs['PoE_fixed_060_040']['uar']:.4f}",
            flush=True,
        )
    return summary


# ---------------------------------------------------------------------------
# Datasets for Compact Fusion & Sequence Fusion
# ---------------------------------------------------------------------------

class CompactFusionDataset(Dataset):
    """In-memory compact parent representations for a single split (train, val, OR test)."""

    def __init__(self, bundle_path: Path):
        self.data = torch.load(bundle_path, map_location="cpu", weights_only=True)
        self.ids = list(self.data["sample_ids"])
        self.labels = self.data["labels"].long()
        self.pa = self.data["audio_logits"].softmax(dim=-1)
        self.pv = self.data["visual_logits"].softmax(dim=-1)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "sample_id": self.ids[idx],
            "label": int(self.labels[idx]),
            "audio_pooled": self.data["audio_pooled"][idx],
            "audio_penult": self.data["audio_penult"][idx],
            "audio_logits": self.data["audio_logits"][idx],
            "visual_pooled": self.data["visual_pooled"][idx],
            "visual_penult": self.data["visual_penult"][idx],
            "visual_logits": self.data["visual_logits"][idx],
        }


def collate_compact(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out = {
        "ids": [r["sample_id"] for r in rows],
        "labels": torch.tensor([r["label"] for r in rows], dtype=torch.long),
    }
    for key in (
        "audio_pooled",
        "audio_penult",
        "audio_logits",
        "visual_pooled",
        "visual_penult",
        "visual_logits",
    ):
        out[key] = torch.stack([r[key] for r in rows], dim=0)
    return out


class FastSequenceSidecarDataset(Dataset):
    """Loads existing float32 sequence cache + sidecar parent probabilities into RAM."""

    def __init__(self, cache_dir: Path, sidecar_path: Path):
        index = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        prob_by_id = {r["sample_id"]: r for r in sidecar["rows"]}
        self.rows: list[dict[str, Any]] = []
        ids: list[str] = []
        labels: list[int] = []
        pa_list, pv_list = [], []
        for rec in index["records"]:
            sid = rec["sample_id"]
            pr = prob_by_id[sid]
            if int(pr["label"]) != int(rec["label"]):
                raise ValueError(f"Label mismatch between sequence cache and sidecar for {sid}")
            with np.load(cache_dir / rec["file"], allow_pickle=False) as z:
                row = {
                    "sample_id": sid,
                    "label": int(rec["label"]),
                    "audio_sequence": torch.from_numpy(np.array(z["audio_sequence"], dtype=np.float32, copy=True)),
                    "audio_times_s": torch.from_numpy(np.array(z["audio_times_s"], dtype=np.float32, copy=True)),
                    "visual_sequence": torch.from_numpy(np.array(z["visual_sequence"], dtype=np.float32, copy=True)),
                    "visual_times_s": torch.from_numpy(np.array(z["visual_times_s"], dtype=np.float32, copy=True)),
                    "audio_probabilities": torch.tensor(pr["audio_probabilities"], dtype=torch.float32),
                    "visual_probabilities": torch.tensor(pr["visual_probabilities"], dtype=torch.float32),
                }
            self.rows.append(row)
            ids.append(sid)
            labels.append(row["label"])
            pa_list.append(row["audio_probabilities"])
            pv_list.append(row["visual_probabilities"])
        self.ids = ids
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.pa = torch.stack(pa_list, dim=0)
        self.pv = torch.stack(pv_list, dim=0)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


def collate_seq_sidecar(rows: list[dict[str, Any]]) -> dict[str, Any]:
    batch = collate_fusion(rows)
    batch["audio_probabilities"] = torch.stack([r["audio_probabilities"] for r in rows], dim=0)
    batch["visual_probabilities"] = torch.stack([r["visual_probabilities"] for r in rows], dim=0)
    return batch


# ---------------------------------------------------------------------------
# Fusion Candidate Architectures
# ---------------------------------------------------------------------------

def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(max(y, 1e-4)))


def _sample_modality_keep_masks(
    batch_size: int,
    device: torch.device,
    training: bool,
    drop_a: float,
    drop_v: float,
) -> tuple[Tensor, Tensor]:
    """Asymmetric mutually-exclusive modality dropout (never drops both modalities)."""
    ones = torch.ones((batch_size, 1), device=device, dtype=torch.float32)
    if not training or (drop_a <= 0 and drop_v <= 0):
        return ones, ones
    u = torch.rand((batch_size, 1), device=device)
    keep_a = (u >= drop_a).float()
    keep_v = ((u < drop_a) | (u >= drop_a + drop_v)).float()
    return keep_a, keep_v


def _uncertainty_summary(log_pa: Tensor, log_pv: Tensor) -> Tensor:
    """8-d deterministic modality entropy, top-2 margin, peak confidence, and agreement."""
    pa = log_pa.exp()
    pv = log_pv.exp()
    norm = math.log(NUM_CLASSES)
    ent_a = -(pa * log_pa).sum(dim=-1, keepdim=True) / norm
    ent_v = -(pv * log_pv).sum(dim=-1, keepdim=True) / norm
    top2_a = pa.topk(2, dim=-1).values
    top2_v = pv.topk(2, dim=-1).values
    margin_a = top2_a[:, :1] - top2_a[:, 1:2]
    margin_v = top2_v[:, :1] - top2_v[:, 1:2]
    cos_av = F.cosine_similarity(pa, pv, dim=-1).unsqueeze(-1)
    tvd_av = 0.5 * (pa - pv).abs().sum(dim=-1, keepdim=True)
    return torch.cat([ent_a, ent_v, margin_a, margin_v, top2_a[:, :1], top2_v[:, :1], cos_av, tvd_av], dim=-1)


class AV007BaselinePreserving(nn.Module):
    """AV007: log(0.6*pa + 0.4*pv) + zero-init LearnedFusion('concat')."""

    def __init__(self, dropout: float = 0.2):
        super().__init__()
        self.delta = LearnedFusion("concat", 1024, 256, 128, NUM_CLASSES, 4, dropout)
        nn.init.zeros_(self.delta.classifier[-1].weight)
        nn.init.zeros_(self.delta.classifier[-1].bias)

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        pa = batch["audio_probabilities"].float()
        pv = batch["visual_probabilities"].float()
        fixed = (0.6 * pa + 0.4 * pv).clamp_min(EPS).log()
        delta = self.delta(batch)["logits"].float()
        return {"logits": fixed + delta, "delta_logits": delta}


class SeqPoeModDropFusion(nn.Module):
    """Sequence LearnedFusion residual on calibrated PoE anchor with Modality Dropout."""

    def __init__(
        self,
        family: str = "cross_attention",
        dim: int = 128,
        heads: int = 4,
        dropout: float = 0.35,
        drop_a: float = 0.15,
        drop_v: float = 0.35,
    ):
        super().__init__()
        self.drop_a = drop_a
        self.drop_v = drop_v
        self.u_a = nn.Parameter(torch.full((1, NUM_CLASSES), _inv_softplus(0.6)))
        self.u_v = nn.Parameter(torch.full((1, NUM_CLASSES), _inv_softplus(0.4)))
        self.class_bias = nn.Parameter(torch.zeros(1, NUM_CLASSES))
        self.delta = LearnedFusion(family, 1024, 256, dim, NUM_CLASSES, heads, dropout)
        nn.init.zeros_(self.delta.classifier[-1].weight)
        nn.init.zeros_(self.delta.classifier[-1].bias)

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        log_pa = batch["audio_probabilities"].float().clamp_min(EPS).log()
        log_pv = batch["visual_probabilities"].float().clamp_min(EPS).log()
        bsz = log_pa.shape[0]
        keep_a, keep_v = _sample_modality_keep_masks(bsz, log_pa.device, self.training, self.drop_a, self.drop_v)
        wa = F.softplus(self.u_a)
        wv = F.softplus(self.u_v)
        denom = (keep_a * wa + keep_v * wv).clamp_min(1e-6)
        scale = (wa + wv) / denom
        anchor = scale * (keep_a * wa * log_pa + keep_v * wv * log_pv) + self.class_bias

        masked_batch = dict(batch)
        masked_batch["audio_sequence"] = batch["audio_sequence"].float() * keep_a.unsqueeze(-1)
        masked_batch["visual_sequence"] = batch["visual_sequence"].float() * keep_v.unsqueeze(-1)
        delta = self.delta(masked_batch)["logits"].float() * (keep_a * keep_v)
        return {"logits": anchor + delta, "anchor_logits": anchor, "delta_logits": delta}


class CompactPoeResidualFusion(nn.Module):
    """AV008: Compact pooled (2048/256) residual on class-calibrated PoE anchor."""

    def __init__(self, hidden: int = 128, dropout: float = 0.4):
        super().__init__()
        self.u_a = nn.Parameter(torch.full((1, NUM_CLASSES), _inv_softplus(0.6)))
        self.u_v = nn.Parameter(torch.full((1, NUM_CLASSES), _inv_softplus(0.4)))
        self.class_bias = nn.Parameter(torch.zeros(1, NUM_CLASSES))
        self.audio_proj = nn.Sequential(nn.LayerNorm(2048), nn.Dropout(dropout), nn.Linear(2048, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.visual_proj = nn.Sequential(nn.LayerNorm(256), nn.Dropout(dropout), nn.Linear(256, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.head = nn.Sequential(nn.LayerNorm(hidden * 3), nn.Dropout(dropout), nn.Linear(hidden * 3, NUM_CLASSES))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        log_pa = F.log_softmax(batch["audio_logits"].float(), dim=-1)
        log_pv = F.log_softmax(batch["visual_logits"].float(), dim=-1)
        anchor = F.softplus(self.u_a) * log_pa + F.softplus(self.u_v) * log_pv + self.class_bias
        za = self.audio_proj(batch["audio_pooled"].float())
        zv = self.visual_proj(batch["visual_pooled"].float())
        delta = self.head(torch.cat([za, zv, za * zv], dim=-1))
        return {"logits": anchor + delta, "anchor_logits": anchor, "delta_logits": delta}


class PenultModDropPoeFusion(nn.Module):
    """AV009: 512-d parent penultimate + asymmetric Modality Dropout + calibrated PoE residual."""

    def __init__(
        self,
        proj_dim: int = 128,
        dropout: float = 0.45,
        drop_a: float = 0.15,
        drop_v: float = 0.35,
    ):
        super().__init__()
        self.drop_a = drop_a
        self.drop_v = drop_v
        self.u_a = nn.Parameter(torch.full((1, NUM_CLASSES), _inv_softplus(0.6)))
        self.u_v = nn.Parameter(torch.full((1, NUM_CLASSES), _inv_softplus(0.4)))
        self.class_bias = nn.Parameter(torch.zeros(1, NUM_CLASSES))
        self.a_enc = nn.Sequential(
            nn.LayerNorm(512),
            nn.Dropout(dropout),
            nn.Linear(512, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )
        self.v_enc = nn.Sequential(
            nn.LayerNorm(512),
            nn.Dropout(dropout),
            nn.Linear(512, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )
        self.delta_head = nn.Sequential(
            nn.LayerNorm(proj_dim * 4),
            nn.Dropout(dropout),
            nn.Linear(proj_dim * 4, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, NUM_CLASSES),
        )
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        log_pa = F.log_softmax(batch["audio_logits"].float(), dim=-1)
        log_pv = F.log_softmax(batch["visual_logits"].float(), dim=-1)
        keep_a, keep_v = _sample_modality_keep_masks(log_pa.shape[0], log_pa.device, self.training, self.drop_a, self.drop_v)
        wa = F.softplus(self.u_a)
        wv = F.softplus(self.u_v)
        scale = (wa + wv) / (keep_a * wa + keep_v * wv).clamp_min(1e-6)
        anchor = scale * (keep_a * wa * log_pa + keep_v * wv * log_pv) + self.class_bias

        za = self.a_enc(batch["audio_penult"].float()) * keep_a
        zv = self.v_enc(batch["visual_penult"].float()) * keep_v
        cross = torch.cat([za, zv, za * zv, za - zv], dim=-1)
        delta = self.delta_head(cross) * (keep_a * keep_v)
        return {"logits": anchor + delta, "anchor_logits": anchor, "delta_logits": delta}


class UncertaintyGatedPoeFusion(nn.Module):
    """AV010: Sample/class reliability-gated PoE + Modality-Dropout penultimate residual."""

    def __init__(
        self,
        proj_dim: int = 96,
        dropout: float = 0.45,
        drop_a: float = 0.15,
        drop_v: float = 0.35,
        max_gate_shift: float = 0.5,
    ):
        super().__init__()
        self.drop_a = drop_a
        self.drop_v = drop_v
        self.max_gate_shift = max_gate_shift
        self.u_a = nn.Parameter(torch.full((1, NUM_CLASSES), _inv_softplus(0.6)))
        self.u_v = nn.Parameter(torch.full((1, NUM_CLASSES), _inv_softplus(0.4)))
        self.class_bias = nn.Parameter(torch.zeros(1, NUM_CLASSES))
        self.a_enc = nn.Sequential(nn.LayerNorm(512), nn.Dropout(dropout), nn.Linear(512, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())
        self.v_enc = nn.Sequential(nn.LayerNorm(512), nn.Dropout(dropout), nn.Linear(512, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())
        gate_in = 8 + proj_dim * 2
        self.gate_net = nn.Sequential(
            nn.LayerNorm(gate_in),
            nn.Dropout(dropout),
            nn.Linear(gate_in, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, NUM_CLASSES),
        )
        nn.init.zeros_(self.gate_net[-1].weight)
        nn.init.zeros_(self.gate_net[-1].bias)

        self.delta_head = nn.Sequential(
            nn.LayerNorm(proj_dim * 3),
            nn.Dropout(dropout),
            nn.Linear(proj_dim * 3, NUM_CLASSES),
        )
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        log_pa = F.log_softmax(batch["audio_logits"].float(), dim=-1)
        log_pv = F.log_softmax(batch["visual_logits"].float(), dim=-1)
        keep_a, keep_v = _sample_modality_keep_masks(log_pa.shape[0], log_pa.device, self.training, self.drop_a, self.drop_v)
        both = keep_a * keep_v
        wa = F.softplus(self.u_a)
        wv = F.softplus(self.u_v)

        za = self.a_enc(batch["audio_penult"].float()) * keep_a
        zv = self.v_enc(batch["visual_penult"].float()) * keep_v
        uncert = _uncertainty_summary(log_pa, log_pv) * both
        gate = self.max_gate_shift * torch.tanh(self.gate_net(torch.cat([uncert, za, zv], dim=-1))) * both

        alpha_a = keep_a * wa * (1.0 - gate)
        alpha_v = keep_v * wv * (1.0 + gate)
        norm_both = (wa + wv) / (alpha_a + alpha_v).clamp_min(1e-6)
        anchor = norm_both * (alpha_a * log_pa + alpha_v * log_pv) + self.class_bias
        delta = self.delta_head(torch.cat([za, zv, za * zv], dim=-1)) * both
        return {"logits": anchor + delta, "anchor_logits": anchor, "gate": gate, "delta_logits": delta}


class UncertaintyGateOnlyFusion(nn.Module):
    """AV012: Pure probability/uncertainty-gated calibrated PoE (low-dim generalizable gate)."""

    def __init__(self, hidden: int = 32, dropout: float = 0.25, max_gate_shift: float = 0.6):
        super().__init__()
        self.max_gate_shift = max_gate_shift
        self.u_a = nn.Parameter(torch.full((1, NUM_CLASSES), _inv_softplus(0.6)))
        self.u_v = nn.Parameter(torch.full((1, NUM_CLASSES), _inv_softplus(0.4)))
        self.class_bias = nn.Parameter(torch.zeros(1, NUM_CLASSES))
        self.gate_net = nn.Sequential(
            nn.LayerNorm(8),
            nn.Linear(8, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, NUM_CLASSES),
        )
        nn.init.zeros_(self.gate_net[-1].weight)
        nn.init.zeros_(self.gate_net[-1].bias)

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        log_pa = F.log_softmax(batch["audio_logits"].float(), dim=-1)
        log_pv = F.log_softmax(batch["visual_logits"].float(), dim=-1)
        wa = F.softplus(self.u_a)
        wv = F.softplus(self.u_v)
        gate = self.max_gate_shift * torch.tanh(self.gate_net(_uncertainty_summary(log_pa, log_pv)))
        alpha_a = wa * (1.0 - gate)
        alpha_v = wv * (1.0 + gate)
        anchor = alpha_a * log_pa + alpha_v * log_pv + self.class_bias
        return {"logits": anchor, "gate": gate}


class BoundedAudioPriorPenultPoeFusion(nn.Module):
    """AV013/AV015: Audio-prior constrained PoE anchor + bounded tanh penultimate residual + jitter."""

    def __init__(
        self,
        proj_dim: int = 96,
        dropout: float = 0.5,
        drop_a: float = 0.15,
        drop_v: float = 0.45,
        max_delta: float = 0.6,
        noise_std_a: float = 0.10,
        noise_std_v: float = 0.25,
    ):
        super().__init__()
        self.drop_a = drop_a
        self.drop_v = drop_v
        self.max_delta = max_delta
        self.noise_std_a = noise_std_a
        self.noise_std_v = noise_std_v
        # alpha_a stays in [0.52, 0.80] (init exact 0.60), preventing visual-overfit weight inversion.
        init_sa = math.log((0.60 - 0.52) / (0.80 - 0.60))
        self.s_a = nn.Parameter(torch.full((1, NUM_CLASSES), init_sa))
        self.log_tau = nn.Parameter(torch.zeros(1))
        self.class_bias = nn.Parameter(torch.zeros(1, NUM_CLASSES))

        self.a_enc = nn.Sequential(
            nn.LayerNorm(512),
            nn.Dropout(dropout),
            nn.Linear(512, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )
        self.v_enc = nn.Sequential(
            nn.LayerNorm(512),
            nn.Dropout(dropout),
            nn.Linear(512, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )
        self.delta_head = nn.Sequential(
            nn.LayerNorm(proj_dim * 4),
            nn.Dropout(dropout),
            nn.Linear(proj_dim * 4, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, NUM_CLASSES),
        )
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        log_pa = F.log_softmax(batch["audio_logits"].float(), dim=-1)
        log_pv = F.log_softmax(batch["visual_logits"].float(), dim=-1)
        ha_in = batch["audio_penult"].float()
        hv_in = batch["visual_penult"].float()
        if self.training:
            if self.noise_std_a > 0:
                ha_in = ha_in + torch.randn_like(ha_in) * self.noise_std_a
            if self.noise_std_v > 0:
                hv_in = hv_in + torch.randn_like(hv_in) * self.noise_std_v

        keep_a, keep_v = _sample_modality_keep_masks(log_pa.shape[0], log_pa.device, self.training, self.drop_a, self.drop_v)
        wa = 0.52 + 0.28 * torch.sigmoid(self.s_a)
        wv = 1.0 - wa
        tau = 0.7 + 0.6 * torch.sigmoid(self.log_tau)
        scale = 1.0 / (keep_a * wa + keep_v * wv).clamp_min(1e-6)
        anchor = tau * scale * (keep_a * wa * log_pa + keep_v * wv * log_pv) + self.class_bias

        za = self.a_enc(ha_in) * keep_a
        zv = self.v_enc(hv_in) * keep_v
        cross = torch.cat([za, zv, za * zv, za - zv], dim=-1)
        delta = self.max_delta * torch.tanh(self.delta_head(cross)) * (keep_a * keep_v)
        return {"logits": anchor + delta, "anchor_logits": anchor, "delta_logits": delta}


class BoundedGatedPenultPoeFusion(nn.Module):
    """AV014: Audio-prior constrained PoE + sample uncertainty gate + bounded tanh residual."""

    def __init__(
        self,
        proj_dim: int = 64,
        dropout: float = 0.5,
        drop_a: float = 0.15,
        drop_v: float = 0.45,
        max_gate_shift: float = 0.25,
        max_delta: float = 0.5,
        noise_std_v: float = 0.25,
    ):
        super().__init__()
        self.drop_a = drop_a
        self.drop_v = drop_v
        self.max_gate_shift = max_gate_shift
        self.max_delta = max_delta
        self.noise_std_v = noise_std_v
        init_sa = math.log((0.60 - 0.52) / (0.80 - 0.60))
        self.s_a = nn.Parameter(torch.full((1, NUM_CLASSES), init_sa))
        self.log_tau = nn.Parameter(torch.zeros(1))
        self.class_bias = nn.Parameter(torch.zeros(1, NUM_CLASSES))

        self.a_enc = nn.Sequential(nn.LayerNorm(512), nn.Dropout(dropout), nn.Linear(512, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())
        self.v_enc = nn.Sequential(nn.LayerNorm(512), nn.Dropout(dropout), nn.Linear(512, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())
        gate_in = 8 + proj_dim * 2
        self.gate_net = nn.Sequential(
            nn.LayerNorm(gate_in),
            nn.Dropout(dropout),
            nn.Linear(gate_in, 48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, NUM_CLASSES),
        )
        nn.init.zeros_(self.gate_net[-1].weight)
        nn.init.zeros_(self.gate_net[-1].bias)

        self.delta_head = nn.Sequential(
            nn.LayerNorm(proj_dim * 3),
            nn.Dropout(dropout),
            nn.Linear(proj_dim * 3, NUM_CLASSES),
        )
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        log_pa = F.log_softmax(batch["audio_logits"].float(), dim=-1)
        log_pv = F.log_softmax(batch["visual_logits"].float(), dim=-1)
        ha_in = batch["audio_penult"].float()
        hv_in = batch["visual_penult"].float()
        if self.training and self.noise_std_v > 0:
            hv_in = hv_in + torch.randn_like(hv_in) * self.noise_std_v

        keep_a, keep_v = _sample_modality_keep_masks(log_pa.shape[0], log_pa.device, self.training, self.drop_a, self.drop_v)
        both = keep_a * keep_v
        wa = 0.52 + 0.28 * torch.sigmoid(self.s_a)
        wv = 1.0 - wa
        tau = 0.7 + 0.6 * torch.sigmoid(self.log_tau)

        za = self.a_enc(ha_in) * keep_a
        zv = self.v_enc(hv_in) * keep_v
        uncert = _uncertainty_summary(log_pa, log_pv) * both
        gate = self.max_gate_shift * torch.tanh(self.gate_net(torch.cat([uncert, za, zv], dim=-1))) * both

        alpha_a = keep_a * wa * (1.0 - gate)
        alpha_v = keep_v * wv * (1.0 + gate)
        scale = 1.0 / (alpha_a + alpha_v).clamp_min(1e-6)
        anchor = tau * scale * (alpha_a * log_pa + alpha_v * log_pv) + self.class_bias
        delta = self.max_delta * torch.tanh(self.delta_head(torch.cat([za, zv, za * zv], dim=-1))) * both
        return {"logits": anchor + delta, "anchor_logits": anchor, "gate": gate, "delta_logits": delta}


class CalibratedPoePenultFusion(nn.Module):
    """AV016: Calibrated PoE (learned visual logit temperature damping >= 1.0 + audio prior) + bounded residual."""

    def __init__(
        self,
        proj_dim: int = 96,
        dropout: float = 0.5,
        drop_a: float = 0.15,
        drop_v: float = 0.45,
        max_delta: float = 0.6,
        noise_std_a: float = 0.10,
        noise_std_v: float = 0.25,
    ):
        super().__init__()
        self.drop_a = drop_a
        self.drop_v = drop_v
        self.max_delta = max_delta
        self.noise_std_a = noise_std_a
        self.noise_std_v = noise_std_v
        init_sa = math.log((0.60 - 0.52) / (0.80 - 0.60))
        self.s_a = nn.Parameter(torch.full((1, NUM_CLASSES), init_sa))
        # Visual branch overfits train (93.8% -> 67.2%); damp visual logit confidence via T_v in [1.0, 2.5].
        init_tv = math.log((1.5 - 1.0) / (2.5 - 1.5))
        self.s_tv = nn.Parameter(torch.full((1, 1), init_tv))
        self.log_tau = nn.Parameter(torch.zeros(1))
        self.class_bias = nn.Parameter(torch.zeros(1, NUM_CLASSES))

        self.a_enc = nn.Sequential(nn.LayerNorm(512), nn.Dropout(dropout), nn.Linear(512, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())
        self.v_enc = nn.Sequential(nn.LayerNorm(512), nn.Dropout(dropout), nn.Linear(512, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())
        self.delta_head = nn.Sequential(
            nn.LayerNorm(proj_dim * 4),
            nn.Dropout(dropout),
            nn.Linear(proj_dim * 4, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, NUM_CLASSES),
        )
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        tv = 1.0 + 1.5 * torch.sigmoid(self.s_tv)
        log_pa = F.log_softmax(batch["audio_logits"].float(), dim=-1)
        log_pv = F.log_softmax(batch["visual_logits"].float() / tv, dim=-1)
        ha_in = batch["audio_penult"].float()
        hv_in = batch["visual_penult"].float()
        if self.training:
            if self.noise_std_a > 0:
                ha_in = ha_in + torch.randn_like(ha_in) * self.noise_std_a
            if self.noise_std_v > 0:
                hv_in = hv_in + torch.randn_like(hv_in) * self.noise_std_v

        keep_a, keep_v = _sample_modality_keep_masks(log_pa.shape[0], log_pa.device, self.training, self.drop_a, self.drop_v)
        wa = 0.52 + 0.28 * torch.sigmoid(self.s_a)
        wv = 1.0 - wa
        tau = 0.7 + 0.6 * torch.sigmoid(self.log_tau)
        scale = 1.0 / (keep_a * wa + keep_v * wv).clamp_min(1e-6)
        anchor = tau * scale * (keep_a * wa * log_pa + keep_v * wv * log_pv) + self.class_bias

        za = self.a_enc(ha_in) * keep_a
        zv = self.v_enc(hv_in) * keep_v
        cross = torch.cat([za, zv, za * zv, za - zv], dim=-1)
        delta = self.max_delta * torch.tanh(self.delta_head(cross)) * (keep_a * keep_v)
        return {"logits": anchor + delta, "anchor_logits": anchor, "delta_logits": delta}


CANDIDATE_SPECS: dict[str, dict[str, Any]] = {
    "av007_orig": {
        "input_mode": "sequence",
        "lr": 3e-4,
        "weight_decay": 1e-3,
        "epochs": 30,
        "patience": 6,
        "batch_size": 64,
        "label_smoothing": 0.1,
        "warmup_fraction": 0.1,
        "gradient_clip": 1.0,
        "precision": "bf16",
        "model_kwargs": {"dropout": 0.2},
    },
    "av011_seq_poe_moddrop": {
        "input_mode": "sequence",
        "lr": 1e-4,
        "weight_decay": 0.05,
        "epochs": 35,
        "patience": 8,
        "batch_size": 64,
        "label_smoothing": 0.05,
        "warmup_fraction": 0.1,
        "gradient_clip": 1.0,
        "precision": "bf16",
        "model_kwargs": {"family": "cross_attention", "dim": 128, "heads": 4, "dropout": 0.35, "drop_a": 0.15, "drop_v": 0.35},
    },
    "av008_poe_res": {
        "input_mode": "compact",
        "lr": 1e-4,
        "weight_decay": 0.05,
        "epochs": 40,
        "patience": 10,
        "batch_size": 64,
        "label_smoothing": 0.05,
        "warmup_fraction": 0.1,
        "gradient_clip": 1.0,
        "precision": "fp32",
        "model_kwargs": {"hidden": 128, "dropout": 0.45},
    },
    "av009_penult_moddrop_poe": {
        "input_mode": "compact",
        "lr": 1e-4,
        "weight_decay": 0.05,
        "epochs": 40,
        "patience": 10,
        "batch_size": 64,
        "label_smoothing": 0.05,
        "warmup_fraction": 0.1,
        "gradient_clip": 1.0,
        "precision": "fp32",
        "model_kwargs": {"proj_dim": 128, "dropout": 0.45, "drop_a": 0.15, "drop_v": 0.35},
    },
    "av010_uncertainty_gated_poe": {
        "input_mode": "compact",
        "lr": 1e-4,
        "weight_decay": 0.05,
        "epochs": 40,
        "patience": 10,
        "batch_size": 64,
        "label_smoothing": 0.05,
        "warmup_fraction": 0.1,
        "gradient_clip": 1.0,
        "precision": "fp32",
        "model_kwargs": {"proj_dim": 96, "dropout": 0.45, "drop_a": 0.15, "drop_v": 0.35, "max_gate_shift": 0.5},
    },
    "av012_uncertainty_gate_only": {
        "input_mode": "compact",
        "lr": 3e-4,
        "weight_decay": 0.02,
        "epochs": 40,
        "patience": 10,
        "batch_size": 64,
        "label_smoothing": 0.0,
        "warmup_fraction": 0.1,
        "gradient_clip": 1.0,
        "precision": "fp32",
        "model_kwargs": {"hidden": 32, "dropout": 0.25, "max_gate_shift": 0.6},
    },
    "av013_bounded_audio_prior_poe": {
        "input_mode": "compact",
        "lr": 3e-5,
        "weight_decay": 0.1,
        "epochs": 40,
        "patience": 12,
        "batch_size": 64,
        "label_smoothing": 0.05,
        "warmup_fraction": 0.15,
        "gradient_clip": 1.0,
        "precision": "fp32",
        "model_kwargs": {"proj_dim": 96, "dropout": 0.5, "drop_a": 0.15, "drop_v": 0.45, "max_delta": 0.6, "noise_std_a": 0.10, "noise_std_v": 0.25},
    },
    "av014_bounded_gated_poe": {
        "input_mode": "compact",
        "lr": 3e-5,
        "weight_decay": 0.1,
        "epochs": 40,
        "patience": 12,
        "batch_size": 64,
        "label_smoothing": 0.05,
        "warmup_fraction": 0.15,
        "gradient_clip": 1.0,
        "precision": "fp32",
        "model_kwargs": {"proj_dim": 64, "dropout": 0.5, "drop_a": 0.15, "drop_v": 0.45, "max_gate_shift": 0.25, "max_delta": 0.5, "noise_std_v": 0.25},
    },
    "av015_smooth_penult_tanh_poe": {
        "input_mode": "compact",
        "lr": 2e-5,
        "weight_decay": 0.1,
        "epochs": 45,
        "patience": 15,
        "batch_size": 64,
        "label_smoothing": 0.05,
        "warmup_fraction": 0.15,
        "gradient_clip": 1.0,
        "precision": "fp32",
        "model_kwargs": {"proj_dim": 128, "dropout": 0.5, "drop_a": 0.15, "drop_v": 0.40, "max_delta": 0.8, "noise_std_a": 0.10, "noise_std_v": 0.20},
    },
    "av016_cal_poe_penult_res": {
        "input_mode": "compact",
        "lr": 3e-5,
        "weight_decay": 0.1,
        "epochs": 40,
        "patience": 12,
        "batch_size": 64,
        "label_smoothing": 0.05,
        "warmup_fraction": 0.15,
        "gradient_clip": 1.0,
        "precision": "fp32",
        "model_kwargs": {"proj_dim": 96, "dropout": 0.5, "drop_a": 0.15, "drop_v": 0.45, "max_delta": 0.6, "noise_std_a": 0.10, "noise_std_v": 0.25},
    },
}


def build_candidate_model(name: str, kwargs: dict[str, Any]) -> nn.Module:
    builders = {
        "av007_orig": AV007BaselinePreserving,
        "av011_seq_poe_moddrop": SeqPoeModDropFusion,
        "av008_poe_res": CompactPoeResidualFusion,
        "av009_penult_moddrop_poe": PenultModDropPoeFusion,
        "av010_uncertainty_gated_poe": UncertaintyGatedPoeFusion,
        "av012_uncertainty_gate_only": UncertaintyGateOnlyFusion,
        "av013_bounded_audio_prior_poe": BoundedAudioPriorPenultPoeFusion,
        "av014_bounded_gated_poe": BoundedGatedPenultPoeFusion,
        "av015_smooth_penult_tanh_poe": BoundedAudioPriorPenultPoeFusion,
        "av016_cal_poe_penult_res": CalibratedPoePenultFusion,
    }
    if name not in builders:
        raise ValueError(f"Unknown fusion candidate: {name}")
    return builders[name](**kwargs)


def _optimizer_groups(model: nn.Module, lr: float, weight_decay: float) -> list[dict[str, Any]]:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith("bias") or name in {"u_a", "u_v", "s_a", "s_tv", "log_tau", "class_bias"}:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
    return groups


# ---------------------------------------------------------------------------
# Fit & Evaluation Loops
# ---------------------------------------------------------------------------

def _make_loader(ds: Dataset, input_mode: str, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    collate_fn = collate_seq_sidecar if input_mode == "sequence" else collate_compact
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, collate_fn=collate_fn, generator=gen)


def fit_fold(
    candidate: str,
    fold: int,
    train_ds: Dataset,
    val_ds: Dataset,
    out_dir: Path,
    device: torch.device,
    seed: int = 2026,
    spec_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    spec = json.loads(json.dumps(CANDIDATE_SPECS[candidate]))
    if spec_override:
        spec.update(spec_override)
    if device.type != "cuda" and spec["precision"] != "fp32":
        spec["precision"] = "fp32"

    out_dir.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    model = build_candidate_model(candidate, spec["model_kwargs"]).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    cfg_record = {"candidate": candidate, "fold": fold, "seed": seed, "trainable_params": param_count, **spec}
    write_json(out_dir / "config.json", cfg_record)

    train_loader = _make_loader(train_ds, spec["input_mode"], spec["batch_size"], True, seed)
    val_loader = _make_loader(val_ds, spec["input_mode"], spec["batch_size"], False, seed)

    optimizer = torch.optim.AdamW(_optimizer_groups(model, spec["lr"], spec["weight_decay"]))
    sched = schedule(optimizer, len(train_loader) * spec["epochs"], spec["warmup_fraction"])
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    train_cfg = {
        "accumulation_steps": 1,
        "precision": spec["precision"],
        "label_smoothing": spec["label_smoothing"],
        "gradient_clip": spec["gradient_clip"],
        "log_every_batches": 999999,
    }

    val_refs = _compute_reference_baselines(val_ds.labels, val_ds.pa, val_ds.pv)
    write_json(out_dir / "val_references.json", val_refs)

    best, stale, best_epoch = -math.inf, 0, -1
    history, best_val_metrics, best_val_rows = [], None, None
    epochs_jsonl = out_dir / "epochs.jsonl"
    if epochs_jsonl.exists():
        epochs_jsonl.unlink()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, spec["epochs"] + 1):
        if stale >= spec["patience"]:
            break
        t0 = time.perf_counter()
        tm = train_epoch(model, train_loader, optimizer, sched, scaler, device, train_cfg)
        vm, vr = evaluate_model(model, val_loader, device, NUM_CLASSES, spec["precision"])
        improved = vm["uar"] > best
        row = {
            "epoch": epoch,
            "train": tm,
            "val": vm,
            "seconds": time.perf_counter() - t0,
            "lr": [g["lr"] for g in optimizer.param_groups],
            "selected": improved,
        }
        history.append(row)
        with epochs_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        if improved:
            best, stale, best_epoch = vm["uar"], 0, epoch
            best_val_metrics, best_val_rows = vm, vr
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "config": cfg_record,
                    "epoch": best_epoch,
                    "val_metrics": vm,
                },
                out_dir / "best.pt",
            )
        else:
            stale += 1

    fit_summary = {
        "candidate": candidate,
        "fold": fold,
        "seed": seed,
        "trainable_params": param_count,
        "best_epoch": best_epoch,
        "selection_metric": "uar",
        "best_validation_value": best,
        "epochs_completed": len(history),
        "test_evaluated": False,
        "val_metrics": best_val_metrics,
        "val_references": val_refs,
        "delta_vs_AV003_pp": round((best - val_refs["AV003_linear_060_040"]["uar"]) * 100, 3),
        "delta_vs_PoE_fixed_pp": round((best - val_refs["PoE_fixed_060_040"]["uar"]) * 100, 3),
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }
    write_json(out_dir / "fit_summary.json", fit_summary)
    write_fit_report(out_dir, history, fit_summary)

    val_dir = out_dir / "best_validation"
    write_classification_report(val_dir, best_val_metrics, CLASSES, f"{candidate} Validation fold {fold} (ep {best_epoch})")
    write_json(val_dir / "metrics.json", {"fold": fold, "epoch": best_epoch, "classes": CLASSES, "metrics": best_val_metrics})
    write_predictions(val_dir / "predictions.csv", best_val_rows, CLASSES)
    return fit_summary


def evaluate_locked_test(
    ckpt_path: Path,
    test_ds: CompactFusionDataset,
    test_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = build_candidate_model(cfg["candidate"], cfg["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)
    model.eval()

    loader = _make_loader(test_ds, cfg["input_mode"], cfg["batch_size"], False, cfg["seed"])
    precision = "fp32" if device.type != "cuda" else cfg["precision"]
    metrics, rows = evaluate_model(model, loader, device, NUM_CLASSES, precision)
    test_refs = _compute_reference_baselines(test_ds.labels, test_ds.pa, test_ds.pv)

    test_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "candidate": cfg["candidate"],
        "fold": cfg["fold"],
        "selected_epoch": ckpt["epoch"],
        "classes": CLASSES,
        "metrics": metrics,
        "test_references": test_refs,
        "delta_vs_AV003_pp": round((metrics["uar"] - test_refs["AV003_linear_060_040"]["uar"]) * 100, 3),
        "delta_vs_PoE_fixed_pp": round((metrics["uar"] - test_refs["PoE_fixed_060_040"]["uar"]) * 100, 3),
    }
    write_json(test_dir / "metrics.json", result)
    write_predictions(test_dir / "predictions.csv", rows, CLASSES)
    write_classification_report(test_dir, metrics, CLASSES, f"{cfg['candidate']} Test fold {cfg['fold']} (ep {ckpt['epoch']})")
    return result


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def cmd_inspect(args: argparse.Namespace) -> None:
    paths = resolve_crema_paths(args.manifest, args.splits, args.runs_root, args.seq_cache_root, args.sidecar_root)
    report: dict[str, Any] = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "hf_home": os.environ.get("HF_HOME"),
        "hf_hub_cache": os.environ.get("HF_HUB_CACHE"),
        "resolved_paths": {k: str(v) if v else None for k, v in paths.items()},
        "first_npz_exists": None,
        "c010_checkpoints": {},
        "v004_checkpoints": {},
        "seq_cache_fold02": {},
        "sidecars_fold02": {},
    }
    if paths["manifest"] and paths["manifest"].is_file():
        first_line = json.loads(paths["manifest"].read_text(encoding="utf-8").splitlines()[0])
        report["first_npz_path"] = first_line.get("prepared_path")
        report["first_npz_exists"] = Path(first_line["prepared_path"]).is_file() if first_line.get("prepared_path") else False
    if paths["runs_root"]:
        for f in range(5):
            ac = parent_ckpt_path(paths["runs_root"], "audio", f)
            vc = parent_ckpt_path(paths["runs_root"], "visual", f)
            report["c010_checkpoints"][str(f)] = {"path": str(ac), "exists": ac.is_file()}
            report["v004_checkpoints"][str(f)] = {"path": str(vc), "exists": vc.is_file()}
    if paths["seq_cache_root"]:
        for f in (0, 2):
            for part in ("train", "val"):
                p = paths["seq_cache_root"] / f"fold{f}" / part / "index.json"
                report["seq_cache_fold02"][f"f{f}_{part}"] = p.is_file()
    if paths["sidecar_root"]:
        for f in (0, 2):
            for part in ("train", "val"):
                p = paths["sidecar_root"] / f"{f}_{part}_sidecar.json"
                report["sidecars_fold02"][f"f{f}_{part}"] = p.is_file()
    print(json.dumps(report, indent=2, ensure_ascii=False))


def cmd_extract(args: argparse.Namespace) -> None:
    paths = resolve_crema_paths(args.manifest, args.splits, args.runs_root, args.seq_cache_root, args.sidecar_root)
    device = torch.device(args.device)
    cache_dir = Path(args.cache_dir)
    results = []
    for f in args.folds:
        res = extract_compact_fold(
            paths=paths,
            fold=f,
            cache_dir=cache_dir,
            partitions=args.partitions,
            device=device,
            precision=args.precision,
            audio_batch_size=args.audio_batch_size,
            visual_batch_size=args.visual_batch_size,
            num_workers=args.num_workers,
            overwrite=args.overwrite,
        )
        results.append(res)
    write_json(cache_dir / "extract_summary.json", results)


def _format_screening_markdown(rows: list[dict[str, Any]], folds: list[int]) -> str:
    lines = [
        "# CREMA-D Stage 1 Validation-Only Screening Summary",
        "",
        "| Candidate | Mode | Params | "
        + " | ".join(f"F{f} Val UAR" for f in folds)
        + " | Mean Val UAR | Δ vs AV003 | Δ vs PoE | Per-Class Val Recall (Mean %) |",
        "|---|---|---:|" + "|".join("---:" for _ in folds) + "|---:|---:|---:|---|",
    ]
    for r in rows:
        fvals = " | ".join(f"{r['per_fold'][str(f)]['uar']*100:.2f}%" for f in folds)
        rec = ", ".join(f"{c}:{r['mean_class_recall'][c]*100:.1f}" for c in CLASSES)
        lines.append(
            f"| {r['name']} | {r['mode']} | {r['params']} | {fvals} | "
            f"**{r['mean_uar']*100:.2f}%** | {r['delta_av003_pp']:+.2f} pp | {r['delta_poe_pp']:+.2f} pp | {rec} |"
        )
    return "\n".join(lines) + "\n"


def cmd_screen(args: argparse.Namespace) -> None:
    paths = resolve_crema_paths(args.manifest, args.splits, args.runs_root, args.seq_cache_root, args.sidecar_root)
    device = torch.device(args.device)
    cache_dir = Path(args.cache_dir)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    folds = list(args.folds)
    candidates = list(args.candidates)

    seq_datasets: dict[tuple[int, str], FastSequenceSidecarDataset] = {}
    compact_datasets: dict[tuple[int, str], CompactFusionDataset] = {}

    if any(CANDIDATE_SPECS[c]["input_mode"] == "sequence" for c in candidates):
        if paths["seq_cache_root"] and paths["sidecar_root"]:
            for f in folds:
                for part in ("train", "val"):
                    sc_dir = paths["seq_cache_root"] / f"fold{f}" / part
                    sp = paths["sidecar_root"] / f"{f}_{part}_sidecar.json"
                    if (sc_dir / "index.json").is_file() and sp.is_file():
                        print(f"[screen] Loading Fold {f} {part} sequence cache...", flush=True)
                        seq_datasets[(f, part)] = FastSequenceSidecarDataset(sc_dir, sp)

    if any(CANDIDATE_SPECS[c]["input_mode"] == "compact" for c in candidates):
        for f in folds:
            for part in ("train", "val"):
                pt = cache_dir / f"fold{f}" / f"{part}.pt"
                if not pt.is_file():
                    extract_compact_fold(
                        paths, f, cache_dir, ["train", "val"], device,
                        precision="bf16" if device.type == "cuda" else "fp32",
                    )
                compact_datasets[(f, part)] = CompactFusionDataset(pt)

    # Collect fixed reference rows on val
    ref_source = compact_datasets if (folds[0], "val") in compact_datasets else seq_datasets
    summary_rows = []
    for ref_key, label_name in [
        ("C010_audio_only", "C010_audio_only"),
        ("V004_visual_only", "V004_visual_only"),
        ("AV003_linear_060_040", "AV003_fixed_linear"),
        ("PoE_fixed_060_040", "PoE_fixed_060_040"),
    ]:
        per_fold = {}
        for f in folds:
            ds = ref_source[(f, "val")]
            refs = _compute_reference_baselines(ds.labels, ds.pa, ds.pv)
            per_fold[str(f)] = refs[ref_key]
        mean_uar = sum(per_fold[str(f)]["uar"] for f in folds) / len(folds)
        av003_mean = sum(
            _compute_reference_baselines(ref_source[(f, "val")].labels, ref_source[(f, "val")].pa, ref_source[(f, "val")].pv)[
                "AV003_linear_060_040"
            ]["uar"]
            for f in folds
        ) / len(folds)
        poe_mean = sum(
            _compute_reference_baselines(ref_source[(f, "val")].labels, ref_source[(f, "val")].pa, ref_source[(f, "val")].pv)[
                "PoE_fixed_060_040"
            ]["uar"]
            for f in folds
        ) / len(folds)
        mean_rec = {
            c: sum(per_fold[str(f)]["per_class_recall"][c] for f in folds) / len(folds)
            for c in CLASSES
        }
        summary_rows.append({
            "name": label_name,
            "mode": "reference",
            "params": 0,
            "per_fold": per_fold,
            "mean_uar": mean_uar,
            "delta_av003_pp": (mean_uar - av003_mean) * 100,
            "delta_poe_pp": (mean_uar - poe_mean) * 100,
            "mean_class_recall": mean_rec,
        })

    av003_ref_mean = next(r["mean_uar"] for r in summary_rows if r["name"] == "AV003_fixed_linear")
    poe_ref_mean = next(r["mean_uar"] for r in summary_rows if r["name"] == "PoE_fixed_060_040")

    for cand in candidates:
        spec = CANDIDATE_SPECS[cand]
        ds_map = seq_datasets if spec["input_mode"] == "sequence" else compact_datasets
        if not all((f, "train") in ds_map and (f, "val") in ds_map for f in folds):
            print(f"[screen] Skipping {cand}: missing {spec['input_mode']} cache for folds {folds}", flush=True)
            continue
        per_fold = {}
        params = 0
        for f in folds:
            res = fit_fold(
                cand,
                f,
                ds_map[(f, "train")],
                ds_map[(f, "val")],
                out_root / cand / f"fold{f}",
                device,
                seed=args.seed,
            )
            params = res["trainable_params"]
            vm = res["val_metrics"]
            per_fold[str(f)] = {
                "uar": vm["uar"],
                "wa": vm["wa"],
                "macro_f1": vm["macro_f1"],
                "best_epoch": res["best_epoch"],
                "per_class_recall": {c: vm["recall"][i] for i, c in enumerate(CLASSES)},
            }
            print(
                f"[screen] {cand} Fold {f}: val UAR={vm['uar']*100:.2f}% (ep {res['best_epoch']}, "
                f"dAV003={res['delta_vs_AV003_pp']:+.2f}pp, dPoE={res['delta_vs_PoE_fixed_pp']:+.2f}pp)",
                flush=True,
            )
        mean_uar = sum(per_fold[str(f)]["uar"] for f in folds) / len(folds)
        mean_rec = {
            c: sum(per_fold[str(f)]["per_class_recall"][c] for f in folds) / len(folds)
            for c in CLASSES
        }
        summary_rows.append({
            "name": cand,
            "mode": spec["input_mode"],
            "params": params,
            "per_fold": per_fold,
            "mean_uar": mean_uar,
            "delta_av003_pp": (mean_uar - av003_ref_mean) * 100,
            "delta_poe_pp": (mean_uar - poe_ref_mean) * 100,
            "mean_class_recall": mean_rec,
        })

    write_json(out_root / "screen_summary.json", summary_rows)
    md = _format_screening_markdown(summary_rows, folds)
    (out_root / "screen_summary.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


def cmd_confirm(args: argparse.Namespace) -> None:
    paths = resolve_crema_paths(args.manifest, args.splits, args.runs_root, args.seq_cache_root, args.sidecar_root)
    device = torch.device(args.device)
    cand = args.candidate
    spec = CANDIDATE_SPECS[cand]
    if spec["input_mode"] != "compact":
        raise ValueError("5-fold confirmation currently expects compact cache candidate; use AV008..AV010 or AV012")
    cache_dir = Path(args.cache_dir)
    out_root = Path(args.output_dir) / cand
    out_root.mkdir(parents=True, exist_ok=True)
    folds = list(args.folds)

    for f in folds:
        if not all((cache_dir / f"fold{f}" / f"{p}.pt").is_file() for p in ("train", "val", "test")):
            extract_compact_fold(
                paths, f, cache_dir, ["train", "val", "test"], device,
                precision="bf16" if device.type == "cuda" else "fp32",
            )

    fold_reports = []
    # 1) Strictly fit & select on train/val ONLY for all 5 folds first
    for f in folds:
        train_ds = CompactFusionDataset(cache_dir / f"fold{f}" / "train.pt")
        val_ds = CompactFusionDataset(cache_dir / f"fold{f}" / "val.pt")
        fit_fold(cand, f, train_ds, val_ds, out_root / f"fold{f}" / "fit", device, seed=args.seed)

    # 2) Once-only independent test evaluation across locked best.pt checkpoints
    for f in folds:
        test_ds = CompactFusionDataset(cache_dir / f"fold{f}" / "test.pt")
        ckpt = out_root / f"fold{f}" / "fit" / "best.pt"
        fit_sum = json.loads((out_root / f"fold{f}" / "fit" / "fit_summary.json").read_text(encoding="utf-8"))
        test_res = evaluate_locked_test(ckpt, test_ds, out_root / f"fold{f}" / "test", device)
        fold_reports.append({"fold": f, "fit": fit_sum, "test": test_res})
        print(
            f"[confirm-5fold] {cand} Fold {f}: val UAR={fit_sum['val_metrics']['uar']*100:.2f}%, "
            f"TEST UAR={test_res['metrics']['uar']*100:.2f}% "
            f"(dAV003={test_res['delta_vs_AV003_pp']:+.2f}pp, dPoE={test_res['delta_vs_PoE_fixed_pp']:+.2f}pp)",
            flush=True,
        )

    def _agg(getter) -> dict[str, float]:
        vals = np.array([getter(r) for r in fold_reports], dtype=float)
        return {"mean": float(vals.mean()), "std": float(vals.std(ddof=0))}

    summary = {
        "candidate": cand,
        "folds": folds,
        "seed": args.seed,
        "val_uar": _agg(lambda r: r["fit"]["val_metrics"]["uar"]),
        "test_uar": _agg(lambda r: r["test"]["metrics"]["uar"]),
        "test_wa": _agg(lambda r: r["test"]["metrics"]["wa"]),
        "test_macro_f1": _agg(lambda r: r["test"]["metrics"]["macro_f1"]),
        "ref_AV003_test_uar": _agg(lambda r: r["test"]["test_references"]["AV003_linear_060_040"]["uar"]),
        "ref_PoE_test_uar": _agg(lambda r: r["test"]["test_references"]["PoE_fixed_060_040"]["uar"]),
        "ref_C010_test_uar": _agg(lambda r: r["test"]["test_references"]["C010_audio_only"]["uar"]),
        "ref_V004_test_uar": _agg(lambda r: r["test"]["test_references"]["V004_visual_only"]["uar"]),
        "per_class_test_recall_mean": {
            c: float(np.mean([r["test"]["metrics"]["recall"][i] for r in fold_reports]))
            for i, c in enumerate(CLASSES)
        },
        "per_class_AV003_test_recall_mean": {
            c: float(np.mean([r["test"]["test_references"]["AV003_linear_060_040"]["per_class_recall"][c] for r in fold_reports]))
            for c in CLASSES
        },
        "folds_detail": fold_reports,
    }
    write_json(out_root / "five_fold_summary.json", summary)
    print(json.dumps({
        k: summary[k]
        for k in ("candidate", "val_uar", "test_uar", "test_macro_f1", "ref_AV003_test_uar", "ref_PoE_test_uar",
                  "per_class_test_recall_mean", "per_class_AV003_test_recall_mean")
    }, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--manifest", default=None)
    common.add_argument("--splits", default=None)
    common.add_argument("--runs-root", default=None)
    common.add_argument("--seq-cache-root", default=None)
    common.add_argument("--sidecar-root", default=None)
    common.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    sub.add_parser("inspect-remote", parents=[common])

    ex = sub.add_parser("extract-compact", parents=[common])
    ex.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ex.add_argument("--partitions", nargs="+", default=["train", "val", "test"])
    ex.add_argument("--cache-dir", default="/root/autodl-tmp/ser-compact-cache/CREMA-D")
    ex.add_argument("--precision", default="bf16", choices=["fp32", "bf16"])
    ex.add_argument("--audio-batch-size", type=int, default=16)
    ex.add_argument("--visual-batch-size", type=int, default=32)
    ex.add_argument("--num-workers", type=int, default=2)
    ex.add_argument("--overwrite", action="store_true")

    sc = sub.add_parser("screen", parents=[common])
    sc.add_argument("--folds", nargs="+", type=int, default=[0, 2])
    sc.add_argument("--candidates", nargs="+", default=list(CANDIDATE_SPECS.keys()))
    sc.add_argument("--cache-dir", default="/root/autodl-tmp/ser-compact-cache/CREMA-D")
    sc.add_argument("--output-dir", default="/root/autodl-tmp/ser-runs/CREMA-D/multimodal/screening_minimal")
    sc.add_argument("--seed", type=int, default=2026)

    cf = sub.add_parser("confirm-5fold", parents=[common])
    cf.add_argument("--candidate", required=True, choices=list(CANDIDATE_SPECS.keys()))
    cf.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    cf.add_argument("--cache-dir", default="/root/autodl-tmp/ser-compact-cache/CREMA-D")
    cf.add_argument("--output-dir", default="/root/autodl-tmp/ser-runs/CREMA-D/multimodal")
    cf.add_argument("--seed", type=int, default=2026)

    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.cmd == "inspect-remote":
        cmd_inspect(args)
    elif args.cmd == "extract-compact":
        cmd_extract(args)
    elif args.cmd == "screen":
        cmd_screen(args)
    elif args.cmd == "confirm-5fold":
        cmd_confirm(args)


if __name__ == "__main__":
    main()
