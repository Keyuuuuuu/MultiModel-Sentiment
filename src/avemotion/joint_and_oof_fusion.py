"""Co-adaptive joint cross-modal fusion, unbiased calibration, and speaker-OOF helpers."""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from .datasets import CLIP_MEAN, CLIP_STD
from .metrics import classification_metrics
from .models import SecondsPositionEncoding, build_model, masked_mean, masked_stats


def make_inner_oof_folds(
    records: list[dict[str, Any]],
    num_inner_folds: int = 4,
    seed: int = 2026,
    group_key: str = "speaker",
) -> list[dict[str, Any]]:
    """Build speaker-disjoint inner folds partitioning `records` into train/val OOF splits."""
    if num_inner_folds < 2:
        raise ValueError("num_inner_folds must be >= 2")
    if not records:
        raise ValueError("Empty records for inner OOF split")

    classes = sorted({int(r["label"]) for r in records})
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        grp = row.get(group_key) or row["group_id"]
        groups[str(grp)].append(row)

    if len(groups) < num_inner_folds:
        raise ValueError(
            f"Need at least {num_inner_folds} distinct '{group_key}' groups for OOF, got {len(groups)}"
        )

    rng = random.Random(seed)
    group_names = sorted(groups)
    rng.shuffle(group_names)
    # Sort descending by group size so larger speakers distribute evenly first.
    group_names.sort(key=lambda g: len(groups[g]), reverse=True)

    buckets: list[list[str]] = [[] for _ in range(num_inner_folds)]
    bucket_class_counts = [{c: 0 for c in classes} for _ in range(num_inner_folds)]
    bucket_sizes = [0] * num_inner_folds

    for gname in group_names:
        g_rows = groups[gname]
        g_counts = {c: 0 for c in classes}
        for r in g_rows:
            c = int(r["label"])
            g_counts[c] = g_counts.get(c, 0) + 1
        # Prioritize bins still missing classes present in this speaker, then smallest total count.
        best_idx = min(
            range(num_inner_folds),
            key=lambda b: (
                -sum(1 for c, cnt in g_counts.items() if cnt > 0 and bucket_class_counts[b][c] == 0),
                bucket_sizes[b],
                sum(abs(bucket_class_counts[b][c]) for c in classes if g_counts[c] > 0),
            ),
        )
        buckets[best_idx].append(gname)
        bucket_sizes[best_idx] += len(g_rows)
        for c, cnt in g_counts.items():
            bucket_class_counts[best_idx][c] += cnt

    all_ids = [r["sample_id"] for r in records]
    folds: list[dict[str, Any]] = []
    seen_val: set[str] = set()
    for idx in range(num_inner_folds):
        val_groups = set(buckets[idx])
        val_ids = sorted(r["sample_id"] for g in val_groups for r in groups[g])
        val_set = set(val_ids)
        train_ids = sorted(sid for sid in all_ids if sid not in val_set)
        val_classes = {int(r["label"]) for r in records if r["sample_id"] in val_set}
        train_classes = {int(r["label"]) for r in records if r["sample_id"] not in val_set}
        if val_classes != set(classes) or train_classes != set(classes):
            raise ValueError(
                f"Inner OOF fold {idx} missing classes (val={sorted(val_classes)}, train={sorted(train_classes)})"
            )
        seen_val.update(val_ids)
        folds.append(
            {
                "inner_fold": idx,
                "train": train_ids,
                "val": val_ids,
                "val_groups": sorted(val_groups),
            }
        )
    if len(seen_val) != len(records):
        raise ValueError("Inner OOF folds do not partition records cleanly")
    return folds


class PairedEmotionDataset(Dataset):
    """Load audio waveform + visual face frames together with optional cross-speaker augmentations."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        training: bool = False,
        max_audio_samples: int | None = None,
        aug_config: dict[str, Any] | None = None,
    ) -> None:
        self.records = list(records)
        self.training = bool(training)
        self.max_audio_samples = max_audio_samples
        cfg = dict(aug_config or {})
        self.flip_prob = float(cfg.get("flip_prob", 0.5))
        self.color_jitter_prob = float(cfg.get("color_jitter_prob", 0.6))
        self.brightness_jitter = float(cfg.get("brightness_jitter", 0.15))
        self.contrast_jitter = float(cfg.get("contrast_jitter", 0.15))
        self.cutout_prob = float(cfg.get("cutout_prob", 0.5))
        self.cutout_blocks = int(cfg.get("cutout_blocks", 2))
        self.frame_drop_prob = float(cfg.get("frame_drop_prob", 0.35))
        self.max_frame_drop_frac = float(cfg.get("max_frame_drop_frac", 0.25))
        self.min_keep_frames = int(cfg.get("min_keep_frames", 2))
        self.gain_prob = float(cfg.get("gain_prob", 0.7))
        self.audio_noise_prob = float(cfg.get("audio_noise_prob", 0.5))
        self.audio_noise_std = float(cfg.get("audio_noise_std", 0.02))
        self.time_mask_prob = float(cfg.get("time_mask_prob", 0.5))
        self.clip_mean = torch.tensor(CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        self.clip_std = torch.tensor(CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1)

    def __len__(self) -> int:
        return len(self.records)

    def _center_crop_audio(self, wav: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
        if self.max_audio_samples is None or len(wav) <= self.max_audio_samples:
            return wav
        start = (len(wav) - self.max_audio_samples) // 2
        return wav[start : start + self.max_audio_samples]

    def _augment_audio(self, audio: torch.Tensor) -> torch.Tensor:
        if float(torch.rand(())) < self.gain_prob:
            gain = 0.75 + 0.50 * float(torch.rand(()))
            audio = audio * gain
        if float(torch.rand(())) < self.audio_noise_prob and audio.numel() > 0:
            sigma = self.audio_noise_std * float(torch.rand(()))
            audio = audio + torch.randn_like(audio) * sigma
        if float(torch.rand(())) < self.time_mask_prob and audio.numel() > 32:
            n_spans = 1 if audio.numel() < 1600 else 2
            max_span = max(1, int(audio.numel() * 0.08))
            for _ in range(n_spans):
                span = int(torch.randint(1, max_span + 1, ()))
                start = int(torch.randint(0, max(1, audio.numel() - span + 1), ()))
                audio = audio.clone()
                audio[start : start + span] = 0.0
        return audio

    def _augment_frames(
        self,
        frames_01: torch.Tensor,
        frame_mask: torch.Tensor,
        frame_times_s: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Clip-coherent horizontal flip mirrors the entire sequence consistently.
        if float(torch.rand(())) < self.flip_prob:
            frames_01 = frames_01.flip(-1)

        if float(torch.rand(())) < self.color_jitter_prob:
            contrast = 1.0 + (2.0 * float(torch.rand(())) - 1.0) * self.contrast_jitter
            brightness = (2.0 * float(torch.rand(())) - 1.0) * self.brightness_jitter
            channel_shift = (torch.rand(1, 3, 1, 1) * 2.0 - 1.0) * 0.04
            clip_mean = frames_01.mean(dim=(-2, -1), keepdim=True)
            frames_01 = ((frames_01 - clip_mean) * contrast + clip_mean + brightness + channel_shift).clamp(0.0, 1.0)

        valid_idx = torch.nonzero(frame_mask, as_tuple=False).flatten()
        if len(valid_idx) > self.min_keep_frames and float(torch.rand(())) < self.frame_drop_prob:
            max_drop = min(
                len(valid_idx) - self.min_keep_frames,
                max(1, int(math.floor(len(valid_idx) * self.max_frame_drop_frac))),
            )
            if max_drop >= 1:
                n_drop = int(torch.randint(1, max_drop + 1, ()))
                perm = torch.randperm(len(valid_idx))[:n_drop]
                drop_positions = valid_idx[perm]
                frame_mask = frame_mask.clone()
                frame_mask[drop_positions] = False
                frames_01 = frames_01.clone()
                frames_01[drop_positions] = 0.0
                frame_times_s = frame_times_s.clone()
                frame_times_s[drop_positions] = 0.0

        return frames_01, frame_mask, frame_times_s

    def _apply_cutout(self, frames_norm: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        if float(torch.rand(())) >= self.cutout_prob or frames_norm.numel() == 0:
            return frames_norm
        frames_norm = frames_norm.clone()
        _, _, h, w = frames_norm.shape
        for _ in range(self.cutout_blocks):
            bh = max(4, int(h * (0.12 + 0.16 * float(torch.rand(())))))
            bw = max(4, int(w * (0.12 + 0.16 * float(torch.rand(())))))
            y0 = int(torch.randint(0, max(1, h - bh + 1), ()))
            x0 = int(torch.randint(0, max(1, w - bw + 1), ()))
            frames_norm[:, :, y0 : y0 + bh, x0 : x0 + bw] = 0.0
        frames_norm[~frame_mask] = 0.0
        return frames_norm

    @staticmethod
    def _decode_frames_from_npz(data: Any, sample_id: str) -> np.ndarray:
        if "frames_jpg" in data:
            import cv2

            buf = np.asarray(data["frames_jpg"], dtype=np.uint8)
            lengths = np.asarray(data["jpg_lengths"], dtype=np.int64)
            decoded: list[np.ndarray] = []
            pos = 0
            for ln in lengths.tolist():
                end = pos + int(ln)
                bgr = cv2.imdecode(buf[pos:end], cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError(f"Failed JPEG decode for {sample_id}")
                decoded.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                pos = end
            return np.stack(decoded, axis=0)
        return np.asarray(data["frames"], dtype=np.uint8)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.records[index]
        with np.load(row["prepared_path"], allow_pickle=False) as data:
            raw_wav = np.asarray(data["audio"], dtype=np.float32)
            raw_frames = self._decode_frames_from_npz(data, row["sample_id"])
            frame_mask = torch.as_tensor(np.asarray(data["frame_mask"], dtype=bool), dtype=torch.bool)
            frame_times_s = torch.as_tensor(np.asarray(data["frame_times_s"], dtype=np.float32), dtype=torch.float32)

        raw_wav = self._center_crop_audio(raw_wav)
        raw_wav = (raw_wav - raw_wav.mean()) / np.sqrt(raw_wav.var() + 1e-7)
        audio = torch.from_numpy(raw_wav.astype(np.float32, copy=False))
        if self.training:
            audio = self._augment_audio(audio)

        frames_01 = torch.as_tensor(raw_frames.copy(), dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        if self.training:
            frames_01, frame_mask, frame_times_s = self._augment_frames(frames_01, frame_mask, frame_times_s)

        frames_norm = (frames_01 - self.clip_mean) / self.clip_std
        frames_norm = frames_norm.masked_fill(~frame_mask[:, None, None, None], 0.0)
        if self.training:
            frames_norm = self._apply_cutout(frames_norm, frame_mask)

        return {
            "sample_id": row["sample_id"],
            "label": int(row["label"]),
            "audio": audio,
            "audio_mask": torch.ones(audio.shape[0], dtype=torch.bool),
            "frames": frames_norm,
            "frame_mask": frame_mask,
            "frame_times_s": frame_times_s.masked_fill(~frame_mask, 0.0),
        }


def collate_paired_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad variable-length paired audio and video frame sequences cleanly."""
    if not items:
        raise ValueError("Empty batch")
    bsz = len(items)
    max_a = max(x["audio"].shape[0] for x in items)
    max_v = max(x["frames"].shape[0] for x in items)
    _, c, h, w = items[0]["frames"].shape

    audio = torch.zeros(bsz, max_a, dtype=torch.float32)
    audio_mask = torch.zeros(bsz, max_a, dtype=torch.bool)
    frames = torch.zeros(bsz, max_v, c, h, w, dtype=torch.float32)
    frame_mask = torch.zeros(bsz, max_v, dtype=torch.bool)
    frame_times_s = torch.zeros(bsz, max_v, dtype=torch.float32)

    for idx, item in enumerate(items):
        la = item["audio"].shape[0]
        lv = item["frames"].shape[0]
        audio[idx, :la] = item["audio"]
        audio_mask[idx, :la] = item["audio_mask"]
        frames[idx, :lv] = item["frames"]
        frame_mask[idx, :lv] = item["frame_mask"]
        frame_times_s[idx, :lv] = item["frame_times_s"]

    return {
        "ids": [x["sample_id"] for x in items],
        "labels": torch.tensor([x["label"] for x in items], dtype=torch.long),
        "audio": audio,
        "audio_mask": audio_mask,
        "frames": frames,
        "frame_mask": frame_mask,
        "frame_times_s": frame_times_s,
    }


class NeutralCalibratedPoeHead(nn.Module):
    """Unconstrained neutral-init (0.5/0.5, T=1.0) PoE calibrator with entropy gate.

    All scalar calibration parameters initialize strictly at neutral symmetry so gradient
    updates are uncompressed near initialization and move smoothly without bounds traps.
    """

    def __init__(
        self,
        num_classes: int,
        use_sample_gate: bool = True,
        class_specific_weights: bool = True,
        max_log_w: float = 2.0,
        max_log_t: float = 2.0,
        max_gate_delta: float = 1.5,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.use_sample_gate = bool(use_sample_gate)
        self.class_specific_weights = bool(class_specific_weights)
        self.max_log_w = float(max_log_w)
        self.max_log_t = float(max_log_t)
        self.max_gate_delta = float(max_gate_delta)

        w_shape = (self.num_classes,) if self.class_specific_weights else (1,)
        self.raw_sa = nn.Parameter(torch.zeros(w_shape))
        self.raw_sv = nn.Parameter(torch.zeros(w_shape))
        self.raw_log_ta = nn.Parameter(torch.tensor(0.0))
        self.raw_log_tv = nn.Parameter(torch.tensor(0.0))
        self.class_bias = nn.Parameter(torch.zeros(self.num_classes))

        if self.use_sample_gate:
            self.gate_proj = nn.Linear(6, 2)
            nn.init.zeros_(self.gate_proj.weight)
            nn.init.zeros_(self.gate_proj.bias)
        else:
            self.gate_proj = None

    def effective_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        wa_raw = torch.exp(self.max_log_w * torch.tanh(self.raw_sa))
        wv_raw = torch.exp(self.max_log_w * torch.tanh(self.raw_sv))
        if wa_raw.numel() == 1:
            wa_raw = wa_raw.expand(self.num_classes)
            wv_raw = wv_raw.expand(self.num_classes)
        # Guarantee exact wa_c + wv_c == 2.0 per class so negative log-probs cannot induce hidden class bias.
        mean_scale = (0.5 * (wa_raw + wv_raw)).clamp(min=1e-8)
        wa = wa_raw / mean_scale
        wv = wv_raw / mean_scale
        ta = torch.exp(self.max_log_t * torch.tanh(self.raw_log_ta))
        tv = torch.exp(self.max_log_t * torch.tanh(self.raw_log_tv))
        return wa, wv, ta, tv

    def _reliability_features(
        self,
        lp_a: torch.Tensor,
        lp_v: torch.Tensor,
        pa_mask: torch.Tensor,
        pv_mask: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            p_a = lp_a.exp()
            p_v = lp_v.exp()
            denom_h = math.log(max(2, self.num_classes))
            h_a = -(p_a * lp_a).sum(dim=-1, keepdim=True) / denom_h
            h_v = -(p_v * lp_v).sum(dim=-1, keepdim=True) / denom_h
            top_a = torch.topk(p_a, k=min(2, self.num_classes), dim=-1).values
            top_v = torch.topk(p_v, k=min(2, self.num_classes), dim=-1).values
            margin_a = (top_a[:, :1] - top_a[:, 1:2]) if top_a.shape[-1] > 1 else top_a[:, :1]
            margin_v = (top_v[:, :1] - top_v[:, 1:2]) if top_v.shape[-1] > 1 else top_v[:, :1]
            agree = (p_a * p_v).sum(dim=-1, keepdim=True)
            both = (pa_mask * pv_mask).detach()
            feat = torch.cat([h_a, h_v, h_a - h_v, margin_a, margin_v, agree], dim=-1)
            return feat * both

    def forward(
        self,
        logits_a: torch.Tensor,
        logits_v: torch.Tensor,
        present_a: torch.Tensor | None = None,
        present_v: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        la = logits_a.float()
        lv = logits_v.float()
        bsz = la.shape[0]
        if present_a is None:
            pa_mask = torch.ones(bsz, 1, dtype=la.dtype, device=la.device)
        else:
            pa_mask = present_a.to(dtype=la.dtype, device=la.device).view(bsz, 1)
        if present_v is None:
            pv_mask = torch.ones(bsz, 1, dtype=lv.dtype, device=lv.device)
        else:
            pv_mask = present_v.to(dtype=lv.dtype, device=lv.device).view(bsz, 1)

        wa, wv, ta, tv = self.effective_weights()
        lp_a = F.log_softmax(la / ta, dim=-1)
        lp_v = F.log_softmax(lv / tv, dim=-1)

        if self.gate_proj is not None:
            feat = self._reliability_features(lp_a, lp_v, pa_mask, pv_mask)
            delta_g = self.max_gate_delta * torch.tanh(self.gate_proj(feat))
            delta_g = delta_g * (pa_mask * pv_mask)
            ga = torch.exp(delta_g[:, 0:1])
            gv = torch.exp(delta_g[:, 1:2])
        else:
            ga = torch.ones(bsz, 1, dtype=la.dtype, device=la.device)
            gv = torch.ones(bsz, 1, dtype=lv.dtype, device=lv.device)

        eff_wa = wa.unsqueeze(0) * ga * pa_mask
        eff_wv = wv.unsqueeze(0) * gv * pv_mask
        # Keep average PoE scaling consistent when both modalities exist vs single-modality fallback.
        denom = (pa_mask + pv_mask).clamp(min=1.0)
        poe = (eff_wa * lp_a + eff_wv * lp_v) / denom + self.class_bias.unsqueeze(0)
        return {
            "logits": poe,
            "lp_a": lp_a,
            "lp_v": lp_v,
            "eff_wa": eff_wa,
            "eff_wv": eff_wv,
        }

    @torch.no_grad()
    def calibration_summary(self) -> dict[str, Any]:
        wa, wv, ta, tv = self.effective_weights()
        share_a = wa / (wa + wv).clamp(min=1e-8)
        summary: dict[str, Any] = {
            "T_a": float(ta.item()),
            "T_v": float(tv.item()),
            "Tv_over_Ta": float((tv / ta.clamp(min=1e-8)).item()),
            "wa_per_class": [float(x) for x in wa.detach().cpu().tolist()],
            "wv_per_class": [float(x) for x in wv.detach().cpu().tolist()],
            "wa_share_per_class": [float(x) for x in share_a.detach().cpu().tolist()],
            "wa_share_mean": float(share_a.mean().item()),
            "class_bias": [float(x) for x in self.class_bias.detach().cpu().tolist()],
            "gate_weight_norm": float(self.gate_proj.weight.detach().norm().item()) if self.gate_proj is not None else 0.0,
        }
        return summary


class DeterministicCrossAttention(nn.Module):
    """Explicit QKV multi-head cross-attention deterministic under CUBLAS and empty-key masks."""

    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
        self.q_proj = nn.Linear(self.dim, self.dim)
        self.k_proj = nn.Linear(self.dim, self.dim)
        self.v_proj = nn.Linear(self.dim, self.dim)
        self.out_proj = nn.Linear(self.dim, self.dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, tq, _ = query.shape
        tk = key.shape[1]
        q = self.q_proj(query).view(bsz, tq, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(bsz, tk, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(bsz, tk, self.heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Keep safe finite mask value across fp16/bf16/fp32 and prevent NaN when key_mask is all False.
        has_any_key = key_mask.any(dim=1, keepdim=True)
        safe_mask = torch.where(has_any_key, key_mask, torch.ones_like(key_mask))
        scores = scores.masked_fill(~safe_mask[:, None, None, :], -1e4)
        attn = torch.softmax(scores.float(), dim=-1).to(v.dtype)
        attn = self.dropout(attn)

        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, tq, self.dim)
        out = self.out_proj(ctx)
        return out * has_any_key.to(out.dtype).unsqueeze(-1)


class BidirectionalCrossModalLayer(nn.Module):
    """One paired layer of timestamp-aware A<-V and V<-A attention + feed-forward blocks."""

    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm_aq = nn.LayerNorm(dim)
        self.norm_ak = nn.LayerNorm(dim)
        self.norm_vq = nn.LayerNorm(dim)
        self.norm_vk = nn.LayerNorm(dim)
        self.attn_a2v = DeterministicCrossAttention(dim, heads=heads, dropout=dropout)
        self.attn_v2a = DeterministicCrossAttention(dim, heads=heads, dropout=dropout)
        self.drop = nn.Dropout(dropout)

        self.ffn_a = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.ffn_v = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(
        self,
        seq_a: torch.Tensor,
        mask_a: torch.Tensor,
        seq_v: torch.Tensor,
        mask_v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        na = self.norm_aq(seq_a)
        nv = self.norm_vq(seq_v)
        # Update streams symmetrically without polluting missing modality positions.
        a_upd = seq_a + self.drop(self.attn_v2a(na, self.norm_vk(seq_v), nv, mask_v))
        v_upd = seq_v + self.drop(self.attn_a2v(nv, self.norm_ak(seq_a), na, mask_a))
        a_upd = a_upd + self.drop(self.ffn_a(a_upd))
        v_upd = v_upd + self.drop(self.ffn_v(v_upd))
        a_upd = a_upd.masked_fill(~mask_a.unsqueeze(-1), 0.0)
        v_upd = v_upd.masked_fill(~mask_v.unsqueeze(-1), 0.0)
        return a_upd, v_upd


class CrossModalPoeFusionHead(nn.Module):
    """Pre-pooling bidirectional cross-attention + neutral-init calibrated PoE head."""

    def __init__(
        self,
        audio_dim: int,
        visual_dim: int,
        num_classes: int,
        fusion_dim: int = 192,
        fusion_heads: int = 4,
        fusion_layers: int = 2,
        dropout: float = 0.2,
        pos_scale: float = 10.0,
        cm_max_delta: float = 2.0,
        use_sample_gate: bool = True,
        class_specific_weights: bool = True,
    ) -> None:
        super().__init__()
        self.fusion_dim = int(fusion_dim)
        self.num_classes = int(num_classes)
        self.cm_max_delta = float(cm_max_delta)

        self.proj_a = nn.Sequential(
            nn.LayerNorm(audio_dim),
            nn.Linear(audio_dim, self.fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.proj_v = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Linear(visual_dim, self.fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_enc = SecondsPositionEncoding(self.fusion_dim, scale=pos_scale)
        self.layers = nn.ModuleList(
            [BidirectionalCrossModalLayer(self.fusion_dim, heads=fusion_heads, dropout=dropout) for _ in range(fusion_layers)]
        )
        # Combine stats from cross-attended audio (2D), visual (2D), and aligned bilinear mean (D).
        pooled_dim = 5 * self.fusion_dim
        self.cm_mlp = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, self.fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.fusion_dim, self.num_classes),
        )
        # Initialize residual cross-modal correction at 0 so training begins at exact symmetric PoE.
        nn.init.zeros_(self.cm_mlp[-1].weight)
        nn.init.zeros_(self.cm_mlp[-1].bias)

        self.calibrator = NeutralCalibratedPoeHead(
            num_classes=self.num_classes,
            use_sample_gate=use_sample_gate,
            class_specific_weights=class_specific_weights,
        )

    def _safe_stats_and_mean(self, seq: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        has_valid = mask.any(dim=1)
        if has_valid.all():
            return masked_stats(seq, mask), masked_mean(seq, mask)
        # Avoid ValueError in masked_stats if modality dropout zeros an entire row's mask.
        safe_mask = mask.clone()
        safe_mask[~has_valid, 0] = True
        safe_seq = seq.masked_fill(~has_valid.view(-1, 1, 1), 0.0)
        stats = masked_stats(safe_seq, safe_mask) * has_valid.to(seq.dtype).unsqueeze(-1)
        mean = masked_mean(safe_seq, safe_mask) * has_valid.to(seq.dtype).unsqueeze(-1)
        return stats, mean

    def forward(
        self,
        seq_a: torch.Tensor,
        mask_a: torch.Tensor,
        times_a: torch.Tensor,
        logits_a: torch.Tensor,
        seq_v: torch.Tensor,
        mask_v: torch.Tensor,
        times_v: torch.Tensor,
        logits_v: torch.Tensor,
        present_a: torch.Tensor | None = None,
        present_v: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz = seq_a.shape[0]
        if present_a is None:
            pa_bool = torch.ones(bsz, dtype=torch.bool, device=seq_a.device)
        else:
            pa_bool = present_a.to(device=seq_a.device) > 0.5
        if present_v is None:
            pv_bool = torch.ones(bsz, dtype=torch.bool, device=seq_v.device)
        else:
            pv_bool = present_v.to(device=seq_v.device) > 0.5

        eff_mask_a = mask_a & pa_bool.unsqueeze(1)
        eff_mask_v = mask_v & pv_bool.unsqueeze(1)

        ha = self.proj_a(seq_a) + self.pos_enc(times_a.masked_fill(~eff_mask_a, 0.0))
        hv = self.proj_v(seq_v) + self.pos_enc(times_v.masked_fill(~eff_mask_v, 0.0))
        ha = ha.masked_fill(~eff_mask_a.unsqueeze(-1), 0.0)
        hv = hv.masked_fill(~eff_mask_v.unsqueeze(-1), 0.0)

        for layer in self.layers:
            ha, hv = layer(ha, eff_mask_a, hv, eff_mask_v)

        stats_a, mean_a = self._safe_stats_and_mean(ha, eff_mask_a)
        stats_v, mean_v = self._safe_stats_and_mean(hv, eff_mask_v)
        bilinear = mean_a * mean_v
        joint_feat = torch.cat([stats_a, stats_v, bilinear], dim=-1)

        both_present = (pa_bool & pv_bool).to(logits_a.dtype).unsqueeze(-1)
        delta_cm = self.cm_max_delta * torch.tanh(self.cm_mlp(joint_feat).float()) * both_present

        cal_out = self.calibrator(logits_a, logits_v, present_a=pa_bool, present_v=pv_bool)
        anchor_logits = cal_out["logits"]
        return {
            "logits": anchor_logits + delta_cm,
            "anchor_logits": anchor_logits,
            "delta_cm": delta_cm,
            "logits_a": logits_a.float(),
            "logits_v": logits_v.float(),
        }


def _resolve_branch_seq_dim(branch_cfg: dict[str, Any], backbone_module: nn.Module) -> int:
    variant = branch_cfg.get("variant")
    if variant in ("a1", "v1"):
        return int(branch_cfg.get("temporal_dim", 512 if variant == "a1" else 256))
    return int(backbone_module.config.hidden_size)


def _audio_step_seconds(audio_branch: nn.Module, sample_rate: int) -> float:
    cfg = audio_branch.backbone.config
    conv_stride = getattr(cfg, "conv_stride", None)
    if conv_stride:
        return float(math.prod(int(s) for s in conv_stride)) / float(sample_rate)
    return 0.02


class JointCrossModalPoeNet(nn.Module):
    """End-to-end co-adaptive WavLM + CLIP model with pre-pooling cross-attn & calibrated PoE."""

    def __init__(
        self,
        audio_cfg: dict[str, Any],
        visual_cfg: dict[str, Any],
        num_classes: int,
        fusion_dim: int = 192,
        fusion_heads: int = 4,
        fusion_layers: int = 2,
        fusion_dropout: float = 0.2,
        cm_max_delta: float = 2.0,
        use_sample_gate: bool = True,
        class_specific_weights: bool = True,
        audio_backbone: nn.Module | None = None,
        visual_backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.audio_cfg = dict(audio_cfg)
        self.visual_cfg = dict(visual_cfg)
        self.num_classes = int(num_classes)

        self.audio_branch = build_model(self.audio_cfg, self.num_classes, backbone=audio_backbone)
        self.visual_branch = build_model(self.visual_cfg, self.num_classes, backbone=visual_backbone)

        audio_seq_dim = _resolve_branch_seq_dim(self.audio_cfg, self.audio_branch.backbone)
        visual_seq_dim = _resolve_branch_seq_dim(self.visual_cfg, self.visual_branch.backbone)
        sample_rate = int(self.audio_cfg.get("sample_rate", 16000))
        self.audio_step_s = _audio_step_seconds(self.audio_branch, sample_rate)

        self.fusion = CrossModalPoeFusionHead(
            audio_dim=audio_seq_dim,
            visual_dim=visual_seq_dim,
            num_classes=self.num_classes,
            fusion_dim=fusion_dim,
            fusion_heads=fusion_heads,
            fusion_layers=fusion_layers,
            dropout=fusion_dropout,
            pos_scale=float(self.visual_cfg.get("position_scale", 10.0)),
            cm_max_delta=cm_max_delta,
            use_sample_gate=use_sample_gate,
            class_specific_weights=class_specific_weights,
        )

    def load_unimodal_warmstart(
        self,
        audio_ckpt: str | Path | None = None,
        visual_ckpt: str | Path | None = None,
    ) -> None:
        if audio_ckpt is not None:
            ckpt = torch.load(audio_ckpt, map_location="cpu", weights_only=True)
            self.audio_branch.load_state_dict(ckpt["state_dict"], strict=True)
        if visual_ckpt is not None:
            ckpt = torch.load(visual_ckpt, map_location="cpu", weights_only=True)
            self.visual_branch.load_state_dict(ckpt["state_dict"], strict=True)

    def _compute_audio_times(self, seq_a: torch.Tensor, mask_a: torch.Tensor) -> torch.Tensor:
        ta = seq_a.shape[1]
        base = (torch.arange(ta, device=seq_a.device, dtype=torch.float32) + 0.5) * self.audio_step_s
        return base.unsqueeze(0).expand(seq_a.shape[0], -1).masked_fill(~mask_a, 0.0)

    def forward(
        self,
        batch: dict[str, Any],
        present_a: torch.Tensor | None = None,
        present_v: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        out_a = self.audio_branch({"audio": batch["audio"], "audio_mask": batch["audio_mask"]})
        out_v = self.visual_branch(
            {
                "frames": batch["frames"],
                "frame_mask": batch["frame_mask"],
                "frame_times_s": batch["frame_times_s"],
            }
        )
        times_a = self._compute_audio_times(out_a["sequence"], out_a["mask"])
        return self.fusion(
            seq_a=out_a["sequence"],
            mask_a=out_a["mask"],
            times_a=times_a,
            logits_a=out_a["logits"],
            seq_v=out_v["sequence"],
            mask_v=out_v["mask"],
            times_v=batch["frame_times_s"],
            logits_v=out_v["logits"],
            present_a=present_a,
            present_v=present_v,
        )

    def visual_damping_parameters(self) -> list[nn.Parameter]:
        """Parameters damped by asymmetric OGM modulation (visual encoder + temporal encoder)."""
        params: list[nn.Parameter] = [p for p in self.visual_branch.backbone.parameters() if p.requires_grad]
        if hasattr(self.visual_branch, "temporal"):
            params.extend(p for p in self.visual_branch.temporal.parameters() if p.requires_grad)
        return params

    def optimizer_groups(
        self,
        backbone_a_lr: float,
        backbone_v_lr: float,
        head_lr: float,
        cal_lr: float = 1e-2,
        layer_mix_lr: float = 1e-3,
        weight_decay: float = 1e-3,
    ) -> list[dict[str, Any]]:
        """Partition parameters cleanly: neutral calibration (high LR, zero WD), heads, and backbones."""
        groups: list[dict[str, Any]] = []
        cal_params = [p for p in self.fusion.calibrator.parameters() if p.requires_grad]
        cal_ids = {id(p) for p in cal_params}
        if cal_params:
            groups.append({"params": cal_params, "lr": cal_lr, "weight_decay": 0.0, "group_name": "calibration_no_decay"})

        for name, branch, bb_lr in (
            ("audio", self.audio_branch, backbone_a_lr),
            ("visual", self.visual_branch, backbone_v_lr),
        ):
            for grp in branch.optimizer_groups(
                backbone_lr=bb_lr, head_lr=head_lr, layer_mix_lr=layer_mix_lr, weight_decay=weight_decay
            ):
                ps = [p for p in grp["params"] if p.requires_grad and id(p) not in cal_ids]
                if ps:
                    copied = dict(grp)
                    copied["params"] = ps
                    copied["group_name"] = f"{name}_{grp['group_name']}"
                    groups.append(copied)

        fusion_decay, fusion_no_decay = [], []
        for pname, p in self.fusion.named_parameters():
            if not p.requires_grad or id(p) in cal_ids:
                continue
            if p.ndim <= 1 or "bias" in pname or "norm" in pname.lower():
                fusion_no_decay.append(p)
            else:
                fusion_decay.append(p)
        if fusion_decay:
            groups.append({"params": fusion_decay, "lr": head_lr, "weight_decay": weight_decay, "group_name": "fusion_head_decay"})
        if fusion_no_decay:
            groups.append({"params": fusion_no_decay, "lr": head_lr, "weight_decay": 0.0, "group_name": "fusion_head_no_decay"})
        return groups


class FrameAudioCrossPoeNet(nn.Module):
    """Mechanism A Stage-2 model on strictly OOF sequences/logits with CrossModalPoeFusionHead."""

    def __init__(
        self,
        audio_dim: int,
        visual_dim: int,
        num_classes: int,
        fusion_dim: int = 128,
        fusion_heads: int = 4,
        fusion_layers: int = 2,
        dropout: float = 0.2,
        cm_max_delta: float = 2.0,
        use_sample_gate: bool = True,
        class_specific_weights: bool = True,
    ) -> None:
        super().__init__()
        self.fusion = CrossModalPoeFusionHead(
            audio_dim=audio_dim,
            visual_dim=visual_dim,
            num_classes=num_classes,
            fusion_dim=fusion_dim,
            fusion_heads=fusion_heads,
            fusion_layers=fusion_layers,
            dropout=dropout,
            cm_max_delta=cm_max_delta,
            use_sample_gate=use_sample_gate,
            class_specific_weights=class_specific_weights,
        )

    def forward(
        self,
        batch: dict[str, Any],
        present_a: torch.Tensor | None = None,
        present_v: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.fusion(
            seq_a=batch["seq_a"],
            mask_a=batch["mask_a"],
            times_a=batch["times_a"],
            logits_a=batch["logits_a"],
            seq_v=batch["seq_v"],
            mask_v=batch["mask_v"],
            times_v=batch["times_v"],
            logits_v=batch["logits_v"],
            present_a=present_a,
            present_v=present_v,
        )

    def optimizer_groups(
        self,
        head_lr: float = 3e-4,
        cal_lr: float = 1e-2,
        weight_decay: float = 1e-3,
    ) -> list[dict[str, Any]]:
        cal_params = [p for p in self.fusion.calibrator.parameters() if p.requires_grad]
        cal_ids = {id(p) for p in cal_params}
        decay, no_decay = [], []
        for pname, p in self.fusion.named_parameters():
            if not p.requires_grad or id(p) in cal_ids:
                continue
            if p.ndim <= 1 or "bias" in pname or "norm" in pname.lower():
                no_decay.append(p)
            else:
                decay.append(p)
        groups = [{"params": cal_params, "lr": cal_lr, "weight_decay": 0.0, "group_name": "calibration_no_decay"}]
        if decay:
            groups.append({"params": decay, "lr": head_lr, "weight_decay": weight_decay, "group_name": "oof_head_decay"})
        if no_decay:
            groups.append({"params": no_decay, "lr": head_lr, "weight_decay": 0.0, "group_name": "oof_head_no_decay"})
        return groups


class LogitInteractionFusionHead(nn.Module):
    """Low-capacity speaker-leakage-free class-logit interaction residual over NeutralCalibratedPoeHead."""

    def __init__(
        self,
        num_classes: int,
        hidden_dim: int = 32,
        dropout: float = 0.35,
        cm_max_delta: float = 0.6,
        use_sample_gate: bool = True,
        class_specific_weights: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.cm_max_delta = float(cm_max_delta)
        self.calibrator = NeutralCalibratedPoeHead(
            num_classes=self.num_classes,
            use_sample_gate=use_sample_gate,
            class_specific_weights=class_specific_weights,
        )
        in_dim = 4 * self.num_classes + 6
        self.inter_mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_classes),
        )
        nn.init.zeros_(self.inter_mlp[-1].weight)
        nn.init.zeros_(self.inter_mlp[-1].bias)

    def forward(
        self,
        logits_a: torch.Tensor,
        logits_v: torch.Tensor,
        present_a: torch.Tensor | None = None,
        present_v: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        la = logits_a.float()
        lv = logits_v.float()
        bsz = la.shape[0]
        pa_bool = torch.ones(bsz, dtype=torch.bool, device=la.device) if present_a is None else (present_a.to(device=la.device) > 0.5)
        pv_bool = torch.ones(bsz, dtype=torch.bool, device=lv.device) if present_v is None else (present_v.to(device=lv.device) > 0.5)

        cal_out = self.calibrator(la, lv, present_a=pa_bool, present_v=pv_bool)
        anchor = cal_out["logits"]
        lp_a = cal_out["lp_a"]
        lp_v = cal_out["lp_v"]
        pa = lp_a.exp()
        pv = lp_v.exp()
        rel = self.calibrator._reliability_features(lp_a, lp_v, pa_bool.float().unsqueeze(1), pv_bool.float().unsqueeze(1))
        feat = torch.cat([lp_a, lp_v, lp_a - lp_v, pa * pv, rel], dim=-1)
        both = (pa_bool & pv_bool).to(la.dtype).unsqueeze(-1)
        delta = self.cm_max_delta * torch.tanh(self.inter_mlp(feat)) * both
        return {
            "logits": anchor + delta,
            "anchor_logits": anchor,
            "delta_cm": delta,
            "logits_a": la,
            "logits_v": lv,
        }


class LogitInteractionPoeNet(nn.Module):
    """Speaker-ID-free Stage-2 fusion network operating solely on OOF unimodal logits."""

    def __init__(
        self,
        num_classes: int,
        hidden_dim: int = 32,
        dropout: float = 0.35,
        cm_max_delta: float = 0.6,
        use_sample_gate: bool = True,
        class_specific_weights: bool = True,
    ) -> None:
        super().__init__()
        self.fusion = LogitInteractionFusionHead(
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            dropout=dropout,
            cm_max_delta=cm_max_delta,
            use_sample_gate=use_sample_gate,
            class_specific_weights=class_specific_weights,
        )

    def forward(
        self,
        batch: dict[str, Any],
        present_a: torch.Tensor | None = None,
        present_v: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.fusion(
            logits_a=batch["logits_a"],
            logits_v=batch["logits_v"],
            present_a=present_a,
            present_v=present_v,
        )

    def optimizer_groups(
        self,
        head_lr: float = 3e-4,
        cal_lr: float = 8e-3,
        weight_decay: float = 2e-2,
    ) -> list[dict[str, Any]]:
        cal_params = [p for p in self.fusion.calibrator.parameters() if p.requires_grad]
        cal_ids = {id(p) for p in cal_params}
        decay, no_decay = [], []
        for pname, p in self.fusion.named_parameters():
            if not p.requires_grad or id(p) in cal_ids:
                continue
            if p.ndim <= 1 or "bias" in pname or "norm" in pname.lower():
                no_decay.append(p)
            else:
                decay.append(p)
        groups = [{"params": cal_params, "lr": cal_lr, "weight_decay": 0.0, "group_name": "calibration_no_decay"}]
        if decay:
            groups.append({"params": decay, "lr": head_lr, "weight_decay": weight_decay, "group_name": "oof_inter_decay"})
        if no_decay:
            groups.append({"params": no_decay, "lr": head_lr, "weight_decay": 0.0, "group_name": "oof_inter_no_decay"})
        return groups


@torch.no_grad()
def compute_ogm_visual_coef(
    logits_a: torch.Tensor,
    logits_v: torch.Tensor,
    labels: torch.Tensor,
    ogm_alpha: float = 0.8,
    min_coef_v: float = 0.2,
) -> tuple[float, float, float]:
    """Compute OGM-style asymmetric visual gradient damping when vision out-confidences audio."""
    pa = F.softmax(logits_a.float(), dim=-1).gather(1, labels.view(-1, 1)).mean().item()
    pv = F.softmax(logits_v.float(), dim=-1).gather(1, labels.view(-1, 1)).mean().item()
    if pv > pa and pa > 1e-6:
        ratio = pv / pa
        coef = max(float(min_coef_v), 1.0 - math.tanh(float(ogm_alpha) * (ratio - 1.0)))
    else:
        coef = 1.0
    return float(coef), float(pv), float(pa)


def apply_visual_grad_modulation(params: list[nn.Parameter], coef_v: float) -> None:
    """Scale accumulated gradients on visual encoder parameters after AMP unscaling."""
    if coef_v >= 0.999999:
        return
    for p in params:
        if p.grad is not None:
            p.grad.mul_(coef_v)


def sample_modality_presence(
    batch_size: int,
    mod_drop_prob: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample modality presence flags ensuring at least one modality stays active per item."""
    pa = torch.ones(batch_size, dtype=torch.bool, device=device)
    pv = torch.ones(batch_size, dtype=torch.bool, device=device)
    if mod_drop_prob <= 0.0:
        return pa, pv
    draw = torch.rand(batch_size, device=device)
    half = 0.5 * mod_drop_prob
    drop_a = draw < half
    drop_v = (draw >= half) & (draw < mod_drop_prob)
    pa = pa & ~drop_a
    pv = pv & ~drop_v
    return pa, pv


@torch.no_grad()
def evaluate_joint_components(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    num_classes: int,
    precision: str = "fp32",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate Joint_Full alongside its calibrated anchor, own unimodal aux heads, and fixed PoE."""
    was_training = model.training
    model.eval()
    ys: list[int] = []
    logits_full, logits_anchor, logits_a_all, logits_v_all = [], [], [], []
    loss_sum = 0.0
    ids: list[str] = []

    use_amp = device.type == "cuda" and precision != "fp32"
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16

    for raw in loader:
        batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in raw.items()}
        with torch.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
            out = model(batch)
        jf = out["logits"].float()
        if not torch.isfinite(jf).all():
            raise FloatingPointError("Nonfinite evaluation logits")
        loss_sum += F.cross_entropy(jf, batch["labels"], reduction="sum").item()
        ys.extend(batch["labels"].cpu().tolist())
        ids.extend(raw["ids"])
        logits_full.append(jf.cpu())
        logits_anchor.append(out["anchor_logits"].float().cpu())
        logits_a_all.append(out["logits_a"].float().cpu())
        logits_v_all.append(out["logits_v"].float().cpu())

    if was_training:
        model.train()

    y_np = np.asarray(ys, dtype=np.int64)
    full_t = torch.cat(logits_full, dim=0)
    anch_t = torch.cat(logits_anchor, dim=0)
    la_t = torch.cat(logits_a_all, dim=0)
    lv_t = torch.cat(logits_v_all, dim=0)
    lpa_t = F.log_softmax(la_t, dim=-1)
    lpv_t = F.log_softmax(lv_t, dim=-1)
    pa_t = lpa_t.exp()
    pv_t = lpv_t.exp()

    variants = {
        "Joint_Full": full_t,
        "Joint_Cal_Anchor": anch_t,
        "Joint_Audio_Aux": la_t,
        "Joint_Visual_Aux": lv_t,
        "Joint_Aux_PoE_050_050": 0.5 * lpa_t + 0.5 * lpv_t,
        "Joint_Aux_PoE_060_040": 0.6 * lpa_t + 0.4 * lpv_t,
        "Joint_Aux_Linear_060_040": torch.log((0.6 * pa_t + 0.4 * pv_t).clamp(min=1e-12)),
    }
    component_metrics = {
        name: classification_metrics(y_np, tensor.argmax(dim=-1).numpy(), num_classes)
        for name, tensor in variants.items()
    }
    main_metrics = dict(component_metrics["Joint_Full"])
    main_metrics["loss"] = loss_sum / len(ys)
    main_metrics["components"] = {
        name: {"uar": m["uar"], "wa": m["wa"], "macro_f1": m["macro_f1"], "recall": m["recall"]}
        for name, m in component_metrics.items()
    }

    probs_full = F.softmax(full_t, dim=-1).numpy().tolist()
    preds_full = full_t.argmax(dim=-1).numpy().tolist()
    rows = [
        {"sample_id": sid, "label": y, "prediction": p, "probabilities": prob}
        for sid, y, p, prob in zip(ids, ys, preds_full, probs_full)
    ]
    return main_metrics, rows
