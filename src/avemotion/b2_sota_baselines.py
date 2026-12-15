"""Route B2 horizontal SOTA fusion baselines and multi-seed statistical evaluation.

Reuses B1 Stage-2 architectures (`avemotion.dynamic_oof_fusion`) and cross-modal
attention blocks (`BidirectionalCrossModalLayer`) while adding two peer SOTA
baselines (`MulT_B2` cross-modal transformer and `OGM_GE_B2` symmetric gradient
modulation) plus paired bootstrap CI and exact McNemar hypothesis tests.
"""
from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .dynamic_oof_fusion import (
    _presence_masks,
    apply_structured_degradation_batch,
    build_stage2_oof_model,
    compute_calibration_metrics,
)
from .joint_and_oof_fusion import BidirectionalCrossModalLayer
from .metrics import classification_metrics


POOLED_MULT_ARCH = "mult_b2_pooled"
LEGACY_MULT_ARCH = "mult_b2"
B2_ARCHS = (
    "static_cal_poe",
    "tmc_oof",
    "qmf_oof",
    POOLED_MULT_ARCH,
    "ogm_ge_b2",
    "dynamic_qcal_nores",
    "dynamic_qcal_poe",
)


def benchmark_architectures(mult_arch: str = POOLED_MULT_ARCH) -> tuple[str, ...]:
    """Select the pooled route by default; keep historical routing explicitly reproducible."""
    if mult_arch not in (POOLED_MULT_ARCH, LEGACY_MULT_ARCH):
        raise ValueError(f"Unsupported MulT benchmark architecture: {mult_arch}")
    return tuple(mult_arch if arch == POOLED_MULT_ARCH else arch for arch in B2_ARCHS)


ABLATION_ARCHS: dict[str, dict[str, Any]] = {
    "T_DQPoE_Full": {},
    "Abl_No_OOD_Temp": {"use_ood_temp": False},
    "Abl_No_Defensive_Mix": {"use_defensive_mix": False},
    "Abl_No_Qual_Loss": {"use_qual_loss": False},
    "Abl_No_Align_Loss": {"use_align_loss": False},
    "Abl_No_Corrupt_Loss": {"use_corrupt_loss": False},
    "Abl_No_Dynamic_Temp": {"use_dynamic_temp": False},
    "Abl_No_Residual": {"use_residual": False},
    "Abl_No_Temporal_K8": {"use_temporal_k8": False},
}


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_modality_tensors(
    batch: dict[str, Tensor],
    embed_source: str = "penult",
) -> tuple[Tensor, Tensor]:
    if embed_source in {"backbone", "backbone_embed"} and "backbone_a" in batch and "backbone_v" in batch:
        return batch["backbone_a"].float(), batch["backbone_v"].float()
    return batch["penult_a"].float(), batch["penult_v"].float()


class MultimodalTransformerOOFNet(nn.Module):
    """Bidirectional cross-modal Transformer baseline (MulT-style) over Stage-1 features or K=8 temporal sequences."""

    def __init__(
        self,
        audio_dim: int,
        visual_dim: int,
        num_classes: int,
        *,
        dim: int = 64,
        n_tokens: int = 8,
        n_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.25,
        embed_source: str = "penult",
        aux_loss_weight: float = 0.15,
        pooled_only: bool = False,
    ) -> None:
        super().__init__()
        if dim % heads != 0 or n_tokens < 1 or n_layers < 1:
            raise ValueError("Invalid MulT_B2 dimensions")
        self.embed_source = embed_source
        self.pooled_only = pooled_only
        self.dim = dim
        self.n_tokens = n_tokens
        self.num_classes = int(num_classes)
        self.aux_loss_weight = aux_loss_weight

        self.proj_a = nn.Sequential(
            nn.LayerNorm(audio_dim),
            nn.Dropout(dropout),
            nn.Linear(audio_dim, n_tokens * dim),
        )
        self.proj_v = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Dropout(dropout),
            nn.Linear(visual_dim, n_tokens * dim),
        )
        self.seq_proj_a = nn.Sequential(
            nn.LayerNorm(audio_dim),
            nn.Dropout(dropout),
            nn.Linear(audio_dim, dim),
        )
        self.seq_proj_v = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Dropout(dropout),
            nn.Linear(visual_dim, dim),
        )
        self.pos_a = nn.Parameter(torch.randn(1, n_tokens, dim) * 0.02)
        self.pos_v = nn.Parameter(torch.randn(1, n_tokens, dim) * 0.02)
        self.cross_layers = nn.ModuleList(
            [BidirectionalCrossModalLayer(dim, heads=heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.norm_a = nn.LayerNorm(dim)
        self.norm_v = nn.LayerNorm(dim)
        self.aux_head_a = nn.Linear(dim, num_classes)
        self.aux_head_v = nn.Linear(dim, num_classes)
        self.classifier = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, num_classes),
        )

    def _tokenize(self, feat: Tensor, proj: nn.Module, seq_proj: nn.Module, pos: Tensor, seq_feat: Tensor | None = None) -> Tensor:
        bsz = feat.shape[0]
        if not self.pooled_only and seq_feat is not None and seq_feat.ndim == 3 and seq_feat.shape[-1] == feat.shape[-1]:
            k_len = seq_feat.shape[1]
            if k_len == self.n_tokens:
                return seq_proj(seq_feat.float()) + pos
            pos_interp = F.interpolate(pos.transpose(1, 2), size=k_len, mode="linear", align_corners=False).transpose(1, 2)
            return seq_proj(seq_feat.float()) + pos_interp
        return proj(feat).view(bsz, self.n_tokens, self.dim) + pos

    def forward(
        self,
        batch: dict[str, Tensor],
        present_a: Tensor | None = None,
        present_v: Tensor | None = None,
    ) -> dict[str, Tensor]:
        xa, xv = _resolve_modality_tensors(batch, self.embed_source)
        la_raw = batch.get("logits_a")
        lv_raw = batch.get("logits_v")
        pa, pv = _presence_masks(
            xa.shape[0], xa.device, xa.dtype,
            present_a if present_a is not None else batch.get("present_a"),
            present_v if present_v is not None else batch.get("present_v"),
            logits_a=la_raw, penult_a=xa,
            logits_v=lv_raw, penult_v=xv,
        )
        pa_flag = pa[:, 0] > 0.5
        pv_flag = pv[:, 0] > 0.5

        seq_a = self._tokenize(xa, self.proj_a, self.seq_proj_a, self.pos_a, batch.get("seq_a")) * pa.unsqueeze(-1)
        seq_v = self._tokenize(xv, self.proj_v, self.seq_proj_v, self.pos_v, batch.get("seq_v")) * pv.unsqueeze(-1)
        t_a = seq_a.shape[1]
        t_v = seq_v.shape[1]
        # Keep non-empty key masks in MHA so dropped modalities never produce NaN softmax.
        safe_mask_a = torch.ones((xa.shape[0], t_a), device=xa.device, dtype=torch.bool)
        safe_mask_v = torch.ones((xa.shape[0], t_v), device=xa.device, dtype=torch.bool)
        ca, cv = seq_a, seq_v
        for layer in self.cross_layers:
            ca, cv = layer(ca, safe_mask_a, cv, safe_mask_v)

        both = (pa_flag & pv_flag).to(xa.dtype).view(-1, 1, 1)
        seq_a = seq_a + (ca - seq_a) * both
        seq_v = seq_v + (cv - seq_v) * both

        pool_a = self.norm_a(seq_a.mean(dim=1)) * pa
        pool_v = self.norm_v(seq_v.mean(dim=1)) * pv
        logits = self.classifier(torch.cat((pool_a, pool_v), dim=-1))
        if la_raw is not None and lv_raw is not None:
            logits = 0.5 * logits + 0.25 * (la_raw.float() * pa + lv_raw.float() * pv)
        return {
            "logits": logits,
            "logits_a": self.aux_head_a(pool_a),
            "logits_v": self.aux_head_v(pool_v),
        }

    def compute_loss(
        self,
        batch: dict[str, Tensor],
        labels: Tensor,
        class_weights: Tensor | None = None,
        present_a: Tensor | None = None,
        present_v: Tensor | None = None,
        corrupt_prob: float = 0.0,
        clean_outputs: dict[str, Tensor] | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        out = self.forward(batch, present_a=present_a, present_v=present_v) if clean_outputs is None else clean_outputs
        loss_main = F.cross_entropy(out["logits"], labels, weight=class_weights, label_smoothing=0.05)
        loss_a = F.cross_entropy(out["logits_a"], labels, weight=class_weights)
        loss_v = F.cross_entropy(out["logits_v"], labels, weight=class_weights)
        loss_corrupt = out["logits"].new_zeros(())
        if self.training and corrupt_prob > 0.0 and labels.shape[0] >= 2:
            batch_c, _, _ = apply_structured_degradation_batch(batch, labels, corrupt_prob=corrupt_prob)
            out_c = self.forward(batch_c, present_a=present_a, present_v=present_v)
            loss_corrupt = float(corrupt_prob) * F.cross_entropy(out_c["logits"], labels, weight=class_weights)
        loss = loss_main + self.aux_loss_weight * 0.5 * (loss_a + loss_v) + loss_corrupt
        return loss, {"loss_main": float(loss_main.detach()), "loss_aux": float(0.5 * (loss_a + loss_v).detach())}


class OgmGeOOFNet(nn.Module):
    """Symmetric OGM-GE baseline (Peng et al. CVPR 2022) on Stage-1 features."""

    def __init__(
        self,
        audio_dim: int,
        visual_dim: int,
        num_classes: int,
        *,
        hidden_dim: int = 64,
        dropout: float = 0.25,
        ogm_alpha: float = 0.8,
        min_coef: float = 0.2,
        ge_noise_scale: float = 0.1,
        embed_source: str = "penult",
    ) -> None:
        super().__init__()
        self.ogm_alpha = ogm_alpha
        self.min_coef = min_coef
        self.ge_noise_scale = ge_noise_scale
        self.embed_source = embed_source

        self.audio_branch = nn.Sequential(
            nn.LayerNorm(audio_dim),
            nn.Dropout(dropout),
            nn.Linear(audio_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes, bias=False),
        )
        self.visual_branch = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Dropout(dropout),
            nn.Linear(visual_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes, bias=False),
        )
        self.shared_bias = nn.Parameter(torch.zeros(1, num_classes))

    def forward(
        self,
        batch: dict[str, Tensor],
        present_a: Tensor | None = None,
        present_v: Tensor | None = None,
    ) -> dict[str, Tensor]:
        xa, xv = _resolve_modality_tensors(batch, self.embed_source)
        la_raw = batch.get("logits_a")
        lv_raw = batch.get("logits_v")
        pa, pv = _presence_masks(
            xa.shape[0], xa.device, xa.dtype,
            present_a if present_a is not None else batch.get("present_a"),
            present_v if present_v is not None else batch.get("present_v"),
            logits_a=la_raw, penult_a=xa,
            logits_v=lv_raw, penult_v=xv,
        )
        logits_a = self.audio_branch(xa)
        logits_v = self.visual_branch(xv)
        if la_raw is not None and lv_raw is not None:
            logits_a = 0.5 * logits_a + 0.5 * la_raw.float()
            logits_v = 0.5 * logits_v + 0.5 * lv_raw.float()
        logits_a = logits_a * pa
        logits_v = logits_v * pv
        logits = logits_a + logits_v + self.shared_bias
        return {
            "logits": logits,
            "logits_a": logits_a + 0.5 * self.shared_bias,
            "logits_v": logits_v + 0.5 * self.shared_bias,
        }

    def compute_loss(
        self,
        batch: dict[str, Tensor],
        labels: Tensor,
        class_weights: Tensor | None = None,
        present_a: Tensor | None = None,
        present_v: Tensor | None = None,
        corrupt_prob: float = 0.0,
    ) -> tuple[Tensor, dict[str, float]]:
        out = self.forward(batch, present_a=present_a, present_v=present_v)
        loss = F.cross_entropy(out["logits"], labels, weight=class_weights, label_smoothing=0.05)
        self._last_batch_outputs = (out["logits_a"].detach(), out["logits_v"].detach(), labels.detach())
        if self.training and corrupt_prob > 0.0 and labels.shape[0] >= 2:
            batch_c, _, _ = apply_structured_degradation_batch(batch, labels, corrupt_prob=corrupt_prob)
            out_c = self.forward(batch_c, present_a=present_a, present_v=present_v)
            loss = loss + float(corrupt_prob) * F.cross_entropy(out_c["logits"], labels, weight=class_weights)
        return loss, {"loss_main": float(loss.detach())}

    @torch.no_grad()
    def modulate_gradients(self) -> tuple[float, float]:
        """Scale dominant branch gradients and inject Gaussian GE perturbation."""
        last = getattr(self, "_last_batch_outputs", None)
        if last is None:
            return 1.0, 1.0
        la, lv, labels = last
        sa = F.softmax(la.float(), dim=-1).gather(1, labels.unsqueeze(1)).mean().item()
        sv = F.softmax(lv.float(), dim=-1).gather(1, labels.unsqueeze(1)).mean().item()
        coef_a, coef_v = 1.0, 1.0
        if sa > sv and sv > 1e-6:
            coef_a = max(self.min_coef, 1.0 - math.tanh(self.ogm_alpha * (sa / sv - 1.0)))
        elif sv > sa and sa > 1e-6:
            coef_v = max(self.min_coef, 1.0 - math.tanh(self.ogm_alpha * (sv / sa - 1.0)))

        for branch, coef in ((self.audio_branch, coef_a), (self.visual_branch, coef_v)):
            if coef >= 1.0:
                continue
            for p in branch.parameters():
                if p.grad is None:
                    continue
                p.grad.mul_(coef)
                if self.ge_noise_scale > 0.0 and p.grad.numel() > 1:
                    g_std = float(p.grad.std(unbiased=False).clamp_min(1e-8))
                    p.grad.add_(torch.randn_like(p.grad) * (self.ge_noise_scale * g_std))
        return float(coef_a), float(coef_v)


def build_b2_oof_model(
    arch: str,
    audio_dim: int,
    visual_dim: int,
    num_classes: int,
    **kwargs: Any,
) -> nn.Module:
    """Build any B1, B2, or orthogonal ablation Stage-2 fusion architecture under one shared registry."""
    if arch == POOLED_MULT_ARCH:
        return MultimodalTransformerOOFNet(audio_dim, visual_dim, num_classes, pooled_only=True, **kwargs)
    if arch == LEGACY_MULT_ARCH:
        return MultimodalTransformerOOFNet(audio_dim, visual_dim, num_classes, **kwargs)
    if arch == "ogm_ge_b2":
        return OgmGeOOFNet(audio_dim, visual_dim, num_classes, **kwargs)
    if arch == "dynamic_qcal_nores":
        kw = dict(kwargs)
        kw["use_residual"] = False
        return build_stage2_oof_model("dynamic_qcal_poe", audio_dim, visual_dim, num_classes, **kw)
    if arch in ABLATION_ARCHS:
        kw = dict(kwargs)
        kw.update(ABLATION_ARCHS[arch])
        return build_stage2_oof_model("dynamic_qcal_poe", audio_dim, visual_dim, num_classes, **kw)
    return build_stage2_oof_model(arch, audio_dim, visual_dim, num_classes, **kwargs)


def _extract_feature_batch(
    split_dict: dict[str, Any],
    indices: Tensor | None = None,
    device: torch.device | None = None,
    noise_std_a: float = 0.0,
    noise_std_v: float = 0.0,
    drop_audio: bool = False,
    drop_visual: bool = False,
    embed_source: str = "penult",
) -> tuple[dict[str, Tensor], Tensor]:
    idx = indices if indices is not None else slice(None)
    labels = split_dict["labels"][idx].long()
    bsz = labels.shape[0]
    use_bb = embed_source in {"backbone", "backbone_embed"}
    src_a = (split_dict["backbone_a"] if use_bb else split_dict["penult_a"])[idx].float()
    src_v = (split_dict["backbone_v"] if use_bb else split_dict["penult_v"])[idx].float()
    batch: dict[str, Tensor] = {
        "logits_a": split_dict["logits_a"][idx].float(),
        "logits_v": split_dict["logits_v"][idx].float(),
        "penult_a": src_a,
        "penult_v": src_v,
        "backbone_a": split_dict["backbone_a"][idx].float(),
        "backbone_v": split_dict["backbone_v"][idx].float(),
        "present_a": torch.full((bsz,), not drop_audio, dtype=torch.bool),
        "present_v": torch.full((bsz,), not drop_visual, dtype=torch.bool),
    }
    if drop_audio:
        batch["logits_a"] = torch.zeros_like(batch["logits_a"])
        batch["penult_a"] = torch.zeros_like(batch["penult_a"])
        batch["backbone_a"] = torch.zeros_like(batch["backbone_a"])
    if drop_visual:
        batch["logits_v"] = torch.zeros_like(batch["logits_v"])
        batch["penult_v"] = torch.zeros_like(batch["penult_v"])
        batch["backbone_v"] = torch.zeros_like(batch["backbone_v"])
    for opt_k in ("seq_a", "seq_v", "deg_logits_a", "deg_penult_a", "deg_logits_v", "deg_penult_v"):
        if opt_k in split_dict:
            batch[opt_k] = split_dict[opt_k][idx].float()
    if noise_std_a > 0.0:
        batch["penult_a"] = batch["penult_a"] + torch.randn_like(batch["penult_a"]) * noise_std_a
        batch["backbone_a"] = batch["backbone_a"] + torch.randn_like(batch["backbone_a"]) * noise_std_a
    if noise_std_v > 0.0:
        batch["penult_v"] = batch["penult_v"] + torch.randn_like(batch["penult_v"]) * noise_std_v
        batch["backbone_v"] = batch["backbone_v"] + torch.randn_like(batch["backbone_v"]) * noise_std_v
    if device is not None:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = labels.to(device)
    return batch, labels


def _class_weights_from_labels(labels: Tensor, num_classes: int) -> Tensor:
    counts = torch.bincount(labels.long(), minlength=num_classes).float().clamp_min(1.0)
    w = labels.numel() / (num_classes * counts)
    return w / w.mean()


def evaluate_b2_split(
    model: nn.Module,
    split_dict: dict[str, Any],
    num_classes: int,
    device: torch.device,
    *,
    batch_size: int = 256,
    drop_audio: bool = False,
    drop_visual: bool = False,
    noise_std_a: float = 0.0,
    noise_std_v: float = 0.0,
    embed_source: str = "penult",
    return_probabilities: bool = False,
) -> dict[str, Any]:
    """Evaluate a fitted B1/B2 Stage-2 model on a clean or stress-perturbed split (with ECE/NLL/Brier/AURC)."""
    model.eval()
    n = int(split_dict["labels"].shape[0])
    preds_all: list[int] = []
    labels_all: list[int] = []
    probs_all: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            idx = torch.arange(start, end)
            batch, labels = _extract_feature_batch(
                split_dict, idx, device=device,
                noise_std_a=noise_std_a, noise_std_v=noise_std_v,
                drop_audio=drop_audio, drop_visual=drop_visual,
                embed_source=embed_source,
            )
            logits = model(
                batch,
                present_a=batch.get("present_a"),
                present_v=batch.get("present_v"),
            )["logits"].float()
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            probs_all.append(probs)
            preds_all.extend(logits.argmax(dim=-1).cpu().tolist())
            labels_all.extend(labels.cpu().tolist())
    probs_mat = np.concatenate(probs_all, axis=0)
    m = classification_metrics(labels_all, preds_all, num_classes)
    cal = compute_calibration_metrics(probs_mat, labels_all)
    m["calibration_metrics"] = cal
    m["predictions"] = preds_all
    m["labels"] = labels_all
    if return_probabilities:
        m["probabilities"] = probs_mat.tolist()
    return m


def fit_and_eval_b2_model(
    cache: dict[str, Any],
    arch: str,
    *,
    seed: int = 2026,
    epochs: int = 40,
    patience: int = 10,
    batch_size: int = 128,
    lr: float = 5e-4,
    weight_decay: float = 0.05,
    corrupt_prob: float = 0.25,
    device: str = "cpu",
    stress_eval: bool = True,
    embed_source: str = "penult",
    test_split: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train one Stage-2 architecture on cached OOF features, select epoch on VAL, and optionally evaluate locked TEST."""
    _seed_everything(seed)
    dev = torch.device(device)
    classes = cache["classes"]
    num_classes = len(classes)
    oof_train = cache["oof_train"]
    val_split = cache["val"]
    use_bb = embed_source in {"backbone", "backbone_embed"}
    adim = int(oof_train["backbone_a" if use_bb else "penult_a"].shape[-1])
    vdim = int(oof_train["backbone_v" if use_bb else "penult_v"].shape[-1])
    model = build_b2_oof_model(arch, adim, vdim, num_classes).to(dev)
    if hasattr(model, "fit_manifold_stats"):
        full_tr_batch, full_tr_labels = _extract_feature_batch(oof_train, device=dev, embed_source=embed_source)
        model.fit_manifold_stats(full_tr_batch, full_tr_labels)

    if hasattr(model, "optimizer_groups"):
        optimizer = torch.optim.AdamW(model.optimizer_groups())
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    n_train = int(oof_train["labels"].shape[0])
    cw = _class_weights_from_labels(oof_train["labels"], num_classes).to(dev)

    best_uar = -1.0
    best_nll = float("inf")
    best_state: dict[str, Tensor] | None = None
    best_epoch = 0
    stale = 0
    gen = torch.Generator().manual_seed(seed)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=gen)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            batch, labels = _extract_feature_batch(oof_train, idx, device=dev, embed_source=embed_source)
            optimizer.zero_grad(set_to_none=True)
            loss, _ = model.compute_loss(batch, labels, class_weights=cw, corrupt_prob=corrupt_prob)
            loss.backward()
            if isinstance(model, OgmGeOOFNet):
                model.modulate_gradients()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        val_m = evaluate_b2_split(model, val_split, num_classes, dev, embed_source=embed_source)
        v_uar = float(val_m["uar"])
        v_nll = float(val_m["calibration_metrics"]["nll"])
        if (v_uar > best_uar + 1e-6) or (abs(v_uar - best_uar) <= 1e-6 and v_nll < best_nll):
            best_uar = v_uar
            best_nll = v_nll
            best_epoch = epoch
            stale = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state, strict=True)
    clean = evaluate_b2_split(model, val_split, num_classes, dev, embed_source=embed_source)
    result: dict[str, Any] = {
        "arch": arch,
        "seed": seed,
        "corrupt_prob": corrupt_prob,
        "embed_source": embed_source,
        "best_epoch": best_epoch,
        "val_uar": clean["uar"],
        "val_wa": clean["wa"],
        "val_macro_f1": clean["macro_f1"],
        "val_calibration": clean["calibration_metrics"],
        "predictions": clean["predictions"],
        "labels": clean["labels"],
    }
    if test_split is not None:
        te_clean = evaluate_b2_split(model, test_split, num_classes, dev, embed_source=embed_source)
        result["test_uar"] = te_clean["uar"]
        result["test_wa"] = te_clean["wa"]
        result["test_macro_f1"] = te_clean["macro_f1"]
        result["test_calibration"] = te_clean["calibration_metrics"]
        result["test_predictions"] = te_clean["predictions"]
        result["test_labels"] = te_clean["labels"]
    if stress_eval:
        result["stress"] = {
            "drop_visual": evaluate_b2_split(model, val_split, num_classes, dev, drop_visual=True, embed_source=embed_source)["uar"],
            "drop_audio": evaluate_b2_split(model, val_split, num_classes, dev, drop_audio=True, embed_source=embed_source)["uar"],
            "noise_a_05": evaluate_b2_split(model, val_split, num_classes, dev, noise_std_a=0.5, embed_source=embed_source)["uar"],
            "noise_v_05": evaluate_b2_split(model, val_split, num_classes, dev, noise_std_v=0.5, embed_source=embed_source)["uar"],
        }
    return result


def paired_bootstrap_uar_ci(
    labels: list[int] | np.ndarray,
    preds_new: list[int] | np.ndarray,
    preds_base: list[int] | np.ndarray,
    num_classes: int,
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap confidence interval for UAR difference (new - base)."""
    y = np.asarray(labels, dtype=np.int64)
    pn = np.asarray(preds_new, dtype=np.int64)
    pb = np.asarray(preds_base, dtype=np.int64)
    if not (len(y) == len(pn) == len(pb)) or len(y) == 0:
        raise ValueError("Mismatched or empty prediction arrays")
    obs = classification_metrics(y, pn, num_classes)["uar"] - classification_metrics(y, pb, num_classes)["uar"]

    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yi = y[idx]
        un = classification_metrics(yi, pn[idx], num_classes)["uar"]
        ub = classification_metrics(yi, pb[idx], num_classes)["uar"]
        diffs[i] = un - ub
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_two = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "delta_uar": float(obs),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value": min(1.0, p_two),
    }


def mcnemar_exact_test(
    labels: list[int] | np.ndarray,
    preds_new: list[int] | np.ndarray,
    preds_base: list[int] | np.ndarray,
) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired sample predictions."""
    y = np.asarray(labels, dtype=np.int64)
    cn = np.asarray(preds_new, dtype=np.int64) == y
    cb = np.asarray(preds_base, dtype=np.int64) == y
    n01 = int(np.sum((~cb) & cn))
    n10 = int(np.sum(cb & (~cn)))
    total = n01 + n10
    if total == 0:
        return {"n_new_only": 0, "n_base_only": 0, "p_value": 1.0}
    k = min(n01, n10)
    tail = sum(math.comb(total, i) * (0.5 ** total) for i in range(k + 1))
    return {"n_new_only": n01, "n_base_only": n10, "p_value": float(min(1.0, 2.0 * tail))}


def run_b2_oof_seed_benchmark(
    cache: dict[str, Any],
    *,
    archs: tuple[str, ...] = B2_ARCHS,
    seeds: tuple[int, ...] = (2026, 2027, 2028),
    epochs: int = 40,
    patience: int = 10,
    batch_size: int = 128,
    corrupt_prob: float = 0.25,
    device: str = "cpu",
    n_boot: int = 1000,
    embed_source: str = "penult",
    test_split: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Benchmark B1 and B2 fusion architectures over multiple random seeds (with fair corrupt_prob & optional locked test)."""
    num_classes = len(cache["classes"])
    per_arch: dict[str, Any] = {}
    first_seed_preds: dict[str, list[int]] = {}
    first_seed_test_preds: dict[str, list[int]] = {}
    labels_ref = cache["val"]["labels"].cpu().tolist()
    test_split_use = test_split if test_split is not None else cache.get("test")
    test_labels_ref = test_split_use["labels"].cpu().tolist() if test_split_use is not None else None

    for arch in archs:
        runs = [
            fit_and_eval_b2_model(
                cache, arch, seed=s, epochs=epochs, patience=patience,
                batch_size=batch_size, corrupt_prob=corrupt_prob, device=device,
                embed_source=embed_source, test_split=test_split_use,
            )
            for s in seeds
        ]
        uars = [r["val_uar"] for r in runs]
        was = [r["val_wa"] for r in runs]
        f1s = [r["val_macro_f1"] for r in runs]
        eces = [r["val_calibration"]["ece"] for r in runs]
        nlls = [r["val_calibration"]["nll"] for r in runs]
        briers = [r["val_calibration"]["brier"] for r in runs]
        aurcs = [r["val_calibration"]["aurc"] for r in runs]
        stress_keys = list(runs[0].get("stress", {}).keys())
        stress_summary = {
            k: {
                "mean": float(np.mean([r["stress"][k] for r in runs])),
                "std": float(np.std([r["stress"][k] for r in runs], ddof=0)),
            }
            for k in stress_keys
        }
        first_seed_preds[arch] = runs[0]["predictions"]
        entry: dict[str, Any] = {
            "uar_mean": float(np.mean(uars)),
            "uar_std": float(np.std(uars, ddof=0)),
            "wa_mean": float(np.mean(was)),
            "f1_mean": float(np.mean(f1s)),
            "ece_mean": float(np.mean(eces)),
            "nll_mean": float(np.mean(nlls)),
            "brier_mean": float(np.mean(briers)),
            "aurc_mean": float(np.mean(aurcs)),
            "best_epochs": [int(r["best_epoch"]) for r in runs],
            "stress": stress_summary,
            "seed_uars": {str(r["seed"]): r["val_uar"] for r in runs},
        }
        if test_split_use is not None and "test_uar" in runs[0]:
            t_uars = [r["test_uar"] for r in runs]
            t_was = [r["test_wa"] for r in runs]
            t_f1s = [r["test_macro_f1"] for r in runs]
            t_eces = [r["test_calibration"]["ece"] for r in runs]
            t_nlls = [r["test_calibration"]["nll"] for r in runs]
            t_briers = [r["test_calibration"]["brier"] for r in runs]
            t_aurcs = [r["test_calibration"]["aurc"] for r in runs]
            first_seed_test_preds[arch] = runs[0]["test_predictions"]
            entry["test"] = {
                "uar_mean": float(np.mean(t_uars)),
                "uar_std": float(np.std(t_uars, ddof=0)),
                "wa_mean": float(np.mean(t_was)),
                "f1_mean": float(np.mean(t_f1s)),
                "ece_mean": float(np.mean(t_eces)),
                "nll_mean": float(np.mean(t_nlls)),
                "brier_mean": float(np.mean(t_briers)),
                "aurc_mean": float(np.mean(t_aurcs)),
                "seed_uars": {str(r["seed"]): r["test_uar"] for r in runs},
                "risk_coverage_seed0": runs[0]["test_calibration"]["risk_coverage_curve"],
            }
        per_arch[arch] = entry

    paired_vs_dynamic: dict[str, Any] = {}
    ref_key = "dynamic_qcal_poe" if "dynamic_qcal_poe" in first_seed_preds else ("T_DQPoE_Full" if "T_DQPoE_Full" in first_seed_preds else "")
    if ref_key:
        ref_preds = first_seed_preds[ref_key]
        for arch, preds in first_seed_preds.items():
            if arch == ref_key:
                continue
            p_item: dict[str, Any] = {
                "bootstrap_uar": paired_bootstrap_uar_ci(labels_ref, ref_preds, preds, num_classes, n_boot=n_boot),
                "mcnemar": mcnemar_exact_test(labels_ref, ref_preds, preds),
            }
            if test_labels_ref is not None and ref_key in first_seed_test_preds and arch in first_seed_test_preds:
                p_item["test_bootstrap_uar"] = paired_bootstrap_uar_ci(
                    test_labels_ref, first_seed_test_preds[ref_key], first_seed_test_preds[arch], num_classes, n_boot=n_boot
                )
                p_item["test_mcnemar"] = mcnemar_exact_test(
                    test_labels_ref, first_seed_test_preds[ref_key], first_seed_test_preds[arch]
                )
            paired_vs_dynamic[arch] = p_item

    return {
        "dataset": cache.get("dataset"),
        "fold": cache.get("fold"),
        "corrupt_prob": corrupt_prob,
        "seeds": list(seeds),
        "architectures": per_arch,
        "dynamic_vs_baselines_seed0": paired_vs_dynamic,
    }
