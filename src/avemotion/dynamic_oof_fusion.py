"""Frozen-Stage-1 speaker-OOF dynamic quality-calibrated PoE fusion (`T-DQPoE`) and fair Stage-2 baselines.

Eliminates Stage-2 degradation of strong converged unimodal backbones (`Audio_Stage1`,
`Visual_Stage1`) by keeping Stage-1 models completely frozen and optimizing fusion solely
over speaker-disjoint OOF representations and logits:

- `StaticCalPoeNet`: Global 4-scalar temperature/prior PoE baseline (`NeutralCalibratedPoeHead`).
- `TmcEvidenceOOFNet`: Dirichlet subjective-logic Dempster-Shafer fusion baseline (TMC style).
- `QmfQualityOOFNet`: Energy/margin-supervised quality-weighted fusion baseline (QMF style).
- `DynamicQCalPoeNet` (`T-DQPoE`): Proposed Huber/Jeffreys Contamination-Resistant Dynamic PoE
  with manifold OOD self-consistency calibration, $K=8$ temporal segment cross-modal attention,
  and co-reliability residual gating.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .joint_and_oof_fusion import BidirectionalCrossModalLayer, NeutralCalibratedPoeHead


def _presence_masks(
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    present_a: Tensor | None,
    present_v: Tensor | None,
    *,
    logits_a: Tensor | None = None,
    penult_a: Tensor | None = None,
    logits_v: Tensor | None = None,
    penult_v: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    pa = torch.ones((batch_size, 1), dtype=dtype, device=device) if present_a is None else present_a.to(device=device, dtype=dtype).view(batch_size, 1)
    pv = torch.ones((batch_size, 1), dtype=dtype, device=device) if present_v is None else present_v.to(device=device, dtype=dtype).view(batch_size, 1)
    # Automatic dead-sensor detection (unflagged silent zeroing: missing_audio_zero / missing_visual_zero)
    if logits_a is not None and penult_a is not None:
        alive_a = ((logits_a.float().norm(dim=-1, keepdim=True) + penult_a.float().norm(dim=-1, keepdim=True)) > 1e-5).to(dtype=dtype)
    elif logits_a is not None:
        alive_a = (logits_a.float().norm(dim=-1, keepdim=True) > 1e-5).to(dtype=dtype)
    else:
        alive_a = torch.ones_like(pa)
    if logits_v is not None and penult_v is not None:
        alive_v = ((logits_v.float().norm(dim=-1, keepdim=True) + penult_v.float().norm(dim=-1, keepdim=True)) > 1e-5).to(dtype=dtype)
    elif logits_v is not None:
        alive_v = (logits_v.float().norm(dim=-1, keepdim=True) > 1e-5).to(dtype=dtype)
    else:
        alive_v = torch.ones_like(pv)
    pa_eff = pa * alive_a
    pv_eff = pv * alive_v
    both_dead = (pa_eff <= 0.5) & (pv_eff <= 0.5)
    if both_dead.any():
        pa_eff = torch.where(both_dead, pa, pa_eff)
        pv_eff = torch.where(both_dead, pv, pv_eff)
    return pa_eff, pv_eff


def _modality_logit_stats(logits: Tensor) -> Tensor:
    """Return bounded per-sample uncertainty/energy stats [H, margin, max_p, energy]."""
    with torch.no_grad():
        c = max(2, logits.shape[-1])
        lp = F.log_softmax(logits.float(), dim=-1)
        p = lp.exp()
        ent = -(p * lp).sum(dim=-1, keepdim=True) / math.log(c)
        top = torch.topk(p, k=min(2, c), dim=-1).values
        margin = (top[:, :1] - top[:, 1:2]) if top.shape[-1] > 1 else top[:, :1]
        max_p = top[:, :1]
        lse = torch.logsumexp(logits.float(), dim=-1, keepdim=True) - logits.float().mean(dim=-1, keepdim=True)
        energy = torch.tanh(lse / 5.0)
        return torch.cat([ent, margin, max_p, energy], dim=-1)


def compute_calibration_metrics(
    probs: np.ndarray | Tensor,
    labels: np.ndarray | Tensor,
    confidences: np.ndarray | Tensor | None = None,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute ECE (15-bin), NLL, multiclass Brier score, and Risk-Coverage AURC."""
    p = probs.detach().cpu().float().numpy() if torch.is_tensor(probs) else np.asarray(probs, dtype=np.float64)
    y = labels.detach().cpu().long().numpy() if torch.is_tensor(labels) else np.asarray(labels, dtype=np.int64)
    if p.ndim != 2 or y.ndim != 1 or len(p) != len(y) or len(y) == 0:
        raise ValueError("Invalid probs/labels shapes for calibration metrics")
    n, c = p.shape
    p = np.clip(p, 1e-12, 1.0)
    p = p / p.sum(axis=-1, keepdims=True)
    preds = p.argmax(axis=-1)
    correct = (preds == y).astype(np.float64)
    max_p = p.max(axis=-1)
    conf = (
        confidences.detach().cpu().float().numpy().reshape(-1)
        if torch.is_tensor(confidences)
        else (np.asarray(confidences, dtype=np.float64).reshape(-1) if confidences is not None else max_p)
    )

    nll = float(-np.mean(np.log(p[np.arange(n), y])))
    y_oh = np.eye(c, dtype=np.float64)[y]
    brier = float(np.mean(np.sum((p - y_oh) ** 2, axis=-1)))

    # 15-bin Expected Calibration Error (ECE) on predicted class probability max_p
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b_idx in range(n_bins):
        lo, hi = bin_edges[b_idx], bin_edges[b_idx + 1]
        in_bin = (max_p >= lo) & (max_p <= hi if b_idx == n_bins - 1 else max_p < hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            acc_bin = float(np.mean(correct[in_bin]))
            conf_bin = float(np.mean(max_p[in_bin]))
            ece += (cnt / n) * abs(acc_bin - conf_bin)

    # Risk-Coverage Curve & AURC (Selective Prediction sorted by descending confidence)
    order = np.argsort(-conf, kind="mergesort")
    sorted_err = 1.0 - correct[order]
    cum_risk = np.cumsum(sorted_err) / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(np.mean(cum_risk))
    # Optimal oracle AURC
    oracle_err = np.sort(1.0 - correct)
    oracle_risk = np.cumsum(oracle_err) / np.arange(1, n + 1, dtype=np.float64)
    e_aurc = float(max(0.0, aurc - float(np.mean(oracle_risk))))

    cov_grid = [0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    rc_curve = []
    for cov in cov_grid:
        k = max(1, min(n, int(round(cov * n))))
        rc_curve.append({"coverage": float(k / n), "risk": float(cum_risk[k - 1]), "accuracy": float(1.0 - cum_risk[k - 1])})

    return {
        "ece": float(ece),
        "nll": float(nll),
        "brier": float(brier),
        "aurc": float(aurc),
        "e_aurc": float(e_aurc),
        "risk_coverage_curve": rc_curve,
    }


def apply_structured_degradation_batch(
    batch: dict[str, Tensor],
    labels: Tensor,
    *,
    corrupt_prob: float = 0.25,
    proto_a: Tensor | None = None,
    proto_v: Tensor | None = None,
    feat_mean_a: Tensor | None = None,
    feat_std_a: Tensor | None = None,
    feat_mean_v: Tensor | None = None,
    feat_std_v: Tensor | None = None,
) -> tuple[dict[str, Tensor], Tensor, Tensor]:
    """Generate structured OOD/conflict/dropout/real-bank corrupted batch for fair Stage-2 training.

    Returns `(corrupted_batch, clean_mask_a, clean_mask_v)` where `clean_mask_m` is `(B, 1)`
    with `1.0` for intact modality `m` and `0.0` for corrupted modality `m`.
    """
    la_c = batch["logits_a"].float().clone()
    lv_c = batch["logits_v"].float().clone()
    pa_c = batch["penult_a"].float().clone()
    pv_c = batch["penult_v"].float().clone()
    bsz, nc = la_c.shape
    dev = la_c.device

    has_seq = "seq_a" in batch and "seq_v" in batch
    sa_c = batch["seq_a"].float().clone() if has_seq else None
    sv_c = batch["seq_v"].float().clone() if has_seq else None

    half = max(1, bsz // 2)
    clean_a = torch.ones((bsz, 1), dtype=la_c.dtype, device=dev)
    clean_v = torch.ones((bsz, 1), dtype=la_c.dtype, device=dev)
    # First half corrupts visual (audio intact); second half corrupts audio (visual intact)
    clean_v[:half] = 0.0
    clean_a[half:] = 0.0

    # --- Visual structured degradations on indices [0 : half] ---
    v_std_p = (feat_std_v.to(dev) if feat_std_v is not None else pv_c.std(dim=0, keepdim=True)).clamp(min=0.1)
    v_mean_p = feat_mean_v.to(dev) if feat_mean_v is not None else pv_c.mean(dim=0, keepdim=True)
    v_std_l = lv_c.std(dim=0, keepdim=True).clamp(min=0.2)
    q1 = max(1, half // 4)
    q2 = max(q1, (2 * half) // 4)
    q3 = max(q2, (3 * half) // 4)

    # Mode 1 [0:q1]: Real cached visual degradation bank if available, else OOD attractor collapse
    if "deg_logits_v" in batch and "deg_penult_v" in batch:
        lv_c[:q1] = batch["deg_logits_v"][:q1].float().to(dev)
        pv_c[:q1] = batch["deg_penult_v"][:q1].float().to(dev)
    else:
        bad_cls_v = int(torch.randint(0, nc, (1,), device=dev).item())
        dir_v = proto_v[bad_cls_v : bad_cls_v + 1].to(dev) if proto_v is not None else F.normalize(torch.randn(1, pv_c.shape[-1], device=dev), dim=-1)
        pv_c[:q1] = v_mean_p + dir_v * v_std_p * (3.5 + 1.5 * torch.rand((q1, 1), device=dev)) + 0.8 * v_std_p * torch.randn_like(pv_c[:q1])
        bias_lv = torch.full((q1, nc), -2.5, device=dev)
        bias_lv[:, bad_cls_v] = 4.0
        lv_c[:q1] = bias_lv + 0.4 * torch.randn_like(lv_c[:q1])

    # Mode 2 [q1:q2]: Cross-sample conflict swap (opposite-class visual)
    if q2 > q1:
        perm_v = torch.roll(torch.arange(bsz, device=dev), shifts=max(1, bsz // 3))[: q2 - q1]
        lv_c[q1:q2] = batch["logits_v"][perm_v].float()
        pv_c[q1:q2] = batch["penult_v"][perm_v].float()
        if sv_c is not None:
            sv_c[q1:q2] = batch["seq_v"][perm_v].float()

    # Mode 3 [q2:q3]: Heavy sensor noise & feature norm inflation
    if q3 > q2:
        pv_c[q2:q3] = pv_c[q2:q3] + 2.8 * v_std_p * torch.randn_like(pv_c[q2:q3])
        lv_c[q2:q3] = lv_c[q2:q3] + 2.5 * v_std_l * torch.randn_like(lv_c[q2:q3])
        if sv_c is not None:
            sv_c[q2:q3] = sv_c[q2:q3] + 2.5 * torch.randn_like(sv_c[q2:q3])

    # Mode 4 [q3:half]: Unflagged silent dead sensor (zeros)
    if half > q3:
        pv_c[q3:half] = 0.0
        lv_c[q3:half] = 0.0
        if sv_c is not None:
            sv_c[q3:half] = 0.0

    # --- Audio structured degradations on indices [half : bsz] ---
    rem = bsz - half
    a_std_p = (feat_std_a.to(dev) if feat_std_a is not None else pa_c.std(dim=0, keepdim=True)).clamp(min=0.1)
    a_mean_p = feat_mean_a.to(dev) if feat_mean_a is not None else pa_c.mean(dim=0, keepdim=True)
    a_std_l = la_c.std(dim=0, keepdim=True).clamp(min=0.2)
    a1 = half + max(1, rem // 4)
    a2 = half + max(a1 - half, (2 * rem) // 4)
    a3 = half + max(a2 - half, (3 * rem) // 4)

    # Mode 1 [half:a1]: Real cached audio 0dB/5dB bank if available, else 0dB OOD attractor collapse
    if "deg_logits_a" in batch and "deg_penult_a" in batch:
        la_c[half:a1] = batch["deg_logits_a"][half:a1].float().to(dev)
        pa_c[half:a1] = batch["deg_penult_a"][half:a1].float().to(dev)
    else:
        n_a1 = a1 - half
        bad_cls_a = int(torch.randint(0, nc, (1,), device=dev).item())
        dir_a = proto_a[bad_cls_a : bad_cls_a + 1].to(dev) if proto_a is not None else F.normalize(torch.randn(1, pa_c.shape[-1], device=dev), dim=-1)
        pa_c[half:a1] = a_mean_p + dir_a * a_std_p * (3.8 + 1.5 * torch.rand((n_a1, 1), device=dev)) + 0.8 * a_std_p * torch.randn_like(pa_c[half:a1])
        bias_la = torch.full((n_a1, nc), -2.5, device=dev)
        bias_la[:, bad_cls_a] = 4.2
        la_c[half:a1] = bias_la + 0.4 * torch.randn_like(la_c[half:a1])

    # Mode 2 [a1:a2]: Cross-sample conflict swap
    if a2 > a1:
        perm_a = torch.roll(torch.arange(bsz, device=dev), shifts=max(1, (2 * bsz) // 3))[a1:a2]
        la_c[a1:a2] = batch["logits_a"][perm_a].float()
        pa_c[a1:a2] = batch["penult_a"][perm_a].float()
        if sa_c is not None:
            sa_c[a1:a2] = batch["seq_a"][perm_a].float()

    # Mode 3 [a2:a3]: Heavy acoustic feature shift & logit noise
    if a3 > a2:
        pa_c[a2:a3] = pa_c[a2:a3] + 2.8 * a_std_p * torch.randn_like(pa_c[a2:a3])
        la_c[a2:a3] = la_c[a2:a3] + 2.5 * a_std_l * torch.randn_like(la_c[a2:a3])
        if sa_c is not None:
            sa_c[a2:a3] = sa_c[a2:a3] + 2.5 * torch.randn_like(sa_c[a2:a3])

    # Mode 4 [a3:bsz]: Unflagged silent dead sensor (zeros)
    if bsz > a3:
        pa_c[a3:bsz] = 0.0
        la_c[a3:bsz] = 0.0
        if sa_c is not None:
            sa_c[a3:bsz] = 0.0

    out_batch: dict[str, Tensor] = {
        "logits_a": la_c,
        "penult_a": pa_c,
        "logits_v": lv_c,
        "penult_v": pv_c,
    }
    if "backbone_a" in batch and "backbone_v" in batch:
        out_batch["backbone_a"] = pa_c if pa_c.shape == batch["backbone_a"].shape else batch["backbone_a"].float()
        out_batch["backbone_v"] = pv_c if pv_c.shape == batch["backbone_v"].shape else batch["backbone_v"].float()
    if sa_c is not None and sv_c is not None:
        out_batch["seq_a"] = sa_c
        out_batch["seq_v"] = sv_c
    return out_batch, clean_a, clean_v


class StaticCalPoeNet(nn.Module):
    """Frozen-Stage-1 global 4-scalar temperature & weight PoE ablation baseline."""

    def __init__(self, num_classes: int, class_specific_weights: bool = False) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.calibrator = NeutralCalibratedPoeHead(
            num_classes=self.num_classes,
            use_sample_gate=False,
            class_specific_weights=class_specific_weights,
        )

    def forward(
        self,
        batch: dict[str, Tensor],
        present_a: Tensor | None = None,
        present_v: Tensor | None = None,
    ) -> dict[str, Tensor]:
        la = batch["logits_a"].float()
        lv = batch["logits_v"].float()
        pa, pv = _presence_masks(
            la.shape[0], la.device, la.dtype, present_a, present_v,
            logits_a=la, penult_a=batch.get("penult_a"),
            logits_v=lv, penult_v=batch.get("penult_v"),
        )
        out = self.calibrator(la, lv, present_a=pa.squeeze(1), present_v=pv.squeeze(1))
        wa, wv, ta, tv = self.calibrator.effective_weights()
        return {
            "logits": out["logits"],
            "anchor_logits": out["logits"],
            "logits_a": la,
            "logits_v": lv,
            "wa": wa.unsqueeze(0).expand(la.shape[0], -1),
            "wv": wv.unsqueeze(0).expand(la.shape[0], -1),
            "ta": ta.view(1, 1).expand(la.shape[0], 1),
            "tv": tv.view(1, 1).expand(la.shape[0], 1),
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
        loss_ce = F.cross_entropy(out["logits"], labels, weight=class_weights)
        _, _, ta, tv = self.calibrator.effective_weights()
        uni = 0.5 * (
            F.cross_entropy(out["logits_a"] / ta, labels, weight=class_weights)
            + F.cross_entropy(out["logits_v"] / tv, labels, weight=class_weights)
        )
        loss_corrupt = out["logits"].new_zeros(())
        if self.training and corrupt_prob > 0.0 and labels.shape[0] >= 2:
            batch_c, _, _ = apply_structured_degradation_batch(batch, labels, corrupt_prob=corrupt_prob)
            out_c = self.forward(batch_c, present_a=present_a, present_v=present_v)
            loss_corrupt = float(corrupt_prob) * F.cross_entropy(out_c["logits"], labels, weight=class_weights)
        reg = 25.0 * self.calibrator.class_bias.square().mean() + 0.02 * 0.5 * (
            self.calibrator.raw_sa.square().mean() + self.calibrator.raw_sv.square().mean()
        )
        total = loss_ce + 0.5 * uni + loss_corrupt + reg
        return total, {"ce": float(loss_ce.item())}


class TmcEvidenceOOFNet(nn.Module):
    """Dirichlet evidence & Dempster-Shafer uncertainty fusion baseline (TMC-style on Stage-1 OOF)."""

    def __init__(
        self,
        audio_dim: int,
        visual_dim: int,
        num_classes: int,
        hidden_dim: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.ev_a = self._make_head(audio_dim, hidden_dim, dropout)
        self.ev_v = self._make_head(visual_dim, hidden_dim, dropout)

    def _make_head(self, feat_dim: int, hidden_dim: int, dropout: float) -> nn.Sequential:
        in_dim = feat_dim + self.num_classes
        return nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_classes),
        )

    def _evidence(self, head: nn.Sequential, penult: Tensor, logits: Tensor) -> Tensor:
        x = torch.cat([penult.float(), logits.float()], dim=-1)
        return F.softplus(head(x)).clamp(max=50.0)

    @staticmethod
    def _ds_combine(alpha_a: Tensor, alpha_v: Tensor) -> Tensor:
        c = alpha_a.shape[-1]
        s_a = alpha_a.sum(dim=-1, keepdim=True)
        s_v = alpha_v.sum(dim=-1, keepdim=True)
        b_a = (alpha_a - 1.0) / s_a
        b_v = (alpha_v - 1.0) / s_v
        u_a = float(c) / s_a
        u_v = float(c) / s_v
        bb_all = torch.matmul(b_a.unsqueeze(-1), b_v.unsqueeze(-2))
        diag = torch.diagonal(bb_all, dim1=-2, dim2=-1)
        conflict = bb_all.sum(dim=(-2, -1), keepdim=False).unsqueeze(-1) - diag.sum(dim=-1, keepdim=True)
        denom = (1.0 - conflict).clamp(min=1e-4)
        b_comb = (b_a * b_v + b_a * u_v + b_v * u_a) / denom
        u_comb = (u_a * u_v) / denom
        s_comb = float(c) / u_comb.clamp(min=1e-4)
        return (b_comb * s_comb + 1.0).clamp(min=1.0, max=200.0)

    @staticmethod
    def _edl_loss(alpha: Tensor, labels: Tensor, class_weights: Tensor | None, kl_coef: float = 0.05) -> Tensor:
        s = alpha.sum(dim=-1, keepdim=True)
        y_oh = F.one_hot(labels, num_classes=alpha.shape[-1]).float()
        digamma_s = torch.digamma(s)
        digamma_a = torch.digamma(alpha)
        edl = (y_oh * (digamma_s - digamma_a)).sum(dim=-1)
        if class_weights is not None:
            edl = edl * class_weights[labels]
        # KL divergence toward uniform Dirichlet on non-target evidence
        tilde_a = y_oh + (1.0 - y_oh) * alpha
        tilde_s = tilde_a.sum(dim=-1, keepdim=True)
        c = float(alpha.shape[-1])
        kl = (
            torch.lgamma(tilde_s.squeeze(-1))
            - math.lgamma(c)
            - torch.lgamma(tilde_a).sum(dim=-1)
            + ((tilde_a - 1.0) * (torch.digamma(tilde_a) - torch.digamma(tilde_s))).sum(dim=-1)
        )
        return edl.mean() + kl_coef * kl.mean()

    def forward(
        self,
        batch: dict[str, Tensor],
        present_a: Tensor | None = None,
        present_v: Tensor | None = None,
    ) -> dict[str, Tensor]:
        la = batch["logits_a"].float()
        lv = batch["logits_v"].float()
        pa, pv = _presence_masks(
            la.shape[0], la.device, la.dtype, present_a, present_v,
            logits_a=la, penult_a=batch.get("penult_a"),
            logits_v=lv, penult_v=batch.get("penult_v"),
        )
        alpha_a = self._evidence(self.ev_a, batch["penult_a"], la) + 1.0
        alpha_v = self._evidence(self.ev_v, batch["penult_v"], lv) + 1.0
        alpha_both = self._ds_combine(alpha_a, alpha_v)
        both = (pa > 0.5) & (pv > 0.5)
        only_a = (pa > 0.5) & (pv <= 0.5)
        alpha_eff = torch.where(both, alpha_both, torch.where(only_a, alpha_a, alpha_v))
        probs = alpha_eff / alpha_eff.sum(dim=-1, keepdim=True)
        logits = probs.clamp(min=1e-8).log()
        ua = float(self.num_classes) / alpha_a.sum(dim=-1, keepdim=True)
        uv = float(self.num_classes) / alpha_v.sum(dim=-1, keepdim=True)
        return {
            "logits": logits,
            "alpha_a": alpha_a,
            "alpha_v": alpha_v,
            "alpha_comb": alpha_eff,
            "logits_a": la,
            "logits_v": lv,
            "wa": (1.0 - ua).expand(-1, self.num_classes),
            "wv": (1.0 - uv).expand(-1, self.num_classes),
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
        l_comb = self._edl_loss(out["alpha_comb"], labels, class_weights)
        l_a = self._edl_loss(out["alpha_a"], labels, class_weights)
        l_v = self._edl_loss(out["alpha_v"], labels, class_weights)
        loss_corrupt = out["logits"].new_zeros(())
        if self.training and corrupt_prob > 0.0 and labels.shape[0] >= 2:
            batch_c, _, _ = apply_structured_degradation_batch(batch, labels, corrupt_prob=corrupt_prob)
            out_c = self.forward(batch_c, present_a=present_a, present_v=present_v)
            loss_corrupt = float(corrupt_prob) * self._edl_loss(out_c["alpha_comb"], labels, class_weights)
        total = l_comb + 0.5 * (l_a + l_v) + loss_corrupt
        return total, {"edl": float(l_comb.item())}


class QmfQualityOOFNet(nn.Module):
    """Quality-aware Multimodal Fusion baseline (QMF-style confidence/rank supervision on OOF)."""

    def __init__(
        self,
        audio_dim: int,
        visual_dim: int,
        num_classes: int,
        hidden_dim: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.proj_a = self._make_proj(audio_dim, hidden_dim, dropout)
        self.proj_v = self._make_proj(visual_dim, hidden_dim, dropout)
        self.head_a = nn.Linear(hidden_dim, num_classes)
        self.head_v = nn.Linear(hidden_dim, num_classes)
        self.conf_a = nn.Linear(hidden_dim + num_classes, 1)
        self.conf_v = nn.Linear(hidden_dim + num_classes, 1)

    @staticmethod
    def _make_proj(in_dim: int, out_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        batch: dict[str, Tensor],
        present_a: Tensor | None = None,
        present_v: Tensor | None = None,
    ) -> dict[str, Tensor]:
        la = batch["logits_a"].float()
        lv = batch["logits_v"].float()
        pa, pv = _presence_masks(
            la.shape[0], la.device, la.dtype, present_a, present_v,
            logits_a=la, penult_a=batch.get("penult_a"),
            logits_v=lv, penult_v=batch.get("penult_v"),
        )
        ha = self.proj_a(batch["penult_a"].float())
        hv = self.proj_v(batch["penult_v"].float())
        za = 0.5 * la + 0.5 * self.head_a(ha)
        zv = 0.5 * lv + 0.5 * self.head_v(hv)
        ca = torch.sigmoid(self.conf_a(torch.cat([ha, za], dim=-1))) * pa
        cv = torch.sigmoid(self.conf_v(torch.cat([hv, zv], dim=-1))) * pv
        denom = (ca + cv).clamp(min=1e-6)
        wa = ca / denom
        wv = cv / denom
        prob_a = F.softmax(za, dim=-1)
        prob_v = F.softmax(zv, dim=-1)
        fused_prob = (wa * prob_a + wv * prob_v).clamp(min=1e-8)
        return {
            "logits": fused_prob.log(),
            "za": za,
            "zv": zv,
            "ca": ca,
            "cv": cv,
            "logits_a": la,
            "logits_v": lv,
            "wa": wa.expand(-1, self.num_classes),
            "wv": wv.expand(-1, self.num_classes),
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
        loss_f = F.nll_loss(out["logits"], labels, weight=class_weights)
        loss_a_vec = F.cross_entropy(out["za"], labels, reduction="none")
        loss_v_vec = F.cross_entropy(out["zv"], labels, reduction="none")
        target_a = torch.exp(-loss_a_vec.detach()).unsqueeze(-1)
        target_v = torch.exp(-loss_v_vec.detach()).unsqueeze(-1)
        loss_cal = F.mse_loss(out["ca"], target_a) + F.mse_loss(out["cv"], target_v)
        # QMF pairwise confidence ranking: lower loss modality should carry higher confidence
        margin_rank = F.relu((out["ca"] - out["cv"]).squeeze(-1) * torch.sign(loss_a_vec - loss_v_vec).detach() + 0.05).mean()
        uni = 0.5 * (
            F.cross_entropy(out["za"], labels, weight=class_weights)
            + F.cross_entropy(out["zv"], labels, weight=class_weights)
        )
        loss_corrupt = out["logits"].new_zeros(())
        if self.training and corrupt_prob > 0.0 and labels.shape[0] >= 2:
            batch_c, clean_a, clean_v = apply_structured_degradation_batch(batch, labels, corrupt_prob=corrupt_prob)
            out_c = self.forward(batch_c, present_a=present_a, present_v=present_v)
            ce_c = F.nll_loss(out_c["logits"], labels, weight=class_weights)
            cal_c = F.mse_loss(out_c["ca"], target_a * clean_a) + F.mse_loss(out_c["cv"], target_v * clean_v)
            loss_corrupt = float(corrupt_prob) * (ce_c + 0.3 * cal_c)
        total = loss_f + 0.5 * uni + 0.5 * loss_cal + 0.2 * margin_rank + loss_corrupt
        return total, {"nll": float(loss_f.item()), "cal": float(loss_cal.item())}


class DynamicQCalPoeNet(nn.Module):
    """Huber/Jeffreys Contamination-Resistant Dynamic PoE (`T-DQPoE`) over frozen Stage-1 OOF features."""

    def __init__(
        self,
        audio_dim: int,
        visual_dim: int,
        num_classes: int,
        align_dim: int = 64,
        hidden_dim: int = 64,
        dropout: float = 0.35,
        class_specific_weights: bool = False,
        min_temp: float = 0.85,
        max_temp: float = 6.0,
        max_w_delta: float = 0.6,
        max_t_delta: float = 1.0,
        cm_max_delta: float = 0.25,
        use_residual: bool = True,
        use_dynamic_temp: bool = True,
        use_defensive_mix: bool = True,
        use_ood_temp: bool = True,
        use_qual_loss: bool = True,
        use_align_loss: bool = True,
        use_corrupt_loss: bool = True,
        use_temporal_k8: bool = True,
        n_temporal_tokens: int = 8,
    ) -> None:
        super().__init__()
        self.audio_dim = int(audio_dim)
        self.visual_dim = int(visual_dim)
        self.num_classes = int(num_classes)
        self.align_dim = int(align_dim)
        self.hidden_dim = int(hidden_dim)
        self.min_temp = float(min_temp)
        self.max_temp = float(max_temp)
        self.max_w_delta = float(max_w_delta)
        self.max_t_delta = float(max_t_delta)
        self.cm_max_delta = float(cm_max_delta)
        self.use_residual = bool(use_residual)
        self.use_dynamic_temp = bool(use_dynamic_temp)
        self.use_defensive_mix = bool(use_defensive_mix)
        self.use_ood_temp = bool(use_ood_temp)
        self.use_qual_loss = bool(use_qual_loss)
        self.use_align_loss = bool(use_align_loss)
        self.use_corrupt_loss = bool(use_corrupt_loss)
        self.use_temporal_k8 = bool(use_temporal_k8)
        self.n_temporal_tokens = int(n_temporal_tokens)

        self.prior = NeutralCalibratedPoeHead(
            num_classes=self.num_classes,
            use_sample_gate=False,
            class_specific_weights=class_specific_weights,
        )
        self.norm_a = nn.LayerNorm(audio_dim)
        self.norm_v = nn.LayerNorm(visual_dim)

        # Registered clean manifold statistics buffers (fitted on oof_train via fit_manifold_stats)
        self.register_buffer("manifold_ready", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("feat_mean_a", torch.zeros(1, audio_dim))
        self.register_buffer("feat_std_a", torch.ones(1, audio_dim))
        self.register_buffer("feat_mean_v", torch.zeros(1, visual_dim))
        self.register_buffer("feat_std_v", torch.ones(1, visual_dim))
        self.register_buffer("proto_a", F.normalize(torch.randn(self.num_classes, audio_dim), dim=-1))
        self.register_buffer("proto_v", F.normalize(torch.randn(self.num_classes, visual_dim), dim=-1))
        self.register_buffer("norm_stats_a", torch.tensor([math.sqrt(float(audio_dim)), 1.0]))
        self.register_buffer("norm_stats_v", torch.tensor([math.sqrt(float(visual_dim)), 1.0]))
        self.register_buffer("sim_stats_a", torch.tensor([0.35, 0.18]))
        self.register_buffer("sim_stats_v", torch.tensor([0.35, 0.18]))
        self.register_buffer("norm_thresh", torch.tensor([7.5, 7.5]))

        self.qual_a = nn.Sequential(
            nn.Dropout(min(0.6, dropout * 2.0)),
            nn.Linear(audio_dim + 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.qual_v = nn.Sequential(
            nn.Dropout(min(0.6, dropout * 2.0)),
            nn.Linear(visual_dim + 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        # Initialize high-dim feature columns of qual_a/v near zero so Epoch 1 starts speaker-invariant
        with torch.no_grad():
            self.qual_a[1].weight[:, :audio_dim].mul_(0.02)
            self.qual_v[1].weight[:, :visual_dim].mul_(0.02)

        # Low-rank speaker-invariant logit refine heads (QMF-style 0.85*logits + 0.15*head(proj(feat)))
        self.refine_a = nn.Sequential(
            nn.Dropout(min(0.5, dropout * 1.5)),
            nn.Linear(audio_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_classes),
        )
        self.refine_v = nn.Sequential(
            nn.Dropout(min(0.5, dropout * 1.5)),
            nn.Linear(visual_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_classes),
        )
        nn.init.zeros_(self.refine_a[-1].weight)
        nn.init.zeros_(self.refine_a[-1].bias)
        nn.init.zeros_(self.refine_v[-1].weight)
        nn.init.zeros_(self.refine_v[-1].bias)
        self.mix_logit = nn.Parameter(torch.tensor(-1.5))

        self.align_a = nn.Sequential(
            nn.Linear(audio_dim, align_dim),
            nn.GELU(),
            nn.Linear(align_dim, align_dim),
        )
        self.align_v = nn.Sequential(
            nn.Linear(visual_dim, align_dim),
            nn.GELU(),
            nn.Linear(align_dim, align_dim),
        )
        self.align_logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

        # 12 bounded sample-wise quality/agreement/OOD descriptors -> (d_wa, d_wv, d_ta, d_tv)
        self.dyn_gate = nn.Sequential(
            nn.Linear(12, 32),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(32, 4),
        )
        nn.init.zeros_(self.dyn_gate[-1].weight)
        nn.init.zeros_(self.dyn_gate[-1].bias)

        # Alignment & co-reliability gated low-rank bilinear + K=8 temporal cross-modal residual
        self.align_gate_slope = nn.Parameter(torch.tensor(5.0))
        self.align_gate_thresh = nn.Parameter(torch.tensor(0.05))
        self.res_proj_a = nn.Sequential(nn.Dropout(min(0.5, dropout * 1.5)), nn.Linear(audio_dim, align_dim))
        self.res_proj_v = nn.Sequential(nn.Dropout(min(0.5, dropout * 1.5)), nn.Linear(visual_dim, align_dim))

        heads = 4 if (align_dim % 4 == 0) else (2 if align_dim % 2 == 0 else 1)
        self.seq_proj_a = nn.Sequential(nn.LayerNorm(audio_dim), nn.Linear(audio_dim, align_dim))
        self.seq_proj_v = nn.Sequential(nn.LayerNorm(visual_dim), nn.Linear(visual_dim, align_dim))
        self.seq_pos = nn.Parameter(torch.randn(1, self.n_temporal_tokens, align_dim) * 0.01)
        self.temporal_cm_layer = BidirectionalCrossModalLayer(align_dim, heads=heads, dropout=dropout)

        self.res_mlp = nn.Sequential(
            nn.LayerNorm(4 * align_dim),
            nn.Linear(4 * align_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_classes),
        )
        nn.init.zeros_(self.res_mlp[-1].weight)
        nn.init.zeros_(self.res_mlp[-1].bias)

    @torch.no_grad()
    def fit_manifold_stats(self, batch: dict[str, Tensor], labels: Tensor) -> None:
        """Fit speaker-invariant standardized class prototypes & Mahalanobis norm stats on clean oof_train."""
        xa = batch["penult_a"].detach().float()
        xv = batch["penult_v"].detach().float()
        y = labels.detach().long()
        if xa.shape[0] < self.num_classes:
            return
        ma = xa.mean(dim=0, keepdim=True)
        sa = xa.std(dim=0, keepdim=True).clamp(min=1e-3)
        mv = xv.mean(dim=0, keepdim=True)
        sv = xv.std(dim=0, keepdim=True).clamp(min=1e-3)
        za = (xa - ma) / sa
        zv = (xv - mv) / sv

        pa_list, pv_list = [], []
        for c in range(self.num_classes):
            mask_c = y == c
            if mask_c.any():
                pa_list.append(F.normalize(za[mask_c].mean(dim=0, keepdim=True), dim=-1).squeeze(0))
                pv_list.append(F.normalize(zv[mask_c].mean(dim=0, keepdim=True), dim=-1).squeeze(0))
            else:
                pa_list.append(F.normalize(za.mean(dim=0, keepdim=True), dim=-1).squeeze(0))
                pv_list.append(F.normalize(zv.mean(dim=0, keepdim=True), dim=-1).squeeze(0))
        proto_a = torch.stack(pa_list, dim=0)
        proto_v = torch.stack(pv_list, dim=0)

        na_norm = za.norm(dim=-1)
        nv_norm = zv.norm(dim=-1)
        sim_a = torch.matmul(F.normalize(za, dim=-1), proto_a.t()).max(dim=-1).values
        sim_v = torch.matmul(F.normalize(zv, dim=-1), proto_v.t()).max(dim=-1).values

        self.feat_mean_a.copy_(ma)
        self.feat_std_a.copy_(sa)
        self.feat_mean_v.copy_(mv)
        self.feat_std_v.copy_(sv)
        self.proto_a.copy_(proto_a)
        self.proto_v.copy_(proto_v)
        self.norm_stats_a.copy_(torch.tensor([float(na_norm.mean().item()), float(na_norm.std().clamp(min=0.25).item())], device=xa.device))
        self.norm_stats_v.copy_(torch.tensor([float(nv_norm.mean().item()), float(nv_norm.std().clamp(min=0.25).item())], device=xv.device))
        self.sim_stats_a.copy_(torch.tensor([float(sim_a.mean().item()), float(sim_a.std().clamp(min=0.05).item())], device=xa.device))
        self.sim_stats_v.copy_(torch.tensor([float(sim_v.mean().item()), float(sim_v.std().clamp(min=0.05).item())], device=xv.device))
        za_norm = ((na_norm - self.norm_stats_a[0]) / self.norm_stats_a[1]).abs()
        zv_norm = ((nv_norm - self.norm_stats_v[0]) / self.norm_stats_v[1]).abs()
        th_a = min(6.2, max(5.6, float(torch.quantile(za_norm, 0.99).item()) + 1.0))
        th_v = min(6.2, max(5.6, float(torch.quantile(zv_norm, 0.99).item()) + 1.0))
        self.norm_thresh.copy_(torch.tensor([th_a, th_v], device=xa.device))
        self.manifold_ready.fill_(True)

    def _compute_ood_scores(
        self,
        raw_a: Tensor,
        raw_v: Tensor,
        la: Tensor,
        lv: Tensor,
        pa: Tensor,
        pv: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute per-sample OOD contamination score d_ood_a, d_ood_v >= 0 from manifold & prototype consistency."""
        with torch.no_grad():
            if not bool(self.manifold_ready.item()):
                return (1.0 - pa) * 5.0, (1.0 - pv) * 5.0

            za = (raw_a - self.feat_mean_a) / self.feat_std_a.clamp(min=1e-3)
            zv = (raw_v - self.feat_mean_v) / self.feat_std_v.clamp(min=1e-3)

            na_norm = za.norm(dim=-1, keepdim=True)
            nv_norm = zv.norm(dim=-1, keepdim=True)
            z_norm_a = ((na_norm - self.norm_stats_a[0]) / self.norm_stats_a[1].clamp(min=0.25)).abs()
            z_norm_v = ((nv_norm - self.norm_stats_v[0]) / self.norm_stats_v[1].clamp(min=0.25)).abs()
            th_a = float(self.norm_thresh[0].item())
            th_v = float(self.norm_thresh[1].item())
            sim_a = torch.matmul(F.normalize(za, dim=-1), self.proto_a.t())
            sim_v = torch.matmul(F.normalize(zv, dim=-1), self.proto_v.t())
            max_sim_a = sim_a.max(dim=-1, keepdim=True).values
            max_sim_v = sim_v.max(dim=-1, keepdim=True).values
            ood_norm_a = F.relu(z_norm_a - th_a) * 2.5
            ood_norm_v = F.relu(z_norm_v - th_v) * 2.5
            ood_proto_a = F.relu(0.22 - max_sim_a) * F.relu(z_norm_a - (th_a - 0.8)) * 3.5
            ood_proto_v = F.relu(0.22 - max_sim_v) * F.relu(z_norm_v - (th_v - 0.8)) * 3.5

            d_ood_a = (ood_norm_a + ood_proto_a).clamp(0.0, 8.0) + (1.0 - pa) * 8.0
            d_ood_v = (ood_norm_v + ood_proto_v).clamp(0.0, 8.0) + (1.0 - pv) * 8.0
            return d_ood_a, d_ood_v

    def _compute_descriptors(
        self,
        la: Tensor,
        lv: Tensor,
        raw_a: Tensor,
        raw_v: Tensor,
        na: Tensor,
        nv: Tensor,
        pa: Tensor,
        pv: Tensor,
    ) -> dict[str, Tensor]:
        stats_a = _modality_logit_stats(la)
        stats_v = _modality_logit_stats(lv)
        d_ood_a, d_ood_v = self._compute_ood_scores(raw_a, raw_v, la, lv, pa, pv)

        qa_logit = self.qual_a(torch.cat([na, stats_a], dim=-1)) - 1.25 * d_ood_a
        qv_logit = self.qual_v(torch.cat([nv, stats_v], dim=-1)) - 1.25 * d_ood_v
        qa = torch.sigmoid(qa_logit) * pa
        qv = torch.sigmoid(qv_logit) * pv

        ea = F.normalize(self.align_a(na), dim=-1) * pa
        ev = F.normalize(self.align_v(nv), dim=-1) * pv
        s_av = (ea * ev).sum(dim=-1, keepdim=True)

        wa0, wv0, ta0, tv0 = self.prior.effective_weights()
        lp_a0 = F.log_softmax(la / ta0, dim=-1)
        lp_v0 = F.log_softmax(lv / tv0, dim=-1)
        p_a0 = lp_a0.exp()
        p_v0 = lp_v0.exp()
        m_p = 0.5 * (p_a0 + p_v0).clamp(min=1e-8)
        log_m = m_p.log()
        js = 0.5 * ((p_a0 * (lp_a0 - log_m)).sum(dim=-1, keepdim=True) + (p_v0 * (lp_v0 - log_m)).sum(dim=-1, keepdim=True))
        js_norm = (js / math.log(2.0)).clamp(0.0, 1.0)
        log_q_ratio = torch.clamp(torch.log((qa + 1e-4) / (qv + 1e-4)), -3.0, 3.0)

        ood_a_norm = torch.tanh(d_ood_a / 2.5)
        ood_v_norm = torch.tanh(d_ood_v / 2.5)

        both = pa * pv
        desc = torch.cat(
            [
                qa,
                qv,
                qa - qv,
                stats_a[:, 0:1],
                stats_v[:, 0:1],
                stats_a[:, 1:2],
                stats_v[:, 1:2],
                s_av,
                js_norm,
                log_q_ratio,
                ood_a_norm,
                ood_v_norm,
            ],
            dim=-1,
        )
        return {
            "qa_logit": qa_logit,
            "qv_logit": qv_logit,
            "qa": qa,
            "qv": qv,
            "ea": ea,
            "ev": ev,
            "s_av": s_av,
            "d_ood_a": d_ood_a,
            "d_ood_v": d_ood_v,
            "js_norm": js_norm,
            "desc": desc * both,
            "wa0": wa0,
            "wv0": wv0,
            "ta0": ta0,
            "tv0": tv0,
            "both": both,
        }

    def forward(
        self,
        batch: dict[str, Tensor],
        present_a: Tensor | None = None,
        present_v: Tensor | None = None,
    ) -> dict[str, Tensor]:
        la = batch["logits_a"].float()
        lv = batch["logits_v"].float()
        raw_a = batch["penult_a"].float()
        raw_v = batch["penult_v"].float()
        bsz = la.shape[0]
        pa, pv = _presence_masks(
            bsz, la.device, la.dtype, present_a, present_v,
            logits_a=la, penult_a=raw_a, logits_v=lv, penult_v=raw_v,
        )
        na = self.norm_a(raw_a) * pa
        nv = self.norm_v(raw_v) * pv

        info = self._compute_descriptors(la, lv, raw_a, raw_v, na, nv, pa, pv)
        gate_out = self.dyn_gate(info["desc"])
        both = info["both"]

        d_wa = self.max_w_delta * torch.tanh(gate_out[:, 0:1]) * both
        d_wv = self.max_w_delta * torch.tanh(gate_out[:, 1:2]) * both

        # Huber/Jeffreys Contamination-Resistant Trust Factor s_trust in [0, 1]
        if self.use_ood_temp:
            ood_suppress_a = torch.exp(-0.95 * info["d_ood_a"])
            ood_suppress_v = torch.exp(-0.95 * info["d_ood_v"])
        else:
            ood_suppress_a = torch.ones_like(pa)
            ood_suppress_v = torch.ones_like(pv)

        raw_wa = info["wa0"].unsqueeze(0) * torch.exp(d_wa) * ood_suppress_a
        raw_wv = info["wv0"].unsqueeze(0) * torch.exp(d_wv) * ood_suppress_v
        scale_w = (0.5 * (raw_wa + raw_wv)).clamp(min=1e-8)
        eff_wa = torch.where(both > 0.5, raw_wa / scale_w, pa)
        eff_wv = torch.where(both > 0.5, raw_wv / scale_w, pv)

        if self.use_dynamic_temp:
            d_ta = self.max_t_delta * torch.tanh(gate_out[:, 2:3]) * both
            d_tv = self.max_t_delta * torch.tanh(gate_out[:, 3:4]) * both
            ta_base = (info["ta0"] * torch.exp(d_ta)).clamp(self.min_temp, self.max_temp)
            tv_base = (info["tv0"] * torch.exp(d_tv)).clamp(self.min_temp, self.max_temp)
        else:
            ta_base = info["ta0"].clamp(self.min_temp, self.max_temp).view(1, 1).expand(bsz, 1)
            tv_base = info["tv0"].clamp(self.min_temp, self.max_temp).view(1, 1).expand(bsz, 1)

        if self.use_ood_temp:
            ta_i = (ta_base * (1.0 + 1.5 * info["d_ood_a"] * both)).clamp(self.min_temp, 25.0)
            tv_i = (tv_base * (1.0 + 1.5 * info["d_ood_v"] * both)).clamp(self.min_temp, 25.0)
        else:
            ta_i = ta_base
            tv_i = tv_base

        # Defensive Huber/Jeffreys Background Mixture eliminates unbounded Log-Veto when a modality is weak or OOD
        gate_mag = float(self.dyn_gate[-1].weight.detach().abs().max().item())
        use_def = self.use_defensive_mix and (bool(self.manifold_ready.item()) or gate_mag > 1e-7)
        if use_def:
            uni_p = 1.0 / float(self.num_classes)
            la_ref = la + 0.15 * torch.tanh(self.refine_a(na)) * ood_suppress_a * both
            lv_ref = lv + 0.15 * torch.tanh(self.refine_v(nv)) * ood_suppress_v * both
            # Modality reliability trust: near 1.0 (~0.97+) on clean in-distribution data, smoothly annealing under OOD/conflict
            s_trust_a = ((0.94 + 0.06 * info["qa"]) * ood_suppress_a).clamp(0.02, 1.0)
            s_trust_v = ((0.92 + 0.08 * info["qv"]) * ood_suppress_v).clamp(0.02, 1.0)
            s_trust_a = torch.where(both > 0.5, s_trust_a, torch.ones_like(s_trust_a))
            s_trust_v = torch.where(both > 0.5, s_trust_v, torch.ones_like(s_trust_v))
            pa_prob = F.softmax(la_ref / ta_i, dim=-1)
            pv_prob = F.softmax(lv_ref / tv_i, dim=-1)
            lp_a = torch.log((s_trust_a * pa_prob + (1.0 - s_trust_a) * uni_p).clamp(min=1e-8))
            lp_v = torch.log((s_trust_v * pv_prob + (1.0 - s_trust_v) * uni_p).clamp(min=1e-8))
        else:
            s_trust_a = ood_suppress_a * pa
            s_trust_v = ood_suppress_v * pv
            lp_a = F.log_softmax(la / ta_i, dim=-1)
            lp_v = F.log_softmax(lv / tv_i, dim=-1)

        denom = (pa + pv).clamp(min=1.0)
        poe_anchor = (eff_wa * lp_a + eff_wv * lp_v) / denom + self.prior.class_bias.unsqueeze(0)
        if use_def:
            w_sum = (eff_wa + eff_wv).clamp(min=1e-6)
            lin_mix = ((eff_wa / w_sum) * pa_prob + (eff_wv / w_sum) * pv_prob).clamp(min=1e-8).log() + self.prior.class_bias.unsqueeze(0)
            alpha_lin = 0.20 * torch.sigmoid(self.mix_logit) * both
            anchor_logits = (1.0 - alpha_lin) * poe_anchor + alpha_lin * lin_mix
        else:
            anchor_logits = poe_anchor

        if self.use_residual:
            za = F.gelu(self.res_proj_a(na)) * pa
            zv = F.gelu(self.res_proj_v(nv)) * pv
            if (
                self.use_temporal_k8
                and "seq_a" in batch
                and "seq_v" in batch
                and batch["seq_a"].shape[-1] == self.audio_dim
                and batch["seq_v"].shape[-1] == self.visual_dim
            ):
                sa = batch["seq_a"].float()
                sv = batch["seq_v"].float()
                k_len = min(self.n_temporal_tokens, sa.shape[1], sv.shape[1])
                ha = self.seq_proj_a(sa[:, :k_len]) + self.seq_pos[:, :k_len]
                hv = self.seq_proj_v(sv[:, :k_len]) + self.seq_pos[:, :k_len]
                t_mask = torch.ones((bsz, k_len), dtype=torch.bool, device=la.device)
                ca, cv = self.temporal_cm_layer(ha, t_mask, hv, t_mask)
                za = 0.5 * (za + F.gelu(ca.mean(dim=1)) * pa)
                zv = 0.5 * (zv + F.gelu(cv.mean(dim=1)) * pv)
            res_in = torch.cat([za, zv, za * zv, za - zv], dim=-1)
            align_trust = torch.sigmoid(self.align_gate_slope.clamp(1.0, 20.0) * (info["s_av"] - self.align_gate_thresh))
            co_rel = s_trust_a * s_trust_v * (1.0 - 0.5 * info["js_norm"])
            delta_cm = self.cm_max_delta * torch.tanh(self.res_mlp(res_in)) * align_trust * co_rel * both
        else:
            delta_cm = torch.zeros_like(anchor_logits)

        logits = anchor_logits + delta_cm
        return {
            "logits": logits,
            "anchor_logits": anchor_logits,
            "delta_cm": delta_cm,
            "logits_a": la,
            "logits_v": lv,
            "qa": info["qa"],
            "qv": info["qv"],
            "qa_logit": info["qa_logit"],
            "qv_logit": info["qv_logit"],
            "s_trust_a": s_trust_a,
            "s_trust_v": s_trust_v,
            "d_ood_a": info["d_ood_a"],
            "d_ood_v": info["d_ood_v"],
            "ea": info["ea"],
            "ev": info["ev"],
            "s_av": info["s_av"],
            "wa": eff_wa,
            "wv": eff_wv,
            "ta": ta_i,
            "tv": tv_i,
        }

    def optimizer_groups(
        self,
        cal_lr: float = 1.5e-2,
        head_lr: float = 4e-4,
        weight_decay: float = 2e-2,
    ) -> list[dict[str, Any]]:
        cal_params = [p for p in self.prior.parameters() if p.requires_grad]
        cal_ids = {id(p) for p in cal_params}
        decay, no_decay = [], []
        for pname, p in self.named_parameters():
            if not p.requires_grad or id(p) in cal_ids:
                continue
            if p.ndim <= 1 or "bias" in pname or "norm" in pname.lower() or "align_gate" in pname or "logit_scale" in pname or "seq_pos" in pname:
                no_decay.append(p)
            else:
                decay.append(p)
        groups = [{"params": cal_params, "lr": cal_lr, "weight_decay": 0.0, "group_name": "prior_cal_no_decay"}]
        if decay:
            groups.append({"params": decay, "lr": head_lr, "weight_decay": weight_decay, "group_name": "dyn_head_decay"})
        if no_decay:
            groups.append({"params": no_decay, "lr": head_lr, "weight_decay": 0.0, "group_name": "dyn_head_no_decay"})
        return groups

    def compute_loss(
        self,
        batch: dict[str, Tensor],
        labels: Tensor,
        class_weights: Tensor | None = None,
        present_a: Tensor | None = None,
        present_v: Tensor | None = None,
        corrupt_prob: float = 0.25,
    ) -> tuple[Tensor, dict[str, float]]:
        """Multi-task loss: fused/anchor CE + unimodal quality BCE + clean InfoNCE + structured degradation invariance."""
        out = self.forward(batch, present_a=present_a, present_v=present_v)
        loss_full = F.cross_entropy(out["logits"], labels, weight=class_weights)
        loss_anc = F.cross_entropy(out["anchor_logits"], labels, weight=class_weights)
        # Non-degradation margin: residual refinement should never degrade below anchor CE
        loss_hinge = F.relu(loss_full - loss_anc.detach())

        _, _, ta0, tv0 = self.prior.effective_weights()
        uni_cal = 0.5 * (
            F.cross_entropy(out["logits_a"] / ta0, labels, weight=class_weights)
            + F.cross_entropy(out["logits_v"] / tv0, labels, weight=class_weights)
        )

        # Clean unimodal correctness labels for self-reliability predictors qa, qv
        with torch.no_grad():
            corr_a = (out["logits_a"].argmax(dim=-1) == labels).float().unsqueeze(-1)
            corr_v = (out["logits_v"].argmax(dim=-1) == labels).float().unsqueeze(-1)
        if self.use_qual_loss:
            loss_qual = 0.5 * (
                F.binary_cross_entropy_with_logits(out["qa_logit"], corr_a)
                + F.binary_cross_entropy_with_logits(out["qv_logit"], corr_v)
            )
        else:
            loss_qual = out["logits"].new_zeros(())

        # Symmetric InfoNCE cross-modal alignment on clean paired representations
        bsz = labels.shape[0]
        if self.use_align_loss and bsz >= 2:
            scale = self.align_logit_scale.exp().clamp(1.0, 50.0)
            sim_mat = scale * torch.matmul(out["ea"], out["ev"].t())
            idx = torch.arange(bsz, device=labels.device)
            loss_align = 0.5 * (F.cross_entropy(sim_mat, idx) + F.cross_entropy(sim_mat.t(), idx))
        else:
            loss_align = out["logits"].new_zeros(())

        # Structured OOD/conflict/dropout corruption training so gate & quality shift decisively to surviving expert
        loss_corrupt = out["logits"].new_zeros(())
        if self.training and self.use_corrupt_loss and corrupt_prob > 0.0 and bsz >= 2:
            batch_c, clean_a, clean_v = apply_structured_degradation_batch(
                batch,
                labels,
                corrupt_prob=corrupt_prob,
                proto_a=self.proto_a if bool(self.manifold_ready.item()) else None,
                proto_v=self.proto_v if bool(self.manifold_ready.item()) else None,
                feat_mean_a=self.feat_mean_a if bool(self.manifold_ready.item()) else None,
                feat_std_a=self.feat_std_a if bool(self.manifold_ready.item()) else None,
                feat_mean_v=self.feat_mean_v if bool(self.manifold_ready.item()) else None,
                feat_std_v=self.feat_std_v if bool(self.manifold_ready.item()) else None,
            )
            out_c = self.forward(batch_c)
            ce_c = F.cross_entropy(out_c["logits"], labels, weight=class_weights)
            q_tgt_a = corr_a * clean_a
            q_tgt_v = corr_v * clean_v
            q_c = 0.5 * (
                F.binary_cross_entropy_with_logits(out_c["qa_logit"], q_tgt_a)
                + F.binary_cross_entropy_with_logits(out_c["qv_logit"], q_tgt_v)
            )
            loss_corrupt = float(corrupt_prob) * (ce_c + 0.5 * q_c)

        reg = (
            25.0 * self.prior.class_bias.square().mean()
            + 0.02 * 0.5 * (self.prior.raw_sa.square().mean() + self.prior.raw_sv.square().mean())
            + 0.01 * sum(p.square().mean() for p in self.dyn_gate.parameters())
        )
        total = loss_full + 0.45 * loss_anc + 0.25 * loss_hinge + 0.4 * uni_cal + 0.35 * loss_qual + 0.2 * loss_align + loss_corrupt + reg
        return total, {
            "ce_full": float(loss_full.item()),
            "ce_anc": float(loss_anc.item()),
            "qual": float(loss_qual.item()),
            "align": float(loss_align.item()),
        }


def build_stage2_oof_model(
    arch: str,
    audio_dim: int,
    visual_dim: int,
    num_classes: int,
    **kwargs: Any,
) -> nn.Module:
    if arch == "static_cal_poe":
        return StaticCalPoeNet(num_classes=num_classes, class_specific_weights=bool(kwargs.get("class_specific_weights", False)))
    if arch == "tmc_oof":
        return TmcEvidenceOOFNet(audio_dim=audio_dim, visual_dim=visual_dim, num_classes=num_classes)
    if arch == "qmf_oof":
        return QmfQualityOOFNet(audio_dim=audio_dim, visual_dim=visual_dim, num_classes=num_classes)
    if arch == "dynamic_qcal_poe":
        return DynamicQCalPoeNet(audio_dim=audio_dim, visual_dim=visual_dim, num_classes=num_classes, **kwargs)
    raise ValueError(f"Unknown Stage-2 OOF arch: {arch}")
