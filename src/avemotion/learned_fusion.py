"""Small, mask-aware fusion families over immutable frozen-parent sequences.

These are registered research candidates, not reproductions of MulT or MBT.
Masks describe observed tokens; a missing modality is deliberately rejected in
this paired-data stage. Attention and learned gates are not causal explanations.
"""
from __future__ import annotations

import torch
from torch import nn

from .models import SecondsPositionEncoding, masked_stats


FAMILIES = ("concat", "gated", "cross_attention")


def clean_sequence(values, mask, times, dim):
    if values.ndim != 3 or values.shape[-1] != dim:
        raise ValueError("Feature sequence width differs from frozen-parent contract")
    if mask.dtype != torch.bool or mask.shape != values.shape[:2] or not mask.any(1).all():
        raise ValueError("Every paired example needs a valid boolean modality mask")
    if times.shape != mask.shape or not torch.isfinite(values[mask]).all() or not torch.isfinite(times[mask]).all():
        raise ValueError("Nonfinite observed feature or timestamp")
    observed_times = times.float().masked_fill(~mask, -torch.inf)
    prior_max = torch.cat((observed_times.new_full((len(times), 1), -torch.inf),
                           observed_times.cummax(dim=1).values[:, :-1]), dim=1)
    if ((observed_times < prior_max) & mask).any():
        raise ValueError("Observed timestamps must be ordered")
    return values.float().masked_fill(~mask[..., None], 0), times.float().masked_fill(~mask, 0)


class LearnedFusion(nn.Module):
    def __init__(self, family, audio_dim=1024, visual_dim=256, dim=128,
                 num_classes=6, heads=4, dropout=.2):
        super().__init__()
        if family not in FAMILIES or dim < 2 or dim % 2 or heads < 1 or dim % heads:
            raise ValueError("Unknown fusion family or invalid attention width")
        if min(audio_dim, visual_dim) < 1 or num_classes < 2 or not 0 <= dropout < 1:
            raise ValueError("Invalid feature/class/dropout configuration")
        self.family, self.audio_dim, self.visual_dim = family, audio_dim, visual_dim
        self.audio_project = nn.Sequential(nn.LayerNorm(audio_dim), nn.Linear(audio_dim, dim))
        self.visual_project = nn.Sequential(nn.LayerNorm(visual_dim), nn.Linear(visual_dim, dim))
        if family == "gated":
            self.audio_pool = nn.Sequential(nn.LayerNorm(dim * 2), nn.Linear(dim * 2, dim), nn.GELU())
            self.visual_pool = nn.Sequential(nn.LayerNorm(dim * 2), nn.Linear(dim * 2, dim), nn.GELU())
            self.gate = nn.Linear(dim * 2, 1)
            classifier_width = dim
        else:
            classifier_width = dim * 4
        if family == "cross_attention":
            self.position = SecondsPositionEncoding(dim, scale=10.)
            self.audio_from_visual = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
            self.visual_from_audio = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
            self.audio_norm, self.visual_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.classifier = nn.Sequential(nn.LayerNorm(classifier_width), nn.Linear(classifier_width, dim),
                                        nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, num_classes))

    def forward(self, batch):
        am, vm = batch['audio_mask'], batch['visual_mask']
        a, at = clean_sequence(batch['audio_sequence'], am, batch['audio_times_s'], self.audio_dim)
        v, vt = clean_sequence(batch['visual_sequence'], vm, batch['visual_times_s'], self.visual_dim)
        if a.shape[0] != v.shape[0]:
            raise ValueError("Modalities need identical sample ordering and batch size")
        a, v = self.audio_project(a), self.visual_project(v)
        if self.family == 'cross_attention':
            a = (a + self.position(at)).masked_fill(~am[..., None], 0)
            v = (v + self.position(vt)).masked_fill(~vm[..., None], 0)
            av = self.audio_from_visual(a, v, v, key_padding_mask=~vm, need_weights=False)[0]
            va = self.visual_from_audio(v, a, a, key_padding_mask=~am, need_weights=False)[0]
            a, v = self.audio_norm(a + av), self.visual_norm(v + va)
        ap, vp = masked_stats(a, am), masked_stats(v, vm)
        output = {}
        if self.family == 'gated':
            ap, vp = self.audio_pool(ap), self.visual_pool(vp)
            gate = self.gate(torch.cat((ap, vp), -1)).sigmoid()
            pooled = gate * ap + (1 - gate) * vp
            output['gate'] = torch.cat((gate, 1 - gate), -1)
        else:
            pooled = torch.cat((ap, vp), -1)
        output.update(logits=self.classifier(pooled), embedding=pooled)
        return output
