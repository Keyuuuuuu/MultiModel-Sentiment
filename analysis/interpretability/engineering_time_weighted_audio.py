"""Trace-shaped deterministic analytic sandbox, never a trained SER model.

The fixed time weighting gives a normalized zero-mean ramp a nonzero score
delta. It exists solely to exercise registered attribution/control plumbing.
"""
from contextlib import nullcontext
from types import SimpleNamespace

import torch


class TupleIdentity(torch.nn.Module):
    def forward(self, value):
        return (value,)


class SyntheticTimeWeightedAudio(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Module()
        self.backbone.feature_projection = torch.nn.Module()
        self.backbone.feature_projection.projection = torch.nn.Linear(1, 1, bias=False)
        self.backbone.encoder = torch.nn.Module()
        self.backbone.encoder.layers = torch.nn.ModuleList([TupleIdentity()])
        self.backbone.config = SimpleNamespace(conv_kernel=[1], conv_stride=[1])
        self.classifier = torch.nn.Linear(1, 4)
        with torch.no_grad():
            self.backbone.feature_projection.projection.weight.fill_(.25)
            self.classifier.weight.copy_(torch.tensor([[1.], [2.], [3.], [4.]]))
            self.classifier.bias.copy_(torch.tensor([.1, .2, .3, .4]))
        self.variant, self.sample_rate, self.backbone_frozen = "a0", 16000, True
        self._calls = 0

    def _times(self, length, device):
        return torch.arange(length, device=device).float() / self.sample_rate

    def forward(self, batch):
        self._calls += 1
        with torch.no_grad() if self.backbone_frozen else nullcontext():
            sequence = self.backbone.feature_projection.projection(batch["audio"].unsqueeze(-1))
            sequence = self.backbone.encoder.layers[0](sequence)[0]
        mask = batch["audio_mask"]
        count = mask.sum(1, keepdim=True).to(torch.float32)
        positions = torch.arange(1, sequence.shape[1] + 1, device=sequence.device, dtype=torch.float32)[None]
        weights = positions / count
        pooled = (sequence * weights.unsqueeze(-1)).masked_fill(~mask.unsqueeze(-1), 0).sum(1) / count
        return dict(logits=self.classifier(pooled), sequence=sequence, mask=mask)


def analytic_factory(config, classes):
    if classes != 4:
        raise ValueError("The engineering sandbox has exactly four fixed outputs")
    return SyntheticTimeWeightedAudio()
