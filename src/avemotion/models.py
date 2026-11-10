"""Independent, mask-aware visual and audio research baselines.

V0: CLIP frame CLS -> masked temporal mean -> classifier.
V1: CLIP frame CLS -> projection + seconds-based position encoding ->
    temporal Transformer -> masked temporal mean -> classifier.
A0: softmax mixture of all WavLM hidden layers -> masked mean/std -> classifier.
A1: layer mixture -> projection + position -> temporal Transformer ->
    multi-query weighted mean/std -> projection -> classifier.

These are explicit new baselines, not a reproduction of an unavailable legacy
implementation. The default WavLM front end always remains frozen. Freezing a
module also disables its dropout; only explicitly unfrozen encoder layers train.
"""
from __future__ import annotations

from contextlib import nullcontext
import math
import re
from typing import Any

import torch
from torch import Tensor, nn
from transformers import CLIPVisionModel, WavLMModel


def _check_mask(mask: Tensor, shape: tuple[int, int], name: str) -> None:
    if mask.dtype != torch.bool or tuple(mask.shape) != shape:
        raise ValueError(f"{name} must be a bool tensor with shape {shape}")
    if not mask.any(dim=1).all():
        raise ValueError(f"{name} contains an example with no valid observations")


def masked_mean(sequence: Tensor, mask: Tensor) -> Tensor:
    """Padding never contributes, including nonzero/NaN padding values."""
    _check_mask(mask, tuple(sequence.shape[:2]), "mask")
    values = sequence.float().masked_fill(~mask.unsqueeze(-1), 0)
    return values.sum(1) / mask.sum(1, keepdim=True)


def masked_stats(sequence: Tensor, mask: Tensor, eps: float = 1e-5) -> Tensor:
    """Population mean/std, accumulated in FP32 even under autocast."""
    mean = masked_mean(sequence, mask)
    centered = (sequence.float() - mean[:, None]).masked_fill(~mask.unsqueeze(-1), 0)
    variance = centered.square().sum(1) / mask.sum(1, keepdim=True)
    return torch.cat((mean, variance.clamp_min(eps).sqrt()), dim=-1)


class SecondsPositionEncoding(nn.Module):
    """Fixed sinusoidal features of physical time, independent of batch padding.

    Inputs are seconds relative to the shared crop start (not normalized by
    utterance duration). scale=10 gives the fastest component 10 radians/sec.
    """

    def __init__(self, dim: int, scale: float = 10.0):
        super().__init__()
        if dim % 2:
            raise ValueError("temporal_dim must be even")
        self.register_buffer("frequencies", torch.exp(-math.log(10000.0) * torch.arange(0, dim, 2) / dim))
        self.scale = float(scale)

    def forward(self, times_s: Tensor) -> Tensor:
        phase = times_s.float().unsqueeze(-1) * self.scale * self.frequencies
        return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)


class TemporalEncoder(nn.Module):
    def __init__(self, input_dim: int, config: dict[str, Any]):
        super().__init__()
        dim = int(config.get("temporal_dim", 512))
        heads = int(config.get("temporal_heads", 8))
        layers = int(config.get("temporal_layers", 2))
        if heads < 1 or dim < 2 or dim % heads or layers < 1:
            raise ValueError("temporal_dim must be divisible by temporal_heads and temporal_layers >= 1")
        self.project = nn.Linear(input_dim, dim)
        self.position = SecondsPositionEncoding(dim, float(config.get("position_scale", 10.0)))
        self.norm = nn.LayerNorm(dim)
        layer = nn.TransformerEncoderLayer(dim, heads, dim_feedforward=dim * 4,
                                          dropout=float(config.get("dropout", 0.2)),
                                          batch_first=True, norm_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(dim),
                                                enable_nested_tensor=False)
        # TransformerEncoder clones its template with identical initial values.
        # Independently initialize matrix parameters for each temporal layer.
        for encoder_layer in self.transformer.layers:
            for parameter in encoder_layer.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
        self.output_dim = dim

    def forward(self, x: Tensor, mask: Tensor, times_s: Tensor) -> Tensor:
        _check_mask(mask, tuple(x.shape[:2]), "mask")
        if times_s.shape != mask.shape or not torch.isfinite(times_s[mask]).all():
            raise ValueError("times_s must match mask and have finite valid timestamps")
        safe_times = times_s.masked_fill(~mask, 0)
        x = x.masked_fill(~mask.unsqueeze(-1), 0)
        x = self.norm(self.project(x) + self.position(safe_times).to(x.dtype))
        x = self.transformer(x, src_key_padding_mask=~mask)
        return x.masked_fill(~mask.unsqueeze(-1), 0)


class AttentiveStatsPool(nn.Module):
    """K learned queries each weight time; concatenate K mean and std vectors."""

    def __init__(self, dim: int, queries: int = 4):
        super().__init__()
        if queries < 1:
            raise ValueError("pooling_queries must be positive")
        self.queries = nn.Parameter(torch.empty(queries, dim))
        nn.init.normal_(self.queries, std=dim ** -0.5)
        self.key = nn.Linear(dim, dim)
        self.dim = dim
        self.output_dim = 2 * queries * dim

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        _check_mask(mask, tuple(x.shape[:2]), "mask")
        x = x.masked_fill(~mask.unsqueeze(-1), 0)
        keys = torch.tanh(self.key(x))
        scores = torch.einsum("btd,kd->bkt", keys.float(), self.queries.float()) / math.sqrt(self.dim)
        weights = scores.masked_fill(~mask[:, None], float("-inf")).softmax(dim=-1)
        mean = torch.einsum("bkt,btd->bkd", weights, x.float())
        # Centered variance avoids cancellation for near-constant features.
        centered = x.float()[:, None] - mean[:, :, None]
        variance = (weights[..., None] * centered.square()).sum(dim=2)
        return torch.cat((mean, variance.clamp_min(1e-5).sqrt()), dim=-1).flatten(1)


def _classifier(input_dim: int, num_classes: int, dropout: float, hidden_dim: int = 512) -> nn.Module:
    if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 0:
        raise ValueError("classifier_hidden_dim must be a nonnegative integer")
    if hidden_dim == 0:
        return nn.Sequential(nn.LayerNorm(input_dim), nn.Dropout(dropout),
                             nn.Linear(input_dim, num_classes))
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim),
                         nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes))


class BranchModel(nn.Module):
    """Common freezing policy and complete, disjoint optimizer parameter groups."""

    def _configure_backbone(self, layers: nn.ModuleList, config: dict[str, Any], default_unfreeze: int = 0):
        frozen = bool(config.get("freeze_backbone", default_unfreeze == 0))
        count = int(config.get("unfreeze_last_n", 0 if frozen else default_unfreeze))
        if frozen and count:
            raise ValueError("freeze_backbone=true requires unfreeze_last_n=0")
        if not frozen and not 1 <= count <= len(layers):
            raise ValueError(f"Partial fine tuning requires 1 <= unfreeze_last_n <= {len(layers)}")
        self.backbone.requires_grad_(False)
        self._trainable_backbone_layers = list(layers[-count:]) if count else []
        for layer in self._trainable_backbone_layers:
            layer.requires_grad_(True)
        self.backbone_frozen = not bool(count)
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        if hasattr(self, "backbone"):
            self.backbone.eval()
            for layer in getattr(self, "_trainable_backbone_layers", []):
                layer.train(mode)
        return self

    def optimizer_groups(self, backbone_lr: float, head_lr: float,
                         layer_mix_lr: float, weight_decay: float) -> list[dict[str, Any]]:
        """Biases, normalization vectors and mixture logits receive no decay."""
        groups: dict[tuple[str, bool], dict[str, Any]] = {}
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            category = "backbone" if name.startswith("backbone.") else (
                "layer_mix" if name == "layer_mix_logits" else "head")
            decay = parameter.ndim > 1 and not name.endswith("bias") and category != "layer_mix"
            key = (category, decay)
            if key not in groups:
                lr = {"backbone": backbone_lr, "head": head_lr, "layer_mix": layer_mix_lr}[category]
                groups[key] = {"params": [], "lr": float(lr),
                               "weight_decay": float(weight_decay) if decay else 0.0,
                               "group_name": category + ("_decay" if decay else "_no_decay")}
            groups[key]["params"].append(parameter)
        return list(groups.values())


def _load_backbone(kind: str, config: dict[str, Any]):
    name = config.get("pretrained_name", "microsoft/wavlm-large" if kind == "audio" else "openai/clip-vit-base-patch16")
    revision = config.get("revision", "")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("Set revision to a verified 40-character Hugging Face commit SHA")
    cls = WavLMModel if kind == "audio" else CLIPVisionModel
    return cls.from_pretrained(name, revision=revision,
                               local_files_only=bool(config.get("local_files_only", False)))


class AudioBranch(BranchModel):
    def __init__(self, config: dict[str, Any], num_classes: int, backbone: WavLMModel | None = None):
        super().__init__()
        self.variant = config.get("variant", "a0")
        if self.variant not in {"a0", "a1"}:
            raise ValueError("Audio variant must be a0 or a1")
        self.backbone = backbone if backbone is not None else _load_backbone("audio", config)
        # Group-norm front ends depend on padded length; the strict batched
        # padding contract deliberately supports the WavLM-Large layer-norm one.
        if self.backbone.config.feat_extract_norm != "layer":
            raise ValueError("AudioBranch requires a layer-normalized WavLM front end (e.g. wavlm-large)")
        if getattr(self.backbone.config, "add_adapter", False):
            raise ValueError("WavLM adapters are not supported by this layer-mixture baseline")
        self.sample_rate = int(config.get("sample_rate", 16000))
        if self.sample_rate != 16000:
            raise ValueError("WavLM inputs must be resampled to 16000 Hz")
        hidden = int(self.backbone.config.hidden_size)
        self.layer_mix_logits = nn.Parameter(torch.zeros(int(self.backbone.config.num_hidden_layers) + 1))
        dropout = float(config.get("dropout", 0.2))
        if self.variant == "a1":
            self.temporal = TemporalEncoder(hidden, config)
            self.pool = AttentiveStatsPool(self.temporal.output_dim, int(config.get("pooling_queries", 4)))
            self.pooled_projection = nn.Sequential(nn.Linear(self.pool.output_dim, 512), nn.LayerNorm(512), nn.GELU())
            self.classifier = _classifier(512, num_classes, dropout, hidden_dim=256)
        else:
            self.classifier = _classifier(2 * hidden, num_classes, dropout)
        self._configure_backbone(self.backbone.encoder.layers, config,
                                 default_unfreeze=16 if self.variant == "a1" else 0)

    def _times(self, length: int, device: torch.device) -> Tensor:
        receptive_field, jump = 1, 1
        for kernel, stride in zip(self.backbone.config.conv_kernel, self.backbone.config.conv_stride):
            receptive_field += (kernel - 1) * jump
            jump *= stride
        return ((torch.arange(length, device=device).float() * jump + (receptive_field - 1) / 2) / self.sample_rate)

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        audio, mask = batch["audio"], batch["audio_mask"]
        if audio.ndim != 2:
            raise ValueError("audio must have shape B,L")
        _check_mask(mask, tuple(audio.shape), "audio_mask")
        lengths = mask.sum(dim=1)
        expected = torch.arange(audio.shape[1], device=audio.device)[None] < lengths[:, None]
        if not torch.equal(mask, expected):
            raise ValueError("audio_mask must describe contiguous audio followed by right padding")
        if not torch.isfinite(audio[mask]).all():
            raise ValueError("Valid audio contains nonfinite values")
        feature_lengths = self.backbone._get_feat_extract_output_lengths(lengths)
        if (feature_lengths < 1).any():
            raise ValueError("Audio is shorter than the WavLM convolution receptive field")
        audio = audio.masked_fill(~mask, 0)
        with torch.no_grad() if self.backbone_frozen else nullcontext():
            outputs = self.backbone(input_values=audio, attention_mask=mask.long(),
                                    output_hidden_states=True, return_dict=True)
        states = outputs.hidden_states
        if len(states) != self.layer_mix_logits.numel():
            raise RuntimeError("Backbone hidden-state count differs from the configured mixture")
        # Streaming sum avoids materializing B x layers x time x hidden twice.
        weights = self.layer_mix_logits.softmax(dim=0)
        sequence = sum(weight.to(state.dtype) * state for weight, state in zip(weights, states))
        feature_mask = torch.arange(sequence.shape[1], device=audio.device)[None] < feature_lengths[:, None]
        sequence = sequence.masked_fill(~feature_mask.unsqueeze(-1), 0)
        times = self._times(sequence.shape[1], audio.device)[None].expand(audio.shape[0], -1)
        if self.variant == "a1":
            sequence = self.temporal(sequence, feature_mask, times)
            pooled = self.pooled_projection(self.pool(sequence, feature_mask))
        else:
            pooled = masked_stats(sequence, feature_mask)
        return {"logits": self.classifier(pooled), "sequence": sequence, "mask": feature_mask}


class VisualBranch(BranchModel):
    def __init__(self, config: dict[str, Any], num_classes: int, backbone: CLIPVisionModel | None = None):
        super().__init__()
        self.variant = config.get("variant", "v0")
        if self.variant not in {"v0", "v1"}:
            raise ValueError("Visual variant must be v0 or v1")
        self.backbone = backbone if backbone is not None else _load_backbone("visual", config)
        hidden = int(self.backbone.config.hidden_size)
        if self.variant == "v1":
            self.temporal = TemporalEncoder(hidden, config)
            hidden = self.temporal.output_dim
        # Zero selects the predeclared low-capacity linear control. Omitting
        # this field retains the original MLP architecture and state_dict keys.
        self.classifier = _classifier(hidden, num_classes, float(config.get("dropout", 0.2)),
                                      hidden_dim=config.get("classifier_hidden_dim", 512))
        self._configure_backbone(self.backbone.vision_model.encoder.layers, config)

    def encode_frames(self, batch: dict[str, Tensor]) -> Tensor:
        frames, mask = batch["frames"], batch["frame_mask"]
        if frames.ndim != 5 or frames.shape[2] != 3:
            raise ValueError("frames must have shape B,T,3,H,W")
        _check_mask(mask, tuple(frames.shape[:2]), "frame_mask")
        valid_frames = frames[mask]
        if not torch.isfinite(valid_frames).all():
            raise ValueError("Valid frames contain nonfinite values")
        # Only encode real frames. Invalid/missing images cannot affect other
        # examples or silently count as a black neutral face.
        with torch.no_grad() if self.backbone_frozen else nullcontext():
            encoded = self.backbone(pixel_values=valid_frames, return_dict=True).pooler_output
        sequence = encoded.new_zeros(*mask.shape, encoded.shape[-1])
        sequence[mask] = encoded
        return sequence

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        mask = batch["frame_mask"]
        if "frame_features" in batch:
            if not self.backbone_frozen or any(p.requires_grad for p in self.backbone.parameters()):
                raise ValueError("Cached features require a completely frozen visual backbone")
            sequence = batch["frame_features"]
            if sequence.ndim != 3 or sequence.shape[-1] != self.backbone.config.hidden_size:
                raise ValueError("Cached frame feature dimensions differ from backbone")
            _check_mask(mask, tuple(sequence.shape[:2]), "frame_mask")
            if not torch.isfinite(sequence[mask]).all():
                raise ValueError("Nonfinite cached frame features")
            sequence = sequence.masked_fill(~mask.unsqueeze(-1), 0)
        else:
            sequence = self.encode_frames(batch)
        if self.variant == "v1":
            sequence = self.temporal(sequence, mask, batch["frame_times_s"])
        pooled = masked_mean(sequence, mask)
        return {"logits": self.classifier(pooled), "sequence": sequence, "mask": mask}


def build_model(config: dict[str, Any], num_classes: int, backbone: nn.Module | None = None) -> BranchModel:
    """Build from the *model* section of a config. Injection is for offline tests."""
    if num_classes < 2:
        raise ValueError("num_classes must be >= 2")
    branch = config.get("branch")
    if branch == "audio":
        return AudioBranch(config, num_classes, backbone)
    if branch == "visual":
        return VisualBranch(config, num_classes, backbone)
    raise ValueError("model.branch must be 'audio' or 'visual'")
