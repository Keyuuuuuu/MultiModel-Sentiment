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
from pathlib import Path
import re
import sys
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from transformers import AutoConfig, CLIPVisionModel, WavLMModel
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.utils import cached_file

from .datasets import CLIP_MEAN, CLIP_STD

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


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


def _extract_penult(classifier: nn.Module, pooled: Tensor) -> Tensor:
    """Return penultimate normalized representation before the final dropout + linear classifier."""
    if isinstance(classifier, nn.Sequential) and len(classifier) >= 5:
        return classifier[:3](pooled)
    return pooled


def _is_marlin_config(config: dict[str, Any]) -> bool:
    name = str(config.get("pretrained_name", "")).lower()
    return config.get("variant") == "v2_marlin" or config.get("backbone_type") == "marlin" or "marlin" in name


def _is_mae_dfer_config(config: dict[str, Any]) -> bool:
    name = str(config.get("pretrained_name", "")).lower()
    return config.get("variant") == "v3_mae_dfer" or config.get("backbone_type") == "mae_dfer" or "mae-dfer" in name or "mae_dfer" in name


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


def _load_marlin_backbone(name: str, revision: str, local_only: bool) -> nn.Module:
    """Instantiate custom MARLIN backbone outside transformers meta-init context."""
    cfg = AutoConfig.from_pretrained(name, revision=revision, trust_remote_code=True, local_files_only=local_only)
    auto_map = getattr(cfg, "auto_map", None) or {}
    class_ref = auto_map.get("AutoModel")
    if not class_ref:
        raise ValueError(f"Missing AutoModel entry in auto_map for MARLIN config {name!r}")
    marlin_cls = get_class_from_dynamic_module(
        class_ref,
        name,
        revision=revision,
        local_files_only=local_only,
    )
    model = marlin_cls(cfg)
    try:
        weights_path = cached_file(name, "model.safetensors", revision=revision, local_files_only=local_only)
        from safetensors.torch import load_file as safetensors_load_file

        state = safetensors_load_file(weights_path, device="cpu")
    except OSError:
        weights_path = cached_file(name, "pytorch_model.bin", revision=revision, local_files_only=local_only)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Incompatible MARLIN state_dict for {name!r}: "
            f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
        )
    return model


def _clip_encoder_layers(backbone: nn.Module):
    """Return CLIP vision encoder layers across transformers v4 (.vision_model) and v5."""
    core = getattr(backbone, "vision_model", backbone)
    return core.encoder.layers


def _load_mae_dfer_backbone(config: dict[str, Any]) -> nn.Module:
    """Instantiate MAE-DFER encoder (sunlicai/MAE-DFER) directly without timm create_model kwarg clashes."""
    mae_root = Path(str(config.get("mae_dfer_root", "/content/MAE-DFER")))
    ckpt_path = Path(str(config.get("checkpoint_path", "/content/pretrained/mae_dfer_voxceleb2.pth")))
    if not mae_root.is_dir():
        raise FileNotFoundError(f"MAE-DFER repo directory not found: {mae_root}")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"MAE-DFER checkpoint not found: {ckpt_path}")
    if str(mae_root) not in sys.path:
        sys.path.insert(0, str(mae_root))
    import modeling_finetune  # type: ignore[import-not-found]

    arch_name = str(config.get("mae_dfer_arch", "vit_base_dim512_no_depth_patch16_160"))
    factory = getattr(modeling_finetune, arch_name)
    model = factory(
        pretrained=False,
        num_classes=6,
        all_frames=int(config.get("mae_frames", 16)),
        tubelet_size=int(config.get("tubelet_size", 2)),
        depth=int(config.get("mae_depth", 16)),
        attn_type=str(config.get("attn_type", "local_global")),
        lg_region_size=tuple(config.get("lg_region_size", (2, 5, 10))),
        lg_classify_token_type=str(config.get("lg_classify_token_type", "region")),
        keep_temporal_dim=False,
    )
    raw_sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw_sd.get("model", raw_sd.get("state_dict", raw_sd))
    clean_sd = {
        (k[len("encoder.") :] if k.startswith("encoder.") else k): v
        for k, v in sd.items()
        if not k.startswith("decoder") and k != "mask_token"
    }
    clean_sd.pop("head.weight", None)
    clean_sd.pop("head.bias", None)
    missing, _ = model.load_state_dict(clean_sd, strict=False)
    bad_missing = [k for k in missing if not k.startswith(("head.", "fc_norm.", "norm."))]
    if bad_missing:
        raise RuntimeError(f"Unexpected missing MAE-DFER weights: {bad_missing[:8]}")
    if hasattr(model, "head"):
        model.head = nn.Identity()
    return model


def _load_backbone(kind: str, config: dict[str, Any]):
    if kind == "visual" and _is_mae_dfer_config(config):
        return _load_mae_dfer_backbone(config)
    name = config.get("pretrained_name", "microsoft/wavlm-large" if kind == "audio" else "openai/clip-vit-base-patch16")
    revision = config.get("revision", "")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("Set revision to a verified 40-character Hugging Face commit SHA")
    local_only = bool(config.get("local_files_only", False))
    if kind == "visual" and _is_marlin_config(config):
        return _load_marlin_backbone(name=name, revision=revision, local_only=local_only)
    cls = WavLMModel if kind == "audio" else CLIPVisionModel
    return cls.from_pretrained(name, revision=revision, local_files_only=local_only)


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
        backbone_embed = masked_mean(sequence, feature_mask)
        times = self._times(sequence.shape[1], audio.device)[None].expand(audio.shape[0], -1)
        if self.variant == "a1":
            sequence = self.temporal(sequence, feature_mask, times)
            pooled = self.pooled_projection(self.pool(sequence, feature_mask))
        else:
            pooled = masked_stats(sequence, feature_mask)
        return {
            "logits": self.classifier(pooled),
            "sequence": sequence,
            "mask": feature_mask,
            "penult": _extract_penult(self.classifier, pooled),
            "backbone_embed": backbone_embed,
        }


def _resolve_marlin_encoder(backbone: nn.Module) -> nn.Module:
    if hasattr(backbone, "marlin") and hasattr(backbone.marlin, "encoder"):
        return backbone.marlin.encoder
    if hasattr(backbone, "encoder"):
        return backbone.encoder
    return backbone


class VisualBranch(BranchModel):
    def __init__(self, config: dict[str, Any], num_classes: int, backbone: Any = None):
        super().__init__()
        self.variant = config.get("variant", "v0")
        if self.variant not in {"v0", "v1", "v2_marlin", "v3_mae_dfer"}:
            raise ValueError("Visual variant must be v0, v1, v2_marlin, or v3_mae_dfer")
        self.backbone = backbone if backbone is not None else _load_backbone("visual", config)
        self.clip_segments = max(1, int(config.get("clip_segments", 1)))

        if self.variant in {"v2_marlin", "v3_mae_dfer"}:
            cfg = getattr(self.backbone, "config", None)
            self.register_buffer("clip_mean", torch.tensor(CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("clip_std", torch.tensor(CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("imagenet_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("imagenet_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

            if self.variant == "v2_marlin":
                enc = _resolve_marlin_encoder(self.backbone)
                embed_dim = int(getattr(cfg, "encoder_embed_dim", getattr(cfg, "hidden_size", getattr(enc, "embed_dim", 768))))
                self.marlin_frames = int(config.get("marlin_frames", getattr(cfg, "n_frames", 16)))
                self.tubelet_size = int(config.get("tubelet_size", getattr(cfg, "tubelet_size", 2)))
                if self.marlin_frames % self.tubelet_size != 0:
                    raise ValueError("marlin_frames must be divisible by tubelet_size")
                self.marlin_tubelets = self.marlin_frames // self.tubelet_size
                self.clip_frames = self.marlin_frames
                self.clip_img_size = int(config.get("marlin_size", 224))
                self.tokens_per_clip = self.marlin_tubelets
                self.pixel_norm = str(config.get("pixel_norm", "clip"))
                layers_mod = enc.blocks
                norm_mod = getattr(enc, "norm", None)
                default_unfreeze = int(config.get("unfreeze_last_n", 0 if config.get("freeze_backbone", False) else 4))
            else:
                embed_dim = int(getattr(self.backbone, "embed_dim", getattr(cfg, "hidden_size", config.get("embed_dim", 512))))
                self.clip_frames = int(config.get("mae_frames", 16))
                self.tubelet_size = int(config.get("tubelet_size", 2))
                self.clip_img_size = int(config.get("mae_size", 160))
                lg_num = getattr(self.backbone, "lg_num_region_size", None)
                self.tokens_per_clip = int(lg_num[0]) if lg_num else 1
                self.pixel_norm = str(config.get("pixel_norm", "imagenet"))
                layers_mod = self.backbone.blocks
                norm_mod = getattr(self.backbone, "fc_norm", None) or getattr(self.backbone, "norm", None)
                default_unfreeze = int(config.get("unfreeze_last_n", 0 if config.get("freeze_backbone", False) else 4))

            t_layers = int(config.get("temporal_layers", 1))
            if t_layers > 0:
                self.temporal = TemporalEncoder(embed_dim, config)
                pooled_dim = 2 * self.temporal.output_dim
            else:
                self.temporal = None
                pooled_dim = 2 * embed_dim
            self.classifier = _classifier(
                pooled_dim,
                num_classes,
                float(config.get("dropout", 0.35)),
                hidden_dim=int(config.get("classifier_hidden_dim", 256)),
            )
            self._configure_backbone(layers_mod, config, default_unfreeze=default_unfreeze)
            if not self.backbone_frozen and norm_mod is not None and not isinstance(norm_mod, nn.Identity):
                norm_mod.requires_grad_(True)
                self._trainable_backbone_layers.append(norm_mod)
        else:
            hidden = int(self.backbone.config.hidden_size)
            if self.variant == "v1":
                self.temporal = TemporalEncoder(hidden, config)
                hidden = self.temporal.output_dim
            # Zero selects the predeclared low-capacity linear control. Omitting
            # this field retains the original MLP architecture and state_dict keys.
            self.classifier = _classifier(
                hidden,
                num_classes,
                float(config.get("dropout", 0.2)),
                hidden_dim=config.get("classifier_hidden_dim", 512),
            )
            self._configure_backbone(_clip_encoder_layers(self.backbone), config)

    def _prepare_spatiotemporal_clips(
        self,
        frames: Tensor,
        mask: Tensor,
        times_s: Tensor,
        clip_frames: int,
        clip_img_size: int,
        tokens_per_clip: int,
        norm_mode: str,
    ) -> tuple[Tensor, Tensor]:
        if frames.ndim != 5 or frames.shape[2] != 3:
            raise ValueError("frames must have shape B,T,3,H,W")
        _check_mask(mask, tuple(frames.shape[:2]), "frame_mask")
        if times_s.shape != mask.shape or not torch.isfinite(times_s[mask]).all():
            raise ValueError("times_s must match mask and have finite valid timestamps")
        bsz = frames.shape[0]
        segs = self.clip_segments
        clips: list[Tensor] = []
        seg_times: list[Tensor] = []
        for idx in range(bsz):
            valid_idx = torch.where(mask[idx])[0]
            valid_frames = frames[idx, valid_idx]
            if not torch.isfinite(valid_frames).all():
                raise ValueError("Valid frames contain nonfinite values")
            n_valid = len(valid_idx)
            edges = torch.linspace(0, n_valid, segs + 1).round().long().tolist()
            for s_idx in range(segs):
                lo = int(edges[s_idx])
                hi = int(edges[s_idx + 1])
                if segs == 1 and n_valid == clip_frames:
                    chosen = valid_idx
                elif hi - lo >= 2:
                    pos = torch.linspace(lo, hi - 1, clip_frames, device=frames.device).round().long()
                    chosen = valid_idx[pos]
                else:
                    # Fallback when a short clip has fewer frames than segments.
                    pos = torch.linspace(0, n_valid - 1, clip_frames, device=frames.device).round().long()
                    chosen = valid_idx[pos]
                sampled_frames = frames[idx, chosen]
                sampled_times = times_s[idx, chosen]
                if norm_mode == "imagenet":
                    sampled_01 = (
                        sampled_frames * self.clip_std.to(sampled_frames.dtype)
                        + self.clip_mean.to(sampled_frames.dtype)
                    ).clamp(0.0, 1.0)
                    if sampled_01.shape[-2:] != (clip_img_size, clip_img_size):
                        sampled_01 = F.interpolate(
                            sampled_01, size=(clip_img_size, clip_img_size), mode="bilinear", align_corners=False
                        )
                    sampled_norm = (
                        sampled_01 - self.imagenet_mean.to(sampled_frames.dtype)
                    ) / self.imagenet_std.to(sampled_frames.dtype)
                elif norm_mode == "clip":
                    sampled_norm = (
                        sampled_frames * self.clip_std.to(sampled_frames.dtype)
                        + self.clip_mean.to(sampled_frames.dtype)
                    ).clamp(0.0, 1.0)
                    if sampled_norm.shape[-2:] != (clip_img_size, clip_img_size):
                        sampled_norm = F.interpolate(
                            sampled_norm, size=(clip_img_size, clip_img_size), mode="bilinear", align_corners=False
                        )
                else:
                    sampled_norm = sampled_frames.clamp(0.0, 1.0)
                clips.append(sampled_norm.permute(1, 0, 2, 3))
                seg_times.append(sampled_times.view(tokens_per_clip, clip_frames // tokens_per_clip).mean(dim=1))
        return torch.stack(clips, dim=0), torch.stack(seg_times, dim=0).view(bsz, segs * tokens_per_clip)

    def _prepare_marlin_clips(self, frames: Tensor, mask: Tensor, times_s: Tensor) -> tuple[Tensor, Tensor]:
        return self._prepare_spatiotemporal_clips(
            frames, mask, times_s, self.marlin_frames, 224, self.marlin_tubelets, self.pixel_norm
        )

    def _encode_marlin_tubelets(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        bsz = batch["frames"].shape[0]
        clips, tube_times = self._prepare_spatiotemporal_clips(
            batch["frames"], batch["frame_mask"], batch["frame_times_s"],
            self.marlin_frames, self.clip_img_size, self.marlin_tubelets, self.pixel_norm,
        )
        enc = _resolve_marlin_encoder(self.backbone)
        with torch.no_grad() if self.backbone_frozen else nullcontext():
            # Call encoder.extract_features directly so unfreezing works even when self.backbone.eval() is kept.
            tokens = enc.extract_features(clips, seq_mean_pool=False)
        if tokens.ndim != 3 or tokens.shape[1] % self.marlin_tubelets != 0:
            raise RuntimeError(f"Unexpected MARLIN token shape {tuple(tokens.shape)} for {self.marlin_tubelets} tubelets")
        seg_seq = tokens.view(bsz * self.clip_segments, self.marlin_tubelets, -1, tokens.shape[-1]).mean(dim=2)
        seq = seg_seq.view(bsz, self.clip_segments * self.marlin_tubelets, -1)
        return seq, tube_times

    def _encode_mae_dfer_tubelets(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        bsz = batch["frames"].shape[0]
        ftimes = batch.get("frame_times_s")
        if ftimes is None:
            ftimes = torch.zeros((bsz, batch["frames"].shape[1]), device=batch["frames"].device, dtype=torch.float32)
        clips, tok_times = self._prepare_spatiotemporal_clips(
            batch["frames"], batch["frame_mask"], ftimes,
            self.clip_frames, self.clip_img_size, self.tokens_per_clip, self.pixel_norm,
        )
        bb = self.backbone
        with torch.no_grad() if self.backbone_frozen else nullcontext():
            if (
                hasattr(bb, "lg_num_region_size")
                and getattr(bb, "attn_type", "") == "local_global"
                and getattr(bb, "lg_classify_token_type", "") == "region"
            ):
                x = bb.patch_embed(clips)
                if getattr(bb, "pos_embed", None) is not None:
                    x = x + bb.pos_embed.expand(x.shape[0], -1, -1).type_as(x).to(x.device).detach()
                x = bb.pos_drop(x)
                nt, t = bb.lg_num_region_size[0], bb.lg_region_size[0]
                nh, h = bb.lg_num_region_size[1], bb.lg_region_size[1]
                nw, w = bb.lg_num_region_size[2], bb.lg_region_size[2]
                b_clips = x.size(0)
                c_dim = x.size(-1)
                x = x.view(b_clips, nt, t, nh, h, nw, w, c_dim).permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
                n_reg = nt * nh * nw
                s_tok = t * h * w
                x = x.view(b_clips, n_reg, s_tok, c_dim)
                reg = bb.lg_region_tokens.view(1, n_reg, 1, c_dim).expand(b_clips, -1, -1, -1)
                x = torch.cat((reg, x), dim=2).view(b_clips * n_reg, 1 + s_tok, c_dim)
                for blk in bb.blocks:
                    x = blk(x, b_clips)
                x = bb.norm(x.view(b_clips, n_reg, 1 + s_tok, c_dim)[:, :, 0])
                x = x.view(b_clips, nt, nh * nw, c_dim).mean(dim=2)
                if getattr(bb, "fc_norm", None) is not None:
                    x = bb.fc_norm(x)
                seq = x.view(bsz, self.clip_segments * nt, c_dim)
            else:
                feat = bb.forward_features(clips) if hasattr(bb, "forward_features") else bb(clips)
                if feat.ndim == 2:
                    feat = feat.unsqueeze(1)
                seq = feat.view(bsz, self.clip_segments * feat.shape[1], feat.shape[-1])
        return seq, tok_times

    def encode_frames(self, batch: dict[str, Tensor]) -> Tensor:
        if self.variant == "v2_marlin":
            seq, _ = self._encode_marlin_tubelets(batch)
            return seq
        if self.variant == "v3_mae_dfer":
            seq, _ = self._encode_mae_dfer_tubelets(batch)
            return seq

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
        if self.variant in {"v2_marlin", "v3_mae_dfer"}:
            if self.variant == "v2_marlin":
                sequence, tube_times = self._encode_marlin_tubelets(batch)
            else:
                sequence, tube_times = self._encode_mae_dfer_tubelets(batch)
            bsz, seq_len, _ = sequence.shape
            t_mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=sequence.device)
            backbone_embed = masked_mean(sequence, t_mask)
            if self.temporal is not None:
                sequence = self.temporal(sequence, t_mask, tube_times)
            pooled = masked_stats(sequence, t_mask)
            return {
                "logits": self.classifier(pooled),
                "sequence": sequence,
                "mask": t_mask,
                "penult": _extract_penult(self.classifier, pooled),
                "backbone_embed": backbone_embed,
            }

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
        backbone_embed = masked_mean(sequence, mask)
        if self.variant == "v1":
            sequence = self.temporal(sequence, mask, batch["frame_times_s"])
        pooled = masked_mean(sequence, mask)
        return {
            "logits": self.classifier(pooled),
            "sequence": sequence,
            "mask": mask,
            "penult": _extract_penult(self.classifier, pooled),
            "backbone_embed": backbone_embed,
        }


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
