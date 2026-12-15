"""Offline CPU tests for MARLIN v2 visual branch, DynamicQCalPoeNet Stage-2 OOF fusion, and B1 pipeline/XAI."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F
from transformers import WavLMConfig, WavLMModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from avemotion.dynamic_oof_fusion import (  # noqa: E402
    DynamicQCalPoeNet,
    QmfQualityOOFNet,
    StaticCalPoeNet,
    TmcEvidenceOOFNet,
    build_stage2_oof_model,
)
from avemotion.manifest import CLASSES, write_manifest  # noqa: E402
from avemotion.models import build_model  # noqa: E402
from avemotion.splits import make_splits  # noqa: E402
import crema_interpretability_batch as cib  # noqa: E402
import run_b1_marlin_pipeline as b1pipe  # noqa: E402
import xai_iemocap_and_robustness as xir  # noqa: E402

MARLIN_REV = "41551458719a9b8a0da70fe4deb163c12f3180ec"
WAVLM_REV = "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c"


class _TinyMarlinBlock(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * torch.tanh(self.proj(x))


class _TinyMarlinEncoder(nn.Module):
    """Minimal synthetic 3D spatiotemporal encoder mirroring ControlNet/marlin_vit_base_ytf API."""

    def __init__(self, embed_dim: int = 16, depth: int = 4, tubelet_size: int = 2, n_frames: int = 16) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.tube_conv = nn.Conv3d(3, embed_dim, kernel_size=(tubelet_size, 56, 56), stride=(tubelet_size, 56, 56))
        self.blocks = nn.ModuleList([_TinyMarlinBlock(embed_dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.n_frames = n_frames
        self.tubelet_size = tubelet_size

    def extract_features(self, clips: torch.Tensor, seq_mean_pool: bool = False) -> torch.Tensor:
        # clips: (B, 3, T, H, W)
        x = self.tube_conv(clips)  # (B, D, nt, nh, nw)
        bsz, dim, nt, nh, nw = x.shape
        tokens = x.permute(0, 2, 3, 4, 1).reshape(bsz, nt * nh * nw, dim)
        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.norm(tokens)
        return tokens.mean(dim=1) if seq_mean_pool else tokens


class _TinyMarlinWrapper(nn.Module):
    """Mimics Marlin.extract_features no_grad() guard when self.training == False."""

    def __init__(self, embed_dim: int = 16, depth: int = 4, n_frames: int = 16, tubelet_size: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="marlin",
            encoder_embed_dim=embed_dim,
            n_frames=n_frames,
            tubelet_size=tubelet_size,
        )
        self.encoder = _TinyMarlinEncoder(embed_dim=embed_dim, depth=depth, tubelet_size=tubelet_size, n_frames=n_frames)

    def extract_features(self, clips: torch.Tensor, keep_seq: bool = True) -> torch.Tensor:
        if self.training:
            return self.encoder.extract_features(clips, seq_mean_pool=not keep_seq)
        with torch.no_grad():
            return self.encoder.extract_features(clips, seq_mean_pool=not keep_seq)


def _marlin_cfg(unfreeze_last_n: int = 2, temporal_layers: int = 1) -> dict:
    return {
        "branch": "visual",
        "variant": "v2_marlin",
        "pretrained_name": "ControlNet/marlin_vit_base_ytf",
        "revision": MARLIN_REV,
        "freeze_backbone": unfreeze_last_n == 0,
        "unfreeze_last_n": unfreeze_last_n,
        "temporal_dim": 16,
        "temporal_layers": temporal_layers,
        "temporal_heads": 2,
        "dropout": 0.0,
        "classifier_hidden_dim": 16,
        "pixel_norm": "clip",
        "local_files_only": True,
    }


def _tiny_wavlm():
    return WavLMModel(
        WavLMConfig(
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=32,
            conv_dim=(8, 8),
            conv_stride=(10, 4),
            conv_kernel=(10, 3),
            num_conv_pos_embeddings=8,
            num_conv_pos_embedding_groups=2,
            feat_extract_norm="layer",
            do_stable_layer_norm=True,
            apply_spec_augment=False,
            num_buckets=16,
            max_bucket_distance=32,
        )
    )


def _visual_batch_224(bsz: int = 2, n_frames: int = 16) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(42)
    frames = torch.randn(bsz, n_frames, 3, 224, 224, generator=g) * 0.5
    mask = torch.ones(bsz, n_frames, dtype=torch.bool)
    mask[1, 10:] = False
    times = torch.linspace(0.0, 2.0, n_frames)[None].expand(bsz, -1).clone()
    return {"frames": frames, "frame_mask": mask, "frame_times_s": times}


@pytest.fixture(autouse=True)
def _cpu_setup() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(False)


def test_marlin_visual_branch_nan_invariance_gradients_and_backbone_embed() -> None:
    torch.manual_seed(7)
    backbone = _TinyMarlinWrapper(embed_dim=16, depth=4, n_frames=16, tubelet_size=2)
    model = build_model(_marlin_cfg(unfreeze_last_n=2, temporal_layers=1), 6, backbone=backbone).train()
    # Backbone must remain in eval() while encoder.blocks[-2:] and norm receive gradients!
    assert not model.backbone.training

    clean = _visual_batch_224(bsz=2, n_frames=16)
    nan_padded = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in clean.items()}
    nan_padded["frames"][1, 10:] = float("nan")

    out_clean = model(clean)
    out_nan = model(nan_padded)
    assert out_clean["logits"].shape == (2, 6)
    assert out_clean["penult"].shape == (2, 16)
    assert out_clean["backbone_embed"].shape == (2, 16)
    assert out_clean["sequence"].shape == (2, 8, 16)
    assert out_clean["mask"].shape == (2, 8)
    torch.testing.assert_close(out_clean["logits"], out_nan["logits"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_clean["backbone_embed"], out_nan["backbone_embed"], atol=1e-6, rtol=1e-6)

    loss = F.cross_entropy(out_nan["logits"], torch.tensor([1, 4]))
    loss.backward()

    # Check frozen vs unfrozen gradients despite wrapper eval()
    for p in model.backbone.encoder.blocks[:2].parameters():
        assert not p.requires_grad and p.grad is None
    for p in model.backbone.encoder.blocks[2:].parameters():
        assert p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all()
    assert model.backbone.encoder.norm.weight.grad is not None

    groups = model.optimizer_groups(5e-6, 1e-4, 1e-3, 1e-2)
    grouped_ids = [id(p) for g in groups for p in g["params"]]
    trainable_ids = [id(p) for p in model.parameters() if p.requires_grad]
    assert len(grouped_ids) == len(set(grouped_ids))
    assert set(grouped_ids) == set(trainable_ids)

    bad = _visual_batch_224(bsz=2, n_frames=16)
    bad["frame_mask"][0, :] = False
    with pytest.raises(ValueError, match="mask"):
        model(bad)


def test_stage2_oof_models_forward_losses_and_exact_missing_fallback() -> None:
    torch.manual_seed(11)
    bsz, da, dv, nc = 8, 24, 16, 6
    batch = {
        "logits_a": torch.randn(bsz, nc),
        "penult_a": torch.randn(bsz, da),
        "logits_v": torch.randn(bsz, nc),
        "penult_v": torch.randn(bsz, dv),
    }
    labels = torch.tensor([0, 1, 2, 3, 4, 5, 0, 2], dtype=torch.long)

    for arch in ("static_cal_poe", "tmc_oof", "qmf_oof", "dynamic_qcal_poe"):
        m = build_stage2_oof_model(arch, audio_dim=da, visual_dim=dv, num_classes=nc).train()
        out = m(batch)
        assert out["logits"].shape == (bsz, nc)
        assert torch.isfinite(out["logits"]).all()
        loss, stats = m.compute_loss(batch, labels)
        assert torch.isfinite(loss) and stats
        loss.backward()
        for p in m.parameters():
            if p.requires_grad:
                assert p.grad is None or torch.isfinite(p.grad).all()

    # Exact calibrated unimodal fallback verification on DynamicQCalPoeNet
    dyn: DynamicQCalPoeNet = build_stage2_oof_model("dynamic_qcal_poe", da, dv, nc).eval()  # type: ignore[assignment]
    with torch.no_grad():
        dyn.prior.raw_sa.fill_(0.4)
        dyn.prior.raw_sv.fill_(-0.3)
        dyn.prior.raw_log_ta.fill_(0.25)
        dyn.prior.raw_log_tv.fill_(0.50)
        dyn.prior.class_bias.copy_(torch.linspace(-0.2, 0.2, nc))
        _, _, ta0, tv0 = dyn.prior.effective_weights()

        only_a = dyn(batch, present_a=torch.ones(bsz), present_v=torch.zeros(bsz))
        expected_a = F.log_softmax(batch["logits_a"] / ta0, dim=-1) + dyn.prior.class_bias.unsqueeze(0)
        torch.testing.assert_close(only_a["logits"], expected_a, atol=1e-5, rtol=1e-5)

        only_v = dyn(batch, present_a=torch.zeros(bsz), present_v=torch.ones(bsz))
        expected_v = F.log_softmax(batch["logits_v"] / tv0, dim=-1) + dyn.prior.class_bias.unsqueeze(0)
        torch.testing.assert_close(only_v["logits"], expected_v, atol=1e-5, rtol=1e-5)

        assert isinstance(dyn, DynamicQCalPoeNet)
        groups = dyn.optimizer_groups(1.5e-2, 4e-4, 2e-2)
        g_ids = [id(p) for g in groups for p in g["params"]]
        assert len(g_ids) == len(set(g_ids))
        assert set(g_ids) == {id(p) for p in dyn.parameters() if p.requires_grad}


def test_dynamic_qcal_alignment_detects_mismatched_pairs() -> None:
    torch.manual_seed(23)
    bsz, da, dv, nc = 32, 16, 16, 4
    z = torch.randn(bsz, 16)
    pa = z + 0.05 * torch.randn(bsz, da)
    pv = z @ torch.randn(16, dv) + 0.05 * torch.randn(bsz, dv)
    y = torch.arange(bsz) % nc
    la = F.one_hot(y, nc).float() * 2.0 + 0.1 * torch.randn(bsz, nc)
    lv = F.one_hot(y, nc).float() * 1.5 + 0.1 * torch.randn(bsz, nc)
    batch = {"logits_a": la, "penult_a": pa, "logits_v": lv, "penult_v": pv}

    model = DynamicQCalPoeNet(audio_dim=da, visual_dim=dv, num_classes=nc, align_dim=16).train()
    opt = torch.optim.AdamW(model.optimizer_groups(cal_lr=1.5e-2, head_lr=2e-3))
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        loss, _ = model.compute_loss(batch, y, corrupt_prob=0.2)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        s_clean = model(batch)["s_av"].mean().item()
        perm = torch.roll(torch.arange(bsz), shifts=7)
        batch_bad = {"logits_a": la, "penult_a": pa, "logits_v": lv[perm], "penult_v": pv[perm]}
        s_mismatch = model(batch_bad)["s_av"].mean().item()
    assert s_clean > s_mismatch + 0.15


def test_end_to_end_b1_pipeline_and_marlin_xai_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Smoke-test MARLIN Stage-1 -> leak-free OOF cache -> Stage-2 B1 -> Test -> 5fold summary -> XAI/Robustness."""
    np_dir = tmp_path / "npz"
    np_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(101)
    records = []
    # Valid IEMOCAP 5-session cohort (10 speakers total -> 6 train speakers per fold -> supports 3 speaker-disjoint inner OOF folds)
    classes_4 = CLASSES["iemocap"]
    for sess_i in range(1, 6):
        sess = f"Session{sess_i}"
        for spk_g in ("F", "M"):
            spk = f"Ses0{sess_i}{spk_g}"
            for u_idx in range(4):
                y = u_idx
                sid = f"{spk}_u{u_idx}"
                t_grid = np.linspace(0, 1.5, 24000, dtype=np.float32)
                wav = (0.2 * np.sin(2 * np.pi * (220 + 60 * y) * t_grid) + 0.02 * rng.standard_normal(24000)).astype(np.float32)
                frames = np.clip(rng.integers(30, 220, size=(16, 224, 224, 3), dtype=np.uint8), 0, 255)
                fmask = np.ones(16, dtype=bool)
                ftimes = np.linspace(0.0, 1.5, 16, dtype=np.float32)
                npz_path = np_dir / f"{sid}.npz"
                np.savez(npz_path, audio=wav, frames=frames, frame_mask=fmask, frame_times_s=ftimes, sample_rate=np.int32(16000))
                records.append(
                    {
                        "sample_id": sid,
                        "dataset": "iemocap",
                        "speaker": spk,
                        "session": sess,
                        "group_id": sess,
                        "label": y,
                        "label_name": classes_4[y],
                        "prepared_path": str(npz_path),
                        "prepared_sha256": b1pipe.sha256(npz_path),
                        "duration_s": 1.5,
                        "num_frames": 16,
                    }
                )
    manifest_p = tmp_path / "manifest.jsonl"
    write_manifest(manifest_p, records)
    split_obj = make_splits(records, b1pipe.sha256(manifest_p), seed=2026)
    splits_p = tmp_path / "splits.json"
    splits_p.write_text(json.dumps(split_obj, indent=2), encoding="utf-8")

    # Monkeypatch _load_backbone cleanly for tiny WavLM & tiny MARLIN so zero network calls occur
    def _fake_load_backbone(branch: str, cfg: dict):
        if branch == "audio":
            return _tiny_wavlm()
        return _TinyMarlinWrapper(embed_dim=16, depth=3, n_frames=16, tubelet_size=2)

    monkeypatch.setattr("avemotion.models._load_backbone", _fake_load_backbone)

    # Save a synthetic converged Audio_Stage1 checkpoint matching WavLM tiny
    a_cfg = {
        "schema_version": 1,
        "experiment_name": "tiny_audio",
        "dataset": "iemocap",
        "seed": 2026,
        "model": {
            "branch": "audio",
            "variant": "a0",
            "pretrained_name": "microsoft/wavlm-large",
            "revision": WAVLM_REV,
            "freeze_backbone": True,
            "unfreeze_last_n": 0,
            "temporal_dim": 16,
            "temporal_layers": 1,
            "temporal_heads": 2,
            "pooling_queries": 2,
            "position_scale": 10.0,
            "dropout": 0.0,
            "classifier_hidden_dim": 16,
            "sample_rate": 16000,
            "local_files_only": True,
        },
        "training": {
            "batch_size": 4,
            "accumulation_steps": 1,
            "epochs": 2,
            "patience": 2,
            "num_workers": 0,
            "backbone_lr": 1e-5,
            "head_lr": 1e-3,
            "layer_mix_lr": 1e-3,
            "weight_decay": 1e-3,
            "warmup_fraction": 0.1,
            "label_smoothing": 0.0,
            "gradient_clip": 1.0,
            "precision": "fp32",
            "selection_metric": "uar",
        },
    }
    a_model = build_model(a_cfg["model"], 4)
    a_ckpt_path = tmp_path / "audio_stage1_best.pt"
    torch.save(
        {
            "state_dict": a_model.state_dict(),
            "epoch": 1,
            "metadata": {"config": a_cfg, "classes": classes_4, "fold": 0, "manifest_sha256": split_obj["manifest_sha256"], "split_sha256": b1pipe.sha256(splits_p)},
        },
        a_ckpt_path,
    )

    vis_out = tmp_path / "vis_stage1"
    b1pipe.cmd_train_marlin_visual(
        argparse_ns(
            dataset="iemocap", manifest=str(manifest_p), splits=str(splits_p), folds=[0], output_dir=str(vis_out),
            seed=2026, unfreeze_last_n=1, temporal_layers=1, temporal_dim=16, dropout=0.0,
            backbone_lr=1e-4, head_lr=1e-3, weight_decay=1e-3, epochs=2, patience=2,
            batch_size=4, accum_steps=1, num_workers=0, device="cpu", precision="fp32",
            flip_aug=True, allow_hub_download=False, eval_test=False, overwrite=True,
        )
    )
    assert (vis_out / "fold0" / "fit" / "best.pt").is_file()
    assert not (vis_out / "fold0" / "test" / "metrics.json").exists()

    cache_out = tmp_path / "b1_fusion" / "fold0"
    b1pipe.cmd_extract_stage1_oof_cache(
        argparse_ns(
            dataset="iemocap", manifest=str(manifest_p), splits=str(splits_p), fold=0,
            audio_ckpt=str(a_ckpt_path), visual_ckpt=str(vis_out / "fold0" / "fit" / "best.pt"),
            output=str(cache_out), inner_folds=3, inner_audio_epochs=2, inner_audio_patience=2,
            inner_audio_batch_size=4, inner_audio_accum=1, inner_audio_head_lr=None, inner_audio_backbone_lr=None,
            inner_visual_epochs=2, inner_visual_patience=2, inner_visual_batch_size=4, inner_visual_accum=1,
            eval_batch_size=4, num_workers=0, flip_aug=False, device="cpu", precision="fp32", seed=2026, overwrite=True,
        )
    )
    cache_pt = cache_out / "oof_stage1_cache.pt"
    assert cache_pt.is_file()
    cache_loaded = torch.load(cache_pt, map_location="cpu", weights_only=False)
    assert "test" not in cache_loaded
    assert len(cache_loaded["oof_train"]["sample_ids"]) == 24
    assert cache_loaded["audio_bb_dim"] == 16 and cache_loaded["visual_bb_dim"] == 16

    b1pipe.cmd_train_stage2_oof(
        argparse_ns(
            cache=str(cache_pt), output=str(cache_out),
            arches="static_cal_poe,tmc_oof,qmf_oof,dynamic_qcal_no_res,dynamic_qcal_poe",
            embed_source="backbone_embed", epochs=4, patience=4, batch_size=8,
            cal_lr=1.5e-2, head_lr=1e-3, weight_decay=1e-2, corrupt_prob=0.25,
            align_dim=8, hidden_dim=8, dropout=0.1, min_temp=0.90, max_temp=6.0,
            max_w_delta=1.2, max_t_delta=1.0, cm_max_delta=0.45,
            class_specific_weights=False, no_dynamic_temp=False, no_class_weights=False, device="cpu", seed=2026,
        )
    )
    assert (cache_out / "fit" / "best.pt").is_file()
    assert (cache_out / "val_stress_diagnostics.json").is_file()

    b1pipe.cmd_eval_test_once(
        argparse_ns(
            dataset="iemocap", manifest=str(manifest_p), splits=str(splits_p),
            cache=str(cache_pt), stage2_dir=str(cache_out), audio_ckpt=None, visual_ckpt=None,
            output=None, batch_size=4, num_workers=0, device="cpu", precision="fp32", overwrite=True,
        )
    )
    assert (cache_out / "test" / "metrics.json").is_file()
    assert (cache_out / "test" / "predictions.csv").is_file()

    b1pipe.cmd_summarize_b1_5fold(argparse_ns(root=str(tmp_path / "b1_fusion"), folds=[0], out_dir=None))
    assert (tmp_path / "b1_fusion" / "summary_b1_5fold" / "b1_five_fold_summary.json").is_file()

    # Verify updated XAI, Robustness, and Replay Export directly on v2_marlin + B1FusionAdapter!
    bundle = xir._load_dataset_and_models(
        "iemocap",
        torch.device("cpu"),
        iemo_manifest=manifest_p,
        iemo_splits=splits_p,
        iemo_b1_ckpt=cache_out / "fit" / "best.pt",
        iemo_audio_ckpt=a_ckpt_path,
        iemo_visual_ckpt=vis_out / "fold0" / "fit" / "best.pt",
    )
    xai_dir = tmp_path / "xai_b1"
    summ = cib.run_batch_interpretability(
        bundle["records"],
        bundle["audio_model"],
        bundle["visual_model"],
        bundle["fusion_model"],
        xai_dir,
        torch.device("cpu"),
        batch_size=4,
        dataset_name="IEMOCAP",
        visual_name="V002_MARLIN",
        learnable_name="DynamicQCalPoe",
        use_landmark_masks=False,
        ig_steps=2,
    )
    assert "uar_all" in summ["multimodal_3c"]["l"]
    assert "macro_f1_all" in summ["multimodal_3c"]["l"]

    rob = xir.run_robustness_audit(
        "IEMOCAP",
        bundle["records"],
        bundle["audio_model"],
        bundle["visual_model"],
        bundle["fusion_model"],
        tmp_path / "rob_b1",
        torch.device("cpu"),
        wa_bounds=(0.50, 0.85),
        classes=classes_4,
        audio_name="A001",
        visual_name="V002_MARLIN",
        linear_name="Stage1_Linear",
        learnable_name="DynamicQCalPoe",
        batch_size=4,
    )
    assert len(rob["conditions"]) == 15
    assert "audio_snr_5db" in rob["noise_conditions"]
    assert "visual_noise_035" in rob["noise_conditions"]

    replay = xir.export_replay_cases(
        "IEMOCAP",
        bundle["records"],
        bundle["audio_model"],
        bundle["visual_model"],
        bundle["fusion_model"],
        tmp_path / "replay.json",
        torch.device("cpu"),
        wa_bounds=(0.50, 0.85),
        classes=classes_4,
        model_names={"audio": "A001", "visual": "V002_MARLIN", "linear": "Stage1_Linear", "learnable": "DynamicQCalPoe"},
        max_cases=2,
    )
    assert len(replay["cases"]) > 0
    assert "qa" in replay["cases"][0]["poe_internals"]


def test_cmd_train_marlin_visual_cleans_incomplete_dir_and_handles_oom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vis_out = tmp_path / "vis_oom"
    stale_fit = vis_out / "fold0" / "fit"
    stale_fit.mkdir(parents=True)
    (stale_fit / "stale.txt").write_text("leftover crash", encoding="utf-8")

    manifest_p = tmp_path / "m.jsonl"
    splits_p = tmp_path / "s.json"
    manifest_p.write_text("", encoding="utf-8")
    splits_p.write_text("{}", encoding="utf-8")

    seen_bs: list[int] = []

    def _fake_run_training(cfg, _manifest, _splits, _fold, fit_dir: Path, device: str = "cpu"):
        assert not (fit_dir / "stale.txt").exists()
        assert not fit_dir.exists()
        fit_dir.mkdir(parents=True)
        seen_bs.append(int(cfg["training"]["batch_size"]))
        if len(seen_bs) == 1:
            (fit_dir / "partial.txt").write_text("oom partial", encoding="utf-8")
            raise torch.cuda.OutOfMemoryError("simulated OOM")
        (fit_dir / "best.pt").write_text("ok", encoding="utf-8")
        (fit_dir / "fit_summary.json").write_text("{}", encoding="utf-8")
        return {"best_epoch": 1, "best_validation_value": 0.77}

    monkeypatch.setattr(b1pipe, "run_training", _fake_run_training)
    b1pipe.cmd_train_marlin_visual(
        argparse_ns(
            dataset="crema",
            manifest=str(manifest_p),
            splits=str(splits_p),
            folds=[0],
            output_dir=str(vis_out),
            seed=2026,
            unfreeze_last_n=4,
            temporal_layers=1,
            temporal_dim=16,
            dropout=0.1,
            epochs=2,
            patience=1,
            batch_size=32,
            accum_steps=1,
            num_workers=0,
            backbone_lr=5e-6,
            head_lr=1e-4,
            weight_decay=1e-2,
            precision="fp32",
            flip_aug=False,
            device="cpu",
            allow_hub_download=False,
            eval_test=False,
            overwrite=False,
        )
    )
    assert seen_bs == [32, 16]
    assert not (stale_fit / "partial.txt").exists()
    assert (stale_fit / "best.pt").is_file()


def argparse_ns(**kwargs):
    from argparse import Namespace

    return Namespace(**kwargs)
