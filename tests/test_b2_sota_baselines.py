import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avemotion.b2_sota_baselines import (  # noqa: E402
    ABLATION_ARCHS,
    B2_ARCHS,
    OgmGeOOFNet,
    build_b2_oof_model,
    mcnemar_exact_test,
    paired_bootstrap_uar_ci,
    run_b2_oof_seed_benchmark,
)
from avemotion.dynamic_oof_fusion import compute_calibration_metrics  # noqa: E402


def _make_synthetic_cache(n_train: int = 72, n_val: int = 36, adim: int = 32, vdim: int = 24, num_classes: int = 4):
    gen = torch.Generator().manual_seed(123)
    def make_split(n: int):
        y = torch.arange(n) % num_classes
        la = torch.randn(n, num_classes, generator=gen) * 0.4
        lv = torch.randn(n, num_classes, generator=gen) * 0.4
        la[torch.arange(n), y] += 1.6
        lv[torch.arange(n), y] += 0.9
        pa = torch.randn(n, adim, generator=gen) * 0.5
        pv = torch.randn(n, vdim, generator=gen) * 0.5
        pa[:, :num_classes] += la * 0.4
        pv[:, :num_classes] += lv * 0.3
        return {
            "labels": y,
            "logits_a": la,
            "logits_v": lv,
            "penult_a": pa,
            "penult_v": pv,
            "backbone_a": torch.randn(n, adim * 2, generator=gen),
            "backbone_v": torch.randn(n, vdim * 2, generator=gen),
        }

    return {
        "dataset": "synthetic",
        "fold": 0,
        "classes": [f"c{i}" for i in range(num_classes)],
        "audio_penult_dim": adim,
        "visual_penult_dim": vdim,
        "oof_train": make_split(n_train),
        "val": make_split(n_val),
    }


def test_explicit_pooled_mult_uses_fitted_projection_with_or_without_cached_sequences():
    torch.manual_seed(3)
    batch = _make_synthetic_cache(n_train=8)["oof_train"]
    pooled = build_b2_oof_model("mult_b2_pooled", 32, 24, 4).eval()
    historical = build_b2_oof_model("mult_b2", 32, 24, 4).eval()
    historical.load_state_dict(pooled.state_dict(), strict=True)
    seq_audio = torch.randn(8, 8, 32)
    seq_visual = torch.randn(8, 8, 24)
    with torch.no_grad():
        reference = pooled(batch)["logits"]
        torch.testing.assert_close(reference, historical(batch)["logits"], rtol=0, atol=0)
        for extra in ({"seq_a": seq_audio}, {"seq_v": seq_visual},
                      {"seq_a": seq_audio, "seq_v": seq_visual}):
            with_sequences = dict(batch, **extra)
            torch.testing.assert_close(reference, pooled(with_sequences)["logits"], rtol=0, atol=0)
            assert not torch.equal(reference, historical(with_sequences)["logits"])
    pooled.train()
    pooled.compute_loss(dict(batch, seq_a=seq_audio, seq_v=seq_visual), batch["labels"])[0].backward()
    assert pooled.proj_a[-1].weight.grad.norm() > 0
    assert pooled.proj_v[-1].weight.grad.norm() > 0
    assert pooled.seq_proj_a[-1].weight.grad is None
    assert pooled.seq_proj_v[-1].weight.grad is None


def test_all_b2_archs_forward_loss_and_modality_drop_no_nans():
    cache = _make_synthetic_cache(n_train=16, n_val=8)
    batch = dict(cache["oof_train"])
    labels = batch.pop("labels")
    for arch in B2_ARCHS:
        model = build_b2_oof_model(arch, 32, 24, 4)
        loss, stats = model.compute_loss(batch, labels)
        assert torch.isfinite(loss) and isinstance(stats, dict)
        loss.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

        for da, dv in ((True, False), (False, True)):
            b = dict(batch)
            b["present_a"] = torch.full((16,), not da, dtype=torch.bool)
            b["present_v"] = torch.full((16,), not dv, dtype=torch.bool)
            out = model(b)
            assert torch.isfinite(out["logits"]).all(), f"NaN/Inf in {arch} drop=({da},{dv})"


def test_ogm_ge_modulate_scales_dominant_branch():
    torch.manual_seed(7)
    model = OgmGeOOFNet(16, 16, 4, ogm_alpha=0.8, min_coef=0.2, ge_noise_scale=0.0)
    batch = {
        "penult_a": torch.randn(8, 16),
        "penult_v": torch.randn(8, 16),
    }
    labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    # Force audio branch to be cleanly overconfident on ground-truth labels
    with torch.no_grad():
        model.audio_branch[-1].weight.zero_()
        model.visual_branch[-1].weight.zero_()
    loss, _ = model.compute_loss(batch, labels)
    loss.backward()
    model._last_batch_outputs = (
        torch.nn.functional.one_hot(labels, 4).float() * 4.0,
        torch.zeros(8, 4),
        labels,
    )
    ca, cv = model.modulate_gradients()
    assert ca < 0.6 and cv == 1.0


def test_statistical_tests_and_multiseed_benchmark():
    labels = [0, 1, 2, 3] * 10
    preds_new = list(labels)
    preds_base = list(labels)
    for idx in range(0, 20, 2):
        preds_base[idx] = (preds_base[idx] + 1) % 4
    boot = paired_bootstrap_uar_ci(labels, preds_new, preds_base, 4, n_boot=300, seed=0)
    assert boot["ci_low"] <= boot["delta_uar"] <= boot["ci_high"]
    assert boot["delta_uar"] > 0.1 and 0.0 <= boot["p_value"] <= 1.0

    mc = mcnemar_exact_test(labels, preds_new, preds_base)
    assert mc["n_new_only"] == 10 and mc["n_base_only"] == 0 and mc["p_value"] < 0.01

    cache = _make_synthetic_cache()
    summary = run_b2_oof_seed_benchmark(cache, seeds=(2026, 2027), epochs=3, batch_size=32, n_boot=100)
    assert set(summary["architectures"].keys()) == set(B2_ARCHS)
    assert "mult_b2_pooled" in summary["dynamic_vs_baselines_seed0"]
    assert "mult_b2" not in summary["architectures"]
    assert "ogm_ge_b2" in summary["dynamic_vs_baselines_seed0"]

    summary_bb = run_b2_oof_seed_benchmark(
        cache, seeds=(2026,), epochs=3, batch_size=32, n_boot=50, embed_source="backbone_embed"
    )
    assert set(summary_bb["architectures"].keys()) == set(B2_ARCHS)


@pytest.mark.parametrize("mult_flag,expected", [([], "mult_b2_pooled"), (["--mult-arch", "mult_b2"], "mult_b2")])
def test_cli_benchmarks_record_the_requested_mult_architecture(tmp_path, monkeypatch, mult_flag, expected):
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import meld_and_crosscorpus_pipeline as cross
    import run_b2_colab_pipeline as within

    cache = _make_synthetic_cache(n_train=12, n_val=64)
    folder = tmp_path / "fold0"
    folder.mkdir()
    path = folder / "oof_stage1_cache.pt"
    torch.save(cache, path)
    target = tmp_path / "target.pt"
    torch.save({"cross_eval": cache["val"]}, target)
    other = "mult_b2" if expected == "mult_b2_pooled" else "mult_b2_pooled"

    common = ["--epochs", "1", "--batch-size", "8", "--device", "cpu", *mult_flag]
    out = tmp_path / "within"
    monkeypatch.setattr(sys, "argv", ["driver", "sota-benchmark", "--cache-root", str(tmp_path),
        "--output-dir", str(out), "--folds", "0", "--seeds", "2026", "--n-boot", "3", *common])
    within.cmd_sota_benchmark(within.parse_args())
    keys = json.loads((out / "b2_sota_benchmark_summary.json").read_text())["multi_fold_summary"]
    assert expected in keys and other not in keys

    out = tmp_path / "cross"
    monkeypatch.setattr(sys, "argv", ["driver", "benchmark-3way-crosscorpus", "--crema-cache", str(path),
        "--iemocap-cache", str(path), "--cross-caches", f"CREMA-D_to_IEMOCAP={target}",
        "--output-dir", str(out), "--no-adapt", *common])
    cross.cmd_benchmark_3way_crosscorpus(cross.parse_args())
    result = json.loads((out / "three_way_crosscorpus_pure_zeroshot_summary.json").read_text())
    models = result["directions"]["CREMA-D_to_IEMOCAP"]["models"]
    assert expected in models and other not in models


def test_b2_marlin_32frame_segments_and_mae_dfer_stub():
    from avemotion.models import build_model

    class _FakeMarlinEncoder(torch.nn.Module):
        def __init__(self, embed_dim: int = 16):
            super().__init__()
            self.embed_dim = embed_dim
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(embed_dim, embed_dim) for _ in range(2)])
            self.norm = torch.nn.LayerNorm(embed_dim)
            self.proj = torch.nn.Conv3d(3, embed_dim, kernel_size=(2, 16, 16), stride=(2, 16, 16))

        def extract_features(self, clips: torch.Tensor, seq_mean_pool: bool = False) -> torch.Tensor:
            # clips: (B*S, 3, 16, 224, 224) -> 8 tubelets * 4 dummy spatial patches
            feat = self.proj(clips).mean(dim=(-2, -1)).transpose(1, 2)  # (B*S, 8, D)
            feat = self.norm(self.blocks[1](self.blocks[0](feat)))
            return feat if seq_mean_pool else feat.repeat(1, 4, 1)

    class _FakeMarlin(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = _FakeMarlinEncoder(16)

    cfg_m2 = {
        "branch": "visual",
        "variant": "v2_marlin",
        "pretrained_name": "ControlNet/marlin_vit_base_ytf",
        "revision": "0" * 40,
        "freeze_backbone": False,
        "unfreeze_last_n": 1,
        "temporal_layers": 1,
        "temporal_dim": 16,
        "temporal_heads": 4,
        "clip_segments": 2,
    }
    m_32 = build_model(cfg_m2, 4, _FakeMarlin()).train()
    batch_32 = {
        "frames": torch.randn(2, 32, 3, 224, 224),
        "frame_mask": torch.ones(2, 32, dtype=torch.bool),
        "frame_times_s": torch.linspace(0.0, 6.8, 32).unsqueeze(0).repeat(2, 1),
    }
    out_m = m_32(batch_32)
    assert out_m["logits"].shape == (2, 4)
    assert out_m["sequence"].shape == (2, 16, 16)
    out_m["logits"].sum().backward()
    assert not m_32.backbone.encoder.blocks[0].weight.grad is not None
    assert m_32.backbone.encoder.blocks[1].weight.grad is not None

    class _FakeMaeBlock(torch.nn.Module):
        def __init__(self, dim: int = 16):
            super().__init__()
            self.proj = torch.nn.Linear(dim, dim)

        def forward(self, x: torch.Tensor, bsz: int) -> torch.Tensor:
            return self.proj(x)

    class _FakePatchEmbed(torch.nn.Module):
        def __init__(self, dim: int = 16):
            super().__init__()
            self.conv = torch.nn.Conv3d(3, dim, kernel_size=(2, 16, 16), stride=(2, 16, 16))

        def forward(self, clips: torch.Tensor) -> torch.Tensor:
            # Expected nt*t*nh*h*nw*w = 4*2*2*5*1*10 = 800 tokens for 160x160!
            z = self.conv(clips).flatten(2).transpose(1, 2)
            return z

    class _FakeMaeDfer(torch.nn.Module):
        def __init__(self, dim: int = 16):
            super().__init__()
            self.embed_dim = dim
            self.attn_type = "local_global"
            self.lg_classify_token_type = "region"
            self.lg_num_region_size = (4, 2, 1)
            self.lg_region_size = (2, 5, 10)
            self.patch_embed = _FakePatchEmbed(dim)
            self.pos_embed = torch.nn.Parameter(torch.zeros(1, 800, dim))
            self.pos_drop = torch.nn.Identity()
            self.lg_region_tokens = torch.nn.Parameter(torch.randn(8, dim) * 0.02)
            self.blocks = torch.nn.ModuleList([_FakeMaeBlock(dim), _FakeMaeBlock(dim)])
            self.norm = torch.nn.Identity()
            self.fc_norm = torch.nn.LayerNorm(dim)

    cfg_mae = {
        "branch": "visual",
        "variant": "v3_mae_dfer",
        "backbone_type": "mae_dfer",
        "freeze_backbone": False,
        "unfreeze_last_n": 1,
        "temporal_layers": 1,
        "temporal_dim": 16,
        "temporal_heads": 4,
        "embed_dim": 16,
        "mae_frames": 16,
        "mae_size": 160,
        "clip_segments": 2,
        "pixel_norm": "imagenet",
    }
    mae = build_model(cfg_mae, 6, _FakeMaeDfer(16)).train()
    out_d = mae(batch_32)
    assert out_d["logits"].shape == (2, 6)
    assert out_d["sequence"].shape == (2, 8, 16)
    assert out_d["backbone_embed"].shape == (2, 16)
    out_d["logits"].sum().backward()
    assert mae.backbone.blocks[0].proj.weight.grad is None
    assert mae.backbone.blocks[1].proj.weight.grad is not None
    assert mae.backbone.fc_norm.weight.grad is not None


def test_tdqpoe_manifold_ood_dead_sensor_k8_temporal_and_calibration_aurc():
    torch.manual_seed(99)
    cache = _make_synthetic_cache(n_train=48, n_val=24, adim=32, vdim=24, num_classes=4)
    # Add K=8 temporal sequences to train and val
    cache["oof_train"]["seq_a"] = torch.randn(48, 8, 32)
    cache["oof_train"]["seq_v"] = torch.randn(48, 8, 24)
    cache["val"]["seq_a"] = torch.randn(24, 8, 32)
    cache["val"]["seq_v"] = torch.randn(24, 8, 24)

    tr_batch = dict(cache["oof_train"])
    tr_y = tr_batch.pop("labels")

    # 1. Fit manifold stats and test OOD collapse suppression + silent zero dead-sensor fallback
    tdq = build_b2_oof_model("dynamic_qcal_poe", 32, 24, 4).eval()
    tdq.fit_manifold_stats(tr_batch, tr_y)
    assert bool(tdq.manifold_ready.item())

    val_batch = {k: v.clone() for k, v in cache["val"].items() if k != "labels"}
    out_clean = tdq(val_batch)
    assert out_clean["logits"].shape == (24, 4)

    # Silent dead audio (missing_audio_zero without present_a=0 flag!) must trigger automatic dead-sensor fallback
    dead_a_batch = dict(val_batch)
    dead_a_batch["logits_a"] = torch.zeros_like(val_batch["logits_a"])
    dead_a_batch["penult_a"] = torch.zeros_like(val_batch["penult_a"])
    out_dead_a = tdq(dead_a_batch)
    out_explicit_v = tdq(val_batch, present_a=torch.zeros(24), present_v=torch.ones(24))
    torch.testing.assert_close(out_dead_a["logits"], out_explicit_v["logits"], atol=1e-5, rtol=1e-5)

    # 0dB SNR OOD attractor collapse on audio (6 sigma norm inflation + biased class 3 logit)
    ood_a_batch = dict(val_batch)
    ood_a_batch["penult_a"] = val_batch["penult_a"] * 7.5 + 15.0
    ood_a_batch["logits_a"] = torch.tensor([[-3.0, -3.0, -3.0, 5.0]]).expand(24, -1)
    out_ood_a = tdq(ood_a_batch)
    # Audio trust s_trust_a and effective weight wa must collapse while visual weight wv dominates
    assert float(out_ood_a["d_ood_a"].mean().item()) > 2.0
    assert float(out_ood_a["wa"].mean().item()) < 0.25
    assert float(out_ood_a["wv"].mean().item()) > 1.75

    # 2. All 8 orthogonal ablations build and run cleanly
    for abl_name in ABLATION_ARCHS:
        m_abl = build_b2_oof_model(abl_name, 32, 24, 4).train()
        m_abl.fit_manifold_stats(tr_batch, tr_y)
        loss_abl, _ = m_abl.compute_loss(tr_batch, tr_y, corrupt_prob=0.25)
        assert torch.isfinite(loss_abl)

    # 3. Calibration & Risk-Coverage AURC metrics sanity
    probs = torch.softmax(out_clean["logits"], dim=-1).detach().numpy()
    cal_m = compute_calibration_metrics(probs, cache["val"]["labels"].numpy())
    assert 0.0 <= cal_m["ece"] <= 1.0
    assert cal_m["nll"] > 0.0 and cal_m["brier"] >= 0.0
    assert 0.0 <= cal_m["aurc"] <= 1.0 and len(cal_m["risk_coverage_curve"]) == 8

