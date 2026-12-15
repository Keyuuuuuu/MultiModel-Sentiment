"""CPU offline tests for JointCrossModalPoeNet, NeutralCalibratedPoeHead, PairedDataset, and Inner-OOF."""
from pathlib import Path
import json

import numpy as np
import pytest
import torch
from transformers import CLIPVisionConfig, CLIPVisionModel, WavLMConfig, WavLMModel

from avemotion.datasets import EmotionDataset
from avemotion.joint_and_oof_fusion import (
    FrameAudioCrossPoeNet,
    JointCrossModalPoeNet,
    LogitInteractionPoeNet,
    NeutralCalibratedPoeHead,
    PairedEmotionDataset,
    apply_visual_grad_modulation,
    collate_paired_batch,
    compute_ogm_visual_coef,
    make_inner_oof_folds,
)
from avemotion.manifest import CLASSES, write_manifest
from avemotion.models import build_model
from avemotion.splits import make_splits
from avemotion.train import sha256, write_json

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_checkpoint1_crema as ckpt1  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(False)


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


def _tiny_clip(image_size: int = 16, patch_size: int = 8):
    return CLIPVisionModel(
        CLIPVisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            image_size=image_size,
            patch_size=patch_size,
            attention_dropout=0.0,
        )
    )


def _audio_cfg(variant: str = "a0", unfreeze_last_n: int = 1):
    return {
        "branch": "audio",
        "variant": variant,
        "temporal_dim": 16,
        "temporal_heads": 2,
        "temporal_layers": 1,
        "dropout": 0.0,
        "freeze_backbone": unfreeze_last_n <= 0,
        "unfreeze_last_n": unfreeze_last_n,
        "sample_rate": 16000,
    }


def _visual_cfg(variant: str = "v1", unfreeze_last_n: int = 1):
    return {
        "branch": "visual",
        "variant": variant,
        "temporal_dim": 16,
        "temporal_heads": 2,
        "temporal_layers": 1,
        "position_scale": 10.0,
        "dropout": 0.0,
        "freeze_backbone": unfreeze_last_n <= 0,
        "unfreeze_last_n": unfreeze_last_n,
    }


def _synthetic_cohort(tmp_path: Path, n_groups: int = 5):
    records = []
    rng = np.random.default_rng(77)
    for g in range(n_groups):
        for label, cname in enumerate(CLASSES["crema"]):
            sid = f"g{g}_c{label}"
            npz_path = tmp_path / f"{sid}.npz"
            n_audio = 1600 + label * 120
            n_frames = 4
            wav = (rng.normal(0.0, 0.1, n_audio) + 0.05 * np.sin(np.arange(n_audio) * (label + 1) * 0.02)).astype(np.float32)
            frames = rng.integers(0, 256, (n_frames, 224, 224, 3), dtype=np.uint8)
            times = np.linspace(0.02, 0.08, n_frames, dtype=np.float32)
            np.savez_compressed(
                npz_path,
                audio=wav,
                sample_rate=np.int32(16000),
                frames=frames,
                frame_mask=np.ones(n_frames, dtype=bool),
                frame_times_s=times,
            )
            records.append(
                {
                    "sample_id": sid,
                    "dataset": "crema",
                    "label": label,
                    "label_name": cname,
                    "speaker": f"actor{g}",
                    "session": f"actor{g}",
                    "group_id": f"actor{g}",
                    "prepared_path": str(npz_path),
                    "prepared_sha256": sha256(npz_path),
                }
            )
    manifest = tmp_path / "manifest.jsonl"
    splits = tmp_path / "splits.json"
    write_manifest(manifest, records)
    write_json(splits, make_splits(records, sha256(manifest), seed=2026))
    return records, manifest, splits


def test_neutral_calibrated_poe_init_symmetry_and_learning():
    torch.manual_seed(11)
    head = NeutralCalibratedPoeHead(num_classes=4, use_sample_gate=True)
    summary = head.calibration_summary()
    assert summary["wa_share_mean"] == pytest.approx(0.5, abs=1e-7)
    assert summary["T_a"] == pytest.approx(1.0, abs=1e-7)
    assert summary["T_v"] == pytest.approx(1.0, abs=1e-7)
    assert summary["Tv_over_Ta"] == pytest.approx(1.0, abs=1e-7)
    assert summary["gate_weight_norm"] == pytest.approx(0.0, abs=1e-7)

    la = torch.randn(32, 4)
    lv = torch.randn(32, 4)
    expected_init = 0.5 * torch.log_softmax(la, dim=-1) + 0.5 * torch.log_softmax(lv, dim=-1)
    out = head(la, lv)
    torch.testing.assert_close(out["logits"], expected_init, atol=1e-6, rtol=1e-6)

    # Dropped visual modality must cleanly ignore corrupted visual logits.
    lv_corrupt = lv.clone()
    lv_corrupt[0] = torch.tensor([50.0, -50.0, -50.0, -50.0])
    present_a = torch.ones(32, dtype=torch.bool)
    present_v = torch.ones(32, dtype=torch.bool)
    present_v[0] = False
    drop_out = head(la, lv_corrupt, present_a=present_a, present_v=present_v)
    torch.testing.assert_close(drop_out["logits"][0], torch.log_softmax(la[0], dim=-1), atol=1e-6, rtol=1e-6)

    # Simulate realistic visual overconfidence bias: vision noisy/overconfident, audio informative.
    y = torch.arange(64) % 4
    audio_logits = torch.zeros(64, 4)
    audio_logits[torch.arange(64), y] = 2.5
    visual_logits = torch.zeros(64, 4)
    wrong_cls = (y + 1) % 4
    visual_logits[torch.arange(64), wrong_cls] = 4.0

    opt = torch.optim.AdamW(head.parameters(), lr=5e-2, weight_decay=0.0)
    for _ in range(25):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(head(audio_logits, visual_logits)["logits"], y)
        loss.backward()
        opt.step()

    learned = head.calibration_summary()
    assert learned["wa_share_mean"] > 0.60
    assert learned["T_v"] > 1.25
    wa_eff, wv_eff, _, _ = head.effective_weights()
    torch.testing.assert_close(wa_eff + wv_eff, torch.full_like(wa_eff, 2.0), atol=1e-6, rtol=1e-6)


def test_joint_model_freezing_groups_padding_invariance_and_moddrop():
    torch.manual_seed(29)
    model = JointCrossModalPoeNet(
        audio_cfg=_audio_cfg("a0", unfreeze_last_n=1),
        visual_cfg=_visual_cfg("v1", unfreeze_last_n=1),
        num_classes=4,
        fusion_dim=16,
        fusion_heads=2,
        fusion_layers=1,
        fusion_dropout=0.0,
        audio_backbone=_tiny_wavlm(),
        visual_backbone=_tiny_clip(16, 8),
    ).train()

    batch = {
        "audio": torch.randn(2, 160),
        "audio_mask": torch.arange(160)[None] < torch.tensor([160, 120])[:, None],
        "frames": torch.randn(2, 3, 3, 16, 16),
        "frame_mask": torch.tensor([[True, True, True], [True, True, False]]),
        "frame_times_s": torch.tensor([[0.02, 0.05, 0.08], [0.02, 0.06, 0.0]]),
        "labels": torch.tensor([0, 3]),
    }
    out = model(batch)
    assert out["logits"].shape == (2, 4)
    loss = torch.nn.functional.cross_entropy(out["logits"], batch["labels"])
    loss.backward()

    # Check frozen/unfrozen backbone states preserved under model.train().
    assert not model.audio_branch.backbone.training
    assert not model.audio_branch.backbone.encoder.layers[0].training
    assert model.audio_branch.backbone.encoder.layers[1].training
    from avemotion.models import _clip_encoder_layers

    vis_layers = _clip_encoder_layers(model.visual_branch.backbone)
    assert not model.visual_branch.backbone.training
    assert not vis_layers[0].training
    assert vis_layers[1].training

    # Verify parameter groups are disjoint, exhaustive, and isolate calibration weight_decay=0.
    groups = model.optimizer_groups(backbone_a_lr=2e-5, backbone_v_lr=5e-6, head_lr=2e-4, cal_lr=2e-2, weight_decay=1e-2)
    grouped_ids = [id(p) for g in groups for p in g["params"]]
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert len(grouped_ids) == len(set(grouped_ids))
    assert set(grouped_ids) == trainable_ids
    cal_groups = [g for g in groups if g["group_name"] == "calibration_no_decay"]
    assert len(cal_groups) == 1
    assert cal_groups[0]["lr"] == 2e-2
    assert cal_groups[0]["weight_decay"] == 0.0

    # Check OGM modulation scales only visual encoder gradients cleanly.
    coef_v, rho_v, rho_a = compute_ogm_visual_coef(
        torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        torch.tensor([[6.0, 0.0], [0.0, 6.0]]),
        torch.tensor([0, 1]),
        ogm_alpha=0.8,
        min_coef_v=0.2,
    )
    assert rho_v > rho_a and 0.2 <= coef_v < 1.0
    vis_p = model.visual_damping_parameters()
    pre_norm = vis_p[0].grad.norm().item()
    apply_visual_grad_modulation(vis_p, coef_v)
    assert vis_p[0].grad.norm().item() == pytest.approx(pre_norm * coef_v, rel=1e-5)

    # Check modality dropout handles entire row dropped with zero NaNs in forward/backward.
    model.zero_grad(set_to_none=True)
    drop_out = model(batch, present_a=torch.tensor([True, False]), present_v=torch.tensor([False, True]))
    assert torch.isfinite(drop_out["logits"]).all()
    drop_out["logits"].sum().backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()

    # Check strict padding invariance in eval mode even when masked positions hold NaN.
    model.eval()
    single = {
        "audio": batch["audio"][1:2, :120],
        "audio_mask": batch["audio_mask"][1:2, :120],
        "frames": batch["frames"][1:2, :2],
        "frame_mask": batch["frame_mask"][1:2, :2],
        "frame_times_s": batch["frame_times_s"][1:2, :2],
    }
    padded = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
    padded["audio"][1, 120:] = float("nan")
    padded["frames"][1, 2] = float("nan")
    padded["frame_times_s"][1, 2] = float("nan")
    with torch.no_grad():
        exp = model(single)["logits"][0]
        act = model(padded)["logits"][1]
    torch.testing.assert_close(act, exp, atol=2e-5, rtol=2e-5)

    # Check gradient checkpointing flag works cleanly with partially frozen backbones.
    ckpt1._enable_grad_ckpt_if_requested(model, True)
    model.train()
    model.zero_grad(set_to_none=True)
    gc_out = model(batch)
    gc_out["logits"].sum().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.audio_branch.backbone.encoder.layers[1].parameters())


def test_paired_dataset_eval_parity_and_train_augmentations(tmp_path):
    import cv2

    records, _, _ = _synthetic_cohort(tmp_path, n_groups=5)
    paired_eval = PairedEmotionDataset(records[:3], training=False)
    ds_a = EmotionDataset(records[:3], modality="audio", training=False)
    ds_v = EmotionDataset(records[:3], modality="visual", training=False)
    for i in range(3):
        p = paired_eval[i]
        a = ds_a[i]
        v = ds_v[i]
        assert p["sample_id"] == a["sample_id"] == v["sample_id"]
        torch.testing.assert_close(p["audio"], a["audio"], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(p["frames"], v["frames"], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(p["frame_times_s"], v["frame_times_s"])

    # Also verify JPEG-packed NPZ support (IEMOCAP format).
    jpg_npz = tmp_path / "jpg_packed.npz"
    ok, enc = cv2.imencode(".jpg", np.full((224, 224, 3), 120, dtype=np.uint8))
    assert ok
    blob = enc.tobytes()
    np.savez_compressed(
        jpg_npz,
        audio=np.linspace(-0.2, 0.2, 1600, dtype=np.float32),
        sample_rate=np.int32(16000),
        frames_jpg=np.frombuffer(blob + blob, dtype=np.uint8),
        jpg_lengths=np.asarray([len(blob), len(blob)], dtype=np.int32),
        frame_mask=np.ones(2, dtype=bool),
        frame_times_s=np.array([0.1, 0.5], dtype=np.float32),
    )
    jpg_rec = dict(records[0], sample_id="jpg_item", prepared_path=str(jpg_npz))
    jpg_ds = PairedEmotionDataset([jpg_rec], training=False)
    jpg_item = jpg_ds[0]
    assert jpg_item["frames"].shape == (2, 3, 224, 224)
    assert torch.isfinite(jpg_item["frames"]).all()

    paired_train = PairedEmotionDataset(records[:3], training=True)
    batch = collate_paired_batch([paired_train[i] for i in range(3)])
    assert torch.isfinite(batch["audio"]).all()
    assert torch.isfinite(batch["frames"]).all()
    assert (batch["frame_mask"].sum(dim=1) >= 2).all()


def test_make_inner_oof_folds_disjoint_and_complete():
    records = []
    for spk in range(8):
        for c in range(4):
            records.append(
                {
                    "sample_id": f"s{spk}_c{c}",
                    "dataset": "crema",
                    "label": c,
                    "label_name": CLASSES["crema"][c],
                    "speaker": f"spk_{spk}",
                    "session": f"spk_{spk}",
                    "group_id": f"spk_{spk}",
                }
            )
    folds = make_inner_oof_folds(records, num_inner_folds=4, seed=2026)
    assert len(folds) == 4
    seen_val = []
    by_id = {r["sample_id"]: r for r in records}
    for f in folds:
        tr_spk = {by_id[i]["speaker"] for i in f["train"]}
        va_spk = {by_id[i]["speaker"] for i in f["val"]}
        assert not (tr_spk & va_spk)
        assert not (set(f["train"]) & set(f["val"]))
        seen_val.extend(f["val"])
    assert sorted(seen_val) == sorted(by_id)

    with pytest.raises(ValueError, match="distinct"):
        make_inner_oof_folds([r for r in records if r["speaker"] == "spk_0"], num_inner_folds=4)


def test_fit_joint_and_eval_test_once_end_to_end_cpu(tmp_path):
    records, manifest, splits = _synthetic_cohort(tmp_path, n_groups=5)
    by_id = {r["sample_id"]: r for r in records}
    split_obj = json.loads(splits.read_text(encoding="utf-8"))
    # Delete test media during fit to prove fit_joint_fold never opens test files!
    test_ids = list(split_obj["folds"][0]["test"])
    test_backups = {sid: Path(by_id[sid]["prepared_path"]).read_bytes() for sid in test_ids}
    for sid in test_ids:
        Path(by_id[sid]["prepared_path"]).unlink()

    def tiny_joint_factory(cfg, num_classes):
        return JointCrossModalPoeNet(
            audio_cfg=cfg["audio_model"],
            visual_cfg=cfg["visual_model"],
            num_classes=num_classes,
            fusion_dim=16,
            fusion_heads=2,
            fusion_layers=1,
            fusion_dropout=0.0,
            audio_backbone=_tiny_wavlm(),
            visual_backbone=_tiny_clip(224, 112),
        )

    cfg = {
        "schema_version": 1,
        "seed": 2026,
        "audio_model": _audio_cfg("a0", unfreeze_last_n=1),
        "visual_model": _visual_cfg("v1", unfreeze_last_n=1),
        "fusion": {"dim": 16, "heads": 2, "layers": 1, "dropout": 0.0, "cm_max_delta": 2.0, "use_sample_gate": True},
        "training": {
            "batch_size": 4,
            "eval_batch_size": 4,
            "accumulation_steps": 2,
            "epochs": 2,
            "patience": 2,
            "num_workers": 0,
            "backbone_a_lr": 1e-4,
            "backbone_v_lr": 5e-5,
            "head_lr": 5e-4,
            "cal_lr": 5e-2,
            "layer_mix_lr": 1e-3,
            "weight_decay": 1e-3,
            "warmup_fraction": 0.1,
            "label_smoothing": 0.05,
            "gradient_clip": 1.0,
            "precision": "fp32",
            "lambda_a": 0.3,
            "lambda_v": 0.3,
            "mod_drop_prob": 0.2,
            "ogm_alpha": 0.8,
            "ogm_min_coef_v": 0.2,
            "log_every": 100,
        },
    }
    fit_dir = tmp_path / "joint_fit"
    res = ckpt1.fit_joint_fold(cfg, manifest, splits, 0, fit_dir, device="cpu", model_factory=tiny_joint_factory)
    assert res["test_evaluated"] is False
    for fname in ("best.pt", "epochs.jsonl", "epochs.csv", "learning_curves.png", "calibration_trajectory.png", "best_validation/predictions.csv"):
        assert (fit_dir / fname).is_file()
    assert res["best_calibration"]["wa_share_mean"] != 0.5 or res["best_calibration"]["T_v"] != 1.0

    # Restore test files and run strict once-only test evaluation.
    for sid, raw in test_backups.items():
        Path(by_id[sid]["prepared_path"]).write_bytes(raw)
    test_dir = tmp_path / "joint_test"
    t_res = ckpt1.eval_joint_test_once(fit_dir / "best.pt", manifest, splits, test_dir, device="cpu", model_factory=tiny_joint_factory)
    assert t_res["metrics"]["n"] == len(test_ids)
    assert (test_dir / "confusion_matrix.png").is_file()


def test_run_inner_oof_end_to_end_cpu(tmp_path):
    _, manifest, splits = _synthetic_cohort(tmp_path, n_groups=10)

    def tiny_branch_factory(bcfg, num_classes):
        bb = _tiny_wavlm() if bcfg["branch"] == "audio" else _tiny_clip(224, 112)
        bcfg_local = dict(bcfg, temporal_dim=16, temporal_heads=2, temporal_layers=1, dropout=0.0, unfreeze_last_n=1, freeze_backbone=False)
        return build_model(bcfg_local, num_classes, backbone=bb)

    oof_dir = tmp_path / "inner_oof"
    summary = ckpt1.run_inner_oof_fold(
        manifest_path=manifest,
        split_path=splits,
        fold=0,
        output_dir=oof_dir,
        device="cpu",
        num_inner_folds=4,
        audio_unfreeze=1,
        visual_unfreeze=1,
        epochs_inner=1,
        patience_inner=1,
        batch_size_inner=4,
        accum_inner=1,
        branch_factory=tiny_branch_factory,
    )
    assert summary["num_inner_folds"] == 4
    assert (oof_dir / "oof_summary.json").is_file()
    assert (oof_dir / "A1_oof_cal_poe" / "best_validation" / "metrics.json").is_file()
    assert (oof_dir / "A2_oof_cross_attn_poe" / "best_validation" / "metrics.json").is_file()

    # Verify Stage-2 ablation pipeline on cached OOF payload & LogitInteractionPoeNet.
    ab_dir = tmp_path / "stage2_ablation"
    ab = ckpt1.run_oof_stage2_ablation(oof_dir / "inner_4fold_oof_cache.pt", manifest, splits, 0, ab_dir, device="cpu")
    assert (ab_dir / "stage2_ablation_summary.json").is_file()
    assert "A3_logit_interaction" in ab

    # Verify LogitInteractionPoeNet zero-init matches NeutralCalibratedPoeHead and masks single-modality cleanly.
    net = LogitInteractionPoeNet(num_classes=4)
    la = torch.randn(3, 4)
    lv = torch.randn(3, 4)
    out_both = net({"logits_a": la, "logits_v": lv})
    torch.testing.assert_close(out_both["logits"], out_both["anchor_logits"], atol=1e-6, rtol=1e-6)
    out_a_only = net({"logits_a": la, "logits_v": lv}, present_v=torch.tensor([False, False, False]))
    torch.testing.assert_close(out_a_only["delta_cm"], torch.zeros(3, 4), atol=1e-6, rtol=1e-6)


def test_fit_joint_bilevel_cal_holdout_cpu(tmp_path):
    _, manifest, splits = _synthetic_cohort(tmp_path, n_groups=10)

    def tiny_joint_factory(cfg, num_classes):
        return JointCrossModalPoeNet(
            audio_cfg=cfg["audio_model"],
            visual_cfg=cfg["visual_model"],
            num_classes=num_classes,
            fusion_dim=16,
            fusion_heads=2,
            fusion_layers=1,
            audio_backbone=_tiny_wavlm(),
            visual_backbone=_tiny_clip(224, 112),
        )

    cfg = {
        "schema_version": 1,
        "seed": 2026,
        "audio_model": {"branch": "audio", "variant": "a0", "freeze_backbone": False, "unfreeze_last_n": 1, "dropout": 0.0, "sample_rate": 16000},
        "visual_model": {"branch": "visual", "variant": "v1", "freeze_backbone": False, "unfreeze_last_n": 1, "temporal_dim": 16, "temporal_layers": 1, "temporal_heads": 2, "dropout": 0.0},
        "fusion": {"dim": 16, "heads": 2, "layers": 1, "dropout": 0.1, "cm_max_delta": 0.6, "use_sample_gate": True, "class_specific_weights": True},
        "training": {
            "batch_size": 4, "eval_batch_size": 4, "accumulation_steps": 1, "epochs": 2, "patience": 2, "num_workers": 0,
            "backbone_a_lr": 1e-4, "backbone_v_lr": 1e-4, "head_lr": 3e-4, "cal_lr": 1e-2, "layer_mix_lr": 1e-3,
            "weight_decay": 1e-3, "warmup_fraction": 0.1, "label_smoothing": 0.05, "gradient_clip": 1.0,
            "precision": "fp32", "lambda_a": 0.3, "lambda_v": 0.3, "mod_drop_prob": 0.15, "ogm_alpha": 0.8,
            "ogm_min_coef_v": 0.2, "log_every": 100,
        },
    }
    fit_dir = tmp_path / "bilevel_fit"
    res = ckpt1.fit_joint_fold(
        cfg, manifest, splits, 0, fit_dir, device="cpu", model_factory=tiny_joint_factory, cal_holdout_folds=3, phase1_epochs=1
    )
    assert res["cal_holdout_folds"] == 3
    assert res["epochs_completed"] == 2
    assert res["cal_train_samples"] > 0 and res["fit_train_samples"] > 0
    ep_rows = [json.loads(line) for line in (fit_dir / "epochs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert ep_rows[0]["calibration"] == ep_rows[1]["calibration"]
    assert (fit_dir / "best.pt").is_file()

    # Delayed cal_start_epoch=2 must keep calibration neutral at epoch 1 and update at epoch 2.
    delay_dir = tmp_path / "bilevel_delay"
    ckpt1.fit_joint_fold(
        cfg,
        manifest,
        splits,
        0,
        delay_dir,
        device="cpu",
        model_factory=tiny_joint_factory,
        cal_holdout_folds=3,
        phase1_epochs=2,
        cal_start_epoch=2,
        cal_steps=8,
        cal_mod_drop=0.0,
        cal_gate_bias_reg=25.0,
        cal_gate_reg=0.5,
        cal_wsum_reg=1.0,
    )
    d_rows = [json.loads(line) for line in (delay_dir / "epochs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert d_rows[0]["calibration"]["T_v"] == pytest.approx(1.0, abs=1e-6)
    assert d_rows[0]["calibration"]["wa_share_mean"] == pytest.approx(0.5, abs=1e-6)
    assert d_rows[1]["calibration"] != d_rows[0]["calibration"]


def test_run_coadaptive_oof_end_to_end_cpu(tmp_path):
    _, manifest, splits = _synthetic_cohort(tmp_path, n_groups=10)

    def tiny_joint_factory(cfg, num_classes):
        return JointCrossModalPoeNet(
            audio_cfg=cfg["audio_model"],
            visual_cfg=cfg["visual_model"],
            num_classes=num_classes,
            fusion_dim=16,
            fusion_heads=2,
            fusion_layers=1,
            cm_max_delta=0.6,
            audio_backbone=_tiny_wavlm(),
            visual_backbone=_tiny_clip(224, 112),
        )

    cfg = {
        "schema_version": 1,
        "seed": 2026,
        "audio_model": {"branch": "audio", "variant": "a0", "freeze_backbone": False, "unfreeze_last_n": 1, "dropout": 0.0, "sample_rate": 16000},
        "visual_model": {"branch": "visual", "variant": "v1", "freeze_backbone": False, "unfreeze_last_n": 1, "temporal_dim": 16, "temporal_layers": 1, "temporal_heads": 2, "dropout": 0.0},
        "fusion": {"dim": 16, "heads": 2, "layers": 1, "dropout": 0.1, "cm_max_delta": 0.6, "use_sample_gate": True, "class_specific_weights": True},
        "training": {
            "batch_size": 4, "eval_batch_size": 4, "accumulation_steps": 1, "epochs": 1, "patience": 1, "num_workers": 0,
            "backbone_a_lr": 1e-4, "backbone_v_lr": 1e-4, "head_lr": 3e-4, "cal_lr": 1e-2, "layer_mix_lr": 1e-3,
            "weight_decay": 1e-3, "warmup_fraction": 0.1, "label_smoothing": 0.05, "gradient_clip": 1.0,
            "precision": "fp32", "lambda_a": 0.3, "lambda_v": 0.3, "mod_drop_prob": 0.15, "ogm_alpha": 0.8,
            "ogm_min_coef_v": 0.2, "log_every": 100,
        },
    }
    co_dir = tmp_path / "coadap_oof"
    res = ckpt1.run_coadaptive_oof_fold(
        cfg, manifest, splits, 0, co_dir, device="cpu", num_inner_folds=3, epochs_inner=1, patience_inner=1, model_factory=tiny_joint_factory
    )
    assert res["num_inner_folds"] == 3
    assert (co_dir / "coadaptive_oof_summary.json").is_file()
    assert (co_dir / "outer_fit" / "best.pt").is_file()
    ep_row = json.loads((co_dir / "outer_fit" / "epochs.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert ep_row["calibration"] == res["oof_calibrator_summary"]

    rc = ckpt1.recheck_oof_cache(
        co_dir / "coadap_3fold_oof_cache.pt",
        manifest,
        splits,
        0,
        co_dir / "recheck_summary.json",
        device="cpu",
    )
    assert (co_dir / "recheck_summary.json").is_file()
    assert "Clean_Cal_PoE" in rc["val_metrics"]
    assert max(abs(x) for x in rc["cal_summary"]["class_bias"]) < 0.05

    # Unimodal-NLL anchor must enforce Tv > Ta on overconfident noisy visual logits even alongside wsum_reg.
    rng = np.random.default_rng(123)
    y_syn = np.arange(180) % 4
    la_syn = np.zeros((180, 4), dtype=np.float32)
    lv_syn = np.zeros((180, 4), dtype=np.float32)
    for i, yi in enumerate(y_syn):
        la_syn[i, yi] = 2.0
        la_syn[i] += rng.normal(0.0, 0.7, size=4).astype(np.float32)
        wrong = (yi + 1) % 4
        lv_syn[i, yi if (i % 3 == 0) else wrong] = 4.5
        lv_syn[i] += rng.normal(0.0, 0.4, size=4).astype(np.float32)
    syn_items = [
        {"logits_a": torch.from_numpy(la_syn[i]), "logits_v": torch.from_numpy(lv_syn[i]), "label": int(y_syn[i])}
        for i in range(180)
    ]
    _, syn_cal, _, _ = ckpt1._fit_oof_calibrator_no_val_leak(syn_items, 4, torch.device("cpu"), epochs=40, batch_size=32, cal_lr=2e-2)
    assert syn_cal["Tv_over_Ta"] > 1.05
    assert syn_cal["wa_share_mean"] > 0.53
