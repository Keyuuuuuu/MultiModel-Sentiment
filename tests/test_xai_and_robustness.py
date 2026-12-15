"""Offline unit and end-to-end tests for IEMOCAP XAI, AV robustness, cross-corpus eval, replay export, and runner safety."""
from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from avemotion.models import AttentiveStatsPool, TemporalEncoder, masked_mean  # noqa: E402
import crema_fusion_minimal as cfm  # noqa: E402
import crema_interpretability_batch as cib  # noqa: E402
import iemocap_minimal_pipeline as imp  # noqa: E402
import xai_iemocap_and_robustness as xir  # noqa: E402


class _StubWavLMBackbone(nn.Module):
    def __init__(self, width: int = 32, layers: int = 3):
        super().__init__()
        self.proj = nn.Linear(40, width)
        self.layers = layers

    def _get_feat_extract_output_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        return torch.clamp(lengths // 40, min=1)

    def forward(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None, output_hidden_states: bool = True, return_dict: bool = True):
        bsz, length = input_values.shape
        frames = max(1, length // 40)
        trimmed = input_values[:, : frames * 40].reshape(bsz, frames, 40)
        base = torch.tanh(self.proj(trimmed))
        hidden = tuple(base + 0.05 * i for i in range(self.layers))
        return SimpleNamespace(hidden_states=hidden)


class _StubAudioBranch(nn.Module):
    def __init__(self, num_classes: int, width: int = 32):
        super().__init__()
        self.variant = "a0"
        self.backbone = _StubWavLMBackbone(width=width, layers=3)
        self.layer_mix_logits = nn.Parameter(torch.zeros(3))
        self.classifier = nn.Sequential(
            nn.Linear(width * 2, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(512, num_classes),
        )


class _StubVisualBranch(nn.Module):
    def __init__(self, num_classes: int, width: int = 64, temporal_layers: int = 1, temporal_heads: int = 4):
        super().__init__()
        self.variant = "v1"
        self.frame_proj = nn.Linear(3, width)
        self.temporal = TemporalEncoder(
            width,
            {"temporal_dim": width, "temporal_layers": temporal_layers, "temporal_heads": temporal_heads, "dropout": 0.0},
        )
        self.classifier = nn.Sequential(
            nn.Linear(width, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(512, num_classes),
        )

    def encode_frames(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        frames = batch["frames"]
        mask = batch["frame_mask"]
        bsz, steps, _, _, _ = frames.shape
        width = self.frame_proj.out_features
        seq = frames.new_zeros((bsz, steps, width), dtype=self.frame_proj.weight.dtype)
        valid = frames[mask]
        if valid.numel():
            pooled_rgb = valid.mean(dim=(-2, -1))
            seq[mask] = torch.tanh(self.frame_proj(pooled_rgb)).to(seq.dtype)
        return seq

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        seq = self.encode_frames(batch)
        if self.variant == "v1":
            seq = self.temporal(seq, batch["frame_mask"], batch["frame_times_s"])
        pooled = masked_mean(seq, batch["frame_mask"])
        return {"logits": self.classifier(pooled)}


def _encode_frames_jpg_bytes(frames_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    chunks, lengths = [], []
    for fr in frames_u8:
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(fr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        assert ok
        raw = enc.tobytes()
        chunks.append(np.frombuffer(raw, dtype=np.uint8))
        lengths.append(len(raw))
    return np.concatenate(chunks), np.asarray(lengths, dtype=np.int64)


def _make_synthetic_records(tmp_path: Path, dataset: str, labels: list[int], jpeg_packed: bool) -> list[dict]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123 if dataset == "CREMA-D" else 456)
    recs = []
    class_names = xir.CREMA_CLASSES if dataset == "CREMA-D" else xir.IEMO_CLASSES
    for idx, y in enumerate(labels):
        sid = f"{dataset}_{idx:03d}"
        wav_len = 24000 if idx % 2 == 0 else 18432
        wav = (0.15 * np.sin(np.linspace(0, 20 * (y + 1), wav_len)) + 0.02 * rng.standard_normal(wav_len)).astype(np.float32)
        n_valid = 16 if idx % 3 != 1 else 10
        frames = np.zeros((16, 224, 224, 3), dtype=np.uint8)
        frames[:n_valid] = rng.integers(0, 255, size=(n_valid, 224, 224, 3), dtype=np.uint8)
        frames[:n_valid, 132:208, 64:160, 0] = min(255, 40 * (y + 1))
        fmask = np.zeros((16,), dtype=bool)
        fmask[:n_valid] = True
        ftimes = np.linspace(0.0, 2.5, 16, dtype=np.float32)

        npz_path = tmp_path / f"{sid}.npz"
        payload = {
            "audio": wav,
            "sample_rate": np.int64(16000),
            "frame_mask": fmask,
            "frame_times_s": ftimes,
        }
        if jpeg_packed:
            buf, jlen = _encode_frames_jpg_bytes(frames)
            payload["frames_jpg"] = buf
            payload["jpg_lengths"] = jlen
        else:
            payload["frames"] = frames
        np.savez(npz_path, **payload)
        recs.append({
            "sample_id": sid,
            "label": int(y),
            "label_name": class_names[y],
            "prepared_path": str(npz_path),
        })
    return recs


def test_visual_cached_seq_equivalence_under_valid_frame_shuffle_reverse_roll():
    torch.manual_seed(7)
    vis = _StubVisualBranch(num_classes=4).eval()
    bsz, steps = 3, 16
    frames = torch.randn(bsz, steps, 3, 32, 32)
    fmask = torch.zeros(bsz, steps, dtype=torch.bool)
    fmask[0, :16] = True
    fmask[1, :10] = True
    fmask[2, :6] = True
    ftimes = torch.linspace(0.0, 2.5, steps).unsqueeze(0).expand(bsz, -1).clone()

    seq_clean = vis.encode_frames({"frames": frames, "frame_mask": fmask, "frame_times_s": ftimes})

    for mode in ("frame_shuffle", "frame_reverse", "frame_roll_50pct"):
        rng1 = np.random.default_rng(999)
        rng2 = np.random.default_rng(999)
        # Reorder raw frames directly and run full encode_frames -> temporal -> classifier
        frames_perm = frames.clone()
        for i in range(bsz):
            valid_idx = torch.where(fmask[i])[0].tolist()
            nv = len(valid_idx)
            if mode == "frame_shuffle":
                perm = rng1.permutation(nv)
                if np.all(perm == np.arange(nv)):
                    perm = np.roll(perm, 1)
                src = [valid_idx[p] for p in perm]
            elif mode == "frame_reverse":
                src = list(reversed(valid_idx))
            else:
                sh = max(1, nv // 2)
                src = valid_idx[-sh:] + valid_idx[:-sh]
            frames_perm[i, valid_idx] = frames[i, src]

        full_out = vis({"frames": frames_perm, "frame_mask": fmask, "frame_times_s": ftimes})["logits"].detach()
        seq_perm = xir.permute_valid_visual_sequence(seq_clean, fmask, mode, rng2)
        cached_logits, _ = xir.forward_visual_temporal_head(vis, seq_perm, fmask, ftimes, torch.device("cpu"), batch_size=2)
        assert torch.allclose(full_out, cached_logits, atol=1e-5), f"Mismatch in {mode}"


def test_eval_calibrated_poe_parity_and_single_modality_fallback():
    torch.manual_seed(11)
    device = torch.device("cpu")
    for cls, num_classes, bounds in [
        (cfm.CalibratedPoePenultFusion, 6, (0.52, 0.80)),
        (imp.IemoLearnablePoeFusion, 4, (0.50, 0.85)),
    ]:
        model = cls().eval()
        # Give non-zero weights to delta_head last layer so delta residual is non-trivial
        with torch.no_grad():
            model.delta_head[-1].weight.normal_(0.0, 0.2)
            model.delta_head[-1].bias.normal_(0.0, 0.1)
            model.class_bias.normal_(0.0, 0.1)

        al = torch.randn(5, num_classes)
        vl = torch.randn(5, num_classes)
        ap = torch.randn(5, 512)
        vp = torch.randn(5, 512)

        ref = model({"audio_logits": al, "visual_logits": vl, "audio_penult": ap, "visual_penult": vp})["logits"]
        got = xir.eval_calibrated_poe(model, al, vl, ap, vp, device, wa_bounds=bounds, ka=1.0, kv=1.0)
        assert torch.allclose(ref, got["logits"], atol=1e-5)
        assert torch.allclose(got["probs"].sum(dim=-1), torch.ones(5), atol=1e-5)

        # Modality dropout fallback: when kv=0, output must be completely invariant to garbage visual inputs
        vl_garbage = torch.randn(5, num_classes) * 50.0
        vp_garbage = torch.randn(5, 512) * 50.0
        fb_v1 = xir.eval_calibrated_poe(model, al, vl, ap, vp, device, wa_bounds=bounds, ka=1.0, kv=0.0)
        fb_v2 = xir.eval_calibrated_poe(model, al, vl_garbage, ap, vp_garbage, device, wa_bounds=bounds, ka=1.0, kv=0.0)
        assert torch.allclose(fb_v1["logits"], fb_v2["logits"], atol=1e-6)
        assert torch.allclose(fb_v1["delta_logits"], torch.zeros_like(fb_v1["delta_logits"]), atol=1e-6)

        # When ka=0, output must be invariant to garbage audio inputs
        al_garbage = torch.randn(5, num_classes) * 50.0
        ap_garbage = torch.randn(5, 512) * 50.0
        fb_a1 = xir.eval_calibrated_poe(model, al, vl, ap, vp, device, wa_bounds=bounds, ka=0.0, kv=1.0)
        fb_a2 = xir.eval_calibrated_poe(model, al_garbage, vl, ap_garbage, vp, device, wa_bounds=bounds, ka=0.0, kv=1.0)
        assert torch.allclose(fb_a1["logits"], fb_a2["logits"], atol=1e-6)
        assert torch.allclose(fb_a1["delta_logits"], torch.zeros_like(fb_a1["delta_logits"]), atol=1e-6)


def test_end_to_end_iemocap_xai_robustness_cross_corpus_and_replay(tmp_path: Path):
    torch.manual_seed(2026)
    device = torch.device("cpu")

    crema_recs = _make_synthetic_records(tmp_path / "crema_npz", "CREMA-D", [0, 1, 2, 3, 4, 5], jpeg_packed=False)
    iemo_recs = _make_synthetic_records(tmp_path / "iemo_npz", "IEMOCAP", [0, 1, 2, 3, 0, 1], jpeg_packed=True)

    # Check raw & JPEG NPZ decode directly
    with np.load(crema_recs[0]["prepared_path"], allow_pickle=False) as d_c:
        assert cib._decode_npz_frames(d_c, "c0").shape == (16, 224, 224, 3)
    with np.load(iemo_recs[1]["prepared_path"], allow_pickle=False) as d_i:
        assert cib._decode_npz_frames(d_i, "i1").shape == (16, 224, 224, 3)

    ca, cv, cf = _StubAudioBranch(6).eval(), _StubVisualBranch(6).eval(), cfm.CalibratedPoePenultFusion().eval()
    ia, iv, inf = _StubAudioBranch(4).eval(), _StubVisualBranch(4).eval(), imp.IemoLearnablePoeFusion().eval()

    # 1. IEMOCAP batch interpretability on JPEG-in-NPZ
    xai_dir = tmp_path / "out_iemo_xai"
    xai_summary = cib.run_batch_interpretability(
        iemo_recs, ia, iv, inf, xai_dir, device, batch_size=3, seed=2026,
        dataset_name="IEMOCAP", audio_name="A001", visual_name="V001", linear_name="AV001", learnable_name="IEMO4-AV002",
    )
    assert xai_summary["n_samples"] == 6
    for fn in ("interpretability_summary.json", "interpretability_summary.md", "sample_level_effects.csv",
               "audio_control_flips.png", "visual_occlusion_effects.png", "multimodal_faithfulness.png"):
        assert (xai_dir / fn).is_file()

    # 2. Robustness audit on both CREMA (6-class) and IEMOCAP (4-class)
    for ds_label, recs, am, vm, fm, bounds, cls, names in [
        ("CREMA-D", crema_recs, ca, cv, cf, (0.52, 0.80), xir.CREMA_CLASSES, ("C010", "V004", "AV003", "av016")),
        ("IEMOCAP", iemo_recs, ia, iv, inf, (0.50, 0.85), xir.IEMO_CLASSES, ("A001", "V001", "AV001", "AV002")),
    ]:
        rob_dir = tmp_path / f"out_rob_{ds_label}"
        rob = xir.run_robustness_audit(
            ds_label, recs, am, vm, fm, rob_dir, device,
            wa_bounds=bounds, classes=cls,
            audio_name=names[0], visual_name=names[1], linear_name=names[2], learnable_name=names[3],
            batch_size=3, seed=2026,
        )
        assert len(rob["conditions"]) == 15
        assert rob["conditions"]["clean"]["learnable_poe"]["delta_uar_vs_clean_pp"] == 0.0
        for fn in ("robustness_summary.json", "robustness_summary.md", "robustness_comparison.png"):
            assert (rob_dir / fn).is_file()

    # 3. Zero-shot cross-corpus eval (need shared CREMA records containing 0,3,4,5 - all present above!)
    cc_dir = tmp_path / "out_cross"
    cc = xir.run_cross_corpus_zeroshot(crema_recs, iemo_recs, (ca, cv, cf), (ia, iv, inf), cc_dir, device, batch_size=3)
    assert cc["directions"]["CREMA_to_IEMOCAP"]["n_samples"] == 6
    assert cc["directions"]["IEMOCAP_to_CREMA"]["n_samples"] == 4
    for fn in ("cross_corpus_summary.json", "cross_corpus_summary.md", "cross_corpus_comparison.png"):
        assert (cc_dir / fn).is_file()

    # 4. Real replay bundle exporter
    replay_path = tmp_path / "real_replay_cases.json"
    rep = xir.export_replay_cases(
        "IEMOCAP", iemo_recs, ia, iv, inf, replay_path, device,
        wa_bounds=(0.50, 0.85), classes=xir.IEMO_CLASSES,
        model_names={"audio": "A001", "visual": "V001", "linear": "AV001", "learnable": "AV002"},
        max_cases=3, seed=2026,
    )
    assert replay_path.is_file()
    assert len(rep["cases"]) == 3
    c0 = rep["cases"][0]
    assert len(c0["audio"]["waveform_preview"]) > 0
    assert len(c0["visual"]["frames_b64_jpeg"]) > 0
    assert "av_mismatch_visual_conflict" in c0["interventions"]


def test_minimal_runner_tar_stream_safe_and_blocks_traversal(tmp_path: Path):
    runner = pytest.importorskip("minimal_autodl_runner")
    def _build_tar(members: dict[str, bytes]) -> bytes:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for name, data in members.items():
                info = tarfile.TarInfo(name=name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        return buf.getvalue()

    class _DummyChan:
        def recv_exit_status(self):
            return 0

    class _DummyStream:
        def __init__(self, data: bytes):
            self._data = data
            self.channel = _DummyChan()

        def read(self):
            return self._data

    class _DummyClient:
        def __init__(self, tar_bytes: bytes):
            self._tar_bytes = tar_bytes

        def exec_command(self, cmd: str, timeout: int = 180):
            return None, _DummyStream(self._tar_bytes), _DummyStream(b"")

    good_tar = _build_tar({"fold0/metrics.json": b'{"uar": 0.7}', "fit/run.log": b"epoch 1\n"})
    pulled = runner.sync_lightweight_results(_DummyClient(good_tar), "/remote/out", tmp_path / "good")
    assert pulled == 2
    assert json.loads((tmp_path / "good" / "fold0" / "metrics.json").read_text())["uar"] == 0.7

    evil_tar = _build_tar({"../../outside.txt": b"pwned"})
    with pytest.raises(RuntimeError, match="Unsafe archive member path"):
        runner.sync_lightweight_results(_DummyClient(evil_tar), "/remote/out", tmp_path / "evil")


def test_build_real_model_explorer_html_and_json_escape(tmp_path: Path):
    import re
    bme = pytest.importorskip("build_real_model_explorer")

    sample_replay = tmp_path / "crema_replay.json"
    sample_replay.write_text(json.dumps({
        "dataset": "CREMA-D",
        "split": "fold0_val",
        "classes": ["ang", "dis", "fea", "hap", "neu", "sad"],
        "models": {"audio": "C010", "visual": "V004", "linear": "AV003", "learnable": "av016"},
        "cases": [{
            "sample_id": "1001_DFA_ANG_XX</script><bad>",
            "selection_tag": "conflict_poe_rescue_vs_linear",
            "true_label": 0,
            "true_name": "ang",
            "audio": {
                "sample_rate": 16000,
                "duration_s": 2.0,
                "waveform_preview": [0.1, -0.2, 0.05],
                "rms_envelope_16": [0.1] * 16,
                "grad_saliency_16": [0.02] * 16,
                "top_chunk_s": [0.25, 0.5],
                "match_chunk_s": [1.0, 1.25],
            },
            "visual": {
                "num_valid_frames": 16,
                "frame_times_s": [i * 0.1 for i in range(16)],
                "picked_frame_indices": [0, 4, 8, 12],
                "frames_b64_jpeg": [""],
                "seq_activation_rms": [1.1] * 16,
            },
            "poe_internals": {
                "wa_per_class": [0.65] * 6,
                "tv": 1.4,
                "tau": 1.1,
                "anchor_probs": [0.7, 0.06, 0.06, 0.06, 0.06, 0.06],
                "delta_logits": [0.2, -0.04, -0.04, -0.04, -0.04, -0.04],
            },
            "interventions": {
                "clean": {
                    "audio_probs": [0.6, 0.1, 0.1, 0.1, 0.05, 0.05],
                    "visual_probs": [0.5, 0.1, 0.1, 0.1, 0.1, 0.1],
                    "linear_probs": [0.56, 0.1, 0.1, 0.1, 0.07, 0.07],
                    "poe_fixed_probs": [0.65, 0.07, 0.07, 0.07, 0.07, 0.07],
                    "learnable_probs": [0.8, 0.04, 0.04, 0.04, 0.04, 0.04],
                }
            },
        }],
    }), encoding="utf-8")

    payload = bme.assemble_explorer_payload({
        "crema_xai": bme.DEFAULT_INPUTS["crema_xai"],
        "iemo_xai": tmp_path / "missing_iemo_xai.json",
        "crema_rob": tmp_path / "missing_crema_rob.json",
        "iemo_rob": tmp_path / "missing_iemo_rob.json",
        "cross_corpus": tmp_path / "missing_cc.json",
        "crema_replay": sample_replay,
        "iemo_replay": tmp_path / "missing_iemo_replay.json",
    })
    out_html = bme.render_explorer_html(payload, tmp_path / "explorer.html")
    html_text = out_html.read_text(encoding="utf-8")
    assert "http://" not in html_text and "https://" not in html_text
    assert "</script><bad>" not in html_text and "<\\/script><bad>" in html_text
    m = re.search(r'<script id="explorer-data" type="application/json">(.*?)</script>', html_text, re.S)
    assert m is not None
    parsed = json.loads(m.group(1).replace("<\\/", "</"))
    assert parsed["replays"]["CREMA-D"]["cases"][0]["sample_id"].endswith("</script><bad>")
    assert parsed["xai"]["CREMA-D"]["n_samples"] == 1460


def test_landmark_equal_area_masks_t8_ig_noise_controls_and_unsupervised_collapse(tmp_path: Path):
    from avemotion.joint_and_oof_fusion import NeutralCalibratedPoeHead

    # 1. Verify IEMOCAP variant unfreeze parsing and exact landmark coordinate projection
    assert imp._parse_unfreeze_layers("a0_ft16") == 16
    assert imp._parse_unfreeze_layers("v1_ft2") == 2
    assert imp._parse_unfreeze_layers("a0_ft0") == 0
    assert imp._audio_config("a0_ft16")["model"]["unfreeze_last_n"] == 16
    assert imp._audio_config("a0_ft16")["training"]["batch_size"] == 8

    dummy_half = np.zeros((240, 320, 3), dtype=np.uint8)
    raw_lm = np.array([[100.0, 90.0], [140.0, 90.0], [120.0, 120.0], [105.0, 150.0], [135.0, 150.0]], dtype=np.float32)
    cropped, lm_224 = imp._crop_and_resize_face_with_landmarks(dummy_half, 120.0, 120.0, 120.0, raw_lm)
    assert cropped.shape == (224, 224, 3)
    assert lm_224.shape == (5, 2) and np.isfinite(lm_224).all()
    assert lm_224[2, 0] == pytest.approx(112.0, abs=2.0)

    # 2. Verify strictly equal-area (36x96 = 3456 px) dynamic landmark masks and periphery disjointness
    seq_frames = np.zeros((3, 224, 224, 3), dtype=np.uint8)
    seq_lm = np.stack([lm_224, lm_224 + 5.0, np.full((5, 2), np.nan, dtype=np.float32)], axis=0)
    masks, meta = cib.build_landmark_spatial_masks(seq_frames, frame_landmarks_224=seq_lm, patch_hw=(36, 96))
    assert meta["mask_area_px"] == 3456
    assert meta["eye_px"] == meta["mouth_px"] == meta["border_px"] == 3456
    assert meta["landmark_hit_rate"] == pytest.approx(2.0 / 3.0)
    assert not (masks["border"][0] & (masks["eye"][0] | masks["mouth"][0])).any()

    # 3. Verify run_batch_interpretability emits Noise(Match), Noise(Low), Grad*Input, t^8 IG, and equal-area stats
    recs = _make_synthetic_records(tmp_path / "xai_v3", "IEMOCAP", [0, 1, 2, 3], jpeg_packed=True)
    with np.load(recs[0]["prepared_path"], allow_pickle=False) as d0:
        pl = dict(d0)
    pl["face_landmarks_224"] = np.broadcast_to(lm_224[None], (16, 5, 2)).astype(np.float32)
    np.savez(recs[0]["prepared_path"], **pl)

    ia = _StubAudioBranch(4).eval()
    iv = _StubVisualBranch(4).eval()
    cal_head = NeutralCalibratedPoeHead(num_classes=4).eval()
    adapter = cib.JointCalibratorAdapter(cal_head).eval()
    out_xai = cib.run_batch_interpretability(
        recs, ia, iv, adapter, tmp_path / "out_xai_ig", torch.device("cpu"),
        batch_size=2, seed=2026, dataset_name="IEMOCAP", use_landmark_masks=True, ig_steps=4,
    )
    assert out_xai["audio_3a"]["ig_steps"] == 4
    assert "energy_matched_noise_match_dz" in out_xai["audio_3a"]
    assert "energy_matched_noise_low_dz" in out_xai["audio_3a"]
    assert "wilcoxon_noise_top_vs_match" in out_xai["audio_3a"]
    assert out_xai["visual_3b"]["mask_area_px"] == 3456

    # 4. Verify unsupervised visual-collapse entropy damping detects single-class visual shift and damps cleanly
    la4 = torch.tensor([[3.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.0], [0.0, 0.0, 0.0, 3.0]])
    lv4_collapsed = torch.tensor([[0.0, 0.0, 0.0, 6.0]] * 4)
    probs, tel = xir.apply_unsupervised_collapse_damping(la4, lv4_collapsed)
    assert tel["visual_kl_collapse"] > 1.0
    assert tel["tv_adapt"] > 5.0
    assert tel["effective_wa_share_mean"] > 0.90
    assert probs.argmax(dim=-1).tolist() == [0, 1, 2, 3]
    got_cal = xir.eval_calibrated_poe(adapter, la4, lv4_collapsed, torch.ones(4, 512), torch.zeros(4, 512), torch.device("cpu"), (0.0, 1.0), ka=1.0, kv=0.0)
    torch.testing.assert_close(got_cal["probs"], torch.softmax(la4, dim=-1), atol=1e-5, rtol=1e-5)


def test_minimal_runner_detached_reconnect_recovers_from_ssh_drop(tmp_path: Path, monkeypatch):
    """Simulate mid-run WinError 10054 TCP drop; detached poll must reconnect SSH cleanly without losing logs."""
    runner = pytest.importorskip("minimal_autodl_runner")
    polls = {"n": 0}

    class _Chan:
        def __init__(self, rc: int):
            self._rc = rc

        def recv_exit_status(self):
            return self._rc

    class _Stream:
        def __init__(self, data: bytes, rc: int = 0):
            self._data = data
            self.channel = _Chan(rc)

        def read(self):
            return self._data

    class _FakeSSH:
        def __init__(self, drop_after_poll: bool):
            self.drop = drop_after_poll

        def exec_command(self, cmd: str, timeout: int = 30):
            if "start_new_session=True" in cmd:
                return None, _Stream(b"99999\n", 0), _Stream(b"", 0)
            if cmd == "true":
                if self.drop and polls["n"] == 1:
                    raise ConnectionResetError("Simulated 10054 drop")
                return None, _Stream(b"", 0), _Stream(b"", 0)
            if "ps -p" in cmd:
                return None, _Stream(b"99999\n", 0), _Stream(b"", 0)
            polls["n"] += 1
            if polls["n"] == 1:
                return None, _Stream(json.dumps({"off": 10, "rc": "", "text": "epoch 1\n"}).encode(), 0), _Stream(b"", 0)
            return None, _Stream(json.dumps({"off": 25, "rc": "0", "text": "epoch 2 done\n"}).encode(), 0), _Stream(b"", 0)

        def close(self):
            pass

    monkeypatch.setattr(runner, "open_ssh", lambda _plat: _FakeSSH(drop_after_poll=False))
    log_out = tmp_path / "runner.log"
    rc, final_client = runner.run_remote_command(
        _FakeSSH(drop_after_poll=True),
        ["python", "train.py"],
        "/tmp",
        log_path=log_out,
        plat=object(),
        job_id="testjob",
        poll_s=0.01,
    )
    assert rc == 0
    assert final_client is not None
    assert "epoch 1\nepoch 2 done\n" in log_out.read_text(encoding="utf-8")


def test_ensure_autodl_host_key_restricts_domain_and_preserves_reject_policy(tmp_path: Path, monkeypatch):
    import subprocess
    runner = pytest.importorskip("minimal_autodl_runner")

    with pytest.raises(ValueError, match="non-AutoDL"):
        runner.ensure_autodl_host_key("evil.example.com", 44588, cache_path=tmp_path / "kh", user_known_hosts=tmp_path / "missing")

    import paramiko

    entry = "[connect.westb.seetacloud.com]:44588"
    key_b64 = "AAAAC3NzaC1lZDI1NTE5AAAAIBFakeMockKeyPayloadForUnitTestOnly"
    scan_line = f"{entry} ssh-ed25519 {key_b64}"

    called = {"n": 0}

    class _FakeKey:
        def get_name(self) -> str:
            return "ssh-ed25519"

        def get_base64(self) -> str:
            return key_b64

    class _FakeTransport:
        def __init__(self, sock):
            self.sock = sock

        def start_client(self, timeout: int = 10):
            called["n"] += 1

        def get_remote_server_key(self):
            return _FakeKey()

        def close(self):
            pass

    def _fake_create_connection(addr, timeout: int = 10):
        return object()

    def _fake_run(argv, capture_output=True, text=True, check=False):
        called["n"] += 1
        return subprocess.CompletedProcess(argv, 0, stdout=scan_line + "\n", stderr="")

    monkeypatch.setattr(runner.socket, "create_connection", _fake_create_connection)
    monkeypatch.setattr(paramiko, "Transport", _FakeTransport)
    monkeypatch.setattr(runner.subprocess, "run", _fake_run)
    cache_kh = tmp_path / "autodl_known_hosts"
    res_p = runner.ensure_autodl_host_key(
        "connect.westb.seetacloud.com", 44588, cache_path=cache_kh, user_known_hosts=tmp_path / "user_kh"
    )
    assert res_p == cache_kh
    assert called["n"] == 1
    assert scan_line in cache_kh.read_text(encoding="utf-8")

    # Second call must reuse cached key without calling ssh-keyscan again or overwriting.
    runner.ensure_autodl_host_key(
        "connect.westb.seetacloud.com", 44588, cache_path=cache_kh, user_known_hosts=tmp_path / "user_kh"
    )
    assert called["n"] == 1


class _StubAudioA1Branch(nn.Module):
    def __init__(self, num_classes: int, bb_dim: int = 64, temporal_dim: int = 32):
        super().__init__()
        self.variant = "a1"
        self.backbone = _StubWavLMBackbone(width=bb_dim, layers=3)
        self.layer_mix_logits = nn.Parameter(torch.zeros(3))
        self.temporal = TemporalEncoder(
            bb_dim,
            {"temporal_dim": temporal_dim, "temporal_layers": 1, "temporal_heads": 4, "dropout": 0.0, "pooling_dim": temporal_dim},
        )
        self.pool = AttentiveStatsPool(self.temporal.output_dim, 4)
        self.pooled_projection = nn.Sequential(nn.Linear(self.pool.output_dim, 64), nn.LayerNorm(64), nn.GELU())
        self.classifier = nn.Sequential(
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(64, num_classes),
        )

    def _times(self, length: int, device: torch.device) -> torch.Tensor:
        return torch.linspace(0.0, 1.0, steps=length, device=device)


def test_audio_a1_temporal_sequence_for_xai_and_ig(tmp_path: Path):
    torch.manual_seed(11)
    model = _StubAudioA1Branch(num_classes=4, bb_dim=64, temporal_dim=32).eval()
    wavs = [np.random.randn(2000).astype(np.float32), np.random.randn(1600).astype(np.float32)]

    logits_ng, penult_ng, grad_ng, bb_ng = cib._audio_forward_batch(
        model, wavs, torch.device("cpu"), "fp32", return_grad=False, return_backbone_embed=True
    )
    assert logits_ng.shape == (2, 4)
    assert penult_ng is not None and penult_ng.shape == (2, 64)
    assert bb_ng is not None and bb_ng.shape == (2, 64)
    assert grad_ng is None

    logits_g, penult_g, grad_g = cib._audio_forward_batch(
        model, wavs, torch.device("cpu"), "fp32", return_grad=True, return_backbone_embed=False
    )
    assert logits_g.shape == (2, 4)
    assert penult_g is None
    assert grad_g is not None and grad_g.shape == (2, 2000)

    sal = cib._compute_audio_saliency_maps(model, wavs, torch.device("cpu"), ig_steps=2)
    assert sal["grad_abs"].shape == (2, 2000)
    assert sal["ig_t8_abs"].shape == (2, 2000)


def test_crosscorpus_refuses_silent_indomain_fallback_when_direction_missing(tmp_path: Path):
    import argparse
    import meld_and_crosscorpus_pipeline as mcp

    def _make_cache(n: int = 8) -> dict:
        sp = {
            "labels": torch.arange(n) % 4,
            "logits_a": torch.randn(n, 4),
            "logits_v": torch.randn(n, 4),
            "penult_a": torch.randn(n, 8),
            "penult_v": torch.randn(n, 8),
            "backbone_a": torch.randn(n, 8),
            "backbone_v": torch.randn(n, 8),
        }
        return {"oof_train": sp, "val": sp, "classes": ["ang", "hap", "neu", "sad"]}

    c_p = tmp_path / "crema.pt"
    i_p = tmp_path / "iemo.pt"
    torch.save(_make_cache(), c_p)
    torch.save(_make_cache(), i_p)
    out_dir = tmp_path / "out_cc"
    args = argparse.Namespace(
        crema_cache=str(c_p),
        iemocap_cache=str(i_p),
        meld_cache="",
        cross_caches=[],
        output_dir=str(out_dir),
        embed_source="backbone_embed",
        epochs=1,
        patience=1,
        batch_size=8,
        corrupt_prob=0.0,
        seed=2026,
        no_adapt=True,
        device="cpu",
    )
    mcp.cmd_benchmark_3way_crosscorpus(args)
    res = json.loads((out_dir / "three_way_crosscorpus_pure_zeroshot_summary.json").read_text(encoding="utf-8"))
    assert res["directions"] == {}



