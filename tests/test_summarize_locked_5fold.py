"""Tests for 5-fold locked summary/McNemar aggregator and IEMOCAP a1_ft16 config."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from avemotion.metrics import classification_metrics  # noqa: E402
from avemotion.train import validate_config  # noqa: E402
import iemocap_minimal_pipeline as imp  # noqa: E402
import summarize_locked_5fold as sl5  # noqa: E402


def _write_csv(path: Path, sids: list[str], y: np.ndarray, probs: np.ndarray, classes: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    preds = probs.argmax(axis=1)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "label", "prediction", *[f"p_{c}" for c in classes]])
        for sid, yi, pi, pr in zip(sids, y.tolist(), preds.tolist(), probs.tolist()):
            w.writerow([sid, classes[yi], classes[pi], *[f"{x:.8f}" for x in pr]])


def test_iemocap_a1_ft16_config_validates_with_temporal_and_mq_pool() -> None:
    cfg = imp._audio_config("a1_ft16")
    validate_config(cfg)
    assert cfg["model"]["variant"] == "a1"
    assert cfg["model"]["unfreeze_last_n"] == 16
    assert cfg["model"]["freeze_backbone"] is False
    assert cfg["model"]["pooling_queries"] == 4
    cfg_a0 = imp._audio_config("a0_ft16")
    assert cfg_a0["model"]["variant"] == "a0"


def test_summarize_five_fold_pooled_oof_and_exact_mcnemar(tmp_path: Path) -> None:
    classes = ["c0", "c1", "c2", "c3"]
    joint_root = tmp_path / "joint"
    a_root = tmp_path / "audio"
    v_root = tmp_path / "visual"

    rng = np.random.default_rng(7)
    for f in range(5):
        n = 40
        sids = [f"s{f}_{i}" for i in range(n)]
        y = np.array([i % 4 for i in range(n)], dtype=np.int64)

        # Stage-1 audio (70% correct) & overconfident noisy visual (50% correct)
        pa = np.full((n, 4), 0.05, dtype=np.float64)
        pv = np.full((n, 4), 0.01, dtype=np.float64)
        pj = np.full((n, 4), 0.03, dtype=np.float64)
        for i in range(n):
            yi = int(y[i])
            pa[i, yi if i % 10 < 7 else (yi + 1) % 4] = 0.85
            pv[i, yi if i % 2 == 0 else (yi + 2) % 4] = 0.97
            pj[i, yi if i % 10 < 9 else (yi + 1) % 4] = 0.91
        pa /= pa.sum(axis=1, keepdims=True)
        pv /= pv.sum(axis=1, keepdims=True)
        pj /= pj.sum(axis=1, keepdims=True)

        _write_csv(a_root / f"fold{f}" / "test" / "predictions.csv", sids, y, pa, classes)
        _write_csv(v_root / f"fold{f}" / "test" / "predictions.csv", sids, y, pv, classes)
        _write_csv(joint_root / f"fold{f}" / "test" / "predictions.csv", sids, y, pj, classes)

        j_met = classification_metrics(y, pj.argmax(axis=1), 4)
        j_met_copy = dict(j_met)
        j_met["components"] = {
            "Joint_Full": j_met_copy,
            "Joint_Cal_Anchor": j_met_copy,
            "Joint_Audio_Aux": classification_metrics(y, pa.argmax(axis=1), 4),
            "Joint_Visual_Aux": classification_metrics(y, pv.argmax(axis=1), 4),
        }
        (joint_root / f"fold{f}" / "test" / "metrics.json").write_text(
            json.dumps({"fold": f, "classes": classes, "metrics": j_met}), encoding="utf-8"
        )
        fit_dir = joint_root / f"fold{f}" / "fit"
        fit_dir.mkdir(parents=True, exist_ok=True)
        (fit_dir / "fit_summary.json").write_text(
            json.dumps(
                {
                    "fold": f,
                    "best_epoch": 9,
                    "best_validation_uar": 0.88 + 0.01 * float(rng.random()),
                    "best_calibration": {"T_a": 0.85, "T_v": 1.15, "Tv_over_Ta": 1.35, "wa_share_mean": 0.56},
                }
            ),
            encoding="utf-8",
        )

    res = sl5.summarize_five_fold(
        joint_root=joint_root,
        audio_pattern=str(a_root / "fold{fold}" / "test" / "predictions.csv"),
        visual_pattern=str(v_root / "fold{fold}" / "test" / "predictions.csv"),
        folds=[0, 1, 2, 3, 4],
        output_dir=joint_root,
    )
    assert res["n_total_test"] == 200
    assert (joint_root / "five_fold_summary.json").is_file()
    assert (joint_root / "five_fold_summary.md").is_file()
    assert (joint_root / "five_fold_summary.png").is_file()

    fs = res["five_fold_summary"]
    assert fs["Joint_Full"]["uar_mean"] > fs["PoE_fixed_060_040"]["uar_mean"]
    assert fs["Joint_Full"]["uar_mean"] > fs["Linear_060_040"]["uar_mean"]
    mc_poe = res["mcnemar_exact_vs_joint_full"]["Joint_Full_vs_PoE_fixed_060_040"]
    mc_lin = res["mcnemar_exact_vs_joint_full"]["Joint_Full_vs_Linear_060_040"]
    assert 0.0 <= mc_poe["p_value"] < 0.01
    assert 0.0 <= mc_lin["p_value"] < 0.01

    # Also verify fallback to outer_fit/fit_summary.json (run-coadaptive-oof layout).
    (joint_root / "fold0" / "fit").rename(joint_root / "fold0" / "outer_fit")
    res_alt = sl5.summarize_five_fold(
        joint_root=joint_root,
        audio_pattern=str(a_root / "fold{fold}" / "test" / "predictions.csv"),
        visual_pattern=str(v_root / "fold{fold}" / "test" / "predictions.csv"),
        folds=[0, 1, 2, 3, 4],
        output_dir=tmp_path / "alt_out",
    )
    assert res_alt["per_fold"][0]["best_epoch"] == 9
