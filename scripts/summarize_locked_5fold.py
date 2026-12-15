"""Aggregate locked 5-fold validation/test results, pooled OOF metrics, and exact McNemar tests."""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from avemotion.metrics import classification_metrics  # noqa: E402


def _read_preds_csv(path: Path, classes: list[str]) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    label_to_id = {c: i for i, c in enumerate(classes)}
    prob_cols = [f"p_{c}" for c in classes]
    sids: list[str] = []
    labels: list[int] = []
    preds: list[int] = []
    probs: list[list[float]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sids.append(row["sample_id"])
            lbl = row["label"]
            prd = row["prediction"]
            labels.append(label_to_id[lbl] if lbl in label_to_id else int(lbl))
            preds.append(label_to_id[prd] if prd in label_to_id else int(prd))
            probs.append([float(row[c]) for c in prob_cols])
    return sids, np.asarray(labels, dtype=np.int64), np.asarray(preds, dtype=np.int64), np.asarray(probs, dtype=np.float64)


def _resolve_single_glob(pattern: str) -> Path:
    matches = sorted(Path(p) for p in glob.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly 1 file matching '{pattern}', found {len(matches)}: {matches}")
    return matches[0]


def exact_mcnemar(y_true: np.ndarray, pred_new: np.ndarray, pred_ref: np.ndarray) -> dict[str, Any]:
    """Compute exact two-sided binomial McNemar test between `pred_new` and `pred_ref`."""
    c_new = pred_new == y_true
    c_ref = pred_ref == y_true
    b = int(np.sum(c_new & (~c_ref)))
    c = int(np.sum((~c_new) & c_ref))
    n_disc = b + c
    pval = float(binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    return {
        "n": int(len(y_true)),
        "b_new_right_ref_wrong": b,
        "c_new_wrong_ref_right": c,
        "net_correct_diff": b - c,
        "n_discordant": n_disc,
        "p_value": pval,
    }


def summarize_five_fold(
    joint_root: Path,
    audio_pattern: str,
    visual_pattern: str,
    folds: list[int],
    output_dir: Path,
) -> dict[str, Any]:
    """Load 5 locked folds, audit CSV parity, compute 5-fold mean/SD + pooled OOF + McNemar."""
    per_fold: list[dict[str, Any]] = []
    classes: list[str] | None = None

    pooled_labels: list[np.ndarray] = []
    pooled_preds: dict[str, list[np.ndarray]] = {
        k: []
        for k in ("Joint_Full", "Audio_Stage1", "Visual_Stage1", "Linear_060_040", "PoE_fixed_060_040", "PoE_fixed_050_050")
    }
    fold_metric_lists: dict[str, list[dict[str, Any]]] = {
        k: []
        for k in (
            "Joint_Full",
            "Joint_Cal_Anchor",
            "Joint_Audio_Aux",
            "Joint_Visual_Aux",
            "Audio_Stage1",
            "Visual_Stage1",
            "Linear_060_040",
            "PoE_fixed_060_040",
            "PoE_fixed_050_050",
        )
    }

    for fold in folds:
        fit_dir = joint_root / f"fold{fold}" / "fit"
        if not (fit_dir / "fit_summary.json").is_file():
            alt_fit_dir = joint_root / f"fold{fold}" / "outer_fit"
            if (alt_fit_dir / "fit_summary.json").is_file():
                fit_dir = alt_fit_dir
        test_dir = joint_root / f"fold{fold}" / "test"
        fit_sum = json.loads((fit_dir / "fit_summary.json").read_text(encoding="utf-8"))
        test_met = json.loads((test_dir / "metrics.json").read_text(encoding="utf-8"))
        if classes is None:
            classes = list(test_met["classes"])
        assert classes is not None
        n_cls = len(classes)

        j_sids, y_j, pred_j, probs_j = _read_preds_csv(test_dir / "predictions.csv", classes)
        j_recomp = classification_metrics(y_j, pred_j, n_cls)
        if abs(j_recomp["uar"] - float(test_met["metrics"]["uar"])) > 1e-10:
            raise ValueError(f"Fold {fold} Joint_Full CSV/JSON UAR mismatch: {j_recomp['uar']} vs {test_met['metrics']['uar']}")

        a_csv = _resolve_single_glob(audio_pattern.format(fold=fold))
        v_csv = _resolve_single_glob(visual_pattern.format(fold=fold))
        a_sids, y_a, pred_a, pa = _read_preds_csv(a_csv, classes)
        v_sids, y_v, pred_v, pv = _read_preds_csv(v_csv, classes)

        a_map = {sid: (int(lbl), int(prd), pr) for sid, lbl, prd, pr in zip(a_sids, y_a, pred_a, pa)}
        v_map = {sid: (int(lbl), int(prd), pr) for sid, lbl, prd, pr in zip(v_sids, y_v, pred_v, pv)}
        if set(a_map) != set(j_sids) or set(v_map) != set(j_sids):
            raise ValueError(f"Fold {fold} sample ID mismatch across Joint and Stage-1 predictions")

        pa_aligned = np.stack([a_map[sid][2] for sid in j_sids], axis=0)
        pv_aligned = np.stack([v_map[sid][2] for sid in j_sids], axis=0)
        y_a_aligned = np.asarray([a_map[sid][0] for sid in j_sids], dtype=np.int64)
        y_v_aligned = np.asarray([v_map[sid][0] for sid in j_sids], dtype=np.int64)
        if not (np.array_equal(y_j, y_a_aligned) and np.array_equal(y_j, y_v_aligned)):
            raise ValueError(f"Fold {fold} label mismatch between Joint and Stage-1 predictions")

        pred_a_aligned = np.asarray([a_map[sid][1] for sid in j_sids], dtype=np.int64)
        pred_v_aligned = np.asarray([v_map[sid][1] for sid in j_sids], dtype=np.int64)
        pa_c = np.clip(pa_aligned, 1e-12, 1.0)
        pv_c = np.clip(pv_aligned, 1e-12, 1.0)
        pred_lin = (0.6 * pa_c + 0.4 * pv_c).argmax(axis=1)
        pred_poe60 = (0.6 * np.log(pa_c) + 0.4 * np.log(pv_c)).argmax(axis=1)
        pred_poe50 = (0.5 * np.log(pa_c) + 0.5 * np.log(pv_c)).argmax(axis=1)

        fold_evals = {
            "Joint_Full": j_recomp,
            "Joint_Cal_Anchor": test_met["metrics"]["components"]["Joint_Cal_Anchor"],
            "Joint_Audio_Aux": test_met["metrics"]["components"]["Joint_Audio_Aux"],
            "Joint_Visual_Aux": test_met["metrics"]["components"]["Joint_Visual_Aux"],
            "Audio_Stage1": classification_metrics(y_j, pred_a_aligned, n_cls),
            "Visual_Stage1": classification_metrics(y_j, pred_v_aligned, n_cls),
            "Linear_060_040": classification_metrics(y_j, pred_lin, n_cls),
            "PoE_fixed_060_040": classification_metrics(y_j, pred_poe60, n_cls),
            "PoE_fixed_050_050": classification_metrics(y_j, pred_poe50, n_cls),
        }
        for k, m in fold_evals.items():
            fold_metric_lists[k].append(m)

        pooled_labels.append(y_j)
        pooled_preds["Joint_Full"].append(pred_j)
        pooled_preds["Audio_Stage1"].append(pred_a_aligned)
        pooled_preds["Visual_Stage1"].append(pred_v_aligned)
        pooled_preds["Linear_060_040"].append(pred_lin)
        pooled_preds["PoE_fixed_060_040"].append(pred_poe60)
        pooled_preds["PoE_fixed_050_050"].append(pred_poe50)

        per_fold.append(
            {
                "fold": fold,
                "n_test": int(len(j_sids)),
                "best_epoch": int(fit_sum["best_epoch"]),
                "val_joint_uar": float(fit_sum["best_validation_uar"]),
                "calibration": fit_sum["best_calibration"],
                "test_uar": {k: float(v["uar"]) for k, v in fold_evals.items()},
                "delta_vs_PoE_fixed_060_040_pp": round((fold_evals["Joint_Full"]["uar"] - fold_evals["PoE_fixed_060_040"]["uar"]) * 100.0, 3),
                "delta_vs_Linear_060_040_pp": round((fold_evals["Joint_Full"]["uar"] - fold_evals["Linear_060_040"]["uar"]) * 100.0, 3),
            }
        )

    assert classes is not None
    n_cls = len(classes)

    def _agg_stats(items: list[dict[str, Any]]) -> dict[str, Any]:
        uars = np.array([x["uar"] for x in items], dtype=np.float64)
        was = np.array([x["wa"] for x in items], dtype=np.float64)
        f1s = np.array([x["macro_f1"] for x in items], dtype=np.float64)
        rec = np.mean(np.array([x["recall"] for x in items], dtype=np.float64), axis=0).tolist()
        ddof1 = 1 if len(items) > 1 else 0
        return {
            "uar_mean": float(uars.mean()),
            "uar_std_ddof1": float(uars.std(ddof=ddof1)),
            "uar_std_ddof0": float(uars.std(ddof=0)),
            "wa_mean": float(was.mean()),
            "wa_std_ddof1": float(was.std(ddof=ddof1)),
            "macro_f1_mean": float(f1s.mean()),
            "macro_f1_std_ddof1": float(f1s.std(ddof=ddof1)),
            "per_class_recall_mean": rec,
            "per_fold_uar": uars.tolist(),
        }

    fold_summary = {k: _agg_stats(v) for k, v in fold_metric_lists.items()}
    y_all = np.concatenate(pooled_labels, axis=0)
    pooled_oof = {
        k: classification_metrics(y_all, np.concatenate(v, axis=0), n_cls)
        for k, v in pooled_preds.items()
    }
    pred_j_all = np.concatenate(pooled_preds["Joint_Full"], axis=0)
    mcnemar = {}
    for ref in ("Audio_Stage1", "Visual_Stage1", "Linear_060_040", "PoE_fixed_060_040", "PoE_fixed_050_050"):
        res = exact_mcnemar(y_all, pred_j_all, np.concatenate(pooled_preds[ref], axis=0))
        res["delta_uar_5fold_pp"] = round((fold_summary["Joint_Full"]["uar_mean"] - fold_summary[ref]["uar_mean"]) * 100.0, 3)
        res["delta_uar_pooled_pp"] = round((pooled_oof["Joint_Full"]["uar"] - pooled_oof[ref]["uar"]) * 100.0, 3)
        mcnemar[f"Joint_Full_vs_{ref}"] = res

    summary = {
        "joint_root": str(joint_root),
        "folds": folds,
        "classes": classes,
        "n_total_test": int(len(y_all)),
        "per_fold": per_fold,
        "five_fold_summary": fold_summary,
        "pooled_oof": pooled_oof,
        "mcnemar_exact_vs_joint_full": mcnemar,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "five_fold_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_markdown_report(summary, output_dir / "five_fold_summary.md")
    _plot_five_fold_summary(summary, output_dir / "five_fold_summary.png")
    return summary


def _write_markdown_report(summary: dict[str, Any], path: Path) -> None:
    classes = summary["classes"]
    fs = summary["five_fold_summary"]
    oof = summary["pooled_oof"]
    mc = summary["mcnemar_exact_vs_joint_full"]
    lines = [
        f"# 5-Fold Locked Evaluation Summary (`N = {summary['n_total_test']}`)",
        "",
        "| Model | 5-Fold Test UAR ± SD (ddof=1) | 5-Fold WA | 5-Fold Macro-F1 | Pooled OOF UAR |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in ("Audio_Stage1", "Visual_Stage1", "Linear_060_040", "PoE_fixed_060_040", "PoE_fixed_050_050", "Joint_Cal_Anchor", "Joint_Full"):
        s = fs[k]
        o_uar = f"{oof[k]['uar']*100:.2f}%" if k in oof else "—"
        lines.append(
            f"| `{k}` | **{s['uar_mean']*100:.2f}% ± {s['uar_std_ddof1']*100:.2f}%** | "
            f"{s['wa_mean']*100:.2f}% | {s['macro_f1_mean']*100:.2f}% | {o_uar} |"
        )
    lines.extend(["", "## Exact McNemar Tests (Pooled OOF)", "", "| Comparison | b | c | Net ΔCorrect | ΔUAR (pp) | Exact p-value |", "|---|---:|---:|---:|---:|---:|"])
    for k, r in mc.items():
        lines.append(
            f"| `{k}` | {r['b_new_right_ref_wrong']} | {r['c_new_wrong_ref_right']} | {r['net_correct_diff']:+d} | "
            f"{r['delta_uar_5fold_pp']:+.3f} | `{r['p_value']:.3e}` |"
        )
    lines.extend(["", "## Per-Fold Breakdown & Learned Calibration", "", "| Fold | Ep | Val UAR | `Linear` Test | `PoE_fixed` Test | `Joint_Full` Test | `Δ vs PoE` | `wa_share` | `T_a` | `T_v` |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for r in summary["per_fold"]:
        c = r["calibration"]
        lines.append(
            f"| {r['fold']} | {r['best_epoch']} | {r['val_joint_uar']*100:.2f}% | "
            f"{r['test_uar']['Linear_060_040']*100:.2f}% | {r['test_uar']['PoE_fixed_060_040']*100:.2f}% | "
            f"**{r['test_uar']['Joint_Full']*100:.2f}%** | {r['delta_vs_PoE_fixed_060_040_pp']:+.3f} pp | "
            f"{c['wa_share_mean']:.4f} | {c['T_a']:.4f} | {c['T_v']:.4f} |"
        )
    lines.extend(["", "## Per-Class Mean Test Recall (`Joint_Full`)", ""])
    rec = fs["Joint_Full"]["per_class_recall_mean"]
    lines.append(" | ".join(f"`{c}`: {v*100:.2f}%" for c, v in zip(classes, rec)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_five_fold_summary(summary: dict[str, Any], path: Path) -> None:
    plt.style.use("default")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=180)
    keys = ["Audio_Stage1", "Visual_Stage1", "Linear_060_040", "PoE_fixed_060_040", "Joint_Full"]
    names = ["Audio S1", "Visual S1", "Linear 60/40", "PoE 60/40", "Joint Cal-PoE"]
    means = [summary["five_fold_summary"][k]["uar_mean"] * 100.0 for k in keys]
    sds = [summary["five_fold_summary"][k]["uar_std_ddof1"] * 100.0 for k in keys]
    colors = ["#60a5fa", "#fb923c", "#a78bfa", "#2dd4bf", "#10b981"]
    bars = ax1.bar(names, means, yerr=sds, capsize=4, color=colors, edgecolor="#1e293b")
    for b, m in zip(bars, means):
        ax1.text(b.get_x() + b.get_width() / 2, m + 0.6, f"{m:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_ylim(max(30.0, min(means) - 10.0), min(100.0, max(means) + 7.0))
    ax1.set_ylabel("5-Fold Test UAR (%)")
    ax1.set_title("5-Fold Locked Test Comparison")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    cm = np.asarray(summary["pooled_oof"]["Joint_Full"]["confusion_matrix"], dtype=np.float64)
    cm_norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1.0, None)
    classes = summary["classes"]
    ax2.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax2.set_xticks(range(len(classes)))
    ax2.set_yticks(range(len(classes)))
    ax2.set_xticklabels(classes)
    ax2.set_yticklabels(classes)
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("True")
    ax2.set_title(f"Pooled OOF Confusion (UAR={summary['pooled_oof']['Joint_Full']['uar']*100:.2f}%)")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax2.text(j, i, f"{cm_norm[i, j]*100:.1f}%\n({int(cm[i, j])})", ha="center", va="center",
                     color="white" if cm_norm[i, j] > 0.55 else "#0f172a", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--joint-root", type=Path, required=True)
    p.add_argument("--audio-pattern", required=True)
    p.add_argument("--visual-pattern", required=True)
    p.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--output-dir", type=Path, default=None)
    args = p.parse_args()
    out_dir = args.output_dir or args.joint_root
    res = summarize_five_fold(args.joint_root, args.audio_pattern, args.visual_pattern, args.folds, out_dir)
    print(json.dumps({
        "n_total_test": res["n_total_test"],
        "five_fold_uar_pct": {k: round(v["uar_mean"] * 100.0, 3) for k, v in res["five_fold_summary"].items()},
        "mcnemar": res["mcnemar_exact_vs_joint_full"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
