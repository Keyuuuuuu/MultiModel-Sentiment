"""Plot fold-paired equal-seed contrasts alongside the original fitted heads."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

import journal_style as journal


ROOT = Path(__file__).resolve().parents[3]
RECORDS = ROOT / "results/FUSION_STRESS_002/fold_metrics.csv"
REFIT = ROOT / "results/FUSION_STRESS_003/fold_metrics.csv"
OUTPUT = ROOT / "thesis/ekf-preview/generated/rq12_paired_folds.pdf"
COMPARATORS = {"fixed_poe": "Fixed PoE", "static": "Static", "tmc": "TMC",
               "qmf": "QMF", "mult": "MulT"}


def main():
    with RECORDS.open(encoding="utf-8-sig", newline="") as stream:
        original = list(csv.DictReader(stream))
    with REFIT.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    journal.configure()
    fig, axes = plt.subplots(2, 2, figsize=(6.1, 3.75), layout="constrained")
    colors = LinearSegmentedColormap.from_list("paired", ["#a9582f", "#fafafa", "#176481"])
    conditions = ("audio_snr_0db", "same_speaker_different_label")
    panel_names = ("0 dB speech noise", "Different-label video")
    for i, condition in enumerate(conditions):
        for j, corpus in enumerate(("CREMA-D", "IEMOCAP")):
            ax = axes[i, j]
            folds = sorted((r for r in rows if r["condition"] == condition and r["corpus"] == corpus),
                           key=lambda r: int(r["fold"]))
            if [r["fold"] for r in folds] != list("01234"):
                raise ValueError(f"{corpus} {condition}: expected the five distinct folds")
            delta = np.asarray([[100 * (float(r["b2"]) - float(r[key])) for r in folds]
                                for key in COMPARATORS])
            selected = [r for r in original if r["condition"] == condition and r["corpus"] == corpus]
            if sorted(r["fold"] for r in selected) != list("01234"):
                raise ValueError(f"{corpus} {condition}: missing original fit")
            original_means = [np.mean([100 * (float(r["b2"]) - float(r[key])) for r in selected])
                              for key in COMPARATORS]
            cells = np.column_stack((delta, delta.mean(axis=1), original_means))
            ax.imshow(cells, aspect="auto", cmap=colors, norm=TwoSlopeNorm(0, -35, 35))
            for (row, col), value in np.ndenumerate(cells):
                label = f"{value:+.1f}" if abs(value) >= .05 else "0.0"
                ax.text(col, row, label.replace("-", "−"), ha="center", va="center",
                        fontsize=6.9, weight="bold" if col >= 5 else "normal",
                        color="white" if abs(value) > 22 else journal.INK)
            ax.axvline(4.5, color=journal.INK, linewidth=.8)
            ax.axvline(5.5, color=journal.MID, linewidth=.55)
            ax.set_xticks(range(7), ["0", "1", "2", "3", "4", "Mean", "Orig."], fontsize=7.2)
            ax.set_yticks(range(5), COMPARATORS.values(), fontsize=7.5)
            ax.tick_params(length=0)
            ax.set_title(f"({chr(97+2*i+j)}) {corpus}, {panel_names[i]}", loc="left", fontsize=8.6)
            ax.spines["bottom"].set_visible(False)
    journal.save(fig, OUTPUT)


if __name__ == "__main__":
    main()
