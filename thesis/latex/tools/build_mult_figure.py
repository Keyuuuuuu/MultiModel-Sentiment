"""Plot the fold-level change between two fitted MulT benchmark versions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import journal_style as journal


def main():
    root = Path(__file__).resolve().parents[3]
    source = root / "results/MULT_POOLED_001/verification/metrics.json"
    within = json.loads(source.read_text(encoding="utf-8"))["within"]
    journal.configure()
    fig, axes = plt.subplots(1, 2, figsize=(journal.WIDTH, 2.86), sharex=True, sharey=True)
    for panel, (corpus, ax) in enumerate(zip(("CREMA-D", "IEMOCAP"), axes, strict=True)):
        folds = within[corpus]["folds"]
        if [entry["fold"] for entry in folds] != list(range(5)):
            raise ValueError(f"Missing or unordered folds for {corpus}")
        changes = [100 * (entry["pooled"]["uar"] - entry["archived_mult"]["uar"]) for entry in folds]
        ax.axvline(0, lw=0.8, color=journal.MID)
        for fold, change in enumerate(changes):
            switched = folds[fold]["historical_test_routes"]["a"] == "sequence"
            ax.plot([0, change], [fold, fold], lw=1.0, color=journal.MID)
            ax.plot(change, fold, "o", color=journal.BLUE,
                    markerfacecolor=journal.BLUE if switched else "white", markersize=5)
        ax.axhline(4.6, lw=0.65, color=journal.GRID)
        ax.plot(sum(changes) / 5, 5.3, "D", color=journal.INK, markersize=4.8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="x")
        ax.spines["bottom"].set_visible(False)
        journal.panel_title(ax, "ab"[panel], corpus)
    axes[0].set_yticks([0, 1, 2, 3, 4, 5.3], ["Fold 0", "Fold 1", "Fold 2", "Fold 3", "Fold 4", "Mean"])
    axes[0].set_ylim(5.85, -0.55)
    axes[0].margins(x=0.14)
    fig.supxlabel("Change in test UAR (matched-path refit minus archived MulT, pp)", fontsize=8.5, y=0.145)
    key = [Line2D([], [], marker="o", linestyle="none", color=journal.BLUE,
                  markerfacecolor=face, markersize=5, label=label)
           for face, label in ((journal.BLUE, "Archived test used audio sequences"),
                               ("white", "Archived test used pooled audio"))]
    fig.legend(handles=key, loc="lower center", bbox_to_anchor=(0.52, 0.005), ncol=2, fontsize=7.6)
    fig.subplots_adjust(left=0.115, right=0.98, top=0.90, bottom=0.33, wspace=0.20)
    journal.save(fig, root / "thesis/latex/generated/rq12_mult_folds.pdf")


if __name__ == "__main__":
    main()
