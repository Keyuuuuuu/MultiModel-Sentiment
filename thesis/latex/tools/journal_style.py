"""Typography and line styles shared by the printed thesis figures."""

from pathlib import Path

import matplotlib.pyplot as plt


WIDTH = 6.0  # Inches, close to the text measure in the printed thesis.
BLUE = "#22617B"
RUST = "#A14D18"
INK = "#262B30"
MID = "#68737A"
GRID = "#DEE2E4"
CROP = "#ECF0F1"


def configure():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "semibold",
        "axes.labelsize": 9,
        "axes.labelcolor": INK,
        "axes.labelpad": 4,
        "axes.edgecolor": MID,
        "axes.linewidth": 0.65,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 3,
        "xtick.major.width": 0.65,
        "ytick.major.size": 0,
        "ytick.major.pad": 4,
        "text.color": INK,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "legend.handlelength": 1.2,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 1.2,
        "grid.color": GRID,
        "grid.linewidth": 0.55,
        "hatch.linewidth": 0.65,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })


def panel_title(ax, letter, title):
    ax.set_title(f"({letter})  {title}", loc="left", pad=7)


def save(fig, path: Path):
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
