"""Compare paired reversals with the original and common differentiation classes."""
import csv
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import journal_style as journal


ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "analysis/interpretability/emotion_universe/b2_raw/b2_self_selection/aggregate/paired_effects.csv"
NEW = ROOT / "results/AVREPLAY_FIXED_TARGET_001"
OUT = ROOT / "thesis/ekf-preview/generated/rq3_paired_selectors.pdf"


def main():
    with OLD.open(encoding="utf-8-sig", newline="") as stream:
        original = {row["id"]: row for row in csv.DictReader(stream)}
    with (NEW / "paired_effects.csv").open(encoding="utf-8-sig", newline="") as stream:
        matched = {row["id"]: row for row in csv.DictReader(stream)}
    if original.keys() != matched.keys():
        raise ValueError("The fixed-target and original cohorts differ")
    subjects = sorted({row["actor"] for row in matched.values()})
    rng = random.Random(20261125)
    draws = np.array([rng.choices(range(len(subjects)), k=len(subjects)) for _ in range(5000)])
    reported = json.loads((NEW / "summary.json").read_bytes())["all"]
    journal.configure()
    fig, (effects, transitions) = plt.subplots(1, 2, figsize=(6.1, 2.45),
                                               gridspec_kw={"width_ratios": [1.25, 1]}, layout="constrained")
    labels = []
    for edit, offset in [("zero", 0), ("noise_median", 2)]:
        for fixed in [False, True]:
            series = matched if fixed else original
            keys = (["audio_" + edit, "fusion_" + edit] if fixed else
                    ["b1_" + edit + "_margin_pp", "b2_" + edit + "_margin_pp"])
            by_actor = {subject: [0, 0] for subject in subjects}
            lost = added = 0
            for uid, row in series.items():
                assert row["actor"] == matched[uid]["actor"]
                a, b = [float(row[k]) > 0 for k in keys]
                by_actor[row["actor"]][0] += 1
                by_actor[row["actor"]][1] += int(b) - int(a)
                lost += a and not b
                added += b and not a
            counts = np.asarray(list(by_actor.values()))
            samples = counts[draws].sum(axis=1)
            lo, hi = np.quantile(100 * samples[:, 1] / samples[:, 0], [.025, .975])
            delta = 100 * (added - lost) / len(series)
            if fixed:
                np.testing.assert_allclose([delta, lo, hi], [reported[edit]["delta_pp"], *reported[edit]["CI95"]])
            y = 3 - offset - int(fixed)
            color = journal.BLUE if fixed else journal.MID
            effects.plot([lo, hi], [y, y], color=color, linewidth=1.6)
            effects.plot(delta, y, marker="D" if fixed else "o", markersize=4, color=color)
            transitions.barh(y, -lost, height=.45, color=journal.BLUE)
            transitions.barh(y, added, height=.45, color=journal.RUST)
            for value, align in [(-lost, "right"), (added, "left")]:
                transitions.text(value + (-4 if value < 0 else 4), y, str(abs(value)), ha=align, va="center", fontsize=7.6)
            labels.append(("Mute" if edit == "zero" else "Noise") + (" · common class" if fixed else " · original"))
    effects.set_yticks(range(3, -1, -1), labels, fontsize=8)
    effects.axvline(0, color=journal.INK, linewidth=.8)
    effects.set(xlim=(-2.3, 3.5), xlabel="Fusion minus speech (pp)", ylim=(-.55, 3.55))
    effects.grid(axis="x")
    transitions.set(xlim=(-139, 139), ylim=effects.get_ylim(), yticks=[], xticks=[-100, 0, 100],
                    xticklabels=["100", "0", "100"], xlabel="Removed                 Added")
    transitions.axvline(0, color=journal.INK, linewidth=.65)
    effects.set_title("(a) Difference in reversal rate", fontsize=8.7, loc="left")
    transitions.set_title("(b) Utterances changing status", fontsize=8.7, loc="left")
    journal.save(fig, OUT)


if __name__ == "__main__":
    main()
