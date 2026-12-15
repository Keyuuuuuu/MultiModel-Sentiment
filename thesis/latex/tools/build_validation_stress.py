"""Render equal-fold validation estimates from the waveform and donor studies."""
import csv
from statistics import mean

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from build_results import OUT, RESULTS, SETS, delta, pct, read, table
import journal_style as journal


ARCHIVE = RESULTS / "B2_FIVE_FOLD_VALIDATION_STRESS"
CONDITIONS = ("clean", "noise", "conflict")


def waveform_results(dataset):
    scores = []
    for fold in range(5):
        if dataset == "CREMA-D":
            path = RESULTS / dataset / "robustness/b2_validation_0db_20261128"
            raw = read(path / f"fold{fold}/paired_summary.json")
            conditions = raw["condition_metrics"]
            noise_key = "snr_0db"
        else:
            path = ARCHIVE / "IEMOCAP_original_A001_waveform"
            raw = read(path / f"fold{fold}/scores.json")
            conditions = raw["conditions"]
            noise_key = "audio_0db"
        assert raw["fold"] == fold
        results = {}
        for name, key in zip(CONDITIONS, ("clean", noise_key, "visual_conflict"), strict=True):
            pair = conditions[key]
            values = []
            for method in ("fixed_poe", "b2"):
                assert np.isclose(pair[method]["uar"], mean(pair[method]["recall"]), atol=1e-10, rtol=0)
                values.append(pair[method]["uar"])
            results[name] = values
        scores.append(results)
    return scores


def csv_records(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def matched_results(replays):
    controls = csv_records(ARCHIVE / "within_speaker/fold_metrics.csv")
    clean = csv_records(ARCHIVE / "fold_metrics.csv")
    references = {}
    for corpus in SETS:
        for fold, waveform in enumerate(replays[corpus]):
            for key, source in (("waveform_clean", "clean"), ("audio_snr_0db", "noise")):
                references[corpus, fold, key] = waveform[source]
    for row in clean:
        if row["condition"] == "clean":
            references[row["dataset"], int(row["fold"]), "cached_clean"] = [
                float(row["fixed_poe_uar"]), float(row["b2_uar"])]
    for row in controls:
        if row["condition"] == "different_label":
            references[row["corpus"], int(row["fold"]), "same_speaker_different_label"] = [
                float(row["poe_uar"]), float(row["b2_uar"])]

    matched = {}
    for row in csv_records(RESULTS / "MULT_STRESS_001/fold_metrics.csv"):
        key = (row["corpus"], int(row["fold"]), row["condition"])
        fixed, b2 = float(row["fixed_poe_uar"]), float(row["b2_uar"])
        seeds = [float(row[f"mult_{seed}_uar"]) for seed in (2026, 2027, 2028)]
        mult = mean(seeds)
        assert key not in matched
        np.testing.assert_allclose([fixed, b2], references[key], rtol=0, atol=1e-12)
        np.testing.assert_allclose([mult, 100 * (b2 - mult)],
                                   [float(row["mult_uar"]), float(row["b2_minus_mult_pp"])],
                                   rtol=0, atol=1e-10)
        matched[key] = (fixed, b2, seeds)
    assert matched.keys() == references.keys() and len(matched) == 40
    return matched, controls


def five_fold_figure(matched):
    fig, axes = plt.subplots(2, 2, figsize=(journal.WIDTH, 4.65), sharex=True, sharey=True)
    fig.subplots_adjust(left=.112, right=.985, bottom=.115, top=.85, wspace=.12, hspace=.46)
    legend = []
    conditions = (("audio_snr_0db", "0 dB noise"), ("same_speaker_different_label", "video swap"))
    positions = np.arange(6)
    for i, (condition, title) in enumerate(conditions):
        for j, corpus in enumerate(SETS):
            ax = axes[i, j]
            journal.panel_title(ax, "abcd"[2 * i + j], f"{corpus}, {title}")
            ax.axvspan(4.55, 5.48, color=journal.CROP, zorder=0)
            ax.axhline(0, color=journal.MID, linewidth=.8, zorder=1)
            folds = [matched[corpus, f, condition] for f in range(5)]
            fixed = np.array([100 * (b2 - poe) for poe, b2, seeds in folds])
            seed_effects = np.array([[100 * (b2 - seed) for seed in seeds] for poe, b2, seeds in folds])
            seed_effects = np.vstack((seed_effects, seed_effects.mean(axis=0)))
            ax.vlines(positions + .11, seed_effects.min(axis=1), seed_effects.max(axis=1),
                      colors=journal.BLUE, linewidth=1.1, zorder=2)
            mult_mark = ax.scatter(positions + .11, seed_effects.mean(axis=1), s=25, marker="o",
                                   color=journal.BLUE, zorder=3, label="B2 minus pooled MulT")
            poe_mark = ax.scatter(positions - .11, np.append(fixed, fixed.mean()), s=25, marker="s",
                                  edgecolors=journal.RUST, facecolors="none", linewidths=1, zorder=3,
                                  label="B2 minus fixed PoE")
            if i == j == 0:
                legend.extend([mult_mark, poe_mark])
            ax.set_xticks(positions, ["0", "1", "2", "3", "4", "Mean"])
            ax.tick_params(labelbottom=True)
            ax.set_xlim(-.48, 5.48)
            ax.yaxis.set_major_locator(MultipleLocator(10))
            ax.grid(axis="y")
            if i == 1:
                ax.set_xlabel("Validation fold")
            if j == 0:
                ax.set_ylabel("UAR difference (pp)")
    fig.legend(handles=legend, loc="upper center", ncol=2, bbox_to_anchor=(.55, .988))
    journal.save(fig, OUT / "rq12_validation_stress.pdf")


def validation_table(matched, replays, controls):
    rows = []
    conditions = (("waveform_clean", "Clean"), ("audio_snr_0db", "0 dB speech noise"),
                  ("conflict", "Different-label video"), ("cached_clean", "Clean"),
                  ("same_label", "Same speaker, same label"),
                  ("same_speaker_different_label", "Same speaker, different label"))
    for condition, label in conditions:
        if condition in ("waveform_clean", "cached_clean"):
            if rows:
                rows.append(None)
            group = "Waveform evaluation" if condition == "waveform_clean" else "Original validation caches"
            rows.append([r"\multicolumn{9}{@{}l}{\itshape " + group + "}"])
        row = [label]
        for corpus in SETS:
            if condition == "conflict":
                pairs = [entry["conflict"] for entry in replays[corpus]]
            elif condition == "same_label":
                subset = [r for r in controls if r["corpus"] == corpus and r["condition"] == "same_label"]
                assert sorted(int(r["fold"]) for r in subset) == list(range(5))
                pairs = [(float(r["poe_uar"]), float(r["b2_uar"])) for r in subset]
            else:
                folds = [matched[corpus, f, condition] for f in range(5)]
                poe = mean(p for p, b, s in folds)
                b2 = mean(b for p, b, s in folds)
                mult = mean(mean(s) for p, b, s in folds)
                row.extend((pct(poe), pct(b2), pct(mult), delta(b2 - mult)))
                continue
            poe, b2 = (mean(values) for values in zip(*pairs, strict=True))
            row.extend((pct(poe), pct(b2), r"\textemdash", r"\textemdash"))
        rows.append(row)
    table("validation_stress", "lrrrrrrrr", [
        ["", r"\multicolumn{4}{c}{CREMA-D}", r"\multicolumn{4}{c}{IEMOCAP}"],
        ["Input condition"] + ["PoE", "B2", "MulT", r"$\Delta$"] * 2,
    ], rows, r"\cmidrule(lr){2-5}\cmidrule(l){6-9}")


if __name__ == "__main__":
    journal.configure()
    replays = {dataset: waveform_results(dataset) for dataset in SETS}
    matched, controls = matched_results(replays)
    five_fold_figure(matched)
    validation_table(matched, replays, controls)
