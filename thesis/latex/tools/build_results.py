"""Rebuild Chapter 4 from archived predictions and reported numerical outputs."""

import csv
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
OUT = ROOT / "thesis/latex/generated"
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ser_thesis_mpl"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import journal_style as journal

SETS = ("CREMA-D", "IEMOCAP")
ALIAS = {"CREMA-D": "crema", "IEMOCAP": "iemo"}
JOINT = ("ckpt1_phase12_scalar_poe", "ckpt2_coadap_3fold_scalar_7s")
AUDIO = ("audio/C010/A0_WavLM-Large_ft2/seed2026", "audio/A001_a1_ft16_7s")
VIDEO = ("visual/V004/V1_CLIP_temporal256_ft2/seed2026", "visual/V001_ft2_7s")
BENCH = {
    "static_cal_poe": "Static calibration", "tmc_oof": "TMC",
    "qmf_oof": "QMF", "mult_b2_pooled": "Pooled MulT", "ogm_ge_b2": "OGM-GE",
    "dynamic_qcal_nores": "DQ-CalPoE, no residual", "dynamic_qcal_poe": "DQ-CalPoE",
}
ABLATIONS = {
    "T_DQPoE_Full": "None (full head)", "Abl_No_OOD_Temp": "OOD scaling",
    "Abl_No_Defensive_Mix": "Defensive fusion block", "Abl_No_Qual_Loss": "Clean quality loss",
    "Abl_No_Align_Loss": "Alignment loss", "Abl_No_Corrupt_Loss": "Corruption loss",
    "Abl_No_Dynamic_Temp": "Dynamic temperature", "Abl_No_Residual": "Residual",
}
ROUTES = (
    ("CREMA-D_to_IEMOCAP", r"C $\to$ I"),
    ("CREMA-D_to_MELD", r"C $\to$ M"),
    ("IEMOCAP_to_MELD", r"I $\to$ M"),
)
FIXED = "PoE_fixed_060_040"
DYNAMIC = "DynamicQCalPoe"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verified_pooled(part):
    run = RESULTS / "MULT_POOLED_001"
    records = read(run / "verification/metrics.json")[part]
    entries = records.values() if part == "within" else (entry for routes in records.values() for entry in routes.values())
    for entry in entries:
        for file, expected in entry["predictions_sha256"].items():
            assert hashlib.sha256((run / file).read_bytes()).hexdigest() == expected, file
    return records


def pct(value):
    return f"{value * 100:.2f}"


def delta(value):
    return f"{value * 100:+.2f}"


def table(name, columns, headers, rows, group_rules=""):
    lines = [r"\begin{tabular}{@{}" + columns + "@{}}", r"\toprule"]
    for index, header in enumerate(headers):
        lines.append(" & ".join(header) + r" \\")
        if index == 0 and group_rules:
            lines.append(group_rules)
    lines.append(r"\midrule")
    for row in rows:
        if row is None:
            lines.append(r"\addlinespace[3pt]")
        else:
            cells = [rf"\({cell}\)" if cell.startswith(("+", "-")) else cell for cell in row]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"rq12_{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_predictions(branch, fold):
    path, = (branch / f"fold{fold}").rglob("test/predictions.csv")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        classes = [name[2:] for name in reader.fieldnames if name.startswith("p_")]
        data = {}
        for row in reader:
            sample = row["sample_id"]
            if sample in data:
                raise ValueError(f"Duplicate ID in {path}: {sample}")
            data[sample] = (int(row["label"]), [float(row["p_" + k]) for k in classes])
    return classes, data


def matched_classification(dataset, index, joint_run):
    base = RESULTS / dataset
    kinds = ("Audio_Stage1", "Visual_Stage1", "Linear_060_040", FIXED)
    by_fold = {name: [] for name in kinds}
    seen = set()
    for f, ref in enumerate(joint_run["per_fold"]):
        classes, audio = load_predictions(base / AUDIO[index], f)
        visual_classes, visual = load_predictions(base / VIDEO[index], f)
        assert classes == visual_classes == joint_run["classes"]
        assert audio.keys() == visual.keys() and not seen.intersection(audio)
        seen.update(audio)
        support = [0] * len(classes)
        correct = {key: [0] * len(classes) for key in kinds}
        for sample, (label, pa) in audio.items():
            vl, pv = visual[sample]
            assert label == vl
            support[label] += 1
            linear = [0.6 * a + 0.4 * v for a, v in zip(pa, pv)]
            poe = [0.6 * math.log(max(a, 1e-12)) + 0.4 * math.log(max(v, 1e-12))
                   for a, v in zip(pa, pv)]
            for name, scores in zip(kinds, (pa, pv, linear, poe)):
                pred = max(range(len(scores)), key=scores.__getitem__)
                correct[name][label] += int(pred == label)
        for name in kinds:
            recall = [n / total for n, total in zip(correct[name], support)]
            assert math.isclose(mean(recall), ref["test_uar"][name], abs_tol=1e-7), (f, name)
            by_fold[name].append(recall)
    assert len(seen) == joint_run["n_total_test"]
    return classes, {key: list(map(mean, zip(*folds))) for key, folds in by_fold.items()}


def fold_mean(run, name):
    return mean(fold["test_uar"][name] for fold in run["per_fold"])


def clean_tables(runs, paired):
    rows, visual_rows, systems, heads = [], [], [], []
    class_names = {"ang": "Anger", "dis": "Disgust", "fea": "Fear", "hap": "Happiness",
                   "neu": "Neutral", "sad": "Sadness"}
    fig, axes = plt.subplots(1, 2, figsize=(journal.WIDTH, 2.55), sharex=True)
    fig.subplots_adjust(left=.13, right=.99, bottom=.23, top=.85, wspace=.47)
    for i, dataset in enumerate(SETS):
        joint, b1, b2 = runs[dataset]
        classes, results = paired[dataset]
        audio, visual, linear, poe = [mean(results[name]) for name in
                                      ("Audio_Stage1", "Visual_Stage1", "Linear_060_040", FIXED)]
        rows.append([dataset, pct(audio), pct(visual), pct(linear), pct(poe),
                     delta(linear - audio), delta(poe - linear)])
        visual_rows.append([dataset, pct(visual), pct(fold_mean(b1, "Visual_Stage1")),
                            pct(fold_mean(b2, "Visual_Stage1"))])
        if i == 0:
            av016 = read(RESULTS / dataset / "multimodal/av016_cal_poe_penult_res/five_fold_summary.json")
            a, b = av016["ref_PoE_test_uar"]["mean"], av016["test_uar"]["mean"]
            heads.append([dataset, "Bounded PoE", pct(a), pct(b), delta(b - a)])
        joint_label = "Actor holdout" if i == 0 else "Inner 3-fold OOF"
        for name, label, target, run in (("Joint_Full", joint_label, systems, joint),
                                         (DYNAMIC, "B1", heads, b1), (DYNAMIC, "B2", heads, b2)):
            ref, model = fold_mean(run, FIXED), fold_mean(run, name)
            target.append([dataset, label, pct(ref), pct(model), delta(model - ref)])
        if i == 0:
            heads.append(None)
        ax = axes[i]
        differences = [100 * (v - a) for a, v in zip(results["Audio_Stage1"], results["Linear_060_040"])]
        for row, value in enumerate(differences):
            ax.barh(row, value, height=.54, color=journal.BLUE if value >= 0 else journal.RUST)
            ax.annotate(f"{value:+.2f}".replace("-", "−"), (max(value, 0), row),
                        xytext=(3, 0), textcoords="offset points", va="center", fontsize=8.5)
        ax.set(yticks=range(len(classes)), yticklabels=[class_names[k] for k in classes],
               ylim=(len(classes) - .48, -.52), xlim=(-.75, 17.1), xticks=[0, 5, 10, 15])
        ax.axvline(0, color=journal.MID, lw=.75)
        ax.grid(axis="x")
        journal.panel_title(ax, "ab"[i], dataset)
    fig.supxlabel("Class recall difference (fixed linear fusion − audio, pp)", y=.025, fontsize=9)
    journal.save(fig, OUT / "rq12_class_recall.pdf")
    table("complement", "lrrrrrr",
          [["", r"\multicolumn{4}{c}{Test UAR (\%)}", r"\multicolumn{2}{c}{Change (pp)}"],
           ["Corpus", "Audio", "Visual", "Linear", "PoE", r"$L-A$", r"$P-L$"]], rows,
          r"\cmidrule(lr){2-5}\cmidrule(l){6-7}")
    table("visual", "lrrr", [["", r"\multicolumn{3}{c}{Visual-only test UAR (\%)}"],
          ["Corpus", "CLIP", "MARLIN", "MAE-DFER"]], visual_rows, r"\cmidrule(l){2-4}")
    table("systems", "llrrr", [["", "", r"\multicolumn{2}{c}{Test UAR (\%)}", ""],
          ["Corpus", "Calibration", "Stage 1 + fixed PoE", "Joint model", r"$\Delta$ (pp)"]], systems,
          r"\cmidrule(lr){3-4}")
    table("heads", "llrrr", [["", "", r"\multicolumn{2}{c}{Test UAR (\%)}", ""],
          ["Corpus", "Route", "Fixed PoE", "Fitted head", r"$\Delta$ (pp)"]], heads,
          r"\cmidrule(lr){3-4}")
    joint = runs["IEMOCAP"][0]
    fold_rows = []
    for item in joint["per_fold"]:
        metrics, cal = item["test_uar"], item["calibration"]
        fold_rows.append([str(item["fold"]), pct(metrics[FIXED]), pct(metrics["Joint_Full"]),
                          delta(metrics["Joint_Full"] - metrics[FIXED]), f'{cal["Tv_over_Ta"]:.2f}'])
    table("joint_folds", "lrrrr", [["", r"\multicolumn{2}{c}{Test UAR (\%)}", "", ""],
          ["Fold", "Fixed PoE", "Joint full", r"$\Delta$ (pp)", r"$T_v/T_a$"]], fold_rows,
          r"\cmidrule(lr){2-3}")


def benchmark_tables(pooled=None):
    bench, abl = {}, {}
    if pooled is None:
        pooled = verified_pooled("within")
    for dataset in SETS:
        alias = ALIAS[dataset]
        branch = RESULTS / f"TDQ_{alias}"
        for result, subdir in ((bench, f"sota_{alias}_mae_aug_on"), (abl, f"ablation_{alias}_mae_8item")):
            raw = read(branch / subdir / "b2_sota_benchmark_summary.json")
            assert raw["seeds"] == [2026, 2027, 2028] and raw["folds_evaluated"] == list(range(5))
            assert [entry["fold"] for entry in raw["per_fold"]] == raw["folds_evaluated"]
            result[dataset] = {}
            for head, summary in raw["multi_fold_summary"].items():
                fold_results = [entry["architectures"][head]["test"] for entry in raw["per_fold"]]
                for fold_result in fold_results:
                    seed_uars = fold_result["seed_uars"]
                    assert sorted(map(int, seed_uars)) == raw["seeds"]
                    assert math.isclose(mean(seed_uars.values()), fold_result["uar_mean"], abs_tol=1e-8)
                for metric in ("uar_mean", "ece_mean", "nll_mean", "brier_mean"):
                    expected = mean(fold_result[metric] for fold_result in fold_results)
                    assert math.isclose(expected, summary["test"][metric], abs_tol=1e-8), (dataset, head, metric)
                result[dataset][head] = summary["test"]
        metrics = ("uar", "nll", "brier", "ece")
        measured = pooled[dataset]["averages"]
        # The six competitors in this edition come from the locked legacy benchmark.
        bench[dataset].pop("mult_b2")
        bench[dataset]["mult_b2_pooled"] = {metric + "_mean": measured[metric] for metric in metrics}
        assert set(bench[dataset]) == set(BENCH) == set(pooled[dataset]["models"])
        for head, values in bench[dataset].items():
            for metric in metrics:
                assert values[metric + "_mean"] == pooled[dataset]["models"][head][metric]
    rows = []
    for key, label in BENCH.items():
        row = [label]
        for dataset in SETS:
            m = bench[dataset][key]
            row += [pct(m["uar_mean"]), f'{m["nll_mean"]:.4f}', f'{m["brier_mean"]:.5f}', pct(m["ece_mean"])]
        rows.append(row)
    table("calibration", "lrrrrrrrr",
          [[r"\multicolumn{1}{l}{}", r"\multicolumn{4}{c}{CREMA-D}", r"\multicolumn{4}{c}{IEMOCAP}"],
           ["Head", r"UAR (\%)", "NLL", "Brier", r"ECE (\%)", r"UAR (\%)", "NLL", "Brier", r"ECE (\%)"]], rows,
          r"\cmidrule(lr){2-5}\cmidrule(l){6-9}")
    rows = []
    for key, label in ABLATIONS.items():
        row = [label]
        for dataset in SETS:
            m = abl[dataset][key]
            ref = abl[dataset]["T_DQPoE_Full"]
            row += [pct(m["uar_mean"]), delta(m["uar_mean"] - ref["uar_mean"]), pct(m["ece_mean"])]
        rows.append(row)
    for data in abl.values():
        assert data["T_DQPoE_Full"] == data["Abl_No_Temporal_K8"]
    table("ablation", "lrrrrrr", [
        ["", r"\multicolumn{3}{c}{CREMA-D}", r"\multicolumn{3}{c}{IEMOCAP}"],
        ["Component disabled", r"UAR (\%)", r"$\Delta$ (pp)", r"ECE (\%)", r"UAR (\%)", r"$\Delta$ (pp)", r"ECE (\%)"]], rows,
        r"\cmidrule(lr){2-4}\cmidrule(l){5-7}")


def stress_tables():
    rows, effects, surviving = [], {}, []
    conditions = [("clean", "Clean"), ("audio_snr_0db", "0 dB audio noise"),
                  ("av_mismatch_visual_conflict", "Conflicting video")]
    for dataset in SETS:
        alias = ALIAS[dataset]
        suffix = "_aligned" if dataset == "IEMOCAP" else ""
        folder = f"{alias}_f0_tdqpoe_robustness{suffix}"
        raw = read(RESULTS / f"TDQ_{alias}" / folder / "robustness_summary.json")
        merged = {**raw["conditions"], **raw["noise_conditions"]}
        assert len(merged) == 18
        for mode, condition in merged.items():
            for head in ("audio_only", "visual_only", "linear_fixed", "poe_fixed", "learnable_poe"):
                metrics = condition[head]
                assert len(metrics["recall"]) == len(raw["classes"])
                assert math.isclose(mean(metrics["recall"]), metrics["uar"], abs_tol=1e-8), (dataset, mode, head)
        effects[dataset] = []
        for mode, label in conditions:
            vals = merged[mode]
            a, v, fixed, b2 = [vals[k]["uar"] for k in ("audio_only", "visual_only", "poe_fixed", "learnable_poe")]
            rows.append([dataset, label, pct(a), pct(v), pct(fixed), pct(b2), delta(b2 - fixed)])
            effects[dataset].append(100 * (b2 - fixed))
            if mode == "audio_snr_0db":
                surviving.append((dataset, "0 dB noise", 100 * v, 100 * b2))
            elif mode == "av_mismatch_visual_conflict":
                surviving.append((dataset, "Video conflict", 100 * a, 100 * b2))
        if dataset == SETS[0]:
            rows.append(None)
    table("stress", "llrrrrr", [["", "", r"\multicolumn{4}{c}{Validation UAR (\%)}", ""],
          ["Corpus", "Condition", "Audio", "Visual", "PoE", "B2", r"$\Delta$ (pp)"]], rows,
          r"\cmidrule(lr){3-6}")
    fig = plt.figure(figsize=(journal.WIDTH, 4.6))
    grid = fig.add_gridspec(2, 1, left=.285, right=.98, top=.91, bottom=.104, hspace=.8,
                            height_ratios=(1, 1.06))
    ax = fig.add_subplot(grid[0])
    lower = grid[1].subgridspec(1, 2, width_ratios=(3.55, 1), wspace=.09)
    intact = fig.add_subplot(lower[0])
    values = fig.add_subplot(lower[1], sharey=intact)
    journal.panel_title(ax, "a", "Fusion-rule contrast")
    for dataset, shift, marker, color, face in zip(
        SETS, (.2, -.2), ("o", "s"), (journal.BLUE, journal.RUST), (journal.BLUE, "white")
    ):
        y = [2 - idx + shift for idx in range(3)]
        ax.hlines(y, 0, effects[dataset], color=color, lw=.95)
        ax.scatter(effects[dataset], y, marker=marker, facecolor=face, edgecolor=color,
                   s=23, linewidth=.95, zorder=3, label=dataset)
        for effect, height in zip(effects[dataset], y):
            align = "left" if effect >= 0 else "right"
            ax.annotate(f"{effect:+.2f}".replace("-", "−"), (effect, height),
                        xytext=(4 if effect >= 0 else -4, 0), textcoords="offset points",
                        ha=align, va="center", fontsize=8.5)
    ax.axvline(0, lw=.8, color=journal.MID, ls="--")
    ax.set(yticks=[2, 1, 0], yticklabels=["Clean", "0 dB audio noise", "Video conflict"],
           ylim=(-.42, 2.46), xlim=(-17, 59), xticks=[-10, 0, 10, 20, 30, 40, 50],
           xlabel="Validation UAR difference (B2 − fixed PoE, pp)")
    ax.grid(axis="x")
    ax.legend(loc="lower right", bbox_to_anchor=(1.02, 1.03), ncol=2, borderaxespad=0,
              handlelength=.65, columnspacing=.85)
    journal.panel_title(intact, "b", "Fusion versus the intact modality")
    values.axis("off")
    values.set_xlim(0, 1)
    for x, label in ((.28, "Intact"), (.86, "B2")):
        values.text(x, 3.68, label, fontsize=8.5, weight="semibold", ha="center", va="center")
    values.hlines(3.39, 0, 1, color=journal.GRID, lw=.8)
    for index, (dataset, label, single, fused) in enumerate(surviving):
        y = 3 - index
        intact.plot([single, fused], [y, y], lw=1.1, color=journal.MID, zorder=1)
        intact.scatter(single, y, facecolor="white", edgecolor=journal.INK, marker="D", s=34,
                       linewidth=.9, label="Intact branch" if index == 0 else None, zorder=2)
        intact.scatter(fused, y, color=journal.BLUE, marker="o", s=13,
                       label="B2" if index == 0 else None, zorder=3)
        for x, value in ((.28, single), (.86, fused)):
            values.text(x, y, f"{value:.2f}", ha="center", va="center", fontsize=8.5)
    intact.set(yticks=range(3, -1, -1), yticklabels=[f"{ds}  ·  {label}" for ds, label, _, _ in surviving],
               ylim=(-.46, 4.04), xlim=(50, 79), xticks=[50, 55, 60, 65, 70, 75],
               xlabel="Validation UAR (%)")
    intact.grid(axis="x")
    intact.legend(loc="upper left", ncol=2, handlelength=.8, borderpad=0, borderaxespad=.1)
    journal.save(fig, OUT / "rq12_stress.pdf")


def transfer_table(pooled=None):
    methods = {"Audio_Stage1": "Speech", "Visual_Stage1": "Video",
               "Linear_060_040": "Fixed linear", FIXED: "Fixed PoE",
               **{key: label for key, label in BENCH.items() if key != "dynamic_qcal_nores"}}
    rows = {key: [name] for key, name in methods.items()}
    if pooled is None:
        pooled = verified_pooled("cross")
    for filename, protocol in (("three_way_crosscorpus_pure_zeroshot_summary.json", "Direct"),
                               ("three_way_crosscorpus_summary.json", "Transductive")):
        summary = read(RESULTS / "TDQ_iemo/crosscorpus_3way" / filename)
        assert set(summary["directions"]) == {r for r, label in ROUTES}
        for key, _ in ROUTES:
            target = summary["directions"][key]
            scores = {k: v["uar"] for k, v in target["models"].items()}
            assert len(scores) == 10
            verified = pooled[protocol.lower()][key]
            # Keep all nine alternatives from the archived ten-method comparison.
            scores.pop("mult_b2")
            scores["mult_b2_pooled"] = verified["pooled"]["uar"]
            assert scores == verified["models"] and target["n_target"] == verified["n"]
            assert set(scores) == set(methods)
            for method, score in scores.items():
                rank = 1 + sum(value > score for value in scores.values())
                assert rank == verified["ranks_after"][method]
                cell = f"{pct(score)} ({rank})"
                rows[method].append(r"\textbf{" + cell + "}" if rank == 1 else cell)
    directions = [label for _, label in ROUTES]
    table("transfer", "lrrrrrr", [["", r"\multicolumn{3}{c}{Direct}", r"\multicolumn{3}{c}{Transductive}"],
          ["Method", *directions, *directions]], rows.values(), r"\cmidrule(lr){2-4}\cmidrule(l){5-7}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    journal.configure()
    runs, paired = {}, {}
    for i, dataset in enumerate(SETS):
        base = RESULTS / dataset / "multimodal"
        joint = read(base / JOINT[i] / "five_fold_summary.json")
        tag = ("crema", "7s")[i]
        def dynamic_run(route):
            return read(base / f"{route}_{tag}" / "summary_b1_5fold/b1_five_fold_summary.json")
        runs[dataset] = (joint, dynamic_run("ckpt5_b1_dynamic"), dynamic_run("ckpt6_tdqpoe_mae"))
        paired[dataset] = matched_classification(dataset, i, joint)
    clean_tables(runs, paired)
    benchmark_tables()
    stress_tables()
    transfer_table()


if __name__ == "__main__":
    main()
