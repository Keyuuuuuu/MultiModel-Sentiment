"""Rebuild the RQ3 figures and tables from the archived utterance-level readouts."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import wave
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import journal_style as journal


LATEX = Path(__file__).resolve().parents[1]
ROOT = LATEX.parents[1]
OUT = LATEX / "generated"
TRACE = ROOT / "analysis/interpretability/emotion_universe/b2_raw"
SELF = TRACE / "b2_self_selection"
FULL = TRACE / "full_validation"
SEEDS = range(2026, 2031)
CASES = ("1045_IWW_SAD_XX", "1048_TIE_DIS_XX")
MODELS = [
    ("CREMA-D", "CLIP", "CREMA-D/interpretability/full_val_f0_ckpt1_scalar_poe"),
    ("CREMA-D", "MARLIN", "CREMA-D/interpretability/full_val_f0_b1"),
    ("IEMOCAP", "CLIP", "IEMOCAP/interpretability/full_val_f0_ckpt2_scalar_7s"),
    ("IEMOCAP", "MARLIN", "IEMOCAP/interpretability/full_val_f0_b1"),
    ("IEMOCAP", "MAE-DFER", "TDQ_iemo/iemo_f0_mae_dfer_xai_aligned"),
]


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def case_readouts(record):
    target = record["classes"].index(record["fixed_class"])
    probabilities = {name: values["learnable_probs"][target]
                     for name, values in record["conditions"].items()}
    def margin(condition):
        return 100 * (probabilities[condition + "_top"] - probabilities[condition + "_match"])
    return probabilities, [margin("zero"), statistics.median(margin(f"noise_{s}") for s in SEEDS)]


def audio_results():
    manifest = [json.loads(line) for line in (FULL / "manifest.jsonl").read_bytes().splitlines()]
    recovery = json.loads((FULL / "window_recovery.json").read_bytes())
    assert not recovery["failures"] and recovery["recovered_count"] == len(manifest)
    recovered_windows = {r["sample_id"]: r["windows"] for r in recovery["rows"]}
    published = {r["id"]: r for r in csv_rows(SELF / "aggregate/paired_effects.csv")}
    subjects, examples = [], {}
    candidates = Counter()
    class_agreement, same_pair, max_logit_error = 0, 0, 0
    cached_top_agreement, max_cache_probability_error = 0, 0
    with (zipfile.ZipFile(FULL / "aggregate/validation_readbacks.zip") as old_zip,
          zipfile.ZipFile(SELF / "selection_readbacks.zip") as new_zip):
        for item in manifest:
            uid = item["sample_id"]
            old = json.loads(old_zip.read(f"cases/{uid}/fusion.json"))
            new = json.loads(new_zip.read(f"cases/{uid}.json"))
            assert old["split"] == new["split"] == "fold0_val"
            assert old["fixed_class"] == new["fixed_class"] == item["fixed_class"]
            assert old["classes"] == new["classes"]
            assert old["checkpoint_sha256"] == new["checkpoint_sha256"]
            assert old["prepared_sha256"] == new["prepared_sha256"]
            assert old["windows"] == recovered_windows[uid]
            for role in ("top", "match"):
                assert old["windows"][role]["historical_rms"] == item["historical_window_witness"][role + "_rms"]
            cached_top_agreement += old["clean_argmax_same_as_cached"]
            max_cache_probability_error = max(max_cache_probability_error, old["absolute_clean_probability_error_vs_cached"])
            candidates[len(new["gradient"]["starts"])] += 1
            class_agreement += item["historical_audio_class_index"] == item["fixed_class_index"]
            same_pair += all(old["windows"][role]["start_sample"] == new["windows"][role]["start_sample"]
                             for role in ("top", "match"))
            max_logit_error = max(max_logit_error, new["numeric"]["analysis_vs_production_logit_max"])
            outputs = [case_readouts(record) for record in (old, new)]
            margins = np.asarray([values for _, values in outputs])
            saved = published[uid]
            for i in (0, 1):
                for j, op in enumerate(("zero", "noise_median")):
                    assert abs(margins[i, j] - float(saved[f"b{i + 1}_{op}_margin_pp"])) < 1e-8
            starts = [r["windows"]["top"]["start_sample"] for r in (old, new)]
            subjects.append((item["speaker"], all(r["windows"]["within_15pct_rms_gap"] for r in (old, new)),
                             starts[0] == starts[1], margins))
            if uid in CASES:
                examples[uid] = (item, (old, new), outputs)
    assert len(subjects) == len(published) == len(set(r["sample_id"] for r in manifest))
    pilot = json.loads((SELF / "pilot/accepted.json").read_bytes())
    assert pilot["passed"] and all(row[device]["passed"] for row in pilot["rows"]
                                   for device in ("cpu_directional", "cuda_directional"))
    print("Windows per crop", sorted(candidates.items()), "identical window pairs", same_pair,
          "agreement of archived audio and fixed fusion predictions", class_agreement,
          "largest clean logit discrepancy", max_logit_error,
          "cached/replay clean class agreement", cached_top_agreement,
          "maximum cached/replay probability difference (pp)", 100 * max_cache_probability_error,
          "directional check cases", len(pilot["rows"]))
    return subjects, examples


def summarize(subjects):
    """Percentile intervals from resampling actors, retaining every utterance of each draw."""
    totals = defaultdict(list)
    for actor, _, _, margins in subjects:
        totals[actor].append(margins)
    clusters = [np.array(totals[actor]) for actor in sorted(totals)]
    sizes = np.array([len(c) for c in clusters])
    margin_totals = np.stack([c.sum(axis=0) for c in clusters])
    reverse_counts = np.stack([(c > 0).sum(axis=0) for c in clusters])
    rng = random.Random(20261125)
    selection = np.array([rng.choices(range(len(sizes)), k=len(sizes)) for _ in range(5000)])
    sample_sizes = sizes[selection].sum(axis=1)[:, None, None]
    def stats(per_actor, scale):
        overall = scale * per_actor.sum(axis=0) / sizes.sum()
        boot = scale * per_actor[selection].sum(axis=1) / sample_sizes
        delta = overall[1] - overall[0]
        ci = np.quantile(boot[:, 1] - boot[:, 0], [.025, .975], axis=0)
        return overall, delta, ci, np.quantile(boot, [.025, .975], axis=0)
    return stats(reverse_counts, 100), stats(margin_totals, 1)


def write_tabular(filename, layout, header, rows):
    # Keep the whole alignment in one input file so that a rule always follows a row.
    lines = [r"\begin{tabular}{" + layout + "}", r"\toprule", header + r" \\",
             r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
    (OUT / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


def rate_figure(rate):
    means, changes, paired, absolute = rate
    fig, (left, right) = plt.subplots(1, 2, figsize=(journal.WIDTH, 2.12), sharey=True,
                                     gridspec_kw={"width_ratios": [1.13, 1]})
    fig.subplots_adjust(left=.165, right=.978, top=.82, bottom=.39, wspace=.22)
    for i, (marker, color, face, offset, label) in enumerate(
        (("o", journal.BLUE, journal.BLUE, .16, "B1 (audio gradient)"),
         ("s", journal.RUST, "white", -.16, "B2 (fusion gradient)"))
    ):
        bounds = absolute[:, i]
        errs = np.stack([means[i] - bounds[0], bounds[1] - means[i]])
        left.errorbar(means[i], np.array([1, 0]) + offset, xerr=errs, fmt=marker,
                      color=color, mfc=face, mew=.9, capsize=2.8, markersize=4.5,
                      lw=1.05, label=label)
    right.axvline(0, color=journal.MID, lw=.8, ls="--")
    right.errorbar(changes, [1, 0], xerr=np.stack([changes - paired[0], paired[1] - changes]),
                   fmt="D", color=journal.INK, capsize=2.8, lw=1.05, markersize=4.2)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(.54, .005))
    left.set(xlim=(45, 60), xticks=[45, 50, 55, 60], xlabel="Reversal rate (%)", ylim=(-.44, 1.44))
    right.set(xlim=(-3.2, 3.2), xticks=[-3, -2, -1, 0, 1, 2, 3], xlabel="B2 minus B1 (pp)")
    left.set_yticks([1, 0], ["Muting", "Matched noise"])
    journal.panel_title(left, "a", "Selector-specific rates")
    journal.panel_title(right, "b", "Paired differences")
    for ax in (left, right):
        ax.grid(axis="x")
    journal.save(fig, OUT / "rq3_audio_intervals.pdf")


def audio_tables(subjects):
    rows = []
    for label, subset in (("All", subjects), ("RMS-matched", [s for s in subjects if s[1]])):
        estimates = summarize(subset)
        if label == "All":
            rate_figure(estimates[0])
        for q, (means, change, interval, _) in enumerate(estimates):
            for j, name in enumerate(("Mute", "Noise")):
                metric = "Rate" if q == 0 else "Margin"
                rows.append(f"{label} & {len(subset):,} & {name} & {metric} & "
                            f"${means[0,j]:.2f}$ & ${means[1,j]:.2f}$ & "
                            f"${change[j]:+.2f}$ & "
                            f"$[{interval[0,j]:+.2f},{interval[1,j]:+.2f}]$" + r" \\")
    write_tabular("rq3_audio_rows.tex", "@{}lrllrrrr@{}",
                  r"Subset & \(n\) & Edit & Outcome & B1 & B2 & B2$-$B1 & 95\% CI", rows)
    a = np.stack([r[3] for r in subjects if not r[2]])
    fixed = ((a[:, 0] > 0) & (a[:, 1] <= 0))
    added = ((a[:, 0] <= 0) & (a[:, 1] > 0))
    print("Changed windows", len(a), "removed", fixed.sum(axis=0), "introduced", added.sum(axis=0),
          "removed in both", fixed.all(axis=1).sum(), "introduced in both", added.all(axis=1).sum(),
          "opposite directions", ((fixed[:,0] & added[:,1]) | (added[:,0] & fixed[:,1])).sum())


def signed_rank_p(diff):
    """Two-sided normal approximation with midranks, zero differences removed, no continuity correction."""
    d = [v for v in diff if v != 0]
    frequencies = Counter(abs(x) for x in d)
    count, ranks = 0, {}
    for value, repeats in sorted(frequencies.items()):
        ranks[value] = count + (1 + repeats) / 2
        count += repeats
    variance = (count * (count + 1) * (2 * count + 1)
                - sum((v**3 - v) / 2 for v in frequencies.values())) / 24
    positive = sum(ranks[x] for x in d if x > 0)
    return math.erfc(abs(positive - count * (count + 1) / 4) / math.sqrt(2 * variance))


def case_figures(examples):
    index_text = (SELF / "audio_index.js").read_text(encoding="utf-8").strip()
    source_index = json.loads(index_text.removeprefix("window.b2SelectionAudio = ").removesuffix(";"))
    published = json.loads((SELF / "release_receipt.json").read_bytes())["files"]
    selected = json.loads((TRACE / "changed_windows_357/results.json").read_bytes())["examples"]
    fig, axes = plt.subplots(2, 1, figsize=(journal.WIDTH, 3.58), sharex=True)
    fig.subplots_adjust(left=.12, right=.98, top=.91, bottom=.24, hspace=.57)
    table = []
    longest = 0
    for uid, ax, panel, direction in zip(CASES, axes, "ab", ("Reversal resolved", "Reversal introduced"), strict=True):
        item, records, outputs = examples[uid]
        improved = uid in selected["improved"]
        assert improved != (uid in selected["worsened"])
        observed = [np.asarray(margins) > 0 for _, margins in outputs]
        assert all(observed[0] == improved) and all(observed[1] != improved)
        assert direction == ("Reversal resolved" if improved else "Reversal introduced")
        assert len({rec["windows"][role]["start_sample"] for rec in records for role in ("top", "match")}) == 4
        entry = source_index[uid]
        source = TRACE.parent / entry["url"]
        assert hashlib.sha256(source.read_bytes()).hexdigest() == published[entry["url"]]
        with wave.open(str(source), "rb") as wav:
            assert (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) == (1, 16000, 2)
            buf = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2") / 32768.
        offset = entry["model_start_s"]
        assert abs(offset - item["preparation"]["crop_start_s"]) < 1/16000
        ax.axvspan(offset, offset + item["audio_samples"] / 16000, facecolor=journal.CROP, zorder=0)
        # Draw a peak envelope within each block of 64 PCM samples (4 ms).
        amplitude = []
        for start in range(0, len(buf), 64):
            block = buf[start:start + 64]
            amplitude.append((start / 16000, block.min(), block.max()))
        xs, low, high = np.array(amplitude).T
        peak = abs(buf).max()
        ax.fill_between(xs, 2.17 + .59 * low / peak, 2.17 + .59 * high / peak,
                        color=journal.BLUE, linewidth=.35)
        for method, (rec, (probs, margins)) in enumerate(zip(records, outputs, strict=True)):
            for role, face, edge, hatch in (("top", journal.BLUE, journal.BLUE, None),
                                            ("match", "white", journal.RUST, "////")):
                lo = offset + rec["windows"][role]["start_sample"] / 16000
                hi = offset + rec["windows"][role]["end_sample"] / 16000
                ax.broken_barh([(lo, hi - lo)], (1 - method - .17, .34),
                               facecolors=face, edgecolors=edge, hatch=hatch, linewidth=.8)
            name = uid.replace("_", r"\_") if method == 0 else ""
            table.append(f"{name} & B{method+1} & {100*probs['clean']:.2f} & "
                         f"{100*probs['zero_top']:.2f} & {100*probs['zero_match']:.2f} & "
                         f"${margins[0]:+.2f}$ & ${margins[1]:+.2f}$" + r" \\")
        label = {"sad":"sadness", "dis":"disgust"}[item["fixed_class"]]
        assert item["true_name"] == item["fixed_class"]
        journal.panel_title(ax, panel, f"{direction} ({label})")
        ax.set_title(uid, loc="right", fontsize=8.5, weight="normal", color=journal.MID, pad=7)
        ax.set(yticks=[0, 1, 2.17], yticklabels=["B2", "B1", "Audio"], ylim=(-.42, 2.88))
        longest = max(longest, len(buf) / 16000)
    axes[-1].set(xlim=(0, longest), xticks=np.arange(0, longest, .5),
                 xlabel="Time from recording onset (s)")
    fig.legend(handles=[Patch(facecolor=journal.BLUE, label="Target window"),
                        Patch(facecolor="white", edgecolor=journal.RUST, hatch="////", label="RMS-matched control"),
                        Patch(facecolor=journal.CROP, edgecolor="#B8C1C6", label="Model crop")],
               loc="lower center", bbox_to_anchor=(.52, .01), ncol=3)
    journal.save(fig, OUT / "rq3_replay.pdf")
    write_tabular("rq3_replay_rows.tex", "@{}llrrrrr@{}",
                  r"\multicolumn{2}{c}{} & \multicolumn{3}{c}{Fixed-class probability (\%)}"
                  r" & \multicolumn{2}{c}{Margin (pp)} \\" "\n"
                  r"\cmidrule(lr){3-5}\cmidrule(l){6-7}" "\n"
                  r"Utterance & Selector & Clean & Mute T & Mute C & \(M_{\rm mute}\) & \(M_{\rm noise}\)", table)


def vision_figure():
    fields = ["v_mouth_mean_dp", "v_eye_mean_dp", "v_border_mean_dp", "v_temp_top4_dp", "v_temp_rand4_dp"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(journal.WIDTH, 2.85), sharey=True)
    fig.subplots_adjust(left=.245, right=.98, bottom=.32, top=.87, wspace=.17)
    pos = np.array([4.4, 3.4, 2, 1, 0])
    for (corpus, model, folder), y in zip(MODELS, pos, strict=True):
        rs = csv_rows(ROOT / "results" / folder / "sample_level_effects.csv")
        assert len({r["sample_id"] for r in rs}) == len(rs)
        assert all(float(r["v_mask_area_px"]) == 3456 for r in rs)
        vals = np.array([[float(r[k]) for k in fields] for r in rs])
        means = 100 * vals.mean(axis=0)
        left.hlines(y, 0, 36, color=journal.GRID, lw=.55)
        # Separate the symbols vertically so nearly equal mean drops stay visible.
        right.plot(means[3:5], [y + .13, y - .13], color=journal.MID, lw=1)
        for ax, column, offset, marker, edge, face, name in (
            (left, 0, .16, "o", journal.BLUE, journal.BLUE, "Mouth"),
            (left, 1, 0, "s", journal.RUST, "white", "Eyes"),
            (left, 2, -.16, "^", journal.INK, journal.INK, "Edge"),
            (right, 3, .13, "o", journal.BLUE, journal.BLUE, "Distance-ranked"),
            (right, 4, -.13, "^", journal.INK, "white", "Random"),
        ):
            ax.scatter(means[column], y + offset, marker=marker, edgecolor=edge, facecolor=face,
                       s=20, linewidth=.85, label=name if y == pos[0] else None, zorder=3)
        print(corpus,model, "n",len(rs),"probability drops",means/100)
        if model == "MAE-DFER":
            ig = np.array([[float(r[k]) for k in ("a_ig_top_dz","a_ig_match_dz")] for r in rs])
            diff = ig[:,0] - ig[:,1]
            print("IG target/control, mean paired difference, median, wins/ties/losses, signed-rank p",
                  ig.mean(axis=0),diff.mean(),np.median(diff),(diff>0).sum(),(diff==0).sum(),(diff<0).sum(),
                  signed_rank_p(diff))
            speaker_differences = defaultdict(list)
            for row, delta in zip(rs, diff, strict=True):
                # Ses02F_impro01_M000 is spoken by the male actor in session 2.
                session = row["sample_id"].split("_", 1)[0][:5]
                speaker = row["sample_id"].rsplit("_", 1)[1][0]
                speaker_differences[session + speaker].append(delta)
            for speaker, deltas in sorted(speaker_differences.items()):
                print("IG mean paired difference by actor", speaker, len(deltas), np.mean(deltas))
            print("MAE-DFER frame comparison signed-rank p", signed_rank_p(vals[:,3]-vals[:,4]))
    left.set_yticks(pos, [f"{corpus}  ·  {model}" for corpus, model, _ in MODELS])
    journal.panel_title(left, "a", "Equal-area masks")
    journal.panel_title(right, "b", "Four-frame masks")
    for ax, ncol in ((left, 3), (right, 2)):
        ax.set(xlim=(0, 36), ylim=(-.55, 5), xticks=[0, 10, 20, 30])
        ax.grid(axis="x")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.35), ncol=ncol, handlelength=.7,
                  borderpad=0, columnspacing=.65)
    fig.supxlabel("Mean drop in fixed-class probability (pp)", fontsize=9, x=.60, y=.16)
    journal.save(fig, OUT / "rq3_vision.pdf")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    journal.configure()
    subjects, examples = audio_results()
    audio_tables(subjects)
    case_figures(examples)
    vision_figure()
