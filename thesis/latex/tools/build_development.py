"""Rebuild the appendix branch comparisons from matching archived utterances."""

from collections import Counter
import csv
import json
import math
from statistics import mean

from build_results import AUDIO, VIDEO, OUT, RESULTS, SETS


def recall(records, ids):
    support = Counter(records[uid][0] for uid in ids)
    hits = Counter(records[uid][0] for uid in ids if records[uid][0] == records[uid][1])
    return mean(hits[k] / n for k, n in support.items())


def read_outputs(folder, partition):
    path, = folder.rglob(partition + "/predictions.csv")
    summary = json.loads(path.with_name("metrics.json").read_text(encoding="utf-8-sig"))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        classes = [field[2:] for field in reader.fieldnames if field.startswith("p_")]
        assert classes == summary["classes"]
        records = {}
        for row in reader:
            uid = row["sample_id"]
            assert uid not in records, (path, uid)
            records[uid] = (int(row["label"]), int(row["prediction"]))
    assert set(label for label, _ in records.values()) == set(range(len(classes)))
    assert math.isclose(recall(records, records), summary["metrics"]["uar"], abs_tol=1e-7)
    return classes, records


def test_pair(earlier, later):
    seen = set()
    scores = []
    for fold in range(5):
        classes_a, a = read_outputs(earlier / f"fold{fold}", "test")
        classes_b, b = read_outputs(later / f"fold{fold}", "test")
        assert classes_a == classes_b and a.keys() == b.keys()
        assert not seen.intersection(a) and all(a[uid][0] == b[uid][0] for uid in a)
        scores.append((recall(a, a), recall(b, a)))
        seen.update(a)
    return len(seen), *map(mean, zip(*scores))


def row(corpus, branch, first, second, n, score_a, score_b):
    return (f"{corpus} & {branch} & {first} & {second} & {n:,} & "
            f"{100 * score_a:.2f} & {100 * score_b:.2f} & "
            + rf"\({100 * (score_b - score_a):+.2f}\) \\")


def main():
    earlier = [
        ("audio/C009/A0_WavLM-Large/seed2026", "visual/V002/V1_CLIP_temporal256_cached/seed2026"),
        ("audio/A001_minimal", "visual/V001_minimal"),
    ]
    lines = [
        r"\begin{tabular}{@{}llllrrrr@{}}", r"\toprule",
        r" & & \multicolumn{2}{c}{Configuration} & & \multicolumn{2}{c}{UAR (\%)} & \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){6-7}",
        r"Corpus & Branch & First & Second & \(n\) & First & Second & \(\Delta\) (pp) \\",
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\emph{Five outer test folds}}\\",
    ]
    for i, corpus in enumerate(SETS):
        base = RESULTS / corpus
        for j, (branch, later) in enumerate((("Speech", AUDIO[i]), ("Vision", VIDEO[i]))):
            first, second = (("Frozen", "FT2") if i == 0 else
                             ("3 s, frozen", "7 s, FT16" if j == 0 else "7 s, FT2"))
            values = test_pair(base / earlier[i][j], base / later)
            lines.append(row(corpus, branch, first, second, *values))
    lines.extend([r"\addlinespace[3pt]",
                  r"\multicolumn{8}{@{}l}{\emph{Fold 0 validation, common to all three visual configurations}}\\"])
    folders = ("IEMOCAP/visual/V003_marlin_ft6_lr2e5_7s", "B2_colab/visual_iemo_7s_32f_marlin",
               "B2_colab/visual_iemo_7s_v3_mae_dfer")
    outputs = [read_outputs(RESULTS / folder / "fold0" / "fit", "best_validation") for folder in folders]
    classes, datasets = zip(*outputs)
    assert all(c == classes[0] for c in classes)
    shared = set.intersection(*(set(d) for d in datasets))
    assert all(len({d[uid][0] for d in datasets}) == 1 for uid in shared)
    scores = [recall(d, shared) for d in datasets]
    for name, value in zip(("MARLIN 32f", "MAE-DFER 16f"), scores[1:]):
        lines.append(row("IEMOCAP", "Vision", "MARLIN 16f", name, len(shared), scores[0], value))
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "appendix_development.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
