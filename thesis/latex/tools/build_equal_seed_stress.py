"""Reconstruct paired validation UARs from individual posteriors for the EKF edition."""
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "results/FUSION_STRESS_003"
FROZEN = ROOT / "results/FUSION_STRESS_002"
TABLE = ROOT / "thesis/ekf-preview/generated/rq12_equal_seed_stress.tex"
METHODS = ("fixed_poe", "static", "tmc", "qmf", "b2", "mult")
SEEDS = (2026, 2027, 2028)
PRIMARY = {"audio_snr_0db": "0 dB speech", "same_speaker_different_label": "Different-label video"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def recall_mean(posterior, labels, classes):
    if not np.isfinite(posterior).all() or (posterior < 0).any():
        raise ValueError("Invalid probability")
    np.testing.assert_allclose(posterior.sum(axis=1), 1, atol=2e-6, rtol=0)
    predicted = posterior.argmax(axis=1)
    if not np.array_equal(np.unique(labels), np.arange(len(classes))):
        raise ValueError("A class is missing")
    return mean(float((predicted[labels == k] == k).mean()) for k in range(len(classes)))


def main():
    rows = read_csv(EXP / "seed_metrics.csv")
    aggregates = read_csv(EXP / "mean_metrics.csv")
    counts = dict(input_rows=0, posterior_vectors=0, seed_fold_scores=0, corpus_condition_means=0)
    max_error = 0.
    by_condition = {}
    for aggregate in aggregates:
        corpus, condition = aggregate["corpus"], aggregate["condition"]
        fold_means = {m: [] for m in METHODS}
        seen = set()
        for fold in range(5):
            folder = f"fold{fold}"
            frozen = read_csv(FROZEN / corpus / folder / f"{condition}.csv")
            seed_rows = {int(r["seed"]): r for r in rows if r["condition"] == condition and
                         r["corpus"] == corpus and int(r["fold"]) == fold}
            if set(seed_rows) != set(SEEDS):
                raise ValueError("Seed mismatch")
            group = EXP / corpus / folder / "stress"
            with np.load(group / f"{condition}.npz", allow_pickle=False) as data:
                ids = data["target_id"].tolist()
                if len(set(ids)) != len(ids) or set(ids) & seen:
                    raise ValueError("Repeated target")
                seen.update(ids)
                labels, classes = data["target_label"], data["classes"].tolist()
                np.testing.assert_array_equal(ids, [r["target_id"] for r in frozen])
                np.testing.assert_array_equal(labels, [int(r["target_label"]) for r in frozen])
                np.testing.assert_array_equal(data["target_speaker"], [r["target_speaker"] for r in frozen])
                np.testing.assert_array_equal([ids[d] for d in data["donor_index"]], [r["donor_id"] for r in frozen])
                counts["input_rows"] += len(ids)
                for method in METHODS:
                    scores = []
                    for seed in SEEDS:
                        key = method if method == "fixed_poe" else f"{method}_{seed}"
                        p = data[key]
                        score = recall_mean(p, labels, classes)
                        if method in ("fixed_poe", "mult"):
                            stored = [[float(r[f"{key}_p{k}"]) for k in range(len(classes))] for r in frozen]
                            np.testing.assert_array_equal(p, np.asarray(stored, dtype=p.dtype))
                        if seed == SEEDS[0] or method != "fixed_poe":
                            counts["posterior_vectors"] += len(p)
                        scores.append(score)
                        max_error = max(max_error, abs(score - float(seed_rows[seed][method])))
                        counts["seed_fold_scores"] += 1
                    fold_means[method].append(mean(scores))
        if len(seen) != int(aggregate["n"]):
            raise ValueError("Coverage mismatch")
        values = {method: mean(scores) for method, scores in fold_means.items()}
        for method in METHODS:
            max_error = max(max_error, abs(values[method] - float(aggregate[method])))
            counts["corpus_condition_means"] += 1
        by_condition[corpus, condition] = values
    expected = dict(input_rows=77100, posterior_vectors=1233600, seed_fold_scores=1080, corpus_condition_means=72)
    if counts != expected or max_error > 1e-12:
        raise ValueError((counts, max_error))
    lines = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
             r"Corpus & Input & Fixed PoE & Static & TMC & QMF & B2 & MulT\\", r"\midrule"]
    for corpus in ("CREMA-D", "IEMOCAP"):
        for condition, display in PRIMARY.items():
            values = by_condition[corpus, condition]
            row = [corpus, display]
            for m in METHODS:
                value = f"{100 * values[m]:.2f}"
                row.append(r"\textbf{" + value + "}" if values[m] == max(values.values()) else value)
            lines.append(" & ".join(row) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    TABLE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (EXP / "independent_metrics.json").write_text(json.dumps({**counts, "max_absolute_UAR_error": max_error,
            "identities": "All target IDs, reference labels, speakers and donor IDs match FUSION-STRESS-002.",
            "shared_probabilities": "Fixed PoE and all three pooled MulT posterior arrays match the original exports."},
            indent=2) + "\n", encoding="utf-8")
    print(counts, max_error)


if __name__ == "__main__":
    main()
