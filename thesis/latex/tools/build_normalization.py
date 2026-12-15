"""Independently reconstruct AVREPLAY-009 endpoints from six-class model outputs."""

import json
from pathlib import Path
import random
from zipfile import ZipFile

import numpy as np


LATEX = Path(__file__).resolve().parents[1]
REPLAY = LATEX.parents[1] / "analysis/interpretability/emotion_universe/b2_raw"
RELEASE = REPLAY / "AVREPLAY-009"
OPS = ["zero", *(f"noise_{seed}" for seed in range(2026, 2031)), "noise_median"]


def reconstruct():
    rows = [json.loads(line) for line in (REPLAY / "full_validation/manifest.jsonl").read_bytes().splitlines()]
    ids = {row["sample_id"] for row in rows}
    assert len(rows) == len(ids) == 1460
    actors = [str(row["speaker"]) for row in rows]
    assert len(set(actors)) == 18
    margins = np.empty((len(rows), 2, len(OPS), 3))
    with ZipFile(RELEASE / "normalization_readbacks.zip") as archive:
        cases = {Path(name).stem for name in archive.namelist() if name.startswith("cases/") and name.endswith(".json")}
        assert cases == ids, "Endpoint cases and frozen cohort differ"
        for i, row in enumerate(rows):
            case = json.loads(archive.read("cases/" + row["sample_id"] + ".json"))
            index = int(case["fixed_class_index"])
            assert case["sample_id"] == row["sample_id"] and str(case["actor"]) == actors[i]
            assert case["split"] == "fold0_val" and case["classes"][index] == row["fixed_class"]
            for j, selector in enumerate(("b1", "b2")):
                outputs = case["methods"][selector]["conditions"]
                for k, operation in enumerate(OPS[:-1]):
                    probs = []
                    for role in ("top", "match"):
                        condition = outputs[f"{operation}_{role}"]
                        values = np.asarray([condition[name] for name in ("old_probs", "new_probs", "reference_probs")])
                        assert values.shape == (3, 6) and np.isfinite(values).all()
                        assert np.all((0 <= values) & (values <= 1))
                        np.testing.assert_allclose(values.sum(axis=1), 1.0, rtol=0, atol=3e-6)
                        probs.append(values[:, index])
                    margins[i, j, k] = 100 * (probs[0] - probs[1])
                margins[i, j, -1] = np.median(margins[i, j, 1:6], axis=0)
                np.testing.assert_array_equal(
                    np.sign(margins[i, j, :, 0]), np.sign(margins[i, j, :, 2]),
                    err_msg=f"Reconstructed original ordering differs from the archive for {case['sample_id']}/{selector}"
                )
    return np.asarray(actors), margins


def endpoint(actors, values):
    old, new, ref = values.T
    before, after = old > 0, new > 0
    rates = 100 * (after.astype(float) - before)
    change = new - old
    effects = np.column_stack([rates, change])
    names = sorted(set(actors))
    # Match the published whole-actor resampling seed and sampling unit.
    rng = random.Random(20261125)
    draws = [rng.choices(range(len(names)), k=len(names)) for _ in range(5000)]
    counts = np.asarray([(actors == name).sum() for name in names])
    totals = np.stack([effects[actors == name].sum(axis=0) for name in names])
    means = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    intervals = np.quantile(means, [.025, .975], axis=0)
    return {
        "old_reversed": int(before.sum()), "new_reversed": int(after.sum()),
        "archived_reversed": int((ref > 0).sum()), "eliminated": int((before & ~after).sum()),
        "introduced": int((after & ~before).sum()), "old_ties": int((old == 0).sum()),
        "new_ties": int((new == 0).sum()), "old_mean_margin_pp": old.mean(),
        "new_mean_margin_pp": new.mean(), "reversal_delta_pp": rates.mean(),
        "reversal_delta_ci95_pp": intervals[:, 0], "mean_margin_delta_pp": change.mean(),
        "mean_margin_delta_ci95_pp": intervals[:, 1],
    }


def interval(point, bounds, decimals):
    fmt = "{:+." + str(decimals) + "f}"
    return "$" + fmt.format(point) + r"\;[" + ", ".join(fmt.format(x) for x in bounds) + "]$"


def main():
    actors, margins = reconstruct()
    published = json.loads((RELEASE / "aggregate/summary.json").read_bytes())["estimates"]
    estimates = {}
    for j, selector in enumerate(("b1", "b2")):
        for k, op in enumerate(OPS):
            values = endpoint(actors, margins[:, j, k])
            for name, value in values.items():
                np.testing.assert_allclose(value, published[selector][op][name], rtol=0, atol=1e-9,
                                           err_msg=f"{selector}/{op}/{name}")
            estimates[selector, op] = values
    table = [r"\begin{tabular}{@{}llrrcc@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{Reversals ($n$)} & \multicolumn{2}{c}{Paired change [95\% CI]} \\",
             r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
             r"Edit & Selector & Edited & Clean & Rate (pp) & Mean margin ($10^{-3}$ pp) \\",
             r"\midrule"]
    for op, label in (("zero", "Mute"), ("noise_median", "Noise median")):
        if op == "noise_median":
            table.append(r"\addlinespace[2pt]")
        for method in ("b1", "b2"):
            v = estimates[method, op]
            table.append(" & ".join([label if method == "b1" else "", method.upper(), str(v["old_reversed"]), str(v["new_reversed"]),
                         interval(v["reversal_delta_pp"], v["reversal_delta_ci95_pp"], 2),
                         interval(1000 * v["mean_margin_delta_pp"], 1000 * v["mean_margin_delta_ci95_pp"], 2)]) + r" \\")
    table += [r"\bottomrule", r"\end{tabular}"]
    (LATEX / "generated/rq3_normalization.tex").write_text("\n".join(table) + "\n", encoding="utf-8")
    sensitivity = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
                   r" & \multicolumn{4}{c}{Audio-gradient selector} & \multicolumn{4}{c}{Fusion-gradient selector} \\",
                   r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
                   r"Edit & Edited & Clean & Removed & Added & Edited & Clean & Removed & Added \\", r"\midrule"]
    for op in OPS:
        if op in ("noise_2026", "noise_median"):
            sensitivity.append(r"\addlinespace[2pt]")
        cells = ["Mute" if op == "zero" else op.replace("noise_", "Noise ")]
        for method in ("b1", "b2"):
            v = estimates[method, op]
            cells += [str(v[key]) for key in ("old_reversed", "new_reversed", "eliminated", "introduced")]
        sensitivity.append(" & ".join(cells) + r" \\")
    sensitivity += [r"\bottomrule", r"\end{tabular}"]
    (LATEX / "generated/appendix_normalization.tex").write_text("\n".join(sensitivity) + "\n", encoding="utf-8")
    print("Verified both selectors and all seven endpoints against the independent archive aggregate.")


if __name__ == "__main__":
    main()
