"""Rebuild recognition and probability scores together from the five test folds."""
from math import isclose
from pathlib import Path
from statistics import mean

from build_results import BENCH, RESULTS, read, verified_pooled


TABLE = Path(__file__).resolve().parents[2] / "ekf-preview/generated/rq12_complete_clean_heads.tex"
FIELDS = ("uar", "wa", "macro_f1", "nll", "brier", "ece")
ARCHIVE = ("uar_mean", "wa_mean", "f1_mean", "nll_mean", "brier_mean", "ece_mean")


def main():
    pooled = verified_pooled("within")
    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r"Head & UAR (\%) & WA (\%) & Macro-F1 (\%) & NLL & Brier & ECE (\%)\\", r"\midrule"]
    for corpus, alias in [("CREMA-D", "crema"), ("IEMOCAP", "iemo")]:
        data = read(RESULTS / f"TDQ_{alias}/sota_{alias}_mae_aug_on/b2_sota_benchmark_summary.json")
        if sorted(data["seeds"]) != [2026, 2027, 2028] or sorted(data["folds_evaluated"]) != list(range(5)):
            raise ValueError(f"{corpus}: selection IDs differ")
        means = {}
        for key in BENCH:
            if key == "mult_b2_pooled":
                folds = [r["pooled"] for r in pooled[corpus]["folds"]]
                means[key] = [mean(f[k] for f in folds) for k in FIELDS]
                reference = [pooled[corpus]["averages"][k] for k in FIELDS]
            else:
                folds = [r["architectures"][key]["test"] for r in data["per_fold"]]
                means[key] = [mean(f[k] for f in folds) for k in ARCHIVE]
                reference = [data["multi_fold_summary"][key]["test"][k] for k in ARCHIVE]
            if not all(isclose(a, b, abs_tol=1e-10) for a,b in zip(means[key],reference)):
                raise ValueError(f"{corpus} {key}: fold means differ")
        if alias=="iemo":
            lines.append(r"\midrule")
        lines.append(r"\multicolumn{7}{@{}l}{\emph{" + corpus + r"}}\\")
        best=[(max if i<3 else min)(values[i] for values in means.values()) for i in range(len(FIELDS))]
        for key, label in BENCH.items():
            row=[label]
            for idx, value in enumerate(means[key]):
                cell = (f"{100*value:.2f}" if idx in (0,1,2,5) else f"{value:.4f}" if idx==3 else f"{value:.5f}")
                row.append(r"\textbf{" + cell + "}" if value==best[idx] else cell)
            lines.append(" & ".join(row)+r"\\")
        print(corpus, [(metric, [BENCH[k] for k,v in means.items() if v[i]==best[i]], best[i]) for i,metric in enumerate(FIELDS)])
    TABLE.write_text("\n".join(lines+[r"\bottomrule",r"\end{tabular}"])+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
