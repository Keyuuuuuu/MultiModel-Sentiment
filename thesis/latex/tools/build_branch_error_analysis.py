"""Reconstruct class confusions, confidence margins and fixed-fusion recoveries."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from build_results import AUDIO, VIDEO, RESULTS, SETS, load_predictions
import journal_style as journal


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "thesis/ekf-preview/generated"
RUN = RESULTS / "BRANCH_ERRORS_001"
METHODS = ("Speech", "Video", "Linear", "PoE")
NAMES = {"ang": "Anger", "dis": "Disgust", "fea": "Fear", "hap": "Happy", "neu": "Neutral", "sad": "Sad"}


def write_rows(path, data):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


def table(filename, columns, headers, rows):
    contents = [r"\begin{tabular}{@{}" + columns + "@{}}", r"\toprule", *headers, r"\midrule",
                *[" & ".join(row) + r"\\" for row in rows], r"\bottomrule", r"\end{tabular}"]
    (OUT / filename).write_text("\n".join(contents) + "\n", encoding="utf-8")


def main():
    RUN.mkdir(exist_ok=True)
    measurements, individual, reports, matrices, summaries = [], [], {}, {}, {}
    journal.configure()
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.85), gridspec_kw={"width_ratios": [8, 6]},
                             layout="constrained")
    for i, corpus in enumerate(SETS):
        summed = {key: [] for key in METHODS}
        cases = []
        seen = set()
        for fold in range(5):
            names, audio = load_predictions(RESULTS / corpus / AUDIO[i], fold)
            vc, video = load_predictions(RESULTS / corpus / VIDEO[i], fold)
            assert names == vc and audio.keys() == video.keys() and set(audio).isdisjoint(seen)
            seen.update(audio)
            k = len(names)
            conf = {m: np.zeros((k, k), dtype=int) for m in METHODS}
            for uid, (y, a) in audio.items():
                assert y == video[uid][0]
                a, v = np.array(a), np.array(video[uid][1])
                linear = .6 * a + .4 * v
                poe = .6 * np.log(np.maximum(a, 1e-12)) + .4 * np.log(np.maximum(v, 1e-12))
                preds = [int(p.argmax()) for p in (a, v, linear, poe)]
                for name, pred in zip(METHODS, preds):
                    conf[name][y, pred] += 1
                wrong = preds[0]
                cases.append(dict(corpus=corpus, fold=fold, id=uid, label=names[y],
                                  **dict(zip(METHODS, [names[p] for p in preds])),
                                  speech_deficit=float(a[wrong]-a[y]),
                                  face_margin_against_speech_winner=float(v[y]-v[wrong])))
            for method, matrix in conf.items():
                norm = matrix / matrix.sum(1, keepdims=True)
                uar, wa = np.diag(norm).mean(), matrix.trace()/matrix.sum()
                macro = (2 * matrix.diagonal() / (matrix.sum(1) + matrix.sum(0))).mean()
                measurements.append(dict(corpus=corpus, fold=fold, method=method, uar=uar, wa=wa, macro_f1=macro))
                matrices[corpus, fold, method] = matrix.tolist()
                summed[method].append(norm)
        assert len(seen) == (7363 if i==0 else 5487)
        individual.extend(cases)
        offered = [r for r in cases if r["Speech"] != r["label"] and r["Video"] == r["label"]]
        assert len(offered) == (887 if i==0 else 787)
        assert all(r["Linear"] != r["label"] for r in offered if r["speech_deficit"] > 2/3)
        reports[corpus] = dict(total=len(cases), audio_wrong=sum(r["Speech"]!=r["label"] for r in cases),
                offered=len(offered), deficit_over_two_thirds=sum(r["speech_deficit"]>2/3 for r in offered),
                median_deficit=float(np.median([r["speech_deficit"] for r in offered])),
                median_face_margin=float(np.median([r["face_margin_against_speech_winner"] for r in offered])))
        for method in ("Linear", "PoE"):
            reports[corpus][method] = dict(
                used=sum(r[method]==r["label"] for r in offered),
                recovered=sum(r["Speech"]!=r["label"]==r[method] for r in cases),
                lost=sum(r["Speech"]==r["label"]!=r[method] for r in cases),
                both_wrong_recovered=sum(r["Speech"]!=r["label"] and r["Video"]!=r["label"] and r[method]==r["label"] for r in cases))
        mean_conf = {k:np.mean(v,axis=0) for k,v in summed.items()}
        changes=mean_conf["Linear"]-mean_conf["Speech"]
        happy=names.index("hap")
        reports[corpus]["happy_errors_by_prediction_change_pp"]={names[j]:float(100*changes[happy,j]) for j in range(len(names))}
        reports[corpus]["classes"]=names
        summaries[corpus]={m:[float(np.mean([r[key] for r in measurements if r["method"]==m and r["corpus"]==corpus])) for key in ("uar","wa","macro_f1")] for m in METHODS}
        ax=axes[i]
        grid=100*np.column_stack((mean_conf["Speech"],mean_conf["Video"].diagonal(),mean_conf["Linear"].diagonal()))
        ax.imshow(grid,cmap="Blues",vmin=0,vmax=100,aspect="auto")
        for (r,c), value in np.ndenumerate(grid):
            ax.text(c,r,f"{value:.0f}",ha="center",va="center",fontsize=7.8,
                    color="white" if value>=58 else journal.INK,
                    fontweight="bold" if c==r or c>=len(names) else "normal")
        ax.axvline(len(names)-.5,color="#30373b",linewidth=1.1)
        ax.set_xticks(range(len(names)+2),[n.capitalize() for n in names]+["V","L"],fontsize=7.5)
        ax.set_yticks(range(len(names)),[NAMES[n] for n in names],fontsize=8)
        ax.set_xlabel("Speech prediction     |   Recall",fontsize=8)
        ax.set_title(f"({'ab'[i]}) {corpus}",loc="left",fontsize=9.5)
        ax.tick_params(length=0)
    journal.save(fig,OUT/"rq12_class_confusion.pdf")
    write_rows(RUN/"branch_predictions_and_margins.csv",individual)
    write_rows(RUN/"metrics_by_fold.csv",measurements)
    (RUN/"report.json").write_text(json.dumps({"subgroups":reports, "equal_fold_metrics":summaries,
        "fold_confusions":{f"{c}/{f}/{m}":v for (c,f,m),v in matrices.items()}},indent=2)+"\n",encoding="utf-8")
    headers=[r" & \multicolumn{3}{c}{CREMA-D} & \multicolumn{3}{c}{IEMOCAP}\\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
             r"Method & UAR & WA & Macro-F1 & UAR & WA & Macro-F1\\"]
    metrics=[[m]+[f"{100*v:.2f}" for corpus in SETS for v in summaries[corpus][m]] for m in METHODS]
    table("rq12_branch_metrics.tex","lrrrrrr",headers,metrics)
    headers=[r" & \multicolumn{2}{c}{CREMA-D} & \multicolumn{2}{c}{IEMOCAP}\\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
             r"Classification outcome & Linear & PoE & Linear & PoE\\"]
    outcomes=[]
    for label,key in [("Speech wrong, video correct","offered"),(r"\quad Recovered by fusion","used"),
                      ("All speech errors recovered","recovered"),("Correct speech decisions lost","lost"),
                      ("Both branches wrong, fusion correct","both_wrong_recovered")]:
        row=[label]
        for corpus in SETS:
            for m in ("Linear","PoE"):
                r=reports[corpus]
                row.append(f'{r[key] if key=="offered" else r[m][key]:,}')
        outcomes.append(row)
    table("appendix_poe_decisions.tex","lrrrr",headers,outcomes)
    print(json.dumps({"subgroups":reports,"metrics":summaries},indent=2))


if __name__=="__main__":
    main()
