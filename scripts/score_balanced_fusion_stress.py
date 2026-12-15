"""Replay the three equal-seed fits per method and reconstruct their paired rankings."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
from statistics import mean

import numpy as np
import torch

import expanded_fusion_validation_stress as frozen
import fit_balanced_fusion_stress as fit
import mult_pooled_validation_stress as replay
from avemotion.b2_sota_baselines import build_b2_oof_model, evaluate_b2_split


OUT = fit.OUT
METHODS = frozen.METHODS
SEEDS = fit.SEEDS


def selected_heads(corpus, fold, data):
    models, manifests = {}, {}
    for spec, arch in fit.ARCHES.items():
        for seed in SEEDS:
            dest=OUT/corpus/f"fold{fold}"/spec/f"seed{seed}"
            path=dest/"best.pt"
            summary=replay.read_json(dest/"fit_summary.json")
            ck=replay.cpu_tensor_file(path)
            replay.require((ck["seed"],ck["architecture"],ck["fold"],ck["classes"],ck["best_epoch"]) ==
                           (seed,arch,fold,data["classes"],summary["best_epoch"]) and
                           summary["best_sha256"]==replay.digest(path),path)
            model=build_b2_oof_model(arch,ck["audio_dim"],ck["visual_dim"],len(data["classes"]))
            model.load_state_dict(ck["state_dict"],strict=True)
            key=f"{spec}_{seed}"
            models[key]=(model.eval(),summary["best_val_uar"])
            manifests[key]=dict(checkpoint=str(path.relative_to(replay.ROOT)),sha256=summary["best_sha256"],
                                best_epoch=summary["best_epoch"],best_val_uar=summary["best_val_uar"])
    return models,manifests


def score_fold(corpus,fold):
    data,_=fit.open_data(corpus,fold)
    classes,val=data["classes"],data["val"]
    models,manifest=selected_heads(corpus,fold,data)
    dest=OUT/corpus/f"fold{fold}"/"stress"
    dest.mkdir(exist_ok=True)
    scores=[]
    sources={}
    extracts={}
    for cond in frozen.CONDITIONS:
        split,donors,_=frozen.matched_inputs(corpus,fold,val,classes,cond,sources)
        prior=frozen.OUT/corpus/f"fold{fold}"/f"{cond}.csv"
        baseline=replay.read_rows(prior)
        replay.require([r["target_id"] for r in baseline]==val["sample_ids"] and
                       [r["donor_id"] for r in baseline]==[val["sample_ids"][j] for j in donors],prior)
        posterior={key:frozen.posterior_columns(baseline,key,classes).astype("float32")
                   for key in ("fixed_poe",*(f"mult_{s}" for s in SEEDS))}
        labels=val["labels"].numpy()
        for key,(model,val_uar) in models.items():
            out=evaluate_b2_split(model,split,len(classes),replay.CPU,embed_source="backbone_embed",return_probabilities=True)
            p=np.asarray(out["probabilities"],dtype="float32")
            uar=frozen.checked_uar(labels,p)
            if cond=="cached_clean":
                replay.require(abs(uar-val_uar)<1e-10,(corpus,fold,key,uar,val_uar))
            posterior[key]=p
        path=dest/f"{cond}.npz"
        staging=dest/f"{cond}.partial.npz"
        np.savez_compressed(staging,target_id=val["sample_ids"],target_speaker=val["speakers"],target_label=labels,
                            donor_index=donors,classes=classes,**posterior)
        staging.replace(path)
        with np.load(path,allow_pickle=False) as readback:
            np.testing.assert_array_equal(readback["target_id"],val["sample_ids"])
            np.testing.assert_array_equal(readback["donor_index"],donors)
            for key,values in posterior.items():
                np.testing.assert_array_equal(values,readback[key])
            for seed in SEEDS:
                row=dict(corpus=corpus,fold=fold,condition=cond,seed=seed,n=len(labels))
                for method in METHODS:
                    name=method if method=="fixed_poe" else f"{method}_{seed}"
                    row[method]=frozen.checked_uar(readback["target_label"],readback[name])
                scores.append(row)
        extracts[cond]=dict(archive=str(prior.relative_to(replay.ROOT)),archive_sha256=replay.digest(prior),
                            posteriors_sha256=replay.digest(path))
    replay.save_rows(dest/"seed_metrics.csv",list(scores[0]),scores)
    replay.save_json(dest/"provenance.json",dict(models=manifest,classes=classes,sources=sources,conditions=extracts))
    print(corpus,fold,"scored 12 fresh fits and three externally verified pooled MulT fits",flush=True)


def summarize():
    rows=[r for c in replay.CORPORA for f in range(5) for r in replay.read_rows(OUT/c/f"fold{f}/stress/seed_metrics.csv")]
    replay.require(len(rows)==180,len(rows))
    replay.save_rows(OUT/"seed_metrics.csv",list(rows[0]),rows)
    fold_means=[]
    means=[]
    contrasts=[]
    for corpus in replay.CORPORA:
        for condition in frozen.CONDITIONS:
            selected=[r for r in rows if r["condition"]==condition and r["corpus"]==corpus]
            these=[]
            for f in range(5):
                by_fold=[r for r in selected if int(r["fold"])==f]
                replay.require(sorted(int(r["seed"]) for r in by_fold)==list(SEEDS),by_fold)
                these.append(dict(corpus=corpus,condition=condition,fold=f,n=int(by_fold[0]["n"]),
                                  **{k:mean(float(r[k]) for r in by_fold) for k in METHODS}))
            fold_means.extend(these)
            avg=dict(corpus=corpus,condition=condition,n=sum(r["n"] for r in these),
                     **{k:mean(r[k] for r in these) for k in METHODS})
            means.append(avg)
            for mod in (m for m in METHODS if m!="b2"):
                differences=[100*(r["b2"]-r[mod]) for r in these]
                entry=dict(corpus=corpus,condition=condition,comparator=mod,b2_minus_comparator_pp=mean(differences),
                           folds_b2_above=sum(d>0 for d in differences),fold_differences=differences)
                entry["seed_differences"]={str(seed):100*mean(float(r["b2"])-float(r[mod]) for r in selected if int(r["seed"])==seed)
                                           for seed in SEEDS}
                contrasts.append(entry)
    replay.save_rows(OUT/"fold_metrics.csv",list(fold_means[0]),fold_means)
    replay.save_rows(OUT/"mean_metrics.csv",list(means[0]),means)
    replay.save_json(OUT/"paired_contrasts.json",contrasts)
    report=["# Equal-seed fusion comparison on validation perturbations","",
            "Each learned method has three fitted heads per fold, seeds 2026–2028. The UAR percentages average individual fits within folds, then weight folds equally. Fixed PoE has no fitting seed.","",
            "| Corpus | Input | Fixed PoE | Static | TMC | QMF | B2 | Pooled MulT |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in means:
        report.append("| "+" | ".join([r["corpus"],r["condition"].replace("_"," "),*(f"{r[k]*100:.2f}" for k in METHODS)])+" |")
    report.extend(["","The same validation groups informed epoch selection. Each target has one noise realization or donor in each perturbation protocol. The analysis is a retrospective, equal-seed comparison.",
                   "","[Protocol](protocol.md) · [Fold means](fold_metrics.csv) · [Seed scores](seed_metrics.csv) · [Paired contrasts](paired_contrasts.json)"])
    (OUT/"REPORT.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    (OUT/"code").mkdir(exist_ok=True)
    shutil.copyfile(__file__,OUT/"code"/Path(__file__).name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpora",nargs="+",choices=replay.CORPORA,default=list(replay.CORPORA))
    p.add_argument("--folds",nargs="+",type=int,choices=range(5),default=list(range(5)))
    args=p.parse_args()
    torch.set_num_threads(2)
    for c in args.corpora:
        for f in args.folds:
            score_fold(c,f)
    if all((OUT/c/f"fold{f}/stress/seed_metrics.csv").is_file() for c in replay.CORPORA for f in range(5)):
        summarize()


if __name__=="__main__":
    main()
