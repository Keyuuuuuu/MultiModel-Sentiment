"""Fit the four prespecified comparison heads on OOF training and clean validation only."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time

import torch

import expanded_fusion_validation_stress as frozen
import mult_pooled_validation_stress as replay
from avemotion.b2_sota_baselines import (_class_weights_from_labels, _extract_feature_batch,
    _seed_everything, build_b2_oof_model, evaluate_b2_split)
from avemotion.metrics import classification_metrics
from avemotion.reporting import logged_output, write_classification_report
from run_mult_pooled import plot_epochs


ROOT = replay.ROOT
OUT = ROOT / "results/FUSION_STRESS_003"
ARCHES = dict(static="static_cal_poe",tmc="tmc_oof",qmf="qmf_oof",b2="dynamic_qcal_poe")
SEEDS = (2026,2027,2028)


def open_data(corpus,fold):
    p = ROOT/"results"/corpus/"multimodal"/replay.CORPORA[corpus][0]/f"fold{fold}/oof_stage1_cache.pt"
    data = torch.load(p,weights_only=True,map_location="cpu",mmap=True)
    if data["fold"] != fold:
        raise ValueError(p)
    return data,p


def fit(cache,source,corpus,fold,spec,seed):
    start = time.monotonic()
    dest=OUT/corpus/f"fold{fold}"/spec/f"seed{seed}"
    if (dest/"fit_summary.json").is_file():
        return
    if (dest/"config.json").exists():
        raise FileExistsError(f"Incomplete fit already exists at {dest}")
    dest.mkdir(parents=True,exist_ok=True)
    classes=cache["classes"]
    train,val=cache["oof_train"],cache["val"]
    if any(k in s for s in (train,val) for k in ("seq_a","seq_v")):
        raise ValueError("This protocol uses pooled OOF training and validation.")
    adim,vdim=[int(train["backbone_"+k].shape[1]) for k in ("a","v")]
    _seed_everything(seed)
    model=build_b2_oof_model(ARCHES[spec],adim,vdim,len(classes)).cpu()
    if hasattr(model,"fit_manifold_stats"):
        full, labels = _extract_feature_batch(train, device=replay.CPU, embed_source="backbone_embed")
        model.fit_manifold_stats(full,labels)
        del full,labels
    if hasattr(model,"optimizer_groups"):
        opt=torch.optim.AdamW(model.optimizer_groups())
    else:
        opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.05)
    cfg=dict(experiment="FUSION-STRESS-003",corpus=corpus,fold=fold,seed=seed,architecture=ARCHES[spec],classes=classes,
             source=str(source.relative_to(ROOT)),source_sha256=replay.digest(source),epochs=40,patience=10,
             batch_size=128,corrupt_prob=.25,grad_clip=2,embed_source="backbone_embed",device="cpu",dtype="float32",
             python=sys.version,torch=str(torch.__version__),threads=torch.get_num_threads(),os=platform.platform(),
             optimization=[{k:g[k] for k in ("lr","weight_decay","group_name") if k in g} for g in opt.param_groups],
             audio_dim=adim,visual_dim=vdim,train_n=len(train["labels"]),val_n=len(val["labels"]),
             training_metrics="Clean logits of the actual training forward before each optimizer step, with dropout; training loss is the batch-size-weighted augmented objective. Validation loss is clean NLL.",
             fit_manifest=cache.get("manifest_sha256"),fit_split=cache.get("split_sha256"))
    replay.save_json(dest/"config.json",cfg)
    with logged_output(dest/"training.log"):
        print(json.dumps(cfg),flush=True)
        weights=_class_weights_from_labels(train["labels"],len(classes))
        generator=torch.Generator().manual_seed(seed)
        rows=[]
        best_epoch=0
        best_uar,best_nll=-1.,float("inf")
        # compute_loss calls forward once on the exact clean batch and then optionally on a corrupted batch.
        # Observing the clean logits used in the loss introduces no further forward pass or random draw.
        compute=model.forward
        clean_batch=None
        epoch_predictions=[]
        def capture(batch,*args,**kwargs):
            output=compute(batch,*args,**kwargs)
            if batch is clean_batch:
                epoch_predictions.append(output["logits"].detach().argmax(-1))
            return output
        model.forward=capture
        for epoch in range(1,41):
            tick=time.monotonic()
            model.train()
            order=torch.randperm(len(train["labels"]),generator=generator)
            epoch_predictions.clear()
            loss_sum=0.
            for idx in order.split(128):
                clean_batch, truth = _extract_feature_batch(train,idx,device=replay.CPU,embed_source="backbone_embed")
                opt.zero_grad(set_to_none=True)
                objective,_=model.compute_loss(clean_batch,truth,class_weights=weights,corrupt_prob=.25)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
                loss_sum+=objective.detach().item()*len(idx)
            clean_batch=None
            pred=torch.cat(epoch_predictions)
            if len(pred)!=len(order):
                raise ValueError("Expected one clean training prediction for each example")
            tr=classification_metrics(train["labels"][order],pred,len(classes))
            va=evaluate_b2_split(model,val,len(classes),replay.CPU,embed_source="backbone_embed")
            uar,nll=va["uar"],va["calibration_metrics"]["nll"]
            selected=uar>best_uar+1e-6 or (abs(uar-best_uar)<=1e-6 and nll<best_nll)
            if selected:
                best_epoch,best_uar,best_nll=epoch,uar,nll
                torch.save(dict(state_dict=model.state_dict(),architecture=ARCHES[spec],seed=seed,fold=fold,
                                classes=classes,audio_dim=adim,visual_dim=vdim,best_epoch=epoch),dest/"best.tmp")
                os.replace(dest/"best.tmp",dest/"best.pt")
            row=dict(epoch=epoch,train_loss=loss_sum/len(order),val_loss=nll,learning_rate=opt.param_groups[0]["lr"],
                     selected=selected,best_epoch=best_epoch,seconds=round(time.monotonic()-tick,4))
            for k in ("uar","wa","macro_f1"):
                row["train_"+k],row["val_"+k]=tr[k],va[k]
            with (dest/"epochs.csv").open("a",encoding="utf-8",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=row)
                if epoch==1:
                    writer.writeheader()
                writer.writerow(row)
            rows.append(row)
            print(json.dumps(row),flush=True)
            if epoch-best_epoch>=10:
                break
        model.forward=compute
        ck=replay.cpu_tensor_file(dest/"best.pt")
        model.load_state_dict(ck["state_dict"],strict=True)
        selected=evaluate_b2_split(model,val,len(classes),replay.CPU,embed_source="backbone_embed",return_probabilities=True)
        if abs(selected["uar"]-best_uar)>1e-10:
            raise ValueError("Selected validation UAR did not reproduce")
        metrics={k:v for k,v in selected.items() if k not in ("labels","predictions","probabilities")}
        replay.save_json(dest/"val_metrics.json",metrics)
        write_classification_report(dest,metrics,classes,"Selected epoch, clean validation")
        replay.write_predictions(dest/"val_predictions.csv",val,range(len(val["labels"])),
                                 {spec:frozen.np.asarray(selected["probabilities"])})
        plot_epochs(dest,rows,best_epoch)
        summary=dict(best_epoch=best_epoch,best_val_uar=best_uar,best_val_nll=best_nll,epochs=epoch,
                     early_stopped=epoch<40,total_seconds=round(time.monotonic()-start,3),best_sha256=replay.digest(dest/"best.pt"))
        replay.save_json(dest/"fit_summary.json",summary)
        print(json.dumps(summary),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpora",nargs="+",choices=replay.CORPORA,default=list(replay.CORPORA))
    p.add_argument("--folds",nargs="+",type=int,choices=range(5),default=list(range(5)))
    p.add_argument("--architectures",nargs="+",choices=ARCHES,default=list(ARCHES))
    p.add_argument("--threads",type=int,default=3)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    for corpus in args.corpora:
        for fold in args.folds:
            data,source=open_data(corpus,fold)
            for spec in args.architectures:
                for seed in SEEDS:
                    fit(data,source,corpus,fold,spec,seed)
            del data
    (OUT/"code").mkdir(exist_ok=True)
    shutil.copyfile(__file__,OUT/"code"/Path(__file__).name)


if __name__=="__main__":
    main()
