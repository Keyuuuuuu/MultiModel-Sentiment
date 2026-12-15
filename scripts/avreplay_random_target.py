"""Uniformly sample one target per CREMA-D utterance and evaluate the frozen B2 readout."""
import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from zipfile import ZipFile

from avreplay_fixed_target import OUT as FIXED, PUBLIC, ROOT, digest, read, write

OUT = ROOT / "results/AVREPLAY_RANDOM_TARGET_001"
SEED = 20261206
OPS = ["zero"]+[f"noise_{k}" for k in range(2026,2031)]


def pick(row):
    sid=row["sample_id"]
    score=row["scores"]
    starts,rms=score["starts"],score["rms"]
    seed=int.from_bytes(hashlib.sha256(f"AVREPLAY_RANDOM_TARGET_001:{SEED}:{sid}".encode("ascii")).digest(),"big")
    target=random.Random(seed).randrange(len(starts))
    control=min((i for i in range(len(starts)) if i!=target),key=lambda i:abs(rms[i]-rms[target]))
    return starts[target],starts[control]


def prepare():
    if not (FIXED/"summary.json").is_file():
        raise ValueError("Fixed-class reference not yet complete")
    manifest=[json.loads(line) for line in (PUBLIC/"full_validation/manifest.jsonl").read_bytes().splitlines()]
    with (PUBLIC/"b2_self_selection/aggregate/paired_effects.csv").open(encoding="utf-8-sig",newline="") as stream:
        old={r["id"]:r for r in csv.DictReader(stream)}
    selections=[]
    for row in manifest:
        sid=row["sample_id"]
        rec=read(FIXED/"cases"/(sid+".json"))
        start,match=pick(rec)
        known={int(round(float(old[sid]["b1_"+side+"_start_s"])*16000)) for side in ("top","match")}
        for arm in ("windows","fusion_windows"):
            known.update(rec[arm][side]["start_sample"] for side in ("top","match"))
        n=len(rec["scores"]["starts"])
        selections.append(dict(id=sid,actor=row["speaker"],fixed_index=row["fixed_class_index"],
                               candidates=n,prior_windows=len(known),random_start=start,control_start=match,
                               original_rms_known_top=start in known,original_rms_known_control=match in known))
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"selection.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=selections[0]);writer.writeheader();writer.writerows(selections)
    coverage=dict(n=len(selections),seed=SEED,draws_per_utterance=1,minimum_windows=min(r["candidates"] for r in selections),
                  maximum_windows=max(r["candidates"] for r in selections),
                  candidate_windows=sum(r["candidates"] for r in selections),archived_unique_windows=sum(r["prior_windows"] for r in selections),
                  utterances_with_missing_candidates=sum(r["prior_windows"]<r["candidates"] for r in selections),
                  selected_windows_previously_scorable=sum(r["original_rms_known_top"]+r["original_rms_known_control"] for r in selections),
                  selection_sha256=digest(OUT/"selection.csv"))
    write(OUT/"coverage.json",coverage)
    print(coverage,flush=True)


def conditions_for(model,wave,start,control):
    import numpy as np
    windows={}
    for role,addr in (("top",start),("match",control)):
        windows[role]=dict(start_sample=addr,end_sample=addr+4000,
                           rms=float(np.sqrt(np.mean(wave[addr:addr+4000]**2))))
    from engine import legacy
    return legacy.inputs(wave,windows,model.normalize,model.modify)


def run(args):
    import gc
    raw=args.workbench.resolve()/"b2_raw"
    sys.path[:0]=[str(raw/"full_validation/rtx_runtime"),str(raw/"dependencies"),str(raw/"b2_self_selection")]
    import numpy as np
    import torch
    from engine import Engine,wave_hash
    from run_full_validation import input_receipt

    start_time=time.perf_counter()
    model=Engine(ROOT,device=args.device)
    cov=read(OUT/"coverage.json")
    if cov["selection_sha256"]!=digest(OUT/"selection.csv"):
        raise ValueError("Frozen random selection changed")
    with (OUT/"selection.csv").open(encoding="utf-8",newline="") as stream:
        selected={r["id"]:r for r in csv.DictReader(stream)}
    if len(model.rows)!=len(selected) or len(selected)!=1460:
        raise ValueError("Roster mismatch")
    stamp=dict(study="AVREPLAY_RANDOM_TARGET_001",seed=SEED,device=args.device,
               runner_sha256=digest(Path(__file__)),selection_sha256=cov["selection_sha256"],audio_sha256=model.audio_sha,
               fusion_sha256=model.head_sha,visual_sha256=model.visual_sha,windows_per_utterance=1,noise_seeds=list(range(2026,2031)))
    if (OUT/"runtime.json").exists() and read(OUT/"runtime.json")!=stamp:
        raise ValueError("Configuration differs from the original random-draw run")
    write(OUT/"runtime.json",stamp)
    with ZipFile(PUBLIC/"b2_self_selection/selection_readbacks.zip") as archive, torch.inference_mode():
        for i,row in enumerate(model.rows):
            sid=row["sample_id"]
            out=OUT/"cases"/(sid+".json")
            if not out.exists():
                selection=selected[sid]
                tar,ctl=int(selection["random_start"]),int(selection["control_start"])
                fixed=read(FIXED/"cases"/(sid+".json"))
                if pick(fixed)!=(tar,ctl) or fixed["fixed_index"]!=row["fixed_class_index"]:
                    raise ValueError("Random pair/class mismatch: "+sid)
                b2=json.loads(archive.read("cases/"+sid+".json"))
                if b2["checkpoint_sha256"]!=model.head_sha or b2["audio_checkpoint_sha256"]!=model.audio_sha:
                    raise ValueError("Parent model mismatch: "+sid)
                case=raw/"full_validation/cases"/sid
                oldfusion=read(case/"fusion.json"); oldaudio=read(case/"audio.json")
                if digest(case/"fusion.json")!=b2["b1_fusion_sha256"] or digest(case/"audio.json")!=oldfusion["stage1_artifacts_sha256"]["audio"]:
                    raise ValueError("Parent source mismatch: "+sid)
                prior={c["input_sha256"]:(c["probabilities"],"fixed_class_speech") for c in fixed["audio"].values()}
                for c in b2["conditions"].values():
                    prior.setdefault(c["input_sha256"],(c["learnable_probs"],"AVREPLAY-007"))
                for name,c in oldaudio["conditions"].items():
                    prior.setdefault(c["input_sha256"],(oldfusion["conditions"][name]["learnable_probs"],"AVREPLAY-006"))
                _,npz=input_receipt(row)
                with np.load(npz,allow_pickle=False) as data:
                    wave=data["audio"].astype(np.float32)
                v=read(case/"visual.json")
                if digest(case/"visual.json")!=b2["visual_output_sha256"]:
                    raise ValueError("Visual feature mismatch: "+sid)
                vision=tuple(torch.tensor(v["clean"][k],dtype=torch.float32).reshape(1,-1) for k in ("logits","backbone_embed"))
                results={}
                for pair in conditions_for(model,wave,tar,ctl):
                    todo=[]
                    for name,signal,metadata in pair:
                        key=wave_hash(signal)
                        results[name]={**metadata,"input_sha256":key}
                        if key in prior:
                            probs,source=prior[key]
                            results[name].update(probabilities=probs,source=source)
                        else:
                            if name=="clean":
                                raise ValueError("Original waveform mismatch: "+sid)
                            todo.append((name,signal))
                    if todo:
                        batch=torch.from_numpy(np.stack([x for k,x in todo])).to(args.device)
                        values=model.fused(batch,vision)[0].softmax(-1).tolist()
                        for (name,_),p in zip(todo,values,strict=True):
                            results[name].update(probabilities=p,source="random_target_forward")
                write(out,dict(id=sid,actor=row["speaker"],fixed_index=row["fixed_class_index"],top=tar,match=ctl,conditions=results))
            if (i+1)%25==0 or i in (0,1459):
                status=dict(completed=i+1,total=len(model.rows),seconds=round(time.perf_counter()-start_time,1),id=sid)
                write(OUT/"progress.json",status);print(status,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","run"))
    parser.add_argument("--workbench",type=Path)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args=parser.parse_args()
    if args.mode=="prepare":
        prepare()
    else:
        run(args)
