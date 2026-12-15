"""Reproduce the CREMA-D fold-0 MAE-DFER spatial and temporal visual controls."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from avreplay_fixed_target import PUBLIC, ROOT, digest, read, write

OUT=ROOT/"results/CREMA_MAE_OCCLUSION_001"
ORIGINAL=ROOT/"scripts/crema_interpretability_batch.py"
YUNET=ROOT/"weights/face_detection_yunet_2023mar.onnx"
WEIGHT=ROOT/"results/B2_colab/visual_crema_v3_mae_dfer/fold0/fit/best.pt"
CODE=ROOT/"tmp/prepared_b2_pretrained.tar"
FIELDS=("v_mouth_mean_dp","v_eye_mean_dp","v_border_mean_dp","v_temp_top4_dp","v_temp_rand4_dp")


def source_function(name):
    tree=ast.parse(ORIGINAL.read_text(encoding="utf-8-sig"))
    node,=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name]
    space={"np":np,"Any":Any}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(ORIGINAL),"exec"),space)
    return space[name]


def roster():
    rows=[json.loads(line) for line in (PUBLIC/"full_validation/manifest.jsonl").read_bytes().splitlines()]
    with (ROOT/"results/CREMA-D/interpretability/full_val_f0_b1/sample_level_effects.csv").open(newline="",encoding="utf-8-sig") as file:
        old=list(csv.DictReader(file))
    if len(rows)!=1460 or [(r["sample_id"],int(r["true_label"])) for r in rows]!=[(r["sample_id"],int(r["true_label"])) for r in old]:
        raise ValueError("Historical visual panel and reconstructed fold are not aligned")
    return rows


def prepare(workbench):
    import cv2
    cv2.setNumThreads(1)
    raw=workbench.resolve()/"b2_raw/full_validation/cases"
    detector=cv2.FaceDetectorYN.create(str(YUNET),"",(224,224),.45,.3,5000)
    detect=source_function("detect_crop_landmarks_224")
    coords=[];ids=[];proofs=[]
    OUT.mkdir(parents=True,exist_ok=True)
    for row in roster():
        sid=row["sample_id"];prep=read(raw/sid/"input_receipt.json"); path=Path(prep["npz"])
        if prep["sample_id"]!=sid or prep["preparation"]!=row["preparation"] or digest(path)!=prep["rebuilt_npz_sha256"]:
            raise ValueError("Prepared media identity mismatch: "+sid)
        with np.load(path,allow_pickle=False) as z:
            frames=z["frames"]
            if frames.shape!=(16,224,224,3) or frames.dtype!=np.uint8 or not z["frame_mask"].all():
                raise ValueError("Unexpected crop or dropped frame: "+sid)
            if "face_landmarks_224" in z:
                lm=z["face_landmarks_224"].astype(np.float32)
                source="prepared"
            else:
                lm,_=detect(frames,detector); source="YuNet on prepared RGB"
        ids.append(sid);coords.append(lm)
        proofs.append(dict(id=sid,prepared_sha256=prep["rebuilt_npz_sha256"],landmark_source=source,
                           complete_landmark_frames=int(np.isfinite(lm).all(axis=(1,2)).sum())))
        if len(ids)%100==0 or len(ids)==1460:
            print("landmarks",len(ids),flush=True)
    np.savez_compressed(OUT/"landmarks.npz",ids=np.asarray(ids),landmarks=np.stack(coords))
    with (OUT/"landmark_sources.csv").open("w",encoding="utf-8",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=proofs[0]);w.writeheader();w.writerows(proofs)
    write(OUT/"preparation.json",dict(samples=len(ids),frames=16*len(ids),valid_detections=sum(r["complete_landmark_frames"] for r in proofs),
                                      zero_hit_clips=sum(r["complete_landmark_frames"]==0 for r in proofs),
                                      landmarks_sha256=digest(OUT/"landmarks.npz"),detector_sha256=digest(YUNET),
                                      manifest_sha256=digest(PUBLIC/"full_validation/manifest.jsonl"),opencv=cv2.__version__))


def build_masks():
    parts=("detect_crop_landmarks_224","_rect_mask_exact","_periphery_control_mask","build_landmark_spatial_masks")
    tree=ast.parse(ORIGINAL.read_text(encoding="utf-8-sig"))
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in parts]
    space={"np":np,"Any":Any}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(ORIGINAL),"exec"),space)
    prep=read(OUT/"preparation.json")
    if prep["landmarks_sha256"]!=digest(OUT/"landmarks.npz"):
        raise ValueError("Landmarks changed")
    template=np.empty((16,224,224,3),dtype=np.uint8)  # Only dimensions are used with supplied landmarks.
    archive=OUT/"spatial_masks.zip";temporary=archive.with_suffix(".writing")
    with np.load(OUT/"landmarks.npz",allow_pickle=False) as land, ZipFile(temporary,"w",compression=ZIP_DEFLATED,compresslevel=3) as bundle:
        coords=land["landmarks"]
        for i,sid in enumerate(land["ids"]):
            masks,meta=space["build_landmark_spatial_masks"](template,frame_landmarks_224=coords[i])
            if any(np.any(ms.sum(axis=(1,2))!=3456) for ms in masks.values()) or np.any(masks["border"] & (masks["mouth"]|masks["eye"])):
                raise ValueError("Invalid spatial masks: "+sid)
            planes=np.stack([masks[k] for k in ("mouth","eye","border")])
            bundle.writestr(str(sid),np.packbits(planes,axis=-1).tobytes())
    temporary.replace(archive)
    write(OUT/"mask_metadata.json",dict(shape=[3,16,224,224],order=["mouth","eye","border"],
          samples=len(coords),area_per_region_frame=3456,source_sha256=digest(ORIGINAL),
          landmarks_sha256=prep["landmarks_sha256"],archive_sha256=digest(archive)))


def run(workbench):
    raw=workbench.resolve()/"b2_raw"
    sys.path[:0]=[str(raw/"full_validation/rtx_runtime"),str(raw/"dependencies"),str(ROOT/"src"),str(PUBLIC)]
    import torch
    import crema_interpretability_batch as original
    from run_b2_raw_branch import load_visual
    from avemotion.train import autocast_context
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    device=torch.device("cuda")
    prep=read(OUT/"preparation.json")
    if prep["landmarks_sha256"]!=digest(OUT/"landmarks.npz") or digest(WEIGHT)!=read(WEIGHT.with_name("fit_summary.json"))["checkpoint_sha256"]:
        raise ValueError("Visual checkpoint/landmarks changed")
    rows=roster()
    with np.load(OUT/"landmarks.npz",allow_pickle=False) as land:
        if land["ids"].tolist()!=[r["sample_id"] for r in rows]:
            raise ValueError("Landmark and sample orders differ")
        landmarks=land["landmarks"]
    ck=torch.load(WEIGHT,weights_only=True,map_location="cpu",mmap=True)
    classes=ck["metadata"]["classes"]; model=load_visual(CODE,ck["metadata"]["config"]["model"],len(classes))
    model.load_state_dict(ck["state_dict"],strict=True); model.eval().to(device)
    del ck
    cache_path=ROOT/"results/CREMA-D/multimodal/ckpt6_tdqpoe_mae_crema/fold0/oof_stage1_cache.pt"
    cache=torch.load(cache_path,weights_only=True,map_location="cpu",mmap=True)
    if cache["fold"]!=0 or cache["classes"]!=classes or cache["val"]["sample_ids"]!=[r["sample_id"] for r in rows]:
        raise ValueError("Archived score identities differ")
    cached=cache["val"]["logits_v"].float().softmax(-1)
    rng=random.Random(2026)
    fill=np.rint(np.array(original.CLIP_MEAN)*255).astype(np.uint8)
    records=[]
    mask_info=read(OUT/"mask_metadata.json")
    if mask_info["archive_sha256"]!=digest(OUT/"spatial_masks.zip") or mask_info["source_sha256"]!=digest(ORIGINAL):
        raise ValueError("Mask archive identity differs")
    aux_sources=dict(checkpoint_sha256=digest(WEIGHT),encoder_archive_sha256=digest(CODE),
                     methods_source_sha256=digest(ORIGINAL),cache_sha256=digest(cache_path),
                     inputs=prep,precision="bf16 masked scores; fp32 clean replay",random_frame_seed=2026)
    write(OUT/"runtime.json",aux_sources)
    with torch.inference_mode(), ZipFile(OUT/"spatial_masks.zip") as packed:
        for offset in range(0,len(rows),16):
            batch=rows[offset:offset+16]
            for r in batch:
                # The original audio-window routine consumes one draw for a non-top
                # window before this same batch draws any random visual frames.
                rng.choice(range(int(r["audio_samples"])//4000-1))
            random_masks=[rng.sample(range(16),4) for _ in batch]
            batch_output=OUT/"batches"/f"{offset:04d}.json"
            if batch_output.exists():
                done=read(batch_output)
                if [x["sample_id"] for x in done]!=[r["sample_id"] for r in batch] or [x["rand4"] for x in done]!=random_masks:
                    raise ValueError("Cached batch identity mismatch")
                records.extend(done);continue
            frames=[];times=[];references=[];spatial=[];mask_meta=[]
            for j,r in enumerate(batch):
                sid=r["sample_id"];fdir=raw/"full_validation/cases"/sid
                receipt=read(fdir/"input_receipt.json")
                with np.load(receipt["npz"],allow_pickle=False) as clip:
                    frames.append(original._decode_npz_frames(clip,sid));times.append(clip["frame_times_s"].astype(np.float32))
                v=read(fdir/"visual.json")
                if (v["sample_id"]!=sid or v["classes"]!=classes or v["checkpoint_sha256"]!=aux_sources["checkpoint_sha256"]
                        or v["prepared_sha256"]!=receipt["rebuilt_npz_sha256"]):
                    raise ValueError("Clean visual source mismatch: "+sid)
                references.append(v["clean"]["probabilities"])
                bits=np.frombuffer(packed.read(sid),dtype=np.uint8).reshape((3,16,224,28))
                planes=np.unpackbits(bits,axis=-1).astype(bool)
                masks=dict(zip(("mouth","eye","border"),planes,strict=True))
                meta=dict(landmark_hit_rate=float(np.isfinite(landmarks[offset+j]).all(axis=(1,2)).mean()))
                if any(np.any(ms.sum(axis=(1,2))!=3456) for ms in masks.values()) or np.any(masks["border"] & (masks["mouth"]|masks["eye"])):
                    raise ValueError("Spatial area/overlap: "+sid)
                spatial.append(masks);mask_meta.append(meta)
            norm=torch.stack([original._visual_normalize_frames(fr) for fr in frames]).to(device)
            fm=torch.ones(norm.shape[:2],dtype=torch.bool,device=device)
            ft=torch.from_numpy(np.stack(times)).to(device)
            def forward(x,autocast):
                with autocast_context(device,autocast):
                    return model({"frames":x,"frame_mask":fm,"frame_times_s":ft})
            clean=forward(norm,"bf16")
            logits=clean["logits"].float().cpu();probs=logits.softmax(-1)
            fp32=forward(norm,"fp32")["logits"].float().cpu().softmax(-1)
            seq=clean["sequence"].float().cpu()
            if seq.shape[1]!=4:
                raise ValueError("Unexpected MAE-DFER token count")
            token_score=(seq-seq.mean(dim=1,keepdim=True)).norm(dim=-1)
            score=token_score.repeat_interleave(4,dim=1)
            ranked=score.topk(4,dim=1).indices.tolist()
            outputs={}
            for key,locations in (("v_temp_top4_dp",ranked),("v_temp_rand4_dp",random_masks)):
                altered=norm.clone()
                for j,loc in enumerate(locations):
                    altered[j,loc]=0.
                outputs[key]=forward(altered,"bf16")["logits"].float().cpu().softmax(-1)
            for region,key in (("mouth",FIELDS[0]),("eye",FIELDS[1]),("border",FIELDS[2])):
                altered=[]
                for f,masks in zip(frames,spatial,strict=True):
                    temp=f.copy();temp[masks[region]]=fill
                    altered.append(original._visual_normalize_frames(temp))
                outputs[key]=forward(torch.stack(altered).to(device),"bf16")["logits"].float().cpu().softmax(-1)
            done=[]
            for j,r in enumerate(batch):
                c=int(logits[j].argmax());hist=np.array(references[j])
                vals={k:float(probs[j,c]-outputs[k][j,c]) for k in FIELDS}
                done.append(dict(sample_id=r["sample_id"],speaker=r["speaker"],true_label=r["true_label"],
                                 visual_pred=c,fp32_pred=int(fp32[j].argmax()),reference_pred=int(hist.argmax()),
                                 cache_pred=int(cached[offset+j].argmax()),readout_probability=float(probs[j,c]),
                                 fp32_reference_max_error=float(np.max(abs(fp32[j].numpy()-hist))),
                                 bf16_reference_max_error=float(np.max(abs(probs[j].numpy()-hist))),
                                 v_landmark_hit_rate=mask_meta[j]["landmark_hit_rate"],v_mask_area_px=3456,
                                 ranked4=ranked[j],rand4=random_masks[j],
                                 clean_bf16_probabilities=probs[j].tolist(),clean_fp32_probabilities=fp32[j].tolist(),
                                 archived_clean_probabilities=hist.tolist(),cached_probabilities=cached[offset+j].tolist(),
                                 masked_probabilities={k:p[j].tolist() for k,p in outputs.items()},**vals))
            write(batch_output,done);records.extend(done)
            if offset%(16*5)==0 or len(records)==1460:
                print("visual inference",len(records),flush=True)
    columns=("sample_id","speaker","true_label","visual_pred","fp32_pred","reference_pred","cache_pred","readout_probability",
             "fp32_reference_max_error","bf16_reference_max_error","v_landmark_hit_rate","v_mask_area_px",*FIELDS)
    with (OUT/"sample_level_effects.csv").open("w",encoding="utf-8",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=columns,extrasaction="ignore");w.writeheader();w.writerows(records)
    stats=dict(n=len(records),actors=len({r["speaker"] for r in records}),precision=aux_sources["precision"],
               fp32_class_matches_reference=sum(r["fp32_pred"]==r["reference_pred"] for r in records),
               bf16_class_matches_reference=sum(r["visual_pred"]==r["reference_pred"] for r in records),
               fp32_class_matches_cache=sum(r["fp32_pred"]==r["cache_pred"] for r in records),
               maximum_fp32_probability_discrepancy=max(r["fp32_reference_max_error"] for r in records),
               maximum_bf16_probability_discrepancy=max(r["bf16_reference_max_error"] for r in records),
               inputs=prep,mean_probability_drop={k:float(np.mean([r[k] for r in records])) for k in FIELDS})
    write(OUT/"summary.json",stats);print(stats,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","masks","run"))
    parser.add_argument("--workbench",type=Path,required=True)
    args=parser.parse_args()
    if args.mode=="masks":
        build_masks()
    else:
        (prepare if args.mode=="prepare" else run)(args.workbench)
