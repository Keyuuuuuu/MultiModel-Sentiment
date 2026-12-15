"""Recompute speech-branch gradients for the same fixed class as the B2 selector."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "analysis/interpretability/emotion_universe/b2_raw"
OUT = ROOT / "results/AVREPLAY_FIXED_TARGET_001"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def run(args):
    raw = args.workbench.resolve() / "b2_raw"
    sys.path[:0] = [str(raw/"full_validation"/"rtx_runtime"), str(raw/"dependencies"),
                    str(raw/"b2_self_selection")]
    import numpy as np
    import torch
    from engine import Engine, legacy, wave_hash
    from run_full_validation import input_receipt

    start = time.perf_counter()
    model = Engine(ROOT, device=args.device)
    installed = digest(PUBLIC/"b2_self_selection/engine.py")
    if installed != digest(raw/"b2_self_selection/engine.py"):
        raise ValueError("Historical engine differs from the published version")
    archive_path = PUBLIC/"b2_self_selection/selection_readbacks.zip"
    identity = {"experiment":"AVREPLAY_FIXED_TARGET_001", "runner_sha256":digest(Path(__file__)),
                "manifest_sha256":digest(PUBLIC/"full_validation/manifest.jsonl"), "device":args.device,
                "audio_sha256":model.audio_sha, "visual_sha256":model.visual_sha,
                "fusion_sha256":model.head_sha, "archive_sha256":digest(archive_path)}
    if len(model.rows) != 1460 or len({r["speaker"] for r in model.rows}) != 18:
        raise ValueError("Unexpected validation roster")
    old_meta = OUT/"inputs.json"
    if old_meta.exists() and read(old_meta) != identity:
        raise ValueError("Output directory belongs to another configuration")
    write(old_meta, identity)
    with ZipFile(archive_path) as archive:
        for i,row in enumerate(model.rows):
            sid = row["sample_id"]
            idx = row["fixed_class_index"]
            path = OUT/"cases"/(sid+".json")
            if not path.exists():
                b2 = json.loads(archive.read("cases/"+sid+".json"))
                receipt, npz = input_receipt(row)
                case_dir = raw/"full_validation/cases"/sid
                v = read(case_dir/"visual.json")
                if not (v["sample_id"] == b2["sample_id"] == sid and
                        v["prepared_sha256"] == receipt["rebuilt_npz_sha256"] == b2["prepared_sha256"] and
                        b2["fixed_class_index"] == idx and b2["fixed_class"] == row["fixed_class"] and
                        b2["audio_checkpoint_sha256"] == model.audio_sha and b2["checkpoint_sha256"] == model.head_sha and
                        digest(case_dir/"visual.json") == b2["visual_output_sha256"]):
                    raise ValueError("Misaligned input: "+sid)
                with np.load(npz, allow_pickle=False) as data:
                    wave = data["audio"].astype(np.float32)
                clean = model.normalize(wave)
                clean_hash = wave_hash(clean)
                if clean_hash != b2["conditions"]["clean"]["input_sha256"]:
                    raise ValueError("Clean waveform mismatch: "+sid)
                vision = tuple(torch.tensor(v["clean"][k], dtype=torch.float32).reshape(1,-1)
                               for k in ("logits","backbone_embed"))
                x = torch.from_numpy(clean).unsqueeze(0).to(args.device).requires_grad_()
                fused, logits, _ = model.fused(x, vision, analysis=True)
                g, = torch.autograd.grad(logits[0,idx], x)
                grad = g[0].detach().cpu().numpy()
                fresh = fused.detach().softmax(-1)[0].tolist()
                fixed_top = int(logits.detach().argmax(-1).item())
                del x, fused, logits, g, _
                if not np.isfinite(grad).all() or not np.any(grad):
                    raise ValueError("Invalid fixed-target gradient: "+sid)
                max_error = max(abs(a-b) for a,b in zip(fresh,b2["conditions"]["clean"]["learnable_probs"], strict=True))
                if max_error > 2e-5:
                    raise ValueError(f"{sid}: clean readout drift {max_error}")
                windows, scores = model.window_record(wave, grad, None)
                # Identical interventions on this utterance share the frozen video and trained head.
                prior = {c["input_sha256"]:(c["learnable_probs"],"AVREPLAY-007") for c in b2["conditions"].values()}
                historical = read(case_dir/"fusion.json")
                audio = read(case_dir/"audio.json")
                if digest(case_dir/"fusion.json") != b2["b1_fusion_sha256"] or digest(case_dir/"audio.json") != historical["stage1_artifacts_sha256"]["audio"]:
                    raise ValueError("Prior intervention source differs: "+sid)
                for name,c in audio["conditions"].items():
                    prior.setdefault(c["input_sha256"], (historical["conditions"][name]["learnable_probs"],"AVREPLAY-006"))
                conditions = {}
                for group in legacy.inputs(wave, windows, model.normalize, model.modify):
                    todo = []
                    for name,signal,metadata in group:
                        key = wave_hash(signal)
                        conditions[name] = {**metadata,"input_sha256":key}
                        if key in prior:
                            probs,source = prior[key]
                            conditions[name].update(probabilities=probs,source=source)
                        else:
                            todo.append((name,signal))
                    if todo:
                        with torch.inference_mode():
                            batch = torch.from_numpy(np.stack([s for n,s in todo])).to(args.device)
                            result = model.fused(batch, vision)[0].softmax(-1).tolist()
                        for (name,_),p in zip(todo,result,strict=True):
                            conditions[name].update(probabilities=p,source="fixed_target_forward")
                write(path,dict(sample_id=sid,actor=row["speaker"],fixed_index=idx,
                                audio_argmax=fixed_top,archived_audio_argmax=row["historical_audio_class_index"],
                                windows=windows,scores=scores,clean_max_error=max_error,
                                audio=conditions,foundation_class=b2["fixed_class"],
                                fusion_windows=b2["windows"],fusion={k:v["learnable_probs"] for k,v in b2["conditions"].items()}))
            if (i+1)%25 == 0 or i in (0,1,1459):
                state=dict(completed=i+1,total=len(model.rows),seconds=round(time.perf_counter()-start,1),sample=sid)
                write(OUT/"progress.json",state)
                print(state,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbench",type=Path,required=True)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    run(parser.parse_args())
