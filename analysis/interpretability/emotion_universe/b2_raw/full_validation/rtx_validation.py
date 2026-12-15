"""Compare FP32 devices on existing CREMA-D rows and execute the gated local handoff."""
import argparse
import contextlib
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
import uuid

import numpy as np

import run_full_validation as base
from prepare_full_validation import HERE, read, write, sha256

PILOT = ("1015_WSI_HAP_XX", "1012_ITS_HAP_XX", "1020_TIE_SAD_XX", "1020_IEO_SAD_LO")
OUT = HERE / "rtx_comparison"
LIMIT = 2e-5
OPS = ("zero", *(f"noise_{s}" for s in base.SEEDS))
REAL_CASES = HERE / "cases"


def inputs(wave, windows, normal, modify):
    yield [("clean", normal(wave), {"mode": "clean"})]
    zeros = []
    for key in ("top", "match"):
        w = windows[key]
        z = modify(wave, (w["start_sample"], w["end_sample"]), "prenorm_zero", base.SEEDS[0])
        zeros.append((f"zero_{key}", z, {"mode": "prenorm_zero", "window": key, "replacement_window_rms": 0.0}))
    yield zeros
    for seed in base.SEEDS:
        yield [(f"noise_{seed}_{name}", x, note) for name, x, note in base.noise_pair(wave, windows, modify, seed)]


@contextlib.contextmanager
def write_to(folder):
    original = base.folder
    base.folder = lambda row: folder / row["sample_id"]
    try:
        yield
    finally:
        base.folder = original


def collect(device):
    gc.collect()
    if device == "cuda":
        base.torch.cuda.empty_cache()


def sync(device):
    if device == "cuda":
        base.torch.cuda.synchronize()


def inference(repo, rows, classes, val, device, dest, evidence=None):
    """No reused output, including for accepted inputs: this is an actual fresh replay."""
    t = base.torch
    timing = {"audio_seconds": 0., "visual_seconds": 0., "fusion_seconds": 0.}
    for row in rows:
        source = REAL_CASES / row["sample_id"] / "input_receipt.json"
        target = dest / row["sample_id"] / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and sha256(source) != sha256(target):
            raise ValueError(f"Staging input has changed: {source}")
        shutil.copyfile(source, target)
    storage = {}
    for branch in ("audio", "visual"):
        ckpt, digest = base.fit_checkpoint(repo, branch)
        storage[branch] = {"checkpoint": ckpt, "checkpoint_sha256": digest, "classes": classes,
                           "split": "fold0_val", "precision": device + "_fp32"}
        if device == "cuda":
            storage[branch].update(gpu_model=t.cuda.get_device_name(), tf32=False)
            if evidence:
                storage[branch]["device_comparison_sha256"] = evidence
    normal, modify = base.original.legacy_operators(repo / base.original.LEGACY)
    with t.inference_mode(), write_to(dest):
        model = base.original.load_frozen_audio(repo, classes).to(device)
        for row in rows:
            receipt, path = base.input_receipt(row)
            with np.load(path, allow_pickle=False) as prepared:
                wave = prepared["audio"].astype(np.float32)
            result = {}
            for batch in inputs(wave, receipt["windows"], normal, modify):
                sync(device)
                start = time.perf_counter()
                audio = t.from_numpy(np.stack([a for _, a, _ in batch])).to(device)
                out = model({"audio": audio, "audio_mask": t.ones_like(audio, dtype=t.bool)})
                logits = out["logits"].float().cpu()
                probs = logits.softmax(-1)
                embed = out["backbone_embed"].float().cpu()
                sync(device)
                timing["audio_seconds"] += time.perf_counter() - start
                for i, (name, wave_in, note) in enumerate(batch):
                    result[name] = {**note, "input_sha256": hashlib.sha256(wave_in.tobytes()).hexdigest(),
                                    "logits": logits[i].tolist(), "probabilities": probs[i].tolist(),
                                    "sequence_shape": list(out["sequence"][i].shape), "backbone_embed": embed[i].tolist()}
                del out
            write(base.folder(row) / "audio.json", {**storage["audio"], "sample_id": row["sample_id"],
                  "prepared_sha256": receipt["rebuilt_npz_sha256"], "windows": receipt["windows"],
                  "reused_conditions": [], "conditions": result})
        del model
        collect(device)
        state = t.load(repo / storage["visual"]["checkpoint"], map_location="cpu", weights_only=True, mmap=True)
        if state["metadata"]["classes"] != classes:
            raise ValueError("Visual class order changed")
        model = base.load_visual(repo / base.ARCHIVE, state["metadata"]["config"]["model"], len(classes))
        model.load_state_dict(state["state_dict"], strict=True, assign=True)
        model.eval().to(device)
        del state
        for row in rows:
            receipt, path = base.input_receipt(row)
            batch = base.input_batch(path, "visual")
            sync(device)
            start = time.perf_counter()
            out = model({k: v.to(device) for k, v in batch.items()})
            logits = out["logits"][0].float().cpu()
            embed = out["backbone_embed"][0].float().cpu()
            sync(device)
            timing["visual_seconds"] += time.perf_counter() - start
            write(base.folder(row) / "visual.json", {**storage["visual"], "sample_id": row["sample_id"],
                  "prepared_sha256": receipt["rebuilt_npz_sha256"], "reused": False,
                  "clean": {"logits": logits.tolist(), "probabilities": logits.softmax(-1).tolist(),
                            "sequence_shape": list(out["sequence"][0].shape), "backbone_embed": embed.tolist()}})
            del out
        del model
        collect(device)
        start = time.perf_counter()
        base.fuse_stage(repo, rows, val, classes)
        timing["fusion_seconds"] = time.perf_counter() - start
    return timing


def runtime(repo, device):
    sys.path.insert(0, str(repo / "src"))
    base.load_runtime()
    t = base.torch
    t.set_num_threads(2)
    if device == "cuda" and (not t.cuda.is_available() or "3060" not in t.cuda.get_device_name()):
        raise RuntimeError("Local RTX 3060 is required")
    t.set_float32_matmul_precision("highest")
    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cudnn.allow_tf32 = False
    t.backends.cudnn.benchmark = False
    cache = t.load(repo / base.CACHE, map_location="cpu", weights_only=True, mmap=True)
    rows = base.load_manifest(HERE / "manifest.jsonl")
    if (cache["fold"] != 0 or cache["val"]["sample_ids"] != [r["sample_id"] for r in rows]
            or any(r["fixed_class"] != cache["classes"][r["fixed_class_index"]] for r in rows)):
        raise ValueError("Frozen validation data/class order changed")
    return cache["classes"], cache["val"], rows


def margins(result, index):
    p = {k: v["learnable_probs"][index] for k, v in result["conditions"].items()}
    return {op: p[op + "_top"] - p[op + "_match"] for op in OPS}


def run_pilot(repo, device):
    classes, val, manifest = runtime(repo, device)
    selection = {r["sample_id"]: r for r in manifest}
    rows = [selection[sid] for sid in PILOT]
    for row in rows:
        if not base.completed_fusion(row):
            raise ValueError(f"Pilot needs accepted reference for {row['sample_id']}")
    name = device + "_" + uuid.uuid4().hex[:12]
    folder = OUT / name
    start = time.perf_counter()
    measured = inference(repo, rows, classes, val, device, folder)
    seconds = time.perf_counter() - start
    info = {"device": device, "gpu_name": base.torch.cuda.get_device_name() if device == "cuda" else None,
            "torch": str(base.torch.__version__), "cuda_build": base.torch.version.cuda,
            "time": datetime.now(timezone.utc).isoformat(), "tf32": False,
            "folder": name, "samples": list(PILOT), "conditions_per_sample": 13, "fp32": True,
            "seconds": seconds, "forward_seconds": sum(measured.values()), "stage_seconds": measured,
            "source_sha256": sha256(Path(__file__))}
    write(folder / "timing.json", info)
    write(OUT / ("latest_" + device + ".json"), info)
    print(json.dumps(info), flush=True)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("pilot", "benchmark", "compare", "remaining"))
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--batch-size", type=int, default=24)
    args = p.parse_args()
    repo = args.repo.resolve()
    if args.mode == "pilot":
        run_pilot(repo, args.device)
    elif args.mode == "benchmark":
        run_pilot(repo, "cpu")
        run_pilot(repo, "cuda")
        from rtx_handoff import compare
        compare()
    else:
        from rtx_handoff import compare, remaining
        if args.mode == "compare":
            compare()
        else:
            remaining(repo, args.batch_size)


if __name__ == "__main__":
    main()
