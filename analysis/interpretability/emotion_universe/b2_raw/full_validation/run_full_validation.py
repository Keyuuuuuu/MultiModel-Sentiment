"""Resume actual CREMA-D B2 validation audio controls from verified paired inputs."""

import argparse
from fnmatch import fnmatchcase
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from prepare_full_validation import HERE, RAW, load_manifest, read, select_rows, sha256, write

sys.path[:0] = [str(RAW), str(RAW / "1020"), str(RAW / "expanded"), str(RAW.parent)]

SEEDS = (2026, 2027, 2028, 2029, 2030)
CONDITIONS = ("clean", "zero_top", "zero_match", *(f"noise_{seed}_{win}" for seed in SEEDS for win in ("top", "match")))


def load_runtime():
    """Keep the sequential parent process lightweight while children use the models."""
    global torch, original, CACHE, CHECKPOINT, eval_same_length, existing_case, noise_pair
    global run_bounded, ARCHIVE, CHECKPOINTS, input_batch, load_visual
    import torch
    import run_audio_interventions as original
    from build_b2 import CACHE, CHECKPOINT
    from run_audio_expanded import eval_same_length, existing_case, noise_pair
    from run_b2_audio_bounded import run_bounded
    from run_b2_raw_branch import ARCHIVE, CHECKPOINTS, input_batch, load_visual


def folder(row):
    return HERE / "cases" / row["sample_id"]


def input_receipt(row):
    receipt = read(folder(row) / "input_receipt.json")
    path = Path(receipt["npz"])
    if (
        receipt["sample_id"] != row["sample_id"] or receipt["split"] != "fold0_val"
        or receipt["fixed_class_index"] != row["fixed_class_index"]
        or receipt["preparation"] != row["preparation"]
        or receipt["windows"]["duration_samples"] != 4000
        or sha256(path) != receipt["rebuilt_npz_sha256"]
    ):
        raise ValueError(f"{row['sample_id']}: prepared input does not match frozen plan")
    return receipt, path


def completed_fusion(row):
    case = folder(row)
    result_path = case / "fusion.json"
    if not result_path.is_file():
        return False
    receipt, _ = input_receipt(row)
    result = read(result_path)
    if (
        result["sample_id"] != receipt["sample_id"] or result["split"] != receipt["split"]
        or result["fixed_class"] != receipt["fixed_class"] or result["windows"] != receipt["windows"]
        or result["prepared_sha256"] != receipt["rebuilt_npz_sha256"]
        or set(result["conditions"]) != set(CONDITIONS)
        or result["uses_actual_raw_visual_without_substitution"] is not True
        or any(sha256(case / f"{kind}.json") != result["stage1_artifacts_sha256"][kind] for kind in ("audio", "visual"))
    ):
        raise ValueError(f"{row['sample_id']}: existing fusion no longer matches input and branch outputs")
    return True


def fit_checkpoint(repo, branch):
    path = Path(CHECKPOINTS[branch])
    digest = sha256(repo / path)
    if digest != read(repo / path.with_name("fit_summary.json"))["checkpoint_sha256"]:
        raise ValueError(f"{branch}: wrong trained checkpoint")
    return path.as_posix(), digest


def prior_audio(row, receipt, weights_sha):
    sid = row["sample_id"]
    source = RAW / "expanded" / sid / "multiseed_audio.json"
    if not source.is_file():
        return {}
    previous = read(source)
    prior = read(existing_case(RAW, sid)[1])
    if any(data["sample_id"] != sid or data["input"]["rebuilt_npz_sha256"] != receipt["rebuilt_npz_sha256"]
           or data["checkpoint_sha256"] != weights_sha for data in (previous, prior)):
        return {}
    result = {"clean": prior["conditions"]["clean"]}
    for win in ("top", "match"):
        old = previous["windows"][win]
        new = receipt["windows"][win]
        if [old[k] for k in ("start_sample", "end_sample")] != [new[k] for k in ("start_sample", "end_sample")]:
            continue
        result[f"zero_{win}"] = prior["conditions"][f"audio_zero_{win}"]
        for seed in SEEDS:
            result[f"noise_{seed}_{win}"] = previous["seeds"][str(seed)][win]
    return result


def audio_stage(repo, rows, classes):
    checkpoint, weights_sha = fit_checkpoint(repo, "audio")
    normalize, operator = original.legacy_operators(repo / original.LEGACY)
    model = None
    for row in rows:
        sid, fixed = row["sample_id"], row["fixed_class"]
        receipt, path = input_receipt(row)
        windows = receipt["windows"]
        dest = folder(row) / "audio.json"
        identity = {
            "sample_id": sid, "split": "fold0_val", "classes": classes,
            "checkpoint": checkpoint, "checkpoint_sha256": weights_sha,
            "prepared_sha256": receipt["rebuilt_npz_sha256"], "windows": windows, "precision": "cpu_fp32",
        }
        if dest.is_file():
            partial = read(dest)
            if any(partial[key] != value for key, value in identity.items()):
                raise ValueError(f"{sid}: partial audio result identity changed")
            completed, reused = partial["conditions"], partial["reused_conditions"]
        else:
            completed = prior_audio(row, receipt, weights_sha)
            reused = sorted(completed)
        with np.load(path, allow_pickle=False) as data:
            wave = data["audio"].astype(np.float32)
        pairs = [[("clean", normalize(wave), {"mode": "clean"})]]
        zeros = []
        for win in ("top", "match"):
            start, end = (windows[win][key] for key in ("start_sample", "end_sample"))
            zeros.append((f"zero_{win}", operator(wave, (start, end), "prenorm_zero", SEEDS[0]),
                          {"mode": "prenorm_zero", "window": win, "replacement_window_rms": 0.0}))
        pairs.append(zeros)
        pairs.extend([(f"noise_{seed}_{win}", values, note) for win, values, note in noise_pair(wave, windows, operator, seed)]
                     for seed in SEEDS)
        expected = {name: hashlib.sha256(values.tobytes()).hexdigest() for pair in pairs for name, values, _ in pair}
        if any(result["input_sha256"] != expected.get(name) for name, result in completed.items()):
            raise ValueError(f"{sid}: replay input digest differs from a saved intervention")
        if set(CONDITIONS) != set(completed):
            if model is None:
                model = original.load_frozen_audio(repo, classes)
            for pair in pairs:
                remaining = [query for query in pair if query[0] not in completed]
                if remaining:
                    completed.update(eval_same_length(model, remaining, classes, fixed))
                    write(dest, {**identity, "conditions": completed, "reused_conditions": reused})
        write(dest, {**identity, "conditions": completed, "reused_conditions": reused})
        print(f"{sid}: actual audio {len(completed)} conditions, reused {len(reused)}", flush=True)


def prior_visual(row, receipt, classes):
    sid = row["sample_id"]
    old_input, _ = existing_case(RAW, sid)
    path = old_input.parent / "mae_cpu_raw.json"
    if not path.is_file():
        return None
    old = read(path)
    if (
        old["sample_id"] != sid or old["split"] != "fold0_val" or old["classes"] != classes
        or old["checkpoint"] != CHECKPOINTS["visual"] or old["precision"] != "cpu_fp32"
        or old["preparation"]["rebuilt_npz_sha256"] != receipt["rebuilt_npz_sha256"]
    ):
        return None
    return {key: old["full"][key] for key in ("logits", "probabilities", "backbone_embed", "sequence_shape")}


def visual_stage(repo, rows, classes):
    checkpoint, weights_sha = fit_checkpoint(repo, "visual")
    model = None
    for row in rows:
        sid = row["sample_id"]
        receipt, path = input_receipt(row)
        dest = folder(row) / "visual.json"
        identity = {
            "sample_id": sid, "split": "fold0_val", "classes": classes,
            "checkpoint": checkpoint, "checkpoint_sha256": weights_sha,
            "prepared_sha256": receipt["rebuilt_npz_sha256"], "precision": "cpu_fp32",
        }
        if dest.is_file():
            previous = read(dest)
            if any(previous[k] != value for k, value in identity.items()):
                raise ValueError(f"{sid}: existing visual output identity changed")
            continue
        clean = prior_visual(row, receipt, classes)
        reused = clean is not None
        if clean is None:
            if model is None:
                state = torch.load(repo / checkpoint, map_location="cpu", weights_only=True, mmap=True)
                if state["metadata"]["classes"] != classes:
                    raise ValueError("MAE-DFER checkpoint has a different class order")
                model = load_visual(repo / ARCHIVE, state["metadata"]["config"]["model"], len(classes))
                model.load_state_dict(state["state_dict"], strict=True, assign=True)
                model.eval()
                del state
            output = model(input_batch(path, "visual"))
            logits = output["logits"][0].float()
            clean = {"logits": logits.tolist(), "probabilities": logits.softmax(-1).tolist(),
                     "backbone_embed": output["backbone_embed"][0].float().tolist(),
                     "sequence_shape": list(output["sequence"][0].shape)}
        write(dest, {**identity, "clean": clean, "reused": reused})
        print(f"{sid}: actual raw-input MAE clean, reused={reused}", flush=True)


def fuse_stage(repo, rows, val, classes):
    from avemotion.dynamic_oof_fusion import build_stage2_oof_model

    checkpoint_sha = sha256(repo / CHECKPOINT)
    if checkpoint_sha != read(repo / CHECKPOINT.with_name("fit_summary.json"))["checkpoint_sha256"]:
        raise ValueError("Stage2 checkpoint differs from official fit record")
    state = torch.load(repo / CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)
    model = build_stage2_oof_model(state["arch"], audio_dim=state["audio_dim"], visual_dim=state["visual_dim"],
                                  num_classes=state["num_classes"], **state["config"]).eval()
    model.load_state_dict(state["state_dict"], strict=True)
    for row in rows:
        sid = row["sample_id"]
        receipt, _ = input_receipt(row)
        audio = read(folder(row) / "audio.json")
        visual = read(folder(row) / "visual.json")
        if (set(CONDITIONS) != set(audio["conditions"]) or audio["windows"] != receipt["windows"]
                or any(data["sample_id"] != sid or data["classes"] != classes or data["prepared_sha256"] != receipt["rebuilt_npz_sha256"]
                       or not fnmatchcase(data["checkpoint"], state[f"{branch}_ckpt"])
                       for branch, data in (("audio", audio), ("visual", visual)))):
            raise ValueError(f"{sid}: actual inputs do not match fusion scope")
        n = len(CONDITIONS)
        values = [audio["conditions"][key] for key in CONDITIONS]
        la = torch.tensor([value["logits"] for value in values])
        lv = torch.tensor([visual["clean"]["logits"]]).expand(n, -1)
        raw = {"logits_a": la, "logits_v": lv,
               "penult_a": torch.tensor([value["backbone_embed"] for value in values]),
               "penult_v": torch.tensor([visual["clean"]["backbone_embed"]]).expand(n, -1)}
        probs = model(raw)["logits"].float().softmax(-1)
        torch.testing.assert_close(la.softmax(-1), torch.tensor([value["probabilities"] for value in values]), atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(lv[0].softmax(-1), torch.tensor(visual["clean"]["probabilities"]), atol=2e-6, rtol=2e-6)
        idx = val["sample_ids"].index(sid)
        cached = model({"logits_a": val["logits_a"][idx:idx + 1], "logits_v": val["logits_v"][idx:idx + 1],
                        "penult_a": val["backbone_a"][idx:idx + 1], "penult_v": val["backbone_v"][idx:idx + 1]})["logits"][0].softmax(-1)
        fixed = row["fixed_class_index"]
        drops = {key: float(probs[0, fixed] - probs[i, fixed]) for i, key in enumerate(CONDITIONS)}
        write(folder(row) / "fusion.json", {
            "sample_id": sid, "split": "fold0_val", "classes": classes, "fixed_class": classes[fixed],
            "fixed_class_source": "Archived full-val B1 l_pred",
            "checkpoint": CHECKPOINT.as_posix(), "checkpoint_sha256": checkpoint_sha,
            "prepared_sha256": receipt["rebuilt_npz_sha256"], "windows": receipt["windows"],
            "conditions": {key: {"learnable_probs": probs[i].tolist(), "fixed_class_drop": drops[key]}
                           for i, key in enumerate(CONDITIONS)},
            "absolute_clean_probability_error_vs_cached": float((probs[0] - cached).abs().max()),
            "clean_argmax_same_as_cached": bool(probs[0].argmax() == cached.argmax()),
            "uses_actual_raw_visual_without_substitution": True,
            "stage1_artifacts_sha256": {kind: sha256(folder(row) / f"{kind}.json") for kind in ("audio", "visual")},
        })
        print(f"{sid}: fused {n} actual controls, abs clean cache error={float((probs[0] - cached).abs().max()):.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audio", "visual", "fuse", "batch"))
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path, default=HERE / "manifest.jsonl")
    parser.add_argument("--case", action="append")
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo / "src"))
    manifest = load_manifest(args.manifest)
    candidates = select_rows(manifest, args.case, len(manifest))
    rows = []
    for row in candidates:
        if (folder(row) / "input_receipt.json").is_file() and not completed_fusion(row):
            rows.append(row)
            if len(rows) == args.limit:
                break
    if not rows:
        raise ValueError("No eligible yet-unfused cases have verified input receipts")
    if args.stage == "batch":
        selection = [str(arg) for row in rows for arg in ("--case", row["sample_id"])]
        for stage in ("audio", "visual", "fuse"):
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), stage, "--repo", str(repo),
                            "--manifest", str(args.manifest), "--limit", str(args.limit), *selection],
                           check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return
    load_runtime()
    torch.set_num_threads(2)
    cache = torch.load(repo / CACHE, map_location="cpu", weights_only=True, mmap=True)
    val = cache["val"]
    classes = cache["classes"]
    if cache["fold"] != 0 or val["sample_ids"] != [row["sample_id"] for row in manifest]:
        raise ValueError("Frozen sample order differs from officially saved validation cache")
    if any(classes[row["fixed_class_index"]] != row["fixed_class"] for row in rows):
        raise ValueError("Historical fixed class differs from the cache class ordering")
    if args.stage == "audio":
        del val, cache
        run_bounded(lambda: audio_stage(repo, rows, classes), seconds=60 + 120 * len(rows))
    elif args.stage == "visual":
        del val, cache
        with torch.inference_mode():
            visual_stage(repo, rows, classes)
    else:
        with torch.inference_mode():
            fuse_stage(repo, rows, val, classes)


if __name__ == "__main__":
    main()
