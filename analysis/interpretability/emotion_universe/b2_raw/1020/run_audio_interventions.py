"""Apply the saved B1 windows to frozen C010, using four actual input interventions."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_b2_raw_branch as runner
from run_b2_audio_bounded import run_bounded


SAMPLE_ID = "1020_IEO_SAD_LO"
LEGACY = Path("scripts/crema_interpretability_batch.py")
SEED = 2026


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def legacy_operators(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names = ("_normalize_audio_np", "_apply_audio_cond")
    target = ast.Module(
        body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names],
        type_ignores=[],
    )
    scope = {"np": np}
    exec(compile(target, str(path), "exec"), scope)
    return scope[names[0]], scope[names[1]]


def rms(samples, eps=0.0):
    return float(np.sqrt(np.mean(samples ** 2) + eps))


def create_conditions(repo, waveform, rate, saved):
    normalize, intervene = legacy_operators(repo / LEGACY)
    spans = {}
    for name, key in (("top", "top_chunk_s"), ("match", "match_chunk_s")):
        start_s, end_s = saved[key]
        start, end = round(start_s * rate), round(end_s * rate)
        if not 0 <= start < end <= len(waveform) or end - start != 4000 or start % 4000:
            raise ValueError(f"Legacy {name} window is incompatible with source PCM")
        spans[name] = {"start_s": start_s, "end_s": end_s, "start_sample": start, "end_sample": end,
                       "rms": rms(waveform[start:end])}
    ts, ms = spans["top"], spans["match"]
    if max(ts["start_sample"], ms["start_sample"]) < min(ts["end_sample"], ms["end_sample"]):
        raise ValueError("Target and matched windows overlap")
    chunks = [start for start in range(0, len(waveform) - 4000 + 1, 4000) if start != ts["start_sample"]]
    target_rms = rms(waveform[ts["start_sample"]:ts["end_sample"]], 1e-12)
    nearest = min(chunks, key=lambda start: abs(rms(waveform[start:start + 4000], 1e-12) - target_rms))
    if nearest != ms["start_sample"]:
        raise ValueError(f"Restored waveform RMS-match starts at {nearest}, saved export differs")
    spans["match_relative_error"] = abs(ms["rms"] - ts["rms"]) / ts["rms"]
    spans["match_to_top_rms_ratio"] = ms["rms"] / ts["rms"]

    conditions = [("clean", normalize(waveform), {"mode": "clean"})]
    for mode, prefix in (("prenorm_zero", "audio_zero"), ("energy_matched_noise", "audio_rms_noise")):
        for name in ("top", "match"):
            win = spans[name]
            start, end = win["start_sample"], win["end_sample"]
            source = waveform[start:end]
            modified = waveform.copy()
            metadata = {"mode": mode, "window": name, "original_window_rms": win["rms"]}
            if mode == "prenorm_zero":
                modified[start:end] = 0.0
            else:
                noise = np.random.default_rng(SEED).standard_normal(len(source)).astype(np.float32)
                modified[start:end] = noise * (rms(source, 1e-12) / rms(noise, 1e-12))
                metadata["seed"] = SEED
            replacement_rms = rms(modified[start:end])
            metadata["replacement_window_rms"] = replacement_rms
            metadata["replacement_to_original_rms_ratio"] = replacement_rms / win["rms"]
            expected = intervene(waveform, (start, end), mode, SEED)
            if not np.array_equal(normalize(modified), expected):
                raise ValueError("Input differs from exact legacy preprocessing operator")
            if mode == "energy_matched_noise" and abs(metadata["replacement_to_original_rms_ratio"] - 1.0) > 1e-5:
                raise ValueError("Noise changed the window RMS")
            conditions.append((f"{prefix}_{name}", expected, metadata))
    return spans, conditions


def memory_bounded_inference(repo, classes, conditions):
    ckpt_path = repo / runner.CHECKPOINTS["audio"]
    trained = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    if trained["metadata"]["classes"] != classes:
        raise ValueError("C010 checkpoint has a different class order")
    model = runner.load_audio(repo / runner.ARCHIVE, trained["metadata"]["config"]["model"], len(classes))
    model.load_state_dict(trained["state_dict"], strict=True, assign=True)
    model.eval()
    if any(tensor.is_meta for tensor in (*model.parameters(), *model.buffers())):
        raise ValueError("Model contains unresolved weights")
    del trained
    outputs = {}
    with torch.inference_mode():
        for name, wave, facts in conditions:
            audio = torch.from_numpy(wave)[None, :]
            out = model({"audio": audio, "audio_mask": torch.ones_like(audio, dtype=torch.bool)})
            logits = out["logits"][0].float()
            probs = logits.softmax(dim=-1)
            outputs[name] = {
                **facts, "logits": logits.tolist(), "probabilities": probs.tolist(),
                "backbone_embed": out["backbone_embed"][0].float().tolist(),
                "sequence_shape": list(out["sequence"][0].shape),
                "input_sha256": hashlib.sha256(wave.tobytes()).hexdigest(),
            }
            print(f"{name}: {classes[int(probs.argmax())]}, P(sad)={float(probs[classes.index('sad')]):.8f}", flush=True)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=HERE / "audio_interventions.json")
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo / "src"))
    torch.set_num_threads(2)
    evidence_path = HERE.parents[1] / "evidence.json"
    evidence = read_json(evidence_path)
    saved = next(case for case in evidence["cases"] if case["sample_id"] == SAMPLE_ID)
    receipt_path = HERE / "inputs/input_receipt.json"
    receipt = read_json(receipt_path)
    npz = receipt_path.parent / receipt["full_window_path"]
    npz_sha = sha256(npz)
    if receipt["sample_id"] != SAMPLE_ID or receipt["split"] != evidence["split"] or npz_sha != receipt["rebuilt_npz_sha256"]:
        raise ValueError("Prepared full input does not match its receipt")
    with np.load(npz, allow_pickle=False) as data:
        waveform, rate = data["audio"].astype(np.float32), int(data["sample_rate"])
    if rate != saved["audio"]["sample_rate"] or rate != 16000 or abs(len(waveform) / rate - saved["audio"]["duration_s"]) > 5e-5:
        raise ValueError("Waveform timebase differs from the original replay")
    spans, conditions = create_conditions(repo, waveform, rate, saved["audio"])
    print(f"Original RMS: top={spans['top']['rms']:.8f}; match={spans['match']['rms']:.8f}; relative error={spans['match_relative_error']:.6f}", flush=True)

    classes = evidence["classes"]
    cache_path = Path(runner.FUSION_DIR) / "oof_stage1_cache.pt"
    cache = torch.load(repo / cache_path, map_location="cpu", weights_only=True, mmap=True)
    val = cache["val"]
    idx = val["sample_ids"].index(SAMPLE_ID)
    if cache["classes"] != classes or int(val["labels"][idx]) != saved["true_label"]:
        raise ValueError("B2 cache sample does not match source label or class order")
    reference_logit = val["logits_a"][idx].float().clone()
    reference_embed = val["backbone_a"][idx].float().clone()
    del val, cache

    result = []
    run_bounded(lambda: result.append(memory_bounded_inference(repo, classes, conditions)))
    outputs = result[0]
    clean = outputs["clean"]
    cache_probs = reference_logit.softmax(-1)
    clean["reference_cache"] = {
        "path": cache_path.as_posix(), "split": "val", "index": idx, "probabilities": cache_probs.tolist(),
        "max_abs_probability_delta": float((torch.tensor(clean["probabilities"]) - cache_probs).abs().max()),
        "max_abs_logit_delta": float((torch.tensor(clean["logits"]) - reference_logit).abs().max()),
        "max_abs_embedding_delta": float((torch.tensor(clean["backbone_embed"]) - reference_embed).abs().max()),
        "same_predicted_class": int(torch.tensor(clean["logits"]).argmax()) == int(reference_logit.argmax()),
    }
    pkg = {
        "sample_id": SAMPLE_ID, "split": evidence["split"], "classes": classes, "branch": "audio",
        "checkpoint": runner.CHECKPOINTS["audio"], "checkpoint_sha256": sha256(repo / runner.CHECKPOINTS["audio"]),
        "precision": "cpu_fp32", "input": {
            "rebuilt_npz_sha256": npz_sha, "input_sha256": hashlib.sha256(waveform.tobytes()).hexdigest(),
            "input_receipt_sha256": sha256(receipt_path), "sample_rate": rate, "pcm_sample_count": len(waveform),
            "start_s": 0.0, "end_s": len(waveform) / rate,
            "full_input_matches_original_npz_sha256": receipt["exact_npz_sha256_match"],
        },
        "windows": spans, "conditions": outputs,
        "protocol": {
            "window_source": evidence["evidence"]["source"], "window_selection": "Frozen B1 clean audio-logit gradient top and nearest RMS 250 ms windows",
            "zero_operator": "Zero raw PCM span, then renormalize whole clip (legacy exporter)",
            "noise_operator": "Same fixed Gaussian draw per window; scale to its own measured RMS, then renormalize whole clip",
            "noise_seed": SEED, "implements_legacy_operators": LEGACY.as_posix(), "legacy_operator_sha256": sha256(repo / LEGACY),
        },
    }
    args.out.write_text(json.dumps(pkg, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if read_json(args.out) != pkg:
        raise ValueError("Readback failed")
    print(json.dumps(clean["reference_cache"], indent=2), flush=True)


if __name__ == "__main__":
    main()
