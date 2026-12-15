"""Evaluate the fixed B1 validation cases with one frozen B2 audio model."""

import argparse
from fnmatch import fnmatchcase
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
RAW = HERE.parent
sys.path[:0] = [str(RAW), str(RAW / "1020")]
import run_audio_interventions as original
import run_b2_raw_branch as runner
from run_b2_audio_bounded import run_bounded


def prepare(repo, evidence, case):
    sample_id = case["sample_id"]
    inputs = RAW / "inputs" if sample_id == "1015_IWW_SAD_XX" else HERE / sample_id / "inputs"
    receipt_path = inputs / "input_receipt.json"
    receipt = original.read_json(receipt_path)
    npz = inputs / receipt["full_window_path"]
    npz_sha = original.sha256(npz)
    if receipt["sample_id"] != sample_id or receipt["split"] != evidence["split"] or npz_sha != receipt["rebuilt_npz_sha256"]:
        raise ValueError(f"{sample_id}: rebuilt input does not match receipt")
    with np.load(npz, allow_pickle=False) as raw:
        waveform = raw["audio"].astype(np.float32)
        rate = int(raw["sample_rate"])
    saved = case["audio"]
    if rate != saved["sample_rate"] or rate != 16000 or abs(len(waveform) / rate - saved["duration_s"]) > 5e-5:
        raise ValueError(f"{sample_id}: historical waveform time base differs")
    spans, conditions = original.create_conditions(repo, waveform, rate, saved)
    clean = conditions[0][1]
    step = np.linspace(0, len(clean) - 1, min(320, len(clean)), dtype=int)
    preview_max_err = float(np.max(np.abs(clean[step] - np.asarray(saved["waveform_preview"])) ))
    rms_max_err = float(np.max(np.abs(np.array([original.rms(s) for s in np.array_split(waveform, 16)]) - saved["rms_envelope_16"])))
    if preview_max_err > 5.1e-6 or rms_max_err > 5.1e-6:
        raise ValueError(f"{sample_id}: waveform differs from historical RMS or waveform preview tolerance")
    return spans, conditions, {
        "rebuilt_npz_sha256": npz_sha,
        "input_sha256": hashlib.sha256(waveform.tobytes()).hexdigest(),
        "input_receipt_sha256": original.sha256(receipt_path),
        "sample_rate": rate, "pcm_sample_count": len(waveform),
        "start_s": 0.0, "end_s": len(waveform) / rate,
        "full_input_matches_original_npz_sha256": receipt["exact_npz_sha256_match"],
        "legacy_waveform_preview_max_abs_error": preview_max_err,
        "legacy_rms_envelope_max_abs_error": rms_max_err,
    }


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".json.tmp")
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if original.read_json(partial) != value:
        raise ValueError(f"{path.name}: output readback differs")
    partial.replace(path)


def run(repo, cases, evidence, prepared):
    classes = evidence["classes"]
    cache_path = Path(runner.FUSION_DIR) / "oof_stage1_cache.pt"
    checkpoint_path = Path(runner.CHECKPOINTS["audio"])
    checkpoint_sha = original.sha256(repo / checkpoint_path)
    if checkpoint_sha != original.read_json(repo / checkpoint_path.with_name("fit_summary.json"))["checkpoint_sha256"]:
        raise ValueError("Audio checkpoint differs from the selected fit summary")
    cache = torch.load(repo / cache_path, map_location="cpu", weights_only=True, mmap=True)
    if cache["classes"] != classes or not fnmatchcase(checkpoint_path.as_posix(), cache["audio_ckpt"]):
        raise ValueError("Recorded val cache uses a different class order or audio parent")
    val = cache["val"]
    refs = {}
    for case in cases:
        sample_id = case["sample_id"]
        idx = val["sample_ids"].index(sample_id)
        if int(val["labels"][idx]) != case["true_label"]:
            raise ValueError(f"{sample_id}: label differs from val cache")
        refs[sample_id] = idx, val["logits_a"][idx].float().clone(), val["backbone_a"][idx].float().clone()
    del val, cache
    protocol = {
        "window_source": evidence["evidence"]["source"],
        "window_selection": "Frozen B1 clean audio-logit gradient top and nearest RMS 250 ms windows",
        "tracking_class_source": "B1 original full fusion argmax for this sample, fixed before B2 interventions",
        "zero_operator": "Zero raw PCM span, then renormalize whole clip (legacy exporter)",
        "noise_operator": "Same fixed Gaussian draw per window; scale to its own measured RMS, then renormalize whole clip",
        "noise_seed": original.SEED, "implements_legacy_operators": original.LEGACY.as_posix(),
        "legacy_operator_sha256": original.sha256(repo / original.LEGACY),
    }
    model = original.load_frozen_audio(repo, classes)
    for case in cases:
        sample_id = case["sample_id"]
        tracking_idx = int(np.argmax(case["interventions"]["clean"]["learnable_probs"]))
        tracking_class = classes[tracking_idx]
        spans, inputs, input_meta = prepared[sample_id]
        print(f"{sample_id}: fixed {tracking_class}; relative RMS difference={spans['match_relative_error']:.6f}", flush=True)
        outputs = original.evaluate_audio(model, classes, inputs, tracking_class)
        idx, ref_logits, ref_embed = refs[sample_id]
        ref_probs = ref_logits.softmax(-1)
        clean = outputs["clean"]
        clean["reference_cache"] = {
            "path": cache_path.as_posix(), "split": "val", "index": idx, "probabilities": ref_probs.tolist(),
            "max_abs_probability_delta": float((torch.tensor(clean["probabilities"]) - ref_probs).abs().max()),
            "max_abs_logit_delta": float((torch.tensor(clean["logits"]) - ref_logits).abs().max()),
            "max_abs_embedding_delta": float((torch.tensor(clean["backbone_embed"]) - ref_embed).abs().max()),
            "same_predicted_class": int(torch.tensor(clean["logits"]).argmax()) == int(ref_logits.argmax()),
        }
        atomic_json(HERE / sample_id / "audio_interventions.json", {
            "sample_id": sample_id, "split": evidence["split"], "classes": classes, "branch": "audio",
            "tracking_class": tracking_class, "checkpoint": checkpoint_path.as_posix(), "checkpoint_sha256": checkpoint_sha,
            "precision": "cpu_fp32", "input": input_meta, "windows": spans, "conditions": outputs, "protocol": protocol,
        })
        print(f"{sample_id}: verified and saved all 5 conditions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--case", action="append", dest="cases", help="Repeat to select specific unchanged B1 case IDs.")
    parser.add_argument("--prepare-only", action="store_true", help="Check source PCM and the exact operators without loading a model.")
    args = parser.parse_args()
    repo = args.repo.resolve()
    evidence = original.read_json(RAW.parent / "evidence.json")
    default_ids = [case["sample_id"] for case in evidence["cases"] if case["sample_id"] != original.SAMPLE_ID]
    selected = set(args.cases or default_ids)
    cases = [case for case in evidence["cases"] if case["sample_id"] in selected]
    if not cases or selected - {case["sample_id"] for case in cases} or original.SAMPLE_ID in selected:
        raise ValueError("Choose from the fixed B1 case IDs; 1020 reuses its original verified output")
    prepared = {case["sample_id"]: prepare(repo, evidence, case) for case in cases}
    print(f"Checked exact legacy PCM operators for {len(cases)} cases", flush=True)
    if not args.prepare_only:
        sys.path.insert(0, str(repo / "src"))
        torch.set_num_threads(2)
        run_bounded(lambda: run(repo, cases, evidence, prepared), seconds=30 + 100 * len(cases))


if __name__ == "__main__":
    main()
