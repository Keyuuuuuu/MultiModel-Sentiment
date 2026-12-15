"""Recompute the frozen seed pairs and independent one-second C010 windows."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
RAW = HERE.parent
sys.path[:0] = [str(RAW), str(RAW / "1020"), str(RAW / "cohort")]
import run_audio_interventions as original
from run_audio_cohort import atomic_json
from run_b2_audio_bounded import run_bounded
from run_b2_raw_branch import CHECKPOINTS


def existing_case(raw, sample_id):
    if sample_id == "1015_IWW_SAD_XX":
        return raw / "inputs", raw / "cohort" / sample_id / "audio_interventions.json"
    if sample_id == "1020_IEO_SAD_LO":
        return raw / "1020/inputs", raw / "1020/audio_interventions.json"
    case = raw / "cohort" / sample_id
    return case / "inputs", case / "audio_interventions.json"


def existing_seed(verified):
    return {win: verified["conditions"][f"audio_rms_noise_{win}"] for win in ("top", "match")}


def wave_sha(wave):
    return hashlib.sha256(wave.tobytes()).hexdigest()


def load_verified_case(sample, expected_sha, classes):
    sample_id = sample["sample_id"]
    inputs, output = existing_case(RAW, sample_id)
    package = original.read_json(output)
    receipt = original.read_json(inputs / "input_receipt.json")
    npz = inputs / receipt["full_window_path"]
    if (
        package["sample_id"] != sample_id or package["classes"] != classes
        or package["split"] != "fold0_val" or package["checkpoint"] != CHECKPOINTS["audio"]
        or package["checkpoint_sha256"] != expected_sha or receipt["sample_id"] != sample_id
        or original.sha256(npz) != package["input"]["rebuilt_npz_sha256"]
    ):
        raise ValueError(f"{sample_id}: prior input or actual checkpoint identity changed")
    with np.load(npz, allow_pickle=False) as loaded:
        if int(loaded["sample_rate"]) != 16000:
            raise ValueError(f"{sample_id}: a 16 kHz waveform was expected")
        waveform = loaded["audio"].astype(np.float32)
    for name in ("top", "match"):
        window = package["windows"][name]
        if [window["start_s"], window["end_s"]] != sample["audio"][f"{name}_chunk_s"]:
            raise ValueError(f"{sample_id}: the frozen {name} window changed")
    tracking_idx = int(np.argmax(sample["interventions"]["clean"]["learnable_probs"]))
    tracking_class = classes[tracking_idx]
    return package, waveform, receipt, tracking_class


def noise_pair(waveform, windows, operator, seed):
    inputs = []
    for name in ("top", "match"):
        start, end = windows[name]["start_sample"], windows[name]["end_sample"]
        source = waveform[start:end]
        noise = np.random.default_rng(seed).standard_normal(len(source)).astype(np.float32)
        replacement = noise * (original.rms(source, 1e-12) / original.rms(noise, 1e-12))
        ratio = original.rms(replacement) / original.rms(source)
        if abs(ratio - 1.0) > 1e-5:
            raise ValueError(f"{name}: perturbed window RMS changed")
        wave = operator(waveform, (start, end), "energy_matched_noise", seed)
        inputs.append((name, wave, {
            "mode": "energy_matched_noise", "window": name, "seed": seed,
            "original_window_rms": original.rms(source), "replacement_window_rms": original.rms(replacement),
            "replacement_to_original_rms_ratio": ratio,
        }))
    return inputs


@torch.inference_mode()
def eval_same_length(model, inputs, classes, tracking_class):
    waveform = torch.from_numpy(np.stack([wave for _, wave, _ in inputs]))
    out = model({"audio": waveform, "audio_mask": torch.ones_like(waveform, dtype=torch.bool)})
    outputs = {}
    class_idx = classes.index(tracking_class)
    for i, (name, wave, facts) in enumerate(inputs):
        logits = out["logits"][i].float()
        probabilities = logits.softmax(dim=-1)
        outputs[name] = {
            **facts, "logits": logits.tolist(), "probabilities": probabilities.tolist(),
            "backbone_embed": out["backbone_embed"][i].float().tolist(),
            "sequence_shape": list(out["sequence"][i].shape), "input_sha256": wave_sha(wave),
        }
        print(f" {name}: P({tracking_class})={float(probabilities[class_idx]):.8f}", flush=True)
    return outputs


def validate_paired_batch(batch, expected):
    errors = {}
    for name in ("top", "match"):
        if batch[name]["input_sha256"] != expected[name]["input_sha256"]:
            raise ValueError(f"Seed 2026 {name} waveform differs from the prior unary forward")
        a = np.array(batch[name]["probabilities"])
        b = np.array(expected[name]["probabilities"])
        errors[name] = float(np.max(np.abs(a - b)))
    if max(errors.values()) > 2e-5:
        raise ValueError(f"Batched C010 forward disagrees with existing singleton probabilities: {errors}")
    return errors


def run_seeds(model, cases, classes, sha, operator, protocol):
    for sample in cases:
        sample_id = sample["sample_id"]
        verified, waveform, _, tracking_class = load_verified_case(sample, sha, classes)
        output = HERE / sample_id / "multiseed_audio.json"
        seed_2026 = existing_seed(verified)
        identity = {
            "sample_id": sample_id, "split": "fold0_val", "classes": classes, "branch": "audio",
            "tracking_class": tracking_class, "checkpoint": verified["checkpoint"], "checkpoint_sha256": sha,
            "input": verified["input"], "windows": verified["windows"],
            "frozen_protocol_sha256": original.sha256(HERE / "audio_protocol.json"),
            "seed_2026_source": existing_case(RAW, sample_id)[1].relative_to(RAW).as_posix(),
        }
        print(f"{sample_id}, fixed {tracking_class}", flush=True)
        if output.exists():
            previous = original.read_json(output)
            if any(previous[key] != value for key, value in identity.items()):
                raise ValueError(f"{sample_id}: previous results describe a different experiment")
            completed = previous["seeds"]
            errors = previous["seed_2026_batch_max_probability_errors"]
            if completed["2026"] != seed_2026:
                raise ValueError(f"{sample_id}: prior seed 2026 result changed")
        else:
            pair = noise_pair(waveform, identity["windows"], operator, 2026)
            errors = validate_paired_batch(eval_same_length(model, pair, classes, tracking_class), seed_2026)
            completed = {"2026": seed_2026}
        for seed in protocol["seeds"][1:]:
            if str(seed) in completed:
                continue
            print(f" Seed {seed}", flush=True)
            pair = noise_pair(waveform, identity["windows"], operator, seed)
            completed[str(seed)] = eval_same_length(model, pair, classes, tracking_class)
            atomic_json(output, {**identity, "seed_2026_batch_max_probability_errors": errors, "seeds": completed})
        print(f"{sample_id}: saved {len(completed) * 2} seed/window results", flush=True)


def run_windows(model, cases, classes, sha, normalize):
    for sample in cases:
        sample_id = sample["sample_id"]
        if sample_id == "1015_IWW_SAD_XX":
            continue  # Already saved by the initial raw playback.
        verified, full_waveform, _, tracking_class = load_verified_case(sample, sha, classes)
        inputs = HERE / sample_id / "inputs"
        receipt_path = inputs / "input_receipt.json"
        receipt = original.read_json(receipt_path)
        if (
            receipt["sample_id"] != sample_id or receipt["split"] != "fold0_val" or not receipt["windows"]
            or receipt["rebuilt_npz_sha256"] != verified["input"]["rebuilt_npz_sha256"]
            or original.sha256(inputs / receipt["full_window_path"]) != receipt["rebuilt_npz_sha256"]
        ):
            raise ValueError(f"{sample_id}: no bound experimental window inputs")
        window_batch = []
        for rec in receipt["windows"]:
            path = inputs / rec["path"]
            if original.sha256(path) != rec["sha256"]:
                raise ValueError(f"{sample_id}: window digest differs")
            start = round(rec["source_start_s"] * 16000)
            end = round(rec["source_end_s"] * 16000)
            with np.load(path, allow_pickle=False) as raw:
                wave = raw["audio"].astype(np.float32)
                if int(raw["sample_rate"]) != 16000 or len(wave) != 16000 or not np.array_equal(wave, full_waveform[start:end]):
                    raise ValueError(f"{sample_id}: window PCM differs from exact source slice")
            window_batch.append((rec["path"], normalize(wave), {
                "input_path": rec["path"], "start_s": rec["source_start_s"], "end_s": rec["source_end_s"],
                "input_npz_sha256": rec["sha256"],
            }))
        print(f"{sample_id}: {len(window_batch)} matched one-second PCM windows", flush=True)
        output = eval_same_length(model, window_batch, classes, tracking_class)
        clean = verified["conditions"]["clean"]
        baseline = {key: clean[key] for key in ("logits", "probabilities", "backbone_embed", "sequence_shape", "reference_cache")}
        baseline.update({"input_path": receipt["full_window_path"], "start_s": 0.0, "end_s": len(full_waveform) / 16000})
        atomic_json(HERE / sample_id / "c010_cpu_raw.json", {
            "sample_id": sample_id, "split": "fold0_val", "classes": classes, "branch": "audio",
            "checkpoint": verified["checkpoint"], "checkpoint_sha256": sha,
            "preparation": {"rebuilt_npz_sha256": receipt["rebuilt_npz_sha256"],
                            "full_input_matches_original_npz_sha256": receipt["exact_npz_sha256_match"],
                            "input_receipt_sha256": original.sha256(receipt_path)},
            "precision": "cpu_fp32", "full": baseline, "windows": list(output.values()),
            "window_note": "Independent 1 s clipped contexts with new whole-window normalization, no per-frame attribution.",
        })
        print(f"{sample_id}: saved all {len(output)} windows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--case", action="append", dest="cases")
    parser.add_argument("--windows", action="store_true", help="Replay the supplemental 1-second inputs instead of the seeded contrasts.")
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo / "src"))
    torch.set_num_threads(2)
    protocol = original.read_json(HERE / "audio_protocol.json")
    evidence = original.read_json(RAW.parent / "evidence.json")
    if (protocol["case_ids"] != [case["sample_id"] for case in evidence["cases"]]
            or protocol["split"] != evidence["split"] or protocol["seeds"] != [2026, 2027, 2028, 2029, 2030]):
        raise ValueError("Case order, split or seeds differ from the frozen protocol")
    wanted = set(args.cases or protocol["case_ids"])
    if not wanted <= set(protocol["case_ids"]):
        raise ValueError("Unknown frozen sample IDs")
    cases = [case for case in evidence["cases"] if case["sample_id"] in wanted]
    classes = evidence["classes"]
    checkpoint = repo / CHECKPOINTS["audio"]
    sha = original.sha256(checkpoint)
    if sha != original.read_json(checkpoint.with_name("fit_summary.json"))["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint SHA256 differs from its fit summary")
    normalize, operator = original.legacy_operators(repo / original.LEGACY)

    def evaluate():
        model = original.load_frozen_audio(repo, classes)
        if args.windows:
            run_windows(model, cases, classes, sha, normalize)
        else:
            run_seeds(model, cases, classes, sha, operator, protocol)

    run_bounded(evaluate, seconds=60 + 110 * len(cases))


if __name__ == "__main__":
    main()
