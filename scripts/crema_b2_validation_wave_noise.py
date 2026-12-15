"""Re-encode CREMA-D validation audio at clean and 0 dB with the registered C010 weights."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis/interpretability/emotion_universe/b2_raw"))
sys.path.insert(0, str(ROOT / "src"))
from run_b2_raw_branch import ARCHIVE, load_audio
import xai_iemocap_and_robustness as stress


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_waves(rows, media):
    """Use the original synchronized crop, including its original two round() calls."""
    waves, sources = [], []
    for row in rows:
        path = media / (row["sample_id"] + ".wav")
        x, rate = sf.read(path, dtype="float32", always_2d=True)
        p = row["preparation"]
        if x.shape[1] != 1 or rate != p["audio_source_rate"] or rate != 16000:
            raise ValueError(f"Archived CREMA-D audio format differs for {path}")
        if len(x) / rate - row["audio_start_s"] != p["audio_original_duration_s"]:
            raise ValueError(f"Archived source duration differs for {path}")
        start = round(p["audio_source_start_s"] * rate)
        end = round((p["audio_source_start_s"] + p["crop_duration_s"]) * rate)
        wave = np.ascontiguousarray(x[start:end, 0])
        if len(wave) != row["audio_samples"] or not np.isfinite(wave).all():
            raise ValueError(f"Archived crop differs for {path}")
        waves.append(wave)
        sources.append(dict(sample_id=row["sample_id"], wav_sha256=digest(path), start=start,
                            end=end, clean_wave_sha256=hashlib.sha256(wave).hexdigest()))
    return waves, sources


def replay_noise_stream(rows, waves):
    """Replay the original stress audit's random draws before its 0 dB condition."""
    rng = np.random.default_rng(2026)
    labels = np.array([r["label"] for r in rows])
    for wave in waves:
        stress.perturb_waveform(wave, "chunk_shuffle", rng)
    # prepare_record defines frame_mask as all valid for the archived CREMA-D clips.
    for row in rows:
        order = np.arange(row["num_frames"])
        if len(order) > 1:
            rng.shuffle(order)
    for conflict in (False, True, True):
        stress.build_derangement_indices(labels, conflict, rng)
    for wave in waves:
        stress.perturb_waveform_snr(wave, 5., rng)
    before_zero = rng.bit_generator.state
    return [stress.perturb_waveform_snr(wave, 0., rng) for wave in waves], before_zero


def encode(model, waves, device, batch_size, fold, name):
    logits, embeds = [], []
    for start in range(0, len(waves), batch_size):
        al, _, abb = stress.forward_audio_from_wavs(model, waves[start:start + batch_size], device,
                                                     batch_size=batch_size, return_backbone_embed=True)
        logits.append(al)
        embeds.append(abb)
        if start % (batch_size * 20) == 0:
            print(f"F{fold} {name} {min(start + batch_size, len(waves))}/{len(waves)}", flush=True)
    return torch.cat(logits), torch.cat(embeds)


def run_fold(fold, args):
    from avemotion.train import load_protocol
    from b2_five_fold_validation_stress import score, CPU
    import crema_interpretability_batch as cib

    started = time.monotonic()
    fit, = (ROOT / "results/CREMA-D/audio/C010/A0_WavLM-Large_ft2/seed2026" / f"fold{fold}").glob("*/fit")
    saved = ROOT / "results/CREMA-D/multimodal/ckpt6_tdqpoe_mae_crema" / f"fold{fold}"
    out = args.out / f"fold{fold}"
    out.mkdir(parents=True, exist_ok=True)
    manifest, split = (fit / "protocol" / f for f in ("manifest.jsonl", "splits.json"))
    records, _, partition = load_protocol(manifest, split, fold)
    ids = partition["val"]
    rows = [records[i] for i in ids]
    cache = torch.load(saved / "oof_stage1_cache.pt", weights_only=True, mmap=True, map_location="cpu")
    classes, val = cache["classes"], cache["val"]
    indices = {v: i for i, v in enumerate(val["sample_ids"])}
    if len(indices) != len(ids) or len(set(ids)) != len(ids) or set(ids) != set(indices):
        raise ValueError("The frozen audio and vision validation sample IDs differ")
    ix = [indices[s] for s in ids]
    labels = torch.tensor([r["label"] for r in rows], dtype=torch.long)
    if not torch.equal(val["labels"][ix].long(), labels):
        raise ValueError("The frozen audio and vision labels differ")
    device = torch.device(args.device)
    base = dict(dataset="CREMA-D", split="val", fold=fold, classes=classes, n=len(ids), seed=2026,
                precision="bf16" if device.type == "cuda" else "fp32", batch_size=args.batch_size,
                device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                numpy_version=np.__version__, torch_version=str(torch.__version__),
                protocol_manifest_sha256=digest(manifest), protocol_splits_sha256=digest(split),
                audio_checkpoint=str((fit / "best.pt").relative_to(ROOT)), checkpoint_sha256=digest(fit / "best.pt"),
                frozen_cache=str((saved / "oof_stage1_cache.pt").relative_to(ROOT)),
                frozen_cache_sha256=digest(saved / "oof_stage1_cache.pt"),
                fusion_checkpoint_sha256=digest(saved / "fit/best.pt"))
    waves, sources = read_waves(rows, args.media)
    noisy, before_zero = replay_noise_stream(rows, waves)
    for source, wave, perturbed in zip(sources, waves, noisy, strict=True):
        source.update(noisy_wave_sha256=hashlib.sha256(perturbed).hexdigest(),
                      realized_snr_db=float(10 * np.log10(np.mean(wave.astype("float64")**2)
                            / np.mean((perturbed.astype("float64")-wave)**2))))
    with (out / "waveforms.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sources[0])
        writer.writeheader()
        writer.writerows(sources)
    base.update(rng_state_immediately_before_0db=before_zero, waveform_manifest_sha256=digest(out/"waveforms.csv"))
    b2 = cib._load_b1_fusion_adapter(saved / "fit/best.pt", CPU)
    model = None
    scored = {}
    for name, values in (("clean", waves), ("snr_0db", noisy)):
        path = out / f"audio_{name}.pt"
        if path.is_file():
            payload = torch.load(path, weights_only=True, map_location="cpu")
            if payload["provenance"] != base or payload["sample_ids"] != ids:
                raise ValueError("Stored branch run differs from the requested input provenance")
            al, abb = payload["logits_a"], payload["backbone_a"]
        else:
            if model is None:
                trained = torch.load(fit / "best.pt", weights_only=True, mmap=True, map_location="cpu")
                if trained["metadata"]["classes"] != classes:
                    raise ValueError("C010 and B2 class orders differ")
                model = load_audio(ROOT / ARCHIVE, trained["metadata"]["config"]["model"], len(classes))
                model.load_state_dict(trained["state_dict"], strict=True, assign=True)
                model = model.eval().to(device)
                del trained
            al, abb = encode(model, values, device, args.batch_size, fold, name)
            temp_path = path.with_suffix(".tmp")
            torch.save(dict(dataset="CREMA-D", fold=fold, condition=name, sample_ids=ids, labels=labels,
                            logits_a=al, backbone_a=abb, provenance=base), temp_path)
            temp_path.replace(path)
        scored[name], probs = score(b2, labels.numpy(), al, abb, val["logits_v"][ix], val["backbone_v"][ix])
        scored[name]["audio_only"] = stress.classification_metrics(labels.numpy(), al.argmax(1).numpy(), len(classes))
        if name == "clean":
            scored[name]["audio_argmax_disagreements_vs_stored_clean"] = int((al.argmax(1) != val["logits_a"][ix].argmax(1)).sum())
        np.savez_compressed(out / f"predictions_{name}.npz", sample_ids=np.asarray(ids), labels=labels.numpy(),
                            audio=al.softmax(-1).numpy(), b2=np.asarray(probs["b2"]), fixed_poe=np.asarray(probs["fixed_poe"]))
    result = {**base, "conditions": scored, "elapsed_seconds": time.monotonic() - started}
    write_json(out / "summary.json", result)
    print(f"F{fold} completed: {scored['snr_0db']['delta_uar_pp']:+.4f} pp", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--media", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT / "results/CREMA-D/robustness/b2_validation_0db_20261128")
    p.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(2)
    results = [run_fold(fold, args) for fold in args.folds]
    if args.folds == list(range(5)):
        summary = {c: {model: float(np.mean([r["conditions"][c][model]["uar"] for r in results]))
                       for model in ("b2", "fixed_poe", "audio_only")} for c in ("clean", "snr_0db")}
        write_json(args.out / "summary.json", dict(folds=[r["n"] for r in results], fold_mean_uar=summary,
                    test_evaluated=False, protocol="Re-encoded audio and same-ID frozen clean visual validation tensors",
                    fold_summaries=[f"fold{n}/summary.json" for n in args.folds]))


if __name__ == "__main__":
    main()
