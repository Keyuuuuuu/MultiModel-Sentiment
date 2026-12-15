"""Vary only the acoustic norm threshold of the ten current B2 checkpoints."""
from pathlib import Path
from statistics import mean
import csv

import numpy as np
import torch

import mult_pooled_validation_stress as replay
from expanded_fusion_validation_stress import checked_uar, posterior_columns


OUT = replay.ROOT / "results/B2_AUDIO_THRESHOLD_001"
CONDITIONS = ("waveform_clean", "audio_snr_0db")


@torch.inference_mode()
def evaluate(corpus, fold):
    base = replay.ROOT / "results" / corpus / "multimodal" / replay.CORPORA[corpus][0] / f"fold{fold}"
    cache_file, head_file = base / "oof_stage1_cache.pt", base / "fit/best.pt"
    cache = torch.load(cache_file, map_location="cpu", mmap=True, weights_only=True)
    val, classes = cache["val"], cache["classes"]
    model = replay.cib._load_b1_fusion_adapter(head_file, replay.CPU).core.eval()
    fitted = model.norm_thresh.detach().clone()
    np.testing.assert_allclose(fitted.numpy(), [5.6, 5.6], rtol=0, atol=1e-6)
    folder = OUT / corpus / f"fold{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    sources = {p.relative_to(replay.ROOT).as_posix(): replay.digest(p) for p in (cache_file, head_file)}
    for condition in CONDITIONS:
        split, ref_path = replay.wave_split(corpus, fold, val, classes, condition, sources)
        reference = replay.read_rows(ref_path)
        replay.require([r["target_id"] for r in reference] == val["sample_ids"], ref_path)
        batch = {key: split[key.replace("penult_", "backbone_")]
                 for key in ("logits_a", "logits_v", "penult_a", "penult_v")}
        present = torch.ones(len(reference), dtype=torch.bool)
        model.norm_thresh.copy_(fitted)
        original = model(batch, present_a=present, present_v=present)
        model.norm_thresh[0] = 4.2
        low = model(batch, present_a=present, present_v=present)
        model.norm_thresh.copy_(fitted)
        orig, new = (v["logits"].softmax(-1).numpy() for v in (original, low))
        da, lower_da = (v["d_ood_a"].flatten().numpy() for v in (original, low))
        limits = np.array([float(r["d_ood_a"]) for r in reference])
        expected = posterior_columns(reference, "b2", classes)
        np.testing.assert_allclose(orig, expected, rtol=0, atol=2e-6)
        np.testing.assert_allclose(da, limits, rtol=0, atol=2e-5)
        np.testing.assert_array_equal(orig.argmax(1), expected.argmax(1))
        torch.testing.assert_close(original["d_ood_v"], low["d_ood_v"], rtol=0, atol=0)
        if (lower_da < da - 1e-6).any() or not np.isfinite(new).all():
            raise ValueError(f"{corpus}/{fold}/{condition}: threshold or posterior check failed")
        labels = val["labels"].numpy()
        old_y, new_y = orig.argmax(1), new.argmax(1)
        raw = folder / f"{condition}.csv"
        with raw.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "speaker", "label", "audio_score_5.6", "audio_score_4.2",
                             "prediction_5.6", "prediction_4.2"] +
                            [f"p{c}_{threshold}" for threshold in ("5.6", "4.2") for c in range(len(classes))])
            writer.writerows((sid, actor, y, d, dlow, a, b, *p, *q) for sid, actor, y, d, dlow, a, b, p, q in
                             zip(val["sample_ids"], val["speakers"], labels, da, lower_da, old_y, new_y,
                                 orig, new, strict=True))
        yield dict(corpus=corpus, fold=fold, condition=condition, n=len(labels),
                   active_fitted=int((da > 0).sum()), active_lower=int((lower_da > 0).sum()),
                   changed=int((old_y != new_y).sum()), uar_fitted=checked_uar(labels, orig),
                   uar_lower=checked_uar(labels, new), output_sha256=replay.digest(raw))
    replay.save_json(folder / "sources.json", sources)


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for corpus in replay.CORPORA:
        for fold in range(5):
            for row in evaluate(corpus, fold):
                rows.append(row)
                print(row, flush=True)
    replay.save_rows(OUT / "fold_metrics.csv", list(rows[0]), rows)
    summary = []
    for corpus in replay.CORPORA:
        for condition in CONDITIONS:
            group = [r for r in rows if r["condition"] == condition and r["corpus"] == corpus]
            row = {"corpus": corpus, "condition": condition}
            row.update({name: sum(r[name] for r in group) for name in ("n", "active_fitted", "active_lower", "changed")})
            row.update({name: mean(r[name] for r in group) for name in ("uar_fitted", "uar_lower")})
            row["lower_minus_fitted_pp"] = 100 * (row["uar_lower"] - row["uar_fitted"])
            summary.append(row)
    replay.save_rows(OUT / "summary.csv", list(summary[0]), summary)


if __name__ == "__main__":
    main()
