"""Compare same-label and different-label donor clips from the target speaker."""
import csv
import numpy as np
import torch

from b2_five_fold_validation_stress import (
    CORPORA, CPU, OUT, ROOT, cib, export_rows, score, verify_export
)


def select_donors(val, same_label, seed):
    labels = val["labels"].numpy()
    speakers = np.asarray(val["speakers"])
    rng = np.random.default_rng(seed)
    donors = []
    for i, (speaker, label) in enumerate(zip(speakers, labels, strict=True)):
        eligible = (speakers == speaker) & ((labels == label) == same_label)
        eligible[i] = False
        indices = np.flatnonzero(eligible)
        if not len(indices):
            raise ValueError(f"No eligible donor for {val['sample_ids'][i]}")
        donors.append(rng.choice(indices))
    return np.array(donors)


def main():
    torch.set_num_threads(2)
    output = OUT / "within_speaker"
    results = []
    for corpus, (route, _) in CORPORA.items():
        for fold in range(5):
            src = ROOT / "results" / corpus / "multimodal" / route / f"fold{fold}"
            cached = torch.load(src / "oof_stage1_cache.pt", weights_only=True, mmap=True, map_location=CPU)
            if cached["fold"] != fold:
                raise ValueError(f"Unexpected fold in {src}")
            data = cached["val"]
            model = cib._load_b1_fusion_adapter(src / "fit/best.pt", CPU)
            dest = output / corpus / f"fold{fold}"
            dest.mkdir(parents=True, exist_ok=True)
            for condition, offset in (("same_label", 4026), ("different_label", 5026)):
                donor = select_donors(data, condition == "same_label", offset + fold)
                labels = data["labels"].numpy()
                metrics, probs = score(model, labels, data["logits_a"], data["backbone_a"],
                                       data["logits_v"][donor], data["backbone_v"][donor])
                rows = dest / f"{condition}.csv"
                export_rows(rows, data, donor, probs)
                verify_export(rows, data, metrics, len(cached["classes"]))
                results.append(dict(corpus=corpus, fold=fold, condition=condition, seed=offset+fold,
                                    n=len(labels), b2_uar=metrics["b2"]["uar"],
                                    poe_uar=metrics["fixed_poe"]["uar"], delta_pp=metrics["delta_uar_pp"]))
    with (output / "fold_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    for corpus in CORPORA:
        for condition in ("same_label", "different_label"):
            values = [r for r in results if r["corpus"] == corpus and r["condition"] == condition]
            print(corpus, condition, {k: np.mean([r[k] for r in values]) for k in ("b2_uar", "poe_uar", "delta_pp")})


if __name__ == "__main__":
    main()
