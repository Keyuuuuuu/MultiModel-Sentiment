"""Reconstruct B2 activation counts and the within-head intervention from predictions."""
import csv
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[3]
RECORDS = ROOT / "results/B2_FIVE_FOLD_VALIDATION_STRESS/ood_intervention"
TABLE = ROOT / "thesis/ekf-preview/generated/ood_sensitivity.tex"


def fold_uar(rows, prediction):
    labels = sorted({row["target_label"] for row in rows})
    recalls = []
    for label in labels:
        group = [row for row in rows if row["target_label"] == label]
        recalls.append(mean(row[prediction] == label for row in group))
    return mean(recalls)


def summarize(folder):
    clean_active = noisy_active = changed = 0
    before, after, seen = [], [], set()
    for fold in range(5):
        batches = []
        for condition in ("waveform_clean", "audio_snr_0db"):
            path = folder / f"fold{fold}" / f"{condition}.csv"
            with path.open(encoding="utf-8-sig", newline="") as stream:
                batches.append(list(csv.DictReader(stream)))
        clean, noisy = batches
        identities = [(r["target_id"], r["target_label"]) for r in clean]
        noisy_ids = [(r["target_id"], r["target_label"]) for r in noisy]
        ids = {identity for identity, _ in identities}
        if identities != noisy_ids or len(ids) != len(clean) or ids & seen:
            raise ValueError(f"{folder} fold {fold}: unmatched or duplicate observations")
        seen.update(ids)
        clean_active += sum(float(r["d_ood_a"]) > 0 for r in clean)
        noisy_active += sum(float(r["d_ood_a"]) > 0 for r in noisy)
        changed += sum(r["b2"] != r["b2_zero_scores"] for r in noisy)
        before.append(fold_uar(noisy, "b2"))
        after.append(fold_uar(noisy, "b2_zero_scores"))
    return len(seen), clean_active, noisy_active, changed, 100 * mean(before), 100 * mean(after)


def main():
    rows = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
            r"& & \multicolumn{2}{c}{Audio score $>0$} & \multicolumn{4}{c}{0 dB speech noise}\\",
            r"\cmidrule(lr){3-4}\cmidrule(l){5-8}",
            r"Fitted model & $N$ & Clean & 0 dB & Changed & UAR & Zeroed & $\Delta$\\",
            r"\midrule"]
    models = [("CREMA-D, earlier", "first_transfer/CREMA-D"),
              ("CREMA-D, current", "CREMA-D"), ("IEMOCAP, current", "IEMOCAP")]
    for label, folder in models:
        n, clean, noise, changed, before, after = summarize(RECORDS / folder)
        rows.append(f"{label} & {n:,} & {clean:,} & {noise:,} & {changed:,} & "
                    f"{before:.2f} & {after:.2f} & \\({before - after:+.2f}\\)" + r"\\")
    TABLE.write_text("\n".join(rows + [r"\bottomrule", r"\end{tabular}", ""]), encoding="utf-8")


if __name__ == "__main__":
    main()
