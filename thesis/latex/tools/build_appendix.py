"""Recreate the pooled decision counts in the appendix directly from paired probabilities."""

from collections import Counter
import csv

from build_results import AUDIO, VIDEO, RESULTS, SETS, OUT, load_predictions


def decision_counts():
    records = []
    fold_details = []
    for i, corpus in enumerate(SETS):
        pooled = Counter()
        seen = set()
        for fold in range(5):
            names, audio = load_predictions(RESULTS / corpus / AUDIO[i], fold)
            video_names, visual = load_predictions(RESULTS / corpus / VIDEO[i], fold)
            assert names == video_names and audio.keys() == visual.keys()
            assert not seen.intersection(audio)
            seen.update(audio)
            counts = Counter()
            for uid, (label, speech) in audio.items():
                target, face = visual[uid]
                assert label == target
                combined = [0.6 * a + 0.4 * v for a, v in zip(speech, face)]
                index = range(len(names))
                speech_pred = max(index, key=speech.__getitem__)
                visual_pred = max(index, key=face.__getitem__)
                a_ok = speech_pred == label
                v_ok = visual_pred == label
                av_ok = max(index, key=combined.__getitem__) == label
                counts["total"] += 1
                counts["audio_wrong"] += not a_ok
                counts["video_correct_audio_wrong"] += v_ok and not a_ok
                counts["visual_correction_used"] += v_ok and not a_ok and av_ok
                counts["recovered"] += av_ok and not a_ok
                counts["lost"] += a_ok and not av_ok
                counts["both_wrong_recovered"] += av_ok and not (v_ok or a_ok)
                counts["distinct_wrong_predictions"] += not (v_ok or a_ok) and speech_pred != visual_pred
                counts["audio_correct"] += a_ok
                counts["combined_correct"] += av_ok
            assert counts["recovered"] - counts["lost"] == counts["combined_correct"] - counts["audio_correct"]
            assert counts["visual_correction_used"] + counts["both_wrong_recovered"] == counts["recovered"]
            fold_details.append({"corpus": corpus, "fold": fold, **counts})
            pooled.update(counts)
        assert len(seen) == pooled["total"]
        records.append((corpus, pooled))
    return records, fold_details


def main():
    records, details = decision_counts()
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "appendix_decisions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    labels = {
        "total": "All test utterances",
        "audio_wrong": "Speech branch incorrect",
        "video_correct_audio_wrong": "Speech incorrect, visual correct",
        "visual_correction_used": r"\quad Of these, fusion correct",
        "recovered": "Speech incorrect, fusion correct",
        "lost": "Speech correct, fusion incorrect",
        "both_wrong_recovered": "Both branches incorrect, fusion correct",
    }
    lines = [r"\begin{tabular}{@{}lrr@{}}", r"\toprule", r"Classification outcome & CREMA-D & IEMOCAP \\", r"\midrule"]
    for key, label in labels.items():
        if key in {"recovered", "both_wrong_recovered"}:
            lines.append(r"\addlinespace[2pt]")
        lines.append(" & ".join([label] + [f"{row[key]:,}" for _, row in records]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (OUT / "appendix_decisions.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
