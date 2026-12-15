"""Plot the original and common-class selectors on the same recorded waveforms."""
import csv
import hashlib
import json
import wave
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

import build_interpretation as archive
import journal_style as journal


ROOT = archive.ROOT
OUT = ROOT / "thesis/ekf-preview/generated"
FIXED = ROOT / "results/AVREPLAY_FIXED_TARGET_001"


def main():
    journal.configure()
    with (FIXED / "paired_effects.csv").open(newline="", encoding="utf-8-sig") as file:
        margins = {r["id"]: r for r in csv.DictReader(file) if r["id"] in archive.CASES}
    js = (archive.SELF / "audio_index.js").read_text(encoding="utf-8").strip()
    media = json.loads(js.removeprefix("window.b2SelectionAudio = ").removesuffix(";"))
    hashes = json.loads((archive.SELF / "release_receipt.json").read_bytes())["files"]
    fig, axes = plt.subplots(2, 1, figsize=(journal.WIDTH, 3.85), sharex=True)
    fig.subplots_adjust(left=.18, right=.985, top=.92, bottom=.22, hspace=.54)
    longest = 0
    table = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{Fixed-class probability (\%)} & \multicolumn{2}{c}{Margin (pp)}\\",
             r"\cmidrule(lr){3-5}\cmidrule(l){6-7}",
             r"Clip & Gradient selector & Clean & Mute T & Mute C & $M_{\rm mute}$ & $M_{\rm noise}$\\", r"\midrule"]
    with ZipFile(archive.FULL / "aggregate/validation_readbacks.zip") as original:
        for i, (uid, ax) in enumerate(zip(archive.CASES, axes)):
            historical = json.loads(original.read(f"cases/{uid}/fusion.json"))
            fixed = json.loads((FIXED / "cases" / f"{uid}.json").read_bytes())
            clean_class = fixed["fixed_index"]
            if historical["classes"][clean_class] != historical["fixed_class"] or historical["fixed_class"] != fixed["foundation_class"]:
                raise ValueError(f"{uid}: readout class differs")
            entry = media[uid]
            audio = archive.TRACE.parent / entry["url"]
            if hashlib.sha256(audio.read_bytes()).hexdigest() != hashes[entry["url"]]:
                raise ValueError(f"{uid}: audio hash changed")
            with wave.open(str(audio), "rb") as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
                    raise ValueError(f"{uid}: unexpected source encoding")
                pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(float)
            offset = entry["model_start_s"]
            length = min(len(pcm), 48000)
            ax.axvspan(offset, offset + length / 16000, color=journal.CROP, zorder=0)
            x = np.arange(0, len(pcm), 64)
            low, high = np.minimum.reduceat(pcm, x), np.maximum.reduceat(pcm, x)
            peak = np.abs(pcm).max()
            ax.fill_between(x / 16000, 3.25 + .48 * low / peak, 3.25 + .48 * high / peak,
                            color=journal.BLUE, linewidth=.35)
            probs, delta = archive.case_readouts(historical)
            selectors = [("Speech, original", historical["windows"], probs, delta)]
            for name, key, windows in (("Speech, fixed class", "audio", "windows"), ("Fusion, fixed class", "fusion", "fusion_windows")):
                probabilities = ({k: edit["probabilities"] for k, edit in fixed[key].items()}
                                 if key == "audio" else fixed[key])
                values = {k: p[clean_class] for k, p in probabilities.items()}
                paired = [100 * (values["zero_top"] - values["zero_match"]),
                          100 * np.median([values[f"noise_{s}_top"] - values[f"noise_{s}_match"] for s in archive.SEEDS])]
                np.testing.assert_allclose(paired, [float(margins[uid][key + ending]) for ending in ("_zero", "_noise_median")], atol=1e-8, rtol=0)
                selectors.append((name, fixed[windows], values, paired))
            label = ("Sadness", "Disgust")[i]
            for j, (name, windows, values, paired) in enumerate(selectors):
                for role, color, edge, hatch in (("top", journal.BLUE, journal.BLUE, None),
                                                  ("match", "white", journal.RUST, "////")):
                    w = windows[role]
                    ax.broken_barh([(offset + w["start_sample"] / 16000, (w["end_sample"] - w["start_sample"]) / 16000)],
                                   (2-j-.16, .32), facecolors=color, edgecolors=edge, hatch=hatch, linewidth=.8)
                class_name = label if j == 0 else ""
                table.append(f"{class_name} & {name} & {100*values['clean']:.2f} & {100*values['zero_top']:.2f} & "
                             f"{100*values['zero_match']:.2f} & ${paired[0]:+.2f}$ & ${paired[1]:+.2f}$" + r"\\")
            journal.panel_title(ax, "ab"[i], label)
            ax.set_title(uid, loc="right", fontsize=8.5, color=journal.MID, pad=6)
            ax.set(yticks=[0, 1, 2, 3.25], yticklabels=["Fusion, fixed", "Speech, fixed", "Speech, original", "Waveform"], ylim=(-.40, 4))
            longest = max(longest, len(pcm) / 16000)
            if i == 0:
                table.append(r"\addlinespace[2pt]")
    axes[-1].set(xlim=(0, longest), xticks=np.arange(0, longest, .5), xlabel="Time from recording onset (s)")
    fig.legend(handles=[Patch(facecolor=journal.BLUE, label="Target"), Patch(facecolor="white", edgecolor=journal.RUST,
               hatch="////", label="RMS-matched control"), Patch(facecolor=journal.CROP, edgecolor="#B8C1C6", label="Model crop")],
               ncol=3, loc="lower center", bbox_to_anchor=(.56, .01))
    journal.save(fig, OUT / "rq3_replay.pdf")
    (OUT / "rq3_replay_rows.tex").write_text("\n".join(table + [r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
