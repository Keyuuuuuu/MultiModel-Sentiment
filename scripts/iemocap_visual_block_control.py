"""Replay aligned IEMOCAP MAE-DFER temporal masks and enumerate four-frame blocks."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch

import crema_interpretability_batch as original
from avemotion.train import autocast_context

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis/interpretability/emotion_universe/b2_raw"))
from run_b2_raw_branch import load_visual

OUT = ROOT / "results/IEMOCAP_VISUAL_BLOCK_001"
ARCHIVE = ROOT / "tmp/f0_sync/prepared_iemo_av_7s_16f.tar"
CODE = ROOT / "tmp/prepared_b2_pretrained.tar"
WEIGHTS = ROOT / "results/B2_colab/visual_iemo_7s_v3_mae_dfer/fold0/fit/best.pt"
ORIGINAL = ROOT / "results/TDQ_iemo/iemo_f0_mae_dfer_xai_aligned/sample_level_effects.csv"
STARTS = list(range(13))
ALIGNED = [0, 4, 8, 12]
BATCH = 16
SEED = 2026


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_inputs(tar, rows):
    frames, times, lengths = [], [], []
    for row in rows:
        sid = row["sample_id"]
        with tar.extractfile(f"av_minimal_7s_5492/npz/{sid}.npz") as stream:
            data = io.BytesIO(stream.read())
        with np.load(data, allow_pickle=False) as clip:
            mask = clip["frame_mask"].astype(bool)
            if mask.shape != (16,) or not mask.all():
                raise ValueError(f"{sid} does not have 16 valid frames")
            frames.append(original._visual_normalize_frames(original._decode_npz_frames(clip, sid)))
            times.append(torch.from_numpy(clip["frame_times_s"].astype("float32")))
            lengths.append(len(clip["audio"]))
    return torch.stack(frames), torch.stack(times), lengths


def summarize(rows):
    def avg(field):
        return float(np.mean([r[field] for r in rows]))

    return {
        "utterances": len(rows),
        "same_clean_top_class": sum(r["archived_class"] == r["clean_class"] for r in rows),
        "aligned_ranked_masks": sum(r["ranked_is_aligned"] for r in rows),
        "unique_highest_token_score": sum(r["unique_max"] for r in rows),
        "ranked_drop": avg("ranked_drop"),
        "aligned_block_drop": avg("aligned_drop"),
        "all_start_block_drop": avg("all_start_drop"),
        "paired_ranked_minus_aligned": avg("ranked_minus_aligned"),
        "paired_ranked_minus_all_start": avg("ranked_minus_all_start"),
        "dispersed_drop": avg("dispersed_drop"),
        "archived_ranked_drop": avg("archived_ranked_drop"),
        "archived_dispersed_drop": avg("archived_dispersed_drop"),
        "ranked_replay_mae": avg("ranked_replay_abs_error"),
        "dispersed_replay_mae": avg("dispersed_replay_abs_error"),
        "ranked_replay_correlation": float(np.corrcoef([r["ranked_drop"] for r in rows], [r["archived_ranked_drop"] for r in rows])[0, 1]),
        "dispersed_replay_correlation": float(np.corrcoef([r["dispersed_drop"] for r in rows], [r["archived_dispersed_drop"] for r in rows])[0, 1]),
    }


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    device = torch.device("cuda")
    weights = torch.load(WEIGHTS, map_location="cpu", weights_only=True, mmap=True)
    cfg = weights["metadata"]["config"]["model"]
    model = load_visual(CODE, cfg, len(weights["metadata"]["classes"]))
    model.load_state_dict(weights["state_dict"], strict=True)
    model.eval().to(device)
    del weights
    with ORIGINAL.open(newline="") as f:
        archive_rows = list(csv.DictReader(f))
    if len(archive_rows) != len(set(r["sample_id"] for r in archive_rows)) or len(archive_rows) != 1021:
        raise ValueError("Incomplete fixed cohort")
    rng = random.Random(SEED)
    rows = []
    with tarfile.open(ARCHIVE, "r:") as tar:
        for offset in range(0, len(archive_rows), BATCH):
            batch = archive_rows[offset:offset + BATCH]
            frames, times, lengths = load_inputs(tar, batch)
            frames, times = frames.to(device), times.to(device)
            masks = torch.ones(frames.shape[:2], dtype=torch.bool, device=device)
            def forward(images):
                with autocast_context(device, "bf16"):
                    return model({"frames": images, "frame_mask": masks, "frame_times_s": times})

            # A choice among K-1 audio controls consumes the shared Python RNG before
            # random frames are drawn. Its position does not depend on the winning window.
            for n in lengths:
                # The original routine uses a separate RNG for each other audio selector.
                wave = np.zeros(n, dtype=np.float32)
                original._select_audio_chunks(wave, wave, rng)
            random_masks = [rng.sample(range(16), 4) for _ in batch]
            clean = forward(frames)
            logits = clean["logits"].float().cpu()
            seq = clean["sequence"].float().cpu()
            if seq.shape[1] != 4:
                raise ValueError(f"Expected four temporal tokens, found {seq.shape[1]}")
            scores = (seq - seq.mean(1, keepdim=True)).norm(dim=-1)
            expanded = scores.repeat_interleave(4, dim=1)
            # Match the CPU topk, including tie order, in the original implementation.
            ranked = [s.topk(4).indices.sort().values.tolist() for s in expanded]
            readout = torch.tensor([int(r["visual_pred"]) for r in batch])
            probs = logits.softmax(-1)[torch.arange(len(batch)), readout]

            def drops(indices):
                edited = frames.clone()
                for i, index in enumerate(indices):
                    edited[i, index] = 0
                p = forward(edited)["logits"].float().cpu().softmax(-1)
                return (probs - p[torch.arange(len(batch)), readout]).numpy()

            block = np.stack([drops([list(range(s, s + 4))] * len(batch)) for s in STARTS], axis=1)
            ranked_drop = (np.array([block[i, ids[0]] for i, ids in enumerate(ranked)])
                           if all(ids == list(range(ids[0], ids[0]+4)) for ids in ranked)
                           else drops(ranked))
            dispersed = drops(random_masks)
            for i, item in enumerate(batch):
                a = float(block[i, ALIGNED].mean(dtype=np.float64))
                b = float(block[i].mean(dtype=np.float64))
                h = float(ranked_drop[i]); d = float(dispersed[i])
                prior_h = float(item["v_temp_top4_dp"]); prior_d = float(item["v_temp_rand4_dp"])
                rows.append(dict(sample_id=item["sample_id"], speaker=item["sample_id"][:5]+item["sample_id"].split("_")[-1][0],
                                 true_label=int(item["true_label"]), archived_class=int(readout[i]), clean_class=int(logits[i].argmax()),
                                 clean_readout_probability=float(probs[i]), ranked_indices=" ".join(map(str, ranked[i])),
                                 dispersed_indices=" ".join(map(str, sorted(random_masks[i]))),
                                 unique_max=int((scores[i] == scores[i].max()).sum()) == 1,
                                 ranked_is_aligned=ranked[i] in [list(range(s,s+4)) for s in ALIGNED],
                                 ranked_drop=h, aligned_drop=a, all_start_drop=b, dispersed_drop=d,
                                 ranked_minus_aligned=h-a, ranked_minus_all_start=h-b,
                                 archived_ranked_drop=prior_h, archived_dispersed_drop=prior_d,
                                 ranked_replay_abs_error=abs(h-prior_h), dispersed_replay_abs_error=abs(d-prior_d),
                                 **{f"block_start_{s}": float(block[i,s]) for s in STARTS}))
            print(f"{len(rows)}/{len(archive_rows)}", flush=True) if offset % (10 * BATCH) == 0 else None
    actors = sorted({r["speaker"] for r in rows})
    if actors != ["Ses02F","Ses02M"]:
        raise ValueError(f"Unexpected speakers: {actors}")
    with (OUT/"rows.csv").open("w", newline="", encoding="utf-8") as f:
        writer=csv.DictWriter(f, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    report = {"all": summarize(rows), "by_speaker": {a:summarize([r for r in rows if r["speaker"]==a]) for a in actors},
              "software": {"pytorch": torch.__version__, "gpu": torch.cuda.get_device_name(device), "autocast": "bfloat16"},
              "sha256": {str(p.relative_to(ROOT)): sha(p) for p in (ORIGINAL,WEIGHTS,ARCHIVE,CODE,Path(__file__).resolve(),OUT/"protocol.md",OUT/"rows.csv")}}
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(report["all"],indent=2))


if __name__ == "__main__":
    run()
