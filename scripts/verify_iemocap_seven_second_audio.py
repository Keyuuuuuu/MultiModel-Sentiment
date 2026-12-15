"""Compare all distributed seven-second speech crops with the original IEMOCAP WAVs."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import tarfile
import wave
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DISTRIBUTED = ROOT / "tmp/f0_sync/prepared_iemo_av_7s_16f.tar"
ORIGINAL = ROOT / "IEMOCAP_full_release.tar.gz"
MANIFEST = ROOT / "results/IEMOCAP/prep_7s_summary/manifest_av.jsonl"
OUTPUT = ROOT / "results/IEMOCAP_7S_AUDIO_AUDIT_001"


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def distribution_crops(records):
    crops = {}
    with tarfile.open(DISTRIBUTED, "r:") as archive:
        for item in archive:
            if not item.name.endswith(".npz"):
                continue
            sid = Path(item.name).stem
            meta = records[sid]
            with np.load(io.BytesIO(archive.extractfile(item).read()), allow_pickle=False) as arrays:
                details = json.loads(arrays["metadata_json"].item())
                samples = arrays["audio"]
                if (sid in crops or details["sample_id"] != sid or int(arrays["sample_rate"]) != 16000
                        or samples.dtype != np.float32 or samples.shape != (meta["audio_samples"],)):
                    raise ValueError(f"Unexpected distributed audio format for {sid}")
                start = meta["audio_start_s"] + details["crop_start_s"]
                crops[sid] = (round(16000 * start), round(16000 * (start + details["crop_duration_s"])),
                              len(samples), digest(samples.astype("<f4", copy=False).tobytes()))
    if crops.keys() != records.keys():
        raise ValueError("Missing or repeated distributed IDs")
    return crops


def compare_wavs(records, crops):
    wanted = {r["audio_member"]: sid for sid, r in records.items()}
    if len(wanted) != len(records):
        raise ValueError("WAV members must be unique")
    results = {}
    with tarfile.open(ORIGINAL, "r|gz", bufsize=1024 * 1024) as archive:
        for item in archive:
            key = item.name.removeprefix("./")
            if key not in wanted:
                continue
            sid = wanted[key]
            if sid in results:
                raise ValueError(f"Duplicate original WAV {sid}")
            original_bytes = archive.extractfile(item).read()
            wav_sha = digest(original_bytes)
            source_matches = wav_sha == records[sid]["preparation"]["source_audio_sha256"]
            with wave.open(io.BytesIO(original_bytes), "rb") as wav:
                if (wav.getframerate(), wav.getsampwidth(), wav.getcomptype()) != (16000, 2, "NONE"):
                    raise ValueError(f"Unexpected source encoding for {sid}")
                pcm = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").reshape(-1, wav.getnchannels())
            start, end, size, distributed_sha = crops[sid]
            excerpt = np.asarray(pcm[start:end, 0], dtype="<f4") / np.float32(32768)
            source_sha = digest(excerpt.tobytes())
            results[sid] = dict(sample_id=sid, original_wav_sha256=wav_sha,
                                original_matches_manifest=source_matches, first_sample=start,
                                samples=size, distributed_audio_sha256=distributed_sha,
                                decoded_audio_sha256=source_sha,
                                audio_equal=len(excerpt) == size and distributed_sha == source_sha)
            if len(results) % 500 == 0:
                print(f"{len(results)} matched names", flush=True)
            if len(results) == len(wanted):
                break
    if records.keys() != results.keys():
        raise ValueError(f"Missing original WAVs: {len(records.keys() - results.keys())}")
    return results


def main():
    rows = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines()]
    records = {row["sample_id"]: row for row in rows}
    if len(records) != len(rows):
        raise ValueError("Duplicate preparation ID")
    crops = distribution_crops(records)
    results = compare_wavs(records, crops)
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "waveform_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=next(iter(results.values())).keys())
        writer.writeheader()
        writer.writerows(results[sid] for sid in sorted(results))
    summary = dict(utterances=len(records),
                   raw_wavs_matching_historical_source_digest=sum(r["original_matches_manifest"] for r in results.values()),
                   identical_float32_crops=sum(r["audio_equal"] for r in results.values()),
                   total_float32_samples=sum(r["samples"] for r in results.values()),
                   distribution=str(DISTRIBUTED.relative_to(ROOT)), original=str(ORIGINAL.relative_to(ROOT)),
                   historical_manifest_sha256=digest(MANIFEST.read_bytes()),
                   scope="Distributed waveform versus original WAV cropped using the distributed audio timing. Original AutoDL processed face pixels are not present in the comparison.")
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
