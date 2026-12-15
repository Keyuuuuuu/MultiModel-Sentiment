"""Build auditable paired cohorts. Labels are never inferred from model outputs."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

CLASSES = {"crema": ["ang", "dis", "fea", "hap", "neu", "sad"],
           "iemocap": ["ang", "hap", "neu", "sad"],
           "meld4": ["ang", "hap", "neu", "sad"]}
KNOWN_BAD_CREMA = {
    "1076_MTI_NEU_XX": "Official README: video very short / no audio",
    "1076_MTI_SAD_XX": "Official README: video error picture and invalid WAV",
    "1064_TIE_SAD_XX": "Official README: video has no duration",
    "1064_IEO_DIS_MD": "Official README: video contains all emotions, wrong clip",
}
IEMO_LINE = re.compile(
    r"^\[\s*([\d.]+)\s*-\s*([\d.]+)\s*\]\s+(\S+)\s+(\w+)\s+\[")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assert_media_file(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty media: {path}")
    with path.open("rb") as f:
        if f.read(80).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"Git LFS pointer instead of media: {path}; run git lfs pull")


def read_manifest(path, *, require_prepared=False):
    path = Path(path)
    records = []
    with path.open(encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
                records.append(row)
    validate_records(records, require_prepared=require_prepared)
    return records


def validate_records(records, *, require_prepared=False):
    if not records:
        raise ValueError("Empty cohort")
    seen = set()
    dataset = records[0].get("dataset")
    if dataset not in CLASSES:
        raise ValueError(f"Unknown dataset: {dataset}")
    req_fields = ["sample_id", "dataset", "label", "label_name", "speaker", "group_id"]
    if dataset != "meld4":
        req_fields.append("session")
    for row in records:
        for field in req_fields:
            if field not in row:
                raise ValueError(f"Missing {field}: {row}")
        sid = row["sample_id"]
        if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", sid):
            raise ValueError(f"Unsafe sample_id: {sid}")
        if sid in seen:
            raise ValueError(f"Duplicate sample_id: {sid}")
        seen.add(sid)
        if row["dataset"] != dataset:
            raise ValueError("Use separate manifests/protocols for different datasets")
        label = row["label"]
        if type(label) is not int or not 0 <= label < len(CLASSES[dataset]):
            raise ValueError(f"Invalid label: {sid}")
        if row["label_name"] != CLASSES[dataset][label]:
            raise ValueError(f"Inconsistent class order: {sid}")
        str_fields = ["speaker", "group_id"] if dataset == "meld4" else ["speaker", "session", "group_id"]
        if not all(isinstance(row[x], str) and row[x] for x in str_fields):
            raise ValueError(f"Empty speaker/session/group: {sid}")
        if dataset in {"crema", "iemocap"}:
            expected_group = row["speaker"] if dataset == "crema" else row["session"]
            if row["group_id"] != expected_group:
                raise ValueError(f"Grouping must be actor for CREMA or session for IEMOCAP: {sid}")
        if require_prepared and not Path(row.get("prepared_path", "")).is_file():
            raise ValueError(f"Missing prepared NPZ: {sid}")
    return records


def write_manifest(path, records):
    validate_records(records)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in sorted(records, key=lambda r: r["sample_id"]):
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


def build_crema(root, exclusions=None):
    root = Path(root).resolve()
    exclusions = exclusions or {}
    records, excluded = [], []
    wavs = sorted((root / "AudioWAV").glob("*.wav"))
    if not wavs:
        raise ValueError(f"No AudioWAV/*.wav under {root}")
    for wav in wavs:
        sid = wav.stem
        parts = sid.split("_")
        if len(parts) != 4 or not re.fullmatch(r"\d{4}", parts[0]):
            raise ValueError(f"Unrecognized CREMA filename: {wav.name}")
        reason = exclusions.get(sid) or KNOWN_BAD_CREMA.get(sid)
        if reason:
            excluded.append({"sample_id": sid, "reason": reason})
            continue
        emo = parts[2].lower()
        if emo not in CLASSES["crema"]:
            raise ValueError(f"Unknown intended emotion: {sid}")
        video = root / "VideoFlash" / f"{sid}.flv"
        assert_media_file(wav)
        assert_media_file(video)
        records.append({"sample_id": sid, "dataset": "crema", "label": CLASSES["crema"].index(emo),
                        "label_name": emo, "label_source": "filename_intended_emotion",
                        "speaker": parts[0], "session": parts[0], "group_id": parts[0],
                        "dialog_id": sid, "sentence_id": parts[1], "intensity": parts[3],
                        "audio_path": str(wav), "video_path": str(video),
                        "audio_start_s": 0.0, "video_start_s": 0.0, "duration_s": None})
    return records, excluded


def parse_iemocap_line(line):
    match = IEMO_LINE.match(line.strip())
    if not match:
        if re.match(r"^\[\s*\d", line.strip()):
            raise ValueError(f"Malformed IEMOCAP annotation: {line}")
        return None
    start, end, sid, emotion = match.groups()
    start, end = float(start), float(end)
    if start < 0 or end <= start:
        raise ValueError(f"Invalid annotation interval: {line}")
    return {"sample_id": sid, "start": start, "end": end, "emotion": emotion}


def build_iemocap(root, exclusions=None):
    root = Path(root).resolve()
    exclusions = exclusions or {}
    records, excluded = [], []
    annotation_files = sorted(root.glob("Session*/dialog/EmoEvaluation/*.txt"))
    if not annotation_files:
        raise ValueError(f"No Session*/dialog/EmoEvaluation/*.txt under {root}")
    for annotation in annotation_files:
        session_root = annotation.parents[2]
        session = session_root.name
        dialog = annotation.stem
        videos = [session_root / "dialog" / "avi" / "DivX" / f"{dialog}.avi",
                  session_root / "dialog" / "avi" / f"{dialog}.avi"]
        matches = [v for v in videos if v.is_file()]
        if len(matches) != 1:
            raise ValueError(f"Expected one original dialog video for {dialog}, found {matches}")
        video = matches[0]
        assert_media_file(video)
        for line in annotation.read_text(encoding="utf-8-sig").splitlines():
            parsed = parse_iemocap_line(line)
            if parsed is None:
                continue
            sid, emotion = parsed["sample_id"], parsed["emotion"]
            if not sid.startswith(dialog + "_"):
                raise ValueError(f"Annotation/dialog mismatch: {sid} / {dialog}")
            if sid in exclusions:
                excluded.append({"sample_id": sid, "reason": exclusions[sid]})
                continue
            mapped = "hap" if emotion == "exc" else emotion
            if mapped not in CLASSES["iemocap"]:
                excluded.append({"sample_id": sid, "reason": f"Outside Full4 label protocol: {emotion}"})
                continue
            suffix = sid.rsplit("_", 1)[-1]
            if not re.fullmatch(r"[FM]\d+", suffix):
                raise ValueError(f"Cannot identify target speaker: {sid}")
            speaker = sid[:5] + suffix[0]  # Ses01 + F or M, not dialog prefix actor.
            wav = session_root / "sentences" / "wav" / dialog / f"{sid}.wav"
            assert_media_file(wav)
            records.append({"sample_id": sid, "dataset": "iemocap", "label": CLASSES["iemocap"].index(mapped),
                            "label_name": mapped, "original_label": emotion,
                            "label_source": str(annotation), "speaker": speaker,
                            "session": session, "group_id": session, "dialog_id": dialog,
                            "subset": "improvised" if "impro" in dialog else "scripted",
                            "audio_path": str(wav), "video_path": str(video),
                            "audio_start_s": 0.0, "video_start_s": parsed["start"],
                            "duration_s": parsed["end"] - parsed["start"]})
    return records, excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=list(CLASSES), required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--exclude-file", help="JSON object {sample_id: specific reason}; audited cohort exclusions")
    args = parser.parse_args()
    exclusions = json.loads(Path(args.exclude_file).read_text(encoding="utf-8-sig")) if args.exclude_file else {}
    if not isinstance(exclusions, dict) or any(not isinstance(v, str) or not v.strip() for v in exclusions.values()):
        raise ValueError("Exclusion file must map sample IDs to nonempty reasons")
    records, excluded = (build_crema if args.dataset == "crema" else build_iemocap)(args.root, exclusions)
    missing = set(exclusions) - {r["sample_id"] for r in excluded}
    if missing:
        raise ValueError(f"Exclusion IDs not found in source dataset: {sorted(missing)}")
    write_manifest(args.output, records)
    report = {"dataset": args.dataset, "cohort_size": len(records), "classes": CLASSES[args.dataset],
              "class_counts": dict(Counter(r["label_name"] for r in records)),
              "groups": len({r["group_id"] for r in records}), "exclusions": excluded,
              "manifest_sha256": sha256_file(args.output), "stage": "raw_manifest_not_yet_media_validated"}
    Path(args.output + ".audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.dataset == "iemocap":
        template = Path(args.output + ".rois.template.csv")
        if not template.exists():
            fields = ["dialog_id", "speaker", "video_path", "x0", "y0", "x1", "y1", "confirmed"]
            with template.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                for dialog, speaker, video in sorted({(r["dialog_id"], r["speaker"], r["video_path"]) for r in records}):
                    writer.writerow({"dialog_id": dialog, "speaker": speaker, "video_path": video,
                                     "x0": "", "y0": "", "x1": "", "y1": "", "confirmed": "false"})
    print(json.dumps({k: v for k, v in report.items() if k != "exclusions"}, indent=2))


if __name__ == "__main__":
    main()
