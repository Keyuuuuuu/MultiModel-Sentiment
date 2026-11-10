"""Deterministic metadata-only Full-IEMOCAP A000 train/validation cohorts.

Only the declared manifest, split and locked research-policy JSON files are
read. Media, prepared tensors, transcripts, checkpoints and predictions are
never opened. Saved media digests are declarations from the original manifest,
not a new verification of those external media bytes.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re


CLASSES = ["ang", "hap", "neu", "sad"]
PROTOCOL = "iemocap_full4_audio_only_3train_1val_1test_v1"
REAL_MANIFEST_SHA256 = "41176f851ecc0414872640ee34f1d7651dd7cde81a405cc4e5f3a1e6ea37db9a"
REAL_SPLIT_SHA256 = "7ec394e38a590969a89cdb56dffae3c2b655d6b089a3c20f56978a8e364f0c2a"
GROUPS = {"train": ["Session3", "Session4", "Session5"], "val": ["Session2"], "test": ["Session1"]}
POLICY_SHA256 = "ef51b95fa00e7a8e39513f41f7a632a87b72a071b01f52065690c707de5f1a7d"


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _duration(row):
    metadata = row.get("preparation", {})
    if not isinstance(metadata.get("crop_duration_s"), str):
        raise ValueError("Prepared crop duration must retain its original rational string")
    try:
        duration = Fraction(metadata["crop_duration_s"])
        first, last, rate = (metadata[key] for key in
                             ("first_source_sample", "last_source_sample_exclusive", "source_rate"))
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise ValueError("Exact prepared crop duration/sample metadata required") from error
    if (type(first) is not int or type(last) is not int or type(rate) is not int
            or rate != 16000 or not 0 <= first < last or not 1600 <= last - first <= 48000
            or duration != Fraction(last - first, rate)):
        raise ValueError("Prepared crop duration differs from exact source sample range")
    return duration


def _load_metadata(manifest, splits, *, synthetic=False):
    if type(synthetic) is not bool:
        raise ValueError("Explicit boolean synthetic metadata boundary required")
    manifest, splits = Path(manifest), Path(splits)
    if manifest.is_symlink() or splits.is_symlink():
        raise ValueError("Only original regular protocol metadata files accepted")
    if not 0 < manifest.stat().st_size <= 20 * 1024 * 1024 or not 0 < splits.stat().st_size <= 2 * 1024 * 1024:
        raise ValueError("Protocol metadata exceeds finite file-size bounds")
    source_hashes = dict(manifest_sha256=_sha(manifest), split_sha256=_sha(splits))
    if not synthetic and source_hashes != dict(manifest_sha256=REAL_MANIFEST_SHA256, split_sha256=REAL_SPLIT_SHA256):
        raise ValueError("Original Full5531 R5 manifest/split hashes required")
    rows = [json.loads(line) for line in manifest.read_text("utf-8").splitlines() if line.strip()]
    split = json.loads(splits.read_text("utf-8"))
    if (split.get("dataset") != "iemocap" or split.get("classes") != CLASSES or split.get("seed") != 2026
            or split.get("protocol") != PROTOCOL or split.get("input_modalities") != ["audio"]
            or split.get("eligible_as_paired_AV_parent") is not False
            or split.get("manifest_sha256") != source_hashes["manifest_sha256"]):
        raise ValueError("Exact standalone four-class seed2026 metadata protocol required")
    by_id = {}
    for row in rows:
        sid, label = row.get("sample_id"), row.get("label")
        if (not isinstance(sid, str) or re.fullmatch(r"Ses0[1-5][FM]_[A-Za-z0-9_]+_[FM][0-9]{3}", sid) is None
                or sid in by_id or type(label) is not int or label not in range(4)
                or row.get("label_name") != CLASSES[label] or row.get("dataset") != "iemocap"
                or row.get("cohort_protocol_id") != PROTOCOL or row.get("input_modalities") != ["audio"]
                or row.get("eligible_as_paired_AV_parent") is not False
                or re.fullmatch(r"Ses0[1-5][FM]", row.get("speaker", "")) is None
                or row.get("session") not in {f"Session{i}" for i in range(1, 6)}
                or row.get("group_id") != row.get("session")
                or row["speaker"][3:5] != "0" + row["session"][-1]
                or not _hash(row.get("prepared_sha256")) or type(row.get("prepared_bytes")) is not int
                or row["prepared_bytes"] <= 0):
            raise ValueError("Unique, class-aligned safe sample/speaker/protocol metadata required")
        metadata = row.get("preparation", {})
        if (metadata.get("sample_id") != sid or metadata.get("input_modalities") != ["audio"]
                or metadata.get("standalone_protocol") != PROTOCOL
                or metadata.get("eligible_as_paired_AV_parent") is not False
                or not _hash(metadata.get("source_audio_sha256"))
                or type(metadata.get("source_audio_bytes")) is not int or metadata["source_audio_bytes"] <= 0):
            raise ValueError("Prepared/source identity declarations must preserve standalone audio provenance")
        _duration(row)
        by_id[sid] = row
    if not synthetic and (len(rows) != 5531 or [sum(row["label"] == index for row in rows) for index in range(4)] != [1103, 1636, 1708, 1084]):
        raise ValueError("Original Full5531 metadata class/cohort coverage differs")
    folds = split.get("folds", [])
    fold0 = [fold for fold in folds if type(fold.get("fold")) is int and fold["fold"] == 0]
    if len(fold0) != 1 or fold0[0].get("group_assignments") != GROUPS:
        raise ValueError("Fixed fold0 three-train/one-val/one-test Session isolation required")
    fold = fold0[0]
    partition_ids = {}
    for partition in ("train", "val", "test"):
        ids = fold.get(partition)
        if (not isinstance(ids, list) or any(not isinstance(sid, str) or sid not in by_id for sid in ids)
                or len(set(ids)) != len(ids)
                or any(by_id[sid]["session"] not in GROUPS[partition] for sid in ids)):
            raise ValueError("Partition IDs must be unique and remain in the fixed Session groups")
        partition_ids[partition] = set(ids)
    if (set.union(*partition_ids.values()) != set(by_id)
            or any(partition_ids[a] & partition_ids[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test")))):
        raise ValueError("Fold0 partition coverage or isolation differs")
    if source_hashes != dict(manifest_sha256=_sha(manifest), split_sha256=_sha(splits)):
        raise ValueError("Protocol metadata changed during readback")
    return by_id, partition_ids, source_hashes


def audit_iemocap_metadata(manifest, splits, *, synthetic=False):
    """Summarize crop-duration availability without selecting or opening media."""
    by_id, partitions, hashes = _load_metadata(manifest, splits, synthetic=synthetic)
    result = dict(source_hashes=hashes, synthetic=synthetic, dataset="iemocap", protocol_id=PROTOCOL,
        classes=CLASSES, metadata_rows=len(by_id), duration_field="preparation.crop_duration_s",
        duration_verified_against="(last_source_sample_exclusive-first_source_sample)/source_rate",
        media_payload_opened=False, checkpoint_opened=False, predictions_used=False, partitions={})
    for partition in ("train", "val"):
        rows = [by_id[sid] for sid in partitions[partition]]
        speakers = sorted({row["speaker"] for row in rows})
        strata = []
        for speaker in speakers:
            for index, label in enumerate(CLASSES):
                candidates = [row for row in rows if row["speaker"] == speaker and row["label"] == index]
                count = sum(_duration(row) >= Fraction(3, 5) for row in candidates)
                strata.append(dict(speaker=speaker, class_name=label, metadata_candidates=len(candidates),
                                   eligible_at_least_0p6s=count, short_excluded=len(candidates)-count))
        result["partitions"][partition] = dict(metadata_samples=len(rows), speakers=speakers, strata=strata,
            short_excluded=sum(_duration(row) < Fraction(3, 5) for row in rows),
            insufficient_strata=sum(item["eligible_at_least_0p6s"] == 0 for item in strata))
    return result


def _policy(path):
    path = Path(path)
    if path.is_symlink() or not 0 < path.stat().st_size <= 64 * 1024 or _sha(path) != POLICY_SHA256:
        raise ValueError("Only the frozen IEMOCAP pilot v1 policy bytes are accepted")
    policy = json.loads(path.read_text("utf-8"))
    if (policy["dataset"] != "iemocap" or policy["protocol_id"] != PROTOCOL
            or policy["classes"] != CLASSES or policy["fold"] != 0 or policy["seed"] != 2026
            or policy["eligible_as_paired_AV_parent"] is not False):
        raise ValueError("Frozen policy standalone class/fold/seed contract differs")
    return policy


def _write(path, value):
    with Path(path).open("xb") as stream:
        stream.write(_canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def _candidate(row, partition):
    metadata = row["preparation"]
    label = CLASSES[row["label"]]
    original = row.get("original_label")
    if not isinstance(original, str) or original not in {"ang", "hap", "exc", "neu", "sad"}:
        raise ValueError("Original four-class or happy/excited source label metadata required")
    return dict(case_id=f"fold0:{partition}:{row['sample_id']}:{label}", partition=partition,
        speaker=row["speaker"], session=row["session"], sample_id=row["sample_id"],
        target_class=label, target_index=row["label"], original_label=original,
        prepared_sha256=row["prepared_sha256"], source_audio_sha256=metadata["source_audio_sha256"],
        prepared_bytes=row["prepared_bytes"], source_audio_bytes=metadata["source_audio_bytes"],
        prepared_samples=metadata["last_source_sample_exclusive"] - metadata["first_source_sample"],
        sample_rate=metadata["source_rate"], crop_duration_s=str(_duration(row)),
        first_source_sample=metadata["first_source_sample"],
        last_source_sample_exclusive=metadata["last_source_sample_exclusive"])


CANDIDATE_FIELDS = {"case_id", "partition", "speaker", "session", "sample_id", "target_class", "target_index",
    "original_label", "prepared_sha256", "source_audio_sha256", "prepared_bytes", "source_audio_bytes",
    "prepared_samples", "sample_rate", "crop_duration_s", "first_source_sample", "last_source_sample_exclusive"}


def _rank_candidates(candidates, policy):
    """Return all safe train/val ranks, selected cases and explicit shortages."""
    cohort = policy["cohort"]
    if not isinstance(candidates, list) or len(candidates) > 5531:
        raise ValueError("Finite candidate metadata cohort required")
    seen = set()
    for candidate in candidates:
        sid, partition, label = candidate["sample_id"], candidate["partition"], candidate["target_class"]
        parsed = re.fullmatch(r"Ses0([1-5])[FM]_[A-Za-z0-9_]+_([FM])[0-9]{3}", sid) if isinstance(sid, str) else None
        if (set(candidate) != CANDIDATE_FIELDS or sid in seen or partition not in cohort["partitions"]
                or candidate["speaker"] not in cohort["expected_speakers"][partition]
                or candidate["session"] not in GROUPS[partition] or label not in CLASSES
                or type(candidate["target_index"]) is not int or candidate["target_index"] != CLASSES.index(label)
                or candidate["case_id"] != f"fold0:{partition}:{sid}:{label}"
                or parsed is None or candidate["session"] != "Session" + parsed.group(1)
                or candidate["speaker"] != "Ses0" + parsed.group(1) + parsed.group(2)
                or not _hash(candidate["prepared_sha256"]) or not _hash(candidate["source_audio_sha256"])
                or not isinstance(candidate["original_label"], str)
                or ("hap" if candidate["original_label"] == "exc" else candidate["original_label"]) != label
                or any(type(candidate[key]) is not int or candidate[key] <= 0 for key in ("prepared_bytes", "source_audio_bytes"))
                or type(candidate["prepared_samples"]) is not int or not 1600 <= candidate["prepared_samples"] <= 48000
                or candidate["sample_rate"] != cohort["sample_rate"]
                or type(candidate["first_source_sample"]) is not int or type(candidate["last_source_sample_exclusive"]) is not int
                or not 0 <= candidate["first_source_sample"] < candidate["last_source_sample_exclusive"]
                or candidate["prepared_samples"] != candidate["last_source_sample_exclusive"] - candidate["first_source_sample"]
                or Fraction(candidate["crop_duration_s"]) != Fraction(candidate["prepared_samples"], cohort["sample_rate"])):
            raise ValueError("Safe class-aligned train/val candidate identity required")
        fields = [str(policy["seed"]), partition, candidate["speaker"], label, sid]
        if any(cohort["selection_separator"] in field for field in fields):
            raise ValueError("Selection identity cannot contain the locked field separator")
        seen.add(sid)
    ranked, selected, shortages, strata = [], [], [], []
    for partition in cohort["partitions"]:
        for speaker in cohort["expected_speakers"][partition]:
            for label in CLASSES:
                group = [dict(candidate) for candidate in candidates if candidate["partition"] == partition
                         and candidate["speaker"] == speaker and candidate["target_class"] == label]
                for candidate in group:
                    text = cohort["selection_separator"].join([str(policy["seed"]), partition, speaker, label, candidate["sample_id"]])
                    candidate["selection_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
                group.sort(key=lambda item: (item["selection_sha256"], item["sample_id"]))
                eligible_rank = 0
                for rank, candidate in enumerate(group, 1):
                    eligible = candidate["prepared_samples"] >= cohort["minimum_prepared_samples"]
                    eligible_rank += int(eligible)
                    chosen = eligible and eligible_rank <= cohort["quota_per_speaker_class"]
                    candidate.update(candidate_rank=rank, eligible=eligible,
                        eligible_rank=eligible_rank if eligible else None, selected=chosen,
                        exclusion_reason=None if eligible else "prepared_duration_below_9600_samples")
                    ranked.append(candidate)
                    if chosen:
                        selected.append(candidate)
                strata.append(dict(partition=partition, speaker=speaker, target_class=label,
                    candidate_count=len(group), eligible_count=eligible_rank,
                    selected_count=min(eligible_rank, cohort["quota_per_speaker_class"])))
                if eligible_rank < cohort["quota_per_speaker_class"]:
                    shortages.append(dict(partition=partition, speaker=speaker, target_class=label,
                        required=cohort["quota_per_speaker_class"], eligible=eligible_rank,
                        missing=cohort["quota_per_speaker_class"]-eligible_rank))
    return ranked, selected, shortages, strata


def _assemble(candidates, source_hashes, policy, synthetic):
    ranked, selected, shortages, strata = _rank_candidates(candidates, policy)
    selected_cases = [dict(candidate, **source_hashes, policy_sha256=POLICY_SHA256) for candidate in selected]
    train = [candidate for candidate in selected_cases if candidate["partition"] == "train"]
    first = min(train, key=lambda item: (item["selection_sha256"], item["sample_id"])) if train else None
    counts = {partition: sum(case["partition"] == partition for case in selected_cases) for partition in ("train", "val")}
    complete = not shortages and counts == policy["cohort"]["expected_selected_counts"]
    common = dict(schema_version=1, work_package="IEMOCAP-COHORT-001", dataset="iemocap", protocol_id=PROTOCOL,
        experiment_family="IEMO4-A000", classes=CLASSES, fold=0, seed=2026, input_modalities=["audio"],
        eligible_as_paired_AV_parent=False, metadata_only=True, real_media_opened=False,
        checkpoint_opened=False, predictions_or_attributions_used=False, execution_ready=False,
        policy_sha256=POLICY_SHA256, source_hashes=source_hashes, synthetic=synthetic,
        original_metadata_hashes_verified=not synthetic,
        media_hash_verification="declared_by_original_manifest_not_external_media_reread")
    ledger = dict(**common, candidates=ranked, test_ids_included=False)
    cohort = dict(**common, status="metadata_cohort_complete" if complete else "incomplete_insufficient_candidates",
        cases=selected_cases, selected_counts=counts, strata=strata, insufficient_strata=shortages,
        engineering_first_case_id=first["case_id"] if first is not None else None,
        candidate_counts={partition: sum(case["partition"] == partition for case in ranked) for partition in ("train", "val")},
        short_excluded_counts={partition: sum(case["partition"] == partition and not case["eligible"] for case in ranked)
                               for partition in ("train", "val")},
        test_ids_included=False, no_test_fill_or_replacement=True)
    return ledger, cohort


def plan_iemocap_cohort(manifest, splits, policy_path, directory, *, synthetic=False):
    """Freeze deterministic ranks and cases, opening protocol JSON only.

    synthetic=True exists solely for algorithm fixtures and is retained in all
    outputs. It cannot confer original-cohort metadata or execution readiness.
    """
    directory, manifest, splits, policy_path = map(Path, (directory, manifest, splits, policy_path))
    if directory.exists():
        raise FileExistsError("Cohort plans are immutable; choose a new unique directory")
    output = directory.resolve()
    if any(output.is_relative_to(path.resolve().parent) for path in (manifest, splits, policy_path)):
        raise ValueError("Cohort output must be outside original protocol and policy directories")
    policy = _policy(policy_path)
    source_sha256 = _sha(__file__)
    directory.mkdir(parents=True, exist_ok=False)
    _write(directory / "execution_claim.json", dict(work_package="IEMOCAP-COHORT-001", schema_version=1,
        policy_sha256=POLICY_SHA256, source_sha256=source_sha256, synthetic=synthetic,
        metadata_only=True, real_media_opened=False, checkpoint_opened=False, execution_ready=False,
        expected_original_manifest_sha256=REAL_MANIFEST_SHA256, expected_original_split_sha256=REAL_SPLIT_SHA256))
    try:
        by_id, partitions, hashes = _load_metadata(manifest, splits, synthetic=synthetic)
        candidates = [_candidate(by_id[sid], partition) for partition in ("train", "val") for sid in partitions[partition]]
        ledger, cohort = _assemble(candidates, hashes, policy, synthetic)
        with (directory / "policy.json").open("xb") as stream:
            stream.write(policy_path.read_bytes())
        _write(directory / "candidates.json", ledger)
        _write(directory / "cohort.json", cohort)
        if (_sha(manifest) != hashes["manifest_sha256"] or _sha(splits) != hashes["split_sha256"]
                or _sha(policy_path) != POLICY_SHA256 or _sha(__file__) != source_sha256):
            raise ValueError("Cohort source/policy metadata changed during planning")
        names = ("execution_claim.json", "policy.json", "candidates.json", "cohort.json")
        _write(directory / "manifest.json", dict(files=[dict(path=name, bytes=(directory/name).stat().st_size,
                                                             sha256=_sha(directory/name)) for name in names]))
        return verify_iemocap_cohort(directory)
    except BaseException as error:
        _write(directory / "failure.json", dict(error_type=type(error).__name__, message=str(error),
                                               retry_same_directory_allowed=False))
        raise


def verify_iemocap_cohort(directory, *, manifest=None, splits=None):
    """Read saved ranks/identities; optionally recheck original JSON, never media."""
    directory = Path(directory)
    if (directory / "failure.json").exists():
        raise ValueError("Failed cohort planning directory cannot be verified")
    inventory = json.loads((directory / "manifest.json").read_text("utf-8"))
    names = {"execution_claim.json", "policy.json", "candidates.json", "cohort.json"}
    if len(inventory["files"]) != len(names) or {item["path"] for item in inventory["files"]} != names:
        raise ValueError("Incomplete or redirected cohort inventory")
    for item in inventory["files"]:
        path = directory / item["path"]
        if (type(item["bytes"]) is not int or not 0 < item["bytes"] <= 32 * 1024 * 1024
                or path.is_symlink() or path.stat().st_size != item["bytes"] or _sha(path) != item["sha256"]):
            raise ValueError("Saved cohort evidence bytes changed")
    policy = _policy(directory / "policy.json")
    claim = json.loads((directory / "execution_claim.json").read_text("utf-8"))
    ledger, cohort = (json.loads((directory / name).read_text("utf-8")) for name in ("candidates.json", "cohort.json"))
    if (type(claim.get("synthetic")) is not bool or not _hash(claim.get("source_sha256"))
            or claim.get("policy_sha256") != POLICY_SHA256 or claim.get("metadata_only") is not True
            or claim.get("real_media_opened") is not False or claim.get("checkpoint_opened") is not False
            or claim.get("execution_ready") is not False):
        raise ValueError("Saved cohort claim scope differs")
    hashes = ledger["source_hashes"]
    if (set(hashes) != {"manifest_sha256", "split_sha256"} or not all(_hash(value) for value in hashes.values())
            or not claim["synthetic"] and hashes != dict(manifest_sha256=REAL_MANIFEST_SHA256, split_sha256=REAL_SPLIT_SHA256)):
        raise ValueError("Saved original metadata source identity differs")
    bases = [{key: row[key] for key in CANDIDATE_FIELDS} for row in ledger["candidates"]]
    expected_ledger, expected_cohort = _assemble(bases, hashes, policy, claim["synthetic"])
    if ledger != expected_ledger or cohort != expected_cohort:
        raise ValueError("Saved candidate ranks, eligibility or selected cohort differ from frozen algorithm")
    if (manifest is None) != (splits is None):
        raise ValueError("Original metadata readback requires both manifest and split JSON")
    if manifest is not None:
        by_id, partitions, actual_hashes = _load_metadata(manifest, splits, synthetic=claim["synthetic"])
        source_candidates = [_candidate(by_id[sid], partition) for partition in ("train", "val") for sid in partitions[partition]]
        if (actual_hashes != hashes or _assemble(source_candidates, hashes, policy, claim["synthetic"]) != (ledger, cohort)):
            raise ValueError("Saved cohort does not match the explicitly provided original metadata")
    if any(_sha(directory / item["path"]) != item["sha256"] for item in inventory["files"]):
        raise ValueError("Cohort evidence changed during readback")
    return dict(cohort=cohort, ledger=ledger,
                verification_scope="sealed_metadata_selection_consistency" if manifest is None else "original_JSON_metadata_and_selection_consistency")
