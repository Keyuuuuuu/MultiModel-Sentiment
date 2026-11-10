"""Prepare verified CREMA pairs while downloading; publish only the complete cohort.

Each successful pair has an immutable receipt beside the versioned NPZ directory.
Interrupted runs reuse only receipt-backed NPZs whose hashes still match. This
script never starts training and never silently excludes a preprocessing failure.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import re
import time

from avemotion.manifest import (CLASSES, KNOWN_BAD_CREMA, build_crema,
                               read_manifest, sha256_file, validate_records,
                               write_manifest)

REPOSITORY = "CheyneyComputerScience/CREMA-D"
REVISION = "1658cd342dff90010aa843eaeebd53610a08b1dc"
FULL_SAMPLES = 7442
_WORKER_DETECTOR = None
_WORKER_FACE_HASH = None
# Only documented per-clip media checks are recoverable for audit-all. Source
# integrity, existing artifacts, identity and unexpected program errors stay fatal.
QUALITY_ERRORS = (
    "Invalid audio stream", "Expected mono target utterance WAV",
    "Cannot open source video", "Cannot determine video duration",
    "CREMA WAV/video duration mismatch", "Audio/annotation duration mismatch",
    "Video ends before utterance", "Shared interval shorter than",
    "Prepared audio is invalid or too short", "Cannot decode video",
    "Video has invalid frame count or FPS", "No video frames inside shared interval",
    "Requested synchronized frame falls outside video", "Video decoder cannot seek",
    "Video decoding failure", "Inaccurate frame seek", "Video spatial resolution changes",
    "Confirmed target ROI is too small", "Expected one face inside target ROI",
    "Invalid face detector geometry", "Expected nonempty finite [N,4] xyxy face boxes",
    "Invalid face geometry", "Face crop is too small", "Target-clipped face crop is too small",
)


def is_quality_error(error):
    return isinstance(error, ValueError) and str(error).startswith(QUALITY_ERRORS)


def is_saved_quality_error(item):
    message = item.get("error", "")
    return (item.get("sample_id") is not None and message.startswith("ValueError: ")
            and message[len("ValueError: "):].startswith(QUALITY_ERRORS))


class SafePause(Exception):
    """Internal control flow; pausing preserves success receipts and is not a failure."""


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, value, *, immutable=False):
    """Atomic and durable; immutable artifacts may only be reused identically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        if read_json(path) != value:
            raise ValueError(f"Refusing to overwrite existing artifact: {path}")
        return
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


@contextmanager
def single_process_lock(state_dir):
    """Only one worker may own the immutable pair receipts / formal v1 outputs."""
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    lock = state_dir / "worker.lock"
    if lock.exists():
        pid = int(lock.read_text())
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            lock.unlink()  # Dead owner; retain its actual artifacts.
        else:
            raise RuntimeError(f"Streaming preprocessing is already running: PID {pid}")
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w") as handle:
        handle.write(str(os.getpid()))
        handle.flush()
        os.fsync(handle.fileno())
    try:
        yield
    finally:
        if lock.exists() and lock.read_text() == str(os.getpid()):
            lock.unlink()


def pair_record(root, sid):
    """Same fields/labels as build_crema; final publication rechecks equality."""
    parts = sid.split("_")
    if len(parts) != 4 or not re.fullmatch(r"\d{4}", parts[0]):
        raise ValueError(f"Unrecognized CREMA filename: {sid}")
    if not re.fullmatch(r"[A-Za-z0-9_]+", sid):
        raise ValueError(f"Unsafe CREMA sample ID: {sid}")
    emotion = parts[2].lower()
    if emotion not in CLASSES["crema"]:
        raise ValueError(f"Unknown intended emotion: {sid}")
    return {"sample_id": sid, "dataset": "crema", "label": CLASSES["crema"].index(emotion),
            "label_name": emotion, "label_source": "filename_intended_emotion",
            "speaker": parts[0], "session": parts[0], "group_id": parts[0],
            "dialog_id": sid, "sentence_id": parts[1], "intensity": parts[3],
            "audio_path": str(root / "AudioWAV" / f"{sid}.wav"),
            "video_path": str(root / "VideoFlash" / f"{sid}.flv"),
            "audio_start_s": 0.0, "video_start_s": 0.0, "duration_s": None}


def initialize_worker(face_model, expected_hash):
    """A process owns its YuNet detector; no detector is shared across workers."""
    global _WORKER_DETECTOR, _WORKER_FACE_HASH
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    import cv2
    cv2.setNumThreads(1)
    _WORKER_FACE_HASH = sha256_file(face_model)
    if _WORKER_FACE_HASH != expected_hash:
        raise ValueError("Face detector model changed before worker initialization")
    _WORKER_DETECTOR = cv2.FaceDetectorYN.create(str(face_model), "", (320, 320), .9, .3, 5000)


def prepare_worker(row, output_dir):
    from avemotion.prepare import prepare_record
    return prepare_record(row, output_dir, _WORKER_DETECTOR, {}, max_seconds=3,
                          frames=16, tolerance=.25, face_model_sha256=_WORKER_FACE_HASH)


class StreamPreparer:
    def __init__(self, root, project, status_path, download_status_path, *,
                 face_model_sha256, detector=None, prepare_fn=None,
                 gallery_fn=None, expected_samples=FULL_SAMPLES, workers=1,
                 face_model=None, stop_file=None, audit_all=False):
        self.root, self.project = Path(root).resolve(), Path(project).resolve()
        self.status_path, self.download_status_path = Path(status_path), Path(download_status_path)
        self.data = self.project / "data"
        self.output_dir = self.data / "crema_npz_v1"
        self.state_dir = self.data / "crema_stream_v1"
        self.results_dir = self.state_dir / "results"
        self.errors_dir = self.state_dir / "errors"
        self.audit_path = self.data / "crema_prepared_v1.jsonl.audit.json"
        self.index_path = self.root / "source_pointer_index.json"
        self.receipt_path = self.root / "download_receipt.json"
        self.index = read_json(self.index_path)
        self.expected_samples = expected_samples
        self.files, self.rows = self._validate_index()
        self.exclusions = [{"sample_id": sid, "reason": KNOWN_BAD_CREMA[sid]}
                           for sid in sorted(set(self.rows) & set(KNOWN_BAD_CREMA))]
        self.expected_ids = set(self.rows) - set(KNOWN_BAD_CREMA)
        self.face_hash, self.detector = face_model_sha256, detector
        if type(workers) is not int or workers < 1:
            raise ValueError("workers must be a positive integer")
        if workers > 1 and face_model is None:
            raise ValueError("Parallel workers require an explicit YuNet model path")
        self.workers, self.face_model = workers, face_model
        self.stop_file = Path(stop_file) if stop_file else None
        self.paused = False
        self.audit_all, self.audit_finished = audit_all, False
        if prepare_fn is None:
            from avemotion.prepare import prepare_record
            prepare_fn = prepare_record
        self.prepare_fn, self.gallery_fn = prepare_fn, gallery_fn
        self.results, self.failures = {}, []
        self.loaded = False
        self.download_complete = False
        self.started_at = utc_now()
        self.identity = {"schema_version": 1, "repository": REPOSITORY, "revision": REVISION,
                         "source_pointer_index_sha256": sha256_file(self.index_path),
                         "root": str(self.root), "output_dir": str(self.output_dir),
                         "expected_samples": expected_samples,
                         "settings": {"max_seconds": 3, "frames": 16, "duration_tolerance": .25,
                                      "face_model_sha256": self.face_hash, "split_seed": 2026}}

    def _validate_index(self):
        if self.index.get("repository") != REPOSITORY or self.index.get("revision") != REVISION:
            raise ValueError("Source index must identify the locked official CREMA-D commit")
        files = self.index.get("files")
        if not isinstance(files, dict) or len(files) != 2 * self.expected_samples:
            raise ValueError("Official source index does not contain the full audio/video file count")
        pairs = {}
        for relative, item in files.items():
            path = PurePosixPath(relative)
            if (path.is_absolute() or len(path.parts) != 2 or ".." in path.parts
                    or item.get("path") != relative):
                raise ValueError(f"Unsafe or inconsistent index path: {relative}")
            expected_suffix = {"AudioWAV": ".wav", "VideoFlash": ".flv"}.get(path.parts[0])
            if expected_suffix is None or path.suffix != expected_suffix:
                raise ValueError(f"Unexpected source modality: {relative}")
            if (type(item.get("bytes")) is not int or item["bytes"] <= 0
                    or not re.fullmatch(r"[a-f0-9]{64}", item.get("sha256", ""))):
                raise ValueError(f"Missing valid official size / SHA256: {relative}")
            pairs.setdefault(path.stem, set()).add(path.parts[0])
        if len(pairs) != self.expected_samples or any(v != {"AudioWAV", "VideoFlash"} for v in pairs.values()):
            raise ValueError("Official source index is not a complete paired cohort")
        rows = {sid: pair_record(self.root, sid) for sid in sorted(pairs)}
        if self.expected_samples == FULL_SAMPLES:
            if len({r["speaker"] for r in rows.values()}) != 91 or not set(KNOWN_BAD_CREMA) <= set(rows):
                raise ValueError("Official full cohort requires 91 actors and all documented known-bad source clips")
        return files, rows

    def _sources(self, sid):
        return {name: self.files[f"{folder}/{sid}{suffix}"]
                for name, folder, suffix in [("audio", "AudioWAV", ".wav"), ("video", "VideoFlash", ".flv")]}

    def _check_file(self, item):
        path = self.root / item["path"]
        if not path.resolve().is_relative_to(self.root):
            raise ValueError(f"Source path escapes dataset root: {item['path']}")
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Source missing / official byte-size mismatch: {item['path']}")
        if sha256_file(path) != item["sha256"]:
            raise ValueError(f"Official source SHA256 mismatch: {item['path']}")

    def _check_download_status(self):
        if self.download_status_path.exists():
            download = read_json(self.download_status_path)
            if download.get("status") == "failed":
                raise RuntimeError(f"Full download failed: {download.get('error', 'inspect download status/log')}")

    def _load_results(self):
        save_json(self.state_dir / "identity.json", self.identity, immutable=True)
        self.failures = [read_json(p) for p in sorted(self.errors_dir.glob("*.json"))]
        if (self.state_dir / "fatal_error.json").exists():
            self.failures.append(read_json(self.state_dir / "fatal_error.json"))
        if self.failures and (not self.audit_all or any(
                item.get("sample_id") not in self.expected_ids or not is_saved_quality_error(item)
                for item in self.failures)):
            raise ValueError("Unresolved persisted preprocessing failures; inspect per-sample audit")
        for path in sorted(self.results_dir.glob("*.json")):
            item = read_json(path)
            sid = item.get("sample_id")
            if sid not in self.expected_ids or path.stem != sid or sid in self.results:
                raise ValueError(f"Unexpected / duplicate saved result: {path}")
            if item.get("sources") != self._sources(sid) or item.get("raw_record") != self.rows[sid]:
                raise ValueError(f"Saved result provenance mismatch: {sid}")
            prepared = item["prepared"]
            target = self.output_dir / f"{sid}.npz"
            if prepared.get("prepared_path") != str(target) or not target.is_file():
                raise ValueError(f"Saved result does not identify its completed NPZ: {sid}")
            if sha256_file(target) != prepared.get("prepared_sha256"):
                raise ValueError(f"Completed NPZ hash mismatch; retained without overwrite: {sid}")
            if any(prepared.get(key) != value for key, value in self.rows[sid].items()):
                raise ValueError(f"Saved prepared record changed raw cohort fields: {sid}")
            self.results[sid] = prepared
        for target in self.output_dir.glob("*.npz"):
            if target.stem not in self.results:
                raise ValueError(f"Unreceipted NPZ; retained for investigation without overwrite: {target}")
        self.loaded = True

    def _receipt_files(self, receipt):
        if (receipt.get("repository") != REPOSITORY or receipt.get("revision") != REVISION
                or receipt.get("scope") != "full"):
            raise ValueError("Download receipt is not the locked official full-data run")
        selected = receipt.get("selected_ids", [])
        if len(selected) != len(set(selected)) or set(selected) != set(self.rows):
            raise ValueError("Download receipt selected_ids differs from the official full index")
        if receipt.get("expected_files") != len(self.files):
            raise ValueError("Download receipt expected file count differs from official index")
        if receipt.get("errors"):
            raise ValueError(f"Download receipt contains unresolved errors: {receipt['errors']}")
        verified = {}
        for item in receipt.get("files", []):
            relative = item.get("path")
            if relative in verified or relative not in self.files:
                raise ValueError(f"Unknown / duplicate downloaded source: {relative}")
            official = self.files[relative]
            if any(item.get(key) != official[key] for key in ("path", "bytes", "sha256")):
                raise ValueError(f"Receipt disagrees with official source index: {relative}")
            verified[relative] = item
        if receipt.get("verified_files") != len(verified):
            raise ValueError("Download receipt verified file count is inconsistent")
        if receipt.get("all_verified") is True and set(verified) != set(self.files):
            raise ValueError("Download reports completion without every official source file")
        return verified

    def _status(self, status, stage, **extra):
        value = {"status": status, "stage": stage, "pid": os.getpid(),
                 "started_at": self.started_at, "updated_at": utc_now(),
                 "prepared_count": len(self.results), "expected_count": len(self.expected_ids),
                 "failed_count": len(self.failures), "known_bad_excluded_count": len(self.exclusions),
                 "download_all_verified": self.download_complete,
                 "workers": self.workers, "audit_all": self.audit_all,
                 "audited_count": len(self.results) + len({r.get("sample_id") for r in self.failures if r.get("sample_id") in self.expected_ids}),
                 **extra}
        save_json(self.status_path, value)

    def _audit(self, *, published=False):
        prepared = list(self.results.values())
        failure_ids = {r.get("sample_id") for r in self.failures}
        distributions = {}
        for name, rows in [("requested", [self.rows[i] for i in sorted(self.expected_ids)]),
                           ("prepared", prepared), ("failed", [self.rows[i] for i in failure_ids if i in self.rows])]:
            distributions[name] = {"by_label": dict(Counter(r["label_name"] for r in rows)),
                                   "by_speaker": dict(Counter(r["speaker"] for r in rows)),
                                   "by_session": dict(Counter(r["session"] for r in rows))}
        report = {**self.identity, "updated_at": utc_now(), "requested": len(self.expected_ids),
                  "prepared": len(prepared), "failures": self.failures, "exclusions": self.exclusions,
                  "manifest_published": published, "download_all_verified": self.download_complete,
                  "audit_all": self.audit_all,
                  "cohort_distributions": distributions,
                  "caution": "OpenCV timestamps assume CFR; review target identity, timestamps and alignment before training"}
        save_json(self.audit_path, report)
        return report

    def _record_error(self, error, sid=None):
        item = {"sample_id": sid, "error": f"{type(error).__name__}: {error}", "at": utc_now()}
        if sid:
            save_json(self.errors_dir / f"{sid}.json", item, immutable=True)
        else:
            save_json(self.state_dir / "fatal_error.json", item)
        self.failures.append(item)

    def _fail(self, error, sid=None):
        message = f"{type(error).__name__}: {error}"
        if not any(item.get("error") == message for item in self.failures):
            self._record_error(error, sid)
        self._audit()
        self._status("failed", "preprocessing_failed", error=f"{type(error).__name__}: {error}", finished_at=utc_now())

    def _stop_requested(self):
        return self.stop_file is not None and self.stop_file.exists()

    def _check_pause(self):
        if self._stop_requested():
            raise SafePause()

    def _pause(self):
        self.paused = True
        self._audit()
        self._status("paused", "safe_pause_checkpoints_saved", paused_at=utc_now())
        print(f"Safely paused after saving {len(self.results)} paired checkpoints", flush=True)
        return True

    def _accept_result(self, sid, prepared):
        target = self.output_dir / f"{sid}.npz"
        if prepared.get("prepared_path") != str(target) or sha256_file(target) != prepared.get("prepared_sha256"):
            raise ValueError("prepare_record did not return a valid hashed final NPZ")
        if any(prepared.get(k) != v for k, v in self.rows[sid].items()):
            raise ValueError("prepare_record changed original cohort fields")
        save_json(self.results_dir / f"{sid}.json",
                  {"sample_id": sid, "sources": self._sources(sid), "raw_record": self.rows[sid],
                   "prepared": prepared, "completed_at": utc_now()}, immutable=True)
        self.results[sid] = prepared
        if not self.failures or self.audit_all:
            self._status("running", "streaming_pairs", current_sample_id=sid)
        if len(self.results) % 25 == 0:
            print(f"Prepared {len(self.results)}/{len(self.expected_ids)} verified pairs", flush=True)
            self._audit()

    def _process_parallel(self, candidates):
        """Bounded queue; only this main process writes results/status JSON."""
        pending = {}
        remaining = iter(candidates)
        exhausted = False
        first_error = None
        with ProcessPoolExecutor(max_workers=self.workers, initializer=initialize_worker,
                                 initargs=(self.face_model, self.face_hash)) as pool:
            while pending or not exhausted:
                while (not exhausted and len(pending) < self.workers
                       and not self._stop_requested() and first_error is None):
                    sid = next(remaining, None)
                    if sid is None:
                        exhausted = True
                        break
                    try:
                        self._check_download_status()
                        for item in self._sources(sid).values():
                            self._check_file(item)
                        future = pool.submit(prepare_worker, self.rows[sid], self.output_dir)
                        pending[future] = sid
                    except Exception as error:
                        self._record_error(error, sid)
                        first_error = error
                if self._stop_requested() or first_error is not None:
                    exhausted = True  # Drain in-flight work without submitting new clips.
                if not pending:
                    break
                done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                for future in done:
                    sid = pending.pop(future)
                    try:
                        prepared = future.result()
                    except Exception as error:
                        self._record_error(error, sid)
                        if self.audit_all and is_quality_error(error):
                            self._status("running", "auditing_sample_quality", current_sample_id=sid)
                            continue
                        if first_error is None:
                            first_error = error
                        continue
                    try:
                        self._accept_result(sid, prepared)
                    except Exception as error:
                        self._record_error(error, sid)
                        if first_error is None:
                            first_error = error
                if first_error is None:
                    try:
                        self._check_download_status()
                    except Exception as error:
                        self._record_error(error)
                        first_error = error
        if first_error is not None:
            raise first_error

    def step(self):
        """One receipt pass. True means completed, or safely paused for restart."""
        sid = None
        try:
            self._check_download_status()
            if not self.loaded:
                self._load_results()
            if self._stop_requested():
                return self._pause()
            if not self.receipt_path.exists():
                self._status("waiting", "waiting_download_receipt")
                return False
            receipt = read_json(self.receipt_path)
            verified = self._receipt_files(receipt)
            self.download_complete = receipt.get("all_verified") is True
            failed_ids = {r.get("sample_id") for r in self.failures}
            candidates = [i for i in sorted(self.expected_ids - set(self.results) - failed_ids)
                          if all(item["path"] in verified for item in self._sources(i).values())]
            # Neither a file's presence nor download progress implies verification.
            if self.workers > 1 and candidates:
                self._status("running", "streaming_pairs")
                self._process_parallel(candidates)
            else:
                for sid in candidates:
                    if self._stop_requested():
                        break
                    self._check_download_status()
                    for item in self._sources(sid).values():
                        self._check_file(item)
                    self._status("running", "streaming_pairs", current_sample_id=sid)
                    try:
                        prepared = self.prepare_fn(self.rows[sid], self.output_dir, self.detector, {},
                                                   max_seconds=3, frames=16, tolerance=.25,
                                                   face_model_sha256=self.face_hash)
                    except Exception as error:
                        if not self.audit_all or not is_quality_error(error):
                            raise
                        self._record_error(error, sid)
                        self._status("running", "auditing_sample_quality", current_sample_id=sid)
                        continue
                    self._accept_result(sid, prepared)
            sid = None
            self._check_download_status()
            if self._stop_requested():
                return self._pause()
            if not self.download_complete:
                self._audit()
                self._status("waiting", "waiting_download_pairs")
                return False
            if self.audit_all and self.failures:
                audited_ids = set(self.results) | {r.get("sample_id") for r in self.failures}
                if audited_ids != self.expected_ids:
                    raise ValueError("Full audit has incomplete sample coverage")
                self._audit()
                self._status("failed", "full_quality_audit_completed_with_failures", finished_at=utc_now(),
                             audit_progress=f"{len(self.results)}+{len(self.failures)}/{len(self.expected_ids)}",
                             error=f"{len(self.failures)} clips failed media quality checks; no manifest/split published")
                self.audit_finished = True
                return True
            self._publish_complete()
            self._status("completed", "awaiting_media_review_before_training", finished_at=utc_now())
            return True
        except SafePause:
            return self._pause()
        except Exception as error:
            self._fail(error, sid)
            raise

    def _publish_complete(self):
        if self.failures or not self.download_complete or set(self.results) != self.expected_ids:
            raise ValueError("Incomplete or failed cohort cannot publish a prepared manifest / split")
        self._status("running", "full_cohort_audit")
        self._check_pause()
        # Recheck the complete set (including known-bad files) after full receipt,
        # and verify sources were not changed while preprocessing ran.
        if sha256_file(self.index_path) != self.identity["source_pointer_index_sha256"]:
            raise ValueError("Official source index changed during preprocessing")
        for item in self.files.values():
            self._check_pause()
            self._check_download_status()
            self._check_file(item)
        raw, excluded = build_crema(self.root)
        expected = [self.rows[i] for i in sorted(self.expected_ids)]
        if raw != expected or excluded != self.exclusions:
            raise ValueError("build_crema cohort differs from the frozen official index / known-bad exclusions")
        prepared = [self.results[i] for i in sorted(self.expected_ids)]
        validate_records(prepared, require_prepared=True)
        for row in prepared:
            self._check_pause()
            if sha256_file(row["prepared_path"]) != row["prepared_sha256"]:
                raise ValueError(f"Prepared NPZ changed before publication: {row['sample_id']}")
        stage = self.state_dir / "publication"
        stage.mkdir(parents=True, exist_ok=True)
        for name, rows in [("crema_raw_v1.jsonl", raw), ("crema_prepared_v1.jsonl", prepared)]:
            target = stage / name
            if target.exists():
                if read_manifest(target) != rows:
                    raise ValueError(f"Staged manifest differs from completed records: {target}")
            else:
                write_manifest(target, rows)
        raw_hash = sha256_file(stage / "crema_raw_v1.jsonl")
        prepared_hash = sha256_file(stage / "crema_prepared_v1.jsonl")
        save_json(stage / "crema_raw_v1.jsonl.audit.json",
                  {"dataset": "crema", "cohort_size": len(raw), "classes": CLASSES["crema"],
                   "class_counts": dict(Counter(r["label_name"] for r in raw)),
                   "actor_counts": dict(Counter(r["speaker"] for r in raw)),
                   "groups": len({r["group_id"] for r in raw}), "exclusions": excluded,
                   "manifest_sha256": raw_hash, "stage": "complete_official_sources_verified"}, immutable=True)
        from avemotion.splits import make_splits
        self._check_pause()
        split = make_splits(prepared, prepared_hash, seed=2026)
        save_json(stage / "crema_splits_v1.json", split, immutable=True)
        self._status("running", "media_review_gallery")
        self._check_pause()
        if self.gallery_fn is None:
            from avemotion.inspect_data import make_gallery
            self.gallery_fn = make_gallery
        gallery = stage / "crema_review_v1.html"
        review_audit = stage / "crema_review_v1.html.audit.json"
        if not review_audit.exists():
            if gallery.exists():
                raise ValueError("Unreceipted gallery retained; inspect before retrying publication")
            report = self.gallery_fn(prepared, gallery, limit=60, seed=2026,
                                     with_audio=True, manifest_hash=prepared_hash)
            save_json(review_audit, report, immutable=True)
        report = read_json(review_audit)
        if report.get("errors") or report.get("manifest_sha256") != prepared_hash or not gallery.is_file():
            raise ValueError("Media review gallery failed; formal cohort remains unpublished")
        self._check_download_status()
        self._check_pause()
        # Validate all artifacts before publishing any formal manifest / split.
        names = ["crema_raw_v1.jsonl", "crema_raw_v1.jsonl.audit.json", "crema_splits_v1.json",
                 "crema_review_v1.html", "crema_review_v1.html.audit.json", "crema_prepared_v1.jsonl"]
        plan = [{"path": name, "sha256": sha256_file(stage / name)} for name in names]
        save_json(self.state_dir / "publication_plan.json", plan, immutable=True)
        for item in plan:
            target = self.data / item["path"]
            if target.exists() and sha256_file(target) != item["sha256"]:
                raise ValueError(f"Refusing to overwrite formal v1 artifact: {target}")
        for item in plan:
            source, target = stage / item["path"], self.data / item["path"]
            if not target.exists():
                # Hard linking is atomic, never overwrites and keeps a fixed
                # publication snapshot for recovery after an interruption.
                os.link(source, target)
        self._audit(published=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="/root/autodl-tmp/ser-data/CREMA-D-full")
    parser.add_argument("--project", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--status", default="/root/autodl-tmp/ser-setup/crema_preprocessing_status.json")
    parser.add_argument("--download-status", default="/root/autodl-tmp/ser-setup/crema_full_status.json")
    parser.add_argument("--face-model", default="weights/face_detection_yunet_2023mar.onnx")
    parser.add_argument("--poll-seconds", type=float, default=20)
    parser.add_argument("--workers", type=int, default=1,
                        help="Default 1 for cardless mode; explicitly increase after CPU resources change")
    parser.add_argument("--stop-file", default="/root/autodl-tmp/ser-setup/crema_preprocessing.stop",
                        help="Presence requests a safe pause after current tasks persist their receipts")
    parser.add_argument("--audit-all", action="store_true",
                        help="Audit remaining clips after documented sample quality failures; never publish a failed cohort")
    args = parser.parse_args()
    if not 0 < args.poll_seconds <= 60:
        parser.error("poll-seconds must be in (0, 60]")
    if args.workers < 1:
        parser.error("workers must be positive")
    project = Path(args.project).resolve()
    state_dir = project / "data" / "crema_stream_v1"
    # Limit BLAS / OpenCV to one CPU worker in the cardless 0.5-core instance.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    with single_process_lock(state_dir):
        try:
            import cv2
            cv2.setNumThreads(1)
            face_model = Path(args.face_model)
            if not face_model.is_absolute():
                face_model = project / face_model
            from avemotion.manifest import assert_media_file
            assert_media_file(face_model)
            detector = (cv2.FaceDetectorYN.create(str(face_model), "", (320, 320), .9, .3, 5000)
                        if args.workers == 1 else None)
            runner = StreamPreparer(args.root, project, args.status, args.download_status,
                                    detector=detector, face_model_sha256=sha256_file(face_model),
                                    workers=args.workers, face_model=face_model, stop_file=args.stop_file,
                                    audit_all=args.audit_all)
            while not runner.step():
                # Observe a pause request promptly while waiting for more pairs.
                deadline = time.monotonic() + args.poll_seconds
                while time.monotonic() < deadline and not runner._stop_requested():
                    time.sleep(min(1, max(0, deadline - time.monotonic())))
            if runner.audit_finished:
                raise SystemExit(f"Full audit found {len(runner.failures)} quality failures; no cohort was published")
        except Exception as error:
            # Also covers index/model/config failures before a runner is created.
            if "runner" not in locals():
                failure = {"error": f"{type(error).__name__}: {error}", "at": utc_now()}
                save_json(state_dir / "fatal_error.json", failure)
                save_json(project / "data" / "crema_prepared_v1.jsonl.audit.json",
                          {"manifest_published": False, "failures": [failure]})
                save_json(args.status, {"status": "failed", "pid": os.getpid(),
                                       "stage": "initialization_failed", "prepared_count": 0,
                                       "expected_count": FULL_SAMPLES - len(KNOWN_BAD_CREMA),
                                       "failed_count": 1, "updated_at": utc_now(), **failure})
            raise


if __name__ == "__main__":
    main()
