"""Offline safeguards for overlapping download / preprocessing; no real media/GPU."""
import importlib.util
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier

import pytest

from avemotion.manifest import KNOWN_BAD_CREMA, sha256_file

SPEC = importlib.util.spec_from_file_location(
    "prepare_crema_stream", Path(__file__).resolve().parents[1] / "scripts/prepare_crema_stream.py")
stream = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stream)


def json_save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class Fixture:
    def __init__(self, root, ids=None):
        self.root = root / "source"
        self.project = root / "project"
        self.status = root / "status.json"
        self.download_status = root / "download_status.json"
        self.ids = ids or ["1001_DFA_ANG_XX"]
        self.files = {}
        self.calls = []
        for sid in self.ids:
            for folder, suffix in [("AudioWAV", ".wav"), ("VideoFlash", ".flv")]:
                relative = f"{folder}/{sid}{suffix}"
                path = self.root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f"test source {relative}".encode())
                self.files[relative] = {"path": relative, "bytes": path.stat().st_size,
                                        "sha256": sha256_file(path)}
        json_save(self.root / "source_pointer_index.json",
                  {"repository": stream.REPOSITORY, "revision": stream.REVISION,
                   "zip_sha256": "a" * 64, "files": self.files})
        self.receipt()

    def receipt(self, *, verified=None, complete=False):
        entries = list(self.files.values()) if verified is None else [self.files[p] for p in verified]
        value = {"repository": stream.REPOSITORY, "revision": stream.REVISION,
                 "scope": "full", "selected_ids": self.ids, "files": entries,
                 "all_verified": complete, "verified_files": len(entries),
                 "expected_files": len(self.files), "errors": []}
        json_save(self.root / "download_receipt.json", value)

    def prepare(self, row, output_dir, detector, rois, **settings):
        assert settings == {"max_seconds": 3, "frames": 16, "tolerance": .25,
                            "face_model_sha256": "f" * 64}
        self.calls.append(row["sample_id"])
        path = output_dir / f"{row['sample_id']}.npz"
        assert not path.exists()
        output_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"prepared {row['sample_id']}".encode())
        return {**row, "prepared_path": str(path), "prepared_sha256": sha256_file(path),
                "num_frames": 16, "audio_samples": 16000, "preparation": {}}

    def gallery(self, records, output, **settings):
        assert settings["seed"] == 2026 and settings["limit"] == 60 and settings["with_audio"]
        output.write_text("<html>offline review fixture</html>", encoding="utf-8")
        return {"selected_ids": [r["sample_id"] for r in records], "errors": [],
                "seed": 2026, "manifest_sha256": settings["manifest_hash"]}

    def runner(self, **overrides):
        options = {"face_model_sha256": "f" * 64, "prepare_fn": self.prepare,
                   "gallery_fn": self.gallery, "expected_samples": len(self.ids)}
        return stream.StreamPreparer(self.root, self.project, self.status,
                                    self.download_status, **(options | overrides))

    def assert_unpublished(self):
        for name in ["crema_raw_v1.jsonl", "crema_prepared_v1.jsonl", "crema_splits_v1.json"]:
            assert not (self.project / "data" / name).exists()


def test_presence_without_verified_video_receipt_is_not_processed(tmp_path):
    fixture = Fixture(tmp_path)
    fixture.receipt(verified=[f"AudioWAV/{fixture.ids[0]}.wav"])
    assert fixture.runner().step() is False
    assert fixture.calls == []
    fixture.assert_unpublished()
    assert stream.read_json(fixture.status)["status"] == "waiting"


def test_receipt_alone_cannot_override_official_media_hash(tmp_path):
    fixture = Fixture(tmp_path)
    (fixture.root / f"VideoFlash/{fixture.ids[0]}.flv").write_bytes(b"incorrect source")
    with pytest.raises(ValueError, match="byte-size mismatch"):
        fixture.runner().step()
    assert fixture.calls == []
    fixture.assert_unpublished()
    assert stream.read_json(fixture.status)["status"] == "failed"
    assert (fixture.project / f"data/crema_stream_v1/errors/{fixture.ids[0]}.json").is_file()


def test_matching_size_still_requires_official_sha256(tmp_path):
    fixture = Fixture(tmp_path)
    path = fixture.root / f"AudioWAV/{fixture.ids[0]}.wav"
    path.write_bytes(b"x" * path.stat().st_size)
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        fixture.runner().step()
    assert fixture.calls == []
    fixture.assert_unpublished()


def test_prepare_before_full_download_without_publishing(tmp_path):
    fixture = Fixture(tmp_path)
    assert fixture.runner().step() is False
    assert fixture.calls == fixture.ids
    assert (fixture.project / f"data/crema_npz_v1/{fixture.ids[0]}.npz").is_file()
    assert (fixture.project / f"data/crema_stream_v1/results/{fixture.ids[0]}.json").is_file()
    fixture.assert_unpublished()
    status = stream.read_json(fixture.status)
    assert status["prepared_count"] == status["expected_count"] == 1
    assert status["failed_count"] == 0


def test_restart_reuses_hash_verified_npz_without_overwriting(tmp_path):
    fixture = Fixture(tmp_path)
    assert fixture.runner().step() is False
    target = fixture.project / f"data/crema_npz_v1/{fixture.ids[0]}.npz"
    old_bytes, old_modified = target.read_bytes(), target.stat().st_mtime_ns
    fixture.calls.clear()
    assert fixture.runner().step() is False
    assert fixture.calls == []
    assert target.read_bytes() == old_bytes and target.stat().st_mtime_ns == old_modified
    fixture.assert_unpublished()


def test_restart_refuses_corrupted_completed_npz(tmp_path):
    fixture = Fixture(tmp_path)
    assert fixture.runner().step() is False
    fixture.calls.clear()
    target = fixture.project / f"data/crema_npz_v1/{fixture.ids[0]}.npz"
    target.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Completed NPZ hash mismatch"):
        fixture.runner().step()
    assert fixture.calls == [] and target.read_bytes() == b"corrupted"
    fixture.assert_unpublished()


def test_preparation_failure_is_persisted_and_blocks_restart(tmp_path):
    fixture = Fixture(tmp_path)

    def fail(*args, **kwargs):
        raise ValueError("zero faces; investigate this sample")

    with pytest.raises(ValueError, match="zero faces"):
        fixture.runner(prepare_fn=fail).step()
    audit = stream.read_json(fixture.project / "data/crema_prepared_v1.jsonl.audit.json")
    assert audit["failures"][0]["sample_id"] == fixture.ids[0]
    assert audit["manifest_published"] is False
    with pytest.raises(ValueError, match="Unresolved persisted"):
        fixture.runner().step()
    assert fixture.calls == []
    fixture.assert_unpublished()


def test_failed_downloader_does_not_wait_or_process(tmp_path):
    fixture = Fixture(tmp_path)
    json_save(fixture.download_status, {"status": "failed", "error": "network retries exhausted"})
    with pytest.raises(RuntimeError, match="Full download failed"):
        fixture.runner().step()
    assert fixture.calls == []
    assert stream.read_json(fixture.status)["status"] == "failed"
    fixture.assert_unpublished()


def test_all_verified_flag_cannot_publish_incomplete_receipt(tmp_path):
    fixture = Fixture(tmp_path)
    fixture.receipt(verified=[f"AudioWAV/{fixture.ids[0]}.wav"], complete=True)
    with pytest.raises(ValueError, match="without every official"):
        fixture.runner().step()
    assert fixture.calls == []
    fixture.assert_unpublished()


def full_fixture(tmp_path):
    ids = [f"{actor}_DFA_{emotion}_XX" for actor in range(1001, 1006)
           for emotion in ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]]
    # Known-bad sources are downloaded/verified but explicitly excluded with reasons.
    return Fixture(tmp_path, ids + ["1076_MTI_NEU_XX"])


def test_only_complete_success_publishes_actor_five_fold_seed2026(tmp_path):
    fixture = full_fixture(tmp_path)
    assert fixture.runner().step() is False
    fixture.assert_unpublished()
    assert "1076_MTI_NEU_XX" not in fixture.calls
    fixture.calls.clear()
    fixture.receipt(complete=True)
    assert fixture.runner().step() is True
    assert fixture.calls == []
    data = fixture.project / "data"
    raw = [json.loads(line) for line in (data / "crema_raw_v1.jsonl").read_text().splitlines()]
    assert len(raw) == 30
    split = stream.read_json(data / "crema_splits_v1.json")
    assert split["seed"] == 2026 and len(split["folds"]) == 5
    assert split["manifest_sha256"] == sha256_file(data / "crema_prepared_v1.jsonl")
    assert (data / "crema_review_v1.html").is_file()
    audit = stream.read_json(data / "crema_prepared_v1.jsonl.audit.json")
    assert audit["manifest_published"] is True and audit["download_all_verified"] is True
    assert audit["exclusions"] == [{"sample_id": "1076_MTI_NEU_XX", "reason": KNOWN_BAD_CREMA["1076_MTI_NEU_XX"]}]
    assert stream.read_json(fixture.status)["status"] == "completed"
    # Publication also resumes identically, preserving every formal artifact.
    assert fixture.runner().step() is True


def test_review_failure_does_not_publish_manifest_or_split(tmp_path):
    fixture = full_fixture(tmp_path)
    fixture.receipt(complete=True)

    def fail_review(records, output, **settings):
        output.write_text("<html>preview contains a decoding error</html>")
        return {"errors": [{"sample_id": records[0]["sample_id"], "error": "decode failure"}],
                "manifest_sha256": settings["manifest_hash"]}

    with pytest.raises(ValueError, match="gallery failed"):
        fixture.runner(gallery_fn=fail_review).step()
    fixture.assert_unpublished()


def test_complete_sources_are_rechecked_before_publication(tmp_path):
    fixture = full_fixture(tmp_path)
    assert fixture.runner().step() is False
    fixture.receipt(complete=True)
    path = fixture.root / f"AudioWAV/{fixture.ids[0]}.wav"
    path.write_bytes(b"x" * path.stat().st_size)
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        fixture.runner().step()
    fixture.assert_unpublished()


def test_unknown_existing_npz_is_never_overwritten(tmp_path):
    fixture = Fixture(tmp_path)
    target = fixture.project / f"data/crema_npz_v1/{fixture.ids[0]}.npz"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"unreceipted preexisting artifact")
    with pytest.raises(ValueError, match="Unreceipted NPZ"):
        fixture.runner().step()
    assert target.read_bytes() == b"unreceipted preexisting artifact"
    assert fixture.calls == []
    fixture.assert_unpublished()


def test_stop_file_pauses_without_failure_and_restart_reuses_saved_pairs(tmp_path):
    fixture = Fixture(tmp_path, ["1001_DFA_ANG_XX", "1002_DFA_ANG_XX"])
    stop = tmp_path / "safe_pause.stop"

    def prepare_then_pause(*args, **kwargs):
        prepared = fixture.prepare(*args, **kwargs)
        stop.write_text("pause")
        return prepared

    runner = fixture.runner(prepare_fn=prepare_then_pause, stop_file=stop)
    assert runner.step() is True and runner.paused
    assert fixture.calls == [fixture.ids[0]]
    status = stream.read_json(fixture.status)
    assert status["status"] == "paused" and status["failed_count"] == 0
    fixture.assert_unpublished()
    stop.unlink()
    fixture.calls.clear()
    assert fixture.runner(stop_file=stop).step() is False
    assert fixture.calls == [fixture.ids[1]]


def mock_parallel_pool(monkeypatch, fixture, worker):
    # Real process pool is selected by production; lightweight threads test its
    # bounded scheduling and main-process receipt persistence without ONNX/media.
    monkeypatch.setattr(stream, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(stream, "initialize_worker", lambda *_: None)
    monkeypatch.setattr(stream, "prepare_worker", worker)


def test_parallel_safe_pause_drains_started_work_and_stops_new_dispatch(tmp_path, monkeypatch):
    fixture = Fixture(tmp_path, ["1001_DFA_ANG_XX", "1002_DFA_ANG_XX", "1003_DFA_ANG_XX"])
    stop = tmp_path / "safe_pause.stop"
    started = Barrier(2)

    def worker(row, output_dir):
        started.wait(timeout=5)  # Both initial jobs must start before pause is requested.
        stop.write_text("pause")
        return fixture.prepare(row, output_dir, None, {}, max_seconds=3, frames=16,
                               tolerance=.25, face_model_sha256="f" * 64)

    mock_parallel_pool(monkeypatch, fixture, worker)
    runner = fixture.runner(workers=2, face_model=tmp_path / "unused.onnx", stop_file=stop)
    assert runner.step() is True and runner.paused
    assert set(fixture.calls) == set(fixture.ids[:2])
    assert len(list(runner.results_dir.glob("*.json"))) == 2
    status = stream.read_json(fixture.status)
    assert status["status"] == "paused" and status["prepared_count"] == 2
    assert status["failed_count"] == 0
    fixture.assert_unpublished()
    stop.unlink()
    fixture.calls.clear()
    # Changing worker count changes execution only, preserving scientific identity.
    assert fixture.runner(stop_file=stop).step() is False
    assert fixture.calls == [fixture.ids[2]]


def test_parallel_failure_drains_successful_started_work_and_never_publishes(tmp_path, monkeypatch):
    fixture = Fixture(tmp_path, ["1001_DFA_ANG_XX", "1002_DFA_ANG_XX", "1003_DFA_ANG_XX"])
    started = Barrier(2)

    def worker(row, output_dir):
        started.wait(timeout=5)
        if row["sample_id"] == fixture.ids[0]:
            raise ValueError("worker decoding failure")
        return fixture.prepare(row, output_dir, None, {}, max_seconds=3, frames=16,
                               tolerance=.25, face_model_sha256="f" * 64)

    mock_parallel_pool(monkeypatch, fixture, worker)
    runner = fixture.runner(workers=2, face_model=tmp_path / "unused.onnx")
    with pytest.raises(ValueError, match="worker decoding failure"):
        runner.step()
    assert fixture.calls == [fixture.ids[1]]
    assert (runner.results_dir / f"{fixture.ids[1]}.json").is_file()
    assert (runner.errors_dir / f"{fixture.ids[0]}.json").is_file()
    assert stream.read_json(fixture.status)["status"] == "failed"
    fixture.assert_unpublished()


def test_audit_all_resumes_preserved_quality_failure_and_success_npz(tmp_path):
    fixture = Fixture(tmp_path, [f"{actor}_DFA_ANG_XX" for actor in range(1001, 1005)])

    def fail_second(row, *args, **kwargs):
        if row["sample_id"] == fixture.ids[1]:
            raise ValueError("CREMA WAV/video duration mismatch: 2.236 vs 3.337s")
        return fixture.prepare(row, *args, **kwargs)

    with pytest.raises(ValueError, match="duration mismatch"):
        fixture.runner(prepare_fn=fail_second).step()
    error_path = fixture.project / f"data/crema_stream_v1/errors/{fixture.ids[1]}.json"
    error_bytes = error_path.read_bytes()
    identity = fixture.project / "data/crema_stream_v1/identity.json"
    identity_bytes = identity.read_bytes()
    target = fixture.project / f"data/crema_npz_v1/{fixture.ids[0]}.npz"
    old_npz_bytes, old_npz_mtime = target.read_bytes(), target.stat().st_mtime_ns
    fixture.calls.clear()
    runner = fixture.runner(audit_all=True)
    assert runner.step() is False  # Still awaits full verified download.
    assert fixture.calls == fixture.ids[2:]
    assert error_path.read_bytes() == error_bytes and identity.read_bytes() == identity_bytes
    assert target.read_bytes() == old_npz_bytes and target.stat().st_mtime_ns == old_npz_mtime
    fixture.assert_unpublished()
    fixture.receipt(complete=True)
    assert runner.step() is True and runner.audit_finished
    status = stream.read_json(fixture.status)
    assert status["status"] == "failed"
    assert status["stage"] == "full_quality_audit_completed_with_failures"
    assert status["audit_all"] is True
    assert status["prepared_count"] == 3 and status["failed_count"] == 1
    assert status["audited_count"] == status["expected_count"] == 4
    assert status["audit_progress"] == "3+1/4"
    fixture.assert_unpublished()


def test_parallel_audit_all_continues_quality_errors_without_publication(tmp_path, monkeypatch):
    fixture = Fixture(tmp_path, [f"{actor}_DFA_ANG_XX" for actor in range(1001, 1006)])
    fixture.receipt(complete=True)

    def worker(row, output_dir):
        if row["sample_id"] in fixture.ids[:2]:
            raise ValueError("Expected one face inside target ROI, detected 0 at video frame 20")
        return fixture.prepare(row, output_dir, None, {}, max_seconds=3, frames=16,
                               tolerance=.25, face_model_sha256="f" * 64)

    mock_parallel_pool(monkeypatch, fixture, worker)
    runner = fixture.runner(workers=2, face_model=tmp_path / "unused.onnx", audit_all=True)
    assert runner.step() is True and runner.audit_finished
    assert set(fixture.calls) == set(fixture.ids[2:])
    status = stream.read_json(fixture.status)
    assert status["status"] == "failed" and status["prepared_count"] == 3
    assert status["failed_count"] == 2 and status["audited_count"] == 5
    assert len(list(runner.errors_dir.glob("*.json"))) == 2
    assert not (runner.state_dir / "fatal_error.json").exists()
    fixture.assert_unpublished()


def test_audit_all_still_stops_source_hash_failure_before_processing(tmp_path):
    fixture = Fixture(tmp_path, ["1001_DFA_ANG_XX", "1002_DFA_ANG_XX"])
    source = fixture.root / f"AudioWAV/{fixture.ids[0]}.wav"
    source.write_bytes(b"x" * source.stat().st_size)
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        fixture.runner(audit_all=True).step()
    assert fixture.calls == []
    assert stream.read_json(fixture.status)["status"] == "failed"
    with pytest.raises(ValueError, match="Unresolved persisted"):
        fixture.runner(audit_all=True).step()
    fixture.assert_unpublished()


def test_parallel_audit_all_still_stops_invalid_result_hash(tmp_path, monkeypatch):
    fixture = Fixture(tmp_path, [f"{actor}_DFA_ANG_XX" for actor in range(1001, 1005)])

    def worker(row, output_dir):
        result = fixture.prepare(row, output_dir, None, {}, max_seconds=3, frames=16,
                                 tolerance=.25, face_model_sha256="f" * 64)
        if row["sample_id"] == fixture.ids[0]:
            result["prepared_sha256"] = "0" * 64
        return result

    mock_parallel_pool(monkeypatch, fixture, worker)
    runner = fixture.runner(workers=2, face_model=tmp_path / "unused.onnx", audit_all=True)
    with pytest.raises(ValueError, match="valid hashed final NPZ"):
        runner.step()
    assert fixture.ids[-1] not in fixture.calls
    assert not runner.audit_finished
    assert stream.read_json(fixture.status)["stage"] == "preprocessing_failed"
    fixture.assert_unpublished()


def test_audit_all_identity_change_remains_fatal(tmp_path):
    fixture = Fixture(tmp_path)
    assert fixture.runner().step() is False
    fixture.calls.clear()
    with pytest.raises(ValueError, match="Refusing to overwrite existing artifact"):
        fixture.runner(audit_all=True, face_model_sha256="e" * 64).step()
    assert fixture.calls == []
    fixture.assert_unpublished()
