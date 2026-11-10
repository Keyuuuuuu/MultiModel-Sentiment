"""Fixed queue contract checks with fake fit/test/CUDA; no training or GPU use."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("run_crema_queue", ROOT / "scripts/run_crema_queue.py")
queue = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(queue)


def original(experiment):
    filename = {"V002": "crema_v002_temporal_cached.json", "V004": "crema_v004_temporal_ft2.json"}[experiment]
    return json.loads((ROOT / "configs" / filename).read_text(encoding="utf-8"))


def save_config(tmp_path, experiment):
    path = tmp_path / f"{experiment}.json"
    path.write_text(json.dumps(original(experiment)), encoding="utf-8")
    return path


@pytest.mark.parametrize("experiment", ["V002", "V004"])
def test_only_fixed_execution_changes_keep_effective_batch_32(experiment):
    config = original(experiment)
    untouched = deepcopy(config)
    selected = queue.selected_config(experiment, config, 1)
    assert config == untouched
    assert selected["seed"] == 2026
    assert selected["model"] == config["model"]
    assert {k: v for k, v in selected.items() if k != "training"} == {
        k: v for k, v in config.items() if k != "training"}
    assert selected["training"]["batch_size"] * selected["training"]["accumulation_steps"] == 32
    if experiment == "V002":
        assert selected == config
        assert selected["training"]["cache_visual_features"] is True
        assert selected["model"]["freeze_backbone"] is True
    else:
        execution = {"batch_size": 16, "accumulation_steps": 2, "num_workers": 4,
                     "persistent_workers": True, "prefetch_factor": 2}
        assert {k: selected["training"][k] for k in execution} == execution
        assert {k: v for k, v in selected["training"].items() if k not in execution} == {
            k: v for k, v in config["training"].items() if k not in execution}
        assert selected["model"]["unfreeze_last_n"] == 2


@pytest.mark.parametrize("fold", [0, -1, 5, True])
def test_completed_or_unknown_fold_is_rejected(fold):
    with pytest.raises(ValueError, match="folds 1..4"):
        queue.selected_config("V002", original("V002"), fold)


@pytest.mark.parametrize("section,key,value", [
    (None, "seed", 2027), (None, "experiment_name", "crema_v001"),
    (None, "dataset", "iemocap"), ("model", "branch", "audio"),
    ("model", "pretrained_name", "different/backbone"),
    ("model", "unfreeze_last_n", 3), ("training", "head_lr", .0002),
    ("training", "precision", "fp32"), ("training", "epochs", 31),
    ("training", "batch_size", 16), ("training", "unreviewed_option", True),
])
def test_config_drift_is_rejected(section, key, value):
    config = original("V004")
    target = config if section is None else config[section]
    target[key] = value
    with pytest.raises(ValueError, match="config/seed/model mismatch"):
        queue.selected_config("V004", config, 2)


def test_cli_rejects_fold_zero_before_creating_output(tmp_path):
    out = tmp_path / "not-created"
    with pytest.raises(SystemExit) as error:
        queue.main(["--experiment", "V002", "--config", "unused", "--manifest", "unused",
                    "--splits", "unused", "--fold", "0", "--output", str(out)])
    assert error.value.code == 2
    assert not out.exists()


def test_config_rejection_happens_before_loading_runtime(tmp_path, monkeypatch):
    def forbidden_runtime():
        pytest.fail("Config rejection must precede runtime/model loading")

    monkeypatch.setattr(queue, "_load_runtime", forbidden_runtime)
    path = save_config(tmp_path, "V004")
    config = original("V004")
    config["seed"] = 2027
    path.write_text(json.dumps(config), encoding="utf-8")
    out = tmp_path / "invalid-config"
    with pytest.raises(ValueError, match="config/seed/model mismatch"):
        queue.run_queue("V004", path, "manifest", "splits", 1, out)
    assert json.loads((out / "run_status.json").read_text())["status"] == "failed"
    assert not (out / "fit").exists() and not (out / "test").exists()


class FakeMonitor:
    def __init__(self, path, events):
        self.path, self.events = path, events
        self.phase, self.closed = "preflight", False

    def __enter__(self):
        self.events.append("monitor_start")
        return self

    def __exit__(self, *args):
        self.closed = True
        self.events.append("monitor_closed")


def fake_runtime(monkeypatch, events, *, fail_fit=False, fit_touched_test=False, fail_test=False):
    monitors, fits, tests = [], [], []

    def monitor_factory(path):
        monitor = FakeMonitor(path, events)
        monitors.append(monitor)
        return monitor

    def fit(config, manifest, splits, fold, out, device, **kwargs):
        assert kwargs == {}  # No init_from/resume or alternate model factory.
        assert device == "cuda" and monitors[-1].phase == "fit"
        assert not out.exists() and not (out.parent / "test").exists()
        events.append("fresh_fit")
        fits.append((deepcopy(config), fold, out, manifest, splits))
        out.mkdir()
        (out / "best.pt").write_text(f"new pretrained fit for fold {fold}")
        print("fit stdout retained")
        if fail_fit:
            raise RuntimeError("fit failed deliberately")
        return {"test_evaluated": fit_touched_test, "checkpoint_sha256": "fake-checkpoint"}

    def test(checkpoint, manifest, splits, out, device):
        assert checkpoint == fits[-1][2] / "best.pt"
        assert (manifest, splits) == fits[-1][3:]
        assert device == "cuda" and monitors[-1].phase == "test"
        assert checkpoint.is_file() and not out.exists()
        assert not monitors[-1].closed
        events.append("independent_test")
        tests.append(out)
        out.mkdir()
        if fail_test:
            raise RuntimeError("test failed deliberately")
        return {"checkpoint_sha256": "fake-checkpoint", "metrics": {"uar": .5}}

    cuda = SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True,
                           empty_cache=lambda: events.append("release_fit_memory"))
    monkeypatch.setattr(queue, "ResourceMonitor", monitor_factory)
    monkeypatch.setattr(queue, "_load_runtime", lambda: (
        SimpleNamespace(cuda=cuda), SimpleNamespace(run_training=fit, test_checkpoint=test)))
    return monitors, fits, tests


@pytest.mark.parametrize("experiment", ["V002", "V004"])
def test_fresh_fit_single_test_and_closed_telemetry_before_completion(tmp_path, monkeypatch, experiment):
    events = []
    monitors, fits, tests = fake_runtime(monkeypatch, events)
    config_path = save_config(tmp_path, experiment)
    for fold in (1, 4):
        out = tmp_path / f"fold{fold}"
        result = queue.run_queue(experiment, config_path, "manifest", "splits", fold, out)
        assert monitors[-1].closed and result["telemetry_closed"]
        assert json.loads((out / "run_status.json").read_text())["status"] == "completed"
        assert json.loads((out / "metrics.json").read_text())["fold"] == fold
        receipt = json.loads((out / "execution_receipt.json").read_text())
        assert receipt["execution_selection"] == "reused prior measured shape, not new benchmark"
        assert receipt["benchmark_performed"] is False and receipt["effective_batch_size"] == 32
        assert "fit stdout retained" in (out / "run.log").read_text()
    assert [f[1] for f in fits] == [1, 4] and len(tests) == 2
    assert events == ["monitor_start", "fresh_fit", "release_fit_memory", "independent_test", "monitor_closed"] * 2


@pytest.mark.parametrize("fit_touched_test", [False, True])
def test_failed_or_protocol_violating_fit_never_starts_test(tmp_path, monkeypatch, fit_touched_test):
    events = []
    monitors, fits, tests = fake_runtime(monkeypatch, events, fail_fit=not fit_touched_test,
                                         fit_touched_test=fit_touched_test)
    out = tmp_path / "retained-failure"
    with pytest.raises(RuntimeError):
        queue.run_queue("V004", save_config(tmp_path, "V004"), "manifest", "splits", 2, out)
    assert monitors[0].closed and len(fits) == 1 and tests == []
    assert events[-1] == "monitor_closed"
    assert (out / "fit" / "best.pt").exists()
    assert not (out / "test").exists() and not (out / "metrics.json").exists()
    assert json.loads((out / "run_status.json").read_text())["status"] == "failed"
    assert "RuntimeError" in (out / "run.log").read_text()
    with pytest.raises(FileExistsError):
        queue.run_queue("V004", tmp_path / "V004.json", "manifest", "splits", 2, out)
    assert len(fits) == 1


def test_failed_test_closes_monitor_and_preserves_failure(tmp_path, monkeypatch):
    events = []
    monitors, fits, tests = fake_runtime(monkeypatch, events, fail_test=True)
    out = tmp_path / "test-failure"
    with pytest.raises(RuntimeError, match="test failed deliberately"):
        queue.run_queue("V002", save_config(tmp_path, "V002"), "manifest", "splits", 3, out)
    assert len(fits) == len(tests) == 1 and monitors[0].closed
    assert json.loads((out / "run_status.json").read_text())["status"] == "failed"
    assert not (out / "metrics.json").exists()


def test_monitor_shutdown_failure_blocks_completed_run(tmp_path, monkeypatch):
    events = []
    monitors, fits, tests = fake_runtime(monkeypatch, events)

    class FailingCloseMonitor(FakeMonitor):
        def __exit__(self, *args):
            raise RuntimeError("Resource monitor did not terminate")

    def monitor_factory(path):
        monitor = FailingCloseMonitor(path, events)
        monitors.append(monitor)
        return monitor

    monkeypatch.setattr(queue, "ResourceMonitor", monitor_factory)
    out = tmp_path / "monitor-failure"
    with pytest.raises(RuntimeError, match="monitor did not terminate"):
        queue.run_queue("V004", save_config(tmp_path, "V004"), "manifest", "splits", 4, out)
    assert len(fits) == len(tests) == 1
    assert json.loads((out / "run_status.json").read_text())["status"] == "failed"
    assert not (out / "metrics.json").exists()


def test_real_monitor_joins_and_closes_stream_with_five_second_interval(tmp_path, monkeypatch):
    sampled = Event()

    def sample(phase):
        sampled.set()
        return {"phase": phase, "time_unix": 1}

    monkeypatch.setattr(queue, "_sample_resources", sample)
    with queue.ResourceMonitor(tmp_path / "runtime_resources.jsonl") as monitor:
        monitor.phase = "fit"
        assert sampled.wait(2)
    assert monitor.interval_seconds == 5
    assert monitor.closed and monitor._stream.closed and not monitor._thread.is_alive()
    assert len((tmp_path / "runtime_resources.jsonl").read_text().splitlines()) == 1
    receipt = json.loads((tmp_path / "telemetry_receipt.json").read_text())
    assert receipt["closed"] and receipt["thread_terminated"] and receipt["status"] == "closed"


def test_monitor_error_is_closed_and_blocks_success(tmp_path, monkeypatch):
    sampled = Event()

    def fail(phase):
        sampled.set()
        raise OSError("synthetic monitor failure")

    monkeypatch.setattr(queue, "_sample_resources", fail)
    monitor = queue.ResourceMonitor(tmp_path / "runtime_resources.jsonl")
    with pytest.raises(RuntimeError, match="Resource monitor failed"):
        with monitor:
            assert sampled.wait(2)
    assert monitor.closed and monitor._stream.closed and not monitor._thread.is_alive()
    assert json.loads((tmp_path / "telemetry_receipt.json").read_text())["status"] == "failed"
