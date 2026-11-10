from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import run_crema_audio_fold as entry


def prepared(tmp_path, monkeypatch):
    paths = []
    for attr, name, content in (("CONFIG_SHA256", "config.json", b'{}'), ("MANIFEST_SHA256", "manifest.jsonl", b'manifest'),
                               ("SPLITS_SHA256", "splits.json", b'splits')):
        p = tmp_path / name; p.write_bytes(content); paths.append(p)
        monkeypatch.setattr(entry, attr, entry.hashlib.sha256(content).hexdigest())
    return paths


def test_preflight_rejects_wrong_hash_old_fold_and_selection_weight_resume(tmp_path, monkeypatch):
    paths = prepared(tmp_path, monkeypatch)
    assert entry.preflight(*paths, 1) == {}
    for fold in (0, 5, True):
        with pytest.raises(ValueError): entry.preflight(*paths, fold)
    best = tmp_path / "fit/best.pt"; best.parent.mkdir(); best.write_bytes(b'best')
    with pytest.raises(ValueError): entry.preflight(*paths, 1, best)
    resume = best.with_name("last_resume.pt"); resume.write_bytes(b'resume')
    assert entry.preflight(*paths, 1, resume) == {}
    (tmp_path / "test").mkdir()
    with pytest.raises(ValueError): entry.preflight(*paths, 1, resume)
    paths[0].write_text('{"changed":true}')
    with pytest.raises(ValueError): entry.preflight(*paths, 1)


@pytest.mark.parametrize("invalid_fit", [False, True])
def test_entry_fit_test_separation_and_exception_evidence(tmp_path, monkeypatch, invalid_fit):
    paths = prepared(tmp_path, monkeypatch); calls = []
    class Monitor:
        closed = False
        def __init__(self, path): pass
        def __enter__(self): return self
        def __exit__(self, *args): self.closed = True
    def fit(*args, **kwargs):
        calls.append(("fit", kwargs)); return {"test_evaluated": invalid_fit}
    def test(*args): calls.append(("test", {})); return {"metrics": {"uar": .5}}
    cuda = SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True, empty_cache=lambda: None)
    monkeypatch.setattr(entry, "_load_runtime", lambda: (SimpleNamespace(cuda=cuda), SimpleNamespace(run_training=fit, test_checkpoint=test)))
    monkeypatch.setattr(entry, "ResourceMonitor", Monitor)
    output = tmp_path / "output"
    if invalid_fit:
        with pytest.raises(RuntimeError): entry.run_audio_fold(*paths, 1, output)
        assert [a[0] for a in calls] == ["fit"]
        assert not (output / "metrics.json").exists()
    else:
        entry.run_audio_fold(*paths, 1, output)
        assert [a[0] for a in calls] == ["fit", "test"]
        assert calls[0][1]["save_resume"] is True
    assert (output / "run.log").is_file()
    with pytest.raises(FileExistsError): entry.run_audio_fold(*paths, 1, output)
