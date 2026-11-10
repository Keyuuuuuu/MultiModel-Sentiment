"""Train/val-only adapter to the existing pinned C010/V004 parent loader.

Importable API, with no implicit GPU/remote/power execution. The operator must
provide the approved device/time budget; local usage defaults to CPU/FP32.
"""
from pathlib import Path
import time
import math

from avemotion.datasets import EmotionDataset, collate_batch
from avemotion.frozen_features import request_records, load_frozen_parent
from avemotion.models import build_model
from avemotion.train import check_prepared

from .trace_recorder import capture_branch, canonical, sha, verify_replay


def capture_registered(plan, manifest, splits, *, fold, partition, sample_ids,
                       branch, directory, device="cpu", precision="fp32",
                       max_seconds=120, model_factory=build_model):
    """Load only explicitly selected registered train/val samples, one branch.

    Parent checkpoint/config/protocol checks use the existing strict loader.
    Source media and core model source identities are included in the trace.
    No cache files/index, optimizer, test scores, or cloud tasks are created.
    """
    if partition not in {"train", "val"}:
        raise ValueError("Interpretation adapter refuses test before opening protocol/media")
    if not math.isfinite(max_seconds) or not 0 < max_seconds <= 120:
        raise ValueError("Finite cooperative budget up to120 seconds required")
    if branch not in {"audio", "visual"} or not 1 <= len(sample_ids) <= 2 or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("One branch and one or two distinct fixed samples required")
    if Path(directory).exists():
        raise FileExistsError(directory)
    started = time.monotonic()
    records, parents, _ = request_records(plan, manifest, splits, fold, partition)
    by_id = {r["sample_id"]: r for r in records}
    if any(s not in by_id for s in sample_ids):
        raise ValueError("Samples outside registered partition")
    selected = [by_id[s] for s in sample_ids]
    check_prepared(selected)
    media = [{"sample_id": r["sample_id"], "sha256": sha(r["prepared_path"])} for r in selected]
    batch = collate_batch([EmotionDataset(selected, branch, training=False)[i] for i in range(len(selected))])
    if any(sha(r["prepared_path"]) != m["sha256"] for r, m in zip(selected, media)):
        raise ValueError("Prepared media changed during loading")
    # Duration comes from the prepared audio length even for visual capture;
    # this does not open test or a second sample and performs no audio inference.
    import numpy as np
    windows, prepared_timing = [], []
    for r in selected:
        with np.load(r["prepared_path"], allow_pickle=False) as sample:
            import json
            duration = len(sample["audio"]) / int(sample["sample_rate"])
            timing = json.loads(str(sample["metadata_json"])) if "metadata_json" in sample else None
            if timing is None and model_factory is build_model:
                raise ValueError("Actual prepared crop/source timing metadata required")
            start = 0.0 if timing is None else float(timing["crop_start_s"])
            if timing is not None:
                if (timing["sample_id"] != r["sample_id"]
                        or abs(float(timing["crop_duration_s"]) - duration) > 2 / 16000):
                    raise ValueError("Prepared timing identity/duration differs")
                timing = {k: timing[k] for k in ("crop_start_s", "crop_duration_s", "audio_source_start_s",
                                                "video_source_start_s", "timestamp_source", "temporal_policy")}
            prepared_timing.append(timing)
            windows.append(dict(start_s=start, end_s=start + duration, mode="full_clip"))
    binding = parents[branch]
    model = load_frozen_parent(binding, plan, fold, branch, device, model_factory=model_factory)
    if (sha(Path(binding["output_dir"]) / "fit/best.pt") != binding["checkpoint_sha256"]
            or sha(Path(binding["output_dir"]) / "fit/config.json") != binding["config_sha256"]
            or any(sha(r["prepared_path"]) != m["sha256"] for r, m in zip(selected, media))):
        raise ValueError("Parent/media bytes changed during loading")
    import avemotion.models as model_source
    import avemotion.datasets as dataset_source
    context = dict(trace_id=Path(directory).name, origin="provided_model_unverified", partition=partition,
                   sample_ids=list(sample_ids), windows=windows, fold=fold, seed=plan["seed"],
                   campaign_id=plan["campaign_id"],
                   parent_binding=binding, manifest_sha256=sha(manifest), split_sha256=sha(splits),
                   prepared_media=media, model_source_sha256=sha(model_source.__file__),
                   prepared_timing=prepared_timing, time_coordinate="shared_paired_clip_seconds",
                   dataset_source_sha256=sha(dataset_source.__file__), adapter_source_sha256=sha(__file__),
                   preprocessing="EmotionDataset(training=False), complete prepared crop; not necessarily full original utterance")
    remaining = max_seconds - (time.monotonic() - started)
    if remaining <= 0:
        raise TimeoutError("Registered trace preparation consumed the cooperative time budget")
    capture_branch(model, batch, branch, context, directory, precision=precision, max_seconds=remaining)
    # Promote provenance only after the actual strict parent loader and both
    # protocol/media checks ran. Core direct callers cannot self-certify this.
    import json
    base = Path(directory)
    trace = json.loads((base / "trace.json").read_text("utf-8"))
    trace["context"]["origin"] = ("verified_registered_parent" if model_factory is build_model
                                    else "verified_synthetic_registered_parent")
    trace["parent_identity_verified"] = True
    (base / "trace.json").write_bytes(canonical(trace) + b"\n")
    receipt = json.loads((base / "receipt.json").read_text("utf-8"))
    receipt["trace_sha256"] = sha(base / "trace.json")
    (base / "receipt.json").write_bytes(canonical(receipt) + b"\n")
    return verify_replay(directory)
