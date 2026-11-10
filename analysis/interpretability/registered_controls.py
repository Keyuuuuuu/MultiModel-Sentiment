"""Bind predeclared window controls to a verified registered-parent trace.

This independent analysis adapter never trains, downloads, accesses test media,
or controls power. Exact reference agreement is a validity check, not evidence
that an attribution method is faithful. The deadline is cooperative only.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

import avemotion.datasets as dataset_source
import avemotion.models as model_source
from avemotion.datasets import EmotionDataset, collate_batch
from avemotion.frozen_features import request_records, load_frozen_parent
from avemotion.models import build_model
from avemotion.train import check_prepared

from . import capture_registered as capture_source
from . import trace_recorder
from .trace_recorder import _raw, canonical, sha, verify_replay
from .window_controls import _write, prepare_windows, run_window_controls, seal_controls, verify_controls


def _read(path):
    return json.loads(Path(path).read_text("utf-8"))


def _reference_files(directory):
    return {name: sha(Path(directory) / name)
            for name in ("trace.json", "receipt.json", "tensors.npz")}


def _timing(record, synthetic):
    with np.load(record["prepared_path"], allow_pickle=False) as sample:
        duration = len(sample["audio"]) / int(sample["sample_rate"])
        metadata = json.loads(str(sample["metadata_json"])) if "metadata_json" in sample else None
    if metadata is None:
        if not synthetic:
            raise ValueError("Actual prepared crop/source timing metadata required")
        return dict(start_s=0., end_s=duration, mode="full_clip"), None
    if (metadata["sample_id"] != record["sample_id"]
            or abs(float(metadata["crop_duration_s"]) - duration) > 2 / 16000):
        raise ValueError("Prepared timing identity/duration differs")
    timing = {k: metadata[k] for k in ("crop_start_s", "crop_duration_s", "audio_source_start_s",
              "video_source_start_s", "timestamp_source", "temporal_policy")}
    start = float(metadata["crop_start_s"])
    return dict(start_s=start, end_s=start + duration, mode="full_clip"), timing


def run_registered_controls(plan, manifest, splits, *, fold, partition, sample_id,
                            branch, reference_trace, controls_plan, directory,
                            device="cpu", precision="fp32", max_seconds=120,
                            model_factory=build_model):
    """Run <=5 forwards after verifying one fixed train/val case and its trace.

    The reference trace is an earlier observation: the plan is persisted before
    this execution, not before all historical developer exposure. Synthetic
    factories can only produce synthetic registered-parent evidence.
    """
    if partition not in {"train", "val"}:
        raise ValueError("Registered controls refuse test before reading protocol/media")
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError("Use a new immutable registered-controls directory")
    if (branch not in {"audio", "visual"} or not isinstance(sample_id, str) or not sample_id
            or precision not in {"fp32", "bf16"}
            or not math.isfinite(max_seconds) or not 0 < max_seconds <= 120):
        raise ValueError("Explicit case, precision and finite cooperative budget required")
    started = time.monotonic()
    synthetic = model_factory is not build_model
    reference_hashes = _reference_files(reference_trace)
    replay = verify_replay(reference_trace)
    if _reference_files(reference_trace) != reference_hashes:
        raise ValueError("Reference files changed while decoding saved tensors")
    trace, context = replay["trace"], replay["trace"]["context"]
    expected_origin = "verified_synthetic_registered_parent" if synthetic else "verified_registered_parent"
    if (trace.get("parent_identity_verified") is not True or context.get("origin") != expected_origin
            or trace["branch"] != branch or trace["precision"] != precision
            or trace["device"] != str(torch.device(device))
            or context["partition"] != partition or context["fold"] != fold
            or context["sample_ids"] != [sample_id] or context["seed"] != plan["seed"]
            or context["campaign_id"] != plan["campaign_id"]):
        raise ValueError("Reference registered identity, single case, device or precision differs")
    sources = dict(model_source_sha256=sha(model_source.__file__),
                   dataset_source_sha256=sha(dataset_source.__file__),
                   adapter_source_sha256=sha(capture_source.__file__))
    if (any(context.get(k) != v for k, v in sources.items())
            or trace["source_sha256"] != sha(trace_recorder.__file__)
            or trace["torch_version"] != torch.__version__
            or trace["tf32_matmul"] != bool(torch.backends.cuda.matmul.allow_tf32)
            or trace["tf32_cudnn"] != bool(torch.backends.cudnn.allow_tf32)):
        raise ValueError("Reference computation source/environment differs")
    records, parents, _ = request_records(plan, manifest, splits, fold, partition)
    binding = parents[branch]
    if (context["parent_binding"] != binding or context["manifest_sha256"] != sha(manifest)
            or context["split_sha256"] != sha(splits)):
        raise ValueError("Reference parent/protocol binding differs")
    selected = [r for r in records if r["sample_id"] == sample_id]
    if len(selected) != 1:
        raise ValueError("Sample outside registered partition")
    record = selected[0]
    check_prepared(selected)
    media = [dict(sample_id=sample_id, sha256=sha(record["prepared_path"]))]
    if context["prepared_media"] != media:
        raise ValueError("Reference prepared media differs")
    batch = collate_batch([EmotionDataset(selected, branch, training=False)[0]])
    window, timing = _timing(record, synthetic)
    if context["windows"] != [window] or context["prepared_timing"] != [timing]:
        raise ValueError("Reference input window/source timing differs")
    current_inputs = {"input/" + k: v for k, v in batch.items() if isinstance(v, torch.Tensor)}
    reference_inputs = {k: v for k, v in replay["tensors"].items() if k.startswith("input/")}
    if (current_inputs.keys() != reference_inputs.keys()
            or any(v.dtype != reference_inputs[k].dtype or v.shape != reference_inputs[k].shape
                   or _raw(v) != _raw(reference_inputs[k]) for k, v in current_inputs.items())):
        raise ValueError("Reprepared input tensor bytes differ from reference")
    model = load_frozen_parent(binding, plan, fold, branch, device, model_factory=model_factory)
    direct_context = dict(context, origin="synthetic_fixture" if synthetic else "provided_model_unverified")
    prepare_windows(batch, model, branch, direct_context, controls_plan)

    def unchanged():
        if (sha(record["prepared_path"]) != media[0]["sha256"]
                or sha(Path(binding["output_dir"]) / "fit/best.pt") != binding["checkpoint_sha256"]
                or sha(Path(binding["output_dir"]) / "fit/config.json") != binding["config_sha256"]
                or sha(manifest) != context["manifest_sha256"] or sha(splits) != context["split_sha256"]
                or _reference_files(reference_trace) != reference_hashes):
            raise ValueError("Bound parent/media/protocol/reference changed during execution")

    unchanged()
    if time.monotonic() - started >= max_seconds:
        raise TimeoutError("Preparation consumed original cooperative deadline")
    directory.mkdir(parents=True, exist_ok=False)
    _write(directory / "plan.json", controls_plan)
    _write(directory / "execution_claim.json", dict(
        work_package="REGISTERED-CONTROLS-001", created_at=datetime.now(timezone.utc).isoformat(),
        fold=fold, partition=partition, sample_id=sample_id, branch=branch, parent_binding=binding,
        origin=expected_origin, reference_trace_files=reference_hashes,
        manifest_sha256=context["manifest_sha256"], split_sha256=context["split_sha256"],
        prepared_media=media, windows=[window], prepared_timing=[timing], precision=precision,
        device=str(torch.device(device)), source_sha256=sha(__file__), reference_sources=sources,
        input_sha256={k: hashlib.sha256(_raw(v)).hexdigest() for k, v in current_inputs.items()},
        plan_sha256=sha(directory / "plan.json"), max_seconds=max_seconds,
        historical_development_exposure="reference_trace_already_observed_not_confirmatory",
        deadline_kind="cooperative_checks_not_native_operator_interrupt"))
    try:
        remaining = max_seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("Original cooperative deadline exceeded before controls")
        raw = run_window_controls(model, batch, branch, direct_context, controls_plan,
                                  directory / "controls", precision=precision, max_seconds=remaining)
        seal_controls(directory / "controls")
        unchanged()
        original = torch.tensor(raw["observations"][0]["logits"], dtype=torch.float32)
        reference_exact = torch.equal(original, replay["tensors"]["output/logits"][0].float().cpu())
        valid = reference_exact and raw["status"] == "complete"
        if time.monotonic() - started >= max_seconds:
            raise TimeoutError("Original cooperative deadline exceeded before binding report")
        report = dict(work_package="REGISTERED-CONTROLS-001", origin=expected_origin,
            status=("complete" if valid else "inconclusive_reference_drift" if not reference_exact
                    else raw["status"]), reference_baseline_exact=reference_exact,
            registered_parent_binding_verified=True, actual_trained_parent_bound=not synthetic,
            synthetic_only=synthetic, effects=raw["effects"] if valid else None,
            raw_controls_report_sha256=sha(directory / "controls/report.json"),
            observations=raw["observations"], reference_trace_files=reference_hashes,
            plan_sha256=sha(directory / "plan.json"), comparisons_are_descriptive=True,
            explanation_faithfulness_verified=False, human_emotion_causality_verified=False,
            test_or_fit_performed=False, modality_absence_simulated=False,
            readback_without_reference="bundle_bytes_and_internal_consistency_only",
            future_context="full_prepared_clip_available", elapsed_seconds=time.monotonic() - started)
        _write(directory / "binding_report.json", report)
        files = [directory / n for n in ("plan.json", "execution_claim.json", "binding_report.json")]
        files += sorted((directory / "controls").iterdir())
        _write(directory / "manifest.json", dict(files=[dict(
            path=p.relative_to(directory).as_posix(), sha256=sha(p), bytes=p.stat().st_size) for p in files]))
        result = verify_registered_controls(directory, reference_trace=reference_trace)
        if time.monotonic() - started >= max_seconds:
            raise TimeoutError("Original cooperative deadline exceeded during sealing/readback")
        return result
    except BaseException as error:
        _write(directory / "failure.json", dict(error_type=type(error).__name__, message=str(error),
                                               retry_same_directory_allowed=False))
        raise


def verify_registered_controls(directory, *, reference_trace=None):
    """Verify sealed bundle bytes and internal consistency, without inference.

    Without reference_trace this does not independently recheck the external
    reference or its baseline agreement. With it, recheck all three reference
    file hashes around decoding, then recompute baseline agreement and status.
    The returned report is the original sealed report, never a promoted copy.
    """
    directory = Path(directory)
    if (directory / "failure.json").exists():
        raise ValueError("Failed registered controls cannot be verified")
    raw = verify_controls(directory / "controls")
    expected = {"plan.json", "execution_claim.json", "binding_report.json", "controls/manifest.json"}
    expected |= {"controls/" + item["path"] for item in _read(directory / "controls/manifest.json")["files"]}
    manifest = _read(directory / "manifest.json")
    if len(manifest["files"]) != len(expected) or {x["path"] for x in manifest["files"]} != expected:
        raise ValueError("Incomplete registered controls manifest")
    for item in manifest["files"]:
        path = directory / item["path"]
        if path.is_symlink() or path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
            raise ValueError("Registered controls bytes changed")
    report, claim = _read(directory / "binding_report.json"), _read(directory / "execution_claim.json")
    if (report["plan_sha256"] != sha(directory / "plan.json")
            or claim["plan_sha256"] != report["plan_sha256"]
            or _read(directory / "plan.json") != _read(directory / "controls/plan.json")
            or report["raw_controls_report_sha256"] != sha(directory / "controls/report.json")
            or report["observations"] != raw["observations"]
            or report["reference_trace_files"] != claim["reference_trace_files"]
            or report["origin"] != claim["origin"]
            or (report["status"] == "complete" and (report["reference_baseline_exact"] is not True
                or raw["status"] != "complete" or report["effects"] != raw["effects"]))
            or (report["status"] != "complete" and report["effects"] is not None)):
        raise ValueError("Registered controls evidence is inconsistent")
    if reference_trace is not None:
        before = _reference_files(reference_trace)
        if before != claim["reference_trace_files"]:
            raise ValueError("External reference file hashes differ from sealed binding")
        replay = verify_replay(reference_trace)
        if _reference_files(reference_trace) != before:
            raise ValueError("External reference changed during readback")
        original = torch.tensor(raw["observations"][0]["logits"], dtype=torch.float32)
        exact = torch.equal(original, replay["tensors"]["output/logits"][0].float().cpu())
        status = ("complete" if exact and raw["status"] == "complete"
                  else "inconclusive_reference_drift" if not exact else raw["status"])
        if report["reference_baseline_exact"] != exact or report["status"] != status:
            raise ValueError("External reference baseline/status differs from sealed report")
    return report
