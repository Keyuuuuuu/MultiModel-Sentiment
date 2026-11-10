"""Read-only, source-bound A000 controls and numerical-quality view data.

All model execution predates this module. Quality is independently recalculated
from the three explicitly supplied registered raw runs. Original directory
hints are not resolved: complete content identities support portable copies.
No raw media, attribution maps, feature rankings or private paths are exported.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .capture_iemocap_audio import CLASSES, PROTOCOL, verify_iemocap_audio
from .iemocap_controls import verify_iemocap_controls
from .iemocap_attribution import verify_iemocap_attribution
from .input_attribution import verify_attribution
from .attribution_quality import MODEL_HASHES, POLICY_SHA256, verify_quality
from .trace_recorder import IEMOCAP_AUDIO_ONLY_CONTRACT, _raw, canonical, sha


def _read(path):
    return json.loads(Path(path).read_text("utf-8"))


def _context_scope(context):
    if (context.get("partition") not in {"train", "val"} or context.get("dataset") != "iemocap"
            or context.get("protocol_id") != PROTOCOL or context.get("input_modalities") != ["audio"]
            or context.get("eligible_as_paired_AV_parent") is not False):
        raise ValueError("Only fixed standalone IEMOCAP audio train/val scope may be read")


def _plan_scope(plan):
    if (plan.get("partition") not in {"train", "val"} or plan.get("branch") != "audio"
            or plan.get("target_class") not in CLASSES):
        raise ValueError("Saved analysis plan must preserve four-class audio train/val scope")


def _preflight_reference(directory):
    """JSON metadata only: reject forbidden scope before hashes/tensor reads."""
    directory = Path(directory)
    claim, trace = _read(directory / "execution_claim.json"), _read(directory / "trace/trace.json")
    context, parent = trace.get("context", {}), claim.get("parent_binding", {})
    _context_scope(context)
    if (claim.get("partition") not in {"train", "val"} or claim.get("partition") != context["partition"]
            or claim.get("protocol_id") != PROTOCOL or claim.get("input_modalities") != ["audio"]
            or claim.get("eligible_as_paired_AV_parent") is not False
            or trace.get("schema_version") != 2 or trace.get("class_contract") != IEMOCAP_AUDIO_ONLY_CONTRACT
            or trace.get("classes") != CLASSES or trace.get("branch") != "audio" or trace.get("variant") != "a0"
            or parent.get("dataset") != "iemocap" or parent.get("protocol") != PROTOCOL or parent.get("classes") != CLASSES
            or parent.get("experiment_id") != "IEMO4-A000" or parent.get("eligible_as_paired_AV_parent") is not False):
        raise ValueError("Registered A000 schema2/four-class/audio-only train/val scope required before tensor reads")


def _preflight_analysis(directory, kind):
    """Check outer and any nested raw/reference scopes using JSON alone."""
    directory = Path(directory)
    claim, plan = _read(directory / "execution_claim.json"), _read(directory / "plan.json")
    _plan_scope(plan)
    if claim.get("class_contract") != IEMOCAP_AUDIO_ONLY_CONTRACT:
        raise ValueError("Explicit fixed IEMOCAP analysis class scope required before tensor reads")
    if kind != "quality" and claim.get("partition") != plan["partition"]:
        raise ValueError("Outer analysis claim/plan train/val scope differs")
    if kind in {"quality", "attribution"}:
        _context_scope(dict(claim, partition=plan["partition"]))
        if claim.get("schema_version") != 2 or claim.get("classes") != CLASSES:
            raise ValueError("Schema2 four-class analysis claim required before tensor reads")
    if kind in {"controls", "attribution"}:
        _preflight_reference(directory / ("reference" if kind == "controls" else "reference_evidence"))
        raw_dir = directory / ("controls" if kind == "controls" else "attribution")
        raw_claim, raw_plan = _read(raw_dir / "execution_claim.json"), _read(raw_dir / "plan.json")
        _plan_scope(raw_plan)
        _context_scope(raw_claim.get("context", {}))
        if (raw_claim.get("class_contract") != IEMOCAP_AUDIO_ONLY_CONTRACT
                or raw_claim.get("branch") != "audio" or raw_plan["partition"] != plan["partition"]
                or raw_claim["context"]["partition"] != plan["partition"]):
            raise ValueError("Nested raw analysis train/val/class scope differs before tensor reads")


def _snapshot(directory):
    """Capture the complete declared bundle, including its original manifest."""
    directory = Path(directory)
    if (directory / "failure.json").exists() or (directory / "manifest.json").is_symlink():
        raise ValueError("Failed or linked analysis evidence refused")
    manifest = _read(directory / "manifest.json")
    files = manifest["files"]
    if (not 1 <= len(files) <= 256 or len({item["path"] for item in files}) != len(files)
            or sum(item["bytes"] for item in files) > 300 * 1024 * 1024):
        raise ValueError("Finite complete source bundle required")
    result = {"manifest.json": sha(directory / "manifest.json")}
    for item in files:
        relative = Path(item["path"])
        path = directory / relative
        if (relative.is_absolute() or ".." in relative.parts or "\\" in item["path"]
                or item["path"] == "manifest.json" or path.is_symlink()
                or any(parent.is_symlink() for parent in path.parents if parent == directory or directory in parent.parents)
                or path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]):
            raise ValueError("Source bundle bytes changed or paths redirected")
        result[item["path"]] = item["sha256"]
    return result


def _tensor_identity(tensors):
    return {name: dict(dtype=str(value.dtype), shape=list(value.shape),
        sha256=hashlib.sha256(_raw(value)).hexdigest()) for name, value in sorted(tensors.items())}


def _function_identity(raw, claim):
    """Reconstruct the assessor's complete shared-function identity from raw."""
    report = raw["report"]
    return dict(model={key: report[key] for key in MODEL_HASHES}, fingerprint_schema=report["model_fingerprint_schema"],
        inputs=_tensor_identity(raw["tensors"]["inputs.npz"]), computation_schema=report["model_computation_schema"],
        original_backbone_frozen=claim["original_backbone_frozen"], source_sha256=claim["source_sha256"],
        context={key: value for key, value in claim["context"].items() if key != "trace_id"},
        branch=claim["branch"], precision=claim["precision"], score=report["score"], target_class=report["fixed_target_class"],
        classes=report["classes"], class_contract=report["class_contract"], source_schema_version=report["schema_version"],
        quadrature=report["quadrature"], forward_policy_sha256=claim["forward_equivalence_policy_sha256"],
        forward_policy_id=claim["forward_equivalence_policy_id"], device=claim["device"], torch_version=claim["torch_version"],
        cuda_runtime=claim.get("cuda_runtime"), tf32_matmul=claim["tf32_matmul"], tf32_cudnn=claim["tf32_cudnn"])


def _metrics(raw, steps, target, policy):
    tensors, inputs = raw["tensors"]["attribution.npz"], raw["tensors"]["inputs.npz"]
    attribution, value, baseline, mask = tensors["attribution"], inputs["audio"], inputs["baseline"], inputs["audio_mask"]
    if (attribution.dtype != torch.float32 or value.dtype != torch.float32 or baseline.dtype != torch.float32
            or attribution.shape != value.shape or baseline.shape != value.shape or mask.shape != value.shape
            or mask.dtype != torch.bool or mask.shape[0] != 1 or not mask.any()
            or any(t.is_floating_point() and (t.dtype != torch.float32 or not torch.isfinite(t).all())
                   for t in [*tensors.values(), *inputs.values()])
            or attribution[~mask].count_nonzero() or baseline[mask].count_nonzero()
            or not torch.equal(baseline[~mask], value[~mask])):
        raise ValueError("Numerical quality requires original finite signed FP32 audio arrays and unchanged padding/baseline")
    for name in ("original_logits", "differentiable_logits", "baseline_logits"):
        if tensors[name].shape != (1, 4):
            raise ValueError("Four actual class-aligned endpoint/baseline outputs required")
    endpoint = float(tensors["differentiable_logits"][0, target])
    original = float(tensors["original_logits"][0, target])
    base = float(tensors["baseline_logits"][0, target])
    delta, native_delta = endpoint - base, original - base
    signed_sum = float(attribution.double().sum())
    residual = signed_sum - delta
    limit = policy["completeness_absolute_tolerance"] + policy["completeness_relative_to_score_delta"] * abs(delta)
    return dict(steps=steps, signed_attribution_sum=signed_sum, target_logit_delta=delta,
        original_eval_target_logit_delta=native_delta, completeness_residual=residual,
        original_eval_completeness_residual=signed_sum - native_delta, completeness_absolute_error=abs(residual),
        completeness_limit=limit, completeness_pass=abs(residual) <= limit,
        attribution_l1=float(attribution.double().abs().sum()), reported_residual_not_used=raw["report"].get("completeness_residual"))


def _quality_numbers(raw_runs, saved, policy, target):
    """Independently recalculate every displayed number and the policy gates."""
    metrics = [_metrics(raw, step, target, policy) for raw, step in zip(raw_runs, (16, 32, 64))]
    if saved.get("run_metrics") != metrics:
        raise ValueError("Saved quality metrics differ from independent float64 raw-array recalculation")
    final, previous = metrics[-1], metrics[-2]
    arrays = [run["tensors"]["attribution.npz"] for run in raw_runs]
    change = float((arrays[-1]["attribution"].double() - arrays[-2]["attribution"].double()).abs().sum()) / max(
        final["attribution_l1"], policy["normalized_l1_denominator_floor"])
    output_exact = all(torch.equal(arrays[0][key], item[key]) for item in arrays[1:]
                       for key in ("original_logits", "differentiable_logits", "baseline_logits"))
    complete = bool(final["completeness_pass"] and previous["completeness_pass"])
    stable = change <= policy["final_pair_normalized_l1_maximum"]
    supported = bool(complete and stable and output_exact)
    near_zero = abs(final["target_logit_delta"]) < policy["near_zero_score_delta_absolute_threshold"]
    relative_error = None if near_zero else abs(final["completeness_residual"]) / abs(final["target_logit_delta"])
    nonzero = final["attribution_l1"] > policy["normalized_l1_denominator_floor"]
    ranking = bool(supported and not near_zero and nonzero and relative_error <= policy["ranking_relative_completeness_error_maximum"])
    checked = dict(status="declared_grid_checks_pass" if supported else "declared_grid_checks_fail",
        numerically_supported_under_policy=supported, ranking_eligible=ranking,
        ranking_status="near_zero_do_not_rank" if near_zero else "eligible_under_declared_numerical_policy" if ranking else "not_eligible_under_declared_numerical_policy",
        near_zero_score_delta=near_zero, final_relative_completeness_error=relative_error,
        final_attribution_l1_nonzero=nonzero, final_pair_steps=[32, 64], final_pair_normalized_l1_change=change,
        final_pair_stability_pass=stable, last_two_completeness_pass=complete,
        all_endpoint_and_baseline_logits_exact=output_exact)
    if any(saved.get(key) != value for key, value in checked.items()):
        raise ValueError("Saved quality status, convergence or ranking gates differ from the original arrays")
    # Do not expose a copied legacy residual as an independently accepted value.
    checked["run_metrics"] = [{key: value for key, value in row.items() if key != "reported_residual_not_used"} for row in metrics]
    return checked


def build_analysis_comparison(reference_directory, *, controls_directory=None, quality_directory=None,
                              attribution_directories=None):
    """Build JSON data from closed registered evidence; never run a model.

    A quality assessment requires all three explicit registered attribution
    outer directories in 16/32/64 order. Their raw full-file snapshots, not old
    location hints or matching sample IDs, bind them to the quality report.
    All returned source identifiers are digests or safe dataset/run identifiers.
    """
    if (quality_directory is None) != (attribution_directories is None):
        raise ValueError("Quality and three registered attribution outer directories must be supplied together")
    if attribution_directories is not None and (not isinstance(attribution_directories, (list, tuple)) or len(attribution_directories) != 3):
        raise ValueError("Exactly three explicit registered outer directories in16/32/64 order required")
    _preflight_reference(reference_directory)
    if controls_directory is not None:
        _preflight_analysis(controls_directory, "controls")
    if quality_directory is not None:
        _preflight_analysis(quality_directory, "quality")
        for outer in attribution_directories:
            _preflight_analysis(outer, "attribution")
    watched = []

    def read_verified(directory, verifier):
        directory = Path(directory)
        before = _snapshot(directory)
        result = verifier(directory)
        if _snapshot(directory) != before:
            raise ValueError("Analysis evidence changed during verification")
        watched.append((directory, before))
        return result, before

    reference, reference_hashes = read_verified(reference_directory, verify_iemocap_audio)
    trace, context, report = reference["trace"], reference["trace"]["context"], reference["adapter_report"]
    if (trace["schema_version"] != 2 or trace["class_contract"] != IEMOCAP_AUDIO_ONLY_CONTRACT
            or trace["classes"] != CLASSES or context["partition"] not in {"train", "val"}
            or any(report["identities"].get(key) != context.get(key) for key in
                   ("manifest_sha256", "split_sha256", "prepared_sha256", "source_audio_sha256"))
            or context["prepared_metadata"]["source_audio_sha256"] != context["source_audio_sha256"]):
        raise ValueError("One registered IEMOCAP four-class standalone train/val reference required")
    tensors, binding = reference["tensors"], report["parent_binding"]
    label = int(tensors["input/labels"][0])
    safe_parent = {key: binding[key] for key in ("experiment_id", "run_id", "seed", "checkpoint_sha256", "config_sha256",
        "validation_job_sha256", "operation_terminal_sha256", "validation_result_sha256")}
    safe_sources = dict(report["identities"], **context["execution_source_sha256"])
    safe_sources["input_tensor_sha256"] = {key.removeprefix("input/"): hashlib.sha256(_raw(value)).hexdigest()
        for key, value in tensors.items() if key.startswith("input/")}
    payload = dict(schema_version=1, work_package="IEMOCAP-ANALYSIS-VIEW-001", dataset="iemocap", protocol_id=PROTOCOL,
        classes=CLASSES, sample_id=report["sample_id"], fold=report["fold"], partition=report["partition"],
        origin=report["origin"], synthetic=report["synthetic"], real_trained_parent=report["actual_real_trained_parent"],
        input_modalities=["audio"], eligible_as_paired_AV_parent=False,
        reference=dict(trace_id=trace["trace_id"], precision=trace["precision"], device=trace["device"],
            label_index=label, label_name=CLASSES[label], logits=tensors["output/logits"][0].float().tolist(),
            probabilities=tensors["output/probabilities"][0].float().tolist(), window_s=context["windows"][0],
            time_coordinate=context["time_coordinate"], reference_trace_files_sha256=report["trace_files_sha256"],
            adapter_files_sha256=reference_hashes, parent_identity=safe_parent, source_identity=safe_sources),
        controls=None, quality=None, fixed_target_class=None, fixed_target_index=None,
        analysis_status="not_provided", original_media_playback_available=False,
        validated_attribution_map_displayed=False, feature_ranking_displayed=False, raw_attribution_values_exported=False,
        explanation_faithfulness_verified=False, human_emotion_causality_verified=False, model_execution_performed=False,
        verification_scope="content_addressed_explicit_outer_sources_not_original_path_resolution")
    if controls_directory is not None:
        verified, control_hashes = read_verified(controls_directory, verify_iemocap_controls)
        control, raw = verified["report"], verified["raw_report"]
        if (control["reference_files_sha256"] != reference_hashes
                or control["reference_trace_files_sha256"] != report["trace_files_sha256"]
                or control["parent_binding"] != binding or control["source_identities"] != report["identities"]
                or control["origin"] != report["origin"] or control["synthetic"] != report["synthetic"]):
            raise ValueError("Controls are not bound to the complete displayed reference/source")
        plan = _read(Path(controls_directory) / "plan.json")
        windows = [plan["target_window_s"], *plan["control_windows_s"]]
        conditions = []
        for index, observation in enumerate(raw["observations"]):
            row = {key: observation[key] for key in ("condition", "logits", "probabilities", "prediction", "altered_valid_inputs")}
            row.update(window_role="original" if index == 0 else "identity_clone" if index == 1 else "target" if index == 2 else "matched",
                window_s=None if index < 2 else windows[index-2],
                fixed_target_logit=observation["logits"][control["fixed_target_index"]],
                fixed_target_probability=observation["probabilities"][control["fixed_target_index"]])
            conditions.append(row)
        payload["controls"] = dict(status=control["status"], fixed_target_class=control["fixed_target_class"],
            fixed_target_index=control["fixed_target_index"], manual_windows=True,
            window_coordinate="seconds_relative_to_model_input_crop", window_selection_scope="fixed_manual_not_attribution_ranked",
            conditions=conditions, effects=control["effects"], fixed_target_logit_effects=control["fixed_target_logit_effects"],
            probability_drop_pp=control["probability_drop_pp"], reference_baseline_exact=control["reference_baseline_exact"],
            explanation_faithfulness_verified=False, source_files_sha256={key: control_hashes[key] for key in
                ("manifest.json", "report.json", "execution_claim.json", "controls/manifest.json", "controls/report.json")})
        payload.update(fixed_target_class=control["fixed_target_class"], fixed_target_index=control["fixed_target_index"],
                       analysis_status="saved_analysis_bound")
    if quality_directory is not None:
        quality_directory = Path(quality_directory)
        saved, quality_hashes = read_verified(quality_directory, verify_quality)
        policy, plan = _read(quality_directory / "policy.json"), _read(quality_directory / "plan.json")
        if (sha(quality_directory / "policy.json") != POLICY_SHA256 or saved["schema_version"] != 2
                or saved["class_contract"] != IEMOCAP_AUDIO_ONLY_CONTRACT or saved["classes"] != CLASSES
                or [run["steps"] for run in plan["runs"]] != [16, 32, 64]
                or len(saved["source_snapshots"]) != 3 or plan["sample_id"] != report["sample_id"]
                or plan["partition"] != report["partition"] or plan["branch"] != "audio"):
            raise ValueError("Quality requires the complete fixed four-class registered grid")
        target = CLASSES.index(plan["target_class"])
        if payload["fixed_target_class"] is not None and (payload["fixed_target_class"] != plan["target_class"] or payload["fixed_target_index"] != target):
            raise ValueError("Fixed target differs between controls and numerical quality")
        raw_runs, identities, attribution_sources = [], [], []
        for step, outer_path, registered, snapshot in zip((16, 32, 64), attribution_directories, plan["runs"], saved["source_snapshots"]):
            outer_path = Path(outer_path)
            verified, outer_hashes = read_verified(outer_path, lambda path: verify_iemocap_attribution(path, reference_directory=reference_directory))
            raw_path = outer_path / "attribution"
            raw, raw_hashes = read_verified(raw_path, verify_attribution)
            outer, raw_report = verified["adapter_report"], raw["report"]
            raw_claim, raw_plan = _read(raw_path / "execution_claim.json"), _read(raw_path / "plan.json")
            if (outer["reference_evidence_sha256"] != reference_hashes or outer["parent_binding"] != binding
                    or outer["fixed_target_class"] != plan["target_class"] or outer["fixed_target_index"] != target
                    or outer["raw_manifest_sha256"] != raw_hashes["manifest.json"]
                    or registered["manifest_sha256"] != raw_hashes["manifest.json"]
                    or snapshot != dict(steps=step, files=raw_hashes)
                    or raw_report["steps"] != step or raw_plan["steps"] != step
                    or raw_report["method"] != "integrated_gradients" or raw_report["score"] != "target_logit"
                    or raw_report["quadrature"] != policy["quadrature"]
                    or raw_plan["baseline_domain"] != policy["baseline_domain"]
                    or raw_report["signed_raw_attribution"] is not True or raw_report["normalization"] != "none"
                    or outer["attribution_usable"] is not True or outer["status"] != "complete"
                    or raw_report["forward_equivalence_gate"]["accepted"] is not True):
                raise ValueError("Registered attribution/raw grid source identity, fixed target or generated-array contract differs")
            identity = _function_identity(raw, raw_claim)
            if identity != saved.get("shared_identity") or any(identity != previous for previous in identities):
                raise ValueError("Quality shared model/function/input/source identity differs from registered raw evidence")
            identities.append(identity); raw_runs.append(raw)
            attribution_sources.append(dict(steps=step, outer_manifest_sha256=outer_hashes["manifest.json"],
                raw_manifest_sha256=raw_hashes["manifest.json"], source_snapshot_sha256=hashlib.sha256(canonical(raw_hashes)).hexdigest()))
        checked = _quality_numbers(raw_runs, saved, policy, target)
        checked.update(steps=[16, 32, 64], fixed_target_class=plan["target_class"], fixed_target_index=target,
            policy_sha256=POLICY_SHA256, numerical_metrics_independently_recomputed=True,
            finite_grid_does_not_guarantee_convergence=True, numerical_support_is_explanation_faithfulness=False,
            validated_attribution_map_displayed=False, feature_ranking_displayed=False,
            source_files_sha256=quality_hashes, attribution_sources=attribution_sources,
            shared_model_sha256=identities[0]["model"])
        payload["quality"] = checked
        payload.update(fixed_target_class=plan["target_class"], fixed_target_index=target, analysis_status="saved_analysis_bound")
    for directory, before in watched:
        if _snapshot(directory) != before:
            raise ValueError("Analysis source bytes changed before JSON publication")
    # Also serves as an explicit no-NaN/no-Tensor JSON contract check.
    canonical(payload)
    return payload
