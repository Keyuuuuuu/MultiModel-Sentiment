"""Frozen four-class cohort local FD arithmetic; no model or media execution.

This adapts the preserved exploratory local-gradient recipe, not its old neu
results. The target comes from the provided frozen cohort row, while both FD
directions always use PCG64(2026), independently of the per-sample window seed.
Numerical agreement does not authenticate an entire derivative, ranking, a
model/source, IG, human causality, or explanation faithfulness.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from . import endpoint_cohort_plan as _cohort
from . import endpoint_window_plan as _storage
from . import local_gradient_refinement as _old

WORK_PACKAGE = "ENDPOINT-COHORT-LOCAL-QUALITY-001"
METHOD_POLICY_SHA256 = "927934f1aa583b51159897ebcff5b849e7a93bf4dcead3fb6aaea319e289aad1"
METHOD_POLICY_PATH = Path(__file__).resolve().parents[2] / "configs/interpretability_endpoint_cohort_v1.json"
CLASSES = ["ang", "hap", "neu", "sad"]
SEED = 2026
H_DECIMALS = ("0.0001", "0.00003", "0.00001")
ASSESSMENT_H = ("0.00003", "0.00001")
PLAN_FILES = ("plan.json", "method_policy.json", "inputs.npz", "directions.npz", "points.npz")


def _method_policy(path):
    path = Path(path)
    if path.is_symlink() or _storage._sha(path) != METHOD_POLICY_SHA256:
        raise ValueError("Exact frozen cohort method policy SHA256 required; thresholds cannot change")
    value = _storage._read(path)
    local = value["local_numerical_check"]
    policy = dict(schema_version=1, policy_id=value["policy_id"] + "_LOCAL_FD",
        method_policy_sha256=METHOD_POLICY_SHA256,
        atol=local["absolute_tolerance"], rtol=local["relative_tolerance"],
        direction_stability_atol=.004, direction_stability_rtol=.10,
        quantization_floor=local["resolved_signal_floor"])
    if (value["classes"] != CLASSES or local["diagnostic_h_decimals"] != [H_DECIMALS[0]]
            or local["assessment_h_decimals"] != list(ASSESSMENT_H)
            or local["direction_generator"] != "Generator(PCG64(2026))"
            or local["direction_count"] != 2):
        raise ValueError("Frozen two-direction FD method differs")
    return policy


def endpoint_cohort_local_numerical_policy():
    """Read the source-pinned frozen method, without admitting an execution."""
    return _method_policy(METHOD_POLICY_PATH)


def _derive(x, gradient, mask, binding, expected_input_sha256, expected_gradient_sha256, policy):
    _cohort._inputs(x, gradient, mask)
    for name, expected, value in (("input", expected_input_sha256, x), ("raw gradient", expected_gradient_sha256, gradient)):
        if expected is not None and (not _storage._hex(expected) or _storage._tensor_sha(value) != expected):
            raise ValueError("Expected saved " + name + " identity differs")
    directions = _old._directions(mask)
    points, records = _old._points(x, mask, directions)
    plan = dict(schema_version=1, work_package=WORK_PACKAGE,
        study_scope="frozen_cohort_prospective_exploratory_two_direction_local_check",
        original_local_scale_failure_preserved=True, old_IG_or_power8_promoted=False,
        classes=CLASSES.copy(), **binding,
        planner_source_sha256=_storage._sha(__file__),
        arithmetic_dependency_source_sha256=_storage._sha(_old.__file__),
        cohort_binding_helper_source_sha256=_storage._sha(_cohort.__file__),
        method_policy_sha256=METHOD_POLICY_SHA256,
        numerical_policy=policy,
        numerical_policy_sha256=hashlib.sha256(_storage._canonical(policy) + b"\n").hexdigest(),
        seed=SEED, seed_scope="fixed_FD_direction_seed_not_per_sample_window_seed", bit_generator="PCG64",
        numpy_version=np.__version__, direction_count=2, h_decimals=list(H_DECIMALS),
        assessment_h=list(ASSESSMENT_H), diagnostic_h=[H_DECIMALS[0]],
        point_order="direction_then_h_then_plus_minus", point_count=12,
        input_shape=list(x.shape), valid_samples=int(mask.sum()),
        max_samples_including_padding=48000, sample_rate=16000,
        input_tensor_sha256=_storage._tensor_sha(x), raw_gradient_sha256=_storage._tensor_sha(gradient),
        mask_sha256=_storage._tensor_sha(mask),
        provided_expected_input_sha256=expected_input_sha256,
        provided_expected_gradient_sha256=expected_gradient_sha256,
        direction_sha256=[_storage._tensor_sha(value) for value in directions], points=records,
        padding_direction_zero=True, padding_input_original_bytes_preserved=True,
        renormalization_or_clipping=False, target_score="raw_frozen_true_class_logit",
        provided_cohort_binding_only=True, frozen_cohort_source_authenticated=False,
        execution_provenance_authenticated=False, gradient_target_or_execution_source_authenticated=False,
        actual_parent_or_execution_source_authenticated=False, numerical_gradient_quality_authenticated=False,
        whole_gradient_or_ranking_certificate=False, explanation_faithfulness_verified=False)
    return plan, points, directions


def plan_endpoint_cohort_local_quality(x, raw_gradient, mask, directory, *, sample_id, target_index,
        frozen_cohort_record, expected_cohort_manifest_sha256,
        cohort_json_sha256=_cohort.FROZEN_COHORT_JSON_SHA256,
        expected_input_sha256=None, expected_gradient_sha256=None,
        method_policy_path=METHOD_POLICY_PATH):
    """Freeze twelve exact FP32 points, with a provided frozen true-class target."""
    policy = _method_policy(method_policy_path)
    valid = _cohort._inputs(x, raw_gradient, mask)
    binding = _cohort._binding(sample_id, target_index, frozen_cohort_record,
        expected_cohort_manifest_sha256, cohort_json_sha256, valid)
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError("Cohort local-quality plans are immutable")
    x, gradient, mask = (np.array(value, copy=True, order="C") for value in (x, raw_gradient, mask))
    plan, points, directions = _derive(x, gradient, mask, binding, expected_input_sha256, expected_gradient_sha256, policy)
    plan["created_at"] = datetime.now(timezone.utc).isoformat()
    directory.mkdir(parents=True)
    with (directory / "method_policy.json").open("xb") as stream:
        stream.write(Path(method_policy_path).read_bytes())
    if _storage._sha(directory / "method_policy.json") != METHOD_POLICY_SHA256:
        raise ValueError("Frozen cohort method policy changed while copying")
    _old._npz(directory / "inputs.npz", x=x, raw_gradient=gradient, mask=mask)
    _old._npz(directory / "directions.npz", directions=directions)
    _old._npz(directory / "points.npz", points=points)
    _storage._write(directory / "plan.json", plan)
    _storage._write(directory / "manifest.json", dict(schema_version=1, files={
        name: dict(bytes=(directory / name).stat().st_size, sha256=_storage._sha(directory / name)) for name in PLAN_FILES}))
    return dict(plan=plan, points=points, directions=directions, directory=str(directory.resolve()),
        manifest_sha256=_storage._sha(directory / "manifest.json"))


def _inventory(directory, names, expected_manifest_sha256):
    directory = Path(directory)
    if (directory.is_symlink() or expected_manifest_sha256 is not None and
            (not _storage._hex(expected_manifest_sha256) or _storage._sha(directory / "manifest.json") != expected_manifest_sha256)):
        raise ValueError("Externally fixed cohort local-quality manifest differs")
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    if actual != set(names) | {"manifest.json"} or any(p.is_symlink() for p in directory.rglob("*")):
        raise ValueError("Closed cohort local-quality inventory required")
    manifest = _storage._read(directory / "manifest.json")
    if manifest.get("schema_version") != 1 or set(manifest.get("files", {})) != set(names):
        raise ValueError("Cohort local-quality manifest inventory differs")
    for name, record in manifest["files"].items():
        path = directory / name
        if path.stat().st_size != record["bytes"] or _storage._sha(path) != record["sha256"]:
            raise ValueError("Cohort local-quality evidence bytes changed")


def _external_bindings(plan, expected_cohort_manifest_sha256, expected_cohort_json_sha256, expected_frozen_cohort_record_sha256):
    for expected, key in ((expected_cohort_manifest_sha256, "provided_cohort_manifest_sha256"),
            (expected_cohort_json_sha256, "provided_cohort_json_sha256"),
            (expected_frozen_cohort_record_sha256, "provided_frozen_cohort_record_sha256")):
        if expected is not None and (not _storage._hex(expected) or plan.get(key) != expected):
            raise ValueError("Externally fixed frozen cohort source binding differs")


def _timestamp(value):
    if (not isinstance(value, str) or len(value) > 64
            or datetime.fromisoformat(value).utcoffset() != timezone.utc.utcoffset(None)):
        raise ValueError("Cohort local-quality timestamp must be UTC")


def verify_endpoint_cohort_local_plan(directory, *, expected_manifest_sha256=None,
        expected_cohort_manifest_sha256=None, expected_cohort_json_sha256=None,
        expected_frozen_cohort_record_sha256=None):
    """Recompute all saved points and binding metadata, with no model calls."""
    directory = Path(directory)
    _inventory(directory, PLAN_FILES, expected_manifest_sha256)
    policy = _method_policy(directory / "method_policy.json")
    plan = _storage._read(directory / "plan.json")
    _external_bindings(plan, expected_cohort_manifest_sha256, expected_cohort_json_sha256, expected_frozen_cohort_record_sha256)
    inputs = _old._load_npz(directory / "inputs.npz", ("x", "raw_gradient", "mask"))
    valid = _cohort._inputs(inputs["x"], inputs["raw_gradient"], inputs["mask"])
    binding = _cohort._binding(plan.get("sample_id"), plan.get("target_index"), plan.get("provided_frozen_cohort_record"),
        plan.get("provided_cohort_manifest_sha256"), plan.get("provided_cohort_json_sha256"), valid)
    computed, points, directions = _derive(inputs["x"], inputs["raw_gradient"], inputs["mask"], binding,
        plan.get("provided_expected_input_sha256"), plan.get("provided_expected_gradient_sha256"), policy)
    observed = dict(plan)
    _timestamp(observed.pop("created_at", None))
    saved_points = _old._load_npz(directory / "points.npz", ("points",))["points"]
    saved_directions = _old._load_npz(directory / "directions.npz", ("directions",))["directions"]
    if (_storage._canonical(observed) != _storage._canonical(computed)
            or saved_points.dtype != points.dtype or saved_points.shape != points.shape or saved_points.tobytes() != points.tobytes()
            or saved_directions.dtype != directions.dtype or saved_directions.shape != directions.shape
            or saved_directions.tobytes() != directions.tobytes()):
        raise ValueError("Cohort local-quality target, seed, points, input or gradient arithmetic differs")
    return dict(plan=plan, points=saved_points, directions=saved_directions, inputs=inputs,
        manifest_sha256=_storage._sha(directory / "manifest.json"), directory=str(directory.resolve()))


def _assess(saved, logits, observations, policy):
    plan = saved["plan"]
    target = plan["target_index"]
    if (not isinstance(logits, np.ndarray) or logits.dtype != np.float32 or logits.shape != (12, 4)
            or not np.isfinite(logits).all()):
        raise ValueError("Twelve finite ordered four-class FP32 logits required")
    if not isinstance(observations, list) or len(observations) != 12:
        raise ValueError("All twelve point observations required")
    _storage._canonical(observations)
    for row, point in zip(observations, plan["points"]):
        expected = dict(point_id=point["point_id"], input_tensor_sha256=point["input_tensor_sha256"],
            sample_id=plan["sample_id"], case_id=plan["case_id"], target_index=target, target_class=plan["target_class"])
        if (not isinstance(row, dict) or type(row.get("target_index")) is not int
                or any(row.get(key) != value for key, value in expected.items())):
            raise ValueError("Observed point order, input SHA, frozen sample or true-class target differs")
    x = saved["inputs"]["x"].astype(np.float64)
    gradient = saved["inputs"]["raw_gradient"].astype(np.float64)
    mask, points, pairs, directions = saved["inputs"]["mask"], saved["points"], [], []
    for direction in range(2):
        nominal = saved["directions"][direction].astype(np.float64)
        nominal_dot = float(np.sum(gradient * nominal, dtype=np.float64))
        local = []
        for step, h_decimal in enumerate(H_DECIMALS):
            first, h = direction * 6 + step * 2, float(h_decimal)
            plus, minus = points[first].astype(np.float64), points[first + 1].astype(np.float64)
            effective, center = (plus - minus) / (2 * h), (plus + minus) * .5 - x
            effective_dot = float(np.sum(gradient * effective, dtype=np.float64))
            a, b = (float(logits[index, target]) for index in (first, first + 1))
            difference, fd = a - b, (a - b) / (2 * h)
            residual, reference_scale = fd - effective_dot, max(abs(fd), abs(effective_dot))
            limit = policy["atol"] + policy["rtol"] * reference_scale
            agrees, resolved = abs(residual) <= limit, abs(effective_dot) > policy["quantization_floor"]
            quantization = (_old._ulp(logits[first, target]) + _old._ulp(logits[first + 1, target])) / (4 * h)
            row = dict(direction_index=direction, h_decimal=h_decimal,
                role="assessment" if h_decimal in ASSESSMENT_H else "diagnostic_only",
                plus_point_id=plan["points"][first]["point_id"], minus_point_id=plan["points"][first + 1]["point_id"],
                target_plus_logit=a, target_minus_logit=b, logit_difference_FP64=difference,
                nominal_gradient_dot=nominal_dot, effective_gradient_dot=effective_dot, finite_difference_FP64=fd,
                effective_minus_nominal_dot=effective_dot - nominal_dot,
                effective_direction_nominal_max_abs=float(np.max(np.abs(effective - nominal))),
                residual_FD_minus_effective_dot=residual, absolute_error=abs(residual), absolute_error_limit=limit,
                absolute_error_reference_scale=reference_scale,
                absolute_error_rule="atol_plus_rtol_times_max_abs_FD_effective_dot",
                numerical_agreement=bool(agrees), resolved_above_declared_floor=bool(resolved),
                pair_status="mismatch" if not agrees else ("locally_resolved_agreement" if resolved else "absolute_agreement_only_unresolved"),
                center_shift_max_abs=float(np.max(np.abs(center))), center_shift_L1=float(np.sum(np.abs(center), dtype=np.float64)),
                center_shift_gradient_dot=float(np.sum(gradient * center, dtype=np.float64)),
                zero_effective_perturbation_valid_fraction=float(np.mean(effective[mask] == 0)),
                plus_unchanged_valid_fraction=float(np.mean(plus[mask] == x[mask])),
                minus_unchanged_valid_fraction=float(np.mean(minus[mask] == x[mask])),
                output_FP32_half_ULP_FD_estimate=quantization, ULP_estimate_is_not_full_forward_error_bound=True,
                padding_direction_zero=bool((effective[~mask] == 0).all()))
            pairs.append(row)
            local.append(row)
        last = [p for p in local if p["role"] == "assessment"]
        first, last_point = last
        spread = abs(first["finite_difference_FP64"] - last_point["finite_difference_FP64"])
        stability_limit = policy["direction_stability_atol"] + policy["direction_stability_rtol"] * max(
            abs(first["finite_difference_FP64"]), abs(last_point["finite_difference_FP64"]))
        directions.append(dict(direction_index=direction, last_two_h=list(ASSESSMENT_H), FD_difference=spread,
            stability_limit=stability_limit, stable=bool(spread <= stability_limit),
            all_assessment_pairs_agree=all(p["numerical_agreement"] for p in last),
            all_assessment_pairs_resolved=all(p["resolved_above_declared_floor"] for p in last),
            effective_prediction_last_two_change=abs(first["effective_gradient_dot"] - last_point["effective_gradient_dot"])))
    agree = all(d["all_assessment_pairs_agree"] for d in directions)
    stable = all(d["stable"] for d in directions)
    resolved = all(d["all_assessment_pairs_resolved"] for d in directions)
    status = ("numerical_mismatch_under_policy" if not agree else "unstable_last_two_steps_under_policy" if not stable
        else "absolute_agreement_only_unresolved" if not resolved else "local_directional_agreement_under_policy")
    return dict(status=status, pairs=pairs, directions=directions, all_last_two_pairs_agree=agree,
        all_directions_stable=stable, all_last_two_pairs_resolved=resolved,
        numerically_supported_under_policy=agree and stable and resolved,
        admission_status="passed_local_directional_check" if agree and stable and resolved else "excluded_quality_gate",
        numerical_scope="two_fixed_local_directions_and_two_assessment_step_sizes_only",
        quantization_floor_units="absolute_effective_target_logit_directional_derivative",
        diagnostic_step_affects_acceptance=False, rounding_diagnostics_do_not_adjust_policy=True,
        derivative_or_forward_execution_authenticated=False, full_gradient_certificate=False,
        IG_completeness_or_convergence_verified=False, ranking_eligible=False, explanation_faithfulness_verified=False)


def _report(saved, numerical, directory, expected_plan_manifest_sha256):
    plan = saved["plan"]
    return dict(schema_version=1, work_package=WORK_PACKAGE,
        study_scope=plan["study_scope"], target_index=plan["target_index"], target_class=plan["target_class"],
        sample_id=plan["sample_id"], case_id=plan["case_id"], classes=CLASSES.copy(),
        provided_cohort_manifest_sha256=plan["provided_cohort_manifest_sha256"],
        provided_cohort_json_sha256=plan["provided_cohort_json_sha256"],
        provided_frozen_cohort_record_sha256=plan["provided_frozen_cohort_record_sha256"],
        method_policy_sha256=METHOD_POLICY_SHA256, plan_manifest_sha256=expected_plan_manifest_sha256,
        policy_sha256=_storage._sha(directory / "policy.json"), logits_sha256=_storage._sha(directory / "logits.npz"),
        observations_sha256=_storage._sha(directory / "observations.json"), numerical_results=numerical,
        source_sha256=_storage._sha(__file__), model_calls=0, point_forward_execution_authenticated=False,
        actual_parent_or_execution_source_authenticated=False, frozen_cohort_source_authenticated=False,
        gradient_target_or_execution_source_authenticated=False, original_local_scale_failure_preserved=True,
        old_IG_or_power8_promoted=False, full_gradient_certificate=False, ranking_eligible=False,
        explanation_faithfulness_verified=False)


def assess_endpoint_cohort_local_quality(plan_directory, logits, observations, directory, *, expected_plan_manifest_sha256):
    """Consume twelve saved outputs; no model callback or hidden forward exists."""
    saved = verify_endpoint_cohort_local_plan(plan_directory, expected_manifest_sha256=expected_plan_manifest_sha256)
    logits = logits.copy() if isinstance(logits, np.ndarray) else logits
    observations = json.loads(_storage._canonical(observations))
    policy = _method_policy(Path(plan_directory) / "method_policy.json")
    numerical = _assess(saved, logits, observations, policy)
    directory, source = Path(directory), Path(plan_directory)
    if directory.exists():
        raise FileExistsError("Cohort local-quality assessments are immutable")
    if directory.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Cohort local-quality plan and assessment must be disjoint")
    directory.mkdir(parents=True)
    (directory / "plan_evidence").mkdir()
    for name in PLAN_FILES + ("manifest.json",):
        shutil.copyfile(source / name, directory / "plan_evidence" / name)
    verify_endpoint_cohort_local_plan(directory / "plan_evidence", expected_manifest_sha256=expected_plan_manifest_sha256)
    _old._npz(directory / "logits.npz", logits=logits)
    _storage._write(directory / "observations.json", observations)
    _storage._write(directory / "policy.json", policy)
    report = _report(saved, numerical, directory, expected_plan_manifest_sha256)
    report["created_at"] = datetime.now(timezone.utc).isoformat()
    _storage._write(directory / "report.json", report)
    files = [p for p in directory.rglob("*") if p.is_file()]
    _storage._write(directory / "manifest.json", dict(schema_version=1, files={
        p.relative_to(directory).as_posix(): dict(bytes=p.stat().st_size, sha256=_storage._sha(p)) for p in sorted(files)}))
    return report


def verify_endpoint_cohort_local_quality(directory, *, expected_manifest_sha256=None,
        expected_cohort_manifest_sha256=None, expected_cohort_json_sha256=None,
        expected_frozen_cohort_record_sha256=None):
    """Recompute saved numeric admission without authenticating execution sources."""
    directory = Path(directory)
    names = {"logits.npz", "observations.json", "policy.json", "report.json"} | {
        "plan_evidence/" + name for name in PLAN_FILES + ("manifest.json",)}
    _inventory(directory, names, expected_manifest_sha256)
    report = _storage._read(directory / "report.json")
    saved = verify_endpoint_cohort_local_plan(directory / "plan_evidence", expected_manifest_sha256=report.get("plan_manifest_sha256"),
        expected_cohort_manifest_sha256=expected_cohort_manifest_sha256,
        expected_cohort_json_sha256=expected_cohort_json_sha256,
        expected_frozen_cohort_record_sha256=expected_frozen_cohort_record_sha256)
    policy = _method_policy(directory / "plan_evidence/method_policy.json")
    if _storage._canonical(_storage._read(directory / "policy.json")) != _storage._canonical(policy):
        raise ValueError("Frozen numerical thresholds or policy differ")
    logits = _old._load_npz(directory / "logits.npz", ("logits",))["logits"]
    observations = _storage._read(directory / "observations.json")
    numerical = _assess(saved, logits, observations, policy)
    expected = _report(saved, numerical, directory, saved["manifest_sha256"])
    observed = dict(report)
    _timestamp(observed.pop("created_at", None))
    if _storage._canonical(observed) != _storage._canonical(expected):
        raise ValueError("Cohort local-quality saved result, target, binding or provenance differs")
    return report


# Clear pure-data aliases for callers migrating the old evaluate/verify API.
evaluate_endpoint_cohort_local_quality = assess_endpoint_cohort_local_quality
verify_endpoint_cohort_local_gradient_quality = verify_endpoint_cohort_local_quality
