"""Read-only, source-bound intervention comparisons for the replay interface.

Only sealed REGISTERED-CONTROLS-001 evidence is accepted. All values originate
in saved observations; this module never runs a model or an intervention. A
non-complete execution exposes observations but no usable effect estimates.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .registered_controls import verify_registered_controls
from .trace_recorder import canonical, sha, verify_replay


def _read(path):
    return json.loads(Path(path).read_text("utf-8"))


def _references(directory):
    return {name: sha(Path(directory) / name)
            for name in ("trace.json", "receipt.json", "tensors.npz")}


def _evidence_files(directory):
    names = ("plan.json", "execution_claim.json", "binding_report.json", "manifest.json",
             "controls/report.json", "controls/manifest.json")
    return {name: sha(directory / name) for name in names}


def _validate_observation(observation, classes):
    logits = np.asarray(observation["logits"], dtype=np.float64)
    probabilities = np.asarray(observation["probabilities"], dtype=np.float64)
    if (logits.shape != (len(classes),) or probabilities.shape != logits.shape
            or not np.isfinite(logits).all() or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or (probabilities > 1).any()):
        raise ValueError("Finite class-aligned saved observations required")
    expected = np.exp(logits - logits.max())
    expected /= expected.sum()
    if (not np.allclose(probabilities, expected, atol=1e-6, rtol=0)
            or observation["prediction"] != classes[int(probabilities.argmax())]):
        raise ValueError("Saved probabilities/prediction differ from logits")
    return logits, probabilities


def build_controls_comparison(directory, *, reference_trace, replay_payload):
    """Export an already executed comparison bound to the displayed trace.

    The replay payload must contain its original branch reference_files and
    output values. Merely supplying direct WINDOW-CONTROLS files is rejected;
    registered parent evidence and the external reference are both rechecked.
    """
    directory = Path(directory)
    if not (directory / "execution_claim.json").is_file():
        raise ValueError("Sealed registered controls required; direct controls are not accepted")
    claim = _read(directory / "execution_claim.json")
    # Reject forbidden scope before any trace tensor hash/decode or verifier.
    if (claim.get("work_package") != "REGISTERED-CONTROLS-001"
            or claim.get("partition") not in {"train", "val"}
            or claim.get("branch") not in {"audio", "visual"}):
        raise ValueError("Registered train/val comparison scope required")
    source_files = _evidence_files(directory)
    reference_files = _references(reference_trace)
    report = verify_registered_controls(directory, reference_trace=reference_trace)
    replay = verify_replay(reference_trace)
    trace, context = replay["trace"], replay["trace"]["context"]
    plan = _read(directory / "plan.json")
    raw = _read(directory / "controls/report.json")
    branch = claim["branch"]
    displayed = replay_payload.get("branches", {}).get(branch, {})
    classes = trace["classes"]
    identity_keys = ("partition", "fold", "prepared_media", "windows", "prepared_timing",
                     "manifest_sha256", "split_sha256")
    if (report.get("registered_parent_binding_verified") is not True
            or trace.get("parent_identity_verified") is not True
            or claim["sample_id"] != replay_payload.get("sample_id")
            or context.get("sample_ids") != [claim["sample_id"]]
            or trace["branch"] != branch or plan["branch"] != branch
            or plan["sample_id"] != claim["sample_id"]
            or plan["partition"] != claim["partition"]
            or any(claim.get(k) != context.get(k) for k in identity_keys)
            or claim["parent_binding"] != context.get("parent_binding")
            or claim["precision"] != trace["precision"] or claim["device"] != trace["device"]
            or displayed.get("precision") != trace["precision"]
            or displayed.get("device") != trace["device"]
            or displayed.get("trace_id") != trace["trace_id"]
            or displayed.get("origin") != context["origin"]
            or report["origin"] != context["origin"]
            or replay_payload.get("classes") != classes or displayed.get("classes") != classes
            or raw["classes"] != classes
            or replay_payload.get("reference_files", {}).get(branch) != reference_files
            or reference_files != claim["reference_trace_files"]
            or displayed.get("logits") != replay["tensors"]["output/logits"][0].float().tolist()
            or displayed.get("probabilities") != replay["tensors"]["output/probabilities"][0].float().tolist()):
        raise ValueError("Comparison parent/sample/classes/source differ from displayed replay")
    origin = context["origin"]
    synthetic = origin == "verified_synthetic_registered_parent"
    real = origin == "verified_registered_parent" and trace.get("parent_identity_verified") is True
    if (not (synthetic or real) or report["synthetic_only"] != synthetic
            or report["actual_trained_parent_bound"] != real
            or raw.get("intervention_domain") != "post_preprocessing_normalized_model_input"
            or plan.get("baseline_domain") != "zero_in_normalized_model_input"):
        raise ValueError("Registered origin or normalized-input intervention domain differs")
    target = plan["target_class"]
    if target not in classes or raw["fixed_target_class"] != target:
        raise ValueError("Fixed target class differs")
    target_index = classes.index(target)
    observations = raw["observations"]
    status = report["status"]
    valid = status == "complete"
    if status not in {"complete", "inconclusive_reference_drift", "inconclusive_repeat_drift"}:
        raise ValueError("Unsupported comparison status")
    expected_conditions = ["original", "identity_clone_control"]
    if raw["status"] == "complete":
        expected_conditions += ["target_window"] + [f"matched_window_{i+1}" for i in range(len(plan["control_windows_s"]))]
    if [o["condition"] for o in observations] != expected_conditions or not 2 <= len(observations) <= 5:
        raise ValueError("Unexpected saved comparison conditions")
    parsed = [_validate_observation(o, classes) for o in observations]
    repeat_exact = observations[0]["logits"] == observations[1]["logits"]
    if (repeat_exact != raw["baseline_repeat_exact"]
            or (valid and (not repeat_exact or not report["reference_baseline_exact"]))
            or (not valid and report["effects"] is not None)):
        raise ValueError("Repeat/reference drift must remain inconclusive")
    effects = None
    if valid:
        probabilities = [p[target_index] for _, p in parsed]
        drops = [float(probabilities[0] - value) for value in probabilities[2:]]
        expected_effects = dict(target_probability_drop=drops[0], matched_probability_drops=drops[1:],
            target_drop_minus_control_mean=drops[0] - sum(drops[1:]) / len(drops[1:]))
        if report["effects"] != expected_effects:
            raise ValueError("Saved effect estimates differ from raw observations")
        effects = dict(target_probability_drop_pp=100 * drops[0],
            matched_probability_drops_pp=[100 * d for d in drops[1:]],
            target_drop_minus_control_mean_pp=100 * expected_effects["target_drop_minus_control_mean"],
            target_logit_drop=float(parsed[0][0][target_index] - parsed[2][0][target_index]))
    labels = dict(original="原始输入", identity_clone_control="原样克隆对照", target_window="目标时窗置零")
    conditions = []
    for i, (observation, (logits, probabilities)) in enumerate(zip(observations, parsed)):
        name = observation["condition"]
        window = (None if i < 2 else plan["target_window_s"] if i == 2
                  else plan["control_windows_s"][i - 3])
        count = observation["altered_valid_inputs"]
        if (type(count) is not int or count < 0 or (i < 2 and count != 0)
                or (i >= 2 and count != raw["valid_counts"][i - 2])):
            raise ValueError("Saved altered input count differs from matched plan")
        conditions.append(dict(condition=name, label=labels.get(name, f"匹配对照窗 {i - 2}"),
            logits=observation["logits"], probabilities=observation["probabilities"],
            prediction=observation["prediction"], altered_valid_inputs=count, window_s=window,
            target_logit=float(logits[target_index]), target_probability=float(probabilities[target_index]),
            delta_from_original_logit=(float(logits[target_index] - parsed[0][0][target_index]) if valid else None),
            delta_from_original_probability_pp=(100 * float(probabilities[target_index] - parsed[0][1][target_index])
                                                if valid else None)))
    result = dict(schema_version=1, work_package="CONTROLS-VIEW-001", sample_id=claim["sample_id"],
        branch=branch, classes=classes, partition=claim["partition"], status=status,
        origin=origin, synthetic_only=synthetic, actual_trained_parent_bound=real,
        origin_label="合成输入 · 随机 tiny 权重" if synthetic else "登记训练父 · 保存干预记录",
        operation="归一化模型输入置零", intervention_domain=raw["intervention_domain"],
        fixed_target_class=target, conditions=conditions, effects=effects, effects_valid=valid,
        baseline_repeat_exact=repeat_exact, reference_baseline_exact=report["reference_baseline_exact"],
        input_window=claim["windows"][0], reference_files=reference_files,
        parent={k: claim["parent_binding"][k] for k in ("experiment_id", "run_id", "fold", "checkpoint_sha256", "config_sha256")},
        source_files=source_files, comparisons_are_descriptive=True,
        explanation_faithfulness_verified=False, human_emotion_causality_verified=False,
        modality_absence_simulated=False, fit_or_test_performed=False,
        output_scope="full_prepared_clip_predictions_under_saved_input_conditions")
    if len(canonical(result)) > 64 * 1024:
        raise ValueError("Compact comparison payload exceeds 64 KiB")
    if _references(reference_trace) != reference_files or _evidence_files(directory) != source_files:
        raise ValueError("Comparison or reference changed during export")
    return result
