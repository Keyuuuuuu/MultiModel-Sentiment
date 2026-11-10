"""Pure NumPy display data for a case already accepted by the strict outer reader.

This internal renderer does not verify a parent or execution provenance. It must
never be exposed as a real-case exporter without the caller's complete reader.
It opens no checkpoint, model, source media or saved-case files.
"""
import base64
import hashlib
import io
import json
import math
import re
import wave

import numpy as np

CLASSES = ["ang", "hap", "neu", "sad"]
CONDITIONS = ["original", "identity", "target_zero", "low_zero", "random_zero"]
RATE = 16000
TARGET = 2
BIN_SAMPLES = 32
MAX_PAYLOAD_BYTES = 4 * 1024 * 1024


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _tensor_sha(value):
    return _sha(value.tobytes(order="C"))


def _hex(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _array(value, name, dtype=None, shape=None):
    if (not isinstance(value, np.ndarray) or value.dtype.hasobject
            or (dtype is not None and value.dtype != dtype)
            or (shape is not None and value.shape != shape)
            or (value.dtype.kind == "f" and not np.isfinite(value).all())):
        raise ValueError("Finite original array contract differs: " + name)
    return value


def _bins(length, maximum=None, size=None):
    step = size if size is not None else max(1, math.ceil(length / maximum))
    return [(first, min(length, first + step)) for first in range(0, length, step)]


def _matrix(value, max_rows, max_columns):
    matrix = value.reshape((-1, value.shape[-1])) if value.ndim > 1 else value.reshape(1, -1)
    rows, columns = _bins(matrix.shape[0], maximum=max_rows), _bins(matrix.shape[1], maximum=max_columns)
    preview = [[float(matrix[a:b, c:d].mean(dtype=np.float64)) for c, d in columns] for a, b in rows]
    return dict(rows=preview, reduction="contiguous_block_mean", row_index_ranges=[list(v) for v in rows],
        column_index_ranges=[list(v) for v in columns])


def _playback(values, scale):
    pcm = np.rint(np.clip(values.astype(np.float64) * scale, -1., 1.) * 32767.).astype("<i2").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(1); stream.setsampwidth(2); stream.setframerate(RATE); stream.writeframes(pcm)
    raw = buffer.getvalue()
    return dict(audio_data_uri="data:audio/wav;base64," + base64.b64encode(raw).decode("ascii"),
        playback_wav_sha256=_sha(raw), playback_pcm_sha256=_sha(pcm))


def _attachment(value, report, valid):
    if (not isinstance(value, dict) or not _hex(value.get("source_audio_sha256"))
            or value["source_audio_sha256"] != report.get("source_audio_sha256")
            or type(value.get("sample_rate")) is not int or value["sample_rate"] != RATE
            or type(value.get("valid_samples")) is not int or value["valid_samples"] != valid):
        raise ValueError("Original audio source identity/rate/valid length differs")
    start, end = value.get("source_start_s"), value.get("source_end_s")
    if (type(start) not in (int, float) or type(end) not in (int, float)
            or not math.isfinite(start) or not math.isfinite(end) or start < 0
            or not math.isclose(end - start, valid / RATE, rel_tol=0., abs_tol=1e-10)
            or not math.isclose(value.get("duration_s", -1), valid / RATE, rel_tol=0., abs_tol=1e-10)):
        raise ValueError("Original audio crop duration or sample coordinates differ")
    uri = value.get("audio_data_uri")
    prefix = "data:audio/wav;base64,"
    if not isinstance(uri, str) or not uri.startswith(prefix) or len(uri) > 1024 * 1024:
        raise ValueError("One bounded embedded original PCM WAV required")
    try:
        raw = base64.b64decode(uri[len(prefix):], validate=True)
        with wave.open(io.BytesIO(raw), "rb") as stream:
            if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getcomptype(), stream.getnframes()) != (1, 2, RATE, "NONE", valid):
                raise ValueError("Original embedded PCM rate/shape differs")
            pcm = stream.readframes(valid + 1)
    except (ValueError, wave.Error, EOFError) as error:
        raise ValueError("Original embedded PCM is invalid") from error
    if len(pcm) != valid * 2 or any(value.get(k, digest) != digest for k, digest in
            (("excerpt_wav_sha256", _sha(raw)), ("excerpt_pcm_sha256", _sha(pcm)))):
        raise ValueError("Original embedded PCM bytes or supplied hash differ")
    return dict(audio_data_uri=uri, source_audio_sha256=value["source_audio_sha256"],
        source_start_s=start, source_end_s=end, sample_rate=RATE, valid_samples=valid, duration_s=valid / RATE,
        excerpt_wav_sha256=_sha(raw), excerpt_pcm_sha256=_sha(pcm), scope="original_reference_only",
        normalization="none_original_PCM16_preserved", edited_audio_available=False)


def _sequence(tensors, duration):
    values = _array(tensors.get("sequence"), "sequence", np.float32)
    if values.ndim != 3 or values.shape[0] != 1 or not 0 < values.shape[1] <= 48000 or not 0 < values.shape[2] <= 8192:
        raise ValueError("One finite saved sequence [1,S,C] required")
    mask = _array(tensors.get("mask"), "sequence mask", np.bool_, values.shape[:2])
    raw_times = _array(tensors.get("anchor_times"), "anchor times")
    if (raw_times.dtype not in (np.float32, np.float64) or raw_times.shape not in ((values.shape[1],), mask.shape)
            or not mask.any()):
        raise ValueError("Finite float anchors and a nonempty sequence mask required")
    times = raw_times[None, :] if raw_times.ndim == 1 else raw_times
    chosen, stamps = values[0, mask[0]], times[0, mask[0]].astype(np.float64)
    if np.any(np.diff(stamps) <= 0) or np.any(stamps < 0) or np.any(stamps > duration + 1e-7):
        raise ValueError("Saved valid sequence anchors must increase within crop time")
    preview = _matrix(chosen, 128, 32)
    rows = preview["row_index_ranges"]
    return dict(values=preview["rows"], times_s=[float(stamps[a:b].mean()) for a, b in rows],
        rms=[float(np.sqrt(np.square(chosen[a:b].astype(np.float64)).mean())) for a, b in rows],
        reduction=preview["reduction"], row_index_ranges=rows, column_index_ranges=preview["column_index_ranges"],
        sha256=_tensor_sha(values), mask_sha256=_tensor_sha(mask), anchor_times_sha256=_tensor_sha(raw_times),
        original_anchor_shape=list(raw_times.shape),
        anchor_normalization="single_case_axis_added_for_display_only" if raw_times.ndim == 1 else "original_single_case_axis_preserved",
        original_shape=list(values.shape), valid_token_count=len(chosen), layer_scope="current_condition_actual_endpoint",
        time_axis="saved_valid_relative_anchors_only", activation_not_attribution=True)


def _modules(condition):
    records, tensors = condition.get("module_records"), condition["tensors"]
    if not isinstance(records, list) or len(records) != 3 or {r.get("array_key") for r in records} != {"module_00", "module_01", "module_02"}:
        raise ValueError("All three independently saved module records required per condition")
    result, names = [], set()
    for record in records:
        name = record.get("name")
        if not isinstance(name, str) or re.fullmatch("[A-Za-z0-9_./-]{1,160}", name) is None or name in names:
            raise ValueError("Unique bounded saved module names required")
        names.add(name)
        value = _array(tensors.get(record["array_key"]), "module", np.float32)
        if (not value.size or not 1 <= value.ndim <= 5 or any(v <= 0 for v in value.shape)
                or record.get("shape") != list(value.shape) or record.get("dtype") not in ("float32", "torch.float32")
                or record.get("sha256") != _tensor_sha(value) or record.get("time_axis") is not None):
            raise ValueError("Saved module shape/dtype/hash or no-time-axis contract differs")
        kind = record.get("type", record.get("module_type", "saved_module"))
        if not isinstance(kind, str) or re.fullmatch("[A-Za-z0-9_.]{1,128}", kind) is None:
            raise ValueError("Safe module type required")
        preview = _matrix(value, 32, 64)
        result.append(dict(name=name, type=kind, shape=list(value.shape), sha256=_tensor_sha(value),
            time_axis=None, array_key=record["array_key"], layer_scope="current_condition_actual_endpoint", **preview))
    return result


def _quality(quality, gradient):
    if (quality.get("target_index") != TARGET or quality.get("target_class") != "neu" or quality.get("classes") != CLASSES
            or quality.get("work_package") != "LOCAL-GRADIENT-REFINEMENT-001"
            or quality.get("study_scope") != "exploratory_after_V1_scale_failure"
            or quality.get("prior_V1_failure_preserved") is not True or quality.get("V1_policy_promoted") is not False
            or gradient.get("fixed_target_index") != TARGET or gradient.get("fixed_target_class") != "neu"):
        raise ValueError("Original fixed-target exploratory local numerical scope required")
    result = quality.get("numerical_results", {})
    directions = result.get("directions", [])
    if (result.get("numerical_scope") != "two_fixed_local_directions_and_two_assessment_step_sizes_only"
            or len(directions) != 2 or [d.get("direction_index") for d in directions] != [0, 1]
            or any(d.get("last_two_h") != ["0.00003", "0.00001"] for d in directions)
            or any(result.get(k) is not False for k in ("full_gradient_certificate", "IG_completeness_or_convergence_verified", "ranking_eligible", "explanation_faithfulness_verified"))):
        raise ValueError("Local report cannot upgrade the two-direction check")
    passed = (result.get("status") == "local_directional_agreement_under_policy"
        and all(result.get(k) is True for k in ("numerically_supported_under_policy", "all_last_two_pairs_agree", "all_directions_stable", "all_last_two_pairs_resolved"))
        and gradient.get("finite_input_gradient") is True and gradient.get("gradient_generated") is True)
    return bool(passed), result.get("status")


def payload_from_verified_endpoint_case(case, original_audio_attachment):
    """Render validated dictionaries only; the public exporter must call its strict reader first."""
    report = case.get("report", {})
    if (not isinstance(case.get("case_id"), str) or not 0 < len(case["case_id"]) <= 256
            or report.get("case_id") != case["case_id"] or not _hex(case.get("case_manifest_sha256"))
            or report.get("classes") != CLASSES or report.get("fixed_target_index") != TARGET
            or report.get("fixed_target_class") != "neu" or report.get("sample_rate") != RATE
            or report.get("partition") not in ("train", "val") or type(report.get("fold")) is not int
            or not isinstance(report.get("sample_id"), str) or not _hex(report.get("source_audio_sha256"))):
        raise ValueError("Explicit four-class fixed-target case summary required")
    conditions = case.get("conditions")
    window = case.get("window_plan", {})
    plan, inputs = window.get("plan", {}), window.get("inputs", {})
    if (not isinstance(conditions, list) or [c.get("condition") for c in conditions] != CONDITIONS
            or plan.get("eligible") is not True or plan.get("condition_order") != CONDITIONS
            or plan.get("target_index") != TARGET or plan.get("target_class") != "neu"):
        raise ValueError("All five saved endpoint conditions and eligible matching plan required")
    original = _array(inputs.get("x"), "original plan input", np.float32)
    mask = _array(inputs.get("mask"), "original plan mask", np.bool_, original.shape)
    gradient = _array(inputs.get("raw_gradient"), "original raw gradient", np.float32, original.shape)
    gxi = _array(inputs.get("gxi"), "original signed gradient times input", np.float32, original.shape)
    if original.ndim != 2 or original.shape[0] != 1 or not 1 <= original.shape[1] <= 48000:
        raise ValueError("One original FP32 model input required")
    valid = int(mask.sum())
    if (not valid or not np.array_equal(mask[0], np.arange(mask.shape[1]) < valid)
            or np.count_nonzero(original[~mask]) or report.get("valid_samples") != valid
            or report.get("normalized_input_sha256") != _tensor_sha(original)):
        raise ValueError("Case normalized input and valid prefix differ")
    expected_gxi = np.zeros_like(original)
    with np.errstate(over="ignore", invalid="ignore"):
        expected_gxi[mask] = np.multiply(original[mask], gradient[mask], dtype=np.float32)
    if (not np.isfinite(expected_gxi).all() or gxi.tobytes() != expected_gxi.tobytes()
            or any(plan.get(key) != _tensor_sha(value) for key, value in
                (("input_tensor_sha256", original), ("raw_gradient_sha256", gradient), ("mask_sha256", mask), ("gxi_sha256", gxi)))):
        raise ValueError("Case original gradient/product/input identities differ")
    attachment = _attachment(original_audio_attachment, report, valid)
    quality_passed, quality_status = _quality(case.get("local_quality", {}), case.get("gradient_report", {}))
    planned = _array(window.get("conditions"), "planned five inputs", np.float32, (5,) + original.shape)
    selected = plan.get("selected_windows", {})
    if set(selected) != {"target", "low", "random"}:
        raise ValueError("All three role windows required")
    role_windows = {}
    occupied = set()
    for role in ("target", "low", "random"):
        row = selected[role]
        start, end = row.get("start_sample"), row.get("end_sample_exclusive")
        if (type(start) is not int or type(end) is not int or end - start != 3200 or start < 0
                or end > valid or start % 3200 or start in occupied):
            raise ValueError("Equal full valid disjoint integer windows required")
        occupied.add(start)
        role_windows[role + "_zero"] = dict(row)
    peak = float(np.abs(original[mask].astype(np.float64)).max())
    scale = .95 / peak if peak > 0 else 1.
    bins = _bins(valid, size=BIN_SAMPLES)
    times = [((a + b - 1) / 2) / RATE for a, b in bins]
    reference_logits = reference_probabilities = labels = None
    exported = []
    for index, condition in enumerate(conditions):
        tensors = condition.get("tensors", {})
        audio = _array(tensors.get("audio"), "condition audio", np.float32, original.shape)
        this_mask = _array(tensors.get("audio_mask"), "condition audio mask", np.bool_, original.shape)
        this_labels = _array(tensors.get("labels"), "condition labels", np.int64, (1,))
        logits = _array(tensors.get("logits"), "four-class logits", np.float32, (1, 4))
        probabilities = _array(tensors.get("probabilities"), "four-class probabilities", np.float32, (1, 4))
        expected = original.copy()
        if index >= 2:
            row = role_windows[CONDITIONS[index]]
            expected[0, row["start_sample"]:row["end_sample_exclusive"]] = np.float32(0.)
        if (audio.tobytes() != planned[index].tobytes() or audio.tobytes() != expected.tobytes()
                or this_mask.tobytes() != mask.tobytes() or not 0 <= int(this_labels[0]) < 4):
            raise ValueError("Condition exact input/edit range/mask/label differs")
        probability_check = np.exp(logits[0].astype(np.float64) - float(logits.max()))
        probability_check /= probability_check.sum()
        if (np.any(probabilities < 0) or np.any(probabilities > 1)
                or not np.allclose(probabilities[0], probability_check, rtol=2e-6, atol=2e-7)):
            raise ValueError("Saved probabilities differ from four-class logits")
        if index == 0:
            reference_logits, reference_probabilities, labels = logits.copy(), probabilities.copy(), this_labels.copy()
        if this_labels.tobytes() != labels.tobytes():
            raise ValueError("Fixed saved sample label changed between conditions")
        if index == 1 and (logits.tobytes() != reference_logits.tobytes() or probabilities.tobytes() != reference_probabilities.tobytes()):
            raise ValueError("Identity endpoint outputs differ from original")
        values = audio[0, :valid]
        exported.append(dict(condition=CONDITIONS[index], logits=logits[0].tolist(), probabilities=probabilities[0].tolist(),
            logit_drop=float(reference_logits[0, TARGET]) - float(logits[0, TARGET]),
            probability_drop_pp=(float(reference_probabilities[0, TARGET]) - float(probabilities[0, TARGET])) * 100.,
            window=role_windows.get(CONDITIONS[index]), playback_scale=scale, **_playback(values, scale),
            waveform=[float(values[a:b].mean(dtype=np.float64)) for a, b in bins], times_s=times.copy(),
            index_ranges=[list(pair) for pair in bins], waveform_reduction="fixed_32_sample_bin_mean_in_model_input_units",
            model_input_tensor_sha256=_tensor_sha(audio), mask_sha256=_tensor_sha(this_mask), label_index=int(this_labels[0]),
            sequence=_sequence(tensors, valid / RATE), modules=_modules(condition),
            layer_scope="current_condition_actual_endpoint", edited_layers_recorded=index >= 2,
            attribution_scope="original_reference_only"))
    target, low, random = exported[2:]
    effects = dict(target_minus_random_logit_drop=target["logit_drop"] - random["logit_drop"],
        target_minus_low_logit_drop=target["logit_drop"] - low["logit_drop"],
        target_minus_random_probability_drop_pp=target["probability_drop_pp"] - random["probability_drop_pp"],
        target_minus_low_probability_drop_pp=target["probability_drop_pp"] - low["probability_drop_pp"])
    fixture = report.get("ui_contract_fixture_only") is True
    provenance = {key: report.get(key) is True and not fixture for key in
        ("actual_trained_parent_bound", "same_sample_original_audio_verified", "all_five_endpoints_captured")}
    parent = report.get("parent_binding", {})
    provenance["details"] = dict(parent_run_id=report.get("parent_run_id"), checkpoint_sha256=parent.get("checkpoint_sha256"),
        source_audio_sha256=report["source_audio_sha256"], normalized_input_sha256=report["normalized_input_sha256"],
        device=report.get("device"), precision=report.get("precision"),
        actual_parent_or_execution_source_authenticated_by_helper=False)
    result = dict(schema_version=1, work_package="ENDPOINT-CONTROL-PAYLOAD-001", case_id=case["case_id"],
        sample_id=report["sample_id"], partition=report["partition"], fold=report["fold"], classes=CLASSES.copy(),
        fixed_target_index=TARGET, fixed_target_class="neu", ui_contract_fixture_only=fixture,
        provenance=provenance, actual_parent_or_execution_source_authenticated_by_helper=False,
        strict_outer_case_reader_required=True, source_model=dict(label="已训练独立音频模型 · CPU FP32保存比较" if provenance["actual_trained_parent_bound"] else "界面合同测试 · 无真实模型资格"),
        profile=report.get("execution_backend_profile"), source_anchor=dict(endpoint_manifest_sha256=case["case_manifest_sha256"],
            normalized_reference_input_sha256=_tensor_sha(original), source_audio_sha256=report["source_audio_sha256"],
            window_plan_manifest_sha256=window.get("manifest_sha256")),
        audio=dict(sample_rate=RATE, valid_samples=valid, duration_s=valid / RATE, original_peak=peak, playback_scale=scale,
            peak_domain="valid_original_model_input_samples", encoding="mono_PCM16_WAV",
            playback_scaling="one_original_input_peak_scale_shared_by_all_five_conditions", per_condition_renormalization=False),
        original_audio=attachment, conditions=exported, role_windows=role_windows, effects=effects,
        sensitivity=dict(scope="original_reference_only", method="gradient_x_input", dtype="float32",
            local_numerical_check_passed=quality_passed, local_numerical_check_status=quality_status,
            local_numerical_check_summary="原始参考附近预定两方向、两个小步长的探索性局部检查；不认证完整梯度、时段排序或大窗置零。",
            local_numerical_scope="two_fixed_local_directions_and_two_assessment_step_sizes_only",
            exploratory_after_V1_scale_failure=True, prior_V1_failure_preserved=True, V1_policy_promoted=False,
            times_s=times.copy(), index_ranges=[list(pair) for pair in bins], bin_size_samples=BIN_SAMPLES,
            signed_bin_sums=[float(gxi[0, a:b].sum(dtype=np.float64)) for a, b in bins],
            signed_total=float(gxi[mask].sum(dtype=np.float64)), gxi_sha256=_tensor_sha(gxi),
            not_contribution_percent=True, absolute_value_normalization_performed=False,
            edited_attributions_available=False, ranking_eligible=False, explanation_faithfulness_verified=False),
        layer_scope="each_condition_own_actual_endpoint", explanation_faithfulness_verified=False,
        IG_or_power8_qualification=False, full_gradient_certificate=False, formal_method_proven=False,
        cohort_real_member_verified=False, AV_alignment_verified=False, eligible_as_paired_AV_parent=False,
        model_execution_performed_by_helper=False, media_files_read_by_helper=False,
        weights_reopened=False, fit_or_test_performed=False)
    if len(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")) > MAX_PAYLOAD_BYTES:
        raise ValueError("Endpoint control payload exceeds finite 4MiB bound")
    return result
