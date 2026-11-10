"""Private-path-free replay of an already witnessed power8 case.

No model, checkpoint or prepared-media file is opened. An explicitly requested
same-case original WAV may be read after complete real-case verification. Layer
observations belong only to the original reference; edited inputs have saved
outputs and input audio, without invented edited layer responses/attributions.
"""
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import wave

import numpy as np

from . import power8_execution_binding as binding
from . import single_audio_replay as audio_replay
from .trace_recorder import IEMOCAP_AUDIO_ONLY_CONTRACT, _decode, canonical, sha


WORK_PACKAGE = "IEMOCAP-POWER8-REPLAY-001"
WAVEFORM_BIN_SAMPLES = 32
ATTRIBUTION_BIN_SAMPLES = 64
MAX_PAYLOAD_BYTES = 2 * 1024 * 1024
KNOWN_ANALYTIC_MODEL_SHA256 = "e6b41a7d8b2319ba9608ef6176d00783fa22f88821db8135c069fa2a9de32eb2"
KNOWN_REAL_A000_MODEL_SHA256 = "f8a30473570a67039c47f4a70978d2ba93106f02e135e8f38935d942d8cd0952"
CONDITIONS = ["original", "identity_clone", "target", "low", "random"]
SOURCE_NAMES = ("binding", "producer", "model", "execution_plan", "reference_adapter", "outer_adapter", "controls",
    "quality", "planner", "raw", "input_attribution", "diagnostic", "trace_recorder", "window_controls", "attribution_binding", "datasets", "models")
REAL_SOURCE_NAMES = ("real_controls_adapter", "cpu_admission", "cpu_admission_verifier", "cpu_policy")


def _read(path):
    return json.loads(Path(path).read_text("utf-8"))


def _preflight(directory, *, manifest=None, splits=None):
    """Use existing JSON-only readers before any NPZ or full verifier call."""
    claim = _read(directory / "case_claim.json")
    if (claim.get("schema_version") != 1 or claim.get("work_package") != binding.WORK_PACKAGE
            or claim.get("partition") not in {"train", "val"} or claim.get("fold") != 0
            or claim.get("classes") != IEMOCAP_AUDIO_ONLY_CONTRACT["classes"]
            or claim.get("mode") not in {"synthetic_engineering", "real_pilot"}):
        raise ValueError("Replay accepts only a schema1 explicit engineering/real fold0 train/val bound case")
    if claim["mode"] == "real_pilot" and (manifest is None or splits is None):
        raise ValueError("Real saved-case replay requires explicit original manifest and split JSON before tensor reads")
    binding._case_preflight(directory, claim)
    binding._control_context(directory, claim)
    trace = _read(directory / "reference/trace/trace.json")
    audio_replay._metadata_scope(trace, claim["sample_id"], allow_registered=True)
    return claim


def _original_protocols(claim, manifest, splits):
    """Check explicit original JSON/JSONL addresses; never infer private paths."""
    if claim["mode"] != "real_pilot":
        return {}
    expected = dict(original_manifest_sha256=binding.reference_reader.REAL_MANIFEST_SHA256,
                    original_split_sha256=binding.reference_reader.REAL_SPLIT_SHA256)
    if (manifest is None or splits is None or sha(manifest) != expected["original_manifest_sha256"]
            or sha(splits) != expected["original_split_sha256"]
            or claim["parent_binding"].get("manifest_sha256") != expected["original_manifest_sha256"]
            or claim["parent_binding"].get("split_sha256") != expected["original_split_sha256"]):
        raise ValueError("Real replay requires the explicitly selected original Full5531 protocol JSON bytes")
    return expected


def _verified_mode(claim, verified, protocols):
    """Derive display flags only from the complete reader's same-case verdict.

    This is an output contract check, not a substitute for the complete reader.
    Tests may exercise it with TEST CONTRACT ONLY dictionaries; those are never
    emitted as real case payloads or research figures.
    """
    report = verified["binding_report"]
    real = claim["mode"] == "real_pilot"
    if (report.get("mode") != claim["mode"] or report.get("case_id") != claim["case_id"]
            or report.get("observed_generation_forward_count") != 454
            or report.get("observed_control_forward_count") != 5
            or report.get("observed_controls_executed") is not True
            or report.get("generation_case_claim_before_observed_attribution_calls") is not True
            or report.get("role_plan_sealed_before_observed_controls_calls") is not True
            or report.get("real_pilot_execution_admitted") is not False
            or report.get("paid_resource_authorization") is not False
            or report.get("explanation_faithfulness_verified") is not False
            or report.get("cohort_real_member_verified") is not real):
        raise ValueError("Complete binding verdict cannot promote or relabel replay scope")
    if not real:
        if report.get("status") != "observed_synthetic_engineering_case_complete" or report.get("synthetic_engineering_execution_complete") is not True:
            raise ValueError("Engineering replay requires the complete saved engineering verdict")
        return dict(synthetic_only=True, actual_trained_parent_bound=False, real_cohort_member_verified=False), None
    outer = verified["controls_result"].get("adapter_report", {})
    if (report.get("status") != "observed_real_parent_case_complete"
            or report.get("synthetic_engineering_execution_complete") is not False
            or report.get("real_parent_case_execution_complete") is not True
            or report.get("historical_cpu_execution_probes_consistent") is not True
            or claim.get("cohort_real_member_verified") is not True
            or claim.get("parent_binding", {}).get("synthetic") is not False
            or outer.get("synthetic") is not False or outer.get("actual_trained_parent_bound") is not True
            or outer.get("parent_identity_verified") is not True
            or outer.get("parent_binding") != claim["parent_binding"]
            or outer.get("reference_files_sha256") != claim["reference_files_sha256"]
            or outer.get("execution_source_sha256", {}).get("wrapper") != claim["source_files"].get("real_controls_adapter", {}).get("sha256")
            or outer.get("cpu_admission_sha256") != claim.get("cpu_admission_sha256")
            or report.get("cpu_admission_sha256") != claim.get("cpu_admission_sha256")
            or set(protocols) != {"original_manifest_sha256", "original_split_sha256"}):
        raise ValueError("Real replay requires its verified registered parent, cohort, reference, source and CPU adapter")
    summary = dict(binding_report_status=report["status"], registered_controls_parent_verified=True,
        cpu_admission_sha256=claim["cpu_admission_sha256"],
        cohort_manifest_sha256=claim["cohort_binding"]["manifest_sha256"],
        parent_binding_sha256=hashlib.sha256(canonical(claim["parent_binding"])).hexdigest(),
        checkpoint_sha256=claim["parent_binding"]["checkpoint_sha256"],
        reference_precision="fp32", reference_device="cpu", **protocols)
    if any(not binding.planner._hex(summary[key]) for key in ("cpu_admission_sha256", "cohort_manifest_sha256",
            "parent_binding_sha256", "checkpoint_sha256", "original_manifest_sha256", "original_split_sha256")):
        raise ValueError("Complete real replay identities must retain exact content addresses")
    return dict(synthetic_only=False, actual_trained_parent_bound=True, real_cohort_member_verified=True), summary


def _bins(length, width):
    return [(a, min(a + width, length)) for a in range(0, length, width)]


def _playback(values, scale, sample_rate):
    # One original-derived scale is reused for every condition. Zero edits stay
    # zero; this encoding is model-input audition, never original-WAV playback.
    pcm = np.rint(np.clip(values.astype(np.float64) * scale, -1., 1.) * 32767).astype("<i2")
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    encoded = stream.getvalue()
    return "data:audio/wav;base64," + base64.b64encode(encoded).decode("ascii"), hashlib.sha256(encoded).hexdigest()


def _source_model(claim, raw_claim):
    source = claim["source_files"]["model"]["sha256"]
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", raw_claim["model_type"]) is None:
        raise ValueError("Safe saved model type identifier required")
    if claim["mode"] == "real_pilot":
        if (source != KNOWN_REAL_A000_MODEL_SHA256 or raw_claim["model_type"] != "AudioBranch"
                or claim["source_files"].get("models", {}).get("sha256") != source
                or raw_claim.get("model_implementation_sha256") != source):
            raise ValueError("Real replay requires the explicitly known saved A000 model source and type")
        return dict(label="已训练独立音频模型（CPU FP32回放）", model_type=raw_claim["model_type"],
            origin="verified_trained_audio_parent", encoder_kind="source_bound_audio_model", is_wavlm=None,
            model_source_sha256=source)
    result = dict(label="合成工程模型（非真实已训练SER）", model_type=raw_claim["model_type"],
                  encoder_kind="unclassified_saved_module", is_wavlm=None, model_source_sha256=source)
    if source == KNOWN_ANALYTIC_MODEL_SHA256:
        if raw_claim["model_type"] != "SyntheticTimeWeightedAudio":
            raise ValueError("Known analytic source and saved model type differ")
        result.update(label="时间加权小解析模型（非真实已训练SER）", encoder_kind="identity_placeholder", is_wavlm=False)
    return result


def _sequence_scope(sequence, model_source_sha256, model_type):
    """Correct known pointwise sequence semantics without inferring unknowns."""
    result = dict(sequence)
    if model_source_sha256 == KNOWN_ANALYTIC_MODEL_SHA256:
        if model_type != "SyntheticTimeWeightedAudio":
            raise ValueError("Known analytic source and saved model type differ")
        result.update(contextual_tokens=False, sequence_semantics="pointwise_projection_identity",
            pooling_scope="full_clip_time_weighted_pooling_after_this_sequence",
            contextuality_label_source="known_bound_model_source_sha256")
    elif model_source_sha256 == KNOWN_REAL_A000_MODEL_SHA256:
        if model_type != "AudioBranch":
            raise ValueError("Known real source and saved model type differ")
        result.update(contextual_tokens=None, sequence_semantics="saved_output_sequence_with_verified_time_anchors",
            contextuality_label_source="not_inferred_from_module_names_or_replay_time")
    return result


def build_power8_replay_payload(binding_directory, *, expected_manifest_sha256, manifest=None, splits=None,
                               original_audio_path=None):
    """Verify the complete case exactly once and export safe saved replay data.

    The expected digest must come from the caller's independently selected
    case. Consumed files are checked against that manifest before/after export.
    The result contains no directory names or source paths. Optional original
    recording PCM is a verified same-case excerpt, never edited condition audio.
    """
    directory = Path(binding_directory)
    claim = _preflight(directory, manifest=manifest, splits=splits)
    if original_audio_path is not None and claim["mode"] != "real_pilot":
        raise ValueError("Original recording attachment requires a complete real case; synthetic media splicing refused")
    if (not binding.planner._hex(expected_manifest_sha256)
            or sha(directory / "manifest.json") != expected_manifest_sha256):
        raise ValueError("Externally selected binding manifest differs before tensor verification")
    case_manifest = _read(directory / "manifest.json")
    protocols = _original_protocols(claim, manifest, splits)
    real = claim["mode"] == "real_pilot"
    verified = binding.verify_power8_execution_binding(directory, **(dict(manifest=manifest, splits=splits) if real else {}))
    if verified["manifest_sha256"] != expected_manifest_sha256:
        raise ValueError("Complete binding verification returned a different selected case")
    files = case_manifest["files"]
    raw_controls_prefix = "controls/controls" if real else "controls"
    consumed = ["case_claim.json", "binding_report.json", "role_plan.json", "role_claim.json", "controls/manifest.json",
        "controls/report.json", raw_controls_prefix + "/inputs.npz", raw_controls_prefix + "/condition_inputs.npz", "quality/manifest.json", "quality/report.json",
        "reference/trace/trace.json", "reference/trace/receipt.json", "reference/trace/tensors.npz",
        "attribution_128/attribution/execution_claim.json", "attribution_128/attribution/manifest.json",
        "attribution_128/attribution/attribution.npz"]
    if real:
        consumed += ["controls/execution_claim.json", "controls/controls/manifest.json", "controls/controls/report.json"]

    def unchanged(*, protocols_too=False):
        if sha(directory / "manifest.json") != expected_manifest_sha256:
            raise ValueError("Selected binding manifest changed during replay export")
        for name in consumed:
            if sha(directory / name) != files[name]["sha256"]:
                raise ValueError("Consumed saved replay evidence changed")
        if real and protocols_too and _original_protocols(claim, manifest, splits) != protocols:
            raise ValueError("Explicit original protocol bytes changed during replay export")

    unchanged()
    # Consume the post-validation pinned claim, not the preliminary JSON object.
    claim = _read(directory / "case_claim.json")
    if (verified["binding_report"]["case_id"] != claim["case_id"]
            or verified["binding_report"]["case_claim_sha256"] != files["case_claim.json"]["sha256"]):
        raise ValueError("Verified case report and pinned replay claim differ")
    flags, real_summary = _verified_mode(claim, verified, protocols)
    raw_claim = _read(directory / "attribution_128/attribution/execution_claim.json")
    source_model = _source_model(claim, raw_claim)
    trace = _read(directory / "reference/trace/trace.json")
    audio_replay._metadata_scope(trace, claim["sample_id"], allow_registered=True)
    binding.controls_reader._bounded_conditions(directory / "reference/trace/tensors.npz")
    with np.load(directory / "reference/trace/tensors.npz", allow_pickle=False) as archive:
        tensors = {record["name"]: _decode(record, archive[record["key"]].tobytes()) for record in trace["records"]}
    # Reuse the saved-trace reductions. These are observed activations, with no
    # invented temporal correspondence for arbitrary flattened module tensors.
    sequence = audio_replay._sequence(tensors)
    modules = []
    for record in trace["records"]:
        if not record["name"].startswith("module/"):
            continue
        if (re.fullmatch(r"[A-Za-z0-9_.]+", record["name"][7:]) is None
                or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", record["module_type"]) is None):
            raise ValueError("Safe saved module names/types required for replay")
        preview = audio_replay._matrix_preview(tensors[record["name"]].float().numpy())
        modules.append(dict(name=record["name"][7:], type=record["module_type"], shape=record["shape"],
            rows=preview["rows"], reduction=preview["reduction"], time_axis=None,
            axis_label="展平原索引 × 特征通道；没有模块时间映射", sha256=record["sha256"], layer_scope="original_reference_only"))
    sequence = _sequence_scope(sequence, claim["source_files"]["model"]["sha256"], raw_claim["model_type"])
    q = _read(directory / "quality/report.json")
    role = _read(directory / "role_plan.json")
    control = verified["controls_result"]
    saved = control["tensors"]["condition_inputs.npz"]
    input_mask = control["tensors"]["inputs.npz"]["audio_mask"][0].numpy()
    original = saved["original__audio"][0].numpy()[input_mask]
    valid, rate = len(original), int(trace["timing"]["sample_rate"])
    peak = float(np.max(np.abs(original.astype(np.float64))))
    scale = .95 / peak if peak > 0 else 1.
    bins = _bins(valid, WAVEFORM_BIN_SAMPLES)
    times = [((a + b - 1) / 2) / rate for a, b in bins]
    windows = {name: {key: window[key] for key in ("block_index", "start_sample", "end_sample_exclusive",
        "valid_sample_count", "start_s", "end_s", "signed_score")} for name, window in role["selected_windows"].items()}
    observations = control["report"]["observations"]
    target, conditions = claim["target_index"], []
    for index, name in enumerate(CONDITIONS):
        observed = observations[index]
        values = saved[name + "__audio"][0].numpy()[input_mask]
        uri, wav_sha = _playback(values, scale, rate)
        conditions.append(dict(condition=name, logits=observed["logits"], probabilities=observed["probabilities"],
            logit_drop=float(observations[0]["logits"][target]) - float(observed["logits"][target]),
            probability_drop_pp=(float(observations[0]["probabilities"][target]) - float(observed["probabilities"][target])) * 100,
            window=windows.get(name), audio_data_uri=uri, playback_wav_sha256=wav_sha, playback_scale=scale,
            waveform=[float(np.mean(values[a:b], dtype=np.float64)) for a, b in bins], times_s=times,
            index_ranges=[list(pair) for pair in bins], waveform_reduction="fixed_32_sample_bin_mean_in_model_input_units",
            model_input_tensor_sha256=observed["input_tensor_identity"]["audio"]["sha256"],
            layers_available=name == "original", edited_layers_recorded=False, edited_attribution_recorded=False))
    binding.outer_reader.power8.diagnostic._bounded_npz(directory / "attribution_128/attribution/attribution.npz")
    with np.load(directory / "attribution_128/attribution/attribution.npz", allow_pickle=False) as archive:
        attribution = archive["attribution"][0].copy()
    if attribution.dtype != np.float64 or not np.isfinite(attribution).all():
        raise ValueError("Original native FP64 signed attribution required")
    attribution = attribution[input_mask]
    attr_bins = _bins(valid, ATTRIBUTION_BIN_SAMPLES)
    attr = dict(scope="original_input_only", steps=128, dtype="float64", method="signed_contiguous_bin_sum",
        bin_size_samples=ATTRIBUTION_BIN_SAMPLES, index_ranges=[list(pair) for pair in attr_bins],
        times_s=[((a + b - 1) / 2) / rate for a, b in attr_bins],
        signed_bin_sums=[float(np.sum(attribution[a:b], dtype=np.float64)) for a, b in attr_bins],
        signed_total=float(np.sum(attribution, dtype=np.float64)), not_contribution_percent=True,
        absolute_value_normalization_performed=False, edited_attributions_available=False,
        display_semantics="原始参考输入的有符号IG分量求和；不是贡献百分比或瞬时概率")
    quality_keys = ("status", "numerically_supported_under_policy", "ranking_eligible", "ranking_status", "near_zero_score_delta",
        "run_metrics", "final_pair_steps", "final_pair_normalized_l1_change", "final_pair_stability_pass",
        "last_two_completeness_pass", "all_endpoint_and_baseline_logits_exact", "final_relative_completeness_error")
    result = dict(schema_version=1, work_package=WORK_PACKAGE, case_id=claim["case_id"], sample_id=claim["sample_id"],
        partition=claim["partition"], fold=claim["fold"], classes=claim["classes"], fixed_target_class=claim["target_class"],
        fixed_target_index=target, mode=claim["mode"], dataset="iemocap", protocol_id=IEMOCAP_AUDIO_ONLY_CONTRACT["protocol_id"],
        input_modalities=["audio"], eligible_as_paired_AV_parent=False, **flags,
        real_pilot_execution_admitted=False, formal_method_proven=False,
        explanation_faithfulness_verified=False, human_emotion_causality_verified=False,
        layer_scope="original_reference_only", source_model=source_model,
        reference=dict(trace_id=trace["trace_id"], window={k: trace["context"]["windows"][0][k] for k in ("start_s", "end_s")},
            logits=tensors["output/logits"][0].tolist(), probabilities=tensors["output/probabilities"][0].tolist(),
            sequence=sequence, modules=modules, layer_scope="original_reference_only"),
        audio=dict(sample_rate=rate, valid_samples=valid, duration_s=valid / rate, original_peak=peak, playback_scale=scale,
            encoding="mono_PCM16_WAV", display_label="模型输入回放，不是原声", original_recording_playback_provided=False,
            playback_scaling="one_original_input_peak_scale_shared_by_all_conditions", per_condition_renormalization=False),
        conditions=conditions, role_windows=windows, effects=control["report"]["effects"], attribution=attr,
        quality={k: q[k] for k in quality_keys},
        source_anchor=dict(binding_manifest_sha256=expected_manifest_sha256,
            case_claim_sha256=files["case_claim.json"]["sha256"], role_plan_sha256=files["role_plan.json"]["sha256"],
            role_claim_sha256=files["role_claim.json"]["sha256"], controls_manifest_sha256=files["controls/manifest.json"]["sha256"],
            quality_manifest_sha256=files["quality/manifest.json"]["sha256"],
            attribution_128_manifest_sha256=files["attribution_128/attribution/manifest.json"]["sha256"],
            reference_trace_files_sha256={name: files["reference/trace/" + name]["sha256"] for name in ("trace.json", "receipt.json", "tensors.npz")},
            source_files_sha256={name: claim["source_files"][name]["sha256"] for name in SOURCE_NAMES + (REAL_SOURCE_NAMES if real else ())},
            model_fingerprints={key: raw_claim[key] for key in binding.MODEL_KEYS},
            normalized_reference_input_sha256=claim["input_tensor_identity"]["audio"]["sha256"]),
        model_execution_performed=False, original_media_or_weights_reopened=False, fit_or_test_performed=False,
        observed_saved_control_forward_count=verified["binding_report"]["observed_control_forward_count"],
        original_reference_layer_observations_only=True, edited_layer_responses_available=False,
        verification_scope=verified["verification_scope"], independent_timestamp_attestation=False)
    if real_summary is not None:
        result["source_anchor"]["real_mode_verification"] = real_summary
    result["original_audio"] = None
    result["media_status"] = dict(original_audio="not_provided", video="not_provided",
        AV_alignment_verified=False, target_speaker_ROI_verified=False)
    if original_audio_path is not None:
        from .power8_replay_original_audio import build_original_audio_attachment
        attached = build_original_audio_attachment(result, reference_trace=trace,
            saved_audio_mask=input_mask, original_audio_path=original_audio_path,
            expected_binding_manifest_sha256=expected_manifest_sha256)
        result["original_audio"] = attached
        result["audio"]["original_recording_playback_provided"] = True
        result["media_status"]["original_audio"] = attached["status"]
        result["source_anchor"]["original_audio"] = {key: attached[key] for key in
            ("source_audio_sha256", "excerpt_wav_sha256", "excerpt_pcm_sha256",
             "first_source_sample", "last_source_sample_exclusive")}
        result["original_media_reopened"] = True
        result["original_media_or_weights_reopened"] = True
    else:
        result["original_media_reopened"] = False
    result["weights_reopened"] = False
    if len(canonical(result)) > MAX_PAYLOAD_BYTES:
        raise ValueError("Power8 replay payload exceeds finite 2MiB bound")
    unchanged(protocols_too=True)
    return result
