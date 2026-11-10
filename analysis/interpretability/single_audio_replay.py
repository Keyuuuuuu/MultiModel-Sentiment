"""Self-contained IEMOCAP four-class A000 audio-only saved-trace replay.

No visual trace, paired-media assumption, fusion, inference or network is used.
The A000 contract remains ineligible as a paired audiovisual parent.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .replay_bundle import _input, _matrix_preview, _sequence
from .trace_recorder import IEMOCAP_AUDIO_ONLY_CONTRACT, canonical, sha, verify_replay


MAX_PAYLOAD_BYTES = 900 * 1024


def _references(directory):
    return {name: sha(Path(directory) / name)
            for name in ("trace.json", "receipt.json", "tensors.npz")}


def _metadata_scope(trace, sample_id, *, allow_registered=False):
    context = trace.get("context", {})
    if (trace.get("schema_version") != 2 or trace.get("branch") != "audio"
            or trace.get("classes") != ["ang", "hap", "neu", "sad"]
            or trace.get("class_contract") != IEMOCAP_AUDIO_ONLY_CONTRACT
            or context.get("dataset") != "iemocap"
            or context.get("protocol_id") != IEMOCAP_AUDIO_ONLY_CONTRACT["protocol_id"]
            or context.get("input_modalities") != ["audio"]
            or context.get("eligible_as_paired_AV_parent") is not False
            or context.get("partition") not in {"train", "val"}
            or context.get("sample_ids") != [sample_id]):
        raise ValueError("One schema-2 IEMOCAP four-class standalone train/val audio trace required before tensor reads")
    windows = context.get("windows", [])
    if (len(windows) != 1 or windows[0].get("mode") != "full_clip"
            or any(type(windows[0].get(k)) not in (int, float)
                   or not math.isfinite(windows[0][k]) for k in ("start_s", "end_s"))
            or not 0 <= windows[0]["start_s"] < windows[0]["end_s"]):
        raise ValueError("One finite full prepared audio window required")
    direct = {"synthetic_fixture", "provided_model_unverified"}
    registered = {"verified_registered_parent", "verified_synthetic_registered_parent"}
    if context.get("origin") not in direct | (registered if allow_registered else set()):
        raise ValueError("Registered A000 origins require explicit adapter binding_directory")


def _binding_files(directory):
    return {name: sha(Path(directory) / name)
            for name in ("manifest.json", "report.json", "execution_claim.json")}


def build_audio_payload(trace_directory, sample_id, *, binding_directory=None,
                        controls_directory=None, quality_directory=None, attribution_directories=None):
    """Export one saved standalone audio trace, with exact output/source checks."""
    analysis_requested = any(value is not None for value in
                             (controls_directory, quality_directory, attribution_directories))
    if analysis_requested and binding_directory is None:
        raise ValueError("Saved analysis requires an explicit registered binding_directory before trace reads")
    directory = Path(trace_directory)
    metadata = json.loads((directory / "trace.json").read_text("utf-8"))
    _metadata_scope(metadata, sample_id, allow_registered=binding_directory is not None)
    registered = metadata["context"]["origin"] in {"verified_registered_parent", "verified_synthetic_registered_parent"}
    if binding_directory is not None and not registered:
        raise ValueError("Adapter binding_directory is only valid for a registered A000 trace")
    references = _references(directory)
    binding_files = None
    adapter_report = None
    if registered:
        # Import only the strict dedicated verifier; it reads sealed evidence
        # and never reloads a model, source WAV, prepared file or checkpoint.
        from .capture_iemocap_audio import verify_iemocap_audio
        binding_files = _binding_files(binding_directory)
        replay = verify_iemocap_audio(binding_directory)
        adapter_report = replay["adapter_report"]
        bound_trace = replay["trace"]
        _metadata_scope(bound_trace, sample_id, allow_registered=True)
        if (adapter_report.get("trace_files_sha256") != references
                or adapter_report.get("sample_id") != sample_id
                or adapter_report.get("classes") != metadata["classes"]
                or adapter_report.get("origin") != metadata["context"]["origin"]
                or adapter_report.get("parent_binding") != metadata["context"].get("parent_binding")
                or bound_trace.get("parent_identity_verified") is not True
                or metadata.get("parent_identity_verified") is not True
                or bound_trace != metadata
                or replay.get("verification_scope") != "sealed_execution_evidence_not_current_parent_reload"):
            raise ValueError("Registered adapter binding differs from requested audio trace/source")
    else:
        replay = verify_replay(directory)
    if _references(directory) != references:
        raise ValueError("Audio reference changed during saved-tensor verification")
    trace, tensors = replay["trace"], replay["tensors"]
    _metadata_scope(trace, sample_id, allow_registered=registered)
    context = trace["context"]
    audio_input = _input("audio", trace, tensors)["audio"]
    sequence = _sequence(tensors)
    window = context["windows"][0]
    duration = window["end_s"] - window["start_s"]
    if (abs(duration - audio_input["duration_s"]) > 1e-6
            or any(not 0 <= t <= duration for t in sequence["times_s"])):
        raise ValueError("Saved audio duration or valid sequence anchors differ from its input window")
    modules = []
    for record in trace["records"]:
        if not record["name"].startswith("module/"):
            continue
        preview = _matrix_preview(tensors[record["name"]].float().numpy())
        modules.append(dict(name=record["name"][7:], type=record["module_type"],
            shape=record["shape"], rows=preview["rows"], reduction=preview["reduction"],
            time_axis=None, axis_label="展平原索引 × 特征通道；没有模块时间映射", sha256=record["sha256"]))
    synthetic = context["origin"] in {"synthetic_fixture", "verified_synthetic_registered_parent"}
    actual_parent = bool(adapter_report is not None and adapter_report["actual_real_trained_parent"])
    if registered:
        origin_label = "合成PCM · 登记 tiny 四类父" if synthetic else "登记 A000 训练父 · 四类独立音频"
    else:
        origin_label = "合成输入 · 随机 tiny 四类权重" if synthetic else "保存音频轨迹 · 父身份未核验"
    binding_evidence = None if adapter_report is None else dict(
        verification_scope="sealed_execution_evidence_not_current_parent_reload",
        source_files=binding_files, trace_files_sha256=adapter_report["trace_files_sha256"],
        parent={key: adapter_report["parent_binding"][key] for key in
                ("experiment_id", "run_id", "fold", "seed", "checkpoint_sha256", "config_sha256", "validation_job_sha256")},
        source_audio_sha256=adapter_report["identities"]["source_audio_sha256"],
        prepared_sha256=adapter_report["identities"]["prepared_sha256"],
        external_parent_or_media_reopened=False)
    analysis = None
    if analysis_requested:
        from .iemocap_analysis_view import build_analysis_comparison
        analysis = build_analysis_comparison(binding_directory,
            controls_directory=controls_directory, quality_directory=quality_directory,
            attribution_directories=attribution_directories)
        if (analysis.get("schema_version") != 1 or analysis.get("dataset") != "iemocap"
                or analysis.get("protocol_id") != context["protocol_id"]
                or analysis.get("sample_id") != sample_id or analysis.get("partition") != context["partition"]
                or analysis.get("fold") != context["fold"]
                or analysis.get("classes") != trace["classes"] or analysis.get("origin") != context["origin"]
                or analysis.get("synthetic") is not synthetic
                or analysis.get("real_trained_parent") is not actual_parent
                or analysis.get("eligible_as_paired_AV_parent") is not False
                or analysis.get("validated_attribution_map_displayed") is not False
                or analysis.get("feature_ranking_displayed") is not False
                or analysis["reference"]["reference_trace_files_sha256"] != references
                or analysis["reference"]["logits"] != tensors["output/logits"][0].float().tolist()
                or analysis["reference"]["probabilities"] != tensors["output/probabilities"][0].float().tolist()):
            raise ValueError("Saved analysis does not match the displayed registered audio reference")
        for component in (analysis["controls"], analysis["quality"]):
            if component is not None and (component["fixed_target_class"] not in trace["classes"]
                    or component["fixed_target_index"] != trace["classes"].index(component["fixed_target_class"])):
                raise ValueError("Saved analysis fixed target differs from four-class ordering")
        if analysis["controls"] is not None and analysis["controls"].get("manual_windows") is not True:
            raise ValueError("This viewer accepts explicitly manual matched-window controls only")
    result = dict(schema_version=1, trace_schema_version=2, work_package="IEMOCAP-SINGLE-AUDIO-REPLAY-001",
        dataset="iemocap", experiment_family="IEMO4-A000", protocol_id=context["protocol_id"],
        class_contract=trace["class_contract"], classes=trace["classes"], branch="audio",
        input_modalities=["audio"], eligible_as_paired_AV_parent=False,
        sample_id=sample_id, partition=context["partition"], trace_id=trace["trace_id"],
        origin=context["origin"], origin_label=origin_label,
        synthetic_only=synthetic, actual_trained_parent_bound=actual_parent,
        parent_identity_verified=registered, binding_evidence=binding_evidence,
        window={k: window[k] for k in ("start_s", "end_s")}, precision=trace["precision"], device=trace["device"],
        label_index=int(tensors["input/labels"][0]),
        probabilities=tensors["output/probabilities"][0].float().tolist(),
        logits=tensors["output/logits"][0].float().tolist(),
        sequence=sequence, modules=modules, input=audio_input,
        reference_files=references, recording_source_sha256=trace["source_sha256"],
        record_sha256={record["name"]: record["sha256"] for record in trace["records"]},
        output_scope="one_full_prepared_audio_clip_prediction", future_context="full_prepared_clip_available",
        causal_streaming=False, original_recording_bound=registered, original_audio_playback_provided=False,
        attribution_computed=False,
        analysis=analysis, validated_attribution_map_displayed=False, feature_ranking_displayed=False,
        explanation_faithfulness_verified=False, fit_or_test_performed=False)
    if len(canonical(result)) > MAX_PAYLOAD_BYTES:
        raise ValueError("Single audio payload exceeds 900 KiB")
    if _references(directory) != references:
        raise ValueError("Audio reference changed during payload export")
    if registered and _binding_files(binding_directory) != binding_files:
        raise ValueError("Registered adapter evidence changed during audio payload export")
    return result


def build_audio_viewer(trace_directory, sample_id, output, *, binding_directory=None,
                       controls_directory=None, quality_directory=None, attribution_directories=None):
    """Build an immutable, offline fragment without inventing unavailable media."""
    output = Path(output)
    if output.exists():
        raise FileExistsError("Standalone audio views are immutable; choose a new output")
    payload = build_audio_payload(trace_directory, sample_id, binding_directory=binding_directory,
        controls_directory=controls_directory, quality_directory=quality_directory,
        attribution_directories=attribution_directories)
    template = Path(__file__).with_name("single_audio_viewer.html").read_text("utf-8")
    marker = "__SINGLE_AUDIO_PAYLOAD__"
    if template.count(marker) != 1:
        raise ValueError("Exactly one standalone audio payload marker required")
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    content = template.replace(marker, encoded).encode("utf-8")
    if len(content) >= 1_000_000:
        raise ValueError("Standalone inline audio viewer must remain below one million bytes")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(content)
    if output.read_bytes() != content:
        raise ValueError("Standalone audio viewer byte readback differs")
    return dict(output=str(output.resolve()), bytes=len(content), sample_id=sample_id,
        origin=payload["origin"], input_modalities=["audio"], eligible_as_paired_AV_parent=False,
        actual_trained_parent_bound=payload["actual_trained_parent_bound"],
        original_recording_bound=payload["original_recording_bound"],
        analysis_included=payload["analysis"] is not None,
        controls_included=payload["analysis"] is not None and payload["analysis"]["controls"] is not None,
        quality_included=payload["analysis"] is not None and payload["analysis"]["quality"] is not None,
        explanation_faithfulness_verified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--binding-directory")
    parser.add_argument("--controls-directory")
    parser.add_argument("--quality-directory")
    parser.add_argument("--attribution-directory", action="append", dest="attribution_directories")
    args = parser.parse_args()
    print(json.dumps(build_audio_viewer(args.trace, args.sample_id, args.output,
        binding_directory=args.binding_directory, controls_directory=args.controls_directory,
        quality_directory=args.quality_directory, attribution_directories=args.attribution_directories), ensure_ascii=False))
