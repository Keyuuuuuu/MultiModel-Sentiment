"""One strictly read real phase-A case as a bounded reference-only replay.

No model, checkpoint or training code is executed by this exporter. The complete
phase-A reader must accept the external pin before any source audio is opened.
The saved gradient is deliberately absent from the payload: this phase-A export
does not bind later local numerical-quality or intervention results.
"""
import base64
import hashlib
import io
import json
from pathlib import Path
import wave

import numpy as np

from . import endpoint_cohort_real_case as _real
from . import endpoint_control_payload as _display
from .power8_replay_original_audio import verify_original_audio_crop

TEMPLATE = Path(__file__).with_name("endpoint_cohort_reference_viewer.html")
VISUALIZATION_DIRECTORY = Path("C:/Users/20111/.codex/visualizations/2026/11/02/01a19e9f-9fd0-77d2-9633-82a112b8a131")
MAX_FRAGMENT_BYTES = 999999
MARKER = "__ENDPOINT_COHORT_REFERENCE_PAYLOAD__"
PATHS = ["ordinary_reference", "differentiable_gradient"]
MODULES = ["backbone.feature_projection.projection", "backbone.encoder.layers.0", "classifier"]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _tensor_sha(value):
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def _checked(directory, inventory, name, reader):
    path = directory / name
    expected = inventory[name]
    if path.is_symlink() or path.stat().st_size != expected["bytes"] or _sha(path) != expected["sha256"]:
        raise ValueError("Verified phase-A display evidence changed")
    value = reader(path)
    if _sha(path) != expected["sha256"]:
        raise ValueError("Phase-A display evidence changed while reading")
    return value


def _round_preview(values):
    return [[float(f"{v:.7g}") for v in row] for row in values]


def _normalize_original_excerpt(attachment):
    raw = base64.b64decode(attachment["audio_data_uri"].split(",", 1)[1], validate=True)
    with wave.open(io.BytesIO(raw), "rb") as stream:
        pcm = stream.readframes(stream.getnframes())
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / np.float32(32768.)
    # Exact original EmotionDataset valid-only FP32 preprocessing. This is not
    # the separately scaled/quantized model-input listening representation.
    audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
    return audio[None, :]


def _path_payload(label, arrays, after, logits, probabilities, duration):
    if (arrays["logits"].dtype != np.float32 or arrays["logits"].shape != (1, 4)
            or arrays["logits"].tobytes() != logits.tobytes()
            or probabilities.dtype != np.float32 or probabilities.shape != (1, 4)
            or not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any()
            or abs(float(probabilities.sum(dtype=np.float64)) - 1.) > 1e-6):
        raise ValueError("Actual saved four-class logits/probabilities differ")
    expected = np.exp(logits.astype(np.float64) - logits.astype(np.float64).max(-1, keepdims=True))
    expected /= expected.sum(-1, keepdims=True)
    if np.max(np.abs(probabilities.astype(np.float64) - expected)) > 1e-6:
        raise ValueError("Saved full-clip probabilities differ from actual logits")
    sequence = _display._sequence(arrays, duration)
    sequence["values"] = _round_preview(sequence["values"])
    records = []
    if [m["name"] for m in after["modules"]] != MODULES:
        raise ValueError("Exactly three actual named module records required")
    for item in after["modules"]:
        record = dict(item)
        record.update(after["tensors"][item["array_key"]])
        records.append(record)
    modules = _display._modules(dict(module_records=records, tensors=arrays))
    for module in modules:
        module["rows"] = _round_preview(module["rows"])
    return dict(path=label, logits=logits[0].tolist(), probabilities=probabilities[0].tolist(),
        sequence=sequence, modules=modules, scope="this_actual_forward_only",
        layers_are_activations_not_class_attributions=True)


def build_endpoint_cohort_reference_view(case_directory, output, *, expected_manifest_sha256, original_audio_path):
    """Read one real case exactly once, then create a same-source replay fragment."""
    directory, output = Path(case_directory).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Real reference fragments are immutable")
    if not output.is_relative_to(VISUALIZATION_DIRECTORY.resolve()):
        raise ValueError("Visible fragment must stay in this chat's absolute visualization directory")
    verified = _real.verify_endpoint_cohort_phase_a(directory, expected_manifest_sha256=expected_manifest_sha256)
    if (verified.get("actual_trained_parent_bound") is not True
            or verified.get("numerical_quality_assessed") is not False
            or verified.get("controls_executed") is not False):
        raise ValueError("A fully accepted real phase-A-only case is required")
    request, report = verified["request"], verified["report"]
    reader_name = "analysis/interpretability/endpoint_cohort_real_case.py"
    if request["source_sha256"][reader_name] != _sha(_real.__file__):
        raise ValueError("Exporter reader source differs from the actual sealed phase-A reader")
    inventory = _real._json(directory / "manifest.json")["files"]
    parent = _checked(directory, inventory, "prepared_parent_input_binding.json", _real._json)
    frozen = parent["frozen_cohort_record"]
    context = dict(partition=report["partition"], fold=0, sample_ids=[report["sample_id"]],
        protocol_id="iemocap_full4_audio_only_3train_1val_1test_v1", input_modalities=["audio"],
        eligible_as_paired_AV_parent=False, prepared_metadata=parent["prepared_metadata"],
        source_audio_sha256=report["source_audio_sha256"], windows=parent["windows"])
    original = verify_original_audio_crop(context, original_audio_path=original_audio_path, valid_samples=report["valid_samples"])
    normalized_original = _normalize_original_excerpt(original)
    if (original["first_source_sample"] != frozen["first_source_sample"]
            or original["last_source_sample_exclusive"] != frozen["last_source_sample_exclusive"]
            or _tensor_sha(normalized_original) != report["normalized_input_sha256"]
            or normalized_original.tobytes() != verified["inputs"]["audio"].tobytes()):
        raise ValueError("Original PCM crop does not reproduce the exact normalized phase-A input")
    x = verified["inputs"]["audio"][0]
    peak = float(np.max(np.abs(x)))
    scale = 1. / max(1., peak)
    playback = _display._playback(x, scale)
    bins = _display._bins(x.size, maximum=640)
    duration = x.size / 16000
    paths = []
    for i, name in enumerate(PATHS):
        arrays = _checked(directory, inventory, f"actual_forward_{i:02d}.npz", _real._arrays)
        after = _checked(directory, inventory, f"actual_after_{i:02d}.json", _real._json)
        prefix = "reference" if i == 0 else "differentiable"
        paths.append(_path_payload(name, arrays, after, verified["arrays"][prefix + "_logits"],
            verified["arrays"][prefix + "_probabilities"], duration))
    payload = dict(schema_version=1, kind="real_endpoint_cohort_phase_a_reference_v1",
        actual_trained_parent_bound=True, sample_id=report["sample_id"], case_id=report["case_id"],
        partition=report["partition"], fold=0, classes=report["classes"],
        fixed_target_index=report["fixed_target_index"], fixed_target_class=report["fixed_target_class"],
        phase_a_manifest_sha256=expected_manifest_sha256, path_order=PATHS.copy(), paths=paths,
        audio=dict(sample_rate=16000, valid_samples=x.size, duration_s=duration,
            normalized_input_sha256=report["normalized_input_sha256"], original_peak=peak,
            model_input_playback_scale=scale, model_input_data_uri=playback["audio_data_uri"],
            model_input_playback_wav_sha256=playback["playback_wav_sha256"],
            waveform=[float(f"{x[a:b].mean(dtype=np.float64):.7g}") for a, b in bins],
            times_s=[(a + b) / (2 * 16000) for a, b in bins]),
        original_audio={k: original[k] for k in ["audio_data_uri", "source_audio_sha256", "excerpt_wav_sha256",
            "excerpt_pcm_sha256", "first_source_sample", "last_source_sample_exclusive", "source_start_s", "source_end_s", "duration_s"]},
        gradient_saved=True, local_quality_assessed=False, attribution_displayed=False,
        controls_executed=False, paired_AV=False, historical_BF16_reproduction_claim=False,
        display_reduction="actual contiguous block means; preview values rounded to 7 significant digits; raw hashes unchanged",
        provenance=dict(parent_run_id=request["binding"]["run_id"], checkpoint_sha256=request["binding"]["checkpoint_sha256"],
            original_manifest_sha256=request["binding"]["manifest_sha256"], original_split_sha256=request["binding"]["split_sha256"],
            frozen_cohort_record_sha256=report["frozen_cohort_record_sha256"],
            execution_backend_profile=report["execution_backend_profile"], actual_model_forwards=2, actual_input_backward_calls=1,
            gradient_manifest_sha256=report["gradient_manifest_sha256"]))
    template = TEMPLATE.read_text("utf-8")
    if template.count(MARKER) != 1:
        raise ValueError("Exactly one reference template payload marker required")
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    fragment = template.replace(MARKER, encoded)
    if len(fragment.encode("utf-8")) >= 1000000:
        raise ValueError("Real reference fragment must remain below 1 MB")
    if _sha(directory / "manifest.json") != expected_manifest_sha256:
        raise ValueError("Source phase-A manifest changed during display export")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(fragment)
    return dict(output=str(output), bytes=output.stat().st_size, fragment_sha256=_sha(output),
        phase_a_manifest_sha256=expected_manifest_sha256, payload=payload,
        complete_real_case_reader_calls=1, model_calls=0, numerical_quality_assessed=False, controls_executed=False)
