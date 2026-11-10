"""Bounded, exact forward traces for the current WavLM A0 / CLIP V1 branches.

This records observations, not attributions. Replay verifies saved bytes and
output consistency; it does not rerun a model or establish explanation fidelity.
No power, network, training, test evaluation, or deletion entry points exist.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

CLASSES = ["ang", "dis", "fea", "hap", "neu", "sad"]
IEMOCAP_CLASSES = ["ang", "hap", "neu", "sad"]
IEMOCAP_AUDIO_ONLY_CONTRACT = dict(
    schema_version=1, dataset="iemocap", classes=IEMOCAP_CLASSES,
    protocol_id="iemocap_full4_audio_only_3train_1val_1test_v1",
    branch="audio", experiment_family="IEMO4-A000", input_modalities=["audio"],
    eligible_as_paired_AV_parent=False)
DTYPES = {str(x): x for x in (torch.float32, torch.float64, torch.float16,
          torch.bfloat16, torch.bool, torch.int64, torch.int32, torch.uint8)}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":")).encode("utf-8")


def _raw(value):
    return value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _select(output, path):
    for key in path:
        output = output[key]
    if not isinstance(output, torch.Tensor):
        raise ValueError("Explicit hook selector must identify a tensor")
    return output


def default_modules(branch):
    if branch == "audio":
        return [("backbone.feature_projection.projection", []),
                ("backbone.encoder.layers.0", [0]), ("classifier", [])]
    if branch == "visual":
        return [("backbone.vision_model.encoder.layers.0", [0]),
                ("temporal", []), ("classifier", [])]
    raise ValueError("Unknown branch")


def _class_definition(class_contract, branch):
    if class_contract is None:
        return 1, list(CLASSES)
    # The extra schema is deliberately a single named protocol, not a way to
    # relabel a six-class parent or silently accept a paired AV experiment.
    expected = dict(schema_version=1, dataset="iemocap", classes=["ang", "hap", "neu", "sad"],
        protocol_id="iemocap_full4_audio_only_3train_1val_1test_v1", branch="audio",
        experiment_family="IEMO4-A000", input_modalities=["audio"], eligible_as_paired_AV_parent=False)
    if not isinstance(class_contract, dict) or class_contract != expected or branch != "audio":
        raise ValueError("Only the explicit IEMOCAP four-class standalone audio contract is supported")
    return 2, list(IEMOCAP_CLASSES)


def _contract_context(context, class_contract):
    if class_contract is not None and (
            context.get("dataset") != "iemocap"
            or context.get("protocol_id") != class_contract["protocol_id"]
            or context.get("input_modalities") != ["audio"]
            or context.get("eligible_as_paired_AV_parent") is not False):
        raise ValueError("Trace context must preserve the standalone IEMOCAP audio protocol")


def _context(context, batch, *, classes=None):
    classes = CLASSES if classes is None else classes
    # A direct API caller cannot grant itself registered-parent provenance.
    if context.get("origin") not in {"synthetic_fixture", "provided_model_unverified"}:
        raise ValueError("Use the verified registered-parent adapter for parent provenance")
    if context.get("partition") not in {"train", "val"}:
        raise ValueError("Trace development permits train/val only")
    ids = batch.get("ids")
    if not isinstance(context.get("trace_id"), str) or not context["trace_id"]:
        raise ValueError("Explicit trace identity required")
    if not ids or len(ids) > 8 or len(set(ids)) != len(ids):
        raise ValueError("One to eight unique sample IDs required")
    if any(not isinstance(s, str) or not s for s in ids):
        raise ValueError("Invalid sample ID")
    if context.get("sample_ids") != ids:
        raise ValueError("Context and actual batch sample IDs differ")
    labels = batch.get("labels")
    if (not isinstance(labels, torch.Tensor) or labels.dtype != torch.int64
            or tuple(labels.shape) != (len(ids),) or (labels < 0).any() or (labels >= len(classes)).any()):
        raise ValueError("Labels must match the actual batch and declared class contract")
    windows = context.get("windows")
    if not isinstance(windows, list) or len(windows) != len(ids):
        raise ValueError("One explicit observation window per sample required")
    for w in windows:
        if (set(w) != {"start_s", "end_s", "mode"}
                or w["mode"] != "full_clip"
                or not all(type(w[k]) in (int, float) and math.isfinite(w[k]) for k in ("start_s", "end_s"))
                or not 0 <= w["start_s"] < w["end_s"]):
            raise ValueError("Finite full-clip windows required; causal streaming is unsupported")
    return len(ids)


def capture_branch(model, batch, branch, context, directory, *, modules=None,
                   precision="fp32", max_bytes=64 * 1024 * 1024, max_seconds=120,
                   class_contract=None):
    """Run exactly one eval forward; retain exact tensor bytes, masks and anchors.

    The direct API's supplied-model identity remains unverified. The separate
    registered adapter binds checkpoint/config/protocol and prepared media.
    A hook has no inferred time mapping: flattened frames, CLS and contextual
    tokens must not be painted as independent local causal evidence.
    """
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError("Trace directories are immutable; use a fresh trace ID")
    schema_version, classes = _class_definition(class_contract, branch)
    _contract_context(context, class_contract)
    count = _context(context, batch, classes=classes)
    if branch not in {"audio", "visual"} or model.variant != ("a0" if branch == "audio" else "v1"):
        raise ValueError("Only current A0/V1 branches supported")
    if (type(max_bytes) is not int or not 0 < max_bytes <= 128 * 1024 * 1024
            or not math.isfinite(max_seconds) or not 0 < max_seconds <= 120):
        raise ValueError("Finite trace size/time bound required")
    if precision not in {"fp32", "bf16"}:
        raise ValueError("Unsupported precision")
    parameters = list(model.parameters())
    device = parameters[0].device
    if precision == "bf16" and device.type != "cuda":
        raise ValueError("BF16 trace requires the actual CUDA execution path")
    if any(p.device != device for p in parameters):
        raise ValueError("One device per trace required")
    raw_batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    mask_name = "audio_mask" if branch == "audio" else "frame_mask"
    mask = raw_batch[mask_name]
    if (mask.dtype != torch.bool or mask.ndim != 2 or mask.shape[0] != count
            or not mask.any(1).all()):
        raise ValueError("Valid per-sample input mask required")
    if branch == "audio":
        if batch["audio"].shape != mask.shape:
            raise ValueError("Audio/mask shape differs")
        for i, w in enumerate(context["windows"]):
            if abs((w["end_s"] - w["start_s"]) - int(mask[i].sum()) / model.sample_rate) > 1e-6:
                raise ValueError("Audio duration/window differs")
    else:
        times = raw_batch["frame_times_s"]
        if times.shape != mask.shape or batch["frames"].shape[:2] != mask.shape:
            raise ValueError("Visual time/mask shape differs")
        for i, w in enumerate(context["windows"]):
            t = times[i][mask[i]]
            if (not torch.isfinite(t).all() or (t[1:] < t[:-1]).any()
                    or (t < 0).any() or (t > w["end_s"] - w["start_s"]).any()):
                raise ValueError("Invalid relative frame times")
    targets = default_modules(branch) if modules is None else modules
    if not targets or len(targets) > 16 or len({x[0] for x in targets}) != len(targets):
        raise ValueError("One to sixteen distinct explicit modules required")
    resolved = [(name, selector, model.get_submodule(name)) for name, selector in targets]
    payloads, records, used = {}, [], 0
    started = time.monotonic()

    def add(name, value, **metadata):
        nonlocal used
        if any(r["name"] == name for r in records):
            raise ValueError("Repeated module call requires a separately registered trace contract")
        if time.monotonic() - started > max_seconds:
            raise TimeoutError("Trace cooperative deadline exceeded")
        if value.dtype not in DTYPES.values() or value.layout != torch.strided:
            raise ValueError("Unsupported tensor representation")
        size = value.numel() * value.element_size()
        if used + size > max_bytes:
            raise ValueError("Trace byte budget exceeded; no truncated success")
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError("Nonfinite observed tensor")
        raw = _raw(value)
        key = f"tensor_{len(records):04d}"
        payloads[key] = np.frombuffer(raw, dtype=np.uint8).copy()
        records.append(dict(key=key, name=name, shape=list(value.shape), dtype=str(value.dtype),
                            bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), **metadata))
        used += size

    handles = []
    flags = [(m, m.training) for m in model.modules()]
    cuda_devices = [device.index or 0] if device.type == "cuda" else []
    try:
        model.eval()
        for name, selector, module in resolved:
            def hook(_module, _inputs, output, name=name, selector=selector):
                add("module/" + name, _select(output, selector),
                    module_type=type(_module).__name__, selector=selector,
                    time_axis=None, semantics="observed_forward_tensor_not_attribution")
            handles.append(module.register_forward_hook(hook))
        for name, value in raw_batch.items():
            if isinstance(value, torch.Tensor):
                add("input/" + name, value)
        autocast = (torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bf16"
                    else torch.autocast(device.type, enabled=False))
        with torch.random.fork_rng(devices=cuda_devices), torch.inference_mode(), autocast:
            output = model(raw_batch)
        for name in ("logits", "sequence", "mask"):
            add("output/" + name, output[name])
        if output["logits"].shape != (count, len(classes)) or output["mask"].shape != output["sequence"].shape[:2]:
            raise ValueError("Output identity/shape differs")
        if not torch.equal(output["logits"].cpu(), _select_output_classifier(records, payloads)):
            raise ValueError("Classifier hook/output logits differ")
        if branch == "audio":
            times = model._times(output["sequence"].shape[1], device)[None].expand(count, -1)
            rf, jump = 1, 1
            for kernel, stride in zip(model.backbone.config.conv_kernel, model.backbone.config.conv_stride):
                rf += (kernel - 1) * jump
                jump *= stride
            timing = dict(kind="convolution_centres", receptive_field_samples=rf, stride_samples=jump,
                          sample_rate=model.sample_rate, contextual_tokens=True)
        else:
            times = raw_batch["frame_times_s"]
            timing = dict(kind="prepared_frame_timestamps", contextual_tokens=True)
        add("output/relative_anchor_times_s", times)
        probabilities = output["logits"].float().softmax(-1)
        add("output/probabilities", probabilities)
    finally:
        for h in handles:
            h.remove()
        # BranchModel.train() intentionally changes frozen children. Restore the
        # exact pre-call flags without recursively invoking that policy again.
        for module, flag in flags:
            module.training = flag
    body = dict(schema_version=schema_version, trace_id=context["trace_id"], context=context,
                branch=branch, variant=model.variant, classes=classes, precision=precision,
                device=str(device), torch_version=torch.__version__,
                created_at=datetime.now(timezone.utc).isoformat(), records=records,
                total_tensor_bytes=used, elapsed_seconds=time.monotonic() - started,
                timing=timing, future_context="full_prepared_clip_available",
                causal_streaming=False, attribution_computed=False,
                faithful_explanation_verified=False, fit_or_test_performed=False,
                rng_preserved=True, predictions=probabilities.argmax(-1).cpu().tolist(),
                tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32),
                tf32_cudnn=bool(torch.backends.cudnn.allow_tf32),
                source_sha256=sha(__file__))
    if class_contract is not None:
        body["class_contract"] = json.loads(canonical(class_contract))
    directory.mkdir(parents=True, exist_ok=False)
    np.savez(directory / "tensors.npz", **payloads)
    body["tensor_archive_sha256"] = sha(directory / "tensors.npz")
    (directory / "trace.json").write_bytes(canonical(body) + b"\n")
    receipt = dict(trace_sha256=sha(directory / "trace.json"),
                   tensor_archive_sha256=body["tensor_archive_sha256"], complete=True)
    (directory / "receipt.json").write_bytes(canonical(receipt) + b"\n")
    return verify_replay(directory)


def _decode(record, raw):
    value = torch.frombuffer(bytearray(raw), dtype=DTYPES[record["dtype"]]).clone()
    return value.reshape(record["shape"])


def _select_output_classifier(records, payloads):
    selected = [r for r in records if r["name"] == "module/classifier"]
    if len(selected) != 1:
        raise ValueError("Exactly one classifier hook is mandatory")
    r = selected[0]
    return _decode(r, payloads[r["key"]].tobytes())


def verify_replay(directory):
    """Read exact saved tensors; reject drift, duplicates and unsafe schemas."""
    directory = Path(directory)
    for name in ("trace.json", "receipt.json", "tensors.npz"):
        if (directory / name).is_symlink():
            raise ValueError("Linked trace files refused")
    receipt = json.loads((directory / "receipt.json").read_text("utf-8"))
    if receipt["trace_sha256"] != sha(directory / "trace.json"):
        raise ValueError("Trace SHA differs")
    trace = json.loads((directory / "trace.json").read_text("utf-8"))
    schema_version, classes = _class_definition(trace.get("class_contract"), trace["branch"])
    _contract_context(trace["context"], trace.get("class_contract"))
    if (receipt.get("complete") is not True or trace["schema_version"] != schema_version or trace["classes"] != classes
            or trace["tensor_archive_sha256"] != sha(directory / "tensors.npz")
            or receipt["tensor_archive_sha256"] != trace["tensor_archive_sha256"]):
        raise ValueError("Trace schema/class/archive differs")
    tensors = {}
    import zipfile
    with zipfile.ZipFile(directory / "tensors.npz") as zipped:
        if sum(i.file_size for i in zipped.infolist()) > 128 * 1024 * 1024 + 65536:
            raise ValueError("Replay archive exceeds finite byte bound")
    with np.load(directory / "tensors.npz", allow_pickle=False) as archive:
        if (not 1 <= len(trace["records"]) <= 64 or len(archive.files) != len(trace["records"])
                or len(archive.files) != len(set(archive.files))
                or set(archive.files) != {r["key"] for r in trace["records"]}):
            raise ValueError("Tensor archive keys differ")
        for r in trace["records"]:
            raw = archive[r["key"]]
            if (r["name"] in tensors or raw.dtype != np.uint8 or raw.ndim != 1
                    or raw.nbytes != r["bytes"] or hashlib.sha256(raw.tobytes()).hexdigest() != r["sha256"]):
                raise ValueError("Duplicate/changed tensor")
            tensors[r["name"]] = _decode(r, raw.tobytes())
    logits = tensors["output/logits"]
    count = len(trace["context"]["sample_ids"])
    labels = tensors["input/labels"]
    if (logits.shape != (count, len(classes)) or tensors["output/probabilities"].shape != logits.shape
            or labels.dtype != torch.int64 or labels.shape != (count,)
            or (labels < 0).any() or (labels >= len(classes)).any()
            or not torch.equal(logits, tensors["module/classifier"])
            or not torch.allclose(logits.float().softmax(-1), tensors["output/probabilities"], atol=1e-6, rtol=0)
            or tensors["output/probabilities"].argmax(-1).tolist() != trace["predictions"]
            or logits.argmax(-1).tolist() != trace["predictions"]):
        raise ValueError("Saved output consistency differs")
    return dict(status="verified_saved_bytes_and_outputs", trace=trace, tensors=tensors)


def replay_view(directory, sample_id, module_name="classifier"):
    """Select sample/time anchors and an actual captured module from saved bytes.

    Activation RMS is descriptive only. Hook tensors may have flattened valid
    frames or no meaningful time axis; they remain separate from sequence times.
    """
    result = verify_replay(directory)
    trace, tensors = result["trace"], result["tensors"]
    index = trace["context"]["sample_ids"].index(sample_id)
    record = next(r for r in trace["records"] if r["name"] == "module/" + module_name)
    mask = tensors["output/mask"][index]
    sequence = tensors["output/sequence"][index][mask].float()
    times = tensors["output/relative_anchor_times_s"][index][mask]
    window = trace["context"]["windows"][index]
    view = dict(sample_id=sample_id, origin=trace["context"]["origin"],
                classes=trace["classes"], probabilities=tensors["output/probabilities"][index].tolist(),
                relative_anchor_times_s=times.tolist(),
                sequence_rms=sequence.square().mean(-1).sqrt().tolist(),
                selected_module=record, module_has_time_mapping=False,
                output_scope="one_full_prepared_clip_prediction", future_context="full_prepared_clip_available",
                activation_strength_is_contribution=False, attribution_computed=False)
    source_times = (times.double() + window["start_s"]).tolist()
    if trace["schema_version"] == 2:
        view.update(source_utterance_anchor_times_s=source_times,
                    time_coordinate="original_utterance_wav_seconds_not_AV_timeline",
                    eligible_as_paired_AV_parent=False)
    else:
        view["paired_clip_anchor_times_s"] = source_times
    return view
