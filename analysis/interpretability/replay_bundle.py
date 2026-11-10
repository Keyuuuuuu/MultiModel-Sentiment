"""Make a bounded, self-contained viewer payload from verified saved traces.

No model execution or network operations occur. Array previews are explicitly
reduced observations, never attributions; module axes are not guessed as time.
The input thumbnails contain media content and inherit its access restrictions.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np

from avemotion.datasets import CLIP_MEAN, CLIP_STD
from .trace_recorder import canonical, sha, verify_replay


MAX_PAYLOAD_BYTES = 900 * 1024


def _references(directory):
    return {name: sha(Path(directory) / name)
            for name in ("trace.json", "receipt.json", "tensors.npz")}


def _blocks(size, maximum):
    edges = np.linspace(0, size, min(size, maximum) + 1, dtype=int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def _matrix_preview(array, rows=32, columns=64):
    array = np.asarray(array, dtype=np.float64)
    if not array.size or not np.isfinite(array).all():
        raise ValueError("Finite nonempty observed tensor required")
    matrix = array.reshape(-1, array.shape[-1] if array.ndim else 1)
    row_bins, col_bins = _blocks(len(matrix), rows), _blocks(matrix.shape[1], columns)
    reduced = [[float(matrix[a:b, c:d].mean()) for c, d in col_bins]
               for a, b in row_bins]
    return dict(rows=np.round(reduced, 7).tolist(), reduction={
        "method": "contiguous_block_mean", "flattened_shape": list(matrix.shape),
        "row_index_ranges": row_bins, "channel_index_ranges": col_bins})


def _sequence(tensors):
    mask = tensors["output/mask"][0].numpy().astype(bool)
    sequence = tensors["output/sequence"][0].float().numpy()[mask]
    times = tensors["output/relative_anchor_times_s"][0].double().numpy()[mask]
    if (not len(times) or not np.isfinite(times).all()
            or (np.diff(times) < 0).any()):
        raise ValueError("Ordered valid output time anchors required")
    preview = _matrix_preview(sequence, rows=128, columns=32)
    bins = preview["reduction"]["row_index_ranges"]
    # RMS is computed before channel reduction. It is an activation summary,
    # not relevance, confidence, or contribution to the classifier.
    rms = np.sqrt(np.square(sequence.astype(np.float64)).mean(axis=1))
    return dict(times_s=[float(times[a:b].mean()) for a, b in bins],
                channels=[list(x) for x in preview["reduction"]["channel_index_ranges"]],
                values=preview["rows"], rms=[float(rms[a:b].mean()) for a, b in bins],
                reduction=preview["reduction"], contextual_tokens=True,
                activation_strength_is_contribution=False)


def _input(branch, trace, tensors):
    if branch == "audio":
        sample_rate = int(trace["timing"]["sample_rate"])
        mask = tensors["input/audio_mask"][0].numpy().astype(bool)
        values = tensors["input/audio"][0].float().numpy()
        if sample_rate <= 0 or not mask.any():
            raise ValueError("Actual audio sample rate and valid input required")
        valid_indices = np.flatnonzero(mask)
        values = values[mask]
        bins = _blocks(len(values), 2048)
        return dict(audio=dict(
            sample_rate=sample_rate,
            waveform=[float(values[a:b].mean()) for a, b in bins],
            times_s=[float(valid_indices[a:b].mean() / sample_rate) for a, b in bins],
            duration_s=len(values) / sample_rate,
            reduction=dict(method="contiguous_valid_sample_block_mean", original_valid_samples=len(values),
                           index_ranges=[list(x) for x in bins]),
            display_semantics="normalized_model_input_not_original_recording"))
    mask = tensors["input/frame_mask"][0].numpy().astype(bool)
    frames = tensors["input/frames"][0].float().numpy()[mask]
    times = tensors["input/frame_times_s"][0].double().numpy()[mask]
    if not len(frames) or len(frames) > 64:
        raise ValueError("One to 64 valid frame previews required")
    data_urls = []
    for frame in frames:
        pixels = np.moveaxis(frame, 0, -1)
        pixels = np.clip(pixels * np.asarray(CLIP_STD) + np.asarray(CLIP_MEAN), 0, 1)
        pixels = np.rint(pixels * 255).astype(np.uint8)
        preview = cv2.resize(pixels, (96, 96), interpolation=cv2.INTER_AREA)
        okay, encoded = cv2.imencode(".png", cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
        if not okay:
            raise ValueError("PNG preview encoding failed")
        data_urls.append("data:image/png;base64," + base64.b64encode(encoded).decode("ascii"))
    return dict(visual=dict(times_s=times.tolist(), frames=data_urls,
        display_semantics="CLIP_input_inverse_normalization_clipped_and_resized_96px_not_original_video",
        valid_frame_indices=np.flatnonzero(mask).tolist(), thumbnail_size_px=[96, 96]))


def build_replay_bundle(audio_trace, visual_trace, sample_id):
    """Build one paired train/val sample's read-only payload, below 900 KiB.

    This only accepts one-sample traces; flattened captured module tensors do
    not carry enough evidence to infer a sample/time mapping for general batches.
    Reference hashes are checked before and after decoding and payload creation.
    """
    paths = dict(audio=audio_trace, visual=visual_trace)
    raw, references = {}, {}
    for branch, directory in paths.items():
        # Read only trace metadata to reject a forbidden partition before
        # hashing or decoding any saved input/activation tensor archive.
        metadata = json.loads((Path(directory) / "trace.json").read_text("utf-8"))
        if (metadata.get("context", {}).get("partition") not in {"train", "val"}
                or metadata.get("context", {}).get("sample_ids") != [sample_id]):
            raise ValueError("One explicit paired train/val sample required before tensor reads")
        references[branch] = _references(directory)
        raw[branch] = verify_replay(directory)
        if _references(directory) != references[branch]:
            raise ValueError("Reference changed while decoding")
        trace = raw[branch]["trace"]
        context = trace["context"]
        if (trace["branch"] != branch or context.get("partition") not in {"train", "val"}
                or context.get("sample_ids") != [sample_id]
                or len(context.get("windows", [])) != 1):
            raise ValueError("One explicit paired train/val sample required")
    audio, visual = (raw[b]["trace"] for b in ("audio", "visual"))
    ac, vc = audio["context"], visual["context"]
    same_keys = ("partition", "windows", "fold", "seed", "campaign_id", "manifest_sha256",
                 "split_sha256", "prepared_media", "prepared_timing")
    if (any(ac.get(k) != vc.get(k) for k in same_keys)
            or audio["classes"] != visual["classes"] or ac["origin"] != vc["origin"]
            or ac["windows"][0].get("mode") != "full_clip"):
        raise ValueError("Paired source, protocol, class, origin or input windows differ")
    origin = ac["origin"]
    synthetic = origin in {"synthetic_fixture", "verified_synthetic_registered_parent"}
    actual_parent = (origin == "verified_registered_parent"
                     and audio.get("parent_identity_verified") is True
                     and visual.get("parent_identity_verified") is True)
    if origin == "verified_registered_parent" and not actual_parent:
        raise ValueError("Registered origin lacks actual parent loading evidence")
    window = ac["windows"][0]
    result = dict(schema_version=1, sample_id=sample_id,
        origin_label=("合成输入 · 随机 tiny 权重" if synthetic else
                      "登记训练父 · 保存轨迹" if actual_parent else "提供模型 · 父身份未核验"),
        origin=origin, synthetic_only=synthetic, actual_trained_parent_bound=actual_parent,
        partition=ac["partition"], window={k: window[k] for k in ("start_s", "end_s")},
        classes=audio["classes"], reference_files=references,
        output_scope="one_full_prepared_clip_prediction", future_context="full_prepared_clip_available",
        attribution_computed=False, explanation_faithfulness_verified=False,
        branches={})
    for branch in ("audio", "visual"):
        replay, trace = raw[branch], raw[branch]["trace"]
        tensors = replay["tensors"]
        modules = []
        for record in trace["records"]:
            if not record["name"].startswith("module/"):
                continue
            preview = _matrix_preview(tensors[record["name"]].float().numpy())
            modules.append(dict(name=record["name"][7:], type=record["module_type"],
                shape=record["shape"], rows=preview["rows"], reduction=preview["reduction"],
                axis_label="展平的前导维 × 特征通道；未建立时间映射", time_axis=None,
                sha256=record["sha256"]))
        result["branches"][branch] = dict(
            trace_id=trace["trace_id"], origin=trace["context"]["origin"],
            precision=trace["precision"], device=trace["device"], classes=trace["classes"],
            probabilities=tensors["output/probabilities"][0].float().tolist(),
            logits=tensors["output/logits"][0].float().tolist(),
            sequence=_sequence(tensors), modules=modules, input=_input(branch, trace, tensors),
            record_sha256={r["name"]: r["sha256"] for r in trace["records"]},
            display_semantics="saved_observations_not_class_attribution")
    if len(canonical(result)) > MAX_PAYLOAD_BYTES:
        raise ValueError("Viewer payload exceeds 900 KiB bound")
    for branch, directory in paths.items():
        if _references(directory) != references[branch]:
            raise ValueError("Reference changed during viewer payload creation")
    return result
