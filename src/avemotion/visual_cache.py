"""Run-local RAM cache for frozen visual features, including the exact flip views.

Only explicitly supplied train/validation records are opened. No cache survives a
run, so changed backbone weights or input files cannot silently reuse old values.
"""
from contextlib import nullcontext
import hashlib
import json
import time

import torch
from torch.utils.data import DataLoader, Dataset

from .datasets import EmotionDataset, collate_batch


class VisualFeatureDataset(Dataset):
    def __init__(self, rows, training):
        self.rows, self.training = rows, training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        view = int(self.training and bool(torch.rand(()) < .5))
        return {"sample_id": row["sample_id"], "label": row["label"],
                "frame_features": row["views"][view], "frame_mask": row["frame_mask"],
                "frame_times_s": row["frame_times_s"]}


def collate_features(rows):
    maximum = max(len(row["frame_mask"]) for row in rows)
    first = rows[0]["frame_features"]
    features = first.new_zeros(len(rows), maximum, first.shape[-1])
    mask = torch.zeros(len(rows), maximum, dtype=torch.bool)
    times = torch.zeros(len(rows), maximum, dtype=torch.float32)
    for i, row in enumerate(rows):
        n = len(row["frame_mask"])
        features[i, :n] = row["frame_features"]
        mask[i, :n], times[i, :n] = row["frame_mask"], row["frame_times_s"]
    return {"ids": [r["sample_id"] for r in rows],
            "labels": torch.tensor([r["label"] for r in rows], dtype=torch.long),
            "frame_features": features, "frame_mask": mask, "frame_times_s": times}


@torch.no_grad()
def build_visual_cache(model, records, device, precision, training, batch_size, seed):
    if not model.backbone_frozen or any(p.requires_grad for p in model.backbone.parameters()):
        raise ValueError("Feature caching cannot be used with trainable backbone parameters")
    if device.type != "cuda" and precision != "fp32":
        raise ValueError("CPU cache extraction requires fp32")
    started = time.perf_counter()
    mode = model.training
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    rows, checksum, maximum_error, tensor_bytes = [], hashlib.sha256(), 0.0, 0
    source = EmotionDataset(records, modality="visual", training=False)
    loader = DataLoader(source, batch_size=batch_size, shuffle=False, num_workers=0,
                        collate_fn=collate_batch, generator=torch.Generator().manual_seed(seed))
    # Extraction must not consume training's dropout/augmentation RNG stream.
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    try:
        model.eval()
        with torch.random.fork_rng(devices=devices):
            for batch_index, raw in enumerate(loader):
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in raw.items()}
                views = []
                for flip in range(2 if training else 1):
                    current = dict(batch)
                    if flip:
                        # RGB normalization is per-channel, and commutes with this flip.
                        current["frames"] = batch["frames"].flip(-1)
                    context = torch.autocast(device_type="cuda", dtype=dtype) if precision != "fp32" else nullcontext()
                    with context:
                        features = model.encode_frames(current)
                        if batch_index == 0:
                            online = model(current)["logits"]
                            cached = model({"frame_features": features, "frame_mask": current["frame_mask"],
                                            "frame_times_s": current["frame_times_s"]})["logits"]
                            error = float((online.float() - cached.float()).abs().max())
                            maximum_error = max(maximum_error, error)
                            torch.testing.assert_close(online, cached, rtol=1e-5, atol=1e-5)
                    if not torch.isfinite(features).all():
                        raise FloatingPointError("Nonfinite frozen backbone cache")
                    views.append(features.cpu())
                for i, sid in enumerate(raw["ids"]):
                    record = records[len(rows)]
                    if sid != record["sample_id"] or int(raw["labels"][i]) != record["label"]:
                        raise ValueError("Cache sample ordering/labels differ from source")
                    tensors = [view[i].clone() for view in views]
                    row = {"sample_id": sid, "label": record["label"], "views": tensors,
                           "frame_mask": raw["frame_mask"][i].clone(),
                           "frame_times_s": raw["frame_times_s"][i].clone()}
                    checksum.update(json.dumps([sid, record["prepared_sha256"]]).encode())
                    for tensor in [*tensors, row["frame_mask"], row["frame_times_s"]]:
                        checksum.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
                        tensor_bytes += tensor.numel() * tensor.element_size()
                    rows.append(row)
                if (batch_index + 1) % 50 == 0 or len(rows) == len(records):
                    print(json.dumps({"event": "visual_cache_progress", "partition": "train" if training else "val",
                                      "samples": len(rows), "total": len(records)}), flush=True)
    finally:
        model.train(mode)
    receipt = {"samples": len(rows), "views_per_sample": 2 if training else 1,
               "augmentation": "shared horizontal flip with probability .5" if training else "none",
               "tensor_bytes": tensor_bytes, "feature_dtype": str(rows[0]["views"][0].dtype),
               "sha256_features_masks_times_and_source_ids": checksum.hexdigest(),
               "online_cached_logit_max_abs_error_first_batch_each_view": maximum_error,
               "seconds": time.perf_counter() - started, "storage": "run-local RAM; not persisted",
               "test_media_read": False}
    print(json.dumps({"event": "visual_cache_complete", **receipt}), flush=True)
    return VisualFeatureDataset(rows, training), receipt
