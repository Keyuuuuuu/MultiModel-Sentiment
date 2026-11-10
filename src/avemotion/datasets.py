"""Load immutable paired NPZs into separate, comparably evaluated branches."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class EmotionDataset(Dataset):
    def __init__(self, records, modality, training=False, image_size=224):
        if modality not in {"audio", "visual"}:
            raise ValueError("modality must be audio or visual")
        if image_size != 224:
            raise ValueError("Prepared CLIP baseline supports exactly image_size=224")
        self.records, self.modality, self.training = list(records), modality, training

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        result = {"sample_id": row["sample_id"], "label": row["label"]}
        with np.load(row["prepared_path"], allow_pickle=False) as data:
            if int(data["sample_rate"]) != 16000:
                raise ValueError(f"Prepared sample rate must be 16000: {row['sample_id']}")
            if self.modality == "audio":
                audio = np.array(data["audio"], dtype=np.float32, copy=True)
                if audio.ndim != 1 or audio.size < 1600 or not np.isfinite(audio).all():
                    raise ValueError(f"Invalid prepared audio: {row['sample_id']}")
                # WavLM normalization over VALID samples only, before padding.
                audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
                result["audio"] = torch.from_numpy(audio)
            else:
                frames = np.array(data["frames"], copy=True)
                mask = np.array(data["frame_mask"], dtype=bool, copy=True)
                times = np.array(data["frame_times_s"], dtype=np.float32, copy=True)
                if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[1:] != (224, 224, 3):
                    raise ValueError(f"Invalid prepared RGB frame tensor: {row['sample_id']}")
                if mask.shape != (len(frames),) or times.shape != mask.shape or not mask.any() or not np.isfinite(times).all():
                    raise ValueError(f"Invalid prepared frame mask/times: {row['sample_id']}")
                if (np.diff(times[mask]) < 0).any():
                    raise ValueError(f"Unordered frame timestamps: {row['sample_id']}")
                pixels = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div_(255)
                if self.training and torch.rand(()) < .5:
                    pixels = pixels.flip(-1)  # One shared horizontal flip for ALL frames.
                mean = pixels.new_tensor(CLIP_MEAN).view(1, 3, 1, 1)
                std = pixels.new_tensor(CLIP_STD).view(1, 3, 1, 1)
                result.update(frames=(pixels - mean) / std,
                              frame_mask=torch.from_numpy(mask), frame_times_s=torch.from_numpy(times))
        return result


def collate_batch(batch):
    if not batch:
        raise ValueError("Empty batch")
    result = {"ids": [row["sample_id"] for row in batch],
              "labels": torch.tensor([row["label"] for row in batch], dtype=torch.long)}
    if "audio" in batch[0]:
        if not all("audio" in row for row in batch):
            raise ValueError("Mixed modalities in batch")
        lengths = torch.tensor([len(row["audio"]) for row in batch])
        audio = torch.zeros(len(batch), int(lengths.max()), dtype=torch.float32)
        mask = torch.arange(audio.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)
        for i, row in enumerate(batch):
            audio[i, :lengths[i]] = row["audio"]
        result.update(audio=audio, audio_mask=mask)
    else:
        if not all("frames" in row for row in batch):
            raise ValueError("Mixed modalities in batch")
        maximum = max(len(row["frames"]) for row in batch)
        frames = torch.zeros((len(batch), maximum, 3, 224, 224), dtype=torch.float32)
        mask = torch.zeros(len(batch), maximum, dtype=torch.bool)
        times = torch.zeros(len(batch), maximum, dtype=torch.float32)
        for i, row in enumerate(batch):
            size = len(row["frames"])
            frames[i, :size], mask[i, :size], times[i, :size] = row["frames"], row["frame_mask"], row["frame_times_s"]
        result.update(frames=frames, frame_mask=mask, frame_times_s=times)
    return result
