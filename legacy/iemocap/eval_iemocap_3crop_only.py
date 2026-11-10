"""
Eval-only 3-crop test for WavLM-Large V4-minimal on IEMOCAP.

Purpose:
  Load existing fold checkpoints, run no training, and compare:
    1) original single center-crop evaluation
    2) left / center / right 3-crop logit averaging

This script is designed to match the original V4-minimal checkpoint layout:
  WavLMSER_V4min
    - wavlm
    - layer_weights
    - ser_tfm
    - pool
    - classifier

Example:
  python eval_iemocap_3crop_only.py \
    --iemocap-root IEMOCAP_full_release \
    --wavlm-path ./wavlm_large_local \
    --checkpoint-dir Output/IEMOCAP_V4min_impro_YYYYMMDD_HHMMSS \
    --sessions 4 5

You can also pass checkpoints explicitly:
  python eval_iemocap_3crop_only.py \
    --s4-checkpoint Output/.../session_4_best.pth \
    --s5-checkpoint Output/.../session_5_best.pth
"""

import argparse
import gc
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import Wav2Vec2FeatureExtractor, WavLMModel


os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512")


EMO_MAP = {"ang": "ang", "hap": "hap", "exc": "hap", "sad": "sad", "neu": "neu"}
CLASSES = ["ang", "hap", "neu", "sad"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# Your original S4/S5 numbers, used only for convenient printing.
ORIGINAL_BASELINE = {
    4: {"wa": 0.6592, "ua": 0.6974},
    5: {"wa": 0.6703, "ua": 0.6931},
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def parse_iemocap(root: Path, improvised_only: bool = True) -> list[dict]:
    """Parse IEMOCAP labels in the same 4-class setting as the original run."""
    label_pattern = re.compile(
        r"\[(\d+\.\d+)\s*-\s*(\d+\.\d+)\]\s+(\S+)\s+(\S+)\s+\[(.+?)\]"
    )
    records = []

    for sess in range(1, 6):
        emo_dir = root / f"Session{sess}" / "dialog" / "EmoEvaluation"
        if not emo_dir.exists():
            print(f"[Warn] missing eval directory: {emo_dir}")
            continue

        for txt_file in sorted(emo_dir.glob("Ses*.txt")):
            if improvised_only and "script" in txt_file.name:
                continue

            with open(txt_file, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    m = label_pattern.match(line.strip())
                    if not m:
                        continue

                    _start, _end, utt_id, emo, _vad = m.groups()
                    if emo not in EMO_MAP:
                        continue

                    dialog_id = "_".join(utt_id.split("_")[:-1])
                    wav_path = (
                        root
                        / f"Session{sess}"
                        / "sentences"
                        / "wav"
                        / dialog_id
                        / f"{utt_id}.wav"
                    )
                    if not wav_path.exists():
                        continue

                    mapped = EMO_MAP[emo]
                    records.append(
                        {
                            "session": sess,
                            "utt_id": utt_id,
                            "emo": emo,
                            "emo_mapped": mapped,
                            "label": CLASS_TO_IDX[mapped],
                            "wav_path": str(wav_path),
                        }
                    )

    return records


def preload_audio(records: list[dict], sr: int) -> dict[str, np.ndarray]:
    cache = {}
    for rec in tqdm(records, desc="Caching audio"):
        path = rec["wav_path"]
        if path in cache:
            continue
        wav, _ = librosa.load(path, sr=sr, mono=True)
        cache[path] = wav.astype(np.float32, copy=False)
    return cache


def make_crop_starts(length: int, max_len: int, mode: str) -> list[int]:
    if length <= max_len:
        return [0]

    if mode == "center":
        return [(length - max_len) // 2]
    if mode == "three":
        return [0, (length - max_len) // 2, length - max_len]

    raise ValueError(f"Unknown crop mode: {mode}")


class IEMOCAPEvalDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        audio_cache: dict[str, np.ndarray],
        processor: Wav2Vec2FeatureExtractor,
        sr: int,
        max_duration: float,
        crop_mode: str,
    ) -> None:
        self.records = records
        self.cache = audio_cache
        self.processor = processor
        self.sr = sr
        self.max_len = int(sr * max_duration)
        self.crop_mode = crop_mode

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        wav = self.cache[rec["wav_path"]]
        starts = make_crop_starts(len(wav), self.max_len, self.crop_mode)

        crop_inputs = []
        crop_masks = []
        for start in starts:
            crop = wav[start : start + self.max_len]
            inputs = self.processor(
                crop,
                sampling_rate=self.sr,
                return_tensors="pt",
                padding="max_length",
                max_length=self.max_len,
                truncation=True,
                return_attention_mask=True,
            )
            crop_inputs.append(inputs.input_values.squeeze(0))
            crop_masks.append(inputs.attention_mask.squeeze(0))

        return {
            "input_values": torch.stack(crop_inputs, dim=0),
            "attention_mask": torch.stack(crop_masks, dim=0),
            "label": torch.tensor(rec["label"], dtype=torch.long),
            "utt_id": rec["utt_id"],
            "duration_sec": len(wav) / self.sr,
            "n_crops": len(starts),
        }


def collate_eval(batch: list[dict]) -> dict:
    flat_inputs = []
    flat_masks = []
    labels = []
    utt_ids = []
    n_crops = []
    durations = []

    for item in batch:
        flat_inputs.append(item["input_values"])
        flat_masks.append(item["attention_mask"])
        labels.append(item["label"])
        utt_ids.append(item["utt_id"])
        n_crops.append(item["n_crops"])
        durations.append(item["duration_sec"])

    return {
        "input_values": torch.cat(flat_inputs, dim=0),
        "attention_mask": torch.cat(flat_masks, dim=0),
        "labels": torch.stack(labels, dim=0),
        "utt_ids": utt_ids,
        "n_crops": torch.tensor(n_crops, dtype=torch.long),
        "durations": torch.tensor(durations, dtype=torch.float32),
    }


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1000) -> None:
        super().__init__()
        pe = torch.zeros(1, max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
        )
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class SERTransformerHead(nn.Module):
    def __init__(
        self,
        d_in: int = 1024,
        d_model: int = 512,
        nhead: int = 8,
        nlayers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(d_in, d_model)
        self.pos = PositionalEncoding(d_model, max_len=1000)
        self.norm_in = nn.LayerNorm(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.norm_in(self.pos(self.proj(x)))
        key_padding_mask = (attention_mask == 0) if attention_mask is not None else None
        return self.encoder(x, src_key_padding_mask=key_padding_mask)


class MultiQueryStatsPool(nn.Module):
    def __init__(self, input_dim: int, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.queries = nn.Parameter(torch.empty(n_heads, input_dim))
        nn.init.normal_(self.queries, mean=0.0, std=0.02)
        self.scale = input_dim**-0.5
        self.proj = nn.Linear(n_heads * 2 * input_dim, input_dim)
        self.norm = nn.LayerNorm(input_dim)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        scores = torch.einsum("btd,hd->bht", x, self.queries) * self.scale
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1) == 0, -1e4)
        w = F.softmax(scores, dim=-1)

        mean = torch.einsum("bht,btd->bhd", w, x)
        diff = x.unsqueeze(1) - mean.unsqueeze(2)
        var = torch.einsum("bht,bhtd->bhd", w, diff**2)
        std = var.clamp(min=1e-5).sqrt()

        stats = torch.cat([mean, std], dim=-1).flatten(1)
        return self.norm(self.proj(stats))


class WavLMSER_V4min(nn.Module):
    def __init__(
        self,
        model_name_or_path: str,
        online_fallback: str,
        num_classes: int,
        freeze_layers: int = 8,
        d_model: int = 512,
        n_heads_tfm: int = 8,
        n_layers_tfm: int = 2,
        n_heads_pool: int = 4,
        dropout_tfm: float = 0.1,
        allow_online: bool = True,
    ) -> None:
        super().__init__()
        self.wavlm = self._load_wavlm(model_name_or_path, online_fallback, allow_online)

        self.hidden_size = self.wavlm.config.hidden_size
        self.num_layers = self.wavlm.config.num_hidden_layers + 1
        print(f"  WavLM: hidden={self.hidden_size}, layers={self.num_layers}")

        self.wavlm.gradient_checkpointing_enable()
        self.wavlm.feature_extractor._freeze_parameters()

        for layer in self.wavlm.encoder.layers[:freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False

        self.layer_weights = nn.Parameter(
            torch.empty(self.num_layers).fill_(1.0 / self.num_layers)
        )

        self.ser_tfm = SERTransformerHead(
            d_in=self.hidden_size,
            d_model=d_model,
            nhead=n_heads_tfm,
            nlayers=n_layers_tfm,
            dropout=dropout_tfm,
        )
        self.pool = MultiQueryStatsPool(input_dim=d_model, n_heads=n_heads_pool)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    @staticmethod
    def _load_wavlm(
        model_name_or_path: str, online_fallback: str, allow_online: bool
    ) -> WavLMModel:
        attempts = [
            (model_name_or_path, True, "local path"),
            (online_fallback, True, "HF cache"),
        ]
        if allow_online:
            attempts.append((online_fallback, False, "online fallback"))

        last_error = None
        for name, local_only, label in attempts:
            try:
                model = WavLMModel.from_pretrained(
                    name,
                    local_files_only=local_only,
                    output_hidden_states=True,
                )
                print(f"  WavLM loaded from {label}: {name}")
                return model
            except Exception as exc:
                print(f"  [Warn] WavLM load failed from {label}: {name}")
                print(f"         {type(exc).__name__}: {exc}")
                last_error = exc

        raise RuntimeError("Could not load WavLM model.") from last_error

    def _downsample_mask(
        self, attention_mask: torch.Tensor, target_len: int
    ) -> torch.Tensor:
        input_lengths = attention_mask.sum(dim=1).long()
        output_lengths = self.wavlm._get_feat_extract_output_lengths(input_lengths)
        new_mask = torch.zeros(
            (attention_mask.shape[0], target_len), device=attention_mask.device
        )
        for i in range(attention_mask.shape[0]):
            length = min(int(output_lengths[i].item()), target_len)
            new_mask[i, :length] = 1
        return new_mask

    def forward(
        self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        out = self.wavlm(input_values, attention_mask=attention_mask)

        weights = F.softmax(self.layer_weights, dim=0)
        feat = out.hidden_states[0] * weights[0]
        for i in range(1, len(out.hidden_states)):
            feat = feat + out.hidden_states[i] * weights[i]

        ds_mask = None
        if attention_mask is not None:
            ds_mask = self._downsample_mask(attention_mask, feat.shape[1])

        tfm_out = self.ser_tfm(feat, attention_mask=ds_mask)
        pooled = self.pool(tfm_out, mask=ds_mask)
        return self.classifier(pooled)


def resolve_checkpoint(args: argparse.Namespace, session: int) -> Path:
    explicit = getattr(args, f"s{session}_checkpoint", None)
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise FileNotFoundError(f"Explicit S{session} checkpoint not found: {path}")
        return path

    if not args.checkpoint_dir:
        raise ValueError(
            f"No checkpoint provided for S{session}. Use --checkpoint-dir or "
            f"--s{session}-checkpoint."
        )

    base = Path(args.checkpoint_dir)
    candidates = [
        base / f"session_{session}_best.pth",
        base / f"session{session}_best.pth",
        base / f"session_{session}" / f"session_{session}_best.pth",
        base / f"session{session}" / f"session{session}_best.pth",
        base / f"session{session}" / f"session_{session}_best.pth",
    ]

    for path in candidates:
        if path.exists():
            return path

    tried = "\n    ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"S{session} checkpoint not found. Tried:\n    {tried}")


def load_processor(
    model_name_or_path: str, online_fallback: str, allow_online: bool
) -> Wav2Vec2FeatureExtractor:
    attempts = [
        (model_name_or_path, True, "local path"),
        (online_fallback, True, "HF cache"),
    ]
    if allow_online:
        attempts.append((online_fallback, False, "online fallback"))

    last_error = None
    for name, local_only, label in attempts:
        try:
            processor = Wav2Vec2FeatureExtractor.from_pretrained(
                name, local_files_only=local_only
            )
            print(f"Feature extractor loaded from {label}: {name}")
            return processor
        except Exception as exc:
            print(f"[Warn] feature extractor load failed from {label}: {name}")
            print(f"       {type(exc).__name__}: {exc}")
            last_error = exc

    raise RuntimeError("Could not load feature extractor.") from last_error


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    crop_mode: str,
    amp: bool,
) -> dict:
    model.eval()

    all_preds = []
    all_labels = []
    all_utt_ids = []
    all_durations = []
    long_count = 0
    criterion = nn.CrossEntropyLoss()
    ce_sum = 0.0
    n_samples = 0

    for batch in tqdm(loader, desc=f"Eval {crop_mode}", leave=False):
        inputs = batch["input_values"].to(device, non_blocking=True)
        masks = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        n_crops = batch["n_crops"].tolist()

        with autocast(enabled=amp):
            crop_logits = model(inputs, attention_mask=masks)

        offset = 0
        sample_logits = []
        for count in n_crops:
            logits_i = crop_logits[offset : offset + count].float().mean(dim=0)
            sample_logits.append(logits_i)
            offset += count

        logits = torch.stack(sample_logits, dim=0)
        loss = criterion(logits, labels)
        preds = logits.argmax(dim=-1)

        ce_sum += loss.item() * labels.shape[0]
        n_samples += labels.shape[0]
        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
        all_utt_ids.extend(batch["utt_ids"])
        all_durations.extend(batch["durations"].numpy().tolist())
        long_count += sum(1 for count in n_crops if count > 1)

    wa = accuracy_score(all_labels, all_preds)
    ua = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    wf1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    per_class_recall = recall_score(
        all_labels, all_preds, average=None, labels=list(range(len(CLASSES))), zero_division=0
    )

    return {
        "ce": ce_sum / max(1, n_samples),
        "wa": wa,
        "ua": ua,
        "wf1": wf1,
        "preds": all_preds,
        "labels": all_labels,
        "utt_ids": all_utt_ids,
        "durations": all_durations,
        "long_count": long_count,
        "per_class_recall": {
            cls: float(per_class_recall[i]) for i, cls in enumerate(CLASSES)
        },
        "classification_report": classification_report(
            all_labels, all_preds, target_names=CLASSES, digits=4, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(all_labels, all_preds).tolist(),
    }


def save_predictions(path: Path, result: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("utt_id,duration_sec,label,pred\n")
        for utt_id, dur, label, pred in zip(
            result["utt_ids"], result["durations"], result["labels"], result["preds"]
        ):
            f.write(f"{utt_id},{dur:.4f},{CLASSES[label]},{CLASSES[pred]}\n")


def print_result(session: int, name: str, result: dict) -> None:
    print(
        f"  S{session} {name:>12s}: "
        f"CE={result['ce']:.4f}  WA={result['wa']:.4f}  "
        f"UA={result['ua']:.4f}  WF1={result['wf1']:.4f}"
    )
    recalls = "  ".join(
        f"{cls}={result['per_class_recall'][cls]:.4f}" for cls in CLASSES
    )
    print(f"       recall: {recalls}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Eval-only single-crop vs 3-crop for IEMOCAP WavLM checkpoints."
    )
    parser.add_argument("--iemocap-root", default="IEMOCAP_full_release")
    parser.add_argument("--wavlm-path", default="./wavlm_large_local")
    parser.add_argument("--online-fallback", default="microsoft/wavlm-large")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--s4-checkpoint", default=None)
    parser.add_argument("--s5-checkpoint", default=None)
    parser.add_argument("--sessions", nargs="+", type=int, default=[4, 5])
    parser.add_argument("--output-dir", default="Output/eval_3crop_only")
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--max-duration", type=float, default=7.0)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze-layers", type=int, default=8)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-heads-tfm", type=int, default=8)
    parser.add_argument("--n-layers-tfm", type=int, default=2)
    parser.add_argument("--n-heads-pool", type=int, default=4)
    parser.add_argument("--dropout-tfm", type=float, default=0.1)
    parser.add_argument("--full-set", action="store_true", help="Use scripted + improvised.")
    parser.add_argument(
        "--no-online",
        action="store_true",
        help="Do not try online fallback; use local path or existing HF cache only.",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable CUDA autocast during evaluation.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    allow_online = not args.no_online

    print("=" * 72)
    print("Eval-only 3-crop test for WavLM-Large V4-minimal on IEMOCAP")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU   : {torch.cuda.get_device_name(0)}")
        print(f"VRAM  : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"Sessions      : {args.sessions}")
    print(f"max_duration  : {args.max_duration}s")
    print(f"checkpoint_dir: {args.checkpoint_dir}")
    print("=" * 72)

    iemocap_root = Path(args.iemocap_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = parse_iemocap(iemocap_root, improvised_only=not args.full_set)
    subset = "full" if args.full_set else "improvised-only"
    print(f"Parsed {len(records)} utterances ({subset}, 4-class)")
    print(f"Distribution: {dict(Counter(r['emo_mapped'] for r in records))}")

    processor = load_processor(args.wavlm_path, args.online_fallback, allow_online)

    print("\nPre-loading audio...")
    audio_cache = preload_audio(records, args.sr)
    total_mb = sum(w.nbytes for w in audio_cache.values()) / 1024 / 1024
    print(f"Cached {len(audio_cache)} files, {total_mb:.0f} MB")

    summary = {}
    for session in args.sessions:
        ckpt_path = resolve_checkpoint(args, session)
        session_records = [r for r in records if r["session"] == session]
        print("\n" + "=" * 72)
        print(f"Session {session}")
        print(f"Checkpoint: {ckpt_path}")
        print(f"Val samples: {len(session_records)}")
        print(f"Val dist   : {dict(Counter(r['emo_mapped'] for r in session_records))}")

        model = WavLMSER_V4min(
            model_name_or_path=args.wavlm_path,
            online_fallback=args.online_fallback,
            num_classes=len(CLASSES),
            freeze_layers=args.freeze_layers,
            d_model=args.d_model,
            n_heads_tfm=args.n_heads_tfm,
            n_layers_tfm=args.n_layers_tfm,
            n_heads_pool=args.n_heads_pool,
            dropout_tfm=args.dropout_tfm,
            allow_online=allow_online,
        ).to(device)

        state = torch.load(ckpt_path, map_location=device)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print("[Warn] checkpoint key mismatch:")
            print(f"  missing   : {missing}")
            print(f"  unexpected: {unexpected}")
        model.eval()

        session_summary = {}
        for crop_mode in ["center", "three"]:
            dataset = IEMOCAPEvalDataset(
                records=session_records,
                audio_cache=audio_cache,
                processor=processor,
                sr=args.sr,
                max_duration=args.max_duration,
                crop_mode=crop_mode,
            )
            loader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=device.type == "cuda",
                collate_fn=collate_eval,
            )

            result = evaluate(model, loader, device, crop_mode, amp)
            session_summary[crop_mode] = {
                k: v
                for k, v in result.items()
                if k
                not in {
                    "preds",
                    "labels",
                    "utt_ids",
                    "durations",
                    "classification_report",
                }
            }
            print_result(session, crop_mode, result)

            pred_path = out_dir / f"session_{session}_{crop_mode}_predictions.csv"
            save_predictions(pred_path, result)
            report_path = out_dir / f"session_{session}_{crop_mode}_report.txt"
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(result["classification_report"])
                f.write("\n\nconfusion_matrix:\n")
                f.write(np.array(result["confusion_matrix"]).__repr__())
                f.write("\n")

        center = session_summary["center"]
        three = session_summary["three"]
        print("\nDelta (three - center):")
        print(
            f"  WA={three['wa'] - center['wa']:+.4f}  "
            f"UA={three['ua'] - center['ua']:+.4f}  "
            f"WF1={three['wf1'] - center['wf1']:+.4f}"
        )
        if session in ORIGINAL_BASELINE:
            base = ORIGINAL_BASELINE[session]
            print(
                "Original logged baseline: "
                f"WA={base['wa']:.4f}  UA={base['ua']:.4f}"
            )
            print(
                "Delta (three - logged baseline): "
                f"WA={three['wa'] - base['wa']:+.4f}  "
                f"UA={three['ua'] - base['ua']:+.4f}"
            )

        summary[str(session)] = session_summary

        del model
        torch.cuda.empty_cache()
        gc.collect()

    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print("Done.")
    print(f"Outputs: {out_dir}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
