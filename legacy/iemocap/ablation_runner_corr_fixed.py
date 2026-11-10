"""
IEMOCAP LOSO structure ablation runner

Runs two 5-fold configs:
  1. base-ls015: original stats pooling baseline
  2. corr-ls015: stats pooling + lightweight correlation pooling fusion

Usage, from /root/autodl-tmp/SER/:
  TRANSFORMERS_OFFLINE=1 python ablation_runner_corr_fixed.py

Fixed settings:
  max_duration=7s / batch=24 / accum=7 / no sampler / no 3-crop
"""

import os, re, gc, json, random, math, time
import warnings
warnings.filterwarnings("ignore")

# Must be set before importing transformers.
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512")

import numpy as np
import pandas as pd
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from datetime import datetime
from collections import Counter
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    recall_score,
    f1_score,
)
from transformers import (
    Wav2Vec2FeatureExtractor,
    WavLMModel,
    get_cosine_schedule_with_warmup,
)
from tqdm.auto import tqdm


# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
WAVLM_LOCAL = (
    "/root/.cache/huggingface/hub/models--microsoft--wavlm-large"
    "/snapshots/c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c"
)
IEMOCAP_ROOT = Path("/root/autodl-tmp/SER/IEMOCAP_full_release")
OUTPUT_BASE = Path(
    "/root/autodl-tmp/SER/Output/ablation_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
)


# ──────────────────────────────────────────────
# Ablation configs
# ──────────────────────────────────────────────
ABLATION_CONFIGS = [
    # True baseline: original MultiQueryStatsPool only.
    dict(
        name="base-ls015",
        freeze_layers=8,
        backbone_lr=1e-5,
        label_smoothing=0.15,
        accum_steps=7,
        use_corr_pool=False,
    ),
    # New structure: stats pool + corr pool fusion.
    dict(
        name="corr-ls015",
        freeze_layers=8,
        backbone_lr=1e-5,
        label_smoothing=0.15,
        accum_steps=7,
        use_corr_pool=True,
    ),
]

# Each checkpoint is roughly 1.3 GB. Set False to keep metrics only.
KEEP_CHECKPOINTS = True


# ──────────────────────────────────────────────
# Shared hyperparameters
# ──────────────────────────────────────────────
BASE_CONFIG = dict(
    sr=16000,
    max_duration=7.0,
    batch_size=24,
    accum_steps=7,
    num_workers=8,
    num_epochs=30,
    patience=8,
    lr=1e-4,
    transformer_lr=5e-5,
    weight_lr=1e-3,
    weight_decay=1e-3,
    warmup_ratio=0.1,
    clip_grad=1.0,
    d_model=512,
    n_heads_tfm=8,
    n_layers_tfm=2,
    n_heads_pool=4,
    dropout_tfm=0.1,
    seed=42,
)

EMO_MAP = {"ang": "ang", "hap": "hap", "exc": "hap", "sad": "sad", "neu": "neu"}
CLASSES = ["ang", "hap", "neu", "sad"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ──────────────────────────────────────────────
# Data parsing
# ──────────────────────────────────────────────
def parse_iemocap(root, improvised_only=True):
    pat = re.compile(
        r"\[(\d+\.\d+)\s*-\s*(\d+\.\d+)\]\s+(\S+)\s+(\S+)\s+\[(.+?)\]"
    )
    records = []
    for sess in range(1, 6):
        emo_dir = root / f"Session{sess}" / "dialog" / "EmoEvaluation"
        for txt in sorted(emo_dir.glob("Ses*.txt")):
            if improvised_only and "script" in txt.name:
                continue
            for line in open(txt):
                m = pat.match(line.strip())
                if not m:
                    continue
                _, _, utt_id, emo, _ = m.groups()
                if emo not in EMO_MAP:
                    continue
                dialog_id = "_".join(utt_id.split("_")[:-1])
                wav_path = str(
                    root
                    / f"Session{sess}"
                    / "sentences"
                    / "wav"
                    / dialog_id
                    / f"{utt_id}.wav"
                )
                records.append(
                    {
                        "session": sess,
                        "utt_id": utt_id,
                        "label": CLASS_TO_IDX[EMO_MAP[emo]],
                        "wav_path": wav_path,
                    }
                )

    df = pd.DataFrame(records)
    print(f"  Parsed {len(df)} utterances (improvised-only, 4-class)")
    dist = dict(Counter(CLASSES[r] for r in df["label"]))
    print(f"  Distribution: {dist}")
    return df


AUDIO_CACHE = {}


def preload_audio(df, sr=16000):
    print(f"Pre-loading {len(df)} audio files into RAM...")
    for path in tqdm(df["wav_path"].unique(), desc="Caching", leave=False):
        if path not in AUDIO_CACHE:
            wav, _ = librosa.load(path, sr=sr)
            AUDIO_CACHE[path] = wav.astype(np.float32)
    mb = sum(w.nbytes for w in AUDIO_CACHE.values()) / 1024 / 1024
    print(f"  Cached {len(AUDIO_CACHE)} files, {mb:.0f} MB")


# ──────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────
class IEMOCAPDataset(Dataset):
    def __init__(self, df, processor, sr=16000, duration=7.0, augment=False):
        self.df = df.reset_index(drop=True)
        self.processor = processor
        self.sr = sr
        self.target_len = int(sr * duration)
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        wav = AUDIO_CACHE[row["wav_path"]].copy()

        if len(wav) > self.target_len:
            start = (
                np.random.randint(0, len(wav) - self.target_len)
                if self.augment
                else (len(wav) - self.target_len) // 2
            )
            wav = wav[start : start + self.target_len]

        if self.augment:
            if np.random.random() < 0.3:
                wav = wav + 0.005 * np.random.randn(len(wav)).astype(np.float32)
            if np.random.random() < 0.4:
                wav = np.clip(wav * np.random.uniform(0.7, 1.3), -1.0, 1.0)
            if np.random.random() < 0.3:
                ml = np.random.randint(int(self.sr * 0.05), int(self.sr * 0.3))
                ms = np.random.randint(0, max(1, len(wav) - ml))
                wav[ms : ms + ml] = 0.0

        inputs = self.processor(
            wav,
            sampling_rate=self.sr,
            return_tensors="pt",
            padding="max_length",
            max_length=self.target_len,
            truncation=True,
            return_attention_mask=True,
        )
        return {
            "input_values": inputs.input_values.squeeze(0),
            "attention_mask": inputs.attention_mask.squeeze(0),
            "labels": torch.tensor(row["label"], dtype=torch.long),
        }


def collate_fn(batch):
    return {
        "input_values": torch.stack([b["input_values"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
    }


# ──────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        pe = torch.zeros(1, max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
        )
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]


class SERTransformerHead(nn.Module):
    def __init__(self, d_in=1024, d_model=512, nhead=8, nlayers=2, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(d_in, d_model)
        self.pos = PositionalEncoding(d_model)
        self.norm_in = nn.LayerNorm(d_model)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=nlayers)

    def forward(self, x, attention_mask=None):
        x = self.norm_in(self.pos(self.proj(x)))
        kpm = (attention_mask == 0) if attention_mask is not None else None
        return self.encoder(x, src_key_padding_mask=kpm)


class MultiQueryStatsPool(nn.Module):
    def __init__(self, input_dim, n_heads=4):
        super().__init__()
        self.queries = nn.Parameter(torch.empty(n_heads, input_dim))
        nn.init.normal_(self.queries, std=0.02)
        self.scale = input_dim**-0.5
        self.proj = nn.Linear(n_heads * 2 * input_dim, input_dim)
        self.norm = nn.LayerNorm(input_dim)

    def forward(self, x, mask=None):
        scores = torch.einsum("btd,hd->bht", x, self.queries) * self.scale
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1) == 0, -1e4)
        w = F.softmax(scores, dim=-1)
        mean = torch.einsum("bht,btd->bhd", w, x)
        diff = x.unsqueeze(1) - mean.unsqueeze(2)
        std = torch.einsum("bht,bhtd->bhd", w, diff**2).clamp(1e-5).sqrt()
        return self.norm(self.proj(torch.cat([mean, std], dim=-1).flatten(1)))


class LowRankCorrPool(nn.Module):
    """
    Lightweight second-order pooling.

    Input:  (B, T, d_model)
    Output: (B, out_dim)
    """
    def __init__(self, d_model, proj_dim=128, out_dim=256, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(d_model, proj_dim)
        self.att_fc = nn.Linear(proj_dim, 1)
        self.out = nn.Sequential(
            nn.Linear(proj_dim * 3, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x, mask=None):
        z = torch.tanh(self.proj(x))

        scores = self.att_fc(z)
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(-1) == 0, -1e4)
        att = torch.softmax(scores, dim=1)

        mu = (att * z).sum(1)
        var = (att * (z - mu.unsqueeze(1)).pow(2)).sum(1)
        sigma = (var + 1e-8).sqrt()

        feat = torch.cat([mu, sigma, mu * sigma], dim=-1)
        return self.out(feat)


class WavLMSER_V4min(nn.Module):
    def __init__(
        self,
        num_classes,
        freeze_layers=8,
        d_model=512,
        n_heads_tfm=8,
        n_layers_tfm=2,
        n_heads_pool=4,
        dropout_tfm=0.1,
        use_corr_pool=False,
    ):
        super().__init__()
        self.use_corr_pool = use_corr_pool

        self.wavlm = WavLMModel.from_pretrained(
            WAVLM_LOCAL,
            local_files_only=True,
            output_hidden_states=True,
        )
        self.hidden_size = self.wavlm.config.hidden_size
        self.num_layers = self.wavlm.config.num_hidden_layers + 1
        print(f"  WavLM: hidden={self.hidden_size}, layers={self.num_layers}")

        self.wavlm.gradient_checkpointing_enable()

        def _grad_hook(module, inp, out):
            if isinstance(out, tuple):
                out[0].requires_grad_(True)
            else:
                out.requires_grad_(True)

        self.wavlm.feature_projection.register_forward_hook(_grad_hook)

        self.wavlm.feature_extractor._freeze_parameters()
        for layer in self.wavlm.encoder.layers[:freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False

        self.layer_weights = nn.Parameter(
            torch.empty(self.num_layers).fill_(1.0 / self.num_layers)
        )
        self.ser_tfm = SERTransformerHead(
            self.hidden_size,
            d_model,
            n_heads_tfm,
            n_layers_tfm,
            dropout_tfm,
        )

        self.pool = MultiQueryStatsPool(d_model, n_heads_pool)

        if self.use_corr_pool:
            self.corr_pool = LowRankCorrPool(
                d_model,
                proj_dim=128,
                out_dim=256,
                dropout=0.1,
            )
            self.fusion = nn.Sequential(
                nn.Linear(d_model + 256, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(0.1),
            )
        else:
            self.corr_pool = None
            self.fusion = None

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

        print(f"  use_corr_pool={self.use_corr_pool}")
        print(
            "  pool="
            f"{self.pool.__class__.__name__}, "
            "corr_pool="
            f"{self.corr_pool.__class__.__name__ if self.corr_pool else None}"
        )

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(
            f"  Trainable: {trainable/1e6:.1f}M / {total/1e6:.1f}M "
            f"({100*trainable/total:.1f}%)"
        )

    def _downsample_mask(self, attention_mask, target_len):
        lengths = self.wavlm._get_feat_extract_output_lengths(
            attention_mask.sum(1).long()
        )
        B = attention_mask.shape[0]
        mask = torch.zeros((B, target_len), device=attention_mask.device)
        for i in range(B):
            mask[i, : min(int(lengths[i].item()), target_len)] = 1
        return mask

    def forward(self, input_values, attention_mask=None):
        out = self.wavlm(input_values, attention_mask=attention_mask)
        w = F.softmax(self.layer_weights, dim=0)
        feat = sum(out.hidden_states[i] * w[i] for i in range(len(out.hidden_states)))
        ds = (
            self._downsample_mask(attention_mask, feat.shape[1])
            if attention_mask is not None
            else None
        )

        tfm_out = self.ser_tfm(feat, ds)
        pooled = self.pool(tfm_out, mask=ds)

        if self.use_corr_pool:
            corr = self.corr_pool(tfm_out, mask=ds)
            pooled = self.fusion(torch.cat([pooled, corr], dim=-1))

        return self.classifier(pooled)

    def get_param_groups(self, lr_head, lr_backbone, lr_tfm, lr_weight):
        groups = [
            {
                "params": [p for p in self.wavlm.parameters() if p.requires_grad],
                "lr": lr_backbone,
            },
            {"params": [self.layer_weights], "lr": lr_weight},
            {"params": self.ser_tfm.parameters(), "lr": lr_tfm},
            {"params": self.pool.parameters(), "lr": lr_head},
        ]

        if self.use_corr_pool:
            groups.extend(
                [
                    {"params": self.corr_pool.parameters(), "lr": lr_head},
                    {"params": self.fusion.parameters(), "lr": lr_head},
                ]
            )

        groups.append({"params": self.classifier.parameters(), "lr": lr_head})
        return groups


# ──────────────────────────────────────────────
# Eval
# ──────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, ce_crit, device):
    model.eval()
    total_ce = 0.0
    preds, labels = [], []

    for batch in loader:
        iv = batch["input_values"].to(device, non_blocking=True)
        am = batch["attention_mask"].to(device, non_blocking=True)
        lbl = batch["labels"].to(device, non_blocking=True)

        with autocast():
            logits = model(iv, attention_mask=am)
            total_ce += ce_crit(logits, lbl).item()

        preds.extend(logits.argmax(1).cpu().numpy())
        labels.extend(lbl.cpu().numpy())

    wa = accuracy_score(labels, preds)
    ua = recall_score(labels, preds, average="macro", zero_division=0)
    wf1 = f1_score(labels, preds, average="weighted", zero_division=0)

    report = classification_report(
        labels,
        preds,
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )
    per_recall = {c: report[c]["recall"] for c in CLASSES}

    return dict(
        ce=total_ce / len(loader),
        wa=wa,
        ua=ua,
        wf1=wf1,
        preds=preds,
        labels=labels,
        per_recall=per_recall,
    )


# ──────────────────────────────────────────────
# Train one fold
# ──────────────────────────────────────────────
def train_one_fold(val_session, train_df, val_df, processor, cfg, out_dir, device):
    set_seed(cfg["seed"])

    train_ds = IEMOCAPDataset(
        train_df,
        processor,
        cfg["sr"],
        cfg["max_duration"],
        augment=True,
    )
    val_ds = IEMOCAPDataset(
        val_df,
        processor,
        cfg["sr"],
        cfg["max_duration"],
        augment=False,
    )

    loader_kw = dict(
        collate_fn=collate_fn,
        num_workers=cfg["num_workers"],
        pin_memory=True,
        persistent_workers=cfg["num_workers"] > 0,
        prefetch_factor=4 if cfg["num_workers"] > 0 else None,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        **loader_kw,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["batch_size"],
        shuffle=False,
        **loader_kw,
    )

    model = WavLMSER_V4min(
        num_classes=len(CLASSES),
        freeze_layers=cfg["freeze_layers"],
        d_model=cfg["d_model"],
        n_heads_tfm=cfg["n_heads_tfm"],
        n_layers_tfm=cfg["n_layers_tfm"],
        n_heads_pool=cfg["n_heads_pool"],
        dropout_tfm=cfg["dropout_tfm"],
        use_corr_pool=cfg.get("use_corr_pool", False),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.get_param_groups(
            lr_head=cfg["lr"],
            lr_backbone=cfg["backbone_lr"],
            lr_tfm=cfg["transformer_lr"],
            lr_weight=cfg["weight_lr"],
        ),
        weight_decay=cfg["weight_decay"],
    )

    steps_per_epoch = math.ceil(len(train_loader) / cfg["accum_steps"])
    total_steps = steps_per_epoch * cfg["num_epochs"]
    warmup_steps = int(total_steps * cfg["warmup_ratio"])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    ce_criterion = nn.CrossEntropyLoss()
    scaler = GradScaler()

    best_ua = -1.0
    best_wa = -1.0
    best_epoch = 0
    no_improve = 0
    best_path = out_dir / f"session_{val_session}_best.pth"

    for epoch in range(cfg["num_epochs"]):
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()

        num_batches = len(train_loader)
        remainder = num_batches % cfg["accum_steps"]
        last_start = num_batches - remainder if remainder else num_batches

        pbar = tqdm(
            enumerate(train_loader),
            total=num_batches,
            desc=f"S{val_session} Ep{epoch+1:02d}",
            leave=False,
        )

        for step, batch in pbar:
            iv = batch["input_values"].to(device, non_blocking=True)
            am = batch["attention_mask"].to(device, non_blocking=True)
            lbl = batch["labels"].to(device, non_blocking=True)

            denom = (
                remainder
                if (remainder and step >= last_start)
                else cfg["accum_steps"]
            )

            with autocast():
                logits = model(iv, attention_mask=am)
                loss = criterion(logits, lbl) / denom

            scaler.scale(loss).backward()
            train_loss += loss.item() * denom

            is_accum = (step + 1) % cfg["accum_steps"] == 0
            is_last = (step + 1) == num_batches
            if is_accum or is_last:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad"])
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            pbar.set_postfix({"loss": f"{loss.item()*denom:.4f}"})

        avg_loss = train_loss / len(train_loader)
        val_res = evaluate(model, val_loader, ce_criterion, device)
        cur_lr = optimizer.param_groups[0]["lr"]

        saved = ""
        eps = 1e-6
        is_better = (val_res["ua"] > best_ua + eps) or (
            abs(val_res["ua"] - best_ua) <= eps and val_res["wa"] > best_wa
        )
        if is_better:
            best_ua = val_res["ua"]
            best_wa = val_res["wa"]
            best_epoch = epoch + 1
            no_improve = 0
            torch.save(model.state_dict(), best_path)
            saved = "  ★"
        else:
            no_improve += 1

        print(
            f"  Ep {epoch+1:02d} | T-Loss: {avg_loss:.4f} | "
            f"V-CE: {val_res['ce']:.4f}  WA: {val_res['wa']:.4f}  "
            f"UA: {val_res['ua']:.4f}  WF1: {val_res['wf1']:.4f} | "
            f"LR: {cur_lr:.2e}{saved}"
        )

        if no_improve >= cfg["patience"]:
            print(f"  Early stop: best UA={best_ua:.4f} at Ep {best_epoch}")
            break

    model.load_state_dict(torch.load(best_path, map_location=device))
    final = evaluate(model, val_loader, ce_criterion, device)

    print(
        f"\n  Session {val_session}: WA={final['wa']:.4f}  "
        f"UA={final['ua']:.4f}  (Ep {best_epoch})"
    )
    print(
        classification_report(
            final["labels"],
            final["preds"],
            target_names=CLASSES,
            digits=4,
        )
    )

    if not cfg.get("keep_checkpoints", True) and best_path.exists():
        best_path.unlink()
        print("  (checkpoint deleted to save disk)")

    del model, optimizer, scaler, scheduler
    torch.cuda.empty_cache()
    gc.collect()

    return dict(
        session=val_session,
        best_epoch=best_epoch,
        WA=final["wa"],
        UA=final["ua"],
        WF1=final["wf1"],
        ang_recall=final["per_recall"]["ang"],
        hap_recall=final["per_recall"]["hap"],
        neu_recall=final["per_recall"]["neu"],
        sad_recall=final["per_recall"]["sad"],
    )


# ──────────────────────────────────────────────
# Run one config
# ──────────────────────────────────────────────
def run_config(ablation_cfg, meta, processor, device):
    cfg = {**BASE_CONFIG, **ablation_cfg, "keep_checkpoints": KEEP_CHECKPOINTS}
    name = cfg["name"]

    out_dir = OUTPUT_BASE / name
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "config.json", "w") as f:
        json.dump({k: v for k, v in cfg.items() if k != "name"}, f, indent=2)

    print("\n" + "=" * 60)
    print(f"CONFIG: {name}")
    print(
        f"  freeze_layers={cfg['freeze_layers']}  "
        f"backbone_lr={cfg['backbone_lr']}  "
        f"label_smoothing={cfg['label_smoothing']}  "
        f"use_corr_pool={cfg.get('use_corr_pool', False)}"
    )
    print("=" * 60)

    fold_rows = []

    for val_session in range(1, 6):
        train_df = meta[meta["session"] != val_session].reset_index(drop=True)
        val_df = meta[meta["session"] == val_session].reset_index(drop=True)

        print(f"\n{'='*12} LOSO: Val=Session {val_session} {'='*12}")
        print(f"  Train: {len(train_df)} | Val: {len(val_df)}")
        print(f"  Train dist: {dict(Counter(CLASSES[r] for r in train_df['label']))}")
        print(f"  Val   dist: {dict(Counter(CLASSES[r] for r in val_df['label']))}")

        row = train_one_fold(
            val_session,
            train_df,
            val_df,
            processor,
            cfg,
            out_dir,
            device,
        )
        row["config"] = name
        fold_rows.append(row)

    df_metrics = pd.DataFrame(fold_rows)[
        [
            "config",
            "session",
            "best_epoch",
            "WA",
            "UA",
            "WF1",
            "ang_recall",
            "hap_recall",
            "neu_recall",
            "sad_recall",
        ]
    ]
    df_metrics.to_csv(out_dir / "fold_metrics.csv", index=False)
    print(df_metrics.to_string(index=False))

    was = np.array([r["WA"] for r in fold_rows])
    uas = np.array([r["UA"] for r in fold_rows])
    s45_ua = np.mean([r["UA"] for r in fold_rows if r["session"] in [4, 5]])
    summary = dict(
        config=name,
        avg_WA=float(was.mean()),
        std_WA=float(was.std()),
        avg_UA=float(uas.mean()),
        std_UA=float(uas.std()),
        S4S5_avg_UA=float(s45_ua),
        avg_hap_recall=float(np.mean([r["hap_recall"] for r in fold_rows])),
        avg_ang_recall=float(np.mean([r["ang_recall"] for r in fold_rows])),
    )
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n  [{name}] Avg WA={was.mean():.4f}±{was.std():.4f}  "
        f"Avg UA={uas.mean():.4f}±{uas.std():.4f}  "
        f"S4/S5 UA={s45_ua:.4f}"
    )
    return summary


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU : {torch.cuda.get_device_name(0)}")
        print(
            f"VRAM: "
            f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB"
        )

    set_seed(BASE_CONFIG["seed"])
    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)

    print("\nLoading feature extractor...")
    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        WAVLM_LOCAL,
        local_files_only=True,
    )
    print(f"  OK, sr={processor.sampling_rate}")

    print("\nParsing IEMOCAP...")
    meta = parse_iemocap(IEMOCAP_ROOT, improvised_only=True)
    preload_audio(meta, sr=BASE_CONFIG["sr"])

    all_summaries = []
    for ablation_cfg in ABLATION_CONFIGS:
        summary = run_config(ablation_cfg, meta, processor, device)
        all_summaries.append(summary)

    print("\n" + "=" * 70)
    print("ABLATION SUMMARY")
    print("=" * 70)
    print(
        f"  {'Config':<16} {'Avg UA':>8} {'Std UA':>8} "
        f"{'S4/S5 UA':>10} {'hap_rec':>8} {'ang_rec':>8}"
    )
    for s in all_summaries:
        print(
            f"  {s['config']:<16} {s['avg_UA']:>8.4f} "
            f"{s['std_UA']:>8.4f} {s['S4S5_avg_UA']:>10.4f} "
            f"{s['avg_hap_recall']:>8.4f} {s['avg_ang_recall']:>8.4f}"
        )

    pd.DataFrame(all_summaries).to_csv(
        OUTPUT_BASE / "ablation_summary.csv",
        index=False,
    )
    print(f"\n  All outputs: {OUTPUT_BASE}")


if __name__ == "__main__":
    main()
