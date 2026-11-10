"""Write explicit, versioned starting configurations (not optimized settings)."""
from copy import deepcopy
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "configs"
OUT.mkdir(exist_ok=True)
for dataset in ("crema", "iemocap"):
    for name in ("v0", "v1", "v1_ft", "a0", "a0_ft", "a1_frozen", "a1"):
        visual = name.startswith("v")
        frozen = name in ("v0", "v1", "a0", "a1_frozen")
        variant = name[:2]
        cfg = {
            "schema_version": 1, "experiment_name": f"{dataset}_{name}", "dataset": dataset, "seed": 2026,
            "model": {
                "branch": "visual" if visual else "audio", "variant": variant,
                "pretrained_name": "openai/clip-vit-base-patch16" if visual else "microsoft/wavlm-large",
                "revision": "57c216476eefef5ab752ec549e440a49ae4ae5f3" if visual else "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c",
                "freeze_backbone": frozen, "unfreeze_last_n": 0 if frozen else (2 if visual else 16),
                "temporal_dim": 512, "temporal_layers": 2, "temporal_heads": 8,
                "pooling_queries": 4, "position_scale": 10.0, "dropout": 0.2, "sample_rate": 16000,
            },
            "training": {
                "batch_size": 8 if visual and frozen else (4 if frozen else 2),
                "accumulation_steps": 4 if visual and frozen else (8 if frozen else 16),
                "epochs": 30, "patience": 8, "num_workers": 0,
                "backbone_lr": 5e-6 if visual else 1e-5, "head_lr": 1e-4, "layer_mix_lr": 1e-3,
                "weight_decay": 1e-3, "warmup_fraction": 0.1, "label_smoothing": 0.1,
                "gradient_clip": 1.0, "precision": "bf16", "selection_metric": "uar",
            },
        }
        path = OUT / f"{dataset}_{name}.json"
        path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print(path.name)
