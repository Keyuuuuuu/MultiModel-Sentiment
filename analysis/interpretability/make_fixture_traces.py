"""Generate a clearly marked CPU instrumentation fixture, never a SER result."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import CLIPVisionConfig, CLIPVisionModel, WavLMConfig, WavLMModel
from avemotion.models import build_model

from .trace_recorder import capture_branch, replay_view, canonical


def generate(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        audio_backbone = WavLMModel(WavLMConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=3,
            num_attention_heads=2, conv_dim=(8, 8), conv_kernel=(10, 3), conv_stride=(10, 4),
            num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=2, feat_extract_norm="layer",
            do_stable_layer_norm=True, apply_spec_augment=False, num_buckets=16, max_bucket_distance=32))
        visual_backbone = CLIPVisionModel(CLIPVisionConfig(hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, image_size=224, patch_size=112))
        summary = {}
        for branch, backbone in (("audio", audio_backbone), ("visual", visual_backbone)):
            config = dict(branch=branch, variant="a0" if branch == "audio" else "v1",
                freeze_backbone=True, unfreeze_last_n=0, temporal_dim=16, temporal_heads=2, temporal_layers=1)
            model = build_model(config, 6, backbone=backbone)
            batch = dict(ids=["SYNTHETIC_FIXTURE_ONLY"], labels=torch.tensor([0]))
            if branch == "audio":
                batch.update(audio=torch.randn(1, 1600), audio_mask=torch.ones(1, 1600, dtype=torch.bool))
            else:
                batch.update(frames=torch.randn(1, 3, 3, 224, 224), frame_mask=torch.ones(1, 3, dtype=torch.bool),
                             frame_times_s=torch.tensor([[0., .04, .08]]))
            context = dict(trace_id=f"TRACE-FIXTURE-{branch}", origin="synthetic_fixture", partition="train",
                sample_ids=batch["ids"], windows=[dict(start_s=0., end_s=.1, mode="full_clip")],
                weights="random_tiny_HF_not_C010_V004_checkpoint", input="generated_random_tensor_not_CREMA_media")
            capture_branch(model, batch, branch, context, directory / branch)
            summary[branch] = replay_view(directory / branch, batch["ids"][0])
    (directory / "replay_summary.json").write_bytes(canonical(summary) + b"\n")
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5))
    for row, (branch, view) in enumerate(summary.items()):
        axes[row, 0].plot(view["relative_anchor_times_s"], view["sequence_rms"], "o-", ms=3)
        axes[row, 0].set(xlabel="Relative anchor time (s)", ylabel="Sequence activation RMS",
                         title=f"{branch}: observed contextual sequence; not contribution")
        axes[row, 0].set_ylim(0, max(1.05, max(view["sequence_rms"]) * 1.1))
        axes[row, 1].bar(view["classes"], view["probabilities"], color="#4379a6")
        axes[row, 1].set(ylim=(0, 1), ylabel="Saved full-clip probability",
                         title="One full-clip output; no per-time prediction")
        for ax in axes[row]: ax.grid(axis="y", alpha=.2)
    fig.suptitle("INSTRUMENTATION FIXTURE ONLY | synthetic inputs + random tiny HF weights\n"
                 "Exact saved-tensor replay; no trained-parent or causal explanation result", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .9))
    fig.savefig(directory / "fixture_replay.png", dpi=140)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    generate(args.output)
    print(json.dumps(dict(origin="synthetic_fixture", output=str(Path(args.output).resolve()),
                          trained_parent_evidence=False)))
