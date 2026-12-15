"""Run one B2 CREMA-D branch on rebuilt data. Run branches in separate CPU processes."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch
from torch import nn


FUSION_DIR = "results/CREMA-D/multimodal/ckpt6_tdqpoe_mae_crema/fold0"
CHECKPOINTS = {
    "audio": (
        "results/CREMA-D/audio/C010/A0_WavLM-Large_ft2/seed2026/fold0/"
        "R20261018-45124e47/fit/best.pt"
    ),
    "visual": "results/B2_colab/visual_crema_v3_mae_dfer/fold0/fit/best.pt",
}
ARCHIVE = "tmp/prepared_b2_pretrained.tar"


def load_audio(archive: Path, config: dict, classes: int) -> nn.Module:
    from avemotion.models import AudioBranch
    from transformers import WavLMConfig, WavLMModel

    revision = config["revision"]
    member = f"root/.cache/huggingface/hub/models--microsoft--wavlm-large/snapshots/{revision}/config.json"
    with tarfile.open(archive, "r:") as file:
        config_json = json.load(file.extractfile(member))
    # The strict trained state dict already contains all parameters. Meta avoids allocating
    # a second copy of the 1.27 GB trainable state while instantiating the exact architecture.
    with torch.device("meta"):
        return AudioBranch(config, classes, backbone=WavLMModel(WavLMConfig.from_dict(config_json)))


def load_visual(archive: Path, config: dict, classes: int) -> nn.Module:
    from avemotion.models import VisualBranch

    dependencies = [name for name in ("timm", "einops") if importlib.util.find_spec(name) is None]
    if dependencies:
        raise RuntimeError("MAE-DFER needs its recorded architecture dependencies: " + ", ".join(dependencies))
    import types

    member = "content/MAE-DFER/modeling_finetune.py"
    with tarfile.open(archive, "r:") as file:
        encoder_code = file.extractfile(member).read()
    # The repository used this exact archived MAE-DFER source. Its factory uses torch.linspace
    # and .item() during initialization, so construct it on CPU before binding trained weights.
    module = types.ModuleType("modeling_finetune")
    sys.modules[module.__name__] = module
    exec(compile(encoder_code, member, "exec"), module.__dict__)
    factory = getattr(module, config.get("mae_dfer_arch", "vit_base_dim512_no_depth_patch16_160"))
    backbone = factory(
        pretrained=False,
        num_classes=6,
        all_frames=int(config.get("mae_frames", 16)),
        tubelet_size=int(config.get("tubelet_size", 2)),
        depth=int(config.get("mae_depth", 16)),
        attn_type=config.get("attn_type", "local_global"),
        lg_region_size=tuple(config.get("lg_region_size", (2, 5, 10))),
        lg_classify_token_type=config.get("lg_classify_token_type", "region"),
        keep_temporal_dim=False,
    )
    backbone.head = nn.Identity()
    return VisualBranch(config, classes, backbone=backbone)


def input_batch(path: Path, branch: str) -> dict[str, torch.Tensor]:
    from avemotion.datasets import CLIP_MEAN, CLIP_STD

    with np.load(path, allow_pickle=False) as data:
        if branch == "audio":
            waveform = data["audio"].astype(np.float32)
            if int(data["sample_rate"]) != 16000:
                raise ValueError("WavLM requires 16 kHz input.")
            audio = torch.from_numpy((waveform - waveform.mean()) / np.sqrt(waveform.var() + 1e-7))[None, :]
            return {"audio": audio, "audio_mask": torch.ones_like(audio, dtype=torch.bool)}
        pixels = torch.from_numpy(data["frames"]).permute(0, 3, 1, 2).float() / 255
        mean = torch.tensor(CLIP_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(CLIP_STD).view(1, 3, 1, 1)
        return {
            "frames": ((pixels - mean) / std)[None, :],
            "frame_mask": torch.from_numpy(data["frame_mask"])[None, :],
            "frame_times_s": torch.from_numpy(data["frame_times_s"])[None, :],
        }


def run_case(
    repo: Path, model: nn.Module, branch: str, cache: dict,
    cache_path: Path, inputs: Path, output_file: Path, include_windows: bool,
) -> None:
    receipt = json.loads((inputs / "input_receipt.json").read_text(encoding="utf-8"))
    if receipt["split"] != "fold0_val":
        raise ValueError("B2 raw replay accepts Fold 0 validation inputs.")
    index = cache["val"]["sample_ids"].index(receipt["sample_id"])
    logit_key = "logits_a" if branch == "audio" else "logits_v"
    embed_key = "backbone_a" if branch == "audio" else "backbone_v"
    reference_logit = cache["val"][logit_key][index].float().clone()
    reference_embed = cache["val"][embed_key][index].float().clone()
    classes = cache["classes"]

    full = {
        "path": receipt["full_window_path"],
        "source_start_s": 0.0,
        "source_end_s": receipt["preparation"]["crop_duration_s"],
        "sha256": receipt["rebuilt_npz_sha256"],
    }
    sections = [full, *receipt["windows"]] if include_windows else [full]
    rendered = []
    for section in sections:
        input_path = inputs / section["path"]
        with input_path.open("rb") as prepared:
            if hashlib.file_digest(prepared, "sha256").hexdigest() != section["sha256"]:
                raise ValueError(f"Prepared input has changed: {input_path}.")
        with torch.inference_mode():
            out = model(input_batch(input_path, branch))
        logits = out["logits"][0].float()
        embed = out["backbone_embed"][0].float()
        prob = logits.softmax(-1)
        result = {
            "start_s": section["source_start_s"],
            "end_s": section["source_end_s"],
            "input_path": section["path"],
            "logits": logits.tolist(),
            "probabilities": prob.tolist(),
            "backbone_embed": embed.tolist(),
            "sequence_shape": list(out["sequence"][0].shape),
        }
        if section is full:
            reference_prob = reference_logit.softmax(-1)
            result["reference_cache"] = {
                "path": str(cache_path.relative_to(repo).as_posix()),
                "split": "val",
                "index": index,
                "probabilities": reference_prob.tolist(),
                "max_abs_probability_delta": float((prob - reference_prob).abs().max()),
                "max_abs_logit_delta": float((logits - reference_logit).abs().max()),
                "max_abs_embedding_delta": float((embed - reference_embed).abs().max()),
                "same_predicted_class": int(prob.argmax()) == int(reference_prob.argmax()),
            }
        rendered.append(result)
        print(f"{branch} {section['path']}: {classes[int(prob.argmax())]} ({float(prob.max()):.4f})", flush=True)

    output = {
        "sample_id": receipt["sample_id"],
        "split": "fold0_val",
        "classes": classes,
        "branch": branch,
        "checkpoint": CHECKPOINTS[branch],
        "preparation": {
            "full_input_matches_original_npz_sha256": receipt["exact_npz_sha256_match"],
            "rebuilt_npz_sha256": receipt["rebuilt_npz_sha256"],
        },
        "precision": "cpu_fp32",
        "full": rendered[0],
        "windows": rendered[1:],
        "window_note": (
            "Independent 1 s clipped contexts with newly sampled visual frames; "
            "different from the validation full utterance metric and not per-frame attribution."
        ),
    }
    output_file.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--case-dir", type=Path, action="append",
                        help="A directory containing inputs, with one fresh branch result written beside them.")
    parser.add_argument("--branch", choices=("audio", "visual"), required=True)
    parser.add_argument("--windows", action="store_true", help="Also evaluate experimental 1 s inputs.")
    args = parser.parse_args()
    if args.case_dir:
        if args.inputs is not None or args.out is not None:
            parser.error("Use either --case-dir or --inputs and --out.")
        pairs = [(case / "inputs", case / ("mae_cpu_raw.json" if args.branch == "visual" else "c010_cpu_raw.json"))
                 for case in args.case_dir]
        if len({out.resolve() for _, out in pairs}) != len(pairs) or any(out.exists() for _, out in pairs):
            parser.error("Case directories must resolve to separate fresh outputs.")
    else:
        if args.inputs is None or args.out is None:
            parser.error("Supply --inputs and --out for an individual case, or --case-dir for a cohort.")
        pairs = [(args.inputs, args.out)]
    for inputs, _ in pairs:
        if not (inputs / "input_receipt.json").is_file():
            parser.error(f"Missing input receipt in {inputs}.")
    repo = args.repo.resolve()
    branch = args.branch
    torch.set_num_threads(2)
    sys.path.insert(0, str(repo / "src"))

    cache_path = repo / FUSION_DIR / "oof_stage1_cache.pt"
    cache = torch.load(cache_path, map_location="cpu", weights_only=True, mmap=True)
    classes = cache["classes"]
    checkpoint_path = repo / CHECKPOINTS[branch]
    trained = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    if trained["metadata"]["classes"] != classes:
        raise ValueError("Checkpoint class order differs from the validation cache.")
    model_config = trained["metadata"]["config"]["model"]
    build = load_audio if branch == "audio" else load_visual
    model = build(repo / ARCHIVE, model_config, len(classes))
    model.load_state_dict(trained["state_dict"], strict=True, assign=True)
    model.eval()
    if any(tensor.is_meta for tensor in (*model.parameters(), *model.buffers())):
        raise RuntimeError("Model has unresolved parameters or buffers after binding.")
    del trained

    for inputs, out in pairs:
        run_case(repo, model, branch, cache, cache_path, inputs, out, args.windows)


if __name__ == "__main__":
    main()
