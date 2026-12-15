"""Replay the CREMA-D B2 fusion head on saved Fold 0 validation features."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

from build_evidence import CLASSES, SOURCE


RUN = Path("results/CREMA-D/multimodal/ckpt6_tdqpoe_mae_crema/fold0")
CHECKPOINT = RUN / "fit/best.pt"
CACHE = RUN / "oof_stage1_cache.pt"
MODEL_CODE = Path("src/avemotion/dynamic_oof_fusion.py")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@torch.inference_mode()
def replay(repo, output):
    sys.path.insert(0, str(repo / "src"))
    from avemotion.dynamic_oof_fusion import build_stage2_oof_model

    torch.set_num_threads(2)
    checkpoint_sha = sha256(repo / CHECKPOINT)
    fit = read_json(repo / RUN / "fit/fit_summary.json")
    if checkpoint_sha != fit["checkpoint_sha256"]:
        raise ValueError("Fusion checkpoint differs from its fit summary")
    ckpt = torch.load(repo / CHECKPOINT, map_location="cpu", weights_only=True)
    cache = torch.load(repo / CACHE, map_location="cpu", weights_only=True)
    if (
        cache["dataset"] != "crema" or cache["fold"] != 0
        or cache["classes"] != CLASSES or ckpt["classes"] != CLASSES
        or ckpt["embed_source"] != "backbone_embed"
        or any(ckpt[key] != cache[key] for key in ("audio_ckpt", "visual_ckpt"))
    ):
        raise ValueError("Model, parents and validation cache are incompatible")

    val = cache["val"]
    if {"seq_a", "seq_v"}.intersection(val):
        raise ValueError("Expected official pooled validation features")
    labels = val["labels"].long()
    ids = val["sample_ids"]
    row_index = {sample_id: pos for pos, sample_id in enumerate(ids)}
    if len(labels) != len(ids) or len(row_index) != len(ids):
        raise ValueError("Validation sample IDs are incomplete or repeated")

    head = build_stage2_oof_model(
        ckpt["arch"], audio_dim=ckpt["audio_dim"], visual_dim=ckpt["visual_dim"],
        num_classes=ckpt["num_classes"], **ckpt["config"],
    ).eval()
    head.load_state_dict(ckpt["state_dict"], strict=True)
    all_inputs = {
        "logits_a": val["logits_a"].float(), "penult_a": val["backbone_a"].float(),
        "logits_v": val["logits_v"].float(), "penult_v": val["backbone_v"].float(),
    }
    all_clean = head(all_inputs)["logits"]
    predicted = all_clean.argmax(dim=-1)
    correct = predicted.eq(labels)
    metrics = {
        "uar": sum(correct[labels == c].double().mean().item() for c in range(len(CLASSES))) / len(CLASSES),
        "wa": correct.double().mean().item(),
        "loss": torch.nn.functional.cross_entropy(all_clean, labels).item(),
    }
    saved_metrics = read_json(repo / RUN / "val_comparison.json")[ckpt["display_name"]]
    metric_errors = {metric: abs(result - saved_metrics[metric]) for metric, result in metrics.items()}
    if max(metric_errors.values()) > 1e-6 or abs(metrics["uar"] - ckpt["best_validation_uar"]) > 1e-6:
        raise ValueError(f"Full validation clean replay does not match official metrics: {metric_errors}")

    saved_cases = read_json(repo / SOURCE)["cases"]
    ix = [row_index[case["sample_id"]] for case in saved_cases]
    if [case["true_label"] for case in saved_cases] != labels[ix].tolist():
        raise ValueError("B1 and B2 ground truth labels disagree")
    inputs = {key: tensor[ix] for key, tensor in all_inputs.items()}
    clean = head(inputs)
    torch.testing.assert_close(clean["logits"], all_clean[ix], atol=2e-6, rtol=2e-6)
    present = torch.ones(len(ix), dtype=torch.bool)
    absent = torch.zeros(len(ix), dtype=torch.bool)
    scores = {"clean": clean["logits"].softmax(dim=-1)}
    missing_checks = {}
    for branch, args in {
        "audio": {"present_a": absent, "present_v": present},
        "visual": {"present_a": present, "present_v": absent},
    }.items():
        masked = head(inputs, **args)
        suffix = "a" if branch == "audio" else "v"
        torch.testing.assert_close(masked[f"w{suffix}"], torch.zeros_like(masked[f"w{suffix}"]), atol=0, rtol=0)
        torch.testing.assert_close(masked["delta_cm"], torch.zeros_like(masked["delta_cm"]), atol=0, rtol=0)
        zeroed = {**inputs, f"logits_{suffix}": torch.zeros_like(inputs[f"logits_{suffix}"]),
                  f"penult_{suffix}": torch.zeros_like(inputs[f"penult_{suffix}"])}
        masked_zeroed = head(zeroed, **args)
        torch.testing.assert_close(masked_zeroed["logits"], masked["logits"], atol=0, rtol=0)
        scores[f"missing_{branch}_fallback"] = masked["logits"].softmax(dim=-1)
        missing_checks[branch] = {"weight_is_zero": True, "cross_modal_residual_is_zero": True,
                                  "masked_branch_zeroing_max_logit_difference": 0.0}

    p_audio = inputs["logits_a"].softmax(dim=-1).tolist()
    p_visual = inputs["logits_v"].softmax(dim=-1).tolist()
    cases = []
    for number, saved in enumerate(saved_cases):
        case = {key: saved[key] for key in ("sample_id", "true_label", "true_name")}
        case["selection_tag"] = "shared_b1_case_id"
        case["interventions"] = {
            name: {
                "learnable_probs": values[number].tolist(),
                "audio_probs": None if name == "missing_audio_fallback" else p_audio[number],
                "visual_probs": None if name == "missing_visual_fallback" else p_visual[number],
            }
            for name, values in scores.items()
        }
        cases.append(case)

    package = {
        "dataset": "CREMA-D", "split": "fold0_val", "classes": CLASSES,
        "models": {"audio": "C010", "visual": "MAE-DFER", "learnable": ckpt["display_name"]},
        "cases": cases,
        "conditions": {
            "clean": {"label": "原始输入", "description": "已保存的整段双模态特征送入训练好的 B2 融合头。"},
            "missing_audio_fallback": {
                "label": "去除音频", "missing_branch": "audio",
                "description": "设置音频缺失掩码。融合头依然应用剩余视觉分支的温度和类别偏置。",
            },
            "missing_visual_fallback": {
                "label": "去除视觉", "missing_branch": "visual",
                "description": "设置视觉缺失掩码。融合头依然应用剩余音频分支的温度和类别偏置。",
            },
        },
        "evidence": {
            "schema_version": 1, "route": "B2", "run": "ckpt6_tdqpoe_mae_crema",
            "source": CACHE.as_posix(), "source_sha256": sha256(repo / CACHE),
            "checkpoint": CHECKPOINT.as_posix(), "checkpoint_sha256": checkpoint_sha,
            "model_code": MODEL_CODE.as_posix(), "model_code_sha256": sha256(repo / MODEL_CODE),
            "audio_parent_recorded": ckpt["audio_ckpt"], "visual_parent_recorded": ckpt["visual_ckpt"],
            "best_epoch": ckpt["best_epoch"], "stage2_training_seed": ckpt["seed"],
            "checkpoint_identity": "训练完成的 ckpt6 融合头，权重摘要与正式 fit 记录一致。音视特征取自对应 Fold 0 验证缓存。",
            "effect_direction": "P_clean(class) - P_condition(class)",
            "probability_scope": "whole_clip_per_pooled_cache_condition",
            "input_scope": "Stage-1 原始分类分数和整段池化骨干特征。原媒体可以按同一 ID 查看，B2 实际输入帧和窗口级分数未导出。",
            "has_window_predictions": False,
            "validation": {
                "sample_count": len(ids), "clean_metrics": metrics,
                "official_clean_metrics": {key: saved_metrics[key] for key in metrics},
                "clean_metric_absolute_errors": metric_errors,
                "six_case_clean_vs_full_max_logit_difference": float((clean["logits"] - all_clean[ix]).abs().max()),
                "missing_mask_checks": missing_checks,
            },
        },
    }
    output.write_text(json.dumps(package, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if read_json(output) != package:
        raise ValueError("B2 evidence readback differs from actual replay")
    print(f"Replayed {len(ids)} clean validation rows against official metrics and saved {len(cases)} cases × {len(scores)} conditions")
    print(f"Maximum metric error: {max(metric_errors.values()):.9g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("b2.json"))
    args = parser.parse_args()
    replay(args.repo, args.out)
