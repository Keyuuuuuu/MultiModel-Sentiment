"""Package the saved CREMA-D B1 validation replay for both local views."""

import argparse
import hashlib
import json
import math
from pathlib import Path


SOURCE = Path("results/CREMA-D/interpretability/replay_f0_b1/real_replay_cases.json")
B2_SUMMARY = Path("results/TDQ_iemo/iemo_f0_mae_dfer_xai_aligned/interpretability_summary.json")
CLASSES = ["ang", "dis", "fea", "hap", "neu", "sad"]
PROBABILITIES = {
    "audio_probs", "visual_probs", "linear_probs", "poe_fixed_probs", "learnable_probs",
}
CONDITIONS = {
    "clean": {"label": "原始输入", "description": "整段原始输入的保存结果。"},
    "audio_zero_top": {
        "label": "显著音频窗置零", "span_key": "top_chunk_s",
        "description": "先将梯度幅值之和最高的音频窗置零，再归一化整段。",
    },
    "audio_zero_match": {
        "label": "RMS 最接近对照窗置零", "span_key": "match_chunk_s",
        "description": "先将 RMS 最接近的其他同长度窗置零，再归一化整段。历史导出未记录能量差或严格匹配门槛。",
    },
    "audio_rms_noise_top": {
        "label": "显著窗替换为等 RMS 噪声", "span_key": "top_chunk_s",
        "description": "将显著窗替换为 RMS 匹配该窗的高斯噪声，再归一化整段。",
    },
    "audio_chunk_shuffle": {
        "label": "音频分块乱序", "description": "将波形分成约 250 毫秒的等长块并乱序。",
    },
    "visual_mask_mouth_mean": {
        "label": "口部均值遮挡", "mask_pixels": 76 * 96,
        "description": "每个 224×224 输入帧的固定口部矩形，以归一化使用的通道均值填充。",
    },
    "visual_mask_eye_mean": {
        "label": "眼眉区域均值遮挡", "mask_pixels": 64 * 120,
        "description": "每个 224×224 输入帧的固定眼眉矩形，以归一化使用的通道均值填充。",
    },
    "visual_mask_border_mean": {
        "label": "四角背景均值遮挡", "mask_pixels": 4 * 38 * 98,
        "description": "固定四角区域的均值填充。其面积大于口部和眼眉区域，仅作旧协议背景参照。",
    },
    "visual_mask_border_black": {
        "label": "四角背景黑色遮挡", "mask_pixels": 4 * 38 * 98,
        "description": "同一固定四角区域以黑色填充。",
    },
    "visual_frame_shuffle": {
        "label": "视觉帧乱序", "description": "重新排列有效的视觉输入帧。",
    },
    "av_mismatch_visual_conflict": {
        "label": "换入异类视觉", "description": "保留原音频，使用另一标签样本的视觉分支输出。替换样本身份未保存在回放数据中。",
    },
    "missing_visual_fallback": {
        "label": "去除视觉", "description": "令视觉分支缺失，观察融合模型回退结果。",
        "missing_branch": "visual",
    },
    "missing_audio_fallback": {
        "label": "去除音频", "description": "令音频分支缺失，观察融合模型回退结果。",
        "missing_branch": "audio",
    },
}


def check_source(bundle):
    cases = bundle["cases"]
    if (
        bundle["dataset"] != "CREMA-D" or bundle["split"] != "fold0_val"
        or bundle["classes"] != CLASSES
        or bundle["models"]["visual"] != "V002_MARLIN"
        or len(cases) != 6 or len({case["sample_id"] for case in cases}) != 6
    ):
        raise ValueError("Unexpected dataset, split, model, class order or case count")

    for case in cases:
        case_id = case["sample_id"]
        label = case["true_label"]
        if label not in range(len(CLASSES)) or case["true_name"] != CLASSES[label]:
            raise ValueError(f"{case_id}: truth label mismatch")
        audio = case["audio"]
        if audio["sample_rate"] != 16000 or audio["duration_s"] <= 0:
            raise ValueError(f"{case_id}: invalid audio timebase")
        for span in (audio["top_chunk_s"], audio["match_chunk_s"]):
            start, end = span
            if not 0 <= start < end <= audio["duration_s"]:
                raise ValueError(f"{case_id}: invalid audio intervention window")
        if len(audio["rms_envelope_16"]) != 16 or len(audio["grad_saliency_16"]) != 16:
            raise ValueError(f"{case_id}: invalid audio summary bins")
        visual = case["visual"]
        times = visual["frame_times_s"]
        picks = visual["picked_frame_indices"]
        if (
            len(times) != visual["num_valid_frames"] or sorted(times) != times
            or len(times) != len(visual["seq_activation_rms"])
            or len(picks) != len(visual["frames_b64_jpeg"])
            or not all(0 <= index < len(times) for index in picks)
        ):
            raise ValueError(f"{case_id}: visual frame mapping is incomplete")
        if set(case["interventions"]) != set(CONDITIONS):
            raise ValueError(f"{case_id}: unexpected condition set")
        for condition, values in case["interventions"].items():
            if set(values) != PROBABILITIES:
                raise ValueError(f"{case_id}/{condition}: unexpected model outputs")
            for model, probs in values.items():
                if (
                    len(probs) != len(CLASSES)
                    or any(not math.isfinite(p) or not 0 <= p <= 1 for p in probs)
                    or abs(math.fsum(probs) - 1) > len(CLASSES) * 0.000005 + 1e-8
                ):
                    raise ValueError(f"{case_id}/{condition}/{model}: invalid class probabilities")


def package_evidence(repo, output):
    source_path = repo / SOURCE
    source_bytes = source_path.read_bytes()
    bundle = json.loads(source_bytes)
    check_source(bundle)
    package = {
        **bundle,
        "conditions": CONDITIONS,
        "evidence": {
            "schema_version": 1,
            "route": "B1",
            "source": SOURCE.as_posix(),
            "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "runner_log": SOURCE.with_name("runner_console.log").as_posix(),
            "probability_scope": "whole_clip_per_saved_condition",
            "probability_decimals": 5,
            "effect_direction": "P_clean(class) - P_condition(class)",
            "checkpoint_identity": "使用源导出的模型名。导出 JSON 和运行日志未记录 checkpoint 路径与哈希。",
            "visual_mask_protocol": "224×224 固定区域旧协议。口部 7296、眼眉 7680、四角背景 14896 像素，三个区域面积不同。",
            "audio_gradient_scope": "原始音频分支预测类别的 logit 对归一化波形的绝对梯度；选窗按梯度幅值之和排序。",
            "audio_rms_scope": "模型预处理音频窗的波形幅度摘要，按 16 个分段聚合。",
            "visual_rms_scope": "视觉特征幅度。序列短于采样帧序列时，导出代码重复特征值用于显示。",
            "poe_field_scope": {
                "fold0_val_clean_means": ["wa_per_class", "tv", "tau"],
                "clean_case": ["anchor_probs", "delta_logits", "qa", "qv", "s_av"],
            },
            "measured_units": ["audio_time_window", "visual_mouth", "visual_eye_region", "visual_border", "missing_audio", "missing_visual"],
            "b2": {"source": B2_SUMMARY.as_posix(), "scope": "separate_aligned_iemocap_validation_summary"},
            "has_window_predictions": False,
        },
    }
    output.write_text(json.dumps(package, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    readback = json.loads(output.read_text(encoding="utf-8"))
    if {key: readback[key] for key in bundle} != bundle:
        raise ValueError("Saved evidence differs from the source replay")
    count = len(bundle["cases"]) * len(CONDITIONS) * len(PROBABILITIES) * len(CLASSES)
    print(f"Read back {len(bundle['cases'])} case records, {len(CONDITIONS)} conditions, and {count} saved probabilities")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("evidence.json"))
    args = parser.parse_args()
    package_evidence(args.repo, args.out)
