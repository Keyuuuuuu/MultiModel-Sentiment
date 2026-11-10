"""Read sealed F007 evidence and emit a compact, reproducible viewer receipt."""

import argparse
import base64
import gzip
import hashlib
import json
import math
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "verification_R1.json"
FULL = "artifacts/interpretability/F007_FULL_UTTERANCE_20261109R1/"
PHASE_A = "artifacts/interpretability/COHORT_ENGINEERING_PHASE_A_001_20261105/"
PHASE_B = "artifacts/interpretability/COHORT_ENGINEERING_PHASE_B_001_20261105/"
CASE_DIR = PHASE_B + "execution_R1/case/"
SAMPLE = "Ses03F_impro02_F007"
CASE = f"fold0:train:{SAMPLE}:hap"
RUN = "IEMO4_A000_b0dda52caf23_f0_s2026"
CHECKPOINT = "6ccbcdbab94da1ffc51623805c6e5e7638a35774fdfcc4a546dbf348d6ddcd07"
PAYLOAD_SHA = "74fd14fdeedd7b3d97d7626ab6f1073dafc24bdb15fc95481c2d3f3c74a5fd08"
A_MANIFEST = "08d1da6a32d580aaad9bf27bcd4b9ce4bedb08c19d3bcab832a99b45f679a313"
B_MANIFEST = "a2a8a1830b52287fdf55cc9197d4325ef40d00a2ec4b8f2d6c6d9202739f0f5f"
CONDITIONS = ["original", "identity", "target_zero", "low_zero", "random_zero"]
CLASSES = ["ang", "hap", "neu", "sad"]
SOURCES = {
    "page": ("已验收的整句回放及模型载荷", FULL + "inline_fragment.html",
             "3e74472da0222e2d2b9e8ff87b0cc721f82922837fd1ce5e436ca0b3b3bcff5c"),
    "media": ("整句原媒体凭证", FULL + "media/full_media_receipt_R1.json",
              "33fce1fc12f4a0da49d923b4f3d953233769d3423b674a27058eef44d4fa25d3"),
    "replay": ("说话人、口型与视觉状态", FULL + "replay_evidence_R1.json",
               "c8966af17f6df385555ef56de4933b29f9085973125b00aa1b8822201eec0ed9"),
    "forward": ("普通与可微路径的逐位回读", PHASE_A + "independent_actual_phase_a_readback_R2.json",
                "148c588775e8008a48310411186e9a7ab7d0e5944812dbb82a0c5c5018a1d6b9"),
    "manifest": ("真实五条件案例清单", CASE_DIR + "manifest.json", B_MANIFEST),
    "readback": ("真实五条件与差商的独立数组回读", PHASE_B + "independent_actual_phase_b_readback_R1.json",
                 "2f3c39a990ded61f91ae27e3e3c29e02d05bcec60689660d58a752b496b82672"),
    "case": ("真实父、目标与执行报告", CASE_DIR + "phase_b_report.json",
             "adbccc6ddeb8dfac423650b1293c034a6dec4e7c847b974f23c450b659e1381f"),
    "quality": ("局部方向差商检查原表", CASE_DIR + "quality/report.json",
                "5a30f5482741c81e53b613fec56f8fce0b181c42acb74325a66fbbc7499fc9e1"),
    "policy": ("冻结的局部数值门槛", CASE_DIR + "quality/policy.json",
               "13e3f6323dfb97eac7b4a1c07d2ff089ccae210b22f73c7db943f73ce76aa532"),
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_sources():
    members = {}
    for key, (_, path, expected) in SOURCES.items():
        raw = (ROOT / path).read_bytes()
        require(sha(raw) == expected, f"Unexpected source SHA-256 for {key}")
        members[key] = raw
    manifest = json.loads(members["manifest"])["files"]
    for name, filename in (("case", "phase_b_report.json"), ("quality", "quality/report.json"),
                           ("policy", "quality/policy.json")):
        require(manifest[filename] == {"sha256": sha(members[name]), "bytes": len(members[name])},
                f"Unexpected sealed Phase B member for {name}")
    return members


def read_payload(page):
    matches = re.findall(rb'<script id="cc-payload" type="application/json" data-encoding="gzip">([^<]+)</script>', page)
    require(len(matches) == 1, "Expected one sealed full model payload")
    raw = gzip.decompress(base64.b64decode(matches[0], validate=True))
    require(sha(raw) == PAYLOAD_SHA, "Decompressed model payload differs")
    return json.loads(raw)


def close(actual, expected):
    return math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12)


def condition_rows(payload, readback):
    paths = payload["paths"]
    actual = readback["conditions"]
    require([row["path"] for row in paths] == [row["condition"] for row in actual] == CONDITIONS,
            "Saved or independently read conditions differ")
    require(readback["identity_all_saved_tensors_byte_exact"]
            and readback["exact_zero_windows_and_unchanged_mask_label_verified"]
            and readback["each_condition_own_sequence_and_three_module_bytes_verified"], "Actual condition checks differ")
    base_probability, base_logit = paths[0]["probabilities"][1], paths[0]["logits"][1]
    require(paths[0]["logits"] == paths[1]["logits"] and paths[0]["probabilities"] == paths[1]["probabilities"],
            "Identity output differs from original")
    rows, windows = [], []
    for saved, observed in zip(paths, actual):
        name = saved["path"]
        probability, logit = saved["probabilities"][1], saved["logits"][1]
        require(len(saved["probabilities"]) == len(saved["logits"]) == len(CLASSES)
                and all(math.isfinite(x) for x in saved["logits"] + saved["probabilities"])
                and all(0 <= x <= 1 for x in saved["probabilities"])
                and close(saved["probability_drop_pp"], (base_probability - probability) * 100)
                and close(saved["logit_drop"], base_logit - logit)
                and probability == observed["fixed_target_probability"] and logit == observed["fixed_target_logit"]
                and saved["sequence"]["sha256"] == observed["sequence_sha256"]
                and {m["name"]: m["sha256"] for m in saved["modules"]} == observed["modules"],
                f"Saved output arithmetic or condition tensors differ for {name}")
        window = saved["window"]
        span = None
        count = 0
        if name.endswith("_zero"):
            role = name.removesuffix("_zero")
            require(window == payload["role_windows"][name] == readback["selected_windows"][role],
                    f"Saved window differs for {name}")
            lo, hi = window["start_sample"], window["end_sample_exclusive"]
            require(0 <= lo < hi <= 48000 and hi - lo == window["valid_sample_count"]
                    == window["zeroing_actual_changed_samples_by_bits"] == 3200
                    and (lo / 16000, hi / 16000) == (window["start_s"], window["end_s"]),
                    f"Saved sample span differs for {name}")
            span, count = [lo, hi], hi - lo
            windows.append((lo, hi))
        else:
            require(window is None, "Unedited condition unexpectedly has a window")
        rows.append(dict(path=name, fixed_target_probability=probability, fixed_target_logit=logit,
                         probability_drop_pp=saved["probability_drop_pp"], logit_drop=saved["logit_drop"],
                         sample_range=span, valid_sample_count=count))
    order = sorted(windows)
    require(len(order) == 3 and all(a[1] <= b[0] for a, b in zip(order, order[1:])),
            "The three 3200-sample windows must be disjoint")
    return rows


def assessment_rows(quality, policy, readback):
    numerical = quality["numerical_results"]
    require(numerical["admission_status"] == "passed_local_directional_check"
            and numerical["all_directions_stable"] and numerical["all_last_two_pairs_agree"]
            and numerical["all_last_two_pairs_resolved"] and not numerical["diagnostic_step_affects_acceptance"],
            "Saved local assessment status differs")
    pairs = [pair for pair in numerical["pairs"] if pair["role"] == "assessment"]
    independent = readback["local_quality_four_assessment_pairs"]
    expected = [(direction, step) for direction in (0, 1) for step in ("0.00003", "0.00001")]
    require([(p["direction_index"], p["h_decimal"]) for p in pairs] == expected
            and [(p["direction_index"], p["h"]) for p in independent] == expected,
            "Expected exactly four fixed local assessments")
    require(policy["atol"] == .002 and policy["rtol"] == .05 and policy["quantization_floor"] == .02,
            "Frozen numeric policy differs")
    rows = []
    for pair, check in zip(pairs, independent):
        fd, effective = pair["finite_difference_FP64"], pair["effective_gradient_dot"]
        error = abs(fd - effective)
        allowed = policy["atol"] + policy["rtol"] * max(abs(fd), abs(effective))
        require(error == pair["absolute_error"] == abs(check["residual"])
                and allowed == pair["absolute_error_limit"] == check["limit"]
                and (fd, effective) == (check["FD"], check["effective_dot"])
                and check["resolved"] and pair["resolved_above_declared_floor"]
                and pair["numerical_agreement"] and error <= allowed,
                "An assessment row differs from the actual readback or frozen rule")
        rows.append(dict(direction=pair["direction_index"], step=pair["h_decimal"],
                         absolute_error=error, absolute_error_limit=allowed, passed=True))
    return rows


def build():
    raw = read_sources()
    payload = read_payload(raw.pop("page"))
    reports = {key: json.loads(value) for key, value in raw.items()}
    phase, forward, readback = (reports[key] for key in ("case", "forward", "readback"))
    quality = reports["quality"]
    require(payload["case_id"] == quality["case_id"] == forward["case_id"] == CASE
            and all(report["sample_id"] == SAMPLE for report in (payload, forward, phase, readback, quality))
            and all((report["fold"], report["partition"], report["fixed_target_index"], report["fixed_target_class"])
                    == (0, "train", 1, "hap") for report in (payload, phase, readback))
            and quality["target_class"] == "hap" and quality["target_index"] == 1 and payload["classes"] == CLASSES
            and payload["path_order"] == CONDITIONS and payload["local_quality_assessed"]
            and payload["controls_executed"] and payload["actual_trained_parent_bound"] and not payload["paired_AV"],
            "F007 case, fixed target or source identity differs")
    require(payload["phase_a_manifest_sha256"] == phase["phase_a_manifest_sha256"]
            == readback["source_phase_a_manifest_sha256"] == forward["case_manifest_sha256"] == A_MANIFEST
            and payload["phase_b_manifest_sha256"] == readback["case_manifest_sha256"] == B_MANIFEST
            and phase["parent_binding"]["run_id"] == payload["provenance"]["parent_run_id"] == RUN
            and phase["parent_binding"]["checkpoint_sha256"] == payload["provenance"]["checkpoint_sha256"] == CHECKPOINT
            and phase["actual_trained_parent_bound"] and phase["controls_executed"]
            and readback["cross_phase_parent_loading_source_state_backend_exact"]
            and forward["ordinary_differentiable_full_four_logits_and_probabilities_bit_exact"]
            and all(forward["ordinary_vs_gradient_each_saved_tensor_exact"].values())
            and (phase["total_case_forwards"], phase["total_case_backwards"]) == (19, 1),
            "Actual parent, forward equivalence or execution report differs")
    conditions = condition_rows(payload, readback)
    local = assessment_rows(quality, reports["policy"], readback)
    effect = payload["effects"]["target_minus_random_probability_drop_pp"]
    require(close(effect, conditions[2]["probability_drop_pp"] - conditions[4]["probability_drop_pp"])
            and effect == phase["effects"]["target_minus_random_probability_drop_pp"]
            == readback["recomputed_effects"]["target_minus_random_probability_drop_pp"],
            "Target versus random difference differs")

    media, replay = reports["media"], reports["replay"]
    require(media["case_id"] == CASE and replay["sample_id"] == SAMPLE
            and replay["model_crop_s"] == [1.22875, 4.22875]
            and payload["audio"]["sample_rate"] == 16000 and payload["audio"]["valid_samples"] == 48000
            and media["source_audio_clock"]["source_audio_clock_agreement"] is True
            and media["physical_lip_synchrony_verified"] is replay["physical_lip_synchrony_verified"] is False
            and replay["trained_visual_parent_bound"] is False
            and replay["speaker"]["camera_identity_verified"] and replay["speaker"]["camera_side"] == "left",
            "Source media or independent visual status differs")
    return dict(
        schema_version=1, case_id=CASE, sample_id=SAMPLE, fixed_target_class="hap", fixed_target_index=1,
        parent_run_id=RUN, checkpoint_sha256=CHECKPOINT, model_payload_sha256=PAYLOAD_SHA,
        model_crop_s=replay["model_crop_s"], original_forward_matches_differentiable=True,
        local_assessment_passed=True, assessment_scope="两条预先固定的局部方向，各用两档评估步长。",
        assessment_rows=local, condition_rows=conditions, target_minus_random_probability_drop_pp=effect,
        source_audio_clock_agreement=True, physical_lip_synchrony_verified=False, trained_visual_parent_bound=False,
        target_camera_side=replay["speaker"]["camera_side"], target_speaker=replay["speaker"]["target"],
        limits=[
            "局部方向检查只覆盖两条预先固定的方向和两档评估步长。",
            "三个置零窗在归一化音频输入中各占 3200 点，匹配时长和有效样本数。",
            "每个分数对应固定三秒模型窗。播放游标定位已保存的时序特征。",
            "整句源音轨时基已核验，物理口型同步证据不足，训练视觉模型待绑定。",
        ],
        sources=[dict(label=label, path=path, sha256=digest) for label, path, digest in SOURCES.values()],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute the saved compact receipt")
    args = parser.parse_args()
    encoded = (json.dumps(build(), indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    if args.check:
        require(OUT.read_bytes() == encoded, "Saved workbench verification differs")
        print("F007 workbench evidence reproduced")
    else:
        with OUT.open("xb") as stream:
            stream.write(encoded)
        print(OUT)


if __name__ == "__main__":
    main()
