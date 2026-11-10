"""Join the closed frozen cohort's saved model, numeric and original media evidence."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INTERP = HERE.parent
OUTPUT = HERE / "evidence_R1.json"
F007 = "fold0:train:Ses03F_impro02_F007:hap"
F021 = "fold0:train:Ses03F_impro02_F021:sad"
F037 = "fold0:val:Ses02F_impro07_F037:hap"
QUEUE_SHA = "265b00fc32a3f3b31c3fa84cbb5737f75d9c0115c01ce27152419f23f8bfd303"
POLICY = INTERP / "ENDPOINT_COHORT_PROTOCOL_001_20261105/registration_R1/policy.json"
POLICY_SHA = "927934f1aa583b51159897ebcff5b849e7a93bf4dcead3fb6aaea319e289aad1"
TERMINAL = INTERP / "RUNTIME_V4_PROGRESS_20261106R1/summary_70_R1/summary.json"
TERMINAL_SHA = "1a94d6599528273ac723204b9987af06f1a83e971a48ec703f5b53ac955efc24"
PACKAGES = {
    "comparison": ("FROZEN_COHORT_COMPARISON_20261109R1", "a62debc1c1fcc3dca0ba8703e7a5ff9a4b23dbf99465f0a186182e1faef004a8"),
    "numeric": ("FROZEN_AUDIO_NUMERIC_AUDIT_20261109R1", "9309ff54bae38d0a68c0d3274112ea1ff2a1f3c50adfaa7279bc0dc857871b35"),
    "validation": ("F037_AUDIO_TAIL_FOLLOWUP_20261109R1", "7a6d872aa4e5bf383834c50abe0a6924caa3dc06185ce6e5b823a0ae135e2c9f"),
    "f007": ("F007_ANCHOR_EVIDENCE_REPLAY_20261109R1", "6bac05c386c588d2c674b4f29066abcb97bdf2c5031ddef0313452670c9cac2e"),
    "f021": ("F021_FROZEN_TRAIN_AV_REPLAY_20261109R1", "ee9a23dc09563f51cb7091eb3b47554d226c313932876d09082fcba0c55b676b"),
}
CONDITIONS = ["original", "identity", "target_zero", "low_zero", "random_zero"]
KEYS = ("case_id", "sample_id", "partition", "target_class")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, digest, size=None):
    target = path.resolve(strict=True)
    length = target.stat().st_size
    require(target.is_relative_to(INTERP) and target.is_file()
            and 0 < length <= 2 * 1024**2 and (size is None or length == size),
            f"Unexpected local evidence path or size: {path}")
    raw = target.read_bytes()
    require(len(raw) == length and sha(raw) == digest, f"Evidence SHA differs: {path}")
    return raw


def member(package, name):
    folder, manifest = package
    pin = manifest["files"][name]
    return read(folder / name, pin["sha256"], pin["bytes"])


def link(path, label, digest):
    return dict(label=label, href=os.path.relpath(path, HERE).replace("\\", "/"), sha256=digest)


def member_link(package, name, label):
    folder, manifest = package
    return link(folder / name, label, manifest["files"][name]["sha256"])


def payload(page, identifier):
    marker = rb'<script id="' + identifier.encode("ascii") + rb'" type="application/json">(.*?)</script>'
    blocks = re.findall(marker, page, flags=re.S)
    require(len(blocks) == 1, f"Expected one sealed {identifier} payload")
    return json.loads(blocks[0])


def identity(record, class_key="target_class"):
    return tuple(record[key] for key in KEYS[:-1]) + (record[class_key],)


def media_link(base, evidence, label):
    path = (base / evidence["path"]).resolve()
    read(path, evidence["sha256"], evidence["bytes"])
    return link(path, label, evidence["sha256"])


def read_model(raw, case):
    model = payload(raw, "cc-payload")
    expected_manifest = case["proof"]["case_manifest_sha256"]
    require(identity(model, "fixed_target_class") == identity(case)
            and model["actual_trained_parent_bound"] is True and model["controls_executed"] is True
            and model["paired_AV"] is False and model["path_order"] == CONDITIONS
            and model["provenance"]["parent_run_id"] == "IEMO4_A000_b0dda52caf23_f0_s2026"
            and model["provenance"]["checkpoint_sha256"] == "6ccbcdbab94da1ffc51623805c6e5e7638a35774fdfcc4a546dbf348d6ddcd07"
            and model["original_audio"]["audio_data_uri"].startswith("data:audio/wav;base64,")
            and expected_manifest == model.get("case_manifest_sha256", model["phase_b_manifest_sha256"]),
            f"Actual saved model case or source differs: {case['case_id']}")
    for unit, suffix in (("logit", "logit_drop"), ("probability", "probability_drop_pp")):
        expected = case[unit]
        effects = model["effects"]
        require(effects["target_" + suffix] == {key: expected[key] for key in ("target", "low", "random")}
                and effects["target_minus_random_" + suffix] == expected["target_minus_random"],
                f"Saved model effects differ for {case['case_id']}")
    return model


def train_media(case, packages, pages):
    case_id = case["case_id"]
    if case_id == F007:
        key = "f007"
        package = packages[key]
        raw = pages[key]
        read_model(raw, case)
        anchors = json.loads(member(package, "anchor_evidence_R1.json"))
        attached = payload(raw, "anchor-proof-data")
        media = payload(raw, "f007-full-evidence")
        projected = [dict(anchor, reviews=[{key: value for key, value in review.items() if key != "observation_zh"}
                                          for review in anchor["reviews"]]) for anchor in attached["anchors"]]
        require(anchors["sample_id"] == attached["sample_id"] == media["sample_id"] == case["sample_id"]
                and anchors["anchors"] == projected and len(anchors["anchors"]) == 9
                and anchors["source_audio_clock_agreement"] is True
                and media["physical_lip_synchrony_verified"] is media["trained_visual_parent_bound"] is False,
                "F007 sealed original media or source status differs")
        full = INTERP / "F007_FULL_UTTERANCE_20261109R1/media"
        audio_path, video_path = full / "f007_full_original.wav", full / "f007_full_original.mp4"
        external = package[1]["external_pins"]
        audio_sha = external[audio_path.relative_to(ROOT).as_posix()]
        video_sha = external[video_path.relative_to(ROOT).as_posix()]
        require(audio_sha == media["audio_sha256"] and video_sha == media["video_sha256"], "F007 media pins differ")
        read(audio_path, audio_sha, media["audio_bytes"])
        read(video_path, video_sha)
        model_link = member_link(package, "index.html", "F007 整句与 A000 音频模型")
        media_linkage = dict(kind="original_av", source_audio_clock="original_pass", link=model_link,
                            audio_link=link(audio_path, "完整原声 WAV", audio_sha),
                            video_link=link(video_path, "原画面预览", video_sha))
    elif case_id == F021:
        key = "f021"
        package = packages[key]
        raw = pages[key]
        read_model(raw, case)
        media = payload(raw, "f021-media-data")
        clock = json.loads(member(package, "audio_clock_R1.json"))
        bound = json.loads(member(package, "binding_readback_R1.json"))
        require(identity(clock, "fixed_target_class") == identity(case)
                and media["case_id"] == bound["case_id"] == case_id and bound["fixed_target_class"] == case["target_class"]
                and media["clock_verified"] is clock["local_source_audio_clock_agreement"] is True
                and media["physical_lip_synchrony_verified"] is media["trained_visual_parent_bound"] is False
                and bound["original_crop_pcm_sha256"] == media["original_pcm_sha256"] == clock["original_crop_pcm_sha256"]
                and bound["page_sha256"] == sha(raw)
                and package[1]["files"]["original.mp4"]["sha256"] == media["video_sha256"],
                "F021 sealed original media or source status differs")
        member(package, "original.mp4")
        model_link = member_link(package, "index.html", "F021 原画面、原声与 A000 音频模型")
        media_linkage = dict(kind="original_av", source_audio_clock="original_pass", link=model_link,
                            audio_link=None, video_link=member_link(package, "original.mp4", "原画面预览"))
    else:
        reference = case["link"]
        path = (packages["comparison"][0] / reference["href"]).resolve()
        read_model(read(path, reference["sha256"]), case)
        model_link = link(path, "保存的五条件音频回放", reference["sha256"])
        media_linkage = dict(kind="original_audio", source_audio_clock="not_applicable", link=model_link,
                            audio_link=None, video_link=None)
    if media_linkage["kind"] == "original_av":
        media_linkage.update(original_source_audio_clock="passed", supplemental_clock_status=None,
                             physical_lip_synchrony_verified=False, trained_visual_parent_bound=False)
    return dict(status="saved_audio", link=model_link), media_linkage


def validation_media(case, stored, supplemental, package):
    case_id = case["case_id"]
    require(identity(stored, "fixed_target_class") == identity(case)
            and stored["model_status"] == "withheld"
            and stored["physical_lip_synchrony_verified"] is stored["trained_visual_parent_bound"] is False
            and stored["audio"]["samples"] == stored["valid_samples"]
            and stored["audio"]["sample_rate"] == 16000
            and stored["video"]["frames"] == len(stored["video"]["pts_ticks"]) > 0,
            "Validation original media or model scope differs")
    f037 = case_id == F037
    original_pass = stored["clock"]["verified"] is True
    require(original_pass is not f037 and
            (not f037 or stored["audio_outcome"] == "source_clock_measurement_failed"
             and stored["clock"]["source_halo_exceeds_tail"] is True and supplemental["passed"] is True),
            "Validation original audio-clock outcome differs")
    return dict(
        kind="original_av", source_audio_clock="supplement_pass" if f037 else "original_pass",
        original_source_audio_clock="failed" if f037 else "passed",
        supplemental_clock_status="passed" if f037 else None,
        select_case_id=case_id, physical_lip_synchrony_verified=False, trained_visual_parent_bound=False,
        reference_s=stored["reference"]["seconds"],
        link=member_link(package, "index.html", "冻结验证原媒体回放"),
        audio_link=media_link(package[0], stored["audio"], "本例原声 WAV"),
        video_link=media_link(package[0], stored["video"], "本例原画面预览"),
        supplemental_link=member_link(package, "result_R1.json", "F037 补充时基记录") if f037 else None,
    )


def numeric_evidence(case, row):
    require(identity(row) == identity(case) and row["status"] == case["status"], "Numeric audit row identity differs")
    if case["partition"] == "val":
        require(row["proof"] is row["pairs"] is row["directions"] is None, "Validation cannot carry numeric results")
        return dict(status="withheld", link=None, failure_reasons=[], pairs=None, directions=None)
    proof = row["proof"]["quality_report"]
    path = ROOT / proof["path"]
    report = json.loads(read(path, proof["sha256"]))
    require(report["case_id"] == case["case_id"] and report["sample_id"] == case["sample_id"]
            and report["target_class"] == case["target_class"] and len(row["pairs"]) == 4 and len(row["directions"]) == 2
            and report["numerical_results"]["status"] == row["local_quality_status"]
            and report["numerical_results"]["numerically_supported_under_policy"] is (case["status"] == "complete"),
            "Actual local numeric report differs")
    return dict(status="passed" if case["status"] == "complete" else "excluded",
                link=link(path, "本例数值核验原报告", proof["sha256"]),
                failure_reasons=row["failure_reasons"], pairs=row["pairs"], directions=row["directions"])


def coverage_gate(rows):
    policy = json.loads(read(POLICY, POLICY_SHA))
    terminal = json.loads(read(TERMINAL, TERMINAL_SHA))["statistics"]
    gate = policy["progression"]["validation_gate"]
    complete = [row for row in rows if row["status"] == "complete"]
    speaker_counts = Counter(row["speaker"] for row in complete)
    target_counts = Counter(row["target_class"] for row in complete)
    train = terminal["partitions"]["train"]
    require(len(complete) == train["complete_n"]
            and speaker_counts == {row["speaker"]: row["complete_n"] for row in train["logit"]["speakers"]}
            and target_counts == train["complete_by_target"], "Terminal coverage differs from actual joined cases")
    minimum_train = gate["minimum_complete_train_cases"]
    minimum_speaker = gate["minimum_complete_per_train_speaker"]
    minimum_target = gate["minimum_complete_per_target_class"]
    failed_speakers = {speaker: speaker_counts[speaker] for speaker in policy["cohort"]["expected_speakers"]["train"]
                       if speaker_counts[speaker] < minimum_speaker}
    passes_train = len(complete) >= minimum_train
    passes_speakers = not failed_speakers
    passes_targets = all(target_counts[name] >= minimum_target for name in policy["classes"])
    declared = terminal["progression_gate"]
    require((passes_train, passes_speakers, passes_targets) ==
            tuple(declared[k] for k in ("total_train_coverage_pass", "every_speaker_coverage_pass", "every_target_coverage_pass"))
            and declared["engineering_first_case_complete"] is True
            and declared["coverage_conditions_met"] is (passes_train and passes_speakers and passes_targets)
            and declared["coverage_conditions_met"] is False, "Frozen gate arithmetic differs")
    return dict(
        minimum_complete_train_cases=minimum_train, minimum_complete_per_train_speaker=minimum_speaker,
        minimum_complete_per_target_class=minimum_target, complete_train_cases=len(complete),
        complete_by_speaker=dict(sorted(speaker_counts.items())), complete_by_target=dict(sorted(target_counts.items())),
        failing_speakers=failed_speakers, coverage_conditions_met=False,
    )


def build():
    packages = {}
    sources = []
    for name, (folder, digest) in PACKAGES.items():
        directory = INTERP / folder
        manifest = directory / "manifest_R1.json"
        packages[name] = (directory, json.loads(read(manifest, digest)))
        sources.append(link(manifest, f"{folder} 原清单", digest))
    pages = {name: member(package, "index.html") for name, package in packages.items()}
    comparison = json.loads(member(packages["comparison"], "comparison_R1.json"))
    numeric = json.loads(member(packages["numeric"], "numeric_R1.json"))
    validation = payload(pages["validation"], "media-data")
    require(comparison["validation_execution_authorized"] is numeric["validation_execution_authorized"] is False
            and validation["validation_model_calls"] == 0 and validation["frozen_queue_sha256"] == QUEUE_SHA,
            "Original frozen validation gate differs")
    supplement = validation["f037_followup"]
    result = json.loads(member(packages["validation"], "result_R1.json"))
    require(supplement["case_id"] == result["case_id"] == F037 and result["partition"] == "val"
            and supplement["source"]["sha256"] == packages["validation"][1]["files"]["result_R1.json"]["sha256"]
            and supplement["passed"] is result["local_source_audio_clock_agreement"] is True
            and result["original_failure_retained"] is True and result["validation_inference_withheld"] is True
            and result["validation_model_calls"] == 0,
            "F037 original failure and supplement are not independently bound")
    val_rows = {row["case_id"]: row for row in validation["cases"]}
    require(len(val_rows) == len(validation["cases"]) == 8
            and set(val_rows) == {row["case_id"] for row in comparison["rows"] if row["partition"] == "val"}
            and len(comparison["rows"]) == len(numeric["rows"]) == 32
            and len({row["case_id"] for row in comparison["rows"]}) == 32,
            "Closed 32-case audio roster or 8-case validation media roster differs")

    rows = []
    for case, audit in zip(comparison["rows"], numeric["rows"]):
        status = case["status"]
        row = {k: case[k] for k in (*KEYS, "speaker", "session", "status", "reason", "logit", "probability")}
        row["reason_zh"] = case.get("reason_zh")
        row["numeric"] = numeric_evidence(case, audit)
        if status == "complete":
            require(case["partition"] == "train" and case["logit"] is not None and case["probability"] is not None,
                    "Completed training case lacks actual comparison")
            row["model"], row["media"] = train_media(case, packages, pages)
        else:
            require(case["logit"] is case["probability"] is None, "Non-completed comparison must remain null")
            if status == "withheld":
                row["model"] = dict(status="withheld", link=None)
                row["media"] = validation_media(case, val_rows[case["case_id"]], supplement, packages["validation"])
            else:
                require(status == "excluded_quality_gate" and case["partition"] == "train", "Unknown terminal status")
                row["model"] = dict(status="excluded", link=None)
                row["media"] = dict(kind="none", source_audio_clock="not_applicable", link=None,
                                    audio_link=None, video_link=None)
        rows.append(row)

    status_counts = Counter(row["status"] for row in rows)
    require(status_counts == {"complete": 17, "excluded_quality_gate": 7, "withheld": 8},
            "Original outcome status counts differ")
    train = [row for row in rows if row["partition"] == "train"]
    val = [row for row in rows if row["partition"] == "val"]
    media_summary = dict(
        train_saved_audio_model=sum(row["model"]["status"] == "saved_audio" for row in train),
        train_original_av=sum(row["media"]["kind"] == "original_av" for row in train),
        train_original_audio_only=sum(row["media"]["kind"] == "original_audio" for row in train),
        val_original_av=sum(row["media"]["kind"] == "original_av" for row in val),
        val_original_clock_pass=sum(row["media"]["original_source_audio_clock"] == "passed" for row in val),
        val_supplemental_clock_pass=sum(row["media"]["supplemental_clock_status"] == "passed" for row in val),
        val_inference_withheld=sum(row["model"]["status"] == "withheld" for row in val),
    )
    require(list(media_summary.values()) == [17, 2, 15, 8, 7, 1, 8], "Joined media scope differs")
    sources.extend((link(POLICY, "原冻结覆盖门槛", POLICY_SHA), link(TERMINAL, "封存训练终局汇总", TERMINAL_SHA)))
    return dict(
        schema_version=1, rows=rows, summaries=comparison["summaries"], numeric_summary=numeric["summary"],
        media_summary=media_summary, coverage_gate=coverage_gate(rows), sources=sources,
        comparison_view_link=member_link(packages["comparison"], "index.html", "冻结队列实际干预对照"),
        numeric_view_link=member_link(packages["numeric"], "index.html", "冻结队列逐项数值核验"),
        validation_view_link=member_link(packages["validation"], "index.html", "冻结验证原媒体与 F037 补充"),
        summary_scope=comparison["summary_scope"],
        frozen_primary=comparison["frozen_primary"], frozen_secondary=comparison["frozen_secondary"],
        validation_execution_authorized=False, trained_visual_parent_bound=False,
        physical_lip_synchrony_verified=False, model_calls=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute the saved frozen evidence join")
    args = parser.parse_args()
    encoded = (json.dumps(build(), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    if args.check:
        require(OUTPUT.read_bytes() == encoded, "Saved evidence entry differs")
        print("Frozen evidence entry reproduced")
    else:
        with OUTPUT.open("xb") as stream:
            stream.write(encoded)
        print(OUTPUT)


if __name__ == "__main__":
    main()
