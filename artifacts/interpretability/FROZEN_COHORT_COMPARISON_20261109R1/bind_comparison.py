"""Project the frozen audio outcomes and existing replay links without model calls."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import mean, median


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INTERP = HERE.parent
OUT = HERE / "comparison_R1.json"
SUMMARY = INTERP / "RUNTIME_V4_PROGRESS_20261106R1/summary_70_R1"
REPLAY = INTERP / "ENDPOINT_COHORT_FULL_REPLAY_20261108R1"
SUMMARY_SHA = "c8842a445965ac6f6cd6e05a836c1ebafc1e957a095849489faee84f511a67a7"
QUEUE_SHA = "265b00fc32a3f3b31c3fa84cbb5737f75d9c0115c01ce27152419f23f8bfd303"
REPLAY_SHA = "dfde181d3272cf88cf8f6531e72f6f1798fd3899dbebc7e6afa72e73b239ae78"
F007 = "fold0:train:Ses03F_impro02_F007:hap"
SPECIAL = {
    F007: (INTERP / "F007_EXPLANATION_WORKBENCH_20261109R1", "F007 整句解释与核验",
           "2c45a08564c0eb19fc6090b254d2e65bc162f95ce0596a832d55a2db5e0c51cd"),
    "fold0:val:Ses02M_impro01_F015:neu": (
        INTERP / "FROZEN_VAL_F015_PREVIEW_20261109R1", "F015 原媒体预览",
        "575d828e52ad94adc6f30b5f7aa6ae7cd855a154db4aa28025a372eb267f1929"),
    "fold0:val:Ses02F_impro01_F020:ang": (
        INTERP / "FROZEN_VAL_F020_PREVIEW_20261109R1", "F020 原媒体预览",
        "1c554b80fb102cc9dedbe835559207f0fbb0d189f17974108c71c5a14fb914f0"),
}
SUFFIXES = {"probability": "probability_drop_pp", "logit": "logit_drop"}
EFFECT_KEYS = [
    role + "_" + unit for unit in SUFFIXES.values()
    for role in ("target", "low", "random", "target_minus_random", "target_minus_low")
]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_pinned(path, expected, size=None):
    path = path.resolve(strict=True)
    actual = path.stat().st_size
    require(path.is_relative_to(ROOT) and path.is_file() and 0 < actual <= 2 * 1024**2
            and (size is None or actual == size), f"Out-of-scope file or byte count: {path.name}")
    raw = path.read_bytes()
    require(len(raw) == actual and sha(raw) == expected, f"Pinned bytes differ: {path.name}")
    return raw


def read_member(base, manifest, relative):
    entry = manifest["files"][relative]
    return read_pinned(base / relative, entry["sha256"], entry["bytes"])


def link(path, label, content):
    return dict(label=label, href=os.path.relpath(path, HERE).replace("\\", "/"), sha256=sha(content))


def source(path, digest):
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=digest)


def special_link(case_id, sources):
    directory, label, expected = SPECIAL[case_id]
    path = directory / "manifest_R1.json"
    manifest = json.loads(read_pinned(path, expected))
    sources.append(source(path, expected))
    if case_id == F007:
        evidence = json.loads(read_member(directory, manifest, "verification_R1.json"))
        require(evidence["case_id"] == case_id and evidence["local_assessment_passed"]
                and evidence["trained_visual_parent_bound"] is False, "F007 workbench identity differs")
    else:
        evidence = json.loads(read_member(directory, manifest, "preview_receipt_R1.json"))
        require(evidence["case_id"] == case_id and evidence["partition"] == "val"
                and evidence["validation_inference_withheld"] is True and evidence["validation_model_calls"] == 0
                and evidence["frozen_queue_sha256"] == QUEUE_SHA, "Validation media preview scope differs")
    return link(directory / "index.html", label, read_member(directory, manifest, "index.html"))


def numbers(row, verified_effects, suffix):
    result = {role: row[role + "_" + suffix] for role in ("target", "low", "random", "target_minus_random")}
    require(all(type(v) in (int, float) and math.isfinite(v) for v in result.values())
            and result["target_minus_random"] == result["target"] - result["random"]
            and row["target_minus_low_" + suffix] == result["target"] - result["low"]
            and verified_effects["target_" + suffix] == {role: result[role] for role in ("target", "low", "random")}
            and verified_effects["target_minus_random_" + suffix] == result["target_minus_random"]
            and verified_effects["target_minus_low_" + suffix] == row["target_minus_low_" + suffix],
            "Saved paired arithmetic differs from accepted independent effects")
    return result


def aggregate(rows, unit, reference_macro):
    cases = [row for row in rows if row[unit] is not None]
    values = [row[unit]["target_minus_random"] for row in cases]
    speakers = defaultdict(list)
    for row, value in zip(cases, values):
        speakers[row["speaker"]].append(value)
    macro = mean(mean(group) for group in speakers.values())
    require(len(cases) == 17 and len(speakers) == 6
            and math.isclose(macro, reference_macro, rel_tol=0, abs_tol=1e-12),
            "Recomputed complete cases or frozen speaker macro differ")
    return dict(positive=sum(x > 0 for x in values), negative=sum(x < 0 for x in values),
                zero=sum(x == 0 for x in values), mean=mean(values), median=median(values),
                speaker_macro_mean=reference_macro)


def build():
    queue_path = INTERP / "ENDPOINT_COHORT_PROTOCOL_001_20261105/source_bound_queue_R1.json"
    queue = json.loads(read_pinned(queue_path, QUEUE_SHA))
    summary_path, replay_path = SUMMARY / "manifest.json", REPLAY / "manifest_R1.json"
    summary_manifest = json.loads(read_pinned(summary_path, SUMMARY_SHA))
    replay_manifest = json.loads(read_pinned(replay_path, REPLAY_SHA))
    raw_summary = read_member(SUMMARY, summary_manifest, "summary.json")
    summary = json.loads(raw_summary)
    raw_index = read_member(REPLAY, replay_manifest, "index.html")
    payloads = re.findall(rb'<script id="browser-payload" type="application/json">([^<]+)</script>', raw_index)
    require(len(payloads) == 1, "Expected one accepted browser metadata payload")
    browser = json.loads(payloads[0])
    require(browser["summary_manifest_sha256"] == SUMMARY_SHA
            and summary["validation_execution_authorized"] is False
            and summary["statistics"]["progression_gate"]["coverage_conditions_met"] is False
            and summary["outer"]["event_count"] == 70, "Expected original closed train snapshot and validation gate")
    frozen = summary["statistics"]["case_rows"]
    queue_rows = {row["case_id"]: row for row in queue["cases"]}
    require(len(frozen) == len(browser["rows"]) == len(queue_rows) == 32
            and set(queue_rows) == {row["case_id"] for row in frozen}, "Frozen roster differs")
    bindings = {row["case_id"]: row for row in summary["outer"]["row_bindings"]}
    verdicts = {row["sha256"]: row["path"] for row in summary["outer"]["registered_verdict_snapshots"]}
    require(len(bindings) == 24 and len(verdicts) == 23, "Unexpected terminal or verdict coverage")
    sources = [
        source(queue_path, QUEUE_SHA), source(summary_path, SUMMARY_SHA),
        source(SUMMARY / "summary.json", sha(raw_summary)), source(replay_path, REPLAY_SHA),
        source(REPLAY / "index.html", sha(raw_index)),
    ]
    rows = []
    for row, displayed in zip(frozen, browser["rows"]):
        case_id = row["case_id"]
        original = queue_rows[case_id]
        status = row["status"]
        fields = ("case_id", "status", "partition", "target_class", "speaker", "session") + tuple(EFFECT_KEYS)
        require(all(row[key] == displayed[key] for key in fields)
                and (row["partition"], row["target_class"], row["speaker"], row["session"], displayed["sample_id"])
                == tuple(original[key] for key in ("partition", "fixed_target_class", "speaker", "session", "sample_id")),
                f"Saved browser or frozen identity differs for {case_id}")
        item = dict(case_id=case_id, sample_id=original["sample_id"], partition=row["partition"],
                    target_class=row["target_class"], speaker=row["speaker"], session=row["session"],
                    status=status, reason=row["reason"], probability=None, logit=None, link=None, proof=None)
        if status == "complete":
            binding = bindings[case_id]
            view = displayed["view"]
            require(view["case_manifest_sha256"] == binding["case_manifest_sha256"]
                    and view["reader_verdict_sha256"] == binding["reader_verdict_sha256"]
                    and re.fullmatch(r"browser_R1/pages/case-[0-9]{2}\.html", view["bundled_page"]),
                    "Completed case replay has no accepted binding")
            if case_id == F007:
                path = INTERP / "COHORT_ENGINEERING_PHASE_B_001_20261105/actual_readback_R2.json"
                verdict = json.loads(read_pinned(path, binding["reader_verdict_sha256"]))
                require(verdict["case_manifest_sha256"] == binding["case_manifest_sha256"],
                        "Engineering first case manifest differs")
                sources.append(source(path, binding["reader_verdict_sha256"]))
            else:
                path = verdicts[binding["reader_verdict_sha256"]]
                raw = read_member(SUMMARY, summary_manifest, path)
                require(sha(raw) == binding["reader_verdict_sha256"], "Strict reader verdict digest differs")
                verdict = json.loads(raw)
                require(verdict["case_id"] == case_id and verdict["manifest_sha256"] == binding["case_manifest_sha256"],
                        "Registered complete case manifest differs")
            require(verdict["status"] == "passed" and verdict["endpoint_status"] == "complete"
                    and verdict["controls_executed"], "Accepted verdict is not a complete five-condition case")
            for unit, suffix in SUFFIXES.items():
                item[unit] = numbers(row, verdict["effects"], suffix)
            item["proof"] = dict(case_manifest_sha256=binding["case_manifest_sha256"],
                                 reader_verdict_sha256=binding["reader_verdict_sha256"],
                                 replay_source_sha256=view["source_sha256"])
            bundled = view["bundled_page"]
            item["link"] = special_link(case_id, sources) if case_id in SPECIAL else link(
                REPLAY / bundled, "五条件音频回放", read_member(REPLAY, replay_manifest, bundled))
        else:
            require(all(row[key] is None for key in EFFECT_KEYS) and displayed["view"] is None,
                    "Noncomplete rows must retain null effects and no model replay")
            if status == "excluded_quality_gate":
                binding = bindings[case_id]
                raw = read_member(SUMMARY, summary_manifest, verdicts[binding["reader_verdict_sha256"]])
                verdict = json.loads(raw)
                require(sha(raw) == binding["reader_verdict_sha256"] and verdict["case_id"] == case_id
                        and verdict["endpoint_status"] == status and verdict["effects"] is None
                        and verdict["controls_executed"] is False
                        and verdict["local_quality"] == "numerical_mismatch_under_policy",
                        "Expected an accepted local numeric exclusion without intervention results")
                item["reason_zh"] = "局部数值检查未达到冻结门槛，未执行五条件干预。"
            else:
                require(status == "not_executed" and row["partition"] == "val" and case_id not in bindings,
                        "Expected an unexecuted frozen validation row")
                item.update(status="withheld", reason_zh="冻结训练覆盖门槛未通过，验证推理暂缓。")
                if case_id in SPECIAL:
                    item["link"] = special_link(case_id, sources)
        rows.append(item)
    require(Counter(row["status"] for row in rows) == {"complete": 17, "excluded_quality_gate": 7, "withheld": 8}
            and sum(row["link"] is not None for row in rows) == 19, "Unexpected complete, excluded or preview count")
    train = summary["statistics"]["partitions"]["train"]
    summaries = {
        unit: aggregate(rows, unit, train[key]["primary_target_minus_random"]["speaker_macro_mean"])
        for unit, key in (("probability", "probability_pp"), ("logit", "logit"))
    }
    return dict(
        schema_version=1, rows=rows, summaries=summaries, sources=sources,
        summary_scope="17 个完整训练案例。均值和中位数按案例描述，冻结主汇总另按说话人等权。",
        frozen_primary="target_minus_random_logit_drop", frozen_secondary="target_minus_random_probability_drop_pp",
        validation_execution_authorized=False, cross_runtime_equivalence_verified=False,
        model_calls=0, model_weights_read=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute and compare saved comparison data")
    check = parser.parse_args().check
    encoded = (json.dumps(build(), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    if check:
        require(OUT.read_bytes() == encoded, "Saved comparison payload differs")
        print("Frozen comparison payload reproduced")
    else:
        with OUT.open("xb") as stream:
            stream.write(encoded)
        print(OUT)


if __name__ == "__main__":
    main()
