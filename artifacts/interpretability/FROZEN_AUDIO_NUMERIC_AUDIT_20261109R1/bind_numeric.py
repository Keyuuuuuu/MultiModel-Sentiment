"""Read and recompute the frozen audio case's saved local checks, without models."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INTERP = HERE.parent
OUT = HERE / "numeric_R1.json"
SUMMARY = INTERP / "RUNTIME_V4_PROGRESS_20261106R1/summary_70_R1"
PRODUCER = INTERP / "ENDPOINT_COHORT_TRAIN_EXECUTION_001_20261105"
FIRST = INTERP / "COHORT_ENGINEERING_PHASE_B_001_20261105"
FIRST_ID = "fold0:train:Ses03F_impro02_F007:hap"
SUMMARY_SHA = "c8842a445965ac6f6cd6e05a836c1ebafc1e957a095849489faee84f511a67a7"
QUEUE_SHA = "265b00fc32a3f3b31c3fa84cbb5737f75d9c0115c01ce27152419f23f8bfd303"
METHOD_SHA = "927934f1aa583b51159897ebcff5b849e7a93bf4dcead3fb6aaea319e289aad1"
POLICY_SHA = "13e3f6323dfb97eac7b4a1c07d2ff089ccae210b22f73c7db943f73ce76aa532"
STEPS = ("0.00003", "0.00001")
DIAGNOSTIC = "0.0001"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, expected, size=None):
    target = path.resolve(strict=True)
    length = target.stat().st_size
    require(target.is_relative_to(ROOT) and target.is_file() and 0 < length <= 256 * 1024
            and (size is None or length == size), f"Out-of-scope metadata file: {path}")
    raw = target.read_bytes()
    require(len(raw) == length and sha(raw) == expected, f"Saved bytes differ: {path}")
    return raw


def member(directory, manifest, name):
    pin = manifest["files"][name]
    return read(directory / name, pin["sha256"], pin["bytes"])


def source(path, digest):
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=digest)


def policy_for(method):
    local = method["local_numerical_check"]
    require(local["direction_count"] == 2 and local["direction_generator"] == "Generator(PCG64(2026))"
            and local["assessment_h_decimals"] == list(STEPS)
            and local["diagnostic_h_decimals"] == [DIAGNOSTIC], "Frozen direction method differs")
    return dict(schema_version=1, policy_id=method["policy_id"] + "_LOCAL_FD", method_policy_sha256=METHOD_SHA,
                atol=local["absolute_tolerance"], rtol=local["relative_tolerance"],
                direction_stability_atol=.004, direction_stability_rtol=.10,
                quantization_floor=local["resolved_signal_floor"])


def recompute(report, policy):
    numerical = report["numerical_results"]
    pairs = numerical["pairs"]
    require([(p["direction_index"], p["h_decimal"], p["role"]) for p in pairs]
            == [(d, h, "diagnostic_only" if h == DIAGNOSTIC else "assessment")
                for d in (0, 1) for h in (DIAGNOSTIC, *STEPS)]
            and numerical["diagnostic_step_affects_acceptance"] is False,
            "Unexpected diagnostic or assessment membership")
    retained = []
    for pair in pairs:
        if pair["role"] != "assessment":
            continue
        step = pair["h_decimal"]
        plus, minus, dot = (pair[k] for k in ("target_plus_logit", "target_minus_logit", "effective_gradient_dot"))
        require(all(type(v) in (int, float) and math.isfinite(v) for v in (plus, minus, dot)),
                "Finite saved logits and directional projection required")
        fd = (plus - minus) / (2 * float(step))
        residual = fd - dot
        error = abs(residual)
        limit = policy["atol"] + policy["rtol"] * max(abs(fd), abs(dot))
        agree, resolved = error <= limit, abs(dot) > policy["quantization_floor"]
        require((plus - minus, fd, residual, error, limit) == tuple(pair[k] for k in (
                    "logit_difference_FP64", "finite_difference_FP64", "residual_FD_minus_effective_dot",
                    "absolute_error", "absolute_error_limit"))
                and pair["numerical_agreement"] is agree and pair["resolved_above_declared_floor"] is resolved,
                "Saved local residual, threshold or flags differ from exact policy arithmetic")
        retained.append(dict(direction=pair["direction_index"], step=step, fd=fd, dot=dot, residual=residual,
                             error=error, limit=limit, agreement=agree, resolved=resolved))

    directions = []
    require([d["direction_index"] for d in numerical["directions"]] == [0, 1],
            "Expected two ordered saved directions")
    for direction, saved in enumerate(numerical["directions"]):
        left, right = retained[2 * direction:2 * direction + 2]
        diff = abs(left["fd"] - right["fd"])
        limit = policy["direction_stability_atol"] + policy["direction_stability_rtol"] * max(
            abs(left["fd"]), abs(right["fd"]))
        stable = diff <= limit
        require(saved["last_two_h"] == list(STEPS) and saved["FD_difference"] == diff
                and saved["stability_limit"] == limit and saved["stable"] is stable
                and saved["all_assessment_pairs_agree"] is (left["agreement"] and right["agreement"])
                and saved["all_assessment_pairs_resolved"] is (left["resolved"] and right["resolved"]),
                "Saved direction stability or per-direction flags differ")
        directions.append(dict(direction=direction, fd_difference=diff, limit=limit, stable=stable))

    agree = all(p["agreement"] for p in retained)
    stable = all(d["stable"] for d in directions)
    resolved = all(p["resolved"] for p in retained)
    passed = agree and stable and resolved
    statuses = (
        ("agreement", agree, "numerical_mismatch_under_policy"),
        ("stability", stable, "unstable_last_two_steps_under_policy"),
        ("resolution", resolved, "absolute_agreement_only_unresolved"),
    )
    failure_reasons = [reason for reason, passed_rule, _ in statuses if not passed_rule]
    local_status = next((reason for _, passed_rule, reason in statuses if not passed_rule),
                        "local_directional_agreement_under_policy")
    require(numerical["all_last_two_pairs_agree"] is agree and numerical["all_directions_stable"] is stable
            and numerical["all_last_two_pairs_resolved"] is resolved
            and numerical["numerically_supported_under_policy"] is passed
            and numerical["admission_status"] == ("passed_local_directional_check" if passed else "excluded_quality_gate")
            and numerical["status"] == local_status, "Saved case quality gate differs")
    return retained, directions, passed, local_status, failure_reasons


def read_case(directory, binding, verdict_path, event_sha, policy, frozen):
    path = directory / "manifest.json"
    manifest = json.loads(read(path, binding["case_manifest_sha256"]))
    raw_worker = member(directory, manifest, "worker_manifest.json")
    worker = json.loads(raw_worker)
    for name in ("quality/report.json", "quality/manifest.json", "quality/policy.json"):
        require(manifest["files"][name] == worker["files"][name], f"Worker and sealed case disagree on {name}")
    raw_quality_manifest = member(directory, manifest, "quality/manifest.json")
    quality_manifest = json.loads(raw_quality_manifest)
    require(quality_manifest["files"]["report.json"] == manifest["files"]["quality/report.json"]
            and quality_manifest["files"]["policy.json"] == manifest["files"]["quality/policy.json"],
            "Quality manifest does not pin the report and policy")
    raw_policy = member(directory, manifest, "quality/policy.json")
    require(sha(raw_policy) == POLICY_SHA and json.loads(raw_policy) == policy,
            "Exact frozen arithmetic policy differs")
    raw_report = member(directory, manifest, "quality/report.json")
    report = json.loads(raw_report)
    require((report["case_id"], report["sample_id"], report["target_class"], report["target_index"])
            == tuple(frozen[k] for k in ("case_id", "sample_id", "fixed_target_class", "fixed_target_index"))
            and report["provided_frozen_cohort_record_sha256"] == frozen["frozen_cohort_record_sha256"]
            and report["method_policy_sha256"] == METHOD_SHA and report["policy_sha256"] == POLICY_SHA,
            "Actual quality source case, target or frozen record differs")
    verdict = json.loads(read(verdict_path, binding["reader_verdict_sha256"]))
    require(verdict["status"] == "passed" and verdict["endpoint_status"] in {"complete", "excluded_quality_gate"},
            "Saved independent verdict is not an assessed terminal case")
    if frozen["case_id"] == FIRST_ID:
        require(verdict["case_manifest_sha256"] == binding["case_manifest_sha256"]
                and verdict["independent_array_and_source_readback"], "Original first case readback differs")
    else:
        require(verdict["case_id"] == frozen["case_id"] and verdict["manifest_sha256"] == binding["case_manifest_sha256"]
                and verdict["queue_sha256"] == QUEUE_SHA and verdict["method_policy_sha256"] == METHOD_SHA
                and verdict["frozen_cohort_source_authenticated"] and verdict["actual_trained_parent_bound"],
                "Registered actual reader binding differs")
    proof = dict(case_manifest=source(path, binding["case_manifest_sha256"]),
                 worker_manifest=source(directory / "worker_manifest.json", sha(raw_worker)),
                 quality_manifest=source(directory / "quality/manifest.json", sha(raw_quality_manifest)),
                 quality_report=source(directory / "quality/report.json", sha(raw_report)),
                 reader_verdict=source(verdict_path, binding["reader_verdict_sha256"]),
                 registered_event_sha256=event_sha)
    return report, verdict, proof


def build():
    path_summary = SUMMARY / "manifest.json"
    manifest = json.loads(read(path_summary, SUMMARY_SHA))
    raw_summary = member(SUMMARY, manifest, "summary.json")
    summary = json.loads(raw_summary)
    raw_events = member(SUMMARY, manifest, "events_snapshot.jsonl")
    event_rows = [json.loads(line) for line in raw_events.splitlines()]
    require(len(event_rows) == summary["outer"]["event_count"] == 70
            and sha(raw_events) == summary["outer"]["event_snapshot_sha256"]
            and summary["validation_execution_authorized"] is False
            and summary["statistics"]["progression_gate"]["coverage_conditions_met"] is False,
            "Frozen terminal snapshot or withheld validation status differs")
    path_queue = INTERP / "ENDPOINT_COHORT_PROTOCOL_001_20261105/source_bound_queue_R1.json"
    queue = json.loads(read(path_queue, QUEUE_SHA))
    path_method = ROOT / "configs/interpretability_endpoint_cohort_v1.json"
    method = json.loads(read(path_method, METHOD_SHA))
    policy = policy_for(method)
    roster = {row["case_id"]: row for row in queue["cases"]}
    cases = summary["statistics"]["case_rows"]
    events = {event["case_id"]: event for event in event_rows if event["kind"] == "case_registered"}
    bindings = {item["case_id"]: item for item in summary["outer"]["row_bindings"]}
    snapshots = {item["sha256"]: item["path"] for item in summary["outer"]["registered_verdict_snapshots"]}
    require(len(cases) == len(roster) == 32 and {r["case_id"] for r in cases} == set(roster)
            and len(events) == len(snapshots) == 23 and set(bindings) == {FIRST_ID, *events},
            "Frozen roster or registered verdict inventory differs")
    rows = []
    for saved in cases:
        case_id, status, partition = (saved[key] for key in ("case_id", "status", "partition"))
        frozen = roster[case_id]
        require(saved["target_class"] == frozen["fixed_target_class"] and partition == frozen["partition"],
                "Frozen summary and queue identity differs")
        row = dict(case_id=case_id, sample_id=frozen["sample_id"], target_class=saved["target_class"],
                   partition=partition, status=status, pairs=None, directions=None, proof=None,
                   local_quality_status=None, failure_reasons=[])
        if partition == "val":
            require(status == "not_executed" and case_id not in bindings, "A validation row has actual evidence")
            row["status"] = "withheld"
            rows.append(row)
            continue
        require(partition == "train" and status in {"complete", "excluded_quality_gate"},
                "Unexpected frozen train terminal")
        binding = bindings[case_id]
        if case_id == FIRST_ID:
            directory, verdict_path, event_sha = FIRST / "execution_R1/case", FIRST / "actual_readback_R2.json", None
        else:
            event = events[case_id]
            event_sha = event["event_sha256"]
            require(event_sha == binding["event_sha256"] and event["status"] == status
                    and event["case_manifest_sha256"] == binding["case_manifest_sha256"]
                    and event["verdict_sha256"] == binding["reader_verdict_sha256"]
                    and re.fullmatch(r"p/(0[1-9]|1[0-9]|2[0-3])", event["case_path"]),
                    "Registered event does not bind the terminal case")
            directory = PRODUCER / event["case_path"]
            verdict_path = SUMMARY / snapshots[binding["reader_verdict_sha256"]]
            require(manifest["files"][verdict_path.relative_to(SUMMARY).as_posix()]["sha256"]
                    == binding["reader_verdict_sha256"], "Snapshot manifest does not pin the accepted verdict")
        report, verdict, proof = read_case(directory, binding, verdict_path, event_sha, policy, frozen)
        pairs, directions, passed, local, reasons = recompute(report, policy)
        require(verdict["endpoint_status"] == status and verdict["local_quality"] == local
                and passed is (status == "complete") and verdict["controls_executed"] is passed,
                "Recomputed threshold or intervention gate differs from frozen terminal case")
        row.update(pairs=pairs, directions=directions, proof=proof, local_quality_status=local, failure_reasons=reasons)
        rows.append(row)

    counts = Counter(row["status"] for row in rows)
    require(counts == {"complete": 17, "excluded_quality_gate": 7, "withheld": 8},
            "Frozen assessment counts differ")
    fail_counts = Counter(reason for row in rows for reason in row["failure_reasons"])
    assessment_count = sum(len(row["pairs"] or []) for row in rows)
    return dict(
        schema_version=1, rows=rows, policy=policy,
        summary=dict(assessed=24, passed=17, excluded=7, withheld=8, assessment_pairs=assessment_count,
                     diagnostic_pairs_omitted=48,
                     fail_counts={name: fail_counts[name] for name in ("agreement", "stability", "resolution")}),
        sources=[
            source(path_summary, SUMMARY_SHA), source(SUMMARY / "summary.json", sha(raw_summary)),
            source(SUMMARY / "events_snapshot.jsonl", sha(raw_events)), source(path_queue, QUEUE_SHA),
            source(path_method, METHOD_SHA),
        ],
        scope="只复算已保存的四项局部数值检查。差商使用真实保存分数，梯度点积沿用保存值。失败原因可重叠。",
        validation_execution_authorized=False, full_gradient_certificate=False,
        ranking_certificate=False, explanation_faithfulness_verified=False,
        cross_runtime_equivalence_verified=False, model_calls=0, raw_tensors_or_weights_read=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute and compare saved numeric audit")
    check = parser.parse_args().check
    encoded = (json.dumps(build(), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    if check:
        require(OUT.read_bytes() == encoded, "Saved numeric audit differs")
        print("Frozen audio numeric audit reproduced")
    else:
        with OUT.open("xb") as stream:
            stream.write(encoded)
        print(OUT)


if __name__ == "__main__":
    main()
