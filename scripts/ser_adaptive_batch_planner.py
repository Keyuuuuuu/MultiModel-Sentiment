"""Offline queue proposals and validation-only experiment review.

This module cannot start, extend or stop a paid task. The actual executor must
independently validate fresh admission, immutable source and activity receipts.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re

IDENTITY = ("dataset", "protocol", "manifest_sha256", "split_sha256", "fold", "seed", "classes")
SCORES = ("uar", "wa", "macro_f1")
SHA = re.compile(r"[a-f0-9]{64}")

def number(value, name, low=0.0, high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Finite numeric " + name + " required")
    if value < low or (high is not None and value > high):
        raise ValueError("Out of range " + name)
    return float(value)

def identity(result):
    for name in (*IDENTITY, "experiment_id", "config_sha256", "source_sha256", "partition", "status"):
        if name not in result:
            raise ValueError("Missing result identity: " + name)
    if result["dataset"] not in {"iemocap", "crema"}:
        raise ValueError("Separate supported datasets required")
    expected = ["ang", "hap", "neu", "sad"] if result["dataset"] == "iemocap" else ["ang", "dis", "fea", "hap", "neu", "sad"]
    if result["classes"] != expected:
        raise ValueError("Dataset class vocabulary/order mismatch")
    if type(result["fold"]) is not int or result["fold"] not in range(5):
        raise ValueError("Fold 0..4 required")
    if type(result["seed"]) is not int or result["seed"] < 0:
        raise ValueError("Integer seed required")
    if not result["experiment_id"] or not result["protocol"]:
        raise ValueError("Nonempty experiment and protocol required")
    for name in ("manifest_sha256", "split_sha256", "config_sha256", "source_sha256"):
        if not isinstance(result[name], str) or SHA.fullmatch(result[name]) is None:
            raise ValueError("Exact SHA256 required: " + name)
    if result["partition"] not in {"val", "test"} or result["status"] not in {"completed", "failed"}:
        raise ValueError("Unsupported result partition/status")
    return {k: deepcopy(result[k]) for k in IDENTITY}

def metrics(result):
    values = result.get("metrics", {})
    missing = [key for key in (*SCORES, "n") if key not in values]
    if missing:
        return None, missing
    clean = {key: number(values[key], key, high=1.0) for key in SCORES}
    if type(values["n"]) is not int or values["n"] < 1:
        raise ValueError("Positive actual validation count required")
    clean["n"] = values["n"]
    for name in ("precision", "recall", "f1"):
        if name in values:
            if len(values[name]) != len(result["classes"]):
                raise ValueError("Classwise metric vocabulary mismatch")
            for value in values[name]:
                number(value, name, high=1.0)
    if "support" in values:
        support = values["support"]
        if (len(support) != len(result["classes"]) or
                any(type(v) is not int or v < 1 for v in support) or sum(support) != clean["n"]):
            raise ValueError("All classes and exact validation support required")
    return clean, []

def comparable(candidate, reference):
    left, right = identity(candidate), identity(reference)
    if any(left[key] != right[key] for key in IDENTITY):
        raise ValueError("Different dataset/protocol/cohort/fold/seed cannot be ranked")
    if candidate["partition"] != "val" or reference["partition"] != "val":
        raise ValueError("Test evidence cannot select a revision")
    cm, c_missing = metrics(candidate)
    rm, r_missing = metrics(reference)
    if c_missing or r_missing:
        raise ValueError("Complete comparable validation metrics required")
    if cm["n"] != rm["n"]:
        raise ValueError("Validation prediction counts differ")
    return cm, rm

def propose_queue(strategy, context, max_jobs=16):
    if type(max_jobs) is not int or not 1 <= max_jobs <= 32:
        raise ValueError("Bounded proposal size required")
    owner = context.get("owner_state", "unknown")
    if owner not in {"none", "active", "unknown"}:
        raise ValueError("Unknown owner state")
    if owner != "none":
        return dict(action="observe_existing_owner_only" if owner == "active" else "resolve_owner_first",
                    proposed_jobs=[],dispatch_allowed=False)
    jobs = strategy["jobs"]
    ids = [j["job_id"] for j in jobs]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate strategy job IDs")
    known = set(ids)
    for job in jobs:
        if set(job["depends_on"]) - known:
            raise ValueError("Unregistered dependency")
    completed = set(context.get("completed_jobs", []))
    if completed - known:
        raise ValueError("Unregistered completion identity")
    flags = context.get("ready_flags", {})
    proposed, blocked = [], {}
    # These are next-job proposals, not permissions or an admission receipt.
    for job in sorted(jobs, key=lambda j: (-j["priority"], j["job_id"])):
        jid = job["job_id"]
        if jid in completed:
            continue
        reasons = ["missing:" + f for f in job["requires"] if flags.get(f) is not True]
        reasons += ["dependency:" + k for k in job["depends_on"] if k not in completed]
        if job.get("test_enabled"):
            reasons.append("test_requires_separate_locked_release")
        if reasons:
            blocked[jid] = reasons
        elif len(proposed) < max_jobs:
            proposed.append(deepcopy(job))
    return dict(action="prepare_or_admit_exact_finite_batch" if proposed else "finish_readiness_locally",
                proposed_jobs=proposed,blocked_jobs=blocked,dispatch_allowed=False,
                financial_admission_performed=False,executor_integration_ready=False)

def review_result(result, reference=None, thresholds=None):
    context = identity(result)
    decision = dict(identity=context,experiment_id=result["experiment_id"],
                    result_partition=result["partition"],source_sha256=result["source_sha256"],
                    config_sha256=result["config_sha256"],dispatch_allowed=False,
                    new_config_must_be_sealed_before_execution=True,scientific_promotion=False)
    if result["partition"] == "test":
        decision.update(action="report_only_no_tuning",next_candidate_proposals=[],
                        reason="Keep locked-test evaluation separate from method and parameter selection")
        return decision
    if result["status"] == "failed":
        decision.update(action="preserve_and_diagnose",next_candidate_proposals=[],
                        reason="Failure is not a validation score; preserve logs/source/claims before repair")
        return decision
    scores, missing = metrics(result)
    if missing or result.get("evidence_verified") is not True:
        decision.update(action="collect_missing_evidence",missing_metric_fields=missing,
                        next_candidate_proposals=[],reason="Unverified or incomplete evidence cannot drive promotion")
        return decision
    decision["validation_metrics"] = scores
    proposals = []
    timing = result.get("timing", {})
    if "gpu_seconds" in timing:
        seconds = number(timing["gpu_seconds"], "gpu_seconds")
        decision["measured_gpu_seconds"] = seconds
    if "data_wait_fraction" in timing:
        wait = number(timing["data_wait_fraction"], "data_wait_fraction", high=1)
        if wait > .2:
            proposals.append("profile_input_pipeline_before_next_sealed_batch")
    if "samples_per_second" in timing:
        decision["measured_samples_per_second"] = number(timing["samples_per_second"], "samples_per_second")
    mode = result.get("train_metric_mode")
    if mode == "eval_no_augmentation_same_metric_definition" and "train_metrics" in result:
        train_uar = number(result["train_metrics"]["uar"], "train_uar", high=1)
        decision["train_val_UAR_gap_pp"] = 100 * (train_uar - scores["uar"])
        decision["gap_causal_interpretation"] = "Observation only; not proof of overfitting or speaker bias"
    else:
        decision["train_val_gap_status"] = "not_compared_without_matching_eval_metric_definition"
    if reference is None:
        decision.update(action="register_reference_then_continue_prepared_comparisons",
                        next_candidate_proposals=proposals)
        return decision
    if reference.get("evidence_verified") is not True or reference.get("status") != "completed":
        raise ValueError("Verified completed reference required")
    scores, ref = comparable(result, reference)
    limits = thresholds or dict(min_mean_uar_gain=.005, max_fold_uar_drop=.01, max_mean_f1_drop=.005)
    delta = {key + "_pp": 100 * (scores[key] - ref[key]) for key in SCORES}
    decision.update(reference_experiment=reference["experiment_id"],delta=delta)
    if (scores["uar"] - ref["uar"] >= limits["min_mean_uar_gain"] and
            scores["macro_f1"] - ref["macro_f1"] >= -limits["max_mean_f1_drop"]):
        action = "confirm_on_required_validation_folds"
    elif scores["uar"] - ref["uar"] < -limits["max_fold_uar_drop"]:
        action = "deprioritize_or_revise_one_hypothesis_next_batch"
    else:
        action = "review_validation_errors_and_cost_before_one_revision"
    decision.update(action=action,next_candidate_proposals=proposals,
                    reason="Single-fold decision is provisional; multi-fold promotion gate still applies")
    return decision

def paired_promotion(candidates, references, policy):
    required = policy["required_screening_folds"]
    if len(set(required)) != len(required) or not required:
        raise ValueError("Unique required screening folds")
    maps = []
    for values in (candidates, references):
        mapping = {}
        group = None
        for row in values:
            identity(row)
            if row["partition"] != "val":
                raise ValueError("Test cannot select a method")
            if row["fold"] not in required or row["fold"] in mapping:
                raise ValueError("Duplicate or unexpected validation fold")
            if row["status"] != "completed" or row.get("evidence_verified") is not True or metrics(row)[1]:
                raise ValueError("Verified complete validation results required")
            signature = tuple(json.dumps(row[k],sort_keys=True) for k in
                              ("dataset","protocol","manifest_sha256","split_sha256","seed","classes",
                               "experiment_id","config_sha256","source_sha256"))
            if group is not None and signature != group:
                raise ValueError("Candidate/reference identity changes between folds")
            group = signature
            mapping[row["fold"]] = row
        maps.append(mapping)
    left, right = maps
    missing = sorted(set(required) - (set(left) & set(right)))
    if missing:
        return dict(action="collect_required_validation_folds",missing_folds=missing,promotion_passed=None)
    gains, f1 = [], []
    for fold in required:
        c, r = comparable(left[fold], right[fold])
        gains.append(c["uar"]-r["uar"]);f1.append(c["macro_f1"]-r["macro_f1"])
    p = policy["promotion"]
    mean = sum(gains)/len(gains);mean_f1 = sum(f1)/len(f1)
    passed = bool(mean >= p["min_mean_uar_gain"] and min(gains) >= -p["max_fold_uar_drop"]
                  and mean_f1 >= -p["max_mean_f1_drop"])
    return dict(action="eligible_for_locked_confirmation" if passed else "stop_or_revise_next_sealed_batch",
                promotion_passed=passed,mean_UAR_gain_pp=100*mean,fold_UAR_gain_pp=[100*g for g in gains],
                mean_Macro_F1_gain_pp=100*mean_f1,test_used=False,dispatch_allowed=False)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action",choices=["queue","review"],required=True)
    parser.add_argument("--strategy",required=True)
    parser.add_argument("--context")
    parser.add_argument("--result")
    parser.add_argument("--reference")
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    read=lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    strategy=read(args.strategy)
    if args.action=="queue":
        if not args.context:parser.error("queue requires context")
        answer=propose_queue(strategy,read(args.context))
    else:
        if not args.result:parser.error("review requires result")
        answer=review_result(read(args.result),read(args.reference) if args.reference else None,
                             strategy["result_policy"]["promotion"])
    answer["strategy_sha256"]=hashlib.sha256(Path(args.strategy).read_bytes()).hexdigest()
    answer["input_file_sha256"]={name:hashlib.sha256(Path(value).read_bytes()).hexdigest()
        for name,value in (("strategy",args.strategy),("context",args.context),("result",args.result),("reference",args.reference)) if value}
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8") as f:
        json.dump(answer,f,ensure_ascii=False,indent=2);f.write("\n")
    print(json.dumps({"output":str(output),"action":answer["action"],"dispatch_allowed":False},ensure_ascii=False))

if __name__=="__main__":
    main()
