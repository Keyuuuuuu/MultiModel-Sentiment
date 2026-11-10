"""Explain the frozen A000 target/random logit and probability sign comparisons."""

import argparse
from collections import Counter
import hashlib
from itertools import permutations
import json
import math
from pathlib import Path
import struct


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HEAD = HERE.parent / "FROZEN_AUDIO_HEAD_COHORT_20261110R1/head_cohort_R1.json"
HEAD_SHA = "a8417c6e5356f8c21909b7fecbbbcbb7224e90b8c3b91d33c94aec2f962f971b"
FROZEN = HERE.parent / "FROZEN_COHORT_COMPARISON_20261109R1/comparison_R1.json"
FROZEN_SHA = "3d1d5a6d10c2c76922ec9ad42b59ec47e205390f366005e06dc9a98bffcea254"
OUTPUT = HERE / "probability_R1.json"
CLASSES = ["ang", "hap", "neu", "sad"]
IDENTITY = ("case_id", "sample_id", "partition", "target_class", "status", "reason")
CONDITIONS = ("original", "identity", "target_zero", "low_zero", "random_zero")
SIGNS = ("fixed_logit", "saved_probability", "computed_probability", "log_odds")
PROBABILITY_LIMIT_PP = 2e-5
CLOSURE_LIMIT = 1e-12
OBSERVATION_DIRS = {"COHORT_ENGINEERING_PHASE_B_001_20261105", "ENDPOINT_COHORT_TRAIN_EXECUTION_001_20261105"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, expected_sha, expected_bytes=None):
    target = path.resolve(strict=True)
    length = target.stat().st_size
    require(target.is_relative_to(ROOT) and target.is_file() and not path.is_symlink()
            and 0 < length <= 256_000 and (expected_bytes is None or expected_bytes == length),
            f"Metadata read out of scope: {path}")
    raw = target.read_bytes()
    require(len(raw) == length and sha(raw) == expected_sha, f"Metadata pin differs: {path}")
    return json.loads(raw), {"path": path.relative_to(ROOT).as_posix(), "sha256": expected_sha, "bytes": length}


def fp32_vector(values):
    return (type(values) is list and len(values) == len(CLASSES)
            and all(type(value) in (int, float) and math.isfinite(value)
                    and struct.unpack("<f", struct.pack("<f", value))[0] == value for value in values))


def lse(values):
    pivot = max(values)
    return pivot + math.log(math.fsum(math.exp(value - pivot) for value in values))


def sign(value):
    if value > 0:
        return "positive"
    if value < 0:
        return "negative"
    return "zero"


def endpoint(case, condition, target, case_manifest):
    pin = condition["observation"]
    path = ROOT / pin["path"]
    require(path.parts[len(ROOT.parts):len(ROOT.parts) + 2] == ("artifacts", "interpretability")
            and path.parts[len(ROOT.parts) + 2] in OBSERVATION_DIRS
            and path.parent == (ROOT / case_manifest["path"]).parent / "controls"
            and path.suffix == ".json", "Observation is outside its accepted train case")
    observation, source = read(path, pin["sha256"], pin["bytes"])
    logits, probabilities = observation["logits"], observation["probabilities"]
    role = condition["path"]
    require(observation["condition"] == role and observation["index"] == CONDITIONS.index(role)
            and observation["fixed_target_index"] == target and observation["fixed_target_class"] == case["target_class"]
            and observation["npz_sha256"] == condition["npz"]["sha256"]
            and logits == condition["saved_logits"] == condition["replayed_logits"]
            and condition["max_abs_error"] == 0 and condition.get("within_tolerance", True) is True
            and fp32_vector(logits) and fp32_vector(probabilities)
            and all(0 <= value <= 1 for value in probabilities), "Saved A000 observation and head readback differ")
    competitors = [value for i, value in enumerate(logits) if i != target]
    other_lse = lse(competitors)
    margin = logits[target] - other_lse
    pivot = max(logits)
    numerators = [math.exp(value - pivot) for value in logits]
    denominator = math.fsum(numerators)
    computed = [value / denominator for value in numerators]
    probability_from_margin = (1 / (1 + math.exp(-margin)) if margin >= 0
                               else math.exp(margin) / (1 + math.exp(margin)))
    require(abs(computed[target] - probability_from_margin) <= CLOSURE_LIMIT,
            "Target softmax and log-odds disagree")
    errors = [100 * abs(saved - calculated) for saved, calculated in zip(probabilities, computed, strict=True)]
    require(max(errors) <= PROBABILITY_LIMIT_PP, "FP64 softmax differs from saved FP32 probability")
    window, support = observation["selected_window"], observation["assigned_support_samples"]
    if role != "original":
        start, end = window["start_sample"], window["end_sample_exclusive"]
        require(type(start) is int and type(end) is int and 0 <= start < end <= 48000
                and end - start == window["valid_sample_count"] == support
                and window["start_s"] == start / 16000 and window["end_s"] == end / 16000,
                "Saved condition window and support differ")
        window = {key: window[key] for key in ("start_sample", "end_sample_exclusive", "start_s", "end_s")}
    else:
        require(window is None and support == 0, "Original observation unexpectedly has an assigned window")
    return {"logits": logits, "target_logit": logits[target], "other_lse": other_lse, "log_odds": margin,
            "saved_probabilities": probabilities, "saved_probability": probabilities[target],
            "computed_probabilities": computed, "computed_probability": computed[target],
            "probability_reconstruction_error_pp": errors[target], "max_class_probability_error_pp": max(errors),
            "selected_window": window, "assigned_support_samples": support, "observation": source}


def competing_contributions(target_logits, random_logits, target):
    competitors = [i for i in range(len(CLASSES)) if i != target]
    increments = {i: [] for i in competitors}
    for order in permutations(competitors):
        working = {i: target_logits[i] for i in competitors}
        before = lse(working.values())
        for i in order:
            working[i] = random_logits[i]
            after = lse(working.values())
            increments[i].append(after - before)
            before = after
    return [{"class": CLASSES[i], "index": i, "contribution": math.fsum(increments[i]) / len(increments[i])}
            for i in competitors]


def comparison(case, readback):
    target = readback["target_index"]
    require(type(target) is int and 0 <= target < len(CLASSES) and CLASSES[target] == case["target_class"]
            and readback["case_manifest"]["sha256"] == case["proof"]["case_manifest_sha256"],
            "Fixed class or actual case provenance differs")
    conditions = readback["conditions"]
    require(tuple(item["path"] for item in conditions) == CONDITIONS, "Unexpected saved intervention order")
    endpoints = {item["path"]: endpoint(case, item, target, readback["case_manifest"])
                 for item in conditions if item["path"] != "identity"}
    original = endpoints["original"]
    for role in ("target", "low", "random"):
        current = endpoints[role + "_zero"]
        require((original["saved_probability"] - current["saved_probability"]) * 100 == case["probability"][role]
                and original["target_logit"] - current["target_logit"] == case["logit"][role],
                "Original saved probability or logit drop does not match frozen comparison")

    target_zero, random_zero = endpoints["target_zero"], endpoints["random_zero"]
    logit = random_zero["target_logit"] - target_zero["target_logit"]
    other = random_zero["other_lse"] - target_zero["other_lse"]
    log_odds = random_zero["log_odds"] - target_zero["log_odds"]
    computed_probability = 100 * (random_zero["computed_probability"] - target_zero["computed_probability"])
    saved_probability = 100 * (random_zero["saved_probability"] - target_zero["saved_probability"])
    saved_logit, saved_probability_delta = (case[unit]["target_minus_random"] for unit in ("logit", "probability"))
    require(logit == saved_logit and saved_probability == saved_probability_delta,
            "Random-minus-target actual scores do not match frozen matched drops")
    log_odds_closure = log_odds - (logit - other)
    contributions = competing_contributions(target_zero["logits"], random_zero["logits"], target)
    competitor_closure = other - math.fsum(entry["contribution"] for entry in contributions)
    error = abs(saved_probability - computed_probability)
    require(abs(log_odds_closure) <= CLOSURE_LIMIT and abs(competitor_closure) <= CLOSURE_LIMIT
            and error <= PROBABILITY_LIMIT_PP, "Matched closure or probability reconstruction limit failed")
    signs = {name: sign(value) for name, value in zip(
        SIGNS, (logit, saved_probability, computed_probability, log_odds), strict=True)}
    require(signs["saved_probability"] == signs["computed_probability"] == signs["log_odds"],
            "Saved and computed probability/margin signs differ")
    disagree = signs["fixed_logit"] != signs["saved_probability"]
    if disagree:
        require(sign(other) == signs["fixed_logit"] and abs(other) > abs(logit) > 0,
                "Competitor term does not account for score sign disagreement")
    return {"target_index": target, "target_zero": target_zero, "random_zero": random_zero,
            "saved_probability_delta_pp": saved_probability_delta, "saved_logit_delta": saved_logit,
            "computed_probability_delta_pp": computed_probability, "computed_logit_delta": logit,
            "other_lse_delta": other, "log_odds_delta": log_odds, "log_odds_closure_residual": log_odds_closure,
            "probability_reconstruction_error_pp": error, "signs": signs, "sign_disagreement": disagree,
            "competitor_contributions": contributions, "competitor_closure_residual": competitor_closure,
            "max_checked_condition_probability_error_pp": max(v["max_class_probability_error_pp"] for v in endpoints.values()),
            "max_checked_fixed_probability_drop_error_pp": max(
                abs(100 * (original["computed_probability"] - endpoints[role + "_zero"]["computed_probability"])
                    - case["probability"][role]) for role in ("target", "low", "random")),
            "proof": {"case_manifest": readback["case_manifest"],
                      "comparison_reader_verdict_sha256": case["proof"]["reader_verdict_sha256"],
                      "condition_observations": {role: item["observation"] for role, item in endpoints.items()}}}


def build():
    head, head_pin = read(HEAD, HEAD_SHA)
    frozen, frozen_pin = read(FROZEN, FROZEN_SHA)
    require(head["status"] == "complete" and head["classes"] == CLASSES and head["validation_tensor_reads"] == 0
            and frozen["validation_execution_authorized"] is False
            and frozen["frozen_primary"] == "target_minus_random_logit_drop"
            and frozen["frozen_secondary"] == "target_minus_random_probability_drop_pp", "Frozen input scope differs")
    rows = []
    for saved, case in zip(head["rows"], frozen["rows"], strict=True):
        require(all(saved[key] == case[key] for key in (*IDENTITY, "link")), "Case, status or replay join differs")
        ready = case["status"] == "complete"
        if ready:
            require(case["partition"] == "train" and saved["head_readback_status"] in {"complete_new", "reused_sealed"},
                    "Expected a complete actual train case")
        else:
            require(saved["readback"] is None and case["probability"] is None and case["logit"] is None,
                    "Expected null numeric evidence for unexecuted controls")
        row = {key: case[key] for key in (*IDENTITY, "speaker", "session", "link")}
        row["comparison"] = comparison(case, saved["readback"]) if ready else None
        rows.append(row)

    counts = Counter((row["partition"], row["status"]) for row in rows)
    require(counts == {("train", "complete"): 17, ("train", "excluded_quality_gate"): 7, ("val", "withheld"): 8},
            "Frozen case coverage differs")
    complete = [row["comparison"] for row in rows if row["comparison"] is not None]
    sign_counts = {name: {value: sum(row["signs"][name] == value for row in complete)
                          for value in ("positive", "negative", "zero")} for name in SIGNS}
    for metric, previous in (("fixed_logit", "logit"), ("saved_probability", "probability")):
        require(all(frozen["summaries"][previous][value] == count for value, count in sign_counts[metric].items()),
                "Frozen source signs differ")
    discordant = [row["case_id"] for row in rows if row["comparison"] and row["comparison"]["sign_disagreement"]]
    max_drop_error = max(row["max_checked_fixed_probability_drop_error_pp"] for row in complete)
    require(max_drop_error <= PROBABILITY_LIMIT_PP, "Fixed-class drop reconstruction exceeds declared limit")
    summary = {"train_complete": counts["train", "complete"], "train_excluded": counts["train", "excluded_quality_gate"],
               "validation_withheld": counts["val", "withheld"], "sign_counts": sign_counts,
               "sign_disagreements": len(discordant), "sign_disagreement_case_ids": discordant,
               "max_probability_reconstruction_error_pp": max(row["probability_reconstruction_error_pp"] for row in complete),
               "max_checked_condition_probability_error_pp": max(row["max_checked_condition_probability_error_pp"] for row in complete),
               "max_checked_fixed_probability_drop_error_pp": max_drop_error,
               "max_abs_log_odds_closure_residual": max(abs(row["log_odds_closure_residual"]) for row in complete),
               "max_abs_competitor_closure_residual": max(abs(row["competitor_closure_residual"]) for row in complete),
               "saved_condition_observations_read": 4 * len(complete), "exact_frozen_condition_drops_checked": 3 * len(complete)}
    return {"schema_version": "frozen_audio_matched_probability.v1", "rows": rows, "summary": summary,
            "classes": CLASSES, "parent_run_id": head["parent_run_id"], "checkpoint_sha256": head["checkpoint_sha256"],
            "sources": {"cohort_head_readback": head_pin, "frozen_comparison": frozen_pin},
            "limits": {"probability_reconstruction_pp": PROBABILITY_LIMIT_PP, "arithmetic_closure": CLOSURE_LIMIT,
                       "sign_rule": "strict sign of the saved or computed value; exact zero only"},
            "scope": {"orientation": "random_zero minus target_zero, equal to target drop minus random drop from original",
                      "log_odds": "fixed target logit minus logsumexp of the other three logits",
                      "competitors": "Three-class symmetric order allocation: mean LSE increment over all 6 replacement orders from target_zero to random_zero, adding to the competitor LSE change before negation in log odds.",
                      "precision": "Observation logits and saved probabilities are binary32 values. Softmax, log odds, and permutation allocation use binary64 arithmetic.",
                      "qualification": "Descriptive output-score arithmetic for the frozen train comparisons. Competitor allocations do not assign input saliency or causes and are additive in LSE units only. Frozen primary and secondary results, train exclusions, and withheld validation retain their prior status."},
            "model_calls": 0, "tensor_reads": 0, "validation_tensor_reads": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = build()
    rendered = (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    if args.check:
        require(OUTPUT.read_bytes() == rendered, "Matched probability report byte readback differs")
    else:
        with OUTPUT.open("xb") as stream:
            stream.write(rendered)
    print(sha(rendered), json.dumps(report["summary"], ensure_ascii=True))


if __name__ == "__main__":
    main()
