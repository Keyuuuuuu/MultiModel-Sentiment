"""Descriptive arithmetic for the fixed A000 pilot; no result authentication.

The future registered ranked executor is not implemented by this module.
Provided numeric records remain unverified, even when arithmetic is complete.
Missing/failed cases are accounted for and are never replaced with zero effects.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

POLICY_SHA256 = "ef51b95fa00e7a8e39513f41f7a632a87b72a071b01f52065690c707de5f1a7d"
STATUSES = ("complete", "not_executed", "excluded_quality_gate", "excluded_insufficient_complete_blocks",
            "excluded_no_positive_support", "media_binding_failure", "reference_drift", "identity_clone_drift",
            "execution_failure", "parent_protocol_or_source_drift")
DROPS = ("target_logit_drop", "low_logit_drop", "random_logit_drop")


def _mean(values):
    return math.fsum(values) / len(values) if values else None


def _counts(rows):
    counts = Counter(row["status"] for row in rows)
    return {status: counts[status] for status in STATUSES}


def summarize_pilot_cases(cases, outcomes, *, policy_path):
    """Return conditional speaker-macro descriptions of explicitly given rows.

    Cases must contain the complete frozen 24/8 strata. Outcome records have
    case_id/status/reason and three finite drops for complete cases, otherwise
    null drops. This is arithmetic, not verification of a trained parent or an
    intervention. No confidence interval, p-value or zero-effect imputation is
    performed. The locked gate is reported; it does not authorize execution.
    """
    raw = Path(policy_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != POLICY_SHA256:
        raise ValueError("Only the frozen conditional A000 pilot policy is supported")
    policy = json.loads(raw)
    if not isinstance(cases, list) or not isinstance(outcomes, list):
        raise ValueError("Explicit case and numeric outcome lists required")
    classes, cohort = policy["classes"], policy["cohort"]
    by_id, sample_ids, strata = {}, set(), set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Explicit case metadata mappings required")
        part, speaker, target = (case.get(key) for key in ("partition", "speaker", "target_class"))
        sample_id = case.get("sample_id")
        if (part not in ("train", "val") or speaker not in cohort["expected_speakers"][part]
                or target not in classes or not isinstance(sample_id, str) or not sample_id
                or type(case.get("target_index")) is not int or case["target_index"] != classes.index(target)
                or case.get("session") != "Session" + str(int(speaker[3:5]))
                or case.get("case_id") != f"fold0:{part}:{sample_id}:{target}"
                or not isinstance(case.get("selection_sha256"), str)
                or len(case["selection_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in case["selection_sha256"])
                or case["case_id"] in by_id or sample_id in sample_ids or (part, speaker, target) in strata):
            raise ValueError("Fixed complete train/val speaker/class case identities required")
        by_id[case["case_id"]] = case
        sample_ids.add(sample_id); strata.add((part, speaker, target))
    expected = {(part, speaker, target) for part in ("train", "val")
                for speaker in cohort["expected_speakers"][part] for target in classes}
    if strata != expected or len(cases) != 32:
        raise ValueError("Keep all32 selected cases, including missing/failed outcomes")
    records = {}
    for row in outcomes:
        if (not isinstance(row, dict) or set(row) != {"case_id", "status", "reason", *DROPS}
                or not isinstance(row["case_id"], str) or row["case_id"] not in by_id or row["case_id"] in records or row["status"] not in STATUSES
                or (row["reason"] is not None and not isinstance(row["reason"], str))):
            raise ValueError("Unique, known cases and explicit outcome status schema required")
        if row["status"] == "complete":
            if any(type(row[key]) not in (int, float) or not math.isfinite(row[key]) for key in DROPS):
                raise ValueError("Complete cases require three finite fixed-target logit drops")
            primary, secondary = row[DROPS[0]] - row[DROPS[2]], row[DROPS[0]] - row[DROPS[1]]
            if not math.isfinite(primary) or not math.isfinite(secondary):
                raise ValueError("Finite paired differences required")
        elif any(row[key] is not None for key in DROPS):
            raise ValueError("Failed or missing outcomes cannot be imputed as zero effects")
        records[row["case_id"]] = dict(row)
    missing = len(cases) - len(records)
    for key in by_id:
        records.setdefault(key, dict(case_id=key, status="not_executed", reason="no_record_supplied",
                                    **{name: None for name in DROPS}))
    case_rows = []
    for case in cases:
        row = dict(records[case["case_id"]], partition=case["partition"], speaker=case["speaker"], session=case["session"],
                   target_class=case["target_class"])
        row["primary_difference"] = row[DROPS[0]] - row[DROPS[2]] if row["status"] == "complete" else None
        row["secondary_difference"] = row[DROPS[0]] - row[DROPS[1]] if row["status"] == "complete" else None
        case_rows.append(row)
    partitions = {}
    for part in ("train", "val"):
        rows = [row for row in case_rows if row["partition"] == part]
        speakers = []
        for speaker in cohort["expected_speakers"][part]:
            group = [row for row in rows if row["speaker"] == speaker]
            good = [row for row in group if row["status"] == "complete"]
            speakers.append(dict(speaker=speaker, session=group[0]["session"], selected_n=len(group), complete_n=len(good),
                status_counts=_counts(group), complete_by_target={target: sum(row["target_class"] == target for row in good) for target in classes},
                primary_mean=_mean([row["primary_difference"] for row in good]),
                secondary_mean=_mean([row["secondary_difference"] for row in good])))
        complete = [row for row in rows if row["status"] == "complete"]
        means = [row["primary_mean"] for row in speakers if row["complete_n"]]
        secondary = [row["secondary_mean"] for row in speakers if row["complete_n"]]
        loso = [_mean(means[:i] + means[i+1:]) for i in range(len(means))] if len(means) >= 2 else []
        counts = _counts(rows)
        evaluated = len(rows) - counts["not_executed"]
        failure_n = evaluated - counts["complete"]
        sessions = []
        for session in sorted({row["session"] for row in speakers}):
            members = [row for row in speakers if row["session"] == session]
            present = [row for row in members if row["complete_n"]]
            sessions.append(dict(session=session, selected_speakers=len(members), contributing_speakers=len(present),
                                 selected_n=sum(row["selected_n"] for row in members), complete_n=sum(row["complete_n"] for row in members),
                                 primary_mean=_mean([row["primary_mean"] for row in present]),
                                 secondary_mean=_mean([row["secondary_mean"] for row in present])))
        partitions[part] = dict(selected_n=len(rows), complete_n=len(complete), status_counts=counts,
            evaluated_n=evaluated, observed_failure_n=failure_n,
            observed_failure_fraction_selected=failure_n / len(rows) if evaluated else None,
            complete_fraction_selected=len(complete) / len(rows), not_executed_fraction_selected=counts["not_executed"] / len(rows),
            complete_by_target={target: sum(row["target_class"] == target for row in complete) for target in classes},
            contributing_speakers=len(means), primary_speaker_macro_mean=_mean(means), secondary_speaker_macro_mean=_mean(secondary),
            speaker_primary_range=[min(means), max(means)] if means else None,
            leave_one_speaker_out_primary_range=[min(loso), max(loso)] if loso else None,
            speaker_results=speakers, session_results=sessions,
            status="descriptive_provided_outcomes_only" if complete else "no_complete_outcomes")
    first = min((case for case in cases if case["partition"] == "train"), key=lambda case: (case["selection_sha256"], case["sample_id"]))
    gate_policy, train = policy["progression"]["validation_gate"], partitions["train"]
    gate = dict(engineering_first_case_id=first["case_id"], engineering_first_case_complete=records[first["case_id"]]["status"] == "complete",
        total_train_coverage_pass=train["complete_n"] >= gate_policy["minimum_complete_train_cases"],
        every_speaker_coverage_pass=all(row["complete_n"] >= gate_policy["minimum_complete_per_train_speaker"] for row in train["speaker_results"]),
        every_target_coverage_pass=all(n >= gate_policy["minimum_complete_per_target_class"] for n in train["complete_by_target"].values()))
    gate["coverage_conditions_met"] = all(gate[key] for key in ("engineering_first_case_complete", "total_train_coverage_pass", "every_speaker_coverage_pass", "every_target_coverage_pass"))
    violations = []
    if not gate["coverage_conditions_met"] and partitions["val"]["evaluated_n"]:
        violations.append("val_outcomes_provided_before_train_coverage_gate")
    if not gate["engineering_first_case_complete"] and any(row["status"] != "not_executed" and row["case_id"] != first["case_id"] for row in case_rows):
        violations.append("other_outcomes_present_without_complete_engineering_first_case")
    return dict(schema_version=1, work_package="IEMOCAP-PILOT-STATISTICS-001", policy_sha256=POLICY_SHA256,
        status="provided_records_described_no_authenticity_verification", supplied_outcome_rows=len(outcomes), missing_rows_recorded_not_executed=missing,
        estimand=policy["statistics"]["estimand"], weighting=policy["statistics"]["weighting"], partitions=partitions,
        progression_gate=gate, protocol_violations=violations, case_rows=case_rows,
        authenticity_verified=False, model_execution_performed=False, inference_or_execution_authorized=False,
        real_trained_parent_result_claimed=False, confidence_intervals=None, p_values=None,
        descriptive_ranges_are_confidence_intervals=False, failed_or_missing_effects_imputed=False,
        registered_ranked_executor_readback_required_for_real_research=True)
