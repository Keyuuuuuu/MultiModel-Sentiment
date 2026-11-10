"""V2: accept the actual strict ten-field endpoint effects, then describe six.

Only immutable reader verdicts, the original32 metadata and the previously
accepted engineering summary are consumed. No model, checkpoint, raw media or
case-array reader is imported. Missing terminal outcomes are distinct from a
claim that no physical forward has happened in an active batch.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

from . import endpoint_cohort_statistics as statistics

ROOT = Path(__file__).resolve().parents[2]
METHOD_PIN = "927934f1aa583b51159897ebcff5b849e7a93bf4dcead3fb6aaea319e289aad1"
QUEUE_PIN = "265b00fc32a3f3b31c3fa84cbb5737f75d9c0115c01ce27152419f23f8bfd303"
COHORT_JSON_PIN = "833fc039f97449501f04fb7c379286a502b936651ff1128b54d0604c51fc173d"
ENGINEERING_PIN = "a2a8a1830b52287fdf55cc9197d4325ef40d00a2ec4b8f2d6c6d9202739f0f5f"
ENGINEERING_SUMMARY_PIN = "259f658ad713ffd47bb58b686505e6b6906474103e33313e2d7d897ab8bae2b7"
ENGINEERING_READER_PIN = "2b9333fbd4d4a50f9fb3ce38e3c779e0233ad3b17e225e55363e3175b137a32c"
ENGINEERING_ID = "fold0:train:Ses03F_impro02_F007:hap"
PRODUCER = "analysis/interpretability/execute_endpoint_cohort_case.py"
READER = "analysis/interpretability/endpoint_cohort_case_readback.py"
PRODUCER_PIN = "173c32494a522bc071b140989ff9b11d49fca7eebcf14940e2e6b0c6bf661232"
READER_PIN = "73d63317d820b748a9118e1530b53c460bee01e5e648ed013cdc8312d236290a"
STATISTICS_PIN = "8fbf646a16d02804dec4d87d9721376d262ff124772eaee763da80edf9d43d36"
POLICY = ROOT / "configs/interpretability_endpoint_cohort_v1.json"
LEGACY_POLICY = ROOT / "configs/interpretability_iemocap_pilot_v1.json"
COHORT = ROOT / "artifacts/interpretability/IEMOCAP_COHORT_001_20261105/real_R1/cohort.json"
ENGINEERING_SUMMARY = ROOT / "artifacts/interpretability/COHORT_ENGINEERING_PARTIAL_SUMMARY_001_20261105"
CLASSES = ["ang", "hap", "neu", "sad"]


def _require(value, message):
    if not value:
        raise ValueError(message)


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _same(a, b):
    return _canonical(a) == _canonical(b)


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path):
    path = Path(path)
    _require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 4 * 1024 * 1024,
             "Bounded regular metadata or reader verdict required")
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, "Duplicate metadata field")
            result[key] = value
        return result
    result = json.loads(path.read_text("utf-8"), object_pairs_hook=pairs)
    _canonical(result)
    return result


def _relative_path(directory, name):
    _require(isinstance(name, str) and name and "\\" not in name and ":" not in name,
             "Closed relative reader-verdict path required")
    relative = PurePosixPath(name)
    _require(not relative.is_absolute() and ".." not in relative.parts, "Closed relative reader-verdict path required")
    path = directory / name
    _require(path.resolve().is_relative_to(directory.resolve()) and not path.is_symlink(), "Escaped reader-verdict path refused")
    # A summary must never open a worker case, even a harmless-looking JSON.
    _require("case" not in relative.parts and relative.name == "verdict.json", "Only case-external reader verdicts are consumed")
    return path


def _read_registered_verdict(directory, event, sample_id, ordinal):
    """Keep the consumed byte identity, including whitespace and final newline."""
    path = _relative_path(directory, event["verdict_path"])
    value = _json(path); raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    _require(_same(json.loads(raw), value) and digest == event.get("verdict_sha256"),
             "Exact registered verdict snapshot bytes differ")
    _require(isinstance(sample_id, str) and sample_id and all(c.isalnum() or c == "_" for c in sample_id)
        and type(ordinal) is int and ordinal > 0, "Safe frozen sample snapshot name required")
    snapshot = dict(path=f"registered_verdicts/{ordinal:02d}_{sample_id}.json", bytes=len(raw), sha256=digest,
                    source_event_sha256=event["event_sha256"])
    return value, digest, snapshot, raw


def parse_endpoint_batch_events(raw, *, expected_sha256):
    """Read a finite externally pinned prefix; append-only future events are separate."""
    _require(isinstance(raw, bytes) and len(raw) <= 4 * 1024 * 1024 and _hex(expected_sha256)
        and hashlib.sha256(raw).hexdigest() == expected_sha256, "External event snapshot pin differs")
    _require(not raw or raw.endswith(b"\n"), "Incomplete active event line; take a later complete snapshot")
    result = []; previous = None
    for index, line in enumerate(raw.splitlines(), 1):
        event = json.loads(line); _canonical(event)
        digest = event.pop("event_sha256", None)
        _require(type(event.get("event_id")) is int and event["event_id"] == index
            and event.get("previous_event_sha256") == previous and _hex(digest)
            and hashlib.sha256(_canonical(event)).hexdigest() == digest, "Event prefix hash chain or order differs")
        event["event_sha256"] = digest; result.append(event); previous = digest
    return result


def _outcome(case_id, status, reason, effects):
    row = dict(case_id=case_id, status=status, reason=reason, **{key: None for key in statistics.DROP_FIELDS})
    if status != "complete":
        _require(effects is None, "Noncomplete rows must retain null effects")
        return row
    keys = {"target_logit_drop", "target_probability_drop_pp", "target_minus_low_logit_drop",
            "target_minus_random_logit_drop", "target_minus_low_probability_drop_pp", "target_minus_random_probability_drop_pp"}
    _require(isinstance(effects, dict) and set(effects) == keys, "Complete endpoint effects require the fixed six-block schema")
    for metric, fields in (("target_logit_drop", statistics.LOGIT_FIELDS), ("target_probability_drop_pp", statistics.PP_FIELDS)):
        values = effects[metric]
        _require(isinstance(values, dict) and set(values) == {"target", "low", "random"}
            and all(type(v) in (int, float) and math.isfinite(v) for v in values.values()), "Finite signed endpoint drops required")
        for role, field in zip(("target", "low", "random"), fields):
            row[field] = values[role]
    expected = dict(target_minus_random_logit_drop=row["target_logit_drop"] - row["random_logit_drop"],
        target_minus_low_logit_drop=row["target_logit_drop"] - row["low_logit_drop"],
        target_minus_random_probability_drop_pp=row["target_probability_drop_pp"] - row["random_probability_drop_pp"],
        target_minus_low_probability_drop_pp=row["target_probability_drop_pp"] - row["low_probability_drop_pp"])
    _require(all(type(effects[k]) in (int, float) and math.isfinite(effects[k])
        and math.isclose(effects[k], value, rel_tol=0, abs_tol=1e-12) for k, value in expected.items()),
        "Saved target-control contrast arithmetic differs")
    return row


def _engineering(directory):
    directory = Path(directory)
    manifest = _json(directory / "manifest_R2.json")
    _require(_sha(directory / "manifest_R2.json") == ENGINEERING_SUMMARY_PIN, "Fixed accepted engineering summary pin differs")
    saved = {}
    for name in ("partial_cohort_summary_R1.json", "source_binding_R1.json"):
        path = directory / name; item = manifest["files"][name]
        saved[name] = _json(path)
        _require(path.stat().st_size == item["bytes"] and _sha(path) == item["sha256"], "Accepted engineering summary bytes differ")
    body, binding = saved["partial_cohort_summary_R1.json"], saved["source_binding_R1.json"]
    complete = [row for row in body["case_rows"] if row["status"] == "complete"]
    _require(len(complete) == 1 and complete[0]["case_id"] == ENGINEERING_ID
        and body["authenticity_verified"] is False and binding["phase_b_manifest_sha256"] == ENGINEERING_PIN
        and binding["root_readback_sha256"] == ENGINEERING_READER_PIN
        and binding["verified_source_rows"] == 1 and binding["outside_cohort_F002_merged"] is False,
        "Only the previously accepted frozen engineering row is included")
    first = complete[0]
    return dict(case_id=ENGINEERING_ID, status="complete", reason=first["reason"],
                **{key: first[key] for key in statistics.DROP_FIELDS}), dict(case_id=ENGINEERING_ID,
        binding_level="prior_accepted_engineering_summary", case_manifest_sha256=ENGINEERING_PIN,
        reader_verdict_sha256=ENGINEERING_READER_PIN, accepted_summary_manifest_sha256=ENGINEERING_SUMMARY_PIN)


def _registered(row, event, verdict, header, dispatch):
    source_map = header["model_source_sha256"]
    expected = dict(status="passed", case_id=row["case_id"], sample_id=row["sample_id"], partition="train",
        target_index=row["target_index"], target_class=row["target_class"], manifest_sha256=event["case_manifest_sha256"],
        frozen_record_sha256=hashlib.sha256(_canonical(row) + b"\n").hexdigest(),
        request_sha256=dispatch["request_sha256"], producer_source_sha256=PRODUCER_PIN, source_sha256=source_map,
        queue_sha256=QUEUE_PIN, method_policy_sha256=METHOD_PIN, actual_trained_parent_bound=True,
        frozen_cohort_source_authenticated=True, backend_profile_verified=True, model_state_verified=True,
        process_reaped_verified=True, full_gradient_certificate=False, ranking_certificate=False,
        local_quality_scope="two_fixed_local_directions_two_assessment_scales_only",
        IG_computed=False, paired_AV=False, cohort_complete=False, model_or_weight_reload=False)
    _require(all(_same(verdict.get(k), value) for k, value in expected.items()), "Registered verdict/source/true-target/request binding differs")
    status = verdict.get("endpoint_status")
    count = {"complete": (19, 1, False), "reference_drift": (2, 0, True),
             **{key: (14, 1, False) for key in statistics.EXCLUDED}}.get(status)
    _require(count is not None and _same((verdict.get("actual_model_forwards"), verdict.get("actual_input_backward_calls"), verdict.get("candidate_batch_stop")), count)
        and verdict.get("controls_executed") is (status == "complete")
        and (status != "complete" or verdict.get("identity_exact") is True), "Registered endpoint status and actual call counts differ")
    registration = dict(case_id=row["case_id"], status=status, case_manifest_sha256=event["case_manifest_sha256"],
        reader_source_sha256=READER_PIN, reader_verdict_sha256=event["verdict_sha256"], queue_sha256=QUEUE_PIN, method_policy_sha256=METHOD_PIN)
    _require(_same(event.get("registered_verdict"), registration) and event.get("status") == status
        and event.get("sample_id") == row["sample_id"] and _hex(event.get("case_manifest_sha256")),
        "Event registration differs from exact saved reader verdict")
    effects = verdict.get("effects")
    if status == "complete":
        six = {"target_logit_drop", "target_probability_drop_pp", "target_minus_low_logit_drop",
               "target_minus_random_logit_drop", "target_minus_low_probability_drop_pp", "target_minus_random_probability_drop_pp"}
        identity = {"original_and_identity_logit_drop", "original_and_identity_probability_drop_pp"}
        flags = {"comparisons_are_descriptive", "negative_results_preserved"}
        _require(isinstance(effects, dict) and set(effects) == six | identity | flags,
                 "Actual complete verdict effects require the fixed ten-field schema")
        _require(all(type(effects[key]) in (int, float) and math.isfinite(effects[key]) and effects[key] == 0
                     for key in identity), "Original and identity endpoint drops must be finite numeric zero")
        _require(all(effects[key] is True for key in flags), "Actual endpoint descriptive and negative-preservation flags required")
        # The original verdict byte snapshot retains all ten fields. Only these
        # existing six blocks feed the unchanged descriptive arithmetic.
        effects = {key: effects[key] for key in six}
    return _outcome(row["case_id"], status, None if status == "complete" else status, effects)


def _collect(cases, engineering, engineering_binding, events, header, load_verdict):
    by_id = {row["case_id"]: row for row in cases}
    outcomes = {ENGINEERING_ID: engineering}; bindings = [engineering_binding]
    states = {key: "no_dispatch_recorded" for key in by_id}; states[ENGINEERING_ID] = "prior_engineering_complete"
    dispatches = {}; failures = []; pending = set(); deferred = set(); stopped = False
    for event in events:
        case_id = event.get("case_id"); kind = event.get("kind")
        _require(case_id in by_id and case_id != ENGINEERING_ID and by_id[case_id]["partition"] == "train",
                 "Batch events must be unique original remaining-train rows, never val or engineering")
        if kind == "case_dispatch_registered":
            _require(case_id not in outcomes and case_id not in pending and not stopped and _hex(event.get("request_sha256")),
                     "Duplicate, stopped or already measured case dispatch refused")
            dispatches[case_id] = event; pending.add(case_id); deferred.discard(case_id); states[case_id] = "dispatch_or_readback_pending_unknown"
        elif kind == "admission_deferred":
            _require(case_id in pending and event.get("request_sha256") == dispatches[case_id]["request_sha256"]
                and event.get("decision", {}).get("proven_no_start") is True, "Unstarted deferral needs exact no-start evidence")
            pending.remove(case_id); deferred.add(case_id); states[case_id] = "pre_spawn_deferred_no_model_start"
        elif kind == "case_registered":
            _require(case_id in pending and case_id not in outcomes, "One pending dispatch per registered verdict required")
            verdict, digest = load_verdict(event)
            _require(_hex(digest) and digest == event.get("verdict_sha256"), "External registered reader verdict digest differs")
            outcomes[case_id] = _registered(by_id[case_id], event, verdict, header, dispatches[case_id])
            bindings.append(dict(case_id=case_id, binding_level="registered_strict_reader_verdict",
                case_manifest_sha256=event["case_manifest_sha256"], reader_verdict_sha256=digest,
                reader_source_sha256=READER_PIN, request_sha256=dispatches[case_id]["request_sha256"],
                event_sha256=event["event_sha256"]))
            pending.remove(case_id); states[case_id] = "registered_" + outcomes[case_id]["status"]
            # A snapshot may end between registration and the explicit stop
            # event. The measured drift itself already requires a batch stop.
            stopped = stopped or outcomes[case_id]["status"] == "reference_drift"
        elif kind in ("case_execution_failed", "case_readback_failed"):
            _require(case_id in pending and case_id not in outcomes and event.get("scientific_effects") is None,
                     "Execution/readback failure must close a pending case without effects")
            reason = kind + ": " + str(event.get("error", "see finite process diagnostics; mechanism unassigned"))
            outcomes[case_id] = _outcome(case_id, "execution_failure", reason, None)
            failure = dict(case_id=case_id, stage=kind, reason=reason, event_sha256=event["event_sha256"],
                case_manifest_sha256=event.get("case_manifest_sha256"), reader_verdict_sha256=None,
                effects=None, source_binding_level="controller_failure_event_only_no_accepted_reader_verdict")
            failures.append(failure); pending.remove(case_id); states[case_id] = kind; stopped = True
        elif kind == "case_stopped_for_drift":
            _require(case_id in outcomes and outcomes[case_id]["status"] == "reference_drift", "Drift stop must refer to an actual registered drift")
            stopped = True
        else:
            raise ValueError("Unknown batch event kind")
    rows = [outcomes[key] for key in by_id if key in outcomes]
    return dict(outcomes=rows, row_bindings=bindings, failures=failures, execution_states=states,
                pending_case_ids=sorted(pending), pre_spawn_deferred_case_ids=sorted(deferred), stopped_for_failure_or_drift=stopped)


def summarize_endpoint_cohort_train_batch(batch_directory, directory, *, expected_header_sha256,
        expected_events_sha256, cohort_path=COHORT, engineering_summary_directory=ENGINEERING_SUMMARY,
        policy_path=POLICY, legacy_policy_path=LEGACY_POLICY):
    """Write one immutable event-prefix description; never open a worker case."""
    batch_directory, directory = Path(batch_directory), Path(directory)
    _require(not directory.exists() and not directory.resolve().is_relative_to((batch_directory / "cases").resolve()),
             "New independent summary directory required")
    header = _json(batch_directory / "batch_header.json")
    raw_header = (batch_directory / "batch_header.json").read_bytes()
    _require(_hex(expected_header_sha256) and hashlib.sha256(raw_header).hexdigest() == expected_header_sha256
        and _same(json.loads(raw_header), header),
             "External frozen batch-header pin differs")
    sources = header.get("model_source_sha256", {})
    _require(sources.get(PRODUCER) == PRODUCER_PIN and sources.get(READER) == READER_PIN
        and header.get("execution_policy_sha256") == "04933b3dee70754abc23388afc77c30609a65c2485047bdf0007843e4a419172"
        and header.get("common", {}).get("queue_sha256") == QUEUE_PIN
        and header.get("common", {}).get("method_policy_sha256") == METHOD_PIN
        and header.get("validation_execution_authorized") is False, "Fixed train-only batch header/source scope differs")
    _require(_sha(statistics.__file__) == STATISTICS_PIN and _sha(cohort_path) == COHORT_JSON_PIN,
             "Original cohort or unchanged descriptive arithmetic differs")
    cases = _json(cohort_path)["cases"]
    event_path = batch_directory / "events.jsonl"
    if event_path.exists():
        _require(event_path.is_file() and not event_path.is_symlink() and event_path.stat().st_size <= 4 * 1024 * 1024,
                 "Finite regular event snapshot required")
        raw = event_path.read_bytes()
    else:
        raw = b""
    events = parse_endpoint_batch_events(raw, expected_sha256=expected_events_sha256)
    engineering, binding = _engineering(engineering_summary_directory)
    case_by_id = {row["case_id"]: row for row in cases}; consumed_verdicts = []
    def load(event):
        value, digest, record, content = _read_registered_verdict(batch_directory, event,
            case_by_id[event["case_id"]]["sample_id"], len(consumed_verdicts) + 1)
        consumed_verdicts.append((record, content))
        return value, digest
    collected = _collect(cases, engineering, binding, events, header, load)
    body = statistics.summarize_endpoint_cohort(cases, collected["outcomes"], policy_path=policy_path,
        legacy_policy_path=legacy_policy_path, expected_policy_sha256=METHOD_PIN)
    report = dict(schema_version=1, work_package="ENDPOINT-COHORT-BATCH-SUMMARY-001",
        status="pinned_reader_registration_snapshot_described", statistics=body,
        outer=dict(batch_header_sha256=expected_header_sha256, event_snapshot_sha256=expected_events_sha256,
            event_count=len(events), last_event_sha256=None if not events else events[-1]["event_sha256"],
            accepted_engineering_summary_manifest_sha256=ENGINEERING_SUMMARY_PIN, source_rows_bound=len(collected["row_bindings"]),
            row_bindings=collected["row_bindings"], failures=collected["failures"],
            registered_verdict_snapshots=[record for record, content in consumed_verdicts],
            accepted_engineering_dependency="previously externally pinned summary; no old actual-reader replay",
            pending_case_ids=collected["pending_case_ids"], pre_spawn_deferred_case_ids=collected["pre_spawn_deferred_case_ids"],
            execution_states=collected["execution_states"], stopped_for_failure_or_drift=collected["stopped_for_failure_or_drift"],
            not_executed_statistics_meaning="no_registered_terminal_outcome_in_this_snapshot_not_a_physical_zero_forward_claim",
            validation_execution_authorized=False, controller_may_have_appended_later_events=True,
            model_or_case_array_or_raw_media_or_weight_read=False, actual_reader_rerun=False,
            statistical_authenticity_flags_preserved_false=True, negative_effects_preserved_complete=True),
        validation_execution_authorized=False, coverage_is_not_validation_authorization=True,
        confidence_intervals=None, p_values=None, ranking_IG_faithfulness_or_AV_certificate=False,
        source_sha256=_sha(__file__))
    directory.mkdir(parents=True)
    def dump(name, value):
        with (directory / name).open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    dump("summary.json", report)
    (directory / "batch_header_snapshot.json").write_bytes(raw_header)
    (directory / "events_snapshot.jsonl").write_bytes(raw)
    for record, content in consumed_verdicts:
        destination = directory / record["path"]; destination.parent.mkdir(exist_ok=True)
        with destination.open("xb") as stream: stream.write(content)
    rows = [dict(row, execution_state=collected["execution_states"][row["case_id"]]) for row in body["case_rows"]]
    with (directory / "case_rows.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    train, val = body["partitions"]["train"], body["partitions"]["val"]
    text = (f"# 冻结队列批次描述快照\n\n训练 complete {train['complete_n']}/24，排除 {train['excluded_n']}，执行／回读失败 {train['execution_or_binding_failure_n']}；验证 complete {val['complete_n']}/8。"
            f"尚无登记 terminal {train['not_executed_n']} 个 train，其中 pending {len(collected['pending_case_ids'])}，pre-spawn deferred {len(collected['pre_spawn_deferred_case_ids'])}；pending 不代表物理零次前向。\n\n"
            f"主比较为固定真类 target−random：speaker 宏平均 logit {train['logit']['primary_target_minus_random']['speaker_macro_mean']}，概率 {train['probability_pp']['primary_target_minus_random']['speaker_macro_mean']} pp。"
            "负效应保留为 complete；非完整效果为 null，未填零。训练／验证、speaker／session 描述分开；范围与 LOSO 范围不是置信区间，无 p 值。\n\n"
            "原统计体 authenticity=False 保留，外层仅核已接受 reader verdict 与登记事件的 hash 连接；未重新读取执行 case、数组、权重或媒体。覆盖门槛不能授予验证执行；本工具 validation_execution_authorized=False，亦无排序、IG、faithfulness 或 AV 证书。\n")
    (directory / "README.md").write_text(text, encoding="utf-8")
    files = {path.relative_to(directory).as_posix(): dict(bytes=path.stat().st_size, sha256=_sha(path))
             for path in sorted(directory.rglob("*")) if path.is_file()}
    dump("manifest.json", dict(schema_version=1, files=files))
    return dict(report=report, directory=str(directory.resolve()), manifest_sha256=_sha(directory / "manifest.json"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-directory", required=True); parser.add_argument("--output-directory", required=True)
    parser.add_argument("--expected-header-sha256", required=True); parser.add_argument("--expected-events-sha256", required=True)
    args = parser.parse_args(argv)
    result = summarize_endpoint_cohort_train_batch(args.batch_directory, args.output_directory,
        expected_header_sha256=args.expected_header_sha256, expected_events_sha256=args.expected_events_sha256)
    print(json.dumps(dict(status="described", manifest_sha256=result["manifest_sha256"], directory=result["directory"])))


if __name__ == "__main__":
    main()
