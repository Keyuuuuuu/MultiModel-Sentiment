"""V3: preserve an exact no-start identity repair and interpreter strata.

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
IDENTITY_FAILURE = "ValueError: Exact current base-Python identity required"
SCOPE_PIN = "19da01bf977d1d568799dbf7a6d4e390db774f87a254d8611f1aa7b4f8775c0a"
# Bound to the separately reviewed, metadata-only resolution verifier before use.
RESOLUTION_VERIFIER_PIN = "9936916cdfdc75dfbab5231cb02c8edd1511e33f5239a95804495ca430d80315"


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


def _metadata_member(directory, name):
    _require(isinstance(name, str) and name and "\\" not in name and ":" not in name,
             "Closed relative metadata source required")
    relative = PurePosixPath(name)
    _require(not relative.is_absolute() and ".." not in relative.parts and "case" not in relative.parts,
             "Case arrays and in-case metadata are not summary inputs")
    path = directory / name
    _require(path.resolve().is_relative_to(directory.resolve()) and not path.is_symlink(), "Escaped summary metadata refused")
    return path


def _request_path(directory, dispatch):
    """Old dispatches have an unambiguous case-external layout; new ones name it."""
    if "request_path" in dispatch:
        name = dispatch["request_path"]
    else:
        relative = PurePosixPath(dispatch.get("admission_path", ""))
        if len(relative.parts) == 4 and relative.parts[0] == "cases" and relative.parts[2] == "admissions":
            name = str(PurePosixPath(*relative.parts[:2]) / "request.json")
        elif len(relative.parts) == 3 and relative.parts[0] == "a" and relative.parts[1].isdigit():
            name = "q/" + relative.parts[1] + ".json"
        else:
            raise ValueError("Exact original request path is required for environment stratification")
    return _metadata_member(directory, name)


def _read_request_environment(directory, dispatch, row, header, ordinal):
    path = _request_path(directory, dispatch); value = _json(path); raw = path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == dispatch["request_sha256"]
        and _same(json.loads(raw), value), "Original case-external request bytes differ")
    expected = dict(sample_id=row["sample_id"], partition="train", target_index=row["target_index"],
        target_class=row["target_class"], classes=CLASSES, source_sha256=header["model_source_sha256"],
        queue_sha256=QUEUE_PIN, method_policy_sha256=METHOD_PIN)
    _require(all(_same(value.get(k), v) for k, v in expected.items())
        and _hex(value.get("python_executable_sha256")), "Request environment/source/true target differs")
    if "python_executable_sha256" in dispatch:
        _require(dispatch["python_executable_sha256"] == value["python_executable_sha256"], "Dispatch interpreter identity differs")
    record = dict(path=f"registered_requests/{ordinal:02d}_{row['sample_id']}.json", bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(), source_event_sha256=dispatch["event_sha256"])
    return dict(python_executable=value["python_executable"], python_executable_sha256=value["python_executable_sha256"],
        request_sha256=record["sha256"], evidence_basis="original_request_bytes_pinned_by_dispatch_and_strict_reader"), record, raw


def _load_identity_resolution(directory, event, failure, dispatch, header, row, ordinal):
    _require(_hex(RESOLUTION_VERIFIER_PIN), "Separately reviewed resolution verifier must be source-pinned")
    from . import endpoint_cohort_python_identity_resolution as verifier
    _require(_sha(verifier.__file__) == RESOLUTION_VERIFIER_PIN, "Resolution verifier source differs")
    root = _metadata_member(directory, event.get("proof_path"))
    result = verifier.verify_python_identity_resolution(root, expected_manifest_sha256=event.get("proof_manifest_sha256"))
    proof = result["report"]
    _validate_identity_resolution(event, failure, dispatch, proof, header)
    patch = proof.get("request_version_patch_suggestion", {})
    _require(patch.get("allowed_changed_fields") == ["case_directory", "python_executable_sha256"]
        and patch.get("scientific_source_queue_method_target_unchanged") is True,
        "Only the separately proved unstarted request patch is permitted")
    new_path = patch.get("new_request_relative_path")
    if "rebound_request_path" in event:
        _require(event["rebound_request_path"] == new_path, "Rebound request location differs from the proof")
    new_dispatch = dict(request_path=new_path, request_sha256=event["rebound_request_sha256"],
        python_executable_sha256=event["new_python_executable_sha256"], event_sha256=event["event_sha256"])
    environment, rebound_record, rebound_raw = _read_request_environment(directory, new_dispatch, row, header, ordinal)
    old_request = _json(root / "inputs/original_request.json")
    new_request = json.loads(rebound_raw)
    _require(set(old_request) == set(new_request)
        and {key for key in old_request if not _same(old_request[key], new_request[key])} == set(patch["allowed_changed_fields"])
        and new_request["case_directory"] == patch["case_directory"]
        and new_request["python_executable_sha256"] == patch["python_executable_sha256"] == proof["new_python_executable_sha256"],
        "Rebound request must preserve every scientific/source field and exactly the two proved changes")
    rebound_record["path"] = f"rebound_requests/{ordinal:02d}_{row['sample_id']}.json"
    manifest = _json(root / "manifest.json")
    files = [("manifest.json", (root / "manifest.json").read_bytes())]
    for relative, identity in manifest["files"].items():
        p = root / relative
        _require(not PurePosixPath(relative).is_absolute() and ".." not in PurePosixPath(relative).parts
            and p.resolve().is_relative_to(root.resolve()) and not p.is_symlink()
            and p.stat().st_size == identity["bytes"] <= 4 * 1024 * 1024 and _sha(p) == identity["sha256"],
            "Bounded consumed resolution evidence bytes differ")
        files.append((relative, p.read_bytes()))
    return proof, files, rebound_record, rebound_raw


def _validate_identity_resolution(event, failure, dispatch, proof, header):
    _require(event.get("proven_no_start") is True and isinstance(proof, dict) and proof.get("proven_no_start") is True,
             "A strict successful no-start proof is required")
    _require(proof.get("numeric_environment_equivalence_verified") is False
        and proof.get("original_unknown_start_event_unchanged") is True
        and proof.get("old_request_or_event_modified") is False
        and type(proof.get("model_worker_spawns_by_proof")) is int and proof["model_worker_spawns_by_proof"] == 0
        and type(proof.get("model_calls_by_proof")) is int and proof["model_calls_by_proof"] == 0,
        "No-start resolution must preserve unknown history, zero calls and unverified numeric equivalence")
    expected = dict(case_id=event["case_id"], failed_event_sha256=failure["event_sha256"],
        dispatch_event_sha256=dispatch["event_sha256"], failed_request_sha256=dispatch["request_sha256"],
        old_python_executable_sha256=event.get("old_python_executable_sha256"),
        new_python_executable_sha256=event.get("new_python_executable_sha256"), scope_source_sha256=SCOPE_PIN,
        source_model_sha256=header["model_source_sha256"])
    _require(all(_same(proof.get(k), v) for k, v in expected.items())
        and event.get("failed_event_sha256") == failure["event_sha256"]
        and event.get("failed_request_sha256") == dispatch["request_sha256"]
        and failure.get("request_sha256") == dispatch["request_sha256"]
        and _hex(event.get("proof_manifest_sha256")) and _hex(event.get("rebound_request_sha256"))
        and _hex(expected["old_python_executable_sha256"]) and _hex(expected["new_python_executable_sha256"])
        and expected["old_python_executable_sha256"] != expected["new_python_executable_sha256"],
        "Resolution does not bind the exact failed request, event, scope and interpreter revision")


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


def _collect(cases, engineering, engineering_binding, events, header, load_verdict, load_resolution=None, load_request=None):
    by_id = {row["case_id"]: row for row in cases}
    outcomes = {ENGINEERING_ID: engineering}; bindings = [engineering_binding]
    states = {key: "no_dispatch_recorded" for key in by_id}; states[ENGINEERING_ID] = "prior_engineering_complete"
    dispatches = {}; failures = []; pending = set(); deferred = set(); stopped = False
    blockers = {}; drift_stop = False; failure_events = {}; resolved = []; required_rebounds = {}; environments = {}
    prior_event = None
    for event in events:
        case_id = event.get("case_id"); kind = event.get("kind")
        _require(case_id in by_id and case_id != ENGINEERING_ID and by_id[case_id]["partition"] == "train",
                 "Batch events must be unique original remaining-train rows, never val or engineering")
        if kind == "case_dispatch_registered":
            _require(case_id not in outcomes and case_id not in pending and not stopped and _hex(event.get("request_sha256")),
                     "Duplicate, stopped or already measured case dispatch refused")
            if case_id in required_rebounds:
                bound = required_rebounds[case_id]
                _require(event["request_sha256"] == bound["rebound_request_sha256"]
                    and event.get("python_executable_sha256") == bound["new_python_executable_sha256"],
                    "Only the exactly resolved new request/interpreter may dispatch")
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
            _require(load_request is not None, "Exact request metadata is required for interpreter strata")
            environment = load_request(dispatches[case_id], by_id[case_id])
            _require(_hex(environment.get("python_executable_sha256"))
                and environment.get("request_sha256") == dispatches[case_id]["request_sha256"], "Bound interpreter request evidence required")
            environments[case_id] = environment
            bindings.append(dict(case_id=case_id, binding_level="registered_strict_reader_verdict",
                case_manifest_sha256=event["case_manifest_sha256"], reader_verdict_sha256=digest,
                reader_source_sha256=READER_PIN, request_sha256=dispatches[case_id]["request_sha256"],
                event_sha256=event["event_sha256"]))
            pending.remove(case_id); states[case_id] = "registered_" + outcomes[case_id]["status"]
            # A snapshot may end between registration and the explicit stop
            # event. The measured drift itself already requires a batch stop.
            drift_stop = drift_stop or outcomes[case_id]["status"] == "reference_drift"
            stopped = drift_stop or bool(blockers)
        elif kind in ("case_execution_failed", "case_readback_failed"):
            _require(case_id in pending and case_id not in outcomes and event.get("scientific_effects") is None,
                     "Execution/readback failure must close a pending case without effects")
            reason = kind + ": " + str(event.get("error", "see finite process diagnostics; mechanism unassigned"))
            outcomes[case_id] = _outcome(case_id, "execution_failure", reason, None)
            failure = dict(case_id=case_id, stage=kind, reason=reason, event_sha256=event["event_sha256"],
                case_manifest_sha256=event.get("case_manifest_sha256"), reader_verdict_sha256=None,
                effects=None, source_binding_level="controller_failure_event_only_no_accepted_reader_verdict",
                original_failure_event=dict(event), resolved=False)
            failures.append(failure); blockers[case_id] = failure; failure_events[case_id] = event
            pending.remove(case_id); states[case_id] = kind; stopped = True
        elif kind == "pre_spawn_failure_resolved_no_start":
            failed = failure_events.get(case_id)
            _require(failed is not None and prior_event is not None
                and prior_event["event_sha256"] == failed["event_sha256"]
                and failed["kind"] == "case_execution_failed" and failed.get("error") == IDENTITY_FAILURE
                and "worker_spawned" in failed and failed["worker_spawned"] is None
                and "scientific_effects" in failed and failed["scientific_effects"] is None
                and set(blockers) == {case_id} and not drift_stop,
                "Only the immediately preceding sole exact pre-start identity failure may be resolved")
            _require(load_resolution is not None, "Strict resolution artifact verifier required")
            proof = load_resolution(event, failed, dispatches[case_id])
            _validate_identity_resolution(event, failed, dispatches[case_id], proof, header)
            blockers[case_id]["resolved"] = True
            blockers[case_id]["resolution_event_sha256"] = event["event_sha256"]
            resolved.append(dict(case_id=case_id, original_failure_event=dict(failed), resolution_event=dict(event), proof=dict(proof)))
            blockers.pop(case_id); outcomes.pop(case_id); deferred.discard(case_id)
            required_rebounds[case_id] = event
            states[case_id] = "proven_no_start_identity_failure_resolved_new_request_required"
            stopped = False
        elif kind == "case_stopped_for_drift":
            _require(case_id in outcomes and outcomes[case_id]["status"] == "reference_drift", "Drift stop must refer to an actual registered drift")
            drift_stop = True; stopped = True
        else:
            raise ValueError("Unknown batch event kind")
        prior_event = event
    rows = [outcomes[key] for key in by_id if key in outcomes]
    return dict(outcomes=rows, row_bindings=bindings, failures=[f for f in failures if not f["resolved"]], failure_history=failures,
                resolved_infrastructure_failures=resolved, environment_by_case=environments,
                execution_states=states, pending_case_ids=sorted(pending),
                pre_spawn_deferred_case_ids=sorted(deferred), stopped_for_failure_or_drift=stopped)


def _environment_strata(cases, collected, *, policy_path, legacy_policy_path):
    grouped = {}
    for row in collected["outcomes"]:
        identity = collected["environment_by_case"].get(row["case_id"])
        key = None if identity is None else identity["python_executable_sha256"]
        grouped.setdefault(key, []).append(row)
    result = []
    for key, outcomes in sorted(grouped.items(), key=lambda pair: pair[0] or ""):
        body = statistics.summarize_endpoint_cohort(cases, outcomes, policy_path=policy_path,
            legacy_policy_path=legacy_policy_path, expected_policy_sha256=METHOD_PIN)
        train = body["partitions"]["train"]
        result.append(dict(python_executable_sha256=key, member_case_ids=[r["case_id"] for r in outcomes],
            environment_evidence="prior_engineering_summary_interpreter_not_reconsumed" if key is None else "strict_request_bytes_bound_to_reader_and_dispatch",
            complete_n=train["complete_n"], excluded_n=train["excluded_n"],
            execution_or_binding_failure_n=train["execution_or_binding_failure_n"],
            logit=train["logit"], probability_pp=train["probability_pp"],
            numeric_environment_equivalence_verified=False, confidence_intervals=None, p_values=None,
            denominator_note="members_are_this_environment_subset; no claim that_other_environment_cases_were_physically_unexecuted",
            statistical_authenticity_flags_preserved_false=True))
    return result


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
    case_by_id = {row["case_id"]: row for row in cases}; consumed_verdicts = []; consumed_requests = []; consumed_proofs = []; rebound_requests = []
    def load(event):
        value, digest, record, content = _read_registered_verdict(batch_directory, event,
            case_by_id[event["case_id"]]["sample_id"], len(consumed_verdicts) + 1)
        consumed_verdicts.append((record, content))
        return value, digest
    def load_request(dispatch, row):
        identity, record, content = _read_request_environment(batch_directory, dispatch, row, header, len(consumed_requests)+1)
        consumed_requests.append((record, content)); return identity
    def load_resolution(event, failure, dispatch):
        proof, files, rebound_record, rebound_raw = _load_identity_resolution(batch_directory, event, failure, dispatch, header,
            case_by_id[event["case_id"]], len(rebound_requests)+1)
        rebound_requests.append((rebound_record, rebound_raw))
        ordinal = len(consumed_proofs)+1
        records = []
        for original, content in files:
            # Preserve bytes, including source evidence, as bounded text blobs.
            # The mapping allows reconstruction of the original closed proof.
            relative = f"resolution_proofs/{ordinal:02d}/{original}" + ("" if original == "manifest.json" else ".txt")
            record = dict(path=relative, original_relative_path=original, bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
            records.append((record, content))
        consumed_proofs.append((dict(source_proof_path=event["proof_path"], manifest_sha256=event["proof_manifest_sha256"],
            resolution_event_sha256=event["event_sha256"], files=[r for r,c in records]), records))
        return proof
    collected = _collect(cases, engineering, binding, events, header, load, load_resolution, load_request)
    body = statistics.summarize_endpoint_cohort(cases, collected["outcomes"], policy_path=policy_path,
        legacy_policy_path=legacy_policy_path, expected_policy_sha256=METHOD_PIN)
    report = dict(schema_version=1, work_package="ENDPOINT-COHORT-BATCH-SUMMARY-001",
        status="pinned_reader_registration_snapshot_described", statistics=body,
        outer=dict(batch_header_sha256=expected_header_sha256, event_snapshot_sha256=expected_events_sha256,
            event_count=len(events), last_event_sha256=None if not events else events[-1]["event_sha256"],
            accepted_engineering_summary_manifest_sha256=ENGINEERING_SUMMARY_PIN, source_rows_bound=len(collected["row_bindings"]),
            row_bindings=collected["row_bindings"], failures=collected["failures"],
            failure_history=collected["failure_history"], resolved_infrastructure_failures=collected["resolved_infrastructure_failures"],
            registered_verdict_snapshots=[record for record, content in consumed_verdicts],
            registered_request_snapshots=[record for record, content in consumed_requests],
            rebound_request_snapshots=[record for record, content in rebound_requests],
            resolution_proof_snapshots=[record for record, contents in consumed_proofs],
            execution_environment_by_case=collected["environment_by_case"],
            execution_environment_revision_present=bool(collected["resolved_infrastructure_failures"]),
            numeric_environment_equivalence_verified=False, same_interpreter_claim=False,
            accepted_engineering_dependency="previously externally pinned summary; no old actual-reader replay",
            pending_case_ids=collected["pending_case_ids"], pre_spawn_deferred_case_ids=collected["pre_spawn_deferred_case_ids"],
            execution_states=collected["execution_states"], stopped_for_failure_or_drift=collected["stopped_for_failure_or_drift"],
            not_executed_statistics_meaning="no_registered_terminal_outcome_in_this_snapshot_not_a_physical_zero_forward_claim",
            validation_execution_authorized=False, controller_may_have_appended_later_events=True,
            model_or_case_array_or_raw_media_or_weight_read=False, actual_reader_rerun=False,
            statistical_authenticity_flags_preserved_false=True, negative_effects_preserved_complete=True),
        validation_execution_authorized=False, coverage_is_not_validation_authorization=True,
        confidence_intervals=None, p_values=None, ranking_IG_faithfulness_or_AV_certificate=False,
        interpreter_strata=_environment_strata(cases, collected, policy_path=policy_path, legacy_policy_path=legacy_policy_path),
        overall_statistics_are_combined_descriptive_only=True,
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
    for record, content in consumed_requests:
        destination = directory / record["path"]; destination.parent.mkdir(exist_ok=True)
        with destination.open("xb") as stream: stream.write(content)
    for record, content in rebound_requests:
        destination = directory / record["path"]; destination.parent.mkdir(exist_ok=True)
        with destination.open("xb") as stream: stream.write(content)
    for proof_record, contents in consumed_proofs:
        for record, content in contents:
            destination = directory / record["path"]; destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as stream: stream.write(content)
    rows = [dict(row, execution_state=collected["execution_states"][row["case_id"]]) for row in body["case_rows"]]
    with (directory / "case_rows.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    train, val = body["partitions"]["train"], body["partitions"]["val"]
    text = (f"# 冻结队列批次描述快照\n\n训练 complete {train['complete_n']}/24，排除 {train['excluded_n']}，执行／回读失败 {train['execution_or_binding_failure_n']}；验证 complete {val['complete_n']}/8。"
            f"尚无登记 terminal {train['not_executed_n']} 个 train，其中 pending {len(collected['pending_case_ids'])}，pre-spawn deferred {len(collected['pre_spawn_deferred_case_ids'])}；pending 不代表物理零次前向。\n\n"
            f"主比较为固定真类 target−random：speaker 宏平均 logit {train['logit']['primary_target_minus_random']['speaker_macro_mean']}，概率 {train['probability_pp']['primary_target_minus_random']['speaker_macro_mean']} pp。"
            "负效应保留为 complete；非完整效果为 null，未填零。训练／验证、speaker／session 描述分开；范围与 LOSO 范围不是置信区间，无 p 值。\n\n"
            "原统计体 authenticity=False 保留，外层仅核已接受 reader verdict 与登记事件的 hash 连接；未重新读取执行 case、数组、权重或媒体。覆盖门槛不能授予验证执行；本工具 validation_execution_authorized=False，亦无排序、IG、faithfulness 或 AV 证书。\n\n"
            f"已解析 {len(collected['resolved_infrastructure_failures'])} 个严格有据的启动前身份失败修复。原失败原文及unknown值完整保留于failure_history；修复后只撤销科学结果中的未启动失败占位，不填效应，不删除历史。原请求bytes按SHA分层；工程首例未重读其请求，解释器单列unknown。跨解释器数值等价未验证，整体均值仅合并描述；请同时阅读interpreter_strata。\n")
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
