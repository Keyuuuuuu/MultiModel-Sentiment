"""Immutable remaining-train roster and coverage/stop arithmetic, never a worker.

Source authentication remains with the real readers/controller. The engineering
baseline is accepted only as the exact already published source/readback packet,
not a caller's completed/verified Boolean. Later verdict registrations are
provided evidence; checking their fields/hashes does not authenticate execution.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

QUEUE_PIN = "265b00fc32a3f3b31c3fa84cbb5737f75d9c0115c01ce27152419f23f8bfd303"
METHOD_PIN = "927934f1aa583b51159897ebcff5b849e7a93bf4dcead3fb6aaea319e289aad1"
ENGINEERING_A_PIN = "08d1da6a32d580aaad9bf27bcd4b9ce4bedb08c19d3bcab832a99b45f679a313"
ENGINEERING_B_PIN = "a2a8a1830b52287fdf55cc9197d4325ef40d00a2ec4b8f2d6c6d9202739f0f5f"
ENGINEERING_READBACK_PIN = "2b9333fbd4d4a50f9fb3ce38e3c779e0233ad3b17e225e55363e3175b137a32c"
ENGINEERING_READER_PIN = "9add04888d553415d0ac64d9672689fd8a2b1b8e4f7fc4eda95b46aaa2b27f7c"
TRAIN_ROSTER_PIN = "583b7b46e8a16821ed6ad317c47eddb34de9bd1de9aa8324b9ef2bdea8614171"
CLASSES = ["ang", "hap", "neu", "sad"]
EXCLUSIONS = {"excluded_quality_gate", "excluded_no_positive_support", "excluded_insufficient_complete_blocks"}
PRESTART_DEFER = {"deferred_resources", "deferred_active_scope_lock"}
FILES = ("source_queue.json", "method_policy.json", "engineering_a_manifest.json", "engineering_a_report.json",
    "engineering_b_manifest.json", "engineering_b_report.json", "engineering_readback.json", "engineering_reader.py",
    "batch_policy.json", "plan.json")


def _canonical(v): return json.dumps(v,sort_keys=True,separators=(",", ":"),ensure_ascii=False,allow_nan=False).encode("utf-8")
def _sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _digest(v): return hashlib.sha256(_canonical(v)+b"\n").hexdigest()
def _hex(v): return isinstance(v,str) and len(v)==64 and all(c in "0123456789abcdef" for c in v)


def _read(path):
    p=Path(path)
    if p.is_symlink() or not p.is_file() or p.stat().st_size>1024*1024: raise ValueError("Bounded regular batch metadata required")
    def pairs(items):
        d={}
        for k,v in items:
            if k in d: raise ValueError("Duplicate batch JSON key")
            d[k]=v
        return d
    result=json.loads(p.read_text("utf-8"),object_pairs_hook=pairs);_canonical(result);return result


def _write(path,value):
    with Path(path).open("xb") as f:f.write(_canonical(value)+b"\n")


def endpoint_cohort_batch_policy():
    return dict(schema_version=1,policy_id="fixed_remaining23_train_after_source_bound_engineering_v1",
        queue_sha256=QUEUE_PIN,method_policy_sha256=METHOD_PIN,
        order="train_only_ascending_original_selection_sha256_then_sample_id",replacement_allowed=False,
        engineering_baseline="exact_original_A_and_B_manifest_report_and_pinned_actual_readback_packet",
        later_qualification_exclusion="record_in_all24_denominator_then_continue_remaining_train",
        engineering_qualification_exclusion="stop_candidate_batch_preserve_remaining_not_executed",
        drift="source_parent_input_protocol_forward_or_identity_drift_stop_batch_preserve_evidence",
        execution_failure="OOM_deadline_worker_or_supervision_failure_stop_batch_save_diagnostics_no_auto_retry",
        defer="only_proven_pre_spawn_zero_calls_no_job_no_witness; keep_same_request_and_source_identity",
        advancement="complete_requires19fw1back_and19_completed_forward_witness_pairs; qualification_exclusion_requires14fw1back_and14_pairs; known_OS_job_assignment_required",
        spawned_case_auto_retry=False,source_or_scope_repair_requires_new_frozen_version=True,
        validation_gate=dict(minimum_complete_train_cases=20,minimum_complete_per_train_speaker=3,minimum_complete_per_target_class=4),
        ledger_rules=["append_only_unique_event_id_and_previous_event_hash",
            "bind_plan_case_order_request_hash_source_parent_method_queue_and_admission_id",
            "separate_each_pre_spawn_admission_receipt_keep_same_case_request_source_when_deferred",
            "unknown_or_accepted_job_is_not_no_start; no_automatic_retry_after_spawn",
            "at_most_one_spawned_attempt_and_one_terminal_result_per_case_in_this_batch",
            "complete_or_excluded_scientific_verdict_requires_external_actual_reader_registration",
            "never_overwrite_failures_replace_samples_or_count_duplicate_effects",
            "source_or_execution_failure_stops_new_dispatch_until_diagnosed_and_new_scope_frozen"],
        execution_authorized=False,source_provenance_authenticated=False,validation_execution_authorized=False)


def classify_endpoint_batch_outcome(status, *, worker_spawned, actual_model_forwards=None,
        actual_input_backwards=None, os_job_assigned=None, case_witness_count=None, engineering_first=False):
    """Pure stop/defer/exclusion policy. Unknown execution evidence fails closed.

    ``case_witness_count`` counts completed before/after forward witness pairs,
    not the number of JSON files. A reader, not this function, authenticates them.
    """
    if type(worker_spawned) is not bool or type(engineering_first) is not bool or not isinstance(status,str):
        raise ValueError("Explicit status, Boolean start and engineering identity required")
    proven_no_start=(worker_spawned is False and type(actual_model_forwards) is int and actual_model_forwards==0
        and type(actual_input_backwards) is int and actual_input_backwards==0 and os_job_assigned is False
        and type(case_witness_count) is int and case_witness_count==0)
    known_execution=(worker_spawned is True and os_job_assigned is True
        and type(actual_model_forwards) is int and type(actual_input_backwards) is int
        and type(case_witness_count) is int and case_witness_count==actual_model_forwards)
    if status in PRESTART_DEFER and proven_no_start:
        action="defer_same_request_without_advancing";stop=False;retry=True;category="pre_spawn_defer"
    elif status=="complete" and known_execution and (actual_model_forwards,actual_input_backwards)==(19,1):
        action="register_complete_then_continue_train";stop=False;retry=False;category="complete"
    elif status in EXCLUSIONS and known_execution and (actual_model_forwards,actual_input_backwards)==(14,1) and not engineering_first:
        action="register_qualification_exclusion_then_continue_train";stop=False;retry=False;category="qualification_exclusion"
    else:
        action="stop_batch_preserve_diagnostics";stop=True;retry=False
        category="engineering_first_failure" if engineering_first else "drift_or_execution_failure_or_unknown_evidence"
    return dict(status=status,action=action,category=category,stop_batch=stop,
        same_request_unstarted_continuation_allowed=retry,spawned_case_automatic_retry_allowed=False,
        advance_to_different_case=not stop and not retry,proven_no_start=proven_no_start,
        source_provenance_authenticated=False,execution_authorized=False)


def _derive(directory):
    """Read only small pinned metadata; do not invoke or replace actual readers."""
    fixed={"source_queue.json":QUEUE_PIN,"method_policy.json":METHOD_PIN,
        "engineering_a_manifest.json":ENGINEERING_A_PIN,"engineering_b_manifest.json":ENGINEERING_B_PIN,
        "engineering_readback.json":ENGINEERING_READBACK_PIN,"engineering_reader.py":ENGINEERING_READER_PIN}
    if any(_sha(directory/name)!=pin for name,pin in fixed.items()):
        raise ValueError("Exact original queue/method/engineering source packet required; provided flags are insufficient")
    queue,method,am,bm,ar,br,verdict=(_read(directory/name) for name in ("source_queue.json","method_policy.json",
        "engineering_a_manifest.json","engineering_b_manifest.json","engineering_a_report.json","engineering_b_report.json","engineering_readback.json"))
    for report,manifest,label in (("engineering_a_report.json",am,"phase_a_report.json"),("engineering_b_report.json",bm,"phase_b_report.json")):
        item=manifest["files"][label]
        if _sha(directory/report)!=item["sha256"] or (directory/report).stat().st_size!=item["bytes"]:
            raise ValueError("Engineering report differs from the externally fixed source manifest")
    if (queue["protocol_policy_sha256"]!=METHOD_PIN or queue["selected_counts"]!={"train":24,"val":8}
            or len(queue["cases"])!=32 or queue["original_32_rows_replaced_or_reselected"] is not False
            or method["classes"]!=CLASSES or method["cohort"]["replace_missing_or_failed_cases"] is not False):
        raise ValueError("Exact frozen32 cohort protocol required")
    rows=queue["cases"]
    if len({r["case_id"] for r in rows})!=32 or len({r["sample_id"] for r in rows})!=32:
        raise ValueError("Unique original cohort identities required")
    train=sorted((r for r in rows if r["partition"]=="train"),key=lambda r:(r["selection_sha256"],r["sample_id"]))
    val=sorted((r for r in rows if r["partition"]=="val"),key=lambda r:(r["selection_sha256"],r["sample_id"]))
    if len(train)!=24 or len(val)!=8 or [r["case_id"] for r in rows]!=[r["case_id"] for r in train+val]:
        raise ValueError("Frozen source queue original order differs")
    first=train[0]
    if (first["case_id"]!=queue["engineering_first_case_id"] or br["sample_id"]!=first["sample_id"]
            or ar["sample_id"]!=first["sample_id"] or ar["fixed_target_index"]!=first["fixed_target_index"]
            or br["fixed_target_index"]!=first["fixed_target_index"] or br["fixed_target_class"]!=first["fixed_target_class"]
            or ar["source_audio_sha256"]!=first["source_audio_sha256"]
            or ar["normalized_input_sha256"]!=first["normalized_model_input_sha256"]
            or br["input_sha256"]!=first["normalized_model_input_sha256"]
            or br["phase_a_manifest_sha256"]!=ENGINEERING_A_PIN
            or ar["actual_model_forwards"]!=2 or ar["actual_input_backward_calls"]!=1
            or br["actual_phase_b_forwards"]!=17 or br["actual_phase_b_backwards"]!=0
            or br["total_case_forwards"]!=19 or br["total_case_backwards"]!=1
            or br["engineering_first_case_complete"] is not True or br["endpoint_status"]!="complete"
            or verdict["status"]!="passed" or verdict["case_manifest_sha256"]!=ENGINEERING_B_PIN
            or verdict["endpoint_status"]!="complete" or verdict["independent_array_and_source_readback"] is not True
            or verdict["total_case_forwards"]!=19 or verdict["total_case_backwards"]!=1):
        raise ValueError("Only the already source-read complete engineering first may be skipped")
    gate=method["progression"]["validation_gate"]
    if [gate[k] for k in ("minimum_complete_train_cases","minimum_complete_per_train_speaker","minimum_complete_per_target_class")]!=[20,3,4]:
        raise ValueError("Do not relax the frozen validation coverage gate")
    fields=("case_id","sample_id","partition","speaker","session","fixed_target_index","fixed_target_class")
    baseline=dict(case_id=first["case_id"],sample_id=first["sample_id"],status="complete",
        phase_a_manifest_sha256=ENGINEERING_A_PIN,phase_b_manifest_sha256=ENGINEERING_B_PIN,
        reader_verdict_sha256=ENGINEERING_READBACK_PIN,reader_source_sha256=ENGINEERING_READER_PIN,
        external_pinned_readback_bound=True,provided_completed_boolean_used=False,source_provenance_authenticated=False)
    return dict(schema_version=1,work_package="ENDPOINT-COHORT-BATCH-PLAN-001",
        planner_source_sha256=_sha(__file__),queue_sha256=QUEUE_PIN,method_policy_sha256=METHOD_PIN,
        engineering_baseline=baseline,training_roster=[{k:r[k] for k in fields} for r in train],
        remaining_train=[dict(r) for r in train[1:]],remaining_train_count=23,
        remaining_order="original_selection_sha256_then_sample_id",withheld_val_case_ids=[r["case_id"] for r in val],
        val_workers_in_this_plan=0,training_failure_denominator=24,classes=CLASSES.copy(),
        speakers=sorted({r["speaker"] for r in train}),coverage_gate={k:gate[k] for k in
            ("minimum_complete_train_cases","minimum_complete_per_train_speaker","minimum_complete_per_target_class")},
        source_provenance_authenticated=False,actual_execution_performed=False,execution_authorized=False,
        validation_execution_authorized=False,plan_scope="remaining_train_only_after_exact_external_engineering_readback")


def freeze_endpoint_cohort_batch_plan(queue_path,policy_path,directory,*,engineering_case_directory,
        engineering_phase_a_directory,engineering_readback_path,expected_engineering_manifest_sha256,
        expected_engineering_readback_sha256,engineering_reader_path=None):
    """Freeze23 remaining train cases; no provided true Boolean grants a skip."""
    if expected_engineering_manifest_sha256!=ENGINEERING_B_PIN or expected_engineering_readback_sha256!=ENGINEERING_READBACK_PIN:
        raise ValueError("Fixed original engineering manifest and actual-reader verdict pins required")
    directory=Path(directory)
    if directory.exists():raise FileExistsError("Batch plans are immutable; choose a new directory")
    eb,ea,readback=Path(engineering_case_directory),Path(engineering_phase_a_directory),Path(engineering_readback_path)
    reader=Path(engineering_reader_path) if engineering_reader_path is not None else readback.with_name("readback_actual_case_R2.py")
    sources={"source_queue.json":Path(queue_path),"method_policy.json":Path(policy_path),
        "engineering_a_manifest.json":ea/"manifest.json","engineering_a_report.json":ea/"phase_a_report.json",
        "engineering_b_manifest.json":eb/"manifest.json","engineering_b_report.json":eb/"phase_b_report.json",
        "engineering_readback.json":readback,"engineering_reader.py":reader}
    raw={name:path.read_bytes() for name,path in sources.items()}
    if any(path.is_symlink() or not path.is_file() or len(raw[name])>1024*1024 for name,path in sources.items()):
        raise ValueError("Small original regular engineering/source metadata only")
    # Validate all pins before publishing even an incomplete plan directory.
    fixed={"source_queue.json":QUEUE_PIN,"method_policy.json":METHOD_PIN,"engineering_a_manifest.json":ENGINEERING_A_PIN,
        "engineering_b_manifest.json":ENGINEERING_B_PIN,"engineering_readback.json":ENGINEERING_READBACK_PIN,"engineering_reader.py":ENGINEERING_READER_PIN}
    if any(hashlib.sha256(raw[name]).hexdigest()!=pin for name,pin in fixed.items()):
        raise ValueError("Exact frozen batch-source packet differs")
    directory.mkdir(parents=True)
    for name,data in raw.items():
        with (directory/name).open("xb") as f:f.write(data)
    plan=_derive(directory);plan["created_at"]=datetime.now(timezone.utc).isoformat()
    _write(directory/"batch_policy.json",endpoint_cohort_batch_policy());_write(directory/"plan.json",plan)
    _write(directory/"manifest.json",dict(schema_version=1,files={name:dict(bytes=(directory/name).stat().st_size,sha256=_sha(directory/name)) for name in FILES}))
    return dict(plan=plan,directory=str(directory.resolve()),manifest_sha256=_sha(directory/"manifest.json"))


def verify_endpoint_cohort_batch_plan(directory,*,expected_manifest_sha256):
    directory=Path(directory)
    if not _hex(expected_manifest_sha256) or _sha(directory/"manifest.json")!=expected_manifest_sha256:
        raise ValueError("External immutable batch-plan manifest differs")
    if directory.is_symlink() or {p.name for p in directory.iterdir()}!=set(FILES)|{"manifest.json"}:
        raise ValueError("Closed batch-plan inventory required")
    inventory=_read(directory/"manifest.json")
    if inventory.get("schema_version")!=1 or set(inventory.get("files",{}))!=set(FILES):raise ValueError("Batch inventory differs")
    for name,item in inventory["files"].items():
        p=directory/name
        if p.is_symlink() or p.stat().st_size!=item["bytes"] or _sha(p)!=item["sha256"]:raise ValueError("Batch saved bytes changed")
    if _canonical(_read(directory/"batch_policy.json"))!=_canonical(endpoint_cohort_batch_policy()):raise ValueError("Frozen batch stop/coverage policy differs")
    plan=_read(directory/"plan.json");observed=dict(plan);stamp=observed.pop("created_at",None)
    if not isinstance(stamp,str) or len(stamp)>64 or datetime.fromisoformat(stamp).utcoffset()!=timezone.utc.utcoffset(None):raise ValueError("UTC batch plan timestamp required")
    if _canonical(observed)!=_canonical(_derive(directory)):raise ValueError("Frozen remaining roster/baseline/gate differs")
    return dict(plan=plan,directory=str(directory.resolve()),manifest_sha256=_sha(directory/"manifest.json"))


def endpoint_cohort_coverage_gate(plan,registered_verdicts,*,expected_verdicts_sha256=None):
    """Count provided reader registrations against frozen truths, never argmax.

    A structurally valid registration is not authenticated here. The controller
    must independently verify/register it before passing it into this function.
    """
    if not isinstance(registered_verdicts,list):raise ValueError("Ordered actual-reader registrations required")
    supplied=_digest(registered_verdicts)
    if expected_verdicts_sha256 is not None and (not _hex(expected_verdicts_sha256) or supplied!=expected_verdicts_sha256):
        raise ValueError("Externally pinned verdict registration set differs")
    rows={r["case_id"]:r for r in plan["training_roster"]};first=plan["engineering_baseline"]["case_id"]
    if (len(rows)!=24 or _digest(plan["training_roster"])!=TRAIN_ROSTER_PIN
            or first!="fold0:train:Ses03F_impro02_F007:hap" or first not in rows
            or sorted({r["speaker"] for r in rows.values()})!=plan["speakers"]
            or plan["queue_sha256"]!=QUEUE_PIN or plan["method_policy_sha256"]!=METHOD_PIN
            or plan["engineering_baseline"]["phase_b_manifest_sha256"]!=ENGINEERING_B_PIN
            or plan["engineering_baseline"]["reader_verdict_sha256"]!=ENGINEERING_READBACK_PIN):raise ValueError("Frozen batch plan required")
    complete={first};seen=set();status_counts={};blocking=[]
    for record in registered_verdicts:
        if not isinstance(record,dict) or record.get("case_id") not in rows or record["case_id"]==first or record["case_id"] in seen:
            raise ValueError("Unique remaining-train reader verdict required; no val, replacement or duplicate baseline")
        if (record.get("queue_sha256")!=QUEUE_PIN or record.get("method_policy_sha256")!=METHOD_PIN
                or any(not _hex(record.get(k)) for k in ("case_manifest_sha256","reader_source_sha256","reader_verdict_sha256"))
                or not isinstance(record.get("status"),str) or not 1<=len(record["status"])<=128):
            raise ValueError("Provided actual-reader source/content bindings required, not a verified Boolean")
        case_id,status=record["case_id"],record["status"];seen.add(case_id);status_counts[status]=status_counts.get(status,0)+1
        if status=="complete":complete.add(case_id)
        elif status not in EXCLUSIONS:blocking.append(dict(case_id=case_id,status=status))
    speakers={speaker:0 for speaker in plan["speakers"]};classes={label:0 for label in CLASSES}
    for case_id in complete:
        row=rows[case_id];speakers[row["speaker"]]+=1;classes[row["fixed_target_class"]]+=1
    enough_total=len(complete)>=20;enough_speakers=all(n>=3 for n in speakers.values());enough_classes=all(n>=4 for n in classes.values())
    arithmetic=enough_total and enough_speakers and enough_classes
    return dict(complete_train_count=len(complete),complete_per_speaker=speakers,complete_per_target_class=classes,
        training_failure_denominator=24,registered_remaining_cases=len(seen),pending_train_cases=23-len(seen),
        status_counts=status_counts,minimum_total_met=enough_total,all_frozen_speakers_met=enough_speakers,
        all_frozen_target_classes_met=enough_classes,coverage_arithmetic_passed=arithmetic,
        blocking_registered_outcomes=blocking,coverage_gate_passed=arithmetic and not blocking,
        registered_verdicts_sha256=supplied,source_provenance_authenticated=False,
        registrations_independently_authenticated_by_this_function=False,validation_execution_authorized=False,
        source_of_truth_for_speaker_class="frozen_original_train_queue_not_verdict_prediction")
