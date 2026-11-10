"""V4 metadata summary: a strictly proved unstarted runtime revision.

The complete original hash chain is retained, including the old unknown-start
failure and its exact resolution. No model, original media, checkpoint or
scientific array reader is imported. Interpreter groups are descriptive only.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath

from . import endpoint_cohort_batch_summary_v3 as V3

V3_SOURCE_PIN='624df94e127eb75d0c4d685fb164e9d32673496c6cf390a41ede22dfb4e8b88f'
RUNTIME_REVISION_VERIFIER_PIN='e52a5c8cbdd0a6f505a50402ffa5bab7d50280d7f74853b42421af07a5e85fad'
REVISION_KIND='execution_environment_revision_registered_unstarted'
REVISION_CASE='fold0:train:Ses03F_script01_3_M041:sad'
OLD_RUNTIME_PIN='17e6b9d2e702b43fd88154d9df419d32eab10728151f81d921bf32684ffd459e'
NEW_RUNTIME_PIN='6226f0233b9cb842eee9bbd13af80ac23abc62ecca67004419f8a445ade1830b'
ORIGINAL_REQUEST_PIN='fb8c82e39a1c03d2de982d04a314115771bdfbc5b3a37112f1f4e51eef22b101'
ORIGINAL_DEFERRED_PIN='83cead6179a2f4e00e9d68161b5a4657fdcd67f86a4701cca5ca203344731b6d'
ORIGINAL_HEADER_PIN='995a915a9407c39f409994695b4efa2aa830e8c5e77f5dbfe1e066bf8081ded4'
REVISION_PROOF_PATH='runtime_revision_v4_R1'

ROOT=V3.ROOT
METHOD_PIN=V3.METHOD_PIN
QUEUE_PIN=V3.QUEUE_PIN
COHORT_JSON_PIN=V3.COHORT_JSON_PIN
ENGINEERING_PIN=V3.ENGINEERING_PIN
ENGINEERING_SUMMARY_PIN=V3.ENGINEERING_SUMMARY_PIN
ENGINEERING_READER_PIN=V3.ENGINEERING_READER_PIN
ENGINEERING_ID=V3.ENGINEERING_ID
PRODUCER=V3.PRODUCER
READER=V3.READER
PRODUCER_PIN=V3.PRODUCER_PIN
READER_PIN=V3.READER_PIN
STATISTICS_PIN=V3.STATISTICS_PIN
POLICY=V3.POLICY
LEGACY_POLICY=V3.LEGACY_POLICY
COHORT=V3.COHORT
ENGINEERING_SUMMARY=V3.ENGINEERING_SUMMARY
CLASSES=V3.CLASSES
IDENTITY_FAILURE=V3.IDENTITY_FAILURE
SCOPE_PIN=V3.SCOPE_PIN
statistics=V3.statistics
_require=V3._require
_canonical=V3._canonical
_same=V3._same
_hex=V3._hex
_sha=V3._sha
_json=V3._json
_relative_path=V3._relative_path
_read_registered_verdict=V3._read_registered_verdict
_metadata_member=V3._metadata_member
_request_path=V3._request_path
_read_request_environment=V3._read_request_environment
_load_identity_resolution=V3._load_identity_resolution
_validate_identity_resolution=V3._validate_identity_resolution
parse_endpoint_batch_events=V3.parse_endpoint_batch_events
_outcome=V3._outcome
_engineering=V3._engineering
_registered=V3._registered

def _validate_runtime_revision(event,deferred,dispatch,proof,header):
    """One exact V4 registration, never a generic failure override."""
    expected=dict(kind=REVISION_KIND,case_id=REVISION_CASE,
        original_request_path='q/17.json',original_request_sha256=ORIGINAL_REQUEST_PIN,
        original_deferred_event_sha256=ORIGINAL_DEFERRED_PIN,
        source_snapshot_header_sha256=ORIGINAL_HEADER_PIN,
        proof_path=REVISION_PROOF_PATH,
        old_python_executable_sha256=OLD_RUNTIME_PIN,new_python_executable_sha256=NEW_RUNTIME_PIN,
        rebound_request_path='q/17r2.json',rebound_case_directory='r/17r2',
        proven_no_start=True,historical_results_preserved=True,numeric_environment_equivalence_verified=False)
    envelope={'event_id','previous_event_sha256','event_sha256','at'}
    _require(isinstance(event,dict) and set(event)==set(expected)|envelope|{'proof_manifest_sha256','rebound_request_sha256'},
        'Exact typed V4 environment-registration fields required')
    _require(all(_same(event.get(k),v) for k,v in expected.items())
        and type(event['event_id']) is int and event['event_id']==56
        and event['previous_event_sha256']==ORIGINAL_DEFERRED_PIN
        and _hex(event['event_sha256']) and _hex(event['proof_manifest_sha256'])
        and _hex(event['rebound_request_sha256']) and event['rebound_request_sha256']!=ORIGINAL_REQUEST_PIN,
        'Typed V4 environment registration identity differs')
    _require(isinstance(event['at'],str) and datetime.fromisoformat(event['at']).tzinfo is not None,
        'Timezone-aware revision-registration timestamp required')
    _require(isinstance(deferred,dict) and deferred.get('kind')=='admission_deferred'
        and type(deferred.get('event_id')) is int and deferred['event_id']==55
        and deferred.get('event_sha256')==ORIGINAL_DEFERRED_PIN
        and deferred.get('case_id')==REVISION_CASE and deferred.get('request_sha256')==ORIGINAL_REQUEST_PIN
        and deferred.get('decision',{}).get('proven_no_start') is True
        and dispatch.get('case_id')==REVISION_CASE and dispatch.get('request_path')=='q/17.json'
        and dispatch.get('request_sha256')==ORIGINAL_REQUEST_PIN
        and dispatch.get('python_executable_sha256')==OLD_RUNTIME_PIN,
        'Revision needs the exact latest55 unstarted request and dispatch')
    _require(isinstance(proof,dict) and all(_same(proof.get(k),v) for k,v in expected.items()
        if k not in {'kind','proof_path'}), 'Frozen runtime-revision proof/event binding differs')
    _require(proof.get('source_model_sha256')==header['model_source_sha256']
        and proof.get('rebound_request_sha256')==event['rebound_request_sha256']
        and type(proof.get('event_prefix_count')) is int and proof['event_prefix_count']==55
        and _hex(proof.get('event_prefix_sha256'))
        and type(proof.get('model_worker_spawns_by_proof')) is int and proof['model_worker_spawns_by_proof']==0
        and type(proof.get('model_calls_by_proof')) is int and proof['model_calls_by_proof']==0
        and proof.get('failed_session_process_image_sha256') is None,
        'Proof must preserve rebound bytes, unknown process-image identity, zero start and source protocol')


def _validate_rebound_request(old_request,new_request):
    old_directory=old_request['case_directory']
    path_type=PureWindowsPath if '\\' in old_directory or ':' in old_directory else PurePosixPath
    expected_directory=str(path_type(old_directory).parent/'17r2')
    _require(set(old_request)==set(new_request)
        and {k for k in old_request if not _same(old_request[k],new_request[k])}=={'case_directory','python_executable_sha256'}
        and old_request['python_executable_sha256']==OLD_RUNTIME_PIN
        and new_request['python_executable_sha256']==NEW_RUNTIME_PIN
        and path_type(old_directory).name=='17' and new_request['case_directory']==expected_directory,
        'New q17r2 must change only its output directory and executable byte pin')


def _load_runtime_revision(directory,event,deferred,dispatch,header,row,ordinal,raw_events):
    _require(_hex(RUNTIME_REVISION_VERIFIER_PIN),'Frozen V4 proof verifier must be pinned before use')
    from . import endpoint_cohort_runtime_revision_v4 as verifier
    _require(_sha(verifier.__file__)==RUNTIME_REVISION_VERIFIER_PIN,'V4 proof verifier source differs')
    root=_metadata_member(directory,event.get('proof_path'))
    verified=verifier.verify_runtime_revision_v4(root,expected_manifest_sha256=event.get('proof_manifest_sha256'))
    proof=verified['proof']
    _validate_runtime_revision(event,deferred,dispatch,proof,header)
    prefix=b''.join(raw_events.splitlines(keepends=True)[:55])
    _require(len(prefix.splitlines())==55 and hashlib.sha256(prefix).hexdigest()==proof['event_prefix_sha256']
        and (root/'inputs/events_prefix55.jsonl').read_bytes()==prefix,
        'Original55 event prefix bytes must remain unchanged, not filtered or re-signed')
    old_request=_json(root/'inputs/original_request.json')
    _require(_sha(root/'inputs/original_request.json')==ORIGINAL_REQUEST_PIN,
        'Exact old q17 bytes required for the two-field patch')
    new_dispatch=dict(request_path=event['rebound_request_path'],request_sha256=event['rebound_request_sha256'],
        python_executable_sha256=NEW_RUNTIME_PIN,event_sha256=event['event_sha256'])
    environment,record,new_raw=_read_request_environment(directory,new_dispatch,row,header,ordinal)
    new_request=json.loads(new_raw)
    _validate_rebound_request(old_request,new_request)
    record['path']=f"runtime_revision_requests/{ordinal:02d}_{row['sample_id']}.json"
    manifest=_json(root/'manifest.json');members=manifest['files']
    _require(isinstance(members,dict) and 1<=len(members)<=128,'Finite closed V4 proof required')
    _require({p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}==set(members)|{'manifest.json'},
        'Closed runtime proof inventory differs')
    files=[('manifest.json',(root/'manifest.json').read_bytes())];total=0
    for relative,item in members.items():
        rel=PurePosixPath(relative);path=root/relative
        _require(not rel.is_absolute() and '..' not in rel.parts and ':' not in relative and '\\' not in relative
            and rel.suffix in {'.json','.jsonl','.py','.txt','.log','.md'}
            and path.resolve().is_relative_to(root.resolve()) and not path.is_symlink()
            and path.stat().st_size==item['bytes']<=4*1024*1024 and _sha(path)==item['sha256'],
            'Only bounded runtime proof metadata/source may be consumed')
        data=path.read_bytes();total+=len(data);files.append((relative,data))
    _require(total<=16*1024*1024,'Finite runtime proof byte budget exceeded')
    return proof,files,record,new_raw

def _collect(cases, engineering, engineering_binding, events, header, load_verdict, load_resolution=None, load_request=None, load_revision=None):
    by_id = {row["case_id"]: row for row in cases}
    outcomes = {ENGINEERING_ID: engineering}; bindings = [engineering_binding]
    states = {key: "no_dispatch_recorded" for key in by_id}; states[ENGINEERING_ID] = "prior_engineering_complete"
    dispatches = {}; failures = []; pending = set(); deferred = set(); stopped = False
    blockers = {}; drift_stop = False; failure_events = {}; resolved = []; required_rebounds = {}; environments = {}
    revisions = []
    prior_event = None
    for event in events:
        case_id = event.get("case_id"); kind = event.get("kind")
        _require(case_id in by_id and case_id != ENGINEERING_ID and by_id[case_id]["partition"] == "train",
                 "Batch events must be unique original remaining-train rows, never val or engineering")
        if kind == "case_dispatch_registered":
            _require(case_id not in outcomes and case_id not in pending and not stopped and _hex(event.get("request_sha256")),
                     "Duplicate, stopped or already measured case dispatch refused")
            if revisions:
                _require(event.get('python_executable_sha256') == NEW_RUNTIME_PIN,
                    'Only the registered new runtime may dispatch after the revision')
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
        elif kind == REVISION_KIND:
            _require(not revisions and case_id == REVISION_CASE and case_id in deferred
                and case_id not in pending and case_id not in outcomes and not stopped
                and not blockers and not drift_stop and prior_event is not None
                and prior_event.get('kind') == 'admission_deferred',
                'One exact deferred/unstarted runtime revision is allowed; never a measured or unknown retry')
            _require(load_revision is not None, 'Strict new runtime proof verifier required')
            proof=load_revision(event,prior_event,dispatches[case_id])
            _validate_runtime_revision(event,prior_event,dispatches[case_id],proof,header)
            required_rebounds[case_id]=event
            revisions.append(dict(case_id=case_id,revision_event=dict(event),proof=dict(proof)))
            # The request remains physically unstarted at registration. Keep
            # the normal deferred state so older catalogue readers stay honest.
            states[case_id]='pre_spawn_deferred_no_model_start'
        elif kind == "case_stopped_for_drift":
            _require(case_id in outcomes and outcomes[case_id]["status"] == "reference_drift", "Drift stop must refer to an actual registered drift")
            drift_stop = True; stopped = True
        else:
            raise ValueError("Unknown batch event kind")
        prior_event = event
    rows = [outcomes[key] for key in by_id if key in outcomes]
    return dict(outcomes=rows, row_bindings=bindings, failures=[f for f in failures if not f["resolved"]], failure_history=failures,
                resolved_infrastructure_failures=resolved, environment_by_case=environments, environment_revisions=revisions,
                execution_states=states, pending_case_ids=sorted(pending),
                pre_spawn_deferred_case_ids=sorted(deferred), stopped_for_failure_or_drift=stopped)

def _environment_strata(cases,collected,*,policy_path,legacy_policy_path):
    # Preserve v3's exact per-request outcome groups. A newly announced runtime
    # with no accepted terminal outcome is a separate empty group, never a zero
    # effect or evidence that a later in-flight dispatch made zero forwards.
    result=V3._environment_strata(cases,collected,policy_path=policy_path,legacy_policy_path=legacy_policy_path)
    announced={r['revision_event']['new_python_executable_sha256'] for r in collected['environment_revisions']}
    present={r['python_executable_sha256'] for r in result}
    for identity in sorted(announced-present):
        body=statistics.summarize_endpoint_cohort(cases,[],policy_path=policy_path,
            legacy_policy_path=legacy_policy_path,expected_policy_sha256=METHOD_PIN)
        train=body['partitions']['train']
        result.append(dict(python_executable_sha256=identity,member_case_ids=[],registered_outcome_count=0,
            environment_evidence='new_unstarted_request_and_revision_proof_only_no_accepted_terminal_outcomes',
            complete_n=0,excluded_n=0,execution_or_binding_failure_n=0,
            logit=train['logit'],probability_pp=train['probability_pp'],
            numeric_environment_equivalence_verified=False,confidence_intervals=None,p_values=None,
            denominator_note='empty accepted-outcome subset; later pending work is not assumed physically unstarted',
            statistical_authenticity_flags_preserved_false=True))
    return sorted(result,key=lambda row:row['python_executable_sha256'] or '')

def summarize_endpoint_cohort_train_batch(batch_directory, directory, *, expected_header_sha256,
        expected_events_sha256, cohort_path=COHORT, engineering_summary_directory=ENGINEERING_SUMMARY,
        policy_path=POLICY, legacy_policy_path=LEGACY_POLICY):
    """Write one immutable event-prefix description; never open a worker case."""
    _require(_sha(V3.__file__)==V3_SOURCE_PIN,'Frozen v3 metadata helpers differ')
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
    case_by_id = {row["case_id"]: row for row in cases}; consumed_verdicts = []; consumed_requests = []; consumed_proofs = []; rebound_requests = []; runtime_proofs = []; runtime_rebounds = []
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
    def load_revision(event,deferred,dispatch):
        proof,files,record,content=_load_runtime_revision(batch_directory,event,deferred,dispatch,header,
            case_by_id[event['case_id']],len(runtime_rebounds)+1,raw)
        runtime_rebounds.append((record,content));records=[]
        for original,data in files:
            relative=f"runtime_revision_proofs/{len(runtime_proofs)+1:02d}/{original}" + ("" if original=='manifest.json' else '.txt')
            item=dict(path=relative,original_relative_path=original,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
            records.append((item,data))
        runtime_proofs.append((dict(source_proof_path=event['proof_path'],manifest_sha256=event['proof_manifest_sha256'],
            revision_event_sha256=event['event_sha256'],files=[r for r,c in records]),records))
        return proof
    collected = _collect(cases, engineering, binding, events, header, load, load_resolution, load_request,load_revision)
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
            runtime_revision_proof_snapshots=[record for record,contents in runtime_proofs],
            runtime_revision_request_snapshots=[record for record,content in runtime_rebounds],
            execution_environment_revisions=collected['environment_revisions'],
            execution_environment_by_case=collected["environment_by_case"],
            execution_environment_revision_present=bool(collected["resolved_infrastructure_failures"] or collected["environment_revisions"]),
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
    for record, content in runtime_rebounds:
        destination=directory/record['path'];destination.parent.mkdir(parents=True,exist_ok=True)
        with destination.open('xb') as stream:stream.write(content)
    for proof_record,contents in runtime_proofs:
        for record,content in contents:
            destination=directory/record['path'];destination.parent.mkdir(parents=True,exist_ok=True)
            with destination.open('xb') as stream:stream.write(content)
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
    text += (f"\n另有{len(collected['environment_revisions'])}项严格未启动环境版本登记；它不是case失败或科学结果，旧controller拒绝原件保存在proof。"
        "登记时仅证明原请求未启动，不把后续pending派发误写为零前向。新环境无accepted terminal时，独立分层成员数为0、均值null；当前磁盘exe摘要不冒充失败瞬间process image摘要。\n")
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

if __name__ == "__main__":main()
