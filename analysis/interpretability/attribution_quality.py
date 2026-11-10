"""Read-only assessment of a fixed 16/32/64-step IG evidence grid.

Passing these declared finite-grid checks is not a proof of convergence,
faithfulness, semantic validity, or parent-model authenticity. Existing runs
are never rerun or changed. The assessment claim precedes this reader only;
it does not predate the IG executions or erase development exposure.
"""
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from .input_attribution import verify_attribution
from .trace_recorder import CLASSES, _class_definition, _contract_context, _raw, canonical, sha
from .window_controls import _write

POLICY_SHA256 = "44a2c9b7473eab877afb91d0bd793cf7154afbd7f3357876c93f5061c2c844a2"
FINGERPRINT_SCHEMA = "sorted_state_dict_name_dtype_shape_rawbytes_v1"
COMPUTATION_SCHEMA = "named_modules_public_plain_attributes_config_callables_v1"
MODEL_HASHES = ("model_state_sha256", "model_implementation_sha256",
                "model_computation_sha256", "model_buffers_sha256")


def _read(path):
    return json.loads(Path(path).read_text("utf-8"))


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _tensor_signature(tensors):
    return {name: dict(dtype=str(value.dtype), shape=list(value.shape),
                      sha256=hashlib.sha256(_raw(value)).hexdigest()) for name, value in sorted(tensors.items())}


def _class_metadata(class_contract, branch):
    """Keep the legacy six-class default and one exact standalone audio schema."""
    schema_version, classes = _class_definition(class_contract, branch)
    metadata = dict(schema_version=schema_version, classes=classes)
    if class_contract is not None:
        contract = json.loads(canonical(class_contract))
        metadata.update(class_contract=contract, dataset=contract["dataset"],
            protocol_id=contract["protocol_id"], branch=branch,
            input_modalities=["audio"], eligible_as_paired_AV_parent=False,
            class_adaptation_work_package="IEMOCAP-IG-QUALITY-001")
    return metadata


def _run_classes_match(report, claim, metadata, branch):
    """Source claims cannot borrow a four-class label from an assessment call."""
    contract = metadata.get("class_contract")
    expected_schema, classes = _class_definition(contract, branch)
    for record in (report, claim):
        # Original schema1 claims omitted these fields. Schema2 is explicit.
        if (record.get("schema_version", 1) != expected_schema
                or record.get("classes", CLASSES) != classes
                or record.get("class_contract") != contract):
            return False
    try:
        _contract_context(claim["context"], contract)
    except (KeyError, TypeError, ValueError):
        return False
    return True


def _snapshot(directory, deadline):
    deadline()
    manifest = _read(directory / "manifest.json")
    files = manifest["files"]
    if (not 1 <= len(files) <= 128 or len({f["path"] for f in files}) != len(files)
            or sum(f["bytes"] for f in files) > 129 * 1024 * 1024):
        raise ValueError("Invalid finite source bundle manifest")
    result = {"manifest.json": sha(directory / "manifest.json")}
    for item in files:
        deadline()
        name = item["path"]
        path = directory / name
        if Path(name).name != name or path.is_symlink() or name == "manifest.json":
            raise ValueError("Only flat original source files accepted")
        if path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
            raise ValueError("Source IG bundle bytes changed")
        result[name] = item["sha256"]
    deadline()
    return result


def assess_ig_quality(plan, policy_path, directory, *, max_seconds=120, class_contract=None):
    """Assess only the explicitly registered, already sealed IG directories.

    plan contains schema_version=1, plan_id, partition, branch, sample_id,
    target_class and runs=[{steps,directory,manifest_sha256}, ...]. All three
    steps 16,32,64 are mandatory. Manifest hashes freeze the selected runs.
    class_contract=None retains CREMA6/schema1. The exact named A000 audio
    contract opts into schema2 evidence; the assessment plan stays schema1.
    The time limit is cooperative; it cannot interrupt native I/O.
    """
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError("One immutable directory per quality assessment")
    started = time.monotonic()
    if not math.isfinite(max_seconds) or not 0 < max_seconds <= 120:
        raise ValueError("Finite cooperative budget up to120 seconds required")
    if plan.get("partition") not in {"train", "val"}:
        raise ValueError("IG quality refuses test before reading source evidence")
    class_metadata = _class_metadata(class_contract, plan.get("branch"))
    classes = class_metadata["classes"]
    expected = {"schema_version", "plan_id", "partition", "branch", "sample_id", "target_class", "runs"}
    if (set(plan) != expected or plan["schema_version"] != 1 or not isinstance(plan["plan_id"], str)
            or not plan["plan_id"] or plan["branch"] not in {"audio", "visual"}
            or not isinstance(plan["sample_id"], str) or not plan["sample_id"]
            or plan["target_class"] not in classes or not isinstance(plan["runs"], list)
            or not 1 <= len(plan["runs"]) <= 3):
        raise ValueError("Explicit fixed train/val IG assessment plan required")
    for run in plan["runs"]:
        if (set(run) != {"steps", "directory", "manifest_sha256"} or type(run["steps"]) is not int
                or not isinstance(run["directory"], str) or not run["directory"] or not _hex(run["manifest_sha256"])):
            raise ValueError("Fixed source directory, steps and manifest hash required")
    source_paths = [Path(run["directory"]).resolve() for run in plan["runs"]]
    if len({str(path).casefold() for path in source_paths}) != len(source_paths):
        raise ValueError("Source IG directories must be distinct")
    if any(directory.resolve().is_relative_to(path) for path in source_paths):
        raise ValueError("Assessment cannot write inside an original IG bundle")
    policy_bytes = Path(policy_path).read_bytes()
    if hashlib.sha256(policy_bytes).hexdigest() != POLICY_SHA256:
        raise ValueError("Only the locked IG quality v1 policy is supported")
    policy = json.loads(policy_bytes)

    def deadline():
        if time.monotonic() - started >= max_seconds:
            raise TimeoutError("Original cooperative IG quality deadline exceeded")

    deadline()
    directory.mkdir(parents=True, exist_ok=False)
    _write(directory / "plan.json", plan)
    with (directory / "policy.json").open("xb") as stream:
        stream.write(policy_bytes)
    _write(directory / "execution_claim.json", dict(
        work_package=policy["work_package"], plan_sha256=sha(directory / "plan.json"),
        policy_sha256=POLICY_SHA256, source_sha256=sha(__file__), max_seconds=max_seconds,
        source_runs=plan["runs"], model_execution_performed=False,
        claim_scope="before_this_assessor_read_only_not_before_original_ig_runs",
        historical_development_exposure_preserved=True, **class_metadata))
    reports, identities, snapshots = [], [], []

    def finish(status, **details):
        deadline()
        report = dict(work_package=policy["work_package"], status=status,
            numerical_support_is_explanation_faithfulness=False,
            finite_grid_does_not_guarantee_convergence=True, model_parent_authenticity_proven=False,
            original_runs_modified=False, model_execution_performed=False,
            historical_development_exposure_preserved=True,
            plan_sha256=sha(directory / "plan.json"), policy_sha256=POLICY_SHA256,
            source_snapshots=snapshots, elapsed_seconds=time.monotonic() - started,
            **class_metadata, **details)
        _write(directory / "report.json", report)
        paths = [directory / name for name in ("plan.json", "policy.json", "execution_claim.json", "report.json")]
        _write(directory / "manifest.json", dict(files=[dict(path=p.name, bytes=p.stat().st_size, sha256=sha(p)) for p in paths]))
        result = verify_quality(directory)
        deadline()
        return result

    def ineligible(status, reason):
        return finish(status, numerically_supported_under_policy=False, ranking_eligible=False,
                      reason=reason, run_metrics=reports)

    try:
        if [run["steps"] for run in plan["runs"]] != policy["required_steps"]:
            return ineligible("ineligible_incomplete_declared_grid", "Exactly16,32,64 required; no diagnostic run may be dropped")
        saved_runs = []
        for registered, source in zip(plan["runs"], source_paths):
            deadline()
            before = _snapshot(source, deadline)
            if before["manifest.json"] != registered["manifest_sha256"]:
                raise ValueError("Source manifest differs from predeclared assessment plan")
            verified = verify_attribution(source)
            after = _snapshot(source, deadline)
            if before != after:
                raise ValueError("Source IG bytes changed during assessment read")
            snapshots.append(dict(steps=registered["steps"], files=before))
            raw_report = verified["report"]
            claim, run_plan = _read(source / "execution_claim.json"), _read(source / "plan.json")
            if not _run_classes_match(raw_report, claim, class_metadata, plan["branch"]):
                return ineligible("ineligible_class_contract", "Every source report/claim must retain the explicitly selected class/schema/standalone contract")
            if (raw_report.get("model_fingerprint_schema") != FINGERPRINT_SCHEMA
                    or claim.get("model_fingerprint_schema") != FINGERPRINT_SCHEMA
                    or raw_report.get("model_computation_schema") != COMPUTATION_SCHEMA
                    or claim.get("model_computation_schema") != COMPUTATION_SCHEMA
                    or any(not _hex(raw_report.get(key)) or raw_report.get(key) != claim.get(key) for key in MODEL_HASHES)):
                return ineligible("ineligible_missing_model_fingerprint", "Tensor/computation/buffer/implementation identities must all be explicitly recorded")
            if (raw_report["status"] != "complete" or not raw_report["attribution_generated"]
                    or raw_report["method"] != policy["method"] or raw_report["score"] != policy["score"]
                    or raw_report["quadrature"] != policy["quadrature"]
                    or raw_report.get("signed_raw_attribution") is not True or raw_report.get("normalization") != "none"
                    or raw_report.get("aggregation") != "signed_sum_over_non_time_input_axes"
                    or run_plan.get("aggregation") != "signed_sum_over_non_time_input_axes"
                    or not isinstance(claim.get("forward_equivalence_policy_id"), str)
                    or claim["forward_equivalence_policy_id"] != raw_report.get("forward_equivalence_gate", {}).get("policy_id")
                    or raw_report.get("forward_equivalence_gate", {}).get("accepted") is not True
                    or "forward_equivalence_policy_sha256" not in claim
                    or "forward_equivalence_policy_sha256" not in raw_report
                    or claim["forward_equivalence_policy_sha256"] != raw_report["forward_equivalence_policy_sha256"]
                    or raw_report["classes"] != classes or raw_report["steps"] != registered["steps"]
                    or run_plan.get("schema_version") != 1
                    or run_plan["steps"] != registered["steps"] or run_plan["method"] != policy["method"]
                    or run_plan["baseline_domain"] != policy["baseline_domain"]
                    or raw_report["fixed_target_class"] != plan["target_class"]
                    or run_plan["target_class"] != plan["target_class"] or claim["precision"] != policy["precision"]
                    or claim["branch"] != plan["branch"] or run_plan["branch"] != plan["branch"]
                    or claim["context"]["partition"] != plan["partition"]
                    or claim["context"]["sample_ids"] != [plan["sample_id"]]
                    or run_plan["partition"] != plan["partition"] or run_plan["sample_id"] != plan["sample_id"]
                    or type(claim.get("original_backbone_frozen")) is not bool
                    or not _hex(claim.get("source_sha256"))):
                return ineligible("ineligible_run_contract", "Fixed IG target/context/FP32 source and a valid forward path required")
            inputs = verified["tensors"]["inputs.npz"]
            tensors = verified["tensors"]["attribution.npz"]
            name, mask_name = ("audio", "audio_mask") if plan["branch"] == "audio" else ("frames", "frame_mask")
            value, baseline, attribution = inputs[name], inputs["baseline"], tensors["attribution"]
            mask = inputs[mask_name]
            labels = inputs["labels"]
            if (value.dtype != torch.float32 or baseline.dtype != torch.float32 or attribution.dtype != torch.float32
                    or value.shape != baseline.shape or value.shape != attribution.shape
                    or mask.dtype != torch.bool or mask.ndim != 2 or value.shape[:2] != mask.shape
                    or mask.shape[0] != 1 or not mask.any()
                    or labels.dtype != torch.int64 or labels.shape != (1,)
                    or (labels < 0).any() or (labels >= len(classes)).any()
                    or any(t.is_floating_point() and (t.dtype != torch.float32 or not torch.isfinite(t).all())
                           for t in [*inputs.values(), *tensors.values()])):
                return ineligible("ineligible_raw_tensor_contract", "Finite signed FP32 arrays with identical input/baseline/attribution dimensions required")
            actual_source_hashes = {key: hashlib.sha256(_raw(tensor)).hexdigest()
                                    for key, tensor in inputs.items() if key != "baseline"}
            if claim.get("input_tensor_sha256") != actual_source_hashes:
                return ineligible("ineligible_raw_tensor_contract", "Saved source tensors, including labels, must match their original execution claim")
            expanded = mask.view(*mask.shape, *([1] * (value.ndim - 2))).expand_as(value)
            if (attribution[~expanded].count_nonzero() or baseline[expanded].count_nonzero()
                    or not torch.equal(baseline[~expanded], value[~expanded])):
                return ineligible("ineligible_raw_tensor_contract", "Padding attribution must be zero; normalized baseline must preserve padding only")
            for key in ("original_logits", "differentiable_logits", "baseline_logits"):
                if tensors[key].shape != (1, len(classes)) or tensors[key].dtype != torch.float32:
                    return ineligible("ineligible_raw_tensor_contract", "Actual declared-class FP32 endpoint/baseline logits required")
            context = {key: value for key, value in claim["context"].items() if key != "trace_id"}
            identity = dict(model={key: raw_report[key] for key in MODEL_HASHES},
                fingerprint_schema=raw_report["model_fingerprint_schema"], inputs=_tensor_signature(inputs),
                computation_schema=raw_report["model_computation_schema"],
                original_backbone_frozen=claim["original_backbone_frozen"],
                source_sha256=claim["source_sha256"], context=context, branch=claim["branch"],
                precision=claim["precision"], score=raw_report["score"], target_class=raw_report["fixed_target_class"],
                classes=raw_report["classes"], class_contract=class_metadata.get("class_contract"),
                source_schema_version=raw_report["schema_version"], quadrature=raw_report["quadrature"],
                forward_policy_sha256=claim.get("forward_equivalence_policy_sha256"),
                forward_policy_id=claim.get("forward_equivalence_policy_id"),
                device=claim["device"], torch_version=claim["torch_version"], cuda_runtime=claim.get("cuda_runtime"),
                tf32_matmul=claim["tf32_matmul"], tf32_cudnn=claim["tf32_cudnn"])
            identities.append(identity)
            if any(identity != previous for previous in identities[:-1]):
                return ineligible("ineligible_identity_mismatch", "All source/model/computation/buffer/input/baseline/context/precision/forward-policy identities must match")
            target = classes.index(plan["target_class"])
            endpoint = float(tensors["differentiable_logits"][0, target])
            original_endpoint = float(tensors["original_logits"][0, target])
            baseline_endpoint = float(tensors["baseline_logits"][0, target])
            delta = endpoint - baseline_endpoint
            signed_sum = float(attribution.double().sum())
            residual = signed_sum - delta
            tolerance = policy["completeness_absolute_tolerance"] + policy["completeness_relative_to_score_delta"] * abs(delta)
            reports.append(dict(steps=registered["steps"], signed_attribution_sum=signed_sum,
                target_logit_delta=delta, original_eval_target_logit_delta=original_endpoint - baseline_endpoint,
                completeness_residual=residual, original_eval_completeness_residual=signed_sum - (original_endpoint - baseline_endpoint),
                completeness_absolute_error=abs(residual), completeness_limit=tolerance,
                completeness_pass=abs(residual) <= tolerance, attribution_l1=float(attribution.double().abs().sum()),
                reported_residual_not_used=raw_report.get("completeness_residual")))
            saved_runs.append(tensors)
        last, previous = reports[-1], reports[-2]
        final_attr, previous_attr = saved_runs[-1]["attribution"].double(), saved_runs[-2]["attribution"].double()
        normalized_change = float((final_attr - previous_attr).abs().sum()) / max(last["attribution_l1"], policy["normalized_l1_denominator_floor"])
        output_exact = all(torch.equal(saved_runs[0][key], current[key]) for current in saved_runs[1:]
                           for key in ("original_logits", "differentiable_logits", "baseline_logits"))
        complete = last["completeness_pass"] and previous["completeness_pass"]
        stable = normalized_change <= policy["final_pair_normalized_l1_maximum"]
        support = bool(complete and stable and output_exact)
        near_zero = abs(last["target_logit_delta"]) < policy["near_zero_score_delta_absolute_threshold"]
        relative_error = None if near_zero else abs(last["completeness_residual"]) / abs(last["target_logit_delta"])
        nonzero = last["attribution_l1"] > policy["normalized_l1_denominator_floor"]
        ranking = bool(support and not near_zero and nonzero and relative_error <= policy["ranking_relative_completeness_error_maximum"])
        return finish("declared_grid_checks_pass" if support else "declared_grid_checks_fail",
            numerically_supported_under_policy=support, ranking_eligible=ranking,
            ranking_status="near_zero_do_not_rank" if near_zero else "eligible_under_declared_numerical_policy" if ranking else "not_eligible_under_declared_numerical_policy",
            near_zero_score_delta=near_zero, near_zero_does_not_prove_absence_of_effect_or_cancellation=True,
            final_relative_completeness_error=relative_error, final_attribution_l1_nonzero=nonzero,
            run_metrics=reports, final_pair_steps=[32, 64], final_pair_normalized_l1_change=normalized_change,
            final_pair_stability_pass=stable, last_two_completeness_pass=bool(complete),
            all_endpoint_and_baseline_logits_exact=output_exact, shared_identity=identities[0])
    except BaseException as error:
        _write(directory / "failure.json", dict(error_type=type(error).__name__, message=str(error),
            completed_run_count=len(reports), retry_same_directory_allowed=False))
        raise


def verify_quality(directory):
    """Verify the assessment bundle itself; do not rerun IG or reread sources."""
    directory = Path(directory)
    if (directory / "failure.json").exists():
        raise ValueError("Failed quality assessment cannot be verified")
    manifest = _read(directory / "manifest.json")
    expected = {"plan.json", "policy.json", "execution_claim.json", "report.json"}
    if len(manifest["files"]) != len(expected) or {x["path"] for x in manifest["files"]} != expected:
        raise ValueError("Incomplete quality assessment manifest")
    for item in manifest["files"]:
        path = directory / item["path"]
        if path.is_symlink() or path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
            raise ValueError("Quality assessment bytes changed")
    report, claim, plan = (_read(directory / name) for name in ("report.json", "execution_claim.json", "plan.json"))
    if (sha(directory / "policy.json") != POLICY_SHA256 or report["policy_sha256"] != POLICY_SHA256
            or claim["policy_sha256"] != POLICY_SHA256 or report["plan_sha256"] != sha(directory / "plan.json")
            or claim["plan_sha256"] != report["plan_sha256"]):
        raise ValueError("Quality assessment policy/plan identity differs")
    class_metadata = _class_metadata(report.get("class_contract"), plan["branch"])
    for record in (report, claim):
        if (record.get("schema_version", 1) != class_metadata["schema_version"]
                or record.get("classes", CLASSES) != class_metadata["classes"]
                or record.get("class_contract") != class_metadata.get("class_contract")):
            raise ValueError("Quality assessment class/schema identity differs")
        if class_metadata["schema_version"] == 2:
            if any(record.get(key) != value for key, value in class_metadata.items()):
                raise ValueError("Quality assessment standalone IEMOCAP contract differs")
            _contract_context(record, class_metadata["class_contract"])
    if (plan.get("schema_version") != 1 or plan.get("target_class") not in class_metadata["classes"]
            or plan.get("partition") not in {"train", "val"}):
        raise ValueError("Saved quality assessment fixed target/scope differs")
    runs, snapshots = plan.get("runs"), report.get("source_snapshots")
    if (not isinstance(runs, list) or not 1 <= len(runs) <= 3
            or any(not isinstance(run, dict) or set(run) != {"steps", "directory", "manifest_sha256"}
                   or type(run["steps"]) is not int or not isinstance(run["directory"], str)
                   or not run["directory"] or not _hex(run["manifest_sha256"]) for run in runs)
            or claim.get("source_runs") != runs
            or not isinstance(snapshots, list) or len(snapshots) > len(runs)):
        raise ValueError("Saved quality claim/source-run registration differs")
    for run, snapshot in zip(runs, snapshots):
        files = snapshot.get("files") if isinstance(snapshot, dict) else None
        if (not isinstance(files, dict) or not files
                or snapshot.get("steps") != run["steps"]
                or files.get("manifest.json") != run["manifest_sha256"]
                or any(not isinstance(name, str) or Path(name).name != name or not _hex(digest)
                       for name, digest in files.items())):
            raise ValueError("Saved quality source snapshots differ from declared run order/identity")
    numeric_status = report.get("status") in {"declared_grid_checks_pass", "declared_grid_checks_fail"}
    if not numeric_status and (report.get("numerically_supported_under_policy") is not False
                               or report.get("ranking_eligible") is not False):
        raise ValueError("Ineligible quality evidence cannot retain numerical or ranking eligibility")
    shared = report.get("shared_identity")
    if numeric_status or shared is not None:
        context = shared.get("context") if isinstance(shared, dict) else None
        policy = _read(directory / "policy.json")
        if (not isinstance(shared, dict) or not isinstance(context, dict)
                or shared.get("classes") != class_metadata["classes"]
                or shared.get("class_contract") != class_metadata.get("class_contract")
                or shared.get("source_schema_version", 1) != class_metadata["schema_version"]
                or shared.get("target_class") != plan["target_class"]
                or shared.get("branch") != plan["branch"]
                or shared.get("precision") != policy["precision"] or shared.get("score") != policy["score"]
                or context.get("partition") != plan["partition"] or context.get("sample_ids") != [plan["sample_id"]]
                or len(snapshots) != len(runs) or [run["steps"] for run in runs] != policy["required_steps"]):
            raise ValueError("Saved quality shared function/target/class/context differs from its assessment plan")
        _contract_context(context, class_metadata.get("class_contract"))
    return report
