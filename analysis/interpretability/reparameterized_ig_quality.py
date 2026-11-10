"""Read-only, content-addressed quality checks for the power-eight IG grid.

This independent policy consumes every saved 32/64/128 run. It never invokes a
model. A numerical pass is neither a gradient certificate nor faithfulness,
trained-parent authentication, a feature ranking, or admission to the pilot.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from .trace_recorder import IEMOCAP_AUDIO_ONLY_CONTRACT, _class_definition, _contract_context, canonical, sha

POLICY_SHA256 = "65e80ee4ee16a7ffc362d68ef098c756331cb12baa0da9bd101f6f87291c2091"
STEPS = [32, 64, 128]
WORK_PACKAGE = "REPARAMETERIZED-IG-QUALITY-001"
MAX_SOURCE_BYTES = 256 * 1024 * 1024
VERIFY_SCOPE = "sealed_copied_raw_evidence_and_internal_math_not_current_model_or_parent_authentication"
MODEL_HASHES = ("model_state_sha256", "model_buffers_sha256", "model_computation_sha256", "model_implementation_sha256")
SOURCE_HASHES = ("source_sha256", "input_attribution_source_sha256", "trace_recorder_source_sha256",
                 "window_controls_source_sha256", "diagnostic_source_sha256")


def _read(path):
    return json.loads(Path(path).read_text("utf-8"))


def _write(path, value):
    with Path(path).open("xb") as stream:
        stream.write(canonical(value) + b"\n")


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _array(value):
    if isinstance(value, np.ndarray):
        return value
    return value.detach().cpu().numpy()


def _signature(value):
    value = _array(value)
    return dict(dtype=str(value.dtype), shape=list(value.shape),
                sha256=hashlib.sha256(value.tobytes(order="C")).hexdigest())


def _plan(plan):
    # This check precedes policy/source/NPZ reads, including during verification.
    if plan.get("partition") not in {"train", "val"}:
        raise ValueError("Quality reader refuses test before source/tensor reads")
    keys = {"schema_version", "plan_id", "partition", "branch", "sample_id", "target_class", "runs"}
    _, classes = _class_definition(IEMOCAP_AUDIO_ONLY_CONTRACT, plan.get("branch"))
    if (set(plan) != keys or plan["schema_version"] != 1 or not isinstance(plan["plan_id"], str)
            or not plan["plan_id"] or not isinstance(plan["sample_id"], str) or not plan["sample_id"]
            or plan["target_class"] not in classes or not isinstance(plan["runs"], list)
            or [r.get("steps") for r in plan["runs"] if isinstance(r, dict)] != STEPS):
        raise ValueError("Explicit A000 audio fixed-target 32/64/128 quality plan required")
    for run in plan["runs"]:
        if (set(run) != {"steps", "directory", "manifest_sha256"} or type(run["steps"]) is not int
                or not isinstance(run["directory"], str) or not run["directory"] or not _hex(run["manifest_sha256"])):
            raise ValueError("Every raw run requires a frozen directory and manifest SHA256")


def _policy(path):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != POLICY_SHA256:
        raise ValueError("Only the separately locked reparameterized IG quality policy is accepted")
    return json.loads(data), data


def _mapping(plan, source_directories=None):
    if source_directories is not None and (
            not isinstance(source_directories, dict) or set(source_directories) != set(STEPS)
            or any(type(k) is not int for k in source_directories)):
        raise ValueError("Explicit source mapping must contain integer keys 32,64,128")
    paths = [Path(r["directory"] if source_directories is None else source_directories[r["steps"]]).resolve()
             for r in plan["runs"]]
    if len({str(p).casefold() for p in paths}) != 3:
        raise ValueError("Three distinct content-addressed raw sources required")
    return paths


def _snapshot(directory, check, byte_limit):
    check()
    if directory.is_symlink() or not directory.is_dir() or (directory / "failure.json").exists():
        raise ValueError("Failed or linked raw evidence refused")
    manifest_path = directory / "manifest.json"
    manifest = _read(manifest_path)
    files = manifest.get("files_sha256")
    actual = list(directory.iterdir())
    if (manifest.get("schema_version") != 1 or not isinstance(files, dict) or not 1 <= len(files) <= 2048
            or any(not p.is_file() or p.is_symlink() for p in actual)
            or set(files) != {p.name for p in actual} - {"manifest.json"}
            or any(not isinstance(k, str) or Path(k).name != k or not _hex(v) for k, v in files.items())):
        raise ValueError("Raw exact flat file inventory differs")
    result = {}
    total = 0
    for name in ["manifest.json", *sorted(files)]:
        check()
        p = directory / name
        size = p.stat().st_size
        total += size
        if total > byte_limit:
            raise ValueError("Raw evidence exceeds assessment byte budget")
        digest = sha(p)
        if name != "manifest.json" and digest != files[name]:
            raise ValueError("Raw source bytes differ from its manifest")
        result[name] = dict(bytes=size, sha256=digest)
    return result


def _preflight(directory, plan):
    """Reject source test/class/context mismatches before opening array bytes."""
    claim, raw_plan, report = (_read(directory / name) for name in ("execution_claim.json", "plan.json", "report.json"))
    context = claim.get("context", {})
    if (context.get("partition") not in {"train", "val"} or raw_plan.get("partition") not in {"train", "val"}
            or report.get("context",{}).get("partition") not in {"train","val"}):
        raise ValueError("Source quality reader refuses test before source/tensor reads")
    _class_definition(claim.get("class_contract"), claim.get("branch"))
    if claim.get("class_contract") != IEMOCAP_AUDIO_ONLY_CONTRACT:
        raise ValueError("Explicit A000 four-class source required")
    _contract_context(context, IEMOCAP_AUDIO_ONLY_CONTRACT)
    for record in (claim,report):
        if (record.get("schema_version")!=2 or record.get("classes")!=IEMOCAP_AUDIO_ONLY_CONTRACT["classes"]
                or record.get("context")!=context or record.get("branch")!="audio"
                or record.get("fixed_target_class")!=plan["target_class"]
                or record.get("fixed_target_index")!=IEMOCAP_AUDIO_ONLY_CONTRACT["classes"].index(plan["target_class"])):
            raise ValueError("Raw JSON class/context/target differs before tensor read")
    if (context.get("partition") != plan["partition"] or context.get("sample_ids") != [plan["sample_id"]]
            or raw_plan.get("partition") != plan["partition"] or raw_plan.get("sample_id") != plan["sample_id"]
            or raw_plan.get("target_class") != plan["target_class"]):
        raise ValueError("Raw source scope differs from fixed assessment identity")


def _verify_raw(directory):
    # A reader only: importing this function never constructs or executes a model.
    from .reparameterized_ig import verify_reparameterized_ig
    return verify_reparameterized_ig(directory)


def _reintegrate(inputs, gradients, nodes, steps):
    """Independent NumPy FP64 integral, before any signed aggregation."""
    x, mask = _array(inputs["audio"]), _array(inputs["audio_mask"])
    baseline, delta = _array(inputs["baseline"]), _array(inputs["delta"])
    labels = _array(inputs["labels"])
    if (x.dtype != np.float32 or x.ndim != 2 or x.shape[0] != 1 or mask.dtype != np.bool_
            or mask.shape != x.shape or not mask.any() or not np.isfinite(x).all()
            or labels.dtype != np.int64 or labels.shape != (1,) or not 0 <= int(labels[0]) < 4
            or baseline.dtype != np.float32 or delta.dtype != np.float32
            or baseline.shape != x.shape or delta.shape != x.shape
            or not np.array_equal(baseline, np.where(mask, np.float32(0), x))
            or not np.array_equal(delta, np.where(mask, x, np.float32(0)))):
        raise ValueError("Saved FP32 input/baseline/delta/mask/label contract differs")
    if len(gradients) != steps + 1 or set(gradients)!=set(range(steps+1)) or len(nodes) != steps + 1:
        raise ValueError("All endpoint and interior gradients must be retained")
    integral = np.zeros(x.shape, dtype=np.float64)
    for index, node in enumerate(nodes):
        t = index / steps
        alpha, jacobian = t ** 8, 8 * t ** 7
        weight = (.5 if index in (0, steps) else 1.) / steps
        if (node["index"] != index or node["t"] != t or node["alpha"] != alpha
                or node["jacobian"] != jacobian or node["trapezoid_weight"] != weight):
            raise ValueError("Saved power8 uniform-t nodes/Jacobian/weights differ")
        g = _array(gradients[index])
        # Validate g(0) even though its Jacobian is zero. No NaN*0 repair.
        if g.dtype != np.float32 or g.shape != x.shape or not np.isfinite(g).all():
            raise ValueError("Finite unmodified raw FP32 gradients required at every node")
        integral += g.astype(np.float64) * np.float64(jacobian) * np.float64(weight)
    attribution = delta.astype(np.float64) * integral
    if not np.isfinite(attribution).all() or np.count_nonzero(attribution[~mask]):
        raise ValueError("Finite signed FP64 raw-component attribution with zero padding required")
    return attribution


def _identity(claim, report, plan, inputs):
    contract = IEMOCAP_AUDIO_ONLY_CONTRACT
    context = dict(claim["context"])
    context.pop("trace_id", None)
    _contract_context(context, contract)
    for record in (claim, report):
        if record.get("schema_version") != 2 or record.get("classes") != contract["classes"]:
            raise ValueError("Every raw claim/report must retain the A000 standalone four-class contract")
        _contract_context(record["context"], contract)
    if claim.get("class_contract") != contract or report["context"] != claim["context"]:
        raise ValueError("Raw claim/report standalone class/source context differs")
    if (context.get("partition") != plan["partition"] or context.get("sample_ids") != [plan["sample_id"]]
            or claim["branch"] != "audio" or claim["precision"] != "fp32"
            or claim["fixed_target_class"] != plan["target_class"]
            or claim["fixed_target_index"] != contract["classes"].index(plan["target_class"])):
        raise ValueError("Saved source context/fixed target/precision differs from assessment plan")
    for key in (*MODEL_HASHES, *SOURCE_HASHES):
        if not _hex(claim.get(key)):
            raise ValueError("Complete model/function/buffer/source fingerprints required")
    if (claim.get("model_fingerprint_schema") != "sorted_state_dict_name_dtype_shape_rawbytes_v1"
            or claim.get("model_computation_schema") != "named_modules_public_plain_attributes_config_callables_v1"):
        raise ValueError("Explicit tensor and function fingerprint schemas required")
    actual_inputs = {k: _signature(v)["sha256"] for k, v in inputs.items() if k not in {"baseline", "delta"}}
    if (claim.get("input_tensor_sha256") != actual_inputs
            or claim.get("baseline_tensor_sha256") != _signature(inputs["baseline"])["sha256"]
            or claim.get("delta_tensor_sha256") != _signature(inputs["delta"])["sha256"]):
        raise ValueError("Saved input/baseline/delta bytes differ from original execution claim")
    names = (*MODEL_HASHES, *SOURCE_HASHES, "model_fingerprint_schema", "model_computation_schema",
             "model_identity", "actual_trained_parent_bound", "model_variant", "original_backbone_frozen",
             "device", "precision", "model_type", "model_sample_rate", "original_training_flags", "parameter_requires_grad",
             "forward_equivalence_policy_id", "forward_equivalence_policy_sha256")
    return dict(context=context, claim={k: claim[k] for k in names},
                inputs={k: _signature(v) for k, v in sorted(inputs.items())},
                classes=contract["classes"], class_contract=contract, branch="audio",
                target_class=plan["target_class"], target_index=claim["fixed_target_index"],
                method="reparameterized_integrated_gradients", parameterization="alpha_equals_t_power",
                power=8, quadrature="trapezoid_in_t", model_gradient_precision="fp32", accumulation_precision="fp64")


def _evaluate(plan, policy, paths, check):
    metrics, identities, saved = [], [], []
    for registered, source in zip(plan["runs"], paths):
        check()
        verified = _verify_raw(source)
        claim, report, run_plan = (_read(source / n) for n in ("execution_claim.json", "report.json", "plan.json"))
        for k, v in dict(steps=registered["steps"], method=policy["method"], parameterization=policy["parameterization"],
                         power=8, quadrature=policy["quadrature"], model_gradient_precision="fp32",
                         accumulation_precision="fp64", target_class=plan["target_class"], branch="audio",
                         partition=plan["partition"], sample_id=plan["sample_id"], score="target_logit",
                         baseline_domain="zero_in_normalized_model_input").items():
            if run_plan.get(k) != v:
                raise ValueError("Saved raw method/grid/target/precision scope differs")
        tensors = verified["tensors"]
        inputs = tensors["inputs.npz"]
        identities.append(_identity(claim, report, plan, inputs))
        if identities[-1] != identities[0]:
            return dict(status="ineligible_identity_mismatch", reason="All parent/function/input/baseline/source/device/method identities must match",
                        numerically_supported_under_policy=False, ranking_eligible=False, run_metrics=metrics)
        if tensors.get("attribution.npz") is None or not all(n["forward_equivalence_gate"]["accepted"] for n in report["nodes"]):
            return dict(status="ineligible_forward_gate", reason="At least one saved raw forward gate was inconclusive",
                        numerically_supported_under_policy=False, ranking_eligible=False, run_metrics=metrics)
        attribution = _reintegrate(inputs, tensors["gradients"], report["nodes"], registered["steps"])
        recorded = _array(tensors["attribution.npz"]["attribution"])
        if recorded.dtype != np.float64 or not np.array_equal(recorded, attribution):
            raise ValueError("Saved FP64 raw-component attribution differs from independent integral")
        nodes = report["nodes"]
        target = identities[-1]["target_index"]
        baseline = float(nodes[0]["differentiable_logits"][target])
        endpoint = float(nodes[-1]["differentiable_logits"][target])
        original_delta = float(nodes[-1]["original_logits"][target]) - float(nodes[0]["original_logits"][target])
        delta = endpoint - baseline
        signed = float(np.sum(attribution, dtype=np.float64))
        residual = signed - delta
        limit = policy["completeness"]["absolute_tolerance"] + policy["completeness"]["relative_tolerance"] * abs(delta)
        metrics.append(dict(steps=registered["steps"], acceptance_role="diagnostic_only" if registered["steps"] == 32 else "required_completeness",
            signed_attribution_sum=signed, target_logit_delta=delta, original_eval_target_logit_delta=original_delta,
            completeness_residual=residual, original_eval_completeness_residual=signed-original_delta,
            completeness_absolute_error=abs(residual), completeness_limit=limit, completeness_pass=abs(residual) <= limit,
            attribution_l1=float(np.sum(np.abs(attribution), dtype=np.float64)),
            saved_reported_residual_not_used=report.get("completeness_residual")))
        saved.append(dict(attribution=attribution, endpoints=[nodes[i][k] for i in (0, -1)
                         for k in ("original_logits", "differentiable_logits")]))
    final, previous = metrics[-1], metrics[-2]
    change = float(np.sum(np.abs(saved[-1]["attribution"] - saved[-2]["attribution"]), dtype=np.float64))
    change /= max(final["attribution_l1"], policy["stability"]["denominator_floor"])
    output_exact = all(s["endpoints"] == saved[0]["endpoints"] for s in saved[1:])
    complete = all(m["completeness_pass"] for m in metrics[-2:])
    stable = change <= policy["stability"]["raw_component_L1_relative_tolerance"]
    support = bool(complete and stable and output_exact)
    near_zero = abs(final["target_logit_delta"]) < policy["ranking"]["minimum_absolute_score_delta"]
    relative = None if near_zero else abs(final["completeness_residual"]) / abs(final["target_logit_delta"])
    nonzero = final["attribution_l1"] > policy["ranking"]["minimum_attribution_L1"]
    ranking = bool(support and not near_zero and nonzero and relative <= policy["ranking"]["maximum_relative_completeness_residual"])
    return dict(status="declared_grid_checks_pass" if support else "declared_grid_checks_fail",
        numerically_supported_under_policy=support, ranking_eligible=ranking,
        ranking_status="near_zero_do_not_rank" if near_zero else "eligible_under_declared_numerical_policy" if ranking else "not_eligible_under_declared_numerical_policy",
        near_zero_score_delta=near_zero, final_relative_completeness_error=relative, final_attribution_l1_nonzero=nonzero,
        run_metrics=metrics, final_pair_steps=[64, 128], final_pair_normalized_l1_change=change,
        final_pair_stability_pass=stable, last_two_completeness_pass=complete,
        all_endpoint_and_baseline_logits_exact=output_exact, shared_identity=identities[0])


def _metadata(plan):
    return dict(schema_version=2, work_package=WORK_PACKAGE, classes=list(IEMOCAP_AUDIO_ONLY_CONTRACT["classes"]),
        class_contract=IEMOCAP_AUDIO_ONLY_CONTRACT, dataset="iemocap", protocol_id=IEMOCAP_AUDIO_ONLY_CONTRACT["protocol_id"],
        branch="audio", input_modalities=["audio"], eligible_as_paired_AV_parent=False,
        sample_id=plan["sample_id"], partition=plan["partition"], fixed_target_class=plan["target_class"],
        fixed_target_index=IEMOCAP_AUDIO_ONLY_CONTRACT["classes"].index(plan["target_class"]))


def _report(plan, snapshot, numeric):
    return dict(**_metadata(plan), **numeric, source_snapshots=snapshot,
        method="reparameterized_integrated_gradients", parameterization="alpha_equals_t_power", power=8,
        quadrature="trapezoid_in_t", model_gradient_precision="fp32", accumulation_precision="fp64",
        policy_sha256=POLICY_SHA256, plan_sha256=hashlib.sha256(canonical(plan)+b"\n").hexdigest(),
        verification_scope=VERIFY_SCOPE, model_execution_performed=False, original_runs_modified=False,
        model_parent_authenticity_proven=False, numerical_support_is_explanation_faithfulness=False,
        forward_gate_is_gradient_certificate=False, finite_grid_does_not_guarantee_convergence=True,
        historical_development_exposure_preserved=True, old_policy_modified=False, pilot_method_admission=False,
        old_pilot_compatible=False, execution_admitted=False, ranking_scope="candidate_numerical_ranking_only",
        feature_ranking_performed=False, explanation_faithfulness_verified=False,
        near_zero_does_not_prove_absence_of_effect_or_cancellation=True)


def assess_reparameterized_ig_quality(plan, policy_path, directory, *, source_directories=None,
                                     max_seconds=120, max_source_bytes=MAX_SOURCE_BYTES):
    """Copy and assess three explicitly pinned sealed raw runs, without forwards.

    source_directories, when supplied, maps integer steps to relocated sources;
    each original manifest SHA remains mandatory. The complete raw evidence is
    retained internally, so default later verification never follows old paths.
    """
    _plan(plan)
    directory = Path(directory).resolve()
    if directory.exists():
        raise FileExistsError("One immutable directory per quality assessment")
    if (type(max_source_bytes) is not int or not 1 <= max_source_bytes <= MAX_SOURCE_BYTES
            or type(max_seconds) not in (int, float) or not math.isfinite(max_seconds) or not 0 < max_seconds <= 120):
        raise ValueError("Finite assessment time/byte budgets required")
    paths = _mapping(plan, source_directories)
    if any(directory.is_relative_to(p) or p.is_relative_to(directory) for p in paths):
        raise ValueError("Assessment and original raw evidence cannot contain each other")
    policy, policy_bytes = _policy(policy_path)
    started = time.monotonic()
    def check():
        if time.monotonic() - started >= max_seconds:
            raise TimeoutError("Cooperative read-only assessment deadline exceeded")
    directory.mkdir(parents=True, exist_ok=False)
    _write(directory / "plan.json", plan)
    with (directory / "policy.json").open("xb") as stream:
        stream.write(policy_bytes)
    source_bytes = Path(__file__).read_bytes()
    with (directory / "assessor_source.py").open("xb") as stream:
        stream.write(source_bytes)
    _write(directory / "execution_claim.json", dict(**_metadata(plan),
        created_at=datetime.now(timezone.utc).isoformat(), source_sha256=hashlib.sha256(source_bytes).hexdigest(),
        plan_sha256=sha(directory / "plan.json"), policy_sha256=POLICY_SHA256,
        source_runs=plan["runs"], max_seconds=max_seconds, max_source_bytes=max_source_bytes,
        model_execution_performed=False, claim_scope="before_this_reader_not_before_original_raw_runs"))
    snapshots, copied, total = [], [], 0
    try:
        for source in paths:
            _preflight(source,plan)
        for run, source in zip(plan["runs"], paths):
            before = _snapshot(source, check, max_source_bytes-total)
            if before["manifest.json"]["sha256"] != run["manifest_sha256"]:
                raise ValueError("Raw manifest differs from predeclared content address")
            destination = directory / "source_evidence" / f"steps_{run['steps']}"
            destination.mkdir(parents=True, exist_ok=False)
            for name, item in before.items():
                check()
                with (source/name).open("rb") as src, (destination/name).open("xb") as dst:
                    for chunk in iter(lambda: src.read(1024*1024), b""):
                        check(); dst.write(chunk)
                total += item["bytes"]
            if _snapshot(source, check, max_source_bytes) != before or _snapshot(destination, check, max_source_bytes) != before:
                raise ValueError("Raw source changed while preserving snapshot")
            snapshots.append(dict(steps=run["steps"], files=before))
            copied.append(destination)
        numeric = _evaluate(plan, policy, copied, check)
        report = _report(plan, snapshots, numeric)
        report["elapsed_seconds"] = time.monotonic()-started
        _write(directory / "report.json", report)
        manifest = {p.relative_to(directory).as_posix():dict(bytes=p.stat().st_size, sha256=sha(p))
                    for p in sorted(directory.rglob("*")) if p.is_file()}
        _write(directory / "manifest.json", dict(schema_version=1, files=manifest))
        check()
        result=verify_reparameterized_ig_quality(directory)
        check()
        return result
    except BaseException as error:
        _write(directory / "failure.json", dict(error_type=type(error).__name__, message=str(error), retry_same_directory_allowed=False))
        raise


def verify_reparameterized_ig_quality(directory, *, source_directories=None):
    """Recompute from preserved raw evidence; optional external mapping adds SHA checks.

    Default scope authenticates internal byte links and mathematics only. It
    neither resolves original parent paths nor reloads a checkpoint/model.
    """
    directory = Path(directory).resolve()
    if (directory / "failure.json").exists():
        raise ValueError("Failed assessment cannot be consumed")
    plan = _read(directory / "plan.json")
    _plan(plan)
    claim, report = _read(directory / "execution_claim.json"), _read(directory / "report.json")
    metadata = _metadata(plan)
    if any(record.get(k)!=v for record in (claim,report) for k,v in metadata.items()):
        raise ValueError("Quality JSON scope/class/context differs before source/tensor reads")
    copies = [directory/"source_evidence"/f"steps_{n}" for n in STEPS]
    external=[] if source_directories is None else _mapping(plan,source_directories)
    # Preflight every run before hashing/decoding any saved NPZ/gradient bytes.
    for source in [*copies,*external]:
        _preflight(source,plan)
    policy, _ = _policy(directory / "policy.json")
    manifest = _read(directory / "manifest.json")
    initial_manifest_sha=sha(directory/"manifest.json")
    files = manifest.get("files")
    actual = {p.relative_to(directory).as_posix():p for p in directory.rglob("*") if p.is_file()}
    if (manifest.get("schema_version") != 1 or not isinstance(files, dict)
            or set(files) != set(actual)-{"manifest.json"}
            or len(files)>6150 or sum(p.stat().st_size for p in actual.values())>MAX_SOURCE_BYTES+2*1024*1024
            or any(p.is_symlink() for p in directory.rglob("*"))):
        raise ValueError("Assessment exact inventory differs")
    for name, item in files.items():
        p = directory / name
        if (p.resolve().is_relative_to(directory) is False or p.stat().st_size != item["bytes"] or sha(p) != item["sha256"]):
            raise ValueError("Assessment saved bytes differ")
    if (any(claim.get(k)!=v for k,v in metadata.items()) or claim.get("source_runs") != plan["runs"]
            or claim.get("policy_sha256") != POLICY_SHA256 or claim.get("plan_sha256") != sha(directory/"plan.json")
            or claim.get("source_sha256") != sha(directory/"assessor_source.py")
            or claim.get("model_execution_performed") is not False):
        raise ValueError("Assessment claim/source/policy/plan identity differs")
    snapshots=[]
    for run,p in zip(plan["runs"],copies):
        _preflight(p,plan)
        snapshot=_snapshot(p,lambda:None,MAX_SOURCE_BYTES)
        if snapshot["manifest.json"]["sha256"] != run["manifest_sha256"]:
            raise ValueError("Preserved raw evidence differs from original content address")
        snapshots.append(dict(steps=run["steps"], files=snapshot))
    if source_directories is not None:
        for expected,p in zip(snapshots,external):
            _preflight(p,plan)
            if _snapshot(p,lambda:None,MAX_SOURCE_BYTES)!=expected["files"]:
                raise ValueError("Explicit relocated source differs from preserved raw evidence")
    numeric=_evaluate(plan,policy,copies,lambda:None)
    expected=_report(plan,snapshots,numeric)
    if (not isinstance(report.get("elapsed_seconds"),(int,float)) or not math.isfinite(report["elapsed_seconds"])
            or report["elapsed_seconds"]<0 or {k:v for k,v in report.items() if k!="elapsed_seconds"}!=expected):
        raise ValueError("Quality report differs from independently recomputed saved evidence")
    # Close the read interval after raw decoding, mathematics and external reads.
    current={p.relative_to(directory).as_posix():p for p in directory.rglob("*") if p.is_file()}
    if (sha(directory/"manifest.json")!=initial_manifest_sha or set(current)!=set(actual)
            or any(p.is_symlink() for p in directory.rglob("*"))
            or any(current[k].stat().st_size!=v["bytes"] or sha(current[k])!=v["sha256"] for k,v in files.items())):
        raise ValueError("Assessment bytes changed during readback")
    for expected,p in zip(snapshots,external):
        if _snapshot(p,lambda:None,MAX_SOURCE_BYTES)!=expected["files"]:
            raise ValueError("Explicit raw source changed during readback")
    return dict(report=report, claim=claim, plan=plan, policy=policy, directory=str(directory),
                manifest_sha256=sha(directory/"manifest.json"), verification_scope=VERIFY_SCOPE,
                external_source_content_addresses_verified=source_directories is not None)
