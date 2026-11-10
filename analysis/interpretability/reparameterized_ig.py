"""Predeclared alpha=t**8 trapezoidal IG candidate; CPU FP32/FP64.

Execution and sealed numerical consistency are distinct from an independently
accepted quality grid, faithfulness, ranking and trained-parent provenance.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from . import ig_path_diagnostic as diagnostic
from . import input_attribution as ia
from .trace_recorder import _class_definition, _contract_context, _context, canonical, sha
from .window_controls import _write


MAX_INPUT_BYTES = 64 * 1024 * 1024
MAX_OUTPUT_BYTES = 128 * 1024 * 1024
MAX_MODEL_CALLS = 512
METHOD = "reparameterized_integrated_gradients"
PARAMETERIZATION = "alpha_equals_t_power"
WORK_PACKAGE = "IEMOCAP-REPARAMETERIZED-IG-001"


def _plan(plan, branch, context, classes):
    keys = {"schema_version", "plan_id", "partition", "branch", "sample_id", "target_class", "score",
            "baseline_domain", "method", "parameterization", "power", "steps", "quadrature",
            "model_gradient_precision", "accumulation_precision", "aggregation"}
    fixed = dict(schema_version=1, score="target_logit", baseline_domain="zero_in_normalized_model_input",
        method=METHOD, parameterization=PARAMETERIZATION, power=8, quadrature="trapezoid_in_t",
        model_gradient_precision="fp32", accumulation_precision="fp64", aggregation="signed_sum_over_non_time_input_axes")
    if (set(plan) != keys or any(plan[k] != v for k, v in fixed.items())
            or not isinstance(plan["plan_id"], str) or not plan["plan_id"]
            or type(plan["steps"]) is not int or plan["steps"] not in {32, 64, 128}
            or plan["partition"] not in {"train", "val"} or plan["partition"] != context["partition"]
            or plan["branch"] != branch or plan["sample_id"] != context["sample_ids"][0]
            or plan["target_class"] not in classes):
        raise ValueError("Fixed train/val power8 FP32/FP64 trapezoidal candidate plan required")


def _identity(model, check):
    identity = diagnostic._source_identity(model, check)
    identity["diagnostic_source_sha256"] = identity.pop("source_sha256")
    identity["source_sha256"] = sha(__file__)
    return identity


def _node_coordinates(index, steps):
    t = index / steps
    return dict(index=index, t=t, alpha=t ** 8, jacobian=8 * t ** 7,
                trapezoid_weight=(.5 if index in {0, steps} else 1.) / steps)


def _sum64(value, axis=None):
    """Use NumPy's fixed FP64 reduction, independent of torch thread count.

    This specifies reporting/aggregation order, not extra arithmetic precision
    in model evaluations or raw gradients. Promoted operand products are made
    before this helper is called.
    """
    array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    return np.sum(array, axis=axis, dtype=np.float64)


def _integrate(gradients, delta, steps):
    # Operands are promoted before every multiplication and accumulation.
    weighted = torch.zeros_like(delta, dtype=torch.float64)
    for index in range(steps + 1):
        coordinate = _node_coordinates(index, steps)
        weighted = weighted + gradients[index].double() * coordinate["jacobian"] * coordinate["trapezoid_weight"]
    result = delta.double() * weighted
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite FP64 quadrature attribution")
    temporal = (torch.from_numpy(_sum64(result, axis=tuple(range(2, result.ndim))).copy())
                if result.ndim > 2 else result.clone())
    return dict(attribution=result, temporal_signed_sum=temporal)


def _status(nodes):
    return "complete" if all(n["forward_equivalence_gate"]["accepted"] for n in nodes) else "inconclusive_forward_gate"


def run_reparameterized_ig(model, batch, branch, context, plan, directory, *, class_contract=None,
                           forward_equivalence_policy=None, max_seconds=120):
    """Run exactly 2*(N+1) fixed forwards; no adaptive nodes or quality decision.

    The optional explicit 002 policy has the original fixed FP32 tolerance.
    Rejected nodes retain outputs, omit their gradient, and prevent integration
    of the entire run. Raw gradients include padding; delta makes padding
    attribution zero. Global torch CPU/Python/NumPy-legacy RNGs are restored.
    This cooperative 120-second deadline cannot interrupt a native operator.
    """
    started = time.monotonic()
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError("Reparameterized IG directory cannot be reused")
    if context.get("partition") not in {"train", "val"} or plan.get("partition") not in {"train", "val"}:
        raise ValueError("Reparameterized IG refuses test before reading inputs")
    if not diagnostic._finite_number(max_seconds) or not 0 < max_seconds <= 120:
        raise ValueError("Finite CPU cooperative deadline at most 120 seconds required")
    schema, classes = _class_definition(class_contract, branch)
    _contract_context(context, class_contract)
    _plan(plan, branch, context, classes)
    validation = {k: plan[k] for k in ("schema_version", "plan_id", "partition", "branch", "sample_id",
                                       "target_class", "score", "baseline_domain", "aggregation")}
    validation.update(method="gradient_x_input", steps=1)
    name, mask_name = ia._validate(model, batch, branch, context, validation, class_contract=class_contract)
    model_tensors = list(model.parameters()) + list(model.buffers())
    if (not list(model.parameters()) or any(t.device.type != "cpu" for t in model_tensors)
            or any(t.is_complex() or (t.is_floating_point() and t.dtype != torch.float32) for t in model_tensors)
            or any(v.device.type != "cpu" for v in batch.values() if isinstance(v, torch.Tensor))):
        raise ValueError("Parameterized FP32 CPU model and CPU inputs required")
    steps = plan["steps"]
    calls = 2 * (steps + 1)
    source_inputs = {k: v for k, v in batch.items() if isinstance(v, torch.Tensor)}
    input_bytes = sum(v.numel() * v.element_size() for v in source_inputs.values())
    estimate = input_bytes + (steps + 3) * batch[name].numel() * 4 + batch[name].numel() * 16 + 2 * 1024 * 1024
    if input_bytes > MAX_INPUT_BYTES or estimate > MAX_OUTPUT_BYTES or calls > MAX_MODEL_CALLS:
        raise ValueError("Pre-estimated input/output/modelcall budget exceeded")
    policy, policy_bytes, policy_sha = None, None, None
    if forward_equivalence_policy is not None:
        policy_bytes = Path(forward_equivalence_policy).read_bytes()
        policy = json.loads(policy_bytes)
        if policy != ia.FORWARD_EQUIVALENCE_POLICY:
            raise ValueError("Only the explicitly declared 002 forward-equivalence policy is supported")
        policy_sha = hashlib.sha256(policy_bytes).hexdigest()
    frozen_present, frozen = hasattr(model, "backbone_frozen"), getattr(model, "backbone_frozen", None)
    if frozen_present and type(frozen) is not bool:
        raise ValueError("Boolean backbone_frozen required")

    def check():
        if time.monotonic() - started >= max_seconds:
            raise TimeoutError("Original cooperative reparameterized-IG deadline exceeded")

    directory.mkdir(parents=True, exist_ok=False)
    snapshot, nodes, forwards, gradients = None, [], [], {}
    numpy_rng, python_rng = np.random.get_state(), random.getstate()
    try:
        identity = _identity(model, check)
        with torch.inference_mode(False):
            snapshot = diagnostic._snapshot_model(model)
            inputs = {k: v.detach().clone() if isinstance(v, torch.Tensor) else list(v) for k, v in batch.items()}
            x, mask = inputs[name], inputs[mask_name]
            valid = mask.view(*mask.shape, *([1] * (x.ndim - 2))).expand_as(x)
            baseline = x.masked_fill(valid, 0)
            delta = (x - baseline).masked_fill(~valid, 0)
        _write(directory / "plan.json", plan)
        ia._save_npz(directory / "inputs.npz", {**source_inputs, "baseline": baseline, "delta": delta})
        if policy_bytes is not None:
            (directory / "forward_equivalence_policy.json").write_bytes(policy_bytes)
        target = classes.index(plan["target_class"])
        claim = dict(schema_version=schema, work_package=WORK_PACKAGE, classes=classes, class_contract=class_contract,
            created_at=datetime.now(timezone.utc).isoformat(), context=context, branch=branch,
            fixed_target_class=plan["target_class"], fixed_target_index=target,
            model_identity="provided_model_unverified", actual_trained_parent_bound=False,
            device="cpu", precision="fp32", model_gradient_precision="fp32", accumulation_precision="fp64",
            method=METHOD, parameterization=PARAMETERIZATION, power=8, steps=steps, quadrature="trapezoid_in_t",
            model_type=type(model).__name__, model_variant=model.variant,
            model_sample_rate=getattr(model, "sample_rate", None) if branch == "audio" else None,
            model_fingerprint_schema=ia.MODEL_FINGERPRINT_SCHEMA, model_computation_schema=ia.MODEL_COMPUTATION_SCHEMA,
            original_backbone_frozen=frozen,
            original_training_flags=[dict(name=n, training=m.training) for n, m in model.named_modules()],
            parameter_requires_grad=[dict(name=n, requires_grad=p.requires_grad) for n, p in model.named_parameters()],
            plan_sha256=sha(directory / "plan.json"), inputs_sha256=sha(directory / "inputs.npz"),
            input_tensor_sha256={k: diagnostic._tensor_sha(v) for k, v in source_inputs.items()},
            baseline_tensor_sha256=diagnostic._tensor_sha(baseline), delta_tensor_sha256=diagnostic._tensor_sha(delta),
            forward_equivalence_policy_sha256=policy_sha,
            forward_equivalence_policy_id="EXACT-V1" if policy is None else policy["policy_id"],
            planned_forward_count=calls, max_model_calls=MAX_MODEL_CALLS, max_seconds=max_seconds,
            max_input_bytes=MAX_INPUT_BYTES, max_output_bytes=MAX_OUTPUT_BYTES, preestimated_output_bytes=estimate,
            deadline_kind="cooperative_checks_not_native_operator_interrupt",
            rng_restoration_scope=["torch_cpu_global", "numpy_legacy_global", "python_random_global"],
            forward_gate_is_gradient_certificate=False, attribution_ranking_used=False, **identity)
        _write(directory / "execution_claim.json", claim)

        def forward(alpha, kind, differentiable):
            check()
            if frozen_present:
                model.backbone_frozen = False if differentiable else frozen
            value = (baseline + delta * float(alpha)).detach().clone().requires_grad_(differentiable)
            current = {k: v.detach().clone() if isinstance(v, torch.Tensor) else list(v) for k, v in inputs.items()}
            current[name] = value
            index = len(forwards) + 1
            if index > MAX_MODEL_CALLS:
                raise ValueError("Modelcall bound exceeded")
            _write(directory / f"attempt_{index:03d}.json", dict(index=index, alpha=alpha, kind=kind))
            with torch.autocast("cpu", enabled=False), torch.set_grad_enabled(differentiable):
                logits = model(current)["logits"]
            if logits.dtype != torch.float32 or logits.shape != (1, len(classes)) or not torch.isfinite(logits).all():
                raise ValueError("Finite FP32 logits matching the explicit class contract required")
            record = dict(index=index, alpha=alpha, kind=kind, input_tensor_sha256=diagnostic._tensor_sha(value),
                logits=logits.detach()[0].tolist(), probabilities=logits.detach().softmax(-1)[0].tolist(),
                fixed_target_index=target, target_logit=float(logits[0, target].detach()))
            forwards.append(record)
            _write(directory / f"forward_{index:03d}.json", record)
            check()
            return value, logits, record

        for module, *_ in snapshot[0]:
            module.training = False
        with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
            for index in range(steps + 1):
                coordinate = _node_coordinates(index, steps)
                _, original, first = forward(coordinate["alpha"], "original_eval", False)
                value, differentiable, second = forward(coordinate["alpha"], "differentiable", True)
                gate, first_prob, second_prob = ia._forward_gate(original, differentiable, policy)
                filename, file_sha, tensor_sha, derivative = None, None, None, None
                if gate["accepted"]:
                    gradient, = torch.autograd.grad(differentiable[0, target], value, create_graph=False, retain_graph=False)
                    gradient = gradient.detach()
                    filename = f"gradient_{index:03d}.npy"
                    with (directory / filename).open("xb") as stream:
                        np.save(stream, gradient.numpy(), allow_pickle=False)
                    if gradient.dtype != torch.float32 or not torch.isfinite(gradient).all():
                        raise ValueError("Finite FP32 raw input gradient required")
                    gradients[index] = gradient
                    file_sha, tensor_sha = sha(directory / filename), diagnostic._tensor_sha(gradient)
                    derivative = float(_sum64(gradient.double() * delta.double()))
                    if not math.isfinite(derivative):
                        raise ValueError("Nonfinite float64 directional derivative")
                node = dict(coordinate, original_forward_index=first["index"], differentiable_forward_index=second["index"],
                    original_logits=first["logits"], differentiable_logits=second["logits"],
                    original_probabilities=first_prob[0].tolist(), differentiable_probabilities=second_prob[0].tolist(),
                    forward_equivalence_gate=gate, gradient_file=filename, gradient_file_sha256=file_sha,
                    gradient_tensor_sha256=tensor_sha, directional_derivative=derivative)
                nodes.append(node)
                _write(directory / f"node_{index:03d}.json", node)
                check()
        if not diagnostic._unchanged(snapshot):
            raise ValueError("Model parameters, buffers, requires_grad or existing gradients changed")
        diagnostic._restore(snapshot, model, frozen_present, frozen)
        if _identity(model, check) != identity:
            raise ValueError("Model/execution source fingerprint drift")
        attribution = None
        signed_sum, residual = None, None
        original_delta = float(nodes[-1]["original_logits"][target]) - float(nodes[0]["original_logits"][target])
        differentiable_delta = float(nodes[-1]["differentiable_logits"][target]) - float(nodes[0]["differentiable_logits"][target])
        if _status(nodes) == "complete":
            attribution = _integrate(gradients, delta, steps)
            ia._save_npz(directory / "attribution.npz", attribution)
            signed_sum = float(_sum64(attribution["attribution"]))
            residual = signed_sum - differentiable_delta
        report = dict(schema_version=schema, work_package=WORK_PACKAGE, status=_status(nodes),
            classes=classes, context=context, branch=branch, fixed_target_class=plan["target_class"], fixed_target_index=target,
            method=METHOD, parameterization=PARAMETERIZATION, power=8, steps=steps, quadrature="trapezoid_in_t",
            precision="fp32", device="cpu", model_gradient_precision="fp32", accumulation_precision="fp64",
            model_identity="provided_model_unverified", actual_trained_parent_bound=False,
            original_backbone_frozen=frozen, nodes=nodes, total_forward_count=len(forwards), computed_gradient_count=len(gradients),
            execution_claim_sha256=sha(directory / "execution_claim.json"), plan_sha256=claim["plan_sha256"],
            inputs_sha256=claim["inputs_sha256"], forward_equivalence_policy_sha256=policy_sha,
            original_score_delta=original_delta, differentiable_score_delta=differentiable_delta,
            attribution_signed_sum=signed_sum, completeness_residual=residual,
            integration_performed=attribution is not None, completeness_acceptance_assessed=False,
            numerical_quality_status="not_assessed_requires_independent_grid", attribution_ranking_used=False,
            faithful_explanation_established=False, forward_gate_is_gradient_certificate=False,
            verification_scope="sealed_execution_and_recomputed_quadrature_not_parent_or_quality_authentication", **identity)
        check()
        _write(directory / "report.json", report)
        if sum(p.stat().st_size for p in directory.iterdir()) > MAX_OUTPUT_BYTES:
            raise ValueError("Actual output byte budget exceeded")
        _write(directory / "manifest.json", dict(schema_version=1,
            files_sha256={p.name: sha(p) for p in sorted(directory.iterdir()) if p.is_file()}))
        result = verify_reparameterized_ig(directory)
        check()
        if _identity(model, check) != identity:
            raise ValueError("Final model/source fingerprint drift")
        return result
    except Exception as error:
        if not (directory / "failure.json").exists():
            _write(directory / "failure.json", dict(error_type=type(error).__name__, error=str(error),
                successful_forward_count=len(forwards), completed_nodes=len(nodes)))
        raise
    finally:
        if snapshot is not None:
            diagnostic._restore(snapshot, model, frozen_present, frozen)
        np.random.set_state(numpy_rng)
        random.setstate(python_rng)


def verify_reparameterized_ig(directory):
    """Recompute saved quadrature/residuals; no model, quality or parent attestation."""
    directory = Path(directory)
    if (directory / "failure.json").exists():
        raise ValueError("Failed reparameterized-IG directory cannot be consumed")
    read = diagnostic._read
    claim, plan = read(directory / "execution_claim.json"), read(directory / "plan.json")
    context, branch, contract = claim["context"], claim["branch"], claim["class_contract"]
    if context.get("partition") not in {"train", "val"} or plan.get("partition") not in {"train", "val"}:
        raise ValueError("Reader refuses test before tensor decoding")
    schema, classes = _class_definition(contract, branch)
    _contract_context(context, contract)
    _plan(plan, branch, context, classes)
    manifest_sha = sha(directory / "manifest.json")
    manifest = read(directory / "manifest.json")
    files = manifest["files_sha256"]
    entries = list(directory.iterdir())
    if (manifest.get("schema_version") != 1 or any(not p.is_file() or p.is_symlink() for p in entries)
            or set(files) != {p.name for p in entries} - {"manifest.json"}
            or any(Path(k).name != k or sha(directory / k) != v for k, v in files.items())
            or sum(p.stat().st_size for p in entries) > MAX_OUTPUT_BYTES):
        raise ValueError("Exact inventory/SHA/output bound mismatch")
    report = read(directory / "report.json")
    policy = None
    if claim["forward_equivalence_policy_sha256"] is not None:
        policy = read(directory / "forward_equivalence_policy.json")
        if (policy != ia.FORWARD_EQUIVALENCE_POLICY
                or sha(directory / "forward_equivalence_policy.json") != claim["forward_equivalence_policy_sha256"]):
            raise ValueError("Explicit forward-equivalence policy mismatch")
    if (claim["schema_version"] != schema or claim["classes"] != classes or claim["work_package"] != WORK_PACKAGE
            or claim["device"] != "cpu" or claim["precision"] != "fp32"
            or claim["model_identity"] != "provided_model_unverified" or claim["actual_trained_parent_bound"] is not False
            or claim["model_variant"] != ("a0" if branch == "audio" else "v1")
            or claim["forward_equivalence_policy_id"] != ("EXACT-V1" if policy is None else policy["policy_id"])
            or claim["plan_sha256"] != sha(directory / "plan.json") or claim["inputs_sha256"] != sha(directory / "inputs.npz")
            or report["execution_claim_sha256"] != sha(directory / "execution_claim.json")):
        raise ValueError("Execution claim mismatch")
    for key in ("method", "parameterization", "power", "steps", "quadrature", "model_gradient_precision", "accumulation_precision"):
        if claim[key] != plan[key]:
            raise ValueError("Claim quadrature contract differs from plan")
    identity_keys = ("model_state_sha256", "model_buffers_sha256", "model_computation_sha256", "model_implementation_sha256",
        "source_sha256", "diagnostic_source_sha256", "input_attribution_source_sha256", "trace_recorder_source_sha256", "window_controls_source_sha256")
    for key in identity_keys:
        value = claim[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("Missing model/source fingerprint")
    name, mask_name = ("audio", "audio_mask") if branch == "audio" else ("frames", "frame_mask")
    keys = {"labels", name, mask_name} | ({"frame_times_s"} if branch == "visual" else set())
    diagnostic._bounded_npz(directory / "inputs.npz")
    with np.load(directory / "inputs.npz", allow_pickle=False) as archive:
        if set(archive.files) != keys | {"baseline", "delta"}:
            raise ValueError("Input archive keys differ")
        values = {k: torch.from_numpy(archive[k].copy()) for k in archive.files}
    inputs = {k: values[k] for k in keys}
    x, mask = inputs[name], inputs[mask_name]
    if (x.dtype != torch.float32 or mask.dtype != torch.bool or mask.shape != x.shape[:2]
            or mask.shape[0] != 1 or not mask.any() or not torch.isfinite(x).all()
            or sum(v.numel() * v.element_size() for v in inputs.values()) > MAX_INPUT_BYTES
            or any(v.is_floating_point() and (v.dtype != torch.float32 or not torch.isfinite(v).all()) for v in inputs.values())):
        raise ValueError("Input precision/finite/shape/bound differs")
    _context(context, dict(inputs, ids=context["sample_ids"]), classes=classes)
    duration = context["windows"][0]["end_s"] - context["windows"][0]["start_s"]
    if branch == "audio":
        rate = claim["model_sample_rate"]
        prefix = torch.arange(mask.shape[1])[None] < mask.sum(-1)[:, None]
        if (x.ndim != 2 or not diagnostic._finite_number(rate) or rate <= 0
                or not torch.equal(mask, prefix) or abs(int(mask.sum()) / rate - duration) > 1e-6):
            raise ValueError("Audio sample-rate/window/padding differs")
    else:
        times = inputs["frame_times_s"]
        if (x.ndim != 5 or x.shape[2] != 3 or times.shape != mask.shape or (times[mask][1:] < times[mask][:-1]).any()
                or (times[mask] < 0).any() or (times[mask] > duration).any()):
            raise ValueError("Visual dimension/timestamp differs")
    valid = mask.view(*mask.shape, *([1] * (x.ndim - 2))).expand_as(x)
    baseline, delta = x.masked_fill(valid, 0), x.masked_fill(~valid, 0)
    if (any(values[k].dtype != torch.float32 or not torch.equal(values[k], v)
            for k, v in {"baseline": baseline, "delta": delta}.items())
            or claim["input_tensor_sha256"] != {k: diagnostic._tensor_sha(v) for k, v in inputs.items()}
            or claim["baseline_tensor_sha256"] != diagnostic._tensor_sha(baseline)
            or claim["delta_tensor_sha256"] != diagnostic._tensor_sha(delta)):
        raise ValueError("Original input/baseline/delta identity differs")
    target, steps = classes.index(plan["target_class"]), plan["steps"]
    if claim["fixed_target_class"] != plan["target_class"] or claim["fixed_target_index"] != target:
        raise ValueError("Fixed target differs")
    expected = {"plan.json", "execution_claim.json", "report.json", "inputs.npz"}
    if policy is not None:
        expected.add("forward_equivalence_policy.json")
    nodes, gradients = [], {}
    for index in range(steps + 1):
        coordinate = _node_coordinates(index, steps)
        observations = []
        for offset, kind in ((1, "original_eval"), (2, "differentiable")):
            call_index = 2 * index + offset
            fn, attempt = f"forward_{call_index:03d}.json", f"attempt_{call_index:03d}.json"
            expected.update({fn, attempt})
            record = read(directory / fn)
            if (read(directory / attempt) != dict(index=call_index, alpha=coordinate["alpha"], kind=kind)
                    or record["index"] != call_index or record["alpha"] != coordinate["alpha"] or record["kind"] != kind
                    or record["input_tensor_sha256"] != diagnostic._tensor_sha(baseline + delta * coordinate["alpha"])):
                raise ValueError("Node forward schedule/path input differs")
            observations.append((diagnostic._logits(record, classes, target), record))
        (original, first), (differentiable, second) = observations
        gate, fp, sp = ia._forward_gate(original, differentiable, policy)
        node = dict(coordinate, original_forward_index=first["index"], differentiable_forward_index=second["index"],
            original_logits=first["logits"], differentiable_logits=second["logits"], original_probabilities=fp[0].tolist(),
            differentiable_probabilities=sp[0].tolist(), forward_equivalence_gate=gate,
            gradient_file=None, gradient_file_sha256=None, gradient_tensor_sha256=None, directional_derivative=None)
        if gate["accepted"]:
            filename = f"gradient_{index:03d}.npy"
            expected.add(filename)
            array = np.load(directory / filename, allow_pickle=False, mmap_mode="r")
            if array.dtype != np.float32 or array.shape != tuple(x.shape):
                raise ValueError("Raw gradient shape/dtype differs")
            gradient = torch.from_numpy(array.copy())
            if not torch.isfinite(gradient).all():
                raise ValueError("Raw gradient nonfinite")
            gradients[index] = gradient
            node.update(gradient_file=filename, gradient_file_sha256=sha(directory / filename),
                gradient_tensor_sha256=diagnostic._tensor_sha(gradient),
                directional_derivative=float(_sum64(gradient.double() * delta.double())))
        filename = f"node_{index:03d}.json"
        expected.add(filename)
        if read(directory / filename) != node:
            raise ValueError("Node/Jacobian/weight/raw-gradient directional evidence differs")
        nodes.append(node)
    attribution, signed_sum, residual = None, None, None
    original_delta = float(nodes[-1]["original_logits"][target]) - float(nodes[0]["original_logits"][target])
    differentiable_delta = float(nodes[-1]["differentiable_logits"][target]) - float(nodes[0]["differentiable_logits"][target])
    if _status(nodes) == "complete":
        expected.add("attribution.npz")
        attribution = _integrate(gradients, delta, steps)
        diagnostic._bounded_npz(directory / "attribution.npz")
        with np.load(directory / "attribution.npz", allow_pickle=False) as archive:
            if set(archive.files) != set(attribution):
                raise ValueError("Attribution aggregation keys differ")
            for key, calculated in attribution.items():
                value = torch.from_numpy(archive[key].copy())
                if value.dtype != torch.float64 or not torch.equal(value, calculated):
                    raise ValueError("Saved FP64 attribution differs from independent raw-gradient quadrature")
        if torch.count_nonzero(attribution["attribution"].masked_select(~valid)) != 0:
            raise ValueError("Padding attribution must be zero")
        signed_sum = float(_sum64(attribution["attribution"]))
        residual = signed_sum - differentiable_delta
    common = ("schema_version", "work_package", "classes", "context", "branch", "fixed_target_class", "fixed_target_index",
        "method", "parameterization", "power", "steps", "quadrature", "precision", "device", "model_gradient_precision",
        "accumulation_precision", "model_identity", "actual_trained_parent_bound", "original_backbone_frozen",
        "plan_sha256", "inputs_sha256", "forward_equivalence_policy_sha256") + identity_keys
    if (set(files) != expected or any(report[k] != claim[k] for k in common)
            or report["status"] != _status(nodes) or report["nodes"] != nodes
            or report["original_score_delta"] != original_delta or report["differentiable_score_delta"] != differentiable_delta
            or report["attribution_signed_sum"] != signed_sum or report["completeness_residual"] != residual
            or report["integration_performed"] is not (attribution is not None)
            or report["total_forward_count"] != 2 * (steps + 1) or claim["planned_forward_count"] != 2 * (steps + 1)
            or report["computed_gradient_count"] != len(gradients)
            or any(report[k] is not False for k in ("completeness_acceptance_assessed", "attribution_ranking_used",
                "faithful_explanation_established", "forward_gate_is_gradient_certificate"))
            or claim["forward_gate_is_gradient_certificate"] is not False or claim["attribution_ranking_used"] is not False
            or report["numerical_quality_status"] != "not_assessed_requires_independent_grid"
            or report["verification_scope"] != "sealed_execution_and_recomputed_quadrature_not_parent_or_quality_authentication"):
        raise ValueError("Report/claim/quadrature/scientific scope differs")
    if (sha(directory / "manifest.json") != manifest_sha or any(sha(directory / k) != v for k, v in files.items())
            or set(files) | {"manifest.json"} != {p.name for p in directory.iterdir()}):
        raise ValueError("Sealed bytes changed during readback")
    return dict(report=report, tensors={"inputs.npz": values, "gradients": gradients, "attribution.npz": attribution})
