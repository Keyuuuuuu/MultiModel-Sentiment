"""Fixed-target, signed input attributions on one train/validation case.

Zero is a post-normalization baseline, not physical silence, a neutral face or
modality absence. Numerical IG completeness does not establish faithfulness.
This independent tool has no training, network, test or power entry points.
"""
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .trace_recorder import CLASSES, _class_definition, _contract_context, _context, _raw, canonical, sha
from .window_controls import _write


FORWARD_EQUIVALENCE_POLICY = dict(
    schema_version=1, policy_id="INTERPRETABILITY-FP32-FORWARD-EQUIVALENCE-V1",
    work_package="INPUT-ATTRIBUTION-002", parent_work_package="INPUT-ATTRIBUTION-001",
    precision="fp32", logit_max_absolute_error=1e-6, probability_max_absolute_error=1e-6,
    relative_tolerance=0., identical_argmax_required=True, finite_inputs_outputs_required=True,
    floating_model_input_output_dtype="torch.float32", scope="original_eval_vs_differentiable_forward_only",
    scientific_status="engineering_protocol_revision_after_prior_path_drift_observation",
    faithfulness_or_ig_completeness_threshold=False, changes_existing_research_cache_thresholds=False)

MODEL_FINGERPRINT_SCHEMA = "sorted_state_dict_name_dtype_shape_rawbytes_v1"
MODEL_COMPUTATION_SCHEMA = "named_modules_public_plain_attributes_config_callables_v1"


def model_state_sha256(model, check_deadline=None):
    """Hash tensor state without retaining a second model-sized CPU copy.

    This binds tensor weights/buffers, not a trained-parent provenance claim.
    Model implementation and per-run context are recorded separately.
    """
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if check_deadline is not None:
            check_deadline()
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            raise ValueError("Dense tensor-only model state required for fingerprint")
        raw = _raw(value)
        digest.update(canonical(dict(name=name, dtype=str(value.dtype), shape=list(value.shape))))
        digest.update(b"\n")
        digest.update(len(raw).to_bytes(8, "little"))
        digest.update(raw)
        del raw
    if check_deadline is not None:
        check_deadline()
    return digest.hexdigest()


def model_buffers_sha256(model, check_deadline=None):
    """Include nonpersistent buffers omitted by state_dict in a second hash."""
    digest = hashlib.sha256()
    for name, value in sorted(model.named_buffers()):
        if check_deadline is not None:
            check_deadline()
        raw = _raw(value)
        digest.update(canonical(dict(name=name, dtype=str(value.dtype), shape=list(value.shape))))
        digest.update(b"\n")
        digest.update(len(raw).to_bytes(8, "little"))
        digest.update(raw)
        del raw
    if check_deadline is not None:
        check_deadline()
    return digest.hexdigest()


def model_computation_sha256(model, check_deadline=None):
    """Bind inspectable module settings; not a formal Python function proof."""
    unsupported = object()

    def plain(value):
        if value is None or type(value) in (str, int, bool):
            return value
        if type(value) is float:
            if not math.isfinite(value):
                return {"nonfinite_float": str(value)}
            return value
        if isinstance(value, torch.dtype):
            return str(value)
        if type(value) in (tuple, list):
            result = [plain(v) for v in value]
            return unsupported if any(v is unsupported for v in result) else result
        if type(value) is dict and all(type(k) in (str, int) for k in value):
            result = {str(k): plain(v) for k, v in value.items()}
            return unsupported if any(v is unsupported for v in result.values()) else result
        return unsupported

    records = []
    for name, module in model.named_modules():
        if check_deadline is not None:
            check_deadline()
        attributes = {}
        for key, value in sorted(vars(module).items()):
            # These two flags are deliberately changed by the analysis path;
            # their original values and execution policy are sealed separately.
            if key.startswith("_") or key in {"training", "backbone_frozen"}:
                continue
            converted = plain(value)
            if converted is not unsupported:
                attributes[key] = converted
            elif inspect.isfunction(value) or inspect.isbuiltin(value):
                attributes[key] = dict(callable_module=value.__module__, callable_name=value.__qualname__)
            elif key == "config" and callable(getattr(value, "to_dict", None)):
                converted = plain(value.to_dict())
                if converted is unsupported:
                    raise ValueError("Unsupported model config serialization")
                attributes[key] = converted
                attributes["attention_implementation"] = getattr(value, "_attn_implementation", None)
        records.append(dict(name=name, module=type(module).__module__, type=type(module).__qualname__,
                            extra_repr=module.extra_repr(), attributes=attributes))
    if check_deadline is not None:
        check_deadline()
    return hashlib.sha256(canonical(dict(schema=MODEL_COMPUTATION_SCHEMA, modules=records))).hexdigest()


def _forward_gate(original, differentiable, policy):
    if (original.dtype != torch.float32 or differentiable.dtype != torch.float32
            or not torch.isfinite(original).all() or not torch.isfinite(differentiable).all()):
        raise ValueError("Forward equivalence requires finite FP32 logits")
    # The model returns logits. Define derived probabilities on CPU explicitly
    # so exact saved-bundle verification does not depend on CUDA softmax kernels.
    original, differentiable = original.detach().cpu(), differentiable.detach().cpu()
    first_prob, second_prob = original.softmax(-1), differentiable.softmax(-1)
    exact = torch.equal(original, differentiable)
    logit_error = float((original - differentiable).abs().max())
    probability_error = float((first_prob - second_prob).abs().max())
    same_argmax = torch.equal(original.argmax(-1), differentiable.argmax(-1))
    accepted = (exact if policy is None else logit_error <= 1e-6 and probability_error <= 1e-6 and same_argmax)
    return dict(policy_id="EXACT-V1" if policy is None else policy["policy_id"], accepted=accepted,
                forward_path_exact=exact, logit_max_absolute_error=logit_error,
                probability_max_absolute_error=probability_error, identical_argmax=same_argmax,
                logit_absolute_error_limit=0. if policy is None else 1e-6,
                probability_absolute_error_limit=0. if policy is None else 1e-6, relative_tolerance=0.), first_prob, second_prob


def _validate(model, batch, branch, context, plan, *, class_contract=None):
    if context.get("partition") not in {"train", "val"}:
        raise ValueError("Input attribution refuses test before reading inputs")
    _, classes = _class_definition(class_contract, branch)
    _contract_context(context, class_contract)
    if _context(context, batch, classes=classes) != 1:
        raise ValueError("Exactly one fixed train/val sample required")
    keys = {"schema_version", "plan_id", "partition", "branch", "sample_id", "target_class",
            "method", "steps", "baseline_domain", "aggregation", "score"}
    method, steps = plan.get("method"), plan.get("steps")
    if (set(plan) != keys or plan["schema_version"] != 1 or not isinstance(plan["plan_id"], str)
            or not plan["plan_id"] or plan["partition"] != context["partition"]
            or plan["branch"] != branch or plan["sample_id"] != batch["ids"][0]
            or plan["target_class"] not in classes or plan["score"] != "target_logit"
            or plan["baseline_domain"] != "zero_in_normalized_model_input"
            or plan["aggregation"] != "signed_sum_over_non_time_input_axes"
            or method not in {"gradient_x_input", "integrated_gradients"}
            or type(steps) is not int or (steps != 1 if method == "gradient_x_input" else not 2 <= steps <= 64)):
        raise ValueError("Fixed target-logit, method, steps, baseline and aggregation contract required")
    if branch not in {"audio", "visual"} or getattr(model, "variant", None) != ("a0" if branch == "audio" else "v1"):
        raise ValueError("Current A0/V1 branch required")
    name, mask_name = ("audio", "audio_mask") if branch == "audio" else ("frames", "frame_mask")
    expected = {"ids", "labels", name, mask_name} | ({"frame_times_s"} if branch == "visual" else set())
    if set(batch) != expected:
        raise ValueError("Only actual branch input tensors allowed; cached features refused")
    value, mask = batch[name], batch[mask_name]
    if (value.dtype != torch.float32 or mask.dtype != torch.bool or mask.ndim != 2
            or mask.shape[0] != 1 or not mask.any() or value.shape[:2] != mask.shape):
        raise ValueError("FP32 input and nonempty aligned boolean mask required")
    if any(v.is_floating_point() and (v.dtype != torch.float32 or not torch.isfinite(v).all())
           for v in batch.values() if isinstance(v, torch.Tensor)):
        raise ValueError("Finite FP32 floating inputs required, including retained padding")
    duration = context["windows"][0]["end_s"] - context["windows"][0]["start_s"]
    if branch == "audio":
        if value.ndim != 2 or not hasattr(model, "sample_rate"):
            raise ValueError("Audio waveform/sample-rate identity required")
        expected_mask = torch.arange(mask.shape[1], device=mask.device)[None] < mask.sum(-1)[:, None]
        if not torch.equal(mask, expected_mask) or abs(int(mask.sum()) / model.sample_rate - duration) > 1e-6:
            raise ValueError("Contiguous right padding and exact audio window required")
    else:
        times = batch["frame_times_s"]
        if value.ndim != 5 or value.shape[2] != 3 or times.shape != mask.shape:
            raise ValueError("Visual RGB/time/mask dimensions differ")
        t = times[mask]
        if (t[1:] < t[:-1]).any() or (t < 0).any() or (t > duration).any():
            raise ValueError("Valid relative frame timestamps required")
    return name, mask_name


def _save_npz(path, tensors):
    with Path(path).open("xb") as stream:
        np.savez(stream, **{name: value.detach().cpu().numpy() for name, value in tensors.items()})


def run_input_attribution(model, batch, branch, context, plan, directory, *,
                          precision="fp32", max_seconds=120,
                          max_input_bytes=64 * 1024 * 1024, max_output_bytes=128 * 1024 * 1024,
                          forward_equivalence_policy=None, class_contract=None):
    """Compute signed gradient*(input-baseline) or fixed trapezoidal IG.

    A temporary backbone_frozen=False only bypasses the branch's no-grad block;
    parameter requires_grad flags are never changed. Original eval-path logits
    must exactly match differentiable-path logits under the default 001 policy.
    Explicitly passing the independently locked FP32 policy opts into 002's
    <=1e-6 absolute logit/probability errors plus identical argmax. The original
    exact check and previous inconclusive records remain intact. This is an
    engineering protocol revision after observing path drift, not a blind
    confirmatory analysis, faithfulness test, or IG completeness threshold.
    A rejected gate is inconclusive. All original training flags, this
    attribute and RNG state are restored, including on exceptions. autograd.grad
    targets only the cloned input and does not accumulate parameter .grad.

    The 120-second maximum is cooperative and cannot interrupt a native call.
    Saved inputs contain media; use a private directory for real inputs.
    """
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError("Attribution directories cannot be reused")
    started = time.monotonic()
    if (precision != "fp32" or not math.isfinite(max_seconds) or not 0 < max_seconds <= 120
            or type(max_input_bytes) is not int or not 0 < max_input_bytes <= 64 * 1024 * 1024
            or type(max_output_bytes) is not int or not 0 < max_output_bytes <= 128 * 1024 * 1024):
        raise ValueError("FP32 and finite input/output/cooperative time bounds required")
    schema_version, classes = _class_definition(class_contract, branch)
    name, mask_name = _validate(model, batch, branch, context, plan, class_contract=class_contract)
    class_fields = {} if class_contract is None else dict(
        class_contract=json.loads(canonical(class_contract)), dataset="iemocap",
        protocol_id=class_contract["protocol_id"], input_modalities=["audio"], eligible_as_paired_AV_parent=False)
    policy, policy_bytes, policy_sha = None, None, None
    if forward_equivalence_policy is not None:
        policy_bytes = Path(forward_equivalence_policy).read_bytes()
        policy = json.loads(policy_bytes)
        if policy != FORWARD_EQUIVALENCE_POLICY:
            raise ValueError("Only the fixed declared FP32 forward-equivalence v1 policy is supported")
        policy_sha = hashlib.sha256(policy_bytes).hexdigest()
    work_package = "INPUT-ATTRIBUTION-001" if policy is None else "INPUT-ATTRIBUTION-002"
    parameters = list(model.parameters())
    if not parameters:
        raise ValueError("Explicit parameterized branch model required")
    device = parameters[0].device
    model_tensors = parameters + list(model.buffers())
    if (device.type not in {"cpu", "cuda"} or any(p.device != device for p in model_tensors)
            or any(p.is_floating_point() and p.dtype != torch.float32 for p in model_tensors)):
        raise ValueError("One FP32 CPU/CUDA model device required")
    source_inputs = {k: v for k, v in batch.items() if isinstance(v, torch.Tensor)}
    input_bytes = sum(v.numel() * v.element_size() for v in source_inputs.values())
    if input_bytes > max_input_bytes:
        raise ValueError("Input byte budget exceeded")
    frozen_present = hasattr(model, "backbone_frozen")
    frozen = getattr(model, "backbone_frozen", None)
    if frozen_present and type(frozen) is not bool:
        raise ValueError("Boolean backbone_frozen state required")
    flags = [(m, m.training) for m in model.modules()]
    parameter_state = [(p, p.requires_grad, p.grad, p._version) for p in parameters]

    def check_deadline():
        if time.monotonic() - started >= max_seconds:
            raise TimeoutError("Original cooperative attribution deadline exceeded")

    fingerprint = model_state_sha256(model, check_deadline)
    buffer_fingerprint = model_buffers_sha256(model, check_deadline)
    computation_fingerprint = model_computation_sha256(model, check_deadline)
    implementation = inspect.getsourcefile(type(model))
    if implementation is None or not Path(implementation).is_file():
        raise ValueError("Readable Python model implementation required for attribution identity")
    implementation_sha = sha(implementation)
    # Copy under an explicitly non-inference context, even if a caller uses one.
    with torch.inference_mode(False):
        inputs = {k: v.detach().clone().to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        x = inputs[name]
        mask = inputs[mask_name]
        expanded_mask = mask.view(*mask.shape, *([1] * (x.ndim - 2))).expand_as(x)
        baseline = x.masked_fill(expanded_mask, 0)
        delta = (x - baseline).masked_fill(~expanded_mask, 0)
    if time.monotonic() - started >= max_seconds:
        raise TimeoutError("Preparation consumed original cooperative deadline")
    directory.mkdir(parents=True, exist_ok=False)
    _write(directory / "plan.json", plan)
    _save_npz(directory / "inputs.npz", {**source_inputs, "baseline": baseline})
    if policy_bytes is not None:
        with (directory / "forward_equivalence_policy.json").open("xb") as stream:
            stream.write(policy_bytes)
    target = classes.index(plan["target_class"])
    _write(directory / "execution_claim.json", dict(
        schema_version=schema_version, classes=classes, fixed_target_class=plan["target_class"], fixed_target_index=target,
        work_package=work_package, parent_work_package=None if policy is None else "INPUT-ATTRIBUTION-001",
        forward_equivalence_policy_sha256=policy_sha,
        forward_equivalence_policy_id="EXACT-V1" if policy is None else policy["policy_id"],
        created_at=datetime.now(timezone.utc).isoformat(),
        context=context, model_identity="provided_model_unverified", actual_trained_parent_bound=False,
        model_state_sha256=fingerprint, model_fingerprint_schema=MODEL_FINGERPRINT_SCHEMA,
        model_implementation_sha256=implementation_sha,
        model_buffers_sha256=buffer_fingerprint, model_computation_sha256=computation_fingerprint,
        model_computation_schema=MODEL_COMPUTATION_SCHEMA,
        source_sha256=sha(__file__), plan_sha256=sha(directory / "plan.json"),
        inputs_sha256=sha(directory / "inputs.npz"), input_tensor_sha256={
            k: hashlib.sha256(_raw(v)).hexdigest() for k, v in source_inputs.items()},
        branch=branch, model_type=type(model).__name__, model_variant=model.variant,
        probability_computation_device="cpu_from_saved_fp32_logits",
        device=str(device), precision=precision, torch_version=torch.__version__,
        cuda_runtime=torch.version.cuda, original_backbone_frozen=frozen,
        input_baseline="normalized_audio_mean" if branch == "audio" else "CLIP_normalization_channel_means",
        max_seconds=max_seconds, max_input_bytes=max_input_bytes, max_output_bytes=max_output_bytes,
        deadline_kind="cooperative_checks_not_native_operator_interrupt",
        tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32), tf32_cudnn=bool(torch.backends.cudnn.allow_tf32), **class_fields))
    observations, result_tensors = [], {}
    gradient_forwards = 0

    def forward(value, condition):
        check_deadline()
        current = dict(inputs, **{name: value})
        with torch.autocast(device.type, enabled=False):
            logits = model(current)["logits"]
        if logits.shape != (1, len(classes)) or logits.dtype != torch.float32 or not torch.isfinite(logits).all():
            raise ValueError("Finite FP32 logits matching the explicit class contract required")
        observations.append(dict(condition=condition, logits=logits.detach().cpu()[0].tolist(),
                                 fixed_target_class=plan["target_class"],
                                 target_logit=float(logits[0, target].detach())))
        _write(directory / f"observation_{len(observations):03d}.json", observations[-1])
        check_deadline()
        return logits

    def gradient(value, condition):
        nonlocal gradient_forwards
        value = value.detach().clone().requires_grad_(True)
        logits = forward(value, condition)
        gradient_forwards += 1
        derivative, = torch.autograd.grad(logits[0, target], value, retain_graph=False, create_graph=False)
        if not torch.isfinite(derivative).all():
            raise ValueError("Nonfinite input gradient")
        check_deadline()
        return derivative.detach(), logits.detach()

    try:
        # Assign eval flags directly; no training-mode policy is invoked.
        for module, _ in flags:
            module.training = False
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []), \
                torch.inference_mode(False), torch.enable_grad():
            with torch.no_grad():
                original = forward(x, "original_eval_path")
            result_tensors["original_logits"] = original.detach()
            if frozen_present:
                model.backbone_frozen = False
            endpoint = x.detach().clone().requires_grad_(True)
            differentiable = forward(endpoint, "differentiable_endpoint_path")
            result_tensors["differentiable_logits"] = differentiable.detach()
            gate, first_prob, second_prob = _forward_gate(original.detach(), differentiable.detach(), policy)
            path_exact = gate["forward_path_exact"]
            result_tensors.update(original_probabilities=first_prob, differentiable_probabilities=second_prob)
            attribution = None
            completeness_residual = baseline_score = score_delta = None
            if gate["accepted"]:
                end_gradient, = torch.autograd.grad(differentiable[0, target], endpoint,
                                                    retain_graph=False, create_graph=False)
                gradient_forwards += 1
                if not torch.isfinite(end_gradient).all():
                    raise ValueError("Nonfinite endpoint gradient")
                if plan["method"] == "gradient_x_input":
                    attribution = delta * end_gradient
                else:
                    steps = plan["steps"]
                    start_gradient, baseline_logits = gradient(baseline, "ig_alpha_0")
                    result_tensors["baseline_logits"] = baseline_logits
                    baseline_score = float(baseline_logits[0, target])
                    integral = (start_gradient + end_gradient.detach()) * .5
                    for index in range(1, steps):
                        derivative, _ = gradient(baseline + delta * (index / steps), f"ig_alpha_{index}_of_{steps}")
                        integral = integral + derivative
                    attribution = delta * (integral / steps)
                    score_delta = float(differentiable[0, target].detach()) - baseline_score
                attribution = attribution.detach().masked_fill(~expanded_mask, 0)
                if not torch.isfinite(attribution).all():
                    raise ValueError("Nonfinite signed attribution")
                if plan["method"] == "integrated_gradients":
                    completeness_residual = float(attribution.double().sum()) - score_delta
                axes = tuple(range(2, attribution.ndim))
                signed = attribution.sum(axes) if axes else attribution
                absolute = attribution.abs().sum(axes) if axes else attribution.abs()
                result_tensors.update(attribution=attribution, temporal_signed=signed, temporal_absolute=absolute)
        check_deadline()
        if any(p.requires_grad != required or p.grad is not grad or p._version != version
               for p, required, grad, version in parameter_state):
            raise RuntimeError("Parameter state changed during input-only attribution")
        if (model_state_sha256(model, check_deadline) != fingerprint
                or model_buffers_sha256(model, check_deadline) != buffer_fingerprint
                or model_computation_sha256(model, check_deadline) != computation_fingerprint
                or sha(implementation) != implementation_sha):
            raise RuntimeError("Model tensor state or implementation changed during attribution")
        output_bytes = sum(t.numel() * t.element_size() for t in result_tensors.values())
        if input_bytes + baseline.numel() * baseline.element_size() + output_bytes > max_output_bytes:
            raise ValueError("Attribution output byte budget exceeded")
        _save_npz(directory / "attribution.npz", result_tensors)
        report = dict(work_package=work_package, parent_work_package=None if policy is None else "INPUT-ATTRIBUTION-001",
            schema_version=schema_version, status="complete" if gate["accepted"] else "inconclusive_forward_path_drift",
            forward_equivalence_policy_sha256=policy_sha, forward_equivalence_gate=gate,
            engineering_equivalence_is_faithfulness=False, existing_cache_thresholds_changed=False,
            scientific_status="exact_default" if policy is None else policy["scientific_status"],
            probability_computation_device="cpu_from_saved_fp32_logits",
            origin=context["origin"], model_identity="provided_model_unverified", actual_trained_parent_bound=False,
            model_state_sha256=fingerprint, model_fingerprint_schema=MODEL_FINGERPRINT_SCHEMA,
            model_implementation_sha256=implementation_sha,
            model_buffers_sha256=buffer_fingerprint, model_computation_sha256=computation_fingerprint,
            model_computation_schema=MODEL_COMPUTATION_SCHEMA,
            classes=classes, fixed_target_class=plan["target_class"], fixed_target_index=target, score="target_logit",
            method=plan["method"], steps=plan["steps"], quadrature=("trapezoidal_steps_intervals" if
                plan["method"] == "integrated_gradients" else "endpoint_gradient_times_input_minus_baseline"),
            gradient_forward_count=gradient_forwards, total_forward_count=len(observations),
            forward_path_exact=path_exact, forward_path_max_abs=float((original - differentiable.detach()).abs().max()),
            attribution_generated=attribution is not None, signed_raw_attribution=True, normalization="none",
            aggregation=plan["aggregation"], absolute_aggregate_is_contribution_percentage=False,
            baseline_target_logit=baseline_score, target_logit_delta_from_baseline=score_delta,
            completeness_residual=completeness_residual, completeness_residual_sign="sum_attribution_minus_target_logit_delta",
            completeness_acceptance_assessed=False, completeness_threshold=None,
            integration_convergence_assessed=False,
            numerical_quality_status="unassessed_no_predeclared_acceptance_threshold",
            completeness_is_numerical_check_not_faithfulness=True, masks_preserved=True,
            padding_attribution_zero=True, parameter_gradients_accumulated=False,
            parameter_requires_grad_changed=False, future_context="full_prepared_clip_available",
            causal_streaming=False, explanation_faithfulness_verified=False, human_emotion_causality_verified=False,
            modality_absence_simulated=False, test_or_fit_performed=False, observations=observations,
            plan_sha256=sha(directory / "plan.json"), inputs_sha256=sha(directory / "inputs.npz"),
            attribution_sha256=sha(directory / "attribution.npz"), elapsed_seconds=time.monotonic() - started, **class_fields)
        _write(directory / "report.json", report)
        files = sorted(p for p in directory.iterdir() if p.is_file())
        _write(directory / "manifest.json", dict(files=[dict(path=p.name, bytes=p.stat().st_size,
            sha256=sha(p)) for p in files]))
        result = verify_attribution(directory)
        check_deadline()
        return result
    except BaseException as error:
        _write(directory / "failure.json", dict(error_type=type(error).__name__, message=str(error),
            total_completed_forwards=len(observations), gradient_forward_count=gradient_forwards,
            retry_same_directory_allowed=False))
        raise
    finally:
        if frozen_present:
            model.backbone_frozen = frozen
        for module, flag in flags:
            module.training = flag


def verify_attribution(directory):
    """Verify this saved bundle's bytes and basic numerical consistency only."""
    directory = Path(directory)
    if (directory / "failure.json").exists():
        raise ValueError("Failed attribution cannot be verified")
    manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
    report = json.loads((directory / "report.json").read_text("utf-8"))
    expected = {"plan.json", "execution_claim.json", "inputs.npz", "attribution.npz", "report.json"}
    claim = json.loads((directory / "execution_claim.json").read_text("utf-8"))
    class_contract = report.get("class_contract")
    schema_version, classes = _class_definition(class_contract, claim["branch"])
    _contract_context(claim["context"], class_contract)
    if (report.get("schema_version", 1) != schema_version or claim.get("schema_version", 1) != schema_version
            or report.get("classes") != classes or claim.get("classes", classes) != classes
            or claim.get("class_contract") != class_contract):
        raise ValueError("Saved attribution class/schema contract differs")
    if class_contract is not None:
        for field, value in dict(dataset="iemocap", protocol_id=class_contract["protocol_id"],
                                 input_modalities=["audio"], eligible_as_paired_AV_parent=False).items():
            if report.get(field) != value or claim.get(field) != value:
                raise ValueError("Saved standalone attribution protocol differs")
    identity_keys = ("model_state_sha256", "model_fingerprint_schema", "model_implementation_sha256",
                     "model_buffers_sha256", "model_computation_sha256", "model_computation_schema")
    if any(key in report or key in claim for key in identity_keys):
        if (report.get("model_fingerprint_schema") != MODEL_FINGERPRINT_SCHEMA
                or report.get("model_computation_schema") != MODEL_COMPUTATION_SCHEMA
                or any(report.get(key) != claim.get(key) for key in identity_keys)
                or any(not isinstance(report.get(key), str) or len(report[key]) != 64
                       or any(c not in "0123456789abcdef" for c in report[key])
                       for key in ("model_state_sha256", "model_implementation_sha256",
                                   "model_buffers_sha256", "model_computation_sha256"))):
            raise ValueError("Saved model fingerprint/implementation identity differs")
    policy = None
    if report.get("forward_equivalence_policy_sha256") is not None:
        expected.add("forward_equivalence_policy.json")
        policy = json.loads((directory / "forward_equivalence_policy.json").read_text("utf-8"))
        if (policy != FORWARD_EQUIVALENCE_POLICY
                or sha(directory / "forward_equivalence_policy.json") != report["forward_equivalence_policy_sha256"]
                or report["forward_equivalence_policy_sha256"] != claim.get("forward_equivalence_policy_sha256")
                or report["work_package"] != "INPUT-ATTRIBUTION-002"
                or report["parent_work_package"] != "INPUT-ATTRIBUTION-001"):
            raise ValueError("Saved forward-equivalence policy differs")
    expected |= {f"observation_{i+1:03d}.json" for i in range(report["total_forward_count"])}
    if len(manifest["files"]) != len(expected) or {x["path"] for x in manifest["files"]} != expected:
        raise ValueError("Incomplete attribution manifest")
    for item in manifest["files"]:
        path = directory / item["path"]
        if Path(item["path"]).name != item["path"] or path.is_symlink():
            raise ValueError("Only flat original attribution files accepted")
        if path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
            raise ValueError("Attribution bytes changed")
    if (report["plan_sha256"] != sha(directory / "plan.json") or report["classes"] != classes
            or report["inputs_sha256"] != sha(directory / "inputs.npz")
            or report["attribution_sha256"] != sha(directory / "attribution.npz")):
        raise ValueError("Attribution identity differs")
    for i, observation in enumerate(report["observations"]):
        if observation != json.loads((directory / f"observation_{i+1:03d}.json").read_text("utf-8")):
            raise ValueError("Saved raw attribution observations differ")
    tensors = {}
    import zipfile
    for name in ("inputs.npz", "attribution.npz"):
        with zipfile.ZipFile(directory / name) as zipped:
            if sum(item.file_size for item in zipped.infolist()) > 128 * 1024 * 1024 + 65536:
                raise ValueError("Attribution archive exceeds finite bound")
        with np.load(directory / name, allow_pickle=False) as archive:
            if len(archive.files) != len(set(archive.files)):
                raise ValueError("Duplicate saved tensor")
            tensors[name] = {key: torch.from_numpy(np.array(archive[key], copy=True)) for key in archive.files}
    saved = tensors["attribution.npz"]
    plan = json.loads((directory / "plan.json").read_text("utf-8"))
    target_class = report["fixed_target_class"]
    if target_class not in classes or target_class != plan["target_class"]:
        raise ValueError("Saved attribution target class differs from declared class contract")
    target_index = classes.index(target_class)
    if (report.get("fixed_target_index", target_index) != target_index
            or claim.get("fixed_target_index", target_index) != target_index
            or claim.get("fixed_target_class", target_class) != target_class
            or saved["original_logits"].shape != (1, len(classes))
            or saved["differentiable_logits"].shape != (1, len(classes))):
        raise ValueError("Saved attribution target index/output width differs")
    inputs = tensors["inputs.npz"]
    labels = inputs["labels"]
    if labels.dtype != torch.int64 or labels.shape != (1,) or (labels < 0).any() or (labels >= len(classes)).any():
        raise ValueError("Saved input labels differ from class contract")
    input_hashes = claim.get("input_tensor_sha256")
    if input_hashes is not None or schema_version == 2:
        actual_inputs = {name: value for name, value in inputs.items() if name != "baseline"}
        if (not isinstance(input_hashes, dict) or set(actual_inputs) != set(input_hashes)
                or any(hashlib.sha256(_raw(value)).hexdigest() != input_hashes[name]
                       for name, value in actual_inputs.items())):
            raise ValueError("Saved input tensor identities differ from execution claim")
    gate, first_prob, second_prob = _forward_gate(saved["original_logits"], saved["differentiable_logits"], policy)
    exact = gate["forward_path_exact"]
    if "forward_equivalence_gate" in report and report["forward_equivalence_gate"] != gate:
        raise ValueError("Saved forward-equivalence gate differs")
    if ("original_probabilities" in saved and not torch.equal(saved["original_probabilities"], first_prob)
            or "differentiable_probabilities" in saved and not torch.equal(saved["differentiable_probabilities"], second_prob)):
        raise ValueError("Saved forward probabilities differ")
    if report["forward_path_exact"] != exact or report["attribution_generated"] != ("attribution" in saved):
        raise ValueError("Saved path/attribution status differs")
    if (report["status"] == "complete") != gate["accepted"] or (not gate["accepted"] and "attribution" in saved):
        raise ValueError("Drifting forward paths cannot publish attribution")
    if gate["accepted"]:
        mask = tensors["inputs.npz"]["audio_mask" if claim["branch"] == "audio" else "frame_mask"]
        attribution = saved["attribution"]
        expanded = mask.view(*mask.shape, *([1] * (attribution.ndim - 2))).expand_as(attribution)
        if not torch.isfinite(attribution).all() or attribution[~expanded].count_nonzero():
            raise ValueError("Nonfinite attribution or nonzero padding attribution")
        axes = tuple(range(2, attribution.ndim))
        if not torch.equal(saved["temporal_signed"], attribution.sum(axes) if axes else attribution):
            raise ValueError("Signed aggregation differs")
    return dict(report=report, tensors=tensors)
