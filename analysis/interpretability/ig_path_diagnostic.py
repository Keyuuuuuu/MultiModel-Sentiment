"""Fixed FP32 path probes and finite-width secants; no IG integration/ranking.

The direct model remains unverified. Forward-path agreement is not a gradient
certificate. CPU, global torch/Python/NumPy-legacy RNG states are restored;
user-owned random generators are outside that scope. The deadline cooperates
between operators and cannot interrupt a native model call.
"""
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
from pathlib import Path
import random
import time
import zipfile

import numpy as np
import torch

from . import input_attribution as ia
from .trace_recorder import _class_definition, _contract_context, _context, _raw, canonical, sha
from .window_controls import _write


MAX_INPUT_BYTES = 64 * 1024 * 1024
MAX_OUTPUT_BYTES = 128 * 1024 * 1024
MAX_POINTS = 24
MAX_FINITE_DIFFERENCES = 24
WORK_PACKAGE = "IEMOCAP-IG-PATH-DIAGNOSTIC-001"
FD_SCOPE = "finite_width_original_eval_fp32_output_secants_not_exact_derivatives"
FLOAT64_SCOPE = "gradient_and_delta_cast_before_product_and_sum; fp64_subtraction_cannot_restore_fp32_output_information"
VERIFY_SCOPE = "sealed_execution_bytes_and_internal_math_not_current_model_or_parent_authentication"


def _read(path):
    return json.loads(Path(path).read_text("utf-8"))


def _tensor_sha(value):
    return hashlib.sha256(_raw(value)).hexdigest()


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _plan(plan, branch, context, classes):
    keys = {"schema_version", "plan_id", "partition", "branch", "sample_id", "target_class",
            "score", "baseline_domain", "alphas", "finite_differences"}
    if (set(plan) != keys or plan["schema_version"] != 1 or not isinstance(plan["plan_id"], str)
            or not plan["plan_id"] or plan["partition"] not in {"train", "val"}
            or plan["partition"] != context["partition"] or plan["branch"] != branch
            or plan["sample_id"] != context["sample_ids"][0] or plan["target_class"] not in classes
            or plan["score"] != "target_logit"
            or plan["baseline_domain"] != "zero_in_normalized_model_input"):
        raise ValueError("Fixed train/val target-logit diagnostic plan required")
    alphas, pairs = plan["alphas"], plan["finite_differences"]
    if (not isinstance(alphas, list) or not 2 <= len(alphas) <= MAX_POINTS
            or any(not _finite_number(a) or not 0 <= a <= 1 for a in alphas)
            or alphas[0] != 0 or alphas[-1] != 1
            or any(a >= b for a, b in zip(alphas, alphas[1:]))):
        raise ValueError("At most 24 strictly increasing finite alphas including 0 and 1 required")
    if not isinstance(pairs, list) or len(pairs) > MAX_FINITE_DIFFERENCES:
        raise ValueError("At most 24 fixed finite-difference pairs required")
    ids = []
    for pair in pairs:
        if (not isinstance(pair, dict) or set(pair) != {"probe_id", "left_alpha", "right_alpha"}
                or not isinstance(pair["probe_id"], str) or not pair["probe_id"]
                or not _finite_number(pair["left_alpha"]) or not _finite_number(pair["right_alpha"])
                or not 0 <= pair["left_alpha"] < pair["right_alpha"] <= 1):
            raise ValueError("Predeclared finite left/right secant pair required")
        ids.append(pair["probe_id"])
    if len(set(ids)) != len(ids):
        raise ValueError("Distinct finite-difference probe IDs required")


def _source_identity(model, check):
    implementation = inspect.getsourcefile(type(model))
    if implementation is None or not Path(implementation).is_file():
        raise ValueError("Readable model implementation required")
    return dict(model_state_sha256=ia.model_state_sha256(model, check),
                model_buffers_sha256=ia.model_buffers_sha256(model, check),
                model_computation_sha256=ia.model_computation_sha256(model, check),
                model_implementation_sha256=sha(implementation), source_sha256=sha(__file__),
                input_attribution_source_sha256=sha(ia.__file__),
                trace_recorder_source_sha256=sha(inspect.getsourcefile(_context)),
                window_controls_source_sha256=sha(inspect.getsourcefile(_write)))


def _snapshot_model(model):
    # Copies permit value restoration if a model mutates during diagnostic calls.
    # Successful execution also requires unchanged versions, values and objects.
    modules = [(m, m.training, dict(m._parameters), dict(m._buffers), set(m._non_persistent_buffers_set))
               for m in model.modules()]
    parameters = [(p, p.detach().clone(), p.requires_grad, p.grad,
                   None if p.grad is None else p.grad.detach().clone(), p._version)
                  for p in model.parameters()]
    buffers = [(b, b.detach().clone(), b._version) for b in model.buffers()]
    return modules, parameters, buffers


def _unchanged(snapshot):
    modules, parameters, buffers = snapshot
    for m, _, ps, bs, ns in modules:
        if (m._parameters.keys() != ps.keys() or m._buffers.keys() != bs.keys()
                or any(m._parameters[k] is not v for k, v in ps.items())
                or any(m._buffers[k] is not v for k, v in bs.items())
                or m._non_persistent_buffers_set != ns):
            return False
    return (all(p.requires_grad == req and p.grad is grad and p._version == version
                and torch.equal(p.detach(), value)
                and (grad is None or torch.equal(grad.detach(), grad_value))
                for p, value, req, grad, grad_value, version in parameters)
            and all(b._version == version and torch.equal(b, value) for b, value, version in buffers))


def _restore(snapshot, model, frozen_present, frozen):
    modules, parameters, buffers = snapshot
    with torch.no_grad():
        for m, flag, ps, bs, ns in modules:
            m.training = flag
            m._parameters.clear()
            m._parameters.update(ps)
            m._buffers.clear()
            m._buffers.update(bs)
            m._non_persistent_buffers_set = ns
        for p, value, req, grad, grad_value, _ in parameters:
            if not torch.equal(p.detach(), value):
                p.copy_(value)
            p.requires_grad_(req)
            p.grad = grad
            if grad is not None and not torch.equal(grad.detach(), grad_value):
                grad.copy_(grad_value)
        for b, value, _ in buffers:
            if not torch.equal(b, value):
                b.copy_(value)
    if frozen_present:
        model.backbone_frozen = frozen


def _status(points):
    return "diagnostic_complete" if all(p["forward_equivalence_gate"]["accepted"] for p in points) else "diagnostic_inconclusive_forward_gate"


def run_ig_path_diagnostic(model, batch, branch, context, plan, directory, *, class_contract=None,
                           forward_equivalence_policy=None, max_seconds=120):
    """Save fixed path gradients and original-eval finite-width secants on CPU.

    This neither integrates IG nor assesses gradient correctness, completeness,
    ranking or faithfulness. No trained parent is authenticated by this API.
    Each path point uses two forwards; each secant uses two additional original
    eval forwards. Rejected forward gates retain logits and omit gradients.
    """
    started = time.monotonic()
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError("Diagnostic directories cannot be reused")
    if context.get("partition") not in {"train", "val"} or plan.get("partition") not in {"train", "val"}:
        raise ValueError("Diagnostic refuses test before reading inputs")
    if not _finite_number(max_seconds) or not 0 < max_seconds <= 120:
        raise ValueError("Finite cooperative deadline at most 120 seconds required")
    schema, classes = _class_definition(class_contract, branch)
    _contract_context(context, class_contract)
    _plan(plan, branch, context, classes)
    validation_plan = {k: plan[k] for k in ("schema_version", "plan_id", "partition", "branch", "sample_id",
                                            "target_class", "score", "baseline_domain")}
    validation_plan.update(method="gradient_x_input", steps=1, aggregation="signed_sum_over_non_time_input_axes")
    name, mask_name = ia._validate(model, batch, branch, context, validation_plan, class_contract=class_contract)
    all_tensors = list(model.parameters()) + list(model.buffers())
    if (not list(model.parameters()) or any(t.device.type != "cpu" for t in all_tensors)
            or any(t.is_complex() or (t.is_floating_point() and t.dtype != torch.float32) for t in all_tensors)
            or any(v.device.type != "cpu" for v in batch.values() if isinstance(v, torch.Tensor))):
        raise ValueError("Parameterized FP32 CPU model and CPU inputs required")
    source_inputs = {k: v for k, v in batch.items() if isinstance(v, torch.Tensor)}
    input_bytes = sum(v.numel() * v.element_size() for v in source_inputs.values())
    estimate = input_bytes + (len(plan["alphas"]) + 2) * batch[name].numel() * 4 + 1024 * 1024
    if input_bytes > MAX_INPUT_BYTES or estimate > MAX_OUTPUT_BYTES:
        raise ValueError("Diagnostic input or pre-estimated gradient output byte budget exceeded")
    policy_bytes, policy, policy_sha = None, None, None
    if forward_equivalence_policy is not None:
        policy_bytes = Path(forward_equivalence_policy).read_bytes()
        policy = json.loads(policy_bytes)
        if policy != ia.FORWARD_EQUIVALENCE_POLICY:
            raise ValueError("Only the explicit fixed 002 FP32 forward-equivalence policy is supported")
        policy_sha = hashlib.sha256(policy_bytes).hexdigest()
    frozen_present, frozen = hasattr(model, "backbone_frozen"), getattr(model, "backbone_frozen", None)
    if frozen_present and type(frozen) is not bool:
        raise ValueError("Boolean backbone_frozen required")

    def check():
        if time.monotonic() - started >= max_seconds:
            raise TimeoutError("Original cooperative path-diagnostic deadline exceeded")

    directory.mkdir(parents=True, exist_ok=False)
    points, probes, forwards, gradients = [], [], [], {}
    snapshot = None
    numpy_rng, python_rng = np.random.get_state(), random.getstate()
    try:
        check()
        identity = _source_identity(model, check)
        with torch.inference_mode(False):
            snapshot = _snapshot_model(model)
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
            fixed_target_class=plan["target_class"], fixed_target_index=target, device="cpu", precision="fp32",
            model_identity="provided_model_unverified", actual_trained_parent_bound=False,
            model_type=type(model).__name__, model_variant=model.variant,
            model_sample_rate=getattr(model, "sample_rate", None) if branch == "audio" else None,
            model_fingerprint_schema=ia.MODEL_FINGERPRINT_SCHEMA, model_computation_schema=ia.MODEL_COMPUTATION_SCHEMA,
            plan_sha256=sha(directory / "plan.json"), inputs_sha256=sha(directory / "inputs.npz"),
            input_tensor_sha256={k: _tensor_sha(v) for k, v in source_inputs.items()},
            baseline_tensor_sha256=_tensor_sha(baseline), delta_tensor_sha256=_tensor_sha(delta),
            forward_equivalence_policy_sha256=policy_sha,
            forward_equivalence_policy_id="EXACT-V1" if policy is None else policy["policy_id"],
            original_backbone_frozen=frozen,
            original_training_flags=[dict(name=n, training=m.training) for n, m in model.named_modules()],
            parameter_requires_grad=[dict(name=n, requires_grad=p.requires_grad) for n, p in model.named_parameters()],
            planned_forward_count=2 * (len(plan["alphas"]) + len(plan["finite_differences"])),
            max_seconds=max_seconds, max_input_bytes=MAX_INPUT_BYTES, max_output_bytes=MAX_OUTPUT_BYTES,
            preestimated_output_bytes=estimate, deadline_kind="cooperative_checks_not_native_operator_interrupt",
            rng_restoration_scope=["torch_cpu_global", "numpy_legacy_global", "python_random_global"],
            forward_gate_is_gradient_certificate=False, integration_performed=False, attribution_ranking_used=False,
            **identity)
        _write(directory / "execution_claim.json", claim)

        def forward(alpha, kind, differentiable=False):
            check()
            if frozen_present:
                model.backbone_frozen = False if differentiable else frozen
            value = (baseline + delta * float(alpha)).detach().clone().requires_grad_(differentiable)
            current = {k: v.detach().clone() if isinstance(v, torch.Tensor) else list(v) for k, v in inputs.items()}
            current[name] = value
            index = len(forwards) + 1
            # Attempt record persists even if the native call fails.
            _write(directory / f"attempt_{index:03d}.json", dict(index=index, kind=kind, alpha=alpha))
            with torch.autocast("cpu", enabled=False), torch.set_grad_enabled(differentiable):
                logits = model(current)["logits"]
            if logits.shape != (1, len(classes)) or logits.dtype != torch.float32 or not torch.isfinite(logits).all():
                raise ValueError("Finite FP32 logits matching the explicit classes required")
            record = dict(index=index, kind=kind, alpha=alpha, input_tensor_sha256=_tensor_sha(value),
                          logits=logits.detach()[0].tolist(), probabilities=logits.detach().softmax(-1)[0].tolist(),
                          fixed_target_index=target, target_logit=float(logits[0, target].detach()))
            forwards.append(record)
            _write(directory / f"forward_{index:03d}.json", record)
            check()
            return value, logits, record

        for m, *_ in snapshot[0]:
            m.training = False
        with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
            for index, alpha in enumerate(plan["alphas"]):
                _, original, first = forward(alpha, "path_original_eval")
                value, differentiable, second = forward(alpha, "path_differentiable", True)
                gate, original_prob, differentiable_prob = ia._forward_gate(original, differentiable, policy)
                gradient_file, gradient_sha, gradient_tensor_sha, derivative = None, None, None, None
                if gate["accepted"]:
                    gradient, = torch.autograd.grad(differentiable[0, target], value, create_graph=False, retain_graph=False)
                    gradient = gradient.detach()
                    gradient_file = f"gradient_{index:03d}.npy"
                    with (directory / gradient_file).open("xb") as stream:
                        np.save(stream, gradient.numpy(), allow_pickle=False)
                    if gradient.dtype != torch.float32 or not torch.isfinite(gradient).all():
                        raise ValueError("Finite FP32 input gradient required")
                    gradient_sha, gradient_tensor_sha = sha(directory / gradient_file), _tensor_sha(gradient)
                    derivative = float((gradient.to(torch.float64) * delta.to(torch.float64)).sum())
                    if not math.isfinite(derivative):
                        raise ValueError("Nonfinite float64 directional derivative")
                    gradients[index] = gradient
                point = dict(index=index, alpha=alpha, original_forward_index=first["index"],
                    differentiable_forward_index=second["index"], original_logits=first["logits"],
                    differentiable_logits=second["logits"], original_probabilities=original_prob[0].tolist(),
                    differentiable_probabilities=differentiable_prob[0].tolist(), forward_equivalence_gate=gate,
                    gradient_file=gradient_file, gradient_file_sha256=gradient_sha,
                    gradient_tensor_sha256=gradient_tensor_sha, directional_derivative=derivative)
                points.append(point)
                _write(directory / f"point_{index:03d}.json", point)
                check()
            for index, pair in enumerate(plan["finite_differences"]):
                _, _, left = forward(pair["left_alpha"], "finite_difference_original_left")
                _, _, right = forward(pair["right_alpha"], "finite_difference_original_right")
                numerator = float(right["logits"][target]) - float(left["logits"][target])
                width = float(pair["right_alpha"]) - float(pair["left_alpha"])
                probe = dict(pair, index=index, alpha_midpoint=(pair["left_alpha"] + pair["right_alpha"]) / 2,
                    alpha_width=width, left_forward_index=left["index"], right_forward_index=right["index"],
                    left_logits=left["logits"], right_logits=right["logits"],
                    target_numerator_float64=numerator, finite_difference_quotient=numerator / width)
                if not math.isfinite(probe["finite_difference_quotient"]):
                    raise ValueError("Nonfinite descriptive secant quotient")
                probes.append(probe)
                _write(directory / f"finite_difference_{index:03d}.json", probe)
                check()
        if not _unchanged(snapshot):
            raise ValueError("Model parameters, buffers, requires_grad or existing gradients changed")
        _restore(snapshot, model, frozen_present, frozen)
        if _source_identity(model, check) != identity:
            raise ValueError("Model or execution-source fingerprint drift")
        report = dict(schema_version=schema, work_package=WORK_PACKAGE, status=_status(points),
            classes=classes, branch=branch, context=context, fixed_target_class=plan["target_class"], fixed_target_index=target,
            model_identity="provided_model_unverified", actual_trained_parent_bound=False, precision="fp32", device="cpu",
            execution_claim_sha256=sha(directory / "execution_claim.json"), plan_sha256=claim["plan_sha256"],
            inputs_sha256=claim["inputs_sha256"], forward_equivalence_policy_sha256=policy_sha,
            original_backbone_frozen=frozen, path_points=points, finite_differences=probes,
            total_forward_count=len(forwards), computed_gradient_count=len(gradients),
            integration_performed=False, completeness_acceptance_assessed=False,
            numerical_quality_status="not_assessed_path_diagnostic_only", attribution_ranking_used=False,
            faithful_explanation_established=False, forward_gate_is_gradient_certificate=False,
            finite_difference_scope=FD_SCOPE, float64_scope=FLOAT64_SCOPE, verification_scope=VERIFY_SCOPE,
            **identity)
        check()
        _write(directory / "report.json", report)
        files = {p.name: sha(p) for p in sorted(directory.iterdir()) if p.is_file()}
        if sum(p.stat().st_size for p in directory.iterdir()) > MAX_OUTPUT_BYTES:
            raise ValueError("Actual output byte budget exceeded")
        _write(directory / "manifest.json", dict(schema_version=1, files_sha256=files))
        result = verify_ig_path_diagnostic(directory)
        check()
        if _source_identity(model, check) != identity:
            raise ValueError("Final model/source fingerprint drift")
        return result
    except Exception as error:
        if not (directory / "failure.json").exists():
            _write(directory / "failure.json", dict(error_type=type(error).__name__, error=str(error),
                successful_forward_count=len(forwards), completed_path_points=len(points), completed_secants=len(probes)))
        raise
    finally:
        if snapshot is not None:
            _restore(snapshot, model, frozen_present, frozen)
        np.random.set_state(numpy_rng)
        random.setstate(python_rng)


def _logits(record, classes, target):
    value = torch.tensor(record["logits"], dtype=torch.float32)[None]
    if (value.shape != (1, len(classes)) or not torch.isfinite(value).all()
            or value[0].tolist() != record["logits"] or record["fixed_target_index"] != target
            or record["target_logit"] != float(value[0, target])
            or record["probabilities"] != value.softmax(-1)[0].tolist()):
        raise ValueError("Saved finite FP32 logits/probabilities/target disagree")
    return value


def _bounded_npz(path):
    # Validate uncompressed sizes and NPY headers before NumPy allocates arrays.
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if sum(m.file_size for m in members) > MAX_OUTPUT_BYTES or len(members) > 8:
            raise ValueError("Uncompressed diagnostic inputs exceed byte bound")
        if len({m.filename for m in members}) != len(members):
            raise ValueError("Duplicate input archive members")
        for member in members:
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError("Unsupported diagnostic NPY header")
                size = math.prod(shape) * dtype.itemsize
                if dtype.hasobject or size > MAX_OUTPUT_BYTES or size != member.file_size - stream.tell():
                    raise ValueError("Input archive NPY shape/dtype/byte length mismatch")


def verify_ig_path_diagnostic(directory):
    """Verify sealed bytes and recompute dots/secants; no model/parent attestation.

    Hashes are integrity records, not signatures against wholesale fabrication.
    The saved forward gate establishes finite function-value agreement only.
    """
    directory = Path(directory)
    if (directory / "failure.json").exists():
        raise ValueError("Failed diagnostic directory cannot be consumed")
    claim, plan = _read(directory / "execution_claim.json"), _read(directory / "plan.json")
    context, branch, contract = claim["context"], claim["branch"], claim["class_contract"]
    if context.get("partition") not in {"train", "val"} or plan.get("partition") not in {"train", "val"}:
        raise ValueError("Diagnostic reader refuses test before tensor decoding")
    schema, classes = _class_definition(contract, branch)
    _contract_context(context, contract)
    _plan(plan, branch, context, classes)
    manifest_sha = sha(directory / "manifest.json")
    manifest = _read(directory / "manifest.json")
    files = manifest["files_sha256"]
    actual = list(directory.iterdir())
    if (manifest.get("schema_version") != 1 or any(not p.is_file() or p.is_symlink() for p in actual)
            or set(files) != {p.name for p in actual} - {"manifest.json"}
            or any(Path(k).name != k or sha(directory / k) != v for k, v in files.items())
            or sum(p.stat().st_size for p in actual) > MAX_OUTPUT_BYTES):
        raise ValueError("Diagnostic exact file inventory/SHA mismatch")
    report = _read(directory / "report.json")
    policy = None
    if claim["forward_equivalence_policy_sha256"] is not None:
        policy = _read(directory / "forward_equivalence_policy.json")
        if (policy != ia.FORWARD_EQUIVALENCE_POLICY
                or sha(directory / "forward_equivalence_policy.json") != claim["forward_equivalence_policy_sha256"]):
            raise ValueError("Fixed forward-equivalence policy mismatch")
    expected_policy_id = "EXACT-V1" if policy is None else policy["policy_id"]
    if (claim["schema_version"] != schema or claim["classes"] != classes
            or claim["work_package"] != WORK_PACKAGE
            or claim["device"] != "cpu" or claim["precision"] != "fp32"
            or claim["model_identity"] != "provided_model_unverified" or claim["actual_trained_parent_bound"] is not False
            or claim["forward_equivalence_policy_id"] != expected_policy_id
            or claim["plan_sha256"] != sha(directory / "plan.json")
            or claim["inputs_sha256"] != sha(directory / "inputs.npz")
            or report["execution_claim_sha256"] != sha(directory / "execution_claim.json")):
        raise ValueError("Diagnostic execution claim mismatch")
    if (any(claim[k] is not False for k in ("actual_trained_parent_bound", "forward_gate_is_gradient_certificate",
                                          "integration_performed", "attribution_ranking_used"))
            or claim["model_variant"] != ("a0" if branch == "audio" else "v1")):
        raise ValueError("Unverified diagnostic model/scientific contract differs")
    name, mask_name = ("audio", "audio_mask") if branch == "audio" else ("frames", "frame_mask")
    keys = {"labels", name, mask_name} | ({"frame_times_s"} if branch == "visual" else set())
    _bounded_npz(directory / "inputs.npz")
    with np.load(directory / "inputs.npz", allow_pickle=False) as archive:
        if set(archive.files) != keys | {"baseline", "delta"}:
            raise ValueError("Diagnostic input keys differ")
        values = {k: torch.from_numpy(archive[k].copy()) for k in archive.files}
    inputs = {k: values[k] for k in keys}
    x, mask = inputs[name], inputs[mask_name]
    if (sum(v.numel() * v.element_size() for v in inputs.values()) > MAX_INPUT_BYTES
            or x.dtype != torch.float32 or mask.dtype != torch.bool or mask.shape != x.shape[:2]
            or mask.shape[0] != 1 or not mask.any() or not torch.isfinite(x).all()
            or any(v.is_floating_point() and (v.dtype != torch.float32 or not torch.isfinite(v).all()) for v in inputs.values())):
        raise ValueError("Saved input dtype/finite/mask scope differs")
    _context(context, dict(inputs, ids=context["sample_ids"]), classes=classes)
    if branch == "audio":
        duration = context["windows"][0]["end_s"] - context["windows"][0]["start_s"]
        sample_rate = claim["model_sample_rate"]
        prefix = torch.arange(mask.shape[1])[None] < mask.sum(-1)[:, None]
        if (x.ndim != 2 or not _finite_number(sample_rate) or sample_rate <= 0 or not torch.equal(prefix, mask)
                or abs(int(mask.sum()) / sample_rate - duration) > 1e-6):
            raise ValueError("Saved audio path window/sample rate/padding differs")
    else:
        times = inputs["frame_times_s"]
        duration = context["windows"][0]["end_s"] - context["windows"][0]["start_s"]
        if (x.ndim != 5 or x.shape[2] != 3 or times.shape != mask.shape
                or (times[mask][1:] < times[mask][:-1]).any()
                or (times[mask] < 0).any() or (times[mask] > duration).any()):
            raise ValueError("Saved visual path dimensions/timestamps differ")
    valid = mask.view(*mask.shape, *([1] * (x.ndim - 2))).expand_as(x)
    baseline, delta = x.masked_fill(valid, 0), x.masked_fill(~valid, 0)
    if (any(values[k].dtype != torch.float32 or not torch.equal(values[k], v)
            for k, v in {"baseline": baseline, "delta": delta}.items())
            or claim["input_tensor_sha256"] != {k: _tensor_sha(v) for k, v in inputs.items()}
            or claim["baseline_tensor_sha256"] != _tensor_sha(baseline)
            or claim["delta_tensor_sha256"] != _tensor_sha(delta)):
        raise ValueError("Saved original input/baseline/delta identity differs")
    target = classes.index(plan["target_class"])
    if claim["fixed_target_class"] != plan["target_class"] or claim["fixed_target_index"] != target:
        raise ValueError("Fixed target differs")
    for key in ("model_state_sha256", "model_buffers_sha256", "model_computation_sha256",
                "model_implementation_sha256", "source_sha256", "input_attribution_source_sha256",
                "trace_recorder_source_sha256", "window_controls_source_sha256"):
        value = claim[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("Missing source/model fingerprint")
    expected = {"plan.json", "inputs.npz", "execution_claim.json", "report.json"}
    if policy is not None:
        expected.add("forward_equivalence_policy.json")
    forwards, points, probes, gradients = [], [], [], {}

    def forward(index, alpha, kind):
        expected.update({f"forward_{index:03d}.json", f"attempt_{index:03d}.json"})
        record = _read(directory / f"forward_{index:03d}.json")
        if (_read(directory / f"attempt_{index:03d}.json") != dict(index=index, kind=kind, alpha=alpha)
                or record["index"] != index or record["kind"] != kind or record["alpha"] != alpha
                or record["input_tensor_sha256"] != _tensor_sha(baseline + delta * float(alpha))):
            raise ValueError("Saved forward order/path input differs")
        logits = _logits(record, classes, target)
        forwards.append(record)
        return logits, record

    for index, alpha in enumerate(plan["alphas"]):
        first, a = forward(2 * index + 1, alpha, "path_original_eval")
        second, b = forward(2 * index + 2, alpha, "path_differentiable")
        gate, ap, bp = ia._forward_gate(first, second, policy)
        point_file = f"point_{index:03d}.json"
        expected.add(point_file)
        point = _read(directory / point_file)
        derived = dict(index=index, alpha=alpha, original_forward_index=a["index"], differentiable_forward_index=b["index"],
            original_logits=a["logits"], differentiable_logits=b["logits"], original_probabilities=ap[0].tolist(),
            differentiable_probabilities=bp[0].tolist(), forward_equivalence_gate=gate,
            gradient_file=None, gradient_file_sha256=None, gradient_tensor_sha256=None, directional_derivative=None)
        if gate["accepted"]:
            filename = f"gradient_{index:03d}.npy"
            expected.add(filename)
            array = np.load(directory / filename, allow_pickle=False, mmap_mode="r")
            if array.dtype != np.float32 or array.shape != tuple(x.shape):
                raise ValueError("Saved gradient shape/dtype differs")
            gradient = torch.from_numpy(array.copy())
            if gradient.dtype != torch.float32 or gradient.shape != x.shape or not torch.isfinite(gradient).all():
                raise ValueError("Saved raw gradient finite/FP32/shape requirement failed")
            derived.update(gradient_file=filename, gradient_file_sha256=sha(directory / filename),
                gradient_tensor_sha256=_tensor_sha(gradient),
                directional_derivative=float((gradient.double() * delta.double()).sum()))
            gradients[index] = gradient
        if point != derived:
            raise ValueError("Saved directional derivative/point disagrees with raw gradient or forwards")
        points.append(point)
    offset = len(forwards)
    for index, pair in enumerate(plan["finite_differences"]):
        _, left = forward(offset + 2 * index + 1, pair["left_alpha"], "finite_difference_original_left")
        _, right = forward(offset + 2 * index + 2, pair["right_alpha"], "finite_difference_original_right")
        filename = f"finite_difference_{index:03d}.json"
        expected.add(filename)
        numerator = float(right["logits"][target]) - float(left["logits"][target])
        width = float(pair["right_alpha"]) - float(pair["left_alpha"])
        derived = dict(pair, index=index, alpha_midpoint=(pair["left_alpha"] + pair["right_alpha"]) / 2,
            alpha_width=width, left_forward_index=left["index"], right_forward_index=right["index"],
            left_logits=left["logits"], right_logits=right["logits"], target_numerator_float64=numerator,
            finite_difference_quotient=numerator / width)
        if _read(directory / filename) != derived:
            raise ValueError("Saved finite-width secant differs from raw FP32 output subtraction")
        probes.append(derived)
    if set(files) != expected:
        raise ValueError("Unexpected or missing diagnostic files")
    common = ("schema_version", "work_package", "classes", "branch", "context", "fixed_target_class", "fixed_target_index",
              "model_identity", "actual_trained_parent_bound", "precision", "device", "plan_sha256", "inputs_sha256",
              "forward_equivalence_policy_sha256", "original_backbone_frozen", "model_state_sha256", "model_buffers_sha256",
              "model_computation_sha256", "model_implementation_sha256", "source_sha256", "input_attribution_source_sha256",
              "trace_recorder_source_sha256", "window_controls_source_sha256")
    if (any(report[k] != claim[k] for k in common) or report["path_points"] != points
            or report["finite_differences"] != probes or report["total_forward_count"] != len(forwards)
            or claim["planned_forward_count"] != len(forwards) or report["computed_gradient_count"] != len(gradients)
            or report["status"] != _status(points)
            or any(report[k] is not False for k in ("integration_performed", "completeness_acceptance_assessed",
                "attribution_ranking_used", "faithful_explanation_established", "forward_gate_is_gradient_certificate"))
            or report["numerical_quality_status"] != "not_assessed_path_diagnostic_only"
            or report["finite_difference_scope"] != FD_SCOPE or report["float64_scope"] != FLOAT64_SCOPE
            or report["verification_scope"] != VERIFY_SCOPE):
        raise ValueError("Saved diagnostic report/claim/scientific scope mismatch")
    if (any(sha(directory / k) != v for k, v in files.items())
            or sha(directory / "manifest.json") != manifest_sha
            or set(files) | {"manifest.json"} != {p.name for p in directory.iterdir()}):
        # Recheck hashes/inventory after tensor decoding to catch concurrent drift.
        raise ValueError("Diagnostic bytes changed during verification")
    return dict(report=report, tensors={"inputs.npz": values, "gradients": gradients})
