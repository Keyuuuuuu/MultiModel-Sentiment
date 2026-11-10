"""Five-forward, integer-window power8 interventions on unverified CPU inputs.

This low-level executor authenticates no parent, numerical quality, source
generation chronology or pilot admission. A separate binding executor must
establish those identities. Original manual control semantics are untouched.
"""
import hashlib
import inspect
import math
from pathlib import Path
import random
import time
import zipfile

import numpy as np
import torch

from . import ig_path_diagnostic as diagnostic
from . import input_attribution as ia
from . import power8_ranked_window_plan as planner
from .trace_recorder import IEMOCAP_AUDIO_ONLY_CONTRACT, _context, _contract_context, _raw, canonical, sha
from .window_controls import _write


WORK_PACKAGE = "IEMOCAP-POWER8-CONTROLS-001"
CLASSES = ["ang", "hap", "neu", "sad"]
ROLES = ["target", "low", "random"]
MAX_INPUT_BYTES = 64 * 1024 * 1024
MAX_OUTPUT_BYTES = 128 * 1024 * 1024
POLICY_PATH = Path(__file__).resolve().parents[2] / "configs/interpretability_iemocap_pilot_v2.json"


def _tensor_identity(tensors):
    return {k: dict(dtype=str(v.dtype), shape=list(v.shape), sha256=diagnostic._tensor_sha(v)) for k, v in tensors.items()}


def _validate(batch, context, derived, policy):
    if context.get("partition") not in {"train", "val"}:
        raise ValueError("Power8 controls refuse test before reading inputs")
    if context.get("origin") not in {"synthetic_fixture", "provided_model_unverified"}:
        raise ValueError("Only explicit synthetic or provided-unverified inputs are supported by the raw executor")
    _contract_context(context, IEMOCAP_AUDIO_ONLY_CONTRACT)
    if set(batch) != {"ids", "labels", "audio", "audio_mask"} or _context(context, batch, classes=CLASSES) != 1:
        raise ValueError("One fixed A000 audio sample required")
    audio, mask, labels = batch["audio"], batch["audio_mask"], batch["labels"]
    if (any(v.device.type != "cpu" for v in (audio, mask, labels)) or audio.dtype != torch.float32
            or labels.dtype != torch.int64 or mask.dtype != torch.bool or audio.ndim != 2
            or mask.shape != audio.shape or not mask.any() or not torch.isfinite(audio).all()):
        raise ValueError("Finite FP32 CPU waveform, int64 label and aligned boolean mask required")
    valid = int(mask.sum())
    if not torch.equal(mask, torch.arange(mask.shape[1])[None] < valid):
        raise ValueError("Contiguous valid prefix with right padding required")
    duration = context["windows"][0]["end_s"] - context["windows"][0]["start_s"]
    if abs(valid / 16000 - duration) > 1e-6:
        raise ValueError("Exact 16kHz prepared input window required")
    expected = dict(work_package=planner.WORK_PACKAGE, policy_sha256=planner.POLICY_SHA256, classes=CLASSES,
        dataset="iemocap", protocol_id=IEMOCAP_AUDIO_ONLY_CONTRACT["protocol_id"], sample_id=batch["ids"][0],
        input_modalities=["audio"], eligible_as_paired_AV_parent=False, fixed_target_class=CLASSES[int(labels[0])],
        fixed_target_index=int(labels[0]), attribution_driven=True, manual_controls_compatible=False,
        method="reparameterized_integrated_gradients", parameterization="alpha_equals_t_power", power=8,
        attribution_component_dtype="float64", selection_policy=policy["windows"]["selection_policy"],
        sample_rate=16000, block_size_samples=3200, valid_input_samples=valid,
        authoritative_coordinates="half_open_integer_sample_indices")
    if (any(derived.get(k) != v for k, v in expected.items())
            or derived.get("status") not in {"derived_direct_unverified", "derived_registered_numerically_qualified"}
            or derived.get("selection_order") != ROLES):
        raise ValueError("Derived power8 truth-target integer-window plan required")
    source = planner._identity(derived.get("source_identity"), policy)
    if (derived.get("source_identity_sha256") != hashlib.sha256(canonical(source)).hexdigest()
            or source["input_audio_sha256"] != diagnostic._tensor_sha(audio)
            or source["input_mask_sha256"] != diagnostic._tensor_sha(mask)):
        raise ValueError("Derived plan source identity differs from original input bytes")
    windows = derived.get("selected_windows")
    if not isinstance(windows, dict) or set(windows) != set(ROLES):
        raise ValueError("Exactly target, low and random windows required")
    intervals = []
    for role in ROLES:
        window = windows[role]
        left, right = window.get("start_sample"), window.get("end_sample_exclusive")
        if (type(left) is not int or type(right) is not int or not 0 <= left < right <= valid
                or right - left != 3200 or left % 3200 or window.get("block_index") != left // 3200
                or window.get("valid_sample_count") != 3200
                or window.get("start_s") != left / 16000 or window.get("end_s") != right / 16000):
            raise ValueError("Equal 3200-point integer half-open complete blocks required")
        intervals.append((left, right))
    if any(max(a, c) < min(b, d) for i, (a, b) in enumerate(intervals) for c, d in intervals[i + 1:]):
        raise ValueError("Target, low and random windows must not overlap")
    return dict(zip(ROLES, intervals))


def _effects(observations, target):
    original = observations[0]
    edits = {o["condition"]: o for o in observations[2:]}
    logits = {role: float(original["logits"][target]) - float(edits[role]["logits"][target]) for role in ROLES}
    pp = {role: (float(original["probabilities"][target]) - float(edits[role]["probabilities"][target])) * 100 for role in ROLES}
    return dict(logit_drop=logits, probability_drop_pp=pp,
        target_minus_random_logit_drop=logits["target"] - logits["random"],
        target_minus_low_logit_drop=logits["target"] - logits["low"],
        target_minus_random_probability_drop_pp=pp["target"] - pp["random"],
        target_minus_low_probability_drop_pp=pp["target"] - pp["low"])


def _source_identity(model, check):
    identity = diagnostic._source_identity(model, check)
    identity["diagnostic_source_sha256"] = identity.pop("source_sha256")
    identity.update(source_sha256=sha(__file__), planner_source_sha256=sha(planner.__file__))
    return identity


def _hook_identity(hook):
    if hook is None:
        return None
    try:
        implementation = inspect.getsourcefile(hook)
    except TypeError:
        implementation = None
    return dict(module=getattr(hook, "__module__", None), name=getattr(hook, "__qualname__", type(hook).__qualname__),
                implementation_sha256=None if implementation is None else sha(implementation))


def _bounded_conditions(path):
    # Fifteen numeric arrays (three inputs in each of five conditions) exceed
    # the diagnostic input reader's deliberately smaller member count.
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if (len(members) > 15 or len({m.filename for m in members}) != len(members)
                or sum(m.file_size for m in members) > MAX_OUTPUT_BYTES):
            raise ValueError("Condition input archive exceeds finite byte/member bound")
        for member in members:
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError("Unsupported condition NPY header")
                size = math.prod(shape) * dtype.itemsize
                if dtype.hasobject or size > MAX_OUTPUT_BYTES or size != member.file_size - stream.tell():
                    raise ValueError("Condition input NPY shape/dtype/byte count differs")


def run_power8_controls(model, batch, context, derived_plan, directory, *, reference_logits,
                        synthetic_engineering=False, provided_model_unverified=False, max_seconds=120, on_model_ready=None,
                        before_forward=None, after_forward=None):
    """Original/clone then three edits, at most five CPU FP32 forwards.

    Exactly one explicit unverified mode is mandatory. Neither mode authenticates
    a trained parent. reference_logits remain caller-supplied values here.
    Optional on_model_ready(model), before_forward(condition,index) and
    after_forward(condition,index,logits_clone) hooks add zero model calls.
    A binding layer can use them to seal execution events separately.
    Mask, labels and all unselected waveform bytes remain unchanged. Selected
    normalized input samples become zero without any renormalization.
    """
    started = time.monotonic()
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError("Power8 control directories cannot be reused")
    if context.get("partition") not in {"train", "val"}:
        raise ValueError("Power8 controls refuse test before reading inputs")
    if (type(synthetic_engineering) is not bool or type(provided_model_unverified) is not bool
            or synthetic_engineering == provided_model_unverified
            or context.get("origin") != ("synthetic_fixture" if synthetic_engineering else "provided_model_unverified")):
        raise ValueError("One explicit synthetic_engineering or provided_model_unverified mode matching origin required; raw parent admission unsupported")
    if type(max_seconds) not in (int, float) or not math.isfinite(max_seconds) or not 0 < max_seconds <= 120:
        raise ValueError("Finite cooperative CPU deadline at most 120 seconds required")
    if any(h is not None and not callable(h) for h in (on_model_ready, before_forward, after_forward)):
        raise ValueError("Instrumentation hooks must be callable")
    policy = planner._policy(POLICY_PATH)
    intervals = _validate(batch, context, derived_plan, policy)
    tensors = {k: v for k, v in batch.items() if isinstance(v, torch.Tensor)}
    size = sum(v.numel() * v.element_size() for v in tensors.values())
    if size > MAX_INPUT_BYTES or 6 * size + 1024 * 1024 > MAX_OUTPUT_BYTES:
        raise ValueError("Input or pre-estimated condition-output byte bound exceeded")
    model_tensors = list(model.parameters()) + list(model.buffers())
    if (not list(model.parameters()) or getattr(model, "variant", None) != "a0" or getattr(model, "sample_rate", None) != 16000
            or any(v.device.type != "cpu" or v.is_complex() or (v.is_floating_point() and v.dtype != torch.float32) for v in model_tensors)):
        raise ValueError("One parameterized FP32 CPU A0 model required")
    if (not isinstance(reference_logits, torch.Tensor) or reference_logits.dtype != torch.float32
            or reference_logits.device.type != "cpu" or reference_logits.shape != (1, 4)
            or not torch.isfinite(reference_logits).all()):
        raise ValueError("Caller reference logits must be finite FP32 CPU [1,4]")

    def check():
        if time.monotonic() - started >= max_seconds:
            raise TimeoutError("Original cooperative power8 control deadline exceeded")

    directory.mkdir(parents=True, exist_ok=False)
    snapshot, observations, conditions = None, [], {}
    numpy_rng, python_rng, torch_rng = np.random.get_state(), random.getstate(), torch.random.get_rng_state().clone()
    frozen_present, frozen = hasattr(model, "backbone_frozen"), getattr(model, "backbone_frozen", None)
    try:
        identity = _source_identity(model, check)
        with torch.inference_mode(False):
            snapshot = diagnostic._snapshot_model(model)
            inputs = {k: v.detach().clone() if isinstance(v, torch.Tensor) else list(v) for k, v in batch.items()}
            reference = reference_logits.detach().clone()
        _write(directory / "derived_plan.json", derived_plan)
        (directory / "policy.json").write_bytes(POLICY_PATH.read_bytes())
        ia._save_npz(directory / "inputs.npz", {**tensors, "reference_logits": reference})
        claim = dict(schema_version=2, work_package=WORK_PACKAGE, class_contract=IEMOCAP_AUDIO_ONLY_CONTRACT, classes=CLASSES,
            context=context, branch="audio", model_identity="provided_model_unverified", synthetic_engineering=synthetic_engineering,
            actual_trained_parent_bound=False, source_generation_verified=False, two_stage_chronology_verified=False,
            cohort_membership_verified=False, pilot_execution_admitted=False, precision="fp32", device="cpu",
            derived_plan_sha256=sha(directory / "derived_plan.json"), policy_sha256=sha(directory / "policy.json"),
            inputs_sha256=sha(directory / "inputs.npz"), input_tensor_identity=_tensor_identity(tensors),
            reference_logits_tensor_sha256=diagnostic._tensor_sha(reference), reference_identity="caller_supplied_unverified",
            fixed_target_class=derived_plan["fixed_target_class"], fixed_target_index=derived_plan["fixed_target_index"],
            original_backbone_frozen=frozen, original_training_flags=[dict(name=n, training=m.training) for n, m in model.named_modules()],
            parameter_requires_grad=[dict(name=n, requires_grad=p.requires_grad) for n, p in model.named_parameters()],
            intervention_domain="post_preprocessing_normalized_model_input", replacement=0, renormalize_after_edit=False,
            integer_intervals={r: list(v) for r, v in intervals.items()}, maximum_model_forwards=5,
            max_seconds=max_seconds, max_input_bytes=MAX_INPUT_BYTES, max_output_bytes=MAX_OUTPUT_BYTES,
            deadline_kind="cooperative_checks_not_native_operator_interrupt", instrumentation_hooks=dict(
                on_model_ready=_hook_identity(on_model_ready), before_forward=_hook_identity(before_forward),
                after_forward=_hook_identity(after_forward)), **identity)
        _write(directory / "execution_claim.json", claim)
        if on_model_ready is not None:
            on_model_ready(model)
            check()

        def forward(condition):
            check()
            current = {k: v.detach().clone() if isinstance(v, torch.Tensor) else list(v) for k, v in inputs.items()}
            if condition in intervals:
                left, right = intervals[condition]
                current["audio"][:, left:right] = 0
            actual = {k: v for k, v in current.items() if isinstance(v, torch.Tensor)}
            actual_identity = _tensor_identity(actual)
            index = len(observations) + 1
            _write(directory / f"attempt_{index:02d}.json", dict(index=index, condition=condition, input_tensor_identity=actual_identity))
            if before_forward is not None:
                before_forward(condition, index)
            check()
            if provided_model_unverified and torch.get_num_threads() != 1:
                raise ValueError("Provided-model controls require one CPU thread before every actual forward")
            with torch.autocast("cpu", enabled=False):
                logits = model(current)["logits"]
            if _tensor_identity(actual) != actual_identity:
                raise ValueError("Model mutated its selected or nonselected input/mask/labels")
            if logits.dtype != torch.float32 or logits.shape != (1, 4) or not torch.isfinite(logits).all():
                raise ValueError("Finite FP32 four-class logits required")
            logits = logits.detach().clone()
            if after_forward is not None:
                after_forward(condition, index, logits.detach().clone())
                check()
            record = dict(index=index, condition=condition, logits=logits[0].tolist(), probabilities=logits.softmax(-1)[0].tolist(),
                fixed_target_class=claim["fixed_target_class"], fixed_target_index=claim["fixed_target_index"],
                altered_valid_samples=3200 if condition in intervals else 0, input_tensor_identity=actual_identity)
            observations.append(record)
            conditions.update({f"{condition}__{k}": v.detach().clone() for k, v in actual.items()})
            _write(directory / f"observation_{index:02d}.json", record)
            check()
            return logits

        for module, *_ in snapshot[0]:
            module.training = False
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            original = forward("original")
            clone = forward("identity_clone")
            reference_exact = _raw(original) == _raw(reference)
            clone_exact = _raw(original) == _raw(clone)
            if reference_exact and clone_exact:
                for role in ROLES:
                    forward(role)
        if not diagnostic._unchanged(snapshot):
            raise ValueError("Model parameters, buffers, requires_grad or existing gradients changed")
        diagnostic._restore(snapshot, model, frozen_present, frozen)
        if _source_identity(model, check) != identity or sha(POLICY_PATH) != planner.POLICY_SHA256:
            raise ValueError("Model/source/policy fingerprint drift")
        ia._save_npz(directory / "condition_inputs.npz", conditions)
        effects = _effects(observations, claim["fixed_target_index"]) if reference_exact and clone_exact else None
        report = dict(schema_version=2, work_package=WORK_PACKAGE, class_contract=IEMOCAP_AUDIO_ONLY_CONTRACT, classes=CLASSES,
            context=context, model_identity="provided_model_unverified", synthetic_engineering=synthetic_engineering, actual_trained_parent_bound=False,
            status="complete" if effects is not None else ("inconclusive_reference_drift" if not reference_exact else "inconclusive_clone_drift"),
            derived_plan_sha256=claim["derived_plan_sha256"], execution_claim_sha256=sha(directory / "execution_claim.json"),
            fixed_target_class=claim["fixed_target_class"], fixed_target_index=claim["fixed_target_index"],
            reference_exact=reference_exact, clone_exact=clone_exact, total_forward_count=len(observations),
            observations=observations, effects=effects, precision="fp32", device="cpu", masks_and_nonselected_bytes_preserved=True,
            replacement=0, renormalize_after_edit=False, attribution_driven=True, manual_controls_compatible=False,
            source_generation_verified=False, two_stage_chronology_verified=False, cohort_membership_verified=False,
            pilot_execution_admitted=False, ranking_eligibility_promoted=False, explanation_faithfulness_verified=False,
            human_emotion_causality_verified=False, test_or_fit_performed=False, comparisons_are_descriptive=True,
            reference_identity="caller_supplied_unverified", verification_scope="saved_engineering_inputs_outputs_effects_not_parent_or_chronology_authentication",
            **identity)
        check()
        _write(directory / "report.json", report)
        if sum(p.stat().st_size for p in directory.iterdir()) > MAX_OUTPUT_BYTES:
            raise ValueError("Actual output byte bound exceeded")
        _write(directory / "manifest.json", dict(schema_version=1, files_sha256={p.name: sha(p) for p in sorted(directory.iterdir()) if p.is_file()}))
        result = verify_power8_controls(directory)
        check()
        if _source_identity(model, check) != identity:
            raise ValueError("Final model/source fingerprint drift")
        return result
    except BaseException as error:
        if not (directory / "failure.json").exists():
            _write(directory / "failure.json", dict(error_type=type(error).__name__, message=str(error),
                completed_conditions=[r["condition"] for r in observations], retry_same_directory_allowed=False))
        raise
    finally:
        if snapshot is not None:
            diagnostic._restore(snapshot, model, frozen_present, frozen)
        np.random.set_state(numpy_rng)
        random.setstate(python_rng)
        torch.random.set_rng_state(torch_rng)


def verify_power8_controls(directory):
    """Read-only exact input/edit/effect arithmetic; no model or parent reload."""
    directory = Path(directory)
    if (directory / "failure.json").exists():
        raise ValueError("Failed power8 control directory cannot be consumed")
    read = diagnostic._read
    claim, derived, report = read(directory / "execution_claim.json"), read(directory / "derived_plan.json"), read(directory / "report.json")
    if claim.get("work_package") != WORK_PACKAGE or report.get("work_package") != WORK_PACKAGE:
        raise ValueError("Unsupported power8 control package")
    if claim.get("context", {}).get("partition") not in {"train", "val"} or report.get("context", {}).get("partition") not in {"train", "val"}:
        raise ValueError("Power8 control reader refuses test before tensor decoding")
    manifest_sha = sha(directory / "manifest.json")
    manifest = read(directory / "manifest.json")
    files = manifest["files_sha256"]
    actual = list(directory.iterdir())
    if (manifest.get("schema_version") != 1 or any(not p.is_file() or p.is_symlink() for p in actual)
            or set(files) != {p.name for p in actual} - {"manifest.json"}
            or any(Path(k).name != k or sha(directory / k) != v for k, v in files.items())
            or sum(p.stat().st_size for p in actual) > MAX_OUTPUT_BYTES
            or sha(directory / "policy.json") != planner.POLICY_SHA256):
        raise ValueError("Exact control inventory/SHA/policy/byte bound differs")
    policy = read(directory / "policy.json")
    diagnostic._bounded_npz(directory / "inputs.npz")
    with np.load(directory / "inputs.npz", allow_pickle=False) as archive:
        if set(archive.files) != {"audio", "audio_mask", "labels", "reference_logits"}:
            raise ValueError("Saved input keys differ")
        values = {k: torch.from_numpy(archive[k].copy()) for k in archive.files}
    inputs = {k: v for k, v in values.items() if k != "reference_logits"}
    batch = dict(inputs, ids=claim["context"]["sample_ids"])
    intervals = _validate(batch, claim["context"], derived, policy)
    reference = values["reference_logits"]
    if (reference.dtype != torch.float32 or reference.shape != (1, 4) or not torch.isfinite(reference).all()
            or claim["reference_logits_tensor_sha256"] != diagnostic._tensor_sha(reference)
            or claim["input_tensor_identity"] != _tensor_identity(inputs)
            or claim["inputs_sha256"] != sha(directory / "inputs.npz")
            or claim["derived_plan_sha256"] != sha(directory / "derived_plan.json")
            or claim["policy_sha256"] != planner.POLICY_SHA256
            or claim["integer_intervals"] != {r: list(v) for r, v in intervals.items()}
            or report["execution_claim_sha256"] != sha(directory / "execution_claim.json")):
        raise ValueError("Saved input/reference/plan/interval claim differs")
    _bounded_conditions(directory / "condition_inputs.npz")
    with np.load(directory / "condition_inputs.npz", allow_pickle=False) as archive:
        conditions = {k: torch.from_numpy(archive[k].copy()) for k in archive.files}
    observations = report["observations"]
    if len(observations) not in {2, 5}:
        raise ValueError("Only original+clone or all five fixed conditions supported")
    names = ["original", "identity_clone"] + (ROLES if len(observations) == 5 else [])
    expected = {"derived_plan.json", "policy.json", "inputs.npz", "condition_inputs.npz", "execution_claim.json", "report.json"}
    if set(conditions) != {f"{c}__{k}" for c in names for k in inputs}:
        raise ValueError("Condition input inventory differs")
    for index, (name, observation) in enumerate(zip(names, observations), 1):
        expected.update({f"attempt_{index:02d}.json", f"observation_{index:02d}.json"})
        current = {k: v.clone() for k, v in inputs.items()}
        if name in intervals:
            left, right = intervals[name]
            current["audio"][:, left:right] = 0
        saved = {k: conditions[f"{name}__{k}"] for k in inputs}
        if any(saved[k].dtype != v.dtype or saved[k].shape != v.shape or _raw(saved[k]) != _raw(v) for k, v in current.items()):
            raise ValueError("Selected zero edit or preserved nonselected/mask/label bytes differ")
        identity = _tensor_identity(current)
        if (read(directory / f"attempt_{index:02d}.json") != dict(index=index, condition=name, input_tensor_identity=identity)
                or read(directory / f"observation_{index:02d}.json") != observation
                or observation["index"] != index or observation["condition"] != name
                or observation["input_tensor_identity"] != identity or observation["fixed_target_index"] != claim["fixed_target_index"]
                or observation["fixed_target_class"] != claim["fixed_target_class"]
                or observation["altered_valid_samples"] != (3200 if name in intervals else 0)):
            raise ValueError("Saved condition/order/target/input evidence differs")
        logits = torch.tensor(observation["logits"], dtype=torch.float32)[None]
        if (logits.shape != (1, 4) or not torch.isfinite(logits).all() or logits[0].tolist() != observation["logits"]
                or logits.softmax(-1)[0].tolist() != observation["probabilities"]):
            raise ValueError("Saved finite FP32 logits/probabilities differ")
    original = torch.tensor(observations[0]["logits"], dtype=torch.float32)[None]
    clone = torch.tensor(observations[1]["logits"], dtype=torch.float32)[None]
    exact, repeat = _raw(original) == _raw(reference), _raw(original) == _raw(clone)
    effects = _effects(observations, claim["fixed_target_index"]) if exact and repeat and len(observations) == 5 else None
    expected_status = "complete" if effects is not None else ("inconclusive_reference_drift" if not exact else "inconclusive_clone_drift")
    if (set(files) != expected or (exact and repeat) != (len(observations) == 5)
            or claim["fixed_target_class"] != derived["fixed_target_class"] or claim["fixed_target_index"] != derived["fixed_target_index"]
            or report["reference_exact"] is not exact or report["clone_exact"] is not repeat
            or report["effects"] != effects or report["status"] != expected_status or report["total_forward_count"] != len(observations)):
        raise ValueError("Reference/clone gate or recomputed effects/status differ")
    for key in ("schema_version", "work_package", "class_contract", "classes", "context", "model_identity", "synthetic_engineering",
                "actual_trained_parent_bound", "derived_plan_sha256", "fixed_target_class", "fixed_target_index", "precision", "device",
                "source_sha256", "diagnostic_source_sha256", "planner_source_sha256", "input_attribution_source_sha256",
                "trace_recorder_source_sha256", "window_controls_source_sha256", "model_state_sha256", "model_buffers_sha256",
                "model_computation_sha256", "model_implementation_sha256", "reference_identity", "source_generation_verified",
                "two_stage_chronology_verified", "cohort_membership_verified", "pilot_execution_admitted"):
        if claim[key] != report[key]:
            raise ValueError("Saved source/model/engineering claim differs")
    if (claim["class_contract"] != IEMOCAP_AUDIO_ONLY_CONTRACT or claim["classes"] != CLASSES or claim["schema_version"] != 2
            or claim["model_identity"] != "provided_model_unverified" or type(claim["synthetic_engineering"]) is not bool
            or claim["context"].get("origin") != ("synthetic_fixture" if claim["synthetic_engineering"] else "provided_model_unverified")
            or claim["precision"] != "fp32" or claim["device"] != "cpu" or claim["maximum_model_forwards"] != 5
            or claim["replacement"] != 0 or claim["renormalize_after_edit"] is not False
            or any(report[k] is not False for k in ("actual_trained_parent_bound", "source_generation_verified", "two_stage_chronology_verified",
                "cohort_membership_verified", "pilot_execution_admitted", "ranking_eligibility_promoted", "explanation_faithfulness_verified",
                "human_emotion_causality_verified", "test_or_fit_performed", "manual_controls_compatible", "renormalize_after_edit"))
            or report["masks_and_nonselected_bytes_preserved"] is not True or report["attribution_driven"] is not True
            or report["replacement"] != 0 or report["comparisons_are_descriptive"] is not True
            or report["reference_identity"] != "caller_supplied_unverified"
            or report["verification_scope"] != "saved_engineering_inputs_outputs_effects_not_parent_or_chronology_authentication"):
        raise ValueError("Engineering scope/CPU/domain/scientific flags differ")
    for key in ("source_sha256", "diagnostic_source_sha256", "planner_source_sha256", "input_attribution_source_sha256",
                "trace_recorder_source_sha256", "window_controls_source_sha256", "model_state_sha256", "model_buffers_sha256",
                "model_computation_sha256", "model_implementation_sha256"):
        if not planner._hex(claim[key]):
            raise ValueError("Missing source/model fingerprint")
    if (sha(directory / "manifest.json") != manifest_sha or any(sha(directory / k) != v for k, v in files.items())
            or {p.name for p in directory.iterdir()} != set(files) | {"manifest.json"}):
        raise ValueError("Control bytes changed during verification")
    return dict(report=report, tensors={"inputs.npz": values, "condition_inputs.npz": conditions, "reference_logits": reference})
