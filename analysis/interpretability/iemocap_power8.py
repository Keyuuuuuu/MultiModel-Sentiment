"""Registered A000 FP64 power8 evidence, separate from quality admission.

Each directory represents a new execution, never a promotion of standalone raw
results. Readback validates frozen evidence without model or original media I/O.
The preclaim anchor records execution order; it is not an independent clock or
proof that historical evidence/development outputs were unseen.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import time

import torch

from avemotion.models import build_model
from . import capture_iemocap_audio as adapter
from . import iemocap_attribution as registered
from . import reparameterized_ig as power8
from .trace_recorder import IEMOCAP_AUDIO_ONLY_CONTRACT, sha
from .window_controls import _write


WORK_PACKAGE = "IEMOCAP-POWER8-ATTRIBUTION-001"
REFERENCE_FILES = registered.REFERENCE_FILES
POLICY_PATH = Path(__file__).resolve().parents[2] / "configs/interpretability_forward_equivalence_v1.json"
POLICY_SHA256 = "eb12e43908c2f30f9502b2adb649ea556fc1826fbfb89262fed96c69d27c6d3d"
ANCHOR = "registered_power8_claim_sha256"


def _sources():
    return dict(wrapper=sha(__file__), power8=sha(power8.__file__),
        diagnostic=sha(power8.diagnostic.__file__), input_attribution=sha(power8.ia.__file__),
        attribution_binding=sha(registered.__file__), adapter=sha(adapter.__file__),
        models=sha(adapter.model_source.__file__), datasets=sha(adapter.dataset_source.__file__),
        trace_recorder=sha(adapter.trace_source.__file__), window_controls=sha(power8.diagnostic._write.__code__.co_filename))


def _metadata_scope(directory):
    """JSON-only scope check before snapshots, NPZ decoding or model loading."""
    claim = registered._read(Path(directory) / "execution_claim.json")
    trace = registered._read(Path(directory) / "trace/trace.json")
    report = registered._read(Path(directory) / "report.json")
    context = trace["context"]
    adapter._scope(claim["fold"], claim["partition"], claim["sample_id"], 120)
    if (context.get("partition") not in {"train", "val"} or report.get("partition") not in {"train", "val"}
            or any(report.get(k) != claim[k] for k in ("fold", "partition", "sample_id"))
            or context.get("fold") != claim["fold"] or context.get("partition") != claim["partition"]
            or context.get("sample_ids") != [claim["sample_id"]] or report.get("schema_version") != 2
            or report.get("classes") != adapter.CLASSES or report.get("dataset") != "iemocap"
            or report.get("protocol_id") != adapter.PROTOCOL or report.get("input_modalities") != ["audio"]
            or report.get("eligible_as_paired_AV_parent") is not False or trace.get("schema_version") != 2
            or trace.get("branch") != "audio" or trace.get("variant") != "a0"
            or trace.get("class_contract") != IEMOCAP_AUDIO_ONLY_CONTRACT
            or trace.get("classes") != adapter.CLASSES or context.get("dataset") != "iemocap"
            or context.get("protocol_id") != adapter.PROTOCOL or context.get("input_modalities") != ["audio"]
            or context.get("eligible_as_paired_AV_parent") is not False):
        raise ValueError("Reference must retain exact train/val four-class standalone A000 scope")
    return claim, trace


def preflight_iemocap_power8(directory):
    """JSON-only new-outer and nested train/val scope; no SHA/NPZ/model I/O."""
    directory = Path(directory)
    required = ("execution_claim.json", "plan.json", "report.json", "registration_claim.json", "run_claim.json",
                "prepared_binding.json", "manifest.json", "attribution/execution_claim.json", "attribution/plan.json",
                "attribution/report.json", "reference_evidence/execution_claim.json", "reference_evidence/report.json",
                "reference_evidence/trace/trace.json")
    if (directory / "failure.json").exists():
        raise ValueError("Failed registered power8 directory cannot be consumed")
    if any(not (directory / name).is_file() for name in required):
        raise ValueError("unsupported_new_outer: newly executed power8 registration evidence is required")
    read = registered._read
    claim, report, plan = read(directory / "execution_claim.json"), read(directory / "report.json"), read(directory / "plan.json")
    if claim.get("work_package") != WORK_PACKAGE or report.get("work_package") != WORK_PACKAGE:
        raise ValueError("unsupported_new_outer: standalone or other adapters cannot be promoted")
    for item in (claim, report):
        adapter._scope(item.get("fold"), item.get("partition"), item.get("sample_id"), 120)
        if (item.get("schema_version") != 2 or item.get("class_contract") != IEMOCAP_AUDIO_ONLY_CONTRACT
                or item.get("classes") != adapter.CLASSES or item.get("dataset") != "iemocap"
                or item.get("protocol_id") != adapter.PROTOCOL or item.get("input_modalities") != ["audio"]
                or item.get("eligible_as_paired_AV_parent") is not False):
            raise ValueError("Outer JSON scope must be exact four-class A000 standalone audio")
    raw_claim, raw_plan = read(directory / "attribution/execution_claim.json"), read(directory / "attribution/plan.json")
    raw_report, registration = read(directory / "attribution/report.json"), read(directory / "registration_claim.json")
    _, trace = _metadata_scope(directory / "reference_evidence")
    context = trace["context"]
    for item in (raw_claim, raw_report):
        rc = item.get("context", {})
        ids = rc.get("sample_ids")
        if not isinstance(ids, list) or len(ids) != 1:
            raise ValueError("Exactly one raw train/val JSON sample required")
        adapter._scope(rc.get("fold"), rc.get("partition"), ids[0], 120)
        if (item.get("schema_version") != 2 or item.get("classes") != adapter.CLASSES or item.get("branch") != "audio"
                or rc.get("dataset") != "iemocap" or rc.get("protocol_id") != adapter.PROTOCOL
                or rc.get("input_modalities") != ["audio"] or rc.get("eligible_as_paired_AV_parent") is not False
                or any(rc.get(k) != context[k] for k in ("fold", "partition", "sample_ids"))):
            raise ValueError("Raw JSON must retain the same train/val A000 identity")
    if raw_claim.get("class_contract") != IEMOCAP_AUDIO_ONLY_CONTRACT:
        raise ValueError("Raw class contract differs")
    adapter._scope(registration.get("fold"), registration.get("partition"), registration.get("sample_id"), 120)
    if (any(item.get(k) != context[k] for item in (claim, report, registration) for k in ("fold", "partition"))
            or any(item.get("sample_id") != context["sample_ids"][0] for item in (claim, report, registration))
            or plan != raw_plan):
        raise ValueError("Nested JSON fold/partition/sample/plan identities differ")
    power8._plan(plan, "audio", context, adapter.CLASSES)
    if (any(item.get("fixed_target_class") != plan["target_class"]
            or item.get("fixed_target_index") != adapter.CLASSES.index(plan["target_class"])
            for item in (report, raw_claim, raw_report, registration))):
        raise ValueError("Nested fixed target JSON identities differ")
    return dict(claim=claim, report=report, plan=plan, raw_claim=raw_claim, raw_plan=raw_plan)


def _registration(binding, reference_hashes, reference, sources, model_identity, input_identity, target):
    # No current N/plan ID, timestamp, nonce, output directory or absolute path.
    # All three predeclared grid members therefore share the identical anchor.
    context = reference["trace"]["context"]
    return dict(schema_version=1, work_package=WORK_PACKAGE, dataset="iemocap", protocol_id=adapter.PROTOCOL,
        classes=adapter.CLASSES, class_contract=IEMOCAP_AUDIO_ONLY_CONTRACT, input_modalities=["audio"],
        eligible_as_paired_AV_parent=False, parent_binding_identity={k: binding[k] for k in (
            "dataset", "classes", "protocol", "experiment_id", "run_id", "fold", "seed", "synthetic", "eligible_as_paired_AV_parent",
            "manifest_sha256", "split_sha256", "checkpoint_sha256", "config_sha256", "validation_job_sha256",
            "validation_result_sha256", "operation_terminal_sha256")},
        parent_completion_contract=reference["adapter_report"]["parent_completion_contract"],
        reference_evidence_sha256=reference_hashes, identities=reference["adapter_report"]["identities"],
        fold=context["fold"], partition=context["partition"], sample_id=context["sample_ids"][0],
        fixed_target_class=target, fixed_target_index=adapter.CLASSES.index(target), target_policy="reference_and_prepared_truth_label",
        input_tensor_identity=input_identity, execution_source_sha256=sources, model_identity_sha256=model_identity,
        method=power8.METHOD, parameterization=power8.PARAMETERIZATION, power=8, grid_steps=[32, 64, 128],
        quadrature="trapezoid_in_t", device="cpu", model_gradient_precision="fp32", accumulation_precision="fp64",
        forward_equivalence_policy_sha256=POLICY_SHA256,
        origin="verified_synthetic_registered_parent" if binding["synthetic"] else "verified_registered_parent",
        synthetic=binding["synthetic"], actual_trained_parent_bound=not binding["synthetic"],
        anchor_scope="execution_order_and_frozen_source_binding_not_independent_historical_time_proof",
        policy_preceded_historical_outputs_proven=False, numerical_quality_accepted=False, ranking_eligible=False)


def _identity_from_claim(raw_claim):
    return {key: raw_claim[key] for key in ("model_state_sha256", "model_buffers_sha256", "model_computation_sha256",
        "model_implementation_sha256", "source_sha256", "diagnostic_source_sha256", "input_attribution_source_sha256",
        "trace_recorder_source_sha256", "window_controls_source_sha256")}


def run_iemocap_power8(binding, manifest, splits, *, fold, partition, sample_id, reference_directory,
                       plan, directory, prepared_locator=None, max_seconds=120, model_factory=build_model,
                       on_model_ready=None):
    """Execute one newly registered N32/64/128 truth-target run on CPU only.

    The exact original reference comparison consumes saved alpha1 logits and
    adds zero model calls. Success only makes candidate bytes available for
    separate numerical assessment. No quality/ranking/pilot admission follows.
    """
    adapter._scope(fold, partition, sample_id, max_seconds)
    if binding.get("fold") != fold:
        raise ValueError("Requested fold differs from registered parent before any model call")
    directory, reference_directory = Path(directory), Path(reference_directory)
    if directory.exists():
        raise FileExistsError("Registered power8 directories cannot be reused")
    output, reference_path = directory.resolve(), reference_directory.resolve()
    if output.is_relative_to(reference_path) or reference_path.is_relative_to(output):
        raise ValueError("Reference and new execution directories must not contain one another")
    if (plan.get("partition") != partition or plan.get("branch") != "audio"
            or plan.get("sample_id") != sample_id or plan.get("target_class") not in adapter.CLASSES):
        raise ValueError("Fixed standalone A000 truth-target plan required")
    synthetic = model_factory is not build_model
    if binding.get("synthetic") is not synthetic:
        raise ValueError("Injected model factories require an explicit synthetic boundary")
    started, sources = time.monotonic(), _sources()
    directory.mkdir(parents=True, exist_ok=False)
    _write(directory / "plan.json", plan)
    _write(directory / "execution_claim.json", dict(schema_version=2, work_package=WORK_PACKAGE,
        class_contract=IEMOCAP_AUDIO_ONLY_CONTRACT, classes=adapter.CLASSES, dataset="iemocap",
        protocol_id=adapter.PROTOCOL, input_modalities=["audio"], eligible_as_paired_AV_parent=False,
        parent_binding=binding, fold=fold, partition=partition, sample_id=sample_id, synthetic=synthetic,
        precision="fp32", accumulation_precision="fp64", device="cpu", source_sha256=sources,
        plan_sha256=sha(directory / "plan.json"), requested_prepared_locator=prepared_locator,
        forward_equivalence_policy_sha256=POLICY_SHA256, max_seconds=max_seconds,
        deadline_kind="cooperative_checks_not_native_operator_interrupt", ranking_eligible=False,
        explanation_faithfulness_verified=False, policy_preceded_historical_outputs_proven=False))

    def remaining():
        value = max_seconds - (time.monotonic() - started)
        if value <= 0:
            raise TimeoutError("Original cooperative registered-power8 deadline exceeded")
        return value

    try:
        if sha(POLICY_PATH) != POLICY_SHA256:
            raise ValueError("Fixed 002 policy bytes differ")
        _metadata_scope(reference_directory)
        reference_hashes = registered._reference_snapshot(reference_directory)
        reference = adapter.verify_iemocap_audio(reference_directory)
        trace, context = reference["trace"], reference["trace"]["context"]
        expected_origin = "verified_synthetic_registered_parent" if synthetic else "verified_registered_parent"
        if (registered._reference_snapshot(reference_directory) != reference_hashes
                or reference["adapter_report"]["parent_binding"] != binding
                or reference["adapter_report"]["sample_id"] != sample_id or context["sample_ids"] != [sample_id]
                or context["fold"] != fold or context["partition"] != partition or context["origin"] != expected_origin
                or trace["precision"] != "fp32" or trace["device"] != "cpu" or trace["torch_version"] != torch.__version__
                or trace["tf32_matmul"] != bool(torch.backends.cuda.matmul.allow_tf32)
                or trace["tf32_cudnn"] != bool(torch.backends.cudnn.allow_tf32)
                or context["execution_source_sha256"] != {k: sources[k] for k in ("models", "datasets", "adapter", "trace_recorder")}):
            raise ValueError("Reference parent/fold/sample/source/CPU FP32 execution differs")
        truth = int(reference["tensors"]["input/labels"][0])
        if plan["target_class"] != adapter.CLASSES[truth]:
            raise ValueError("Power8 target must be the fixed reference truth class")
        power8._plan(plan, "audio", context, adapter.CLASSES)
        frozen_reference = directory / "reference_evidence"
        for name in REFERENCE_FILES:
            remaining()
            destination = frozen_reference / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with (reference_directory / name).open("rb") as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
        if registered._reference_snapshot(frozen_reference) != reference_hashes:
            raise ValueError("Frozen reference differs from original bytes")
        adapter.verify_iemocap_audio(frozen_reference)
        case = adapter.prepare_iemocap_audio_case(manifest, splits, fold=fold, partition=partition, sample_id=sample_id,
            expected_manifest_sha256=binding["manifest_sha256"], expected_split_sha256=binding["split_sha256"],
            prepared_locator=prepared_locator, synthetic=synthetic, max_seconds=remaining())
        if (any(context.get(k) != v for k, v in case["identities"].items()) or context["windows"] != case["windows"]
                or context["prepared_metadata"] != case["prepared_metadata"] or context["protocol_paths"] != case["protocol_paths"]
                or context["prepared_locator"] != case["prepared_locator"] or int(case["batch"]["labels"][0]) != truth):
            raise ValueError("Actual original protocol/prepared/source/time/label differs")
        registered._compare_input(reference["tensors"], case["batch"])
        model, parent_paths, loading_override, completion = adapter._load_parent(binding, case, fold, "cpu", model_factory)
        if (completion != reference["adapter_report"]["parent_completion_contract"]
                or loading_override != reference["adapter_report"]["model_loading_override"]):
            raise ValueError("Loaded parent completion/config execution override differs")
        model_identity = power8._identity(model, remaining)
        if not synthetic and model_identity["model_implementation_sha256"] != sources["models"]:
            raise ValueError("Real parent model implementation differs from bound source")

        def unchanged():
            remaining()
            if (sha(manifest) != case["identities"]["manifest_sha256"] or sha(splits) != case["identities"]["split_sha256"]
                    or sha(case["prepared_locator"]["prepared_path"]) != case["identities"]["prepared_sha256"]
                    or sha(case["prepared_locator"]["source_audio_path"]) != case["identities"]["source_audio_sha256"]
                    or any(sha(path) != binding[k] for k, path in parent_paths.items()) or _sources() != sources
                    or sha(POLICY_PATH) != POLICY_SHA256 or power8._identity(model, remaining) != model_identity
                    or registered._reference_snapshot(reference_directory) != reference_hashes
                    or registered._reference_snapshot(frozen_reference) != reference_hashes):
                raise ValueError("Parent/model/source/protocol/media/reference bytes changed")
            remaining()

        unchanged()
        input_identity = registered._input_identity(case["batch"])
        _write(directory / "prepared_binding.json", dict(parent_binding=binding, identities=case["identities"],
            prepared_locator=case["prepared_locator"], protocol_paths=case["protocol_paths"], windows=case["windows"],
            parent_completion_contract=completion, model_loading_override=loading_override,
            reference_evidence_sha256=reference_hashes, input_tensor_identity=input_identity))
        registration = _registration(binding, reference_hashes, reference, sources, model_identity, input_identity, plan["target_class"])
        _write(directory / "registration_claim.json", registration)
        registration_sha = sha(directory / "registration_claim.json")
        _write(directory / "run_claim.json", dict(schema_version=1, execution_claim_sha256=sha(directory / "execution_claim.json"),
            registration_claim_sha256=registration_sha, plan_sha256=sha(directory / "plan.json"), steps=plan["steps"],
            raw_directory="attribution", commitment_scope="sealed_before_new_raw_executor_call_not_external_time_attestation"))
        raw_context = dict(context, origin="synthetic_fixture" if synthetic else "provided_model_unverified",
                           **{ANCHOR: registration_sha})
        # Optional instrumentation observes actual calls without wrapping the
        # factory, changing the parent identity, or modifying saved raw inputs.
        if on_model_ready is not None:
            on_model_ready(model)
            unchanged()
        raw = power8.run_reparameterized_ig(model, case["batch"], "audio", raw_context, plan, directory / "attribution",
            class_contract=IEMOCAP_AUDIO_ONLY_CONTRACT, forward_equivalence_policy=POLICY_PATH, max_seconds=remaining())
        unchanged()
        original_logits = torch.tensor(raw["report"]["nodes"][-1]["original_logits"], dtype=torch.float32)[None]
        exact = torch.equal(original_logits, reference["tensors"]["output/logits"])
        report = dict(schema_version=2, work_package=WORK_PACKAGE, class_contract=IEMOCAP_AUDIO_ONLY_CONTRACT,
            classes=adapter.CLASSES, dataset="iemocap", protocol_id=adapter.PROTOCOL, input_modalities=["audio"],
            eligible_as_paired_AV_parent=False, parent_binding=binding, origin=expected_origin,
            synthetic=synthetic, actual_trained_parent_bound=not synthetic, parent_identity_verified=True,
            fold=fold, partition=partition, sample_id=sample_id, fixed_target_class=plan["target_class"], fixed_target_index=truth,
            target_policy="reference_and_prepared_truth_label", execution_source_sha256=sources,
            model_identity_sha256=model_identity, precision="fp32", accumulation_precision="fp64", device="cpu",
            method=power8.METHOD, parameterization=power8.PARAMETERIZATION, power=8, steps=plan["steps"], quadrature="trapezoid_in_t",
            status=raw["report"]["status"] if exact else "inconclusive_reference_drift", reference_endpoint_exact=exact,
            reference_evidence_sha256=reference_hashes, registration_claim_sha256=registration_sha,
            run_claim_sha256=sha(directory / "run_claim.json"),
            execution_claim_sha256=sha(directory / "execution_claim.json"), plan_sha256=sha(directory / "plan.json"),
            raw_directory="attribution", raw_report_sha256=sha(directory / "attribution/report.json"),
            raw_manifest_sha256=sha(directory / "attribution/manifest.json"),
            attribution_usable=exact and raw["report"]["status"] == "complete",
            usable_scope="engineering_generated_for_independent_candidate_numerical_assessment_only",
            numerical_quality_status=raw["report"]["numerical_quality_status"],
            completeness_residual=raw["report"]["completeness_residual"], total_forward_count=raw["report"]["total_forward_count"],
            extra_reference_forwards=0, ranking_eligible=False, explanation_faithfulness_verified=False,
            human_emotion_causality_verified=False, test_or_fit_performed=False, pilot_execution_admitted=False,
            policy_preceded_historical_outputs_proven=False,
            binding_scope="new_execution_preclaim_anchor_not_retroactive_standalone_promotion_or_historical_time_proof")
        _write(directory / "report.json", report)
        _write(directory / "manifest.json", dict(files=[dict(path=p.relative_to(directory).as_posix(),
            bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(directory.rglob("*")) if p.is_file()]))
        verified = verify_iemocap_power8(directory)
        unchanged()
        return verified
    except BaseException as error:
        if not (directory / "failure.json").exists():
            _write(directory / "failure.json", dict(error_type=type(error).__name__, message=str(error), retry_same_directory_allowed=False))
        raise


def verify_iemocap_power8(directory, reference_directory=None):
    """Verify saved binding and FP64 raw math, without reloading model/media.

    The shared registration anchor is execution-order evidence, not an external
    timestamp/signature. Current parent files and historical blindness are not
    attested. Passing this reader does not accept numerical quality or ranking.
    """
    directory = Path(directory)
    preflight = preflight_iemocap_power8(directory)
    read = registered._read
    claim, plan = preflight["claim"], preflight["plan"]
    raw_claim, raw_plan = preflight["raw_claim"], preflight["raw_plan"]
    if reference_directory is not None:
        _metadata_scope(reference_directory)
    outer_manifest_sha = sha(directory / "manifest.json")
    manifest, report = read(directory / "manifest.json"), read(directory / "report.json")
    prepared, registration = read(directory / "prepared_binding.json"), read(directory / "registration_claim.json")
    run_claim = read(directory / "run_claim.json")
    raw_manifest = read(directory / "attribution/manifest.json")
    expected = {"plan.json", "execution_claim.json", "prepared_binding.json", "registration_claim.json", "run_claim.json", "report.json", "attribution/manifest.json"}
    expected |= {"attribution/" + name for name in raw_manifest["files_sha256"]}
    expected |= {"reference_evidence/" + name for name in REFERENCE_FILES}
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    if (len(manifest["files"]) != len(expected) or {v["path"] for v in manifest["files"]} != expected
            or actual != expected | {"manifest.json"}):
        raise ValueError("Incomplete/extra registered power8 evidence inventory")
    hashes = {}
    for item in manifest["files"]:
        path = directory / item["path"]
        if (Path(item["path"]).is_absolute() or ".." in Path(item["path"]).parts or path.is_symlink()
                or any(p.is_symlink() for p in path.parents if p != directory)
                or path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]):
            raise ValueError("Registered power8 evidence bytes changed")
        hashes[item["path"]] = item["sha256"]
    reference = adapter.verify_iemocap_audio(directory / "reference_evidence")
    raw = power8.verify_reparameterized_ig(directory / "attribution")
    reference_hashes = registered._reference_snapshot(directory / "reference_evidence")
    context = reference["trace"]["context"]
    synthetic, binding = reference["adapter_report"]["synthetic"], reference["adapter_report"]["parent_binding"]
    registration_sha = sha(directory / "registration_claim.json")
    if run_claim != dict(schema_version=1, execution_claim_sha256=sha(directory / "execution_claim.json"),
            registration_claim_sha256=registration_sha, plan_sha256=sha(directory / "plan.json"), steps=plan["steps"],
            raw_directory="attribution", commitment_scope="sealed_before_new_raw_executor_call_not_external_time_attestation"):
        raise ValueError("Per-run preforward commitment differs")
    expected_context = dict(context, origin="synthetic_fixture" if synthetic else "provided_model_unverified", **{ANCHOR: registration_sha})
    sources = claim["source_sha256"]
    if (set(sources) != {"wrapper", "power8", "diagnostic", "input_attribution", "attribution_binding", "adapter", "models",
                        "datasets", "trace_recorder", "window_controls"}
            or any(not adapter._hash(v) for v in sources.values()) or report["execution_source_sha256"] != sources
            or {k: sources[k] for k in ("adapter", "models", "datasets", "trace_recorder")} != context["execution_source_sha256"]
            or raw_claim["source_sha256"] != sources["power8"] or raw_claim["diagnostic_source_sha256"] != sources["diagnostic"]
            or raw_claim["input_attribution_source_sha256"] != sources["input_attribution"]
            or raw_claim["trace_recorder_source_sha256"] != sources["trace_recorder"]
            or raw_claim["window_controls_source_sha256"] != sources["window_controls"]
            or (not synthetic and raw_claim["model_implementation_sha256"] != sources["models"])
            or raw_claim["context"] != expected_context or plan != raw_plan or claim["plan_sha256"] != sha(directory / "plan.json")):
        raise ValueError("Raw/outer source, shared preclaim anchor, context or plan differs")
    inputs = {k: v for k, v in raw["tensors"]["inputs.npz"].items() if k not in {"baseline", "delta"}}
    registered._compare_input(reference["tensors"], inputs)
    input_identity = registered._input_identity(inputs)
    truth = int(inputs["labels"][0])
    identity = _identity_from_claim(raw_claim)
    if (plan["target_class"] != adapter.CLASSES[truth] or prepared["input_tensor_identity"] != input_identity
            or registration != _registration(binding, reference_hashes, reference, sources, identity, input_identity, plan["target_class"])):
        raise ValueError("Truth target, original input, model identity or registration preclaim differs")
    for field in ("identities", "windows", "prepared_locator", "protocol_paths", "parent_completion_contract", "model_loading_override"):
        expected_value = (reference["adapter_report"][field] if field in {"identities", "parent_completion_contract", "model_loading_override"}
                          else context[field])
        if prepared[field] != expected_value:
            raise ValueError("Frozen prepared/parent/source/protocol/time binding differs")
    expected_locator = claim["requested_prepared_locator"] if claim["requested_prepared_locator"] is not None else context["prepared_locator"]
    if prepared["prepared_locator"] != expected_locator:
        raise ValueError("Explicit prepared locator differs from frozen execution")
    for item in (claim, report):
        if (item["schema_version"] != 2 or item["work_package"] != WORK_PACKAGE or item["class_contract"] != IEMOCAP_AUDIO_ONLY_CONTRACT
                or item["classes"] != adapter.CLASSES or item["dataset"] != "iemocap" or item["protocol_id"] != adapter.PROTOCOL
                or item["input_modalities"] != ["audio"] or item["eligible_as_paired_AV_parent"] is not False
                or item["parent_binding"] != binding or item["synthetic"] is not synthetic or item["precision"] != "fp32"
                or item["accumulation_precision"] != "fp64" or item["device"] != "cpu"
                or item["fold"] != context["fold"] or item["partition"] != context["partition"] or item["sample_id"] != context["sample_ids"][0]
                or item["ranking_eligible"] is not False or item["explanation_faithfulness_verified"] is not False
                or item["policy_preceded_historical_outputs_proven"] is not False):
            raise ValueError("Outer A000/provenance/CPU/FP64/scientific contract differs")
    if (claim["forward_equivalence_policy_sha256"] != POLICY_SHA256 or raw_claim["forward_equivalence_policy_sha256"] != POLICY_SHA256
            or raw_claim["class_contract"] != IEMOCAP_AUDIO_ONLY_CONTRACT or raw_claim["precision"] != "fp32" or raw_claim["device"] != "cpu"
            or prepared["parent_binding"] != binding or prepared["reference_evidence_sha256"] != reference_hashes
            or report["reference_evidence_sha256"] != reference_hashes or report["registration_claim_sha256"] != registration_sha
            or report["run_claim_sha256"] != sha(directory / "run_claim.json")
            or report["execution_claim_sha256"] != sha(directory / "execution_claim.json")
            or report["plan_sha256"] != sha(directory / "plan.json") or report["raw_directory"] != "attribution"
            or report["raw_manifest_sha256"] != sha(directory / "attribution/manifest.json")
            or report["raw_report_sha256"] != sha(directory / "attribution/report.json") or report["model_identity_sha256"] != identity
            or report["origin"] != reference["adapter_report"]["origin"] or report["actual_trained_parent_bound"] is not (not synthetic)
            or report["parent_identity_verified"] is not True or report["fixed_target_class"] != plan["target_class"]
            or report["fixed_target_index"] != truth or report["target_policy"] != "reference_and_prepared_truth_label"):
        raise ValueError("Power8 raw/ref/parent registration identities differ")
    for key in ("method", "parameterization", "power", "steps", "quadrature"):
        if report[key] != plan[key]:
            raise ValueError("Candidate quadrature contract differs")
    exact = torch.equal(torch.tensor(raw["report"]["nodes"][-1]["original_logits"], dtype=torch.float32)[None], reference["tensors"]["output/logits"])
    if (report["reference_endpoint_exact"] is not exact or report["status"] != (raw["report"]["status"] if exact else "inconclusive_reference_drift")
            or report["attribution_usable"] is not (exact and raw["report"]["status"] == "complete")
            or report["usable_scope"] != "engineering_generated_for_independent_candidate_numerical_assessment_only"
            or report["numerical_quality_status"] != raw["report"]["numerical_quality_status"]
            or report["completeness_residual"] != raw["report"]["completeness_residual"]
            or report["total_forward_count"] != raw["report"]["total_forward_count"] or report["extra_reference_forwards"] != 0
            or any(report[k] is not False for k in ("human_emotion_causality_verified", "test_or_fit_performed", "pilot_execution_admitted"))
            or report["binding_scope"] != "new_execution_preclaim_anchor_not_retroactive_standalone_promotion_or_historical_time_proof"):
        raise ValueError("Reference exactness, usability or numerical/scientific scope differs")
    if reference_directory is not None:
        external_hashes = registered._reference_snapshot(reference_directory)
        if external_hashes != reference_hashes:
            raise ValueError("External registered reference differs")
        adapter.verify_iemocap_audio(reference_directory)
        if registered._reference_snapshot(reference_directory) != external_hashes:
            raise ValueError("External registered reference drift during readback")
    if (sha(directory / "manifest.json") != outer_manifest_sha or any(sha(directory / name) != digest for name, digest in hashes.items())
            or {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()} != expected | {"manifest.json"}):
        raise ValueError("Registered power8 bytes changed during readback")
    return dict(adapter_report=report, raw_directory=str((directory / "attribution").resolve()),
                verification_scope="sealed_power8_binding_not_current_parent_reload", **raw)
