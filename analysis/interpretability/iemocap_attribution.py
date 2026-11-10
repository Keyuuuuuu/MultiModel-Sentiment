"""Strict A000 standalone-audio attribution binding, separate from AV evidence.

An already sealed trace adapter proves the reference identity. This executor
then rechecks the actual parent/source/prepared input, loads that parent once,
and uses the attribution executor's original forward as the reference check.
Readback verifies only frozen evidence and never reruns a model.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import time

import torch

from avemotion.models import build_model
from . import capture_iemocap_audio as adapter
from . import input_attribution as attribution_source
from .input_attribution import run_input_attribution, verify_attribution
from .trace_recorder import IEMOCAP_AUDIO_ONLY_CONTRACT, _raw, canonical, sha
from .window_controls import _write


REFERENCE_FILES = ("manifest.json", "execution_claim.json", "report.json", "trace/trace.json",
                   "trace/receipt.json", "trace/tensors.npz", "parent_evidence/operation_terminal.json",
                   "parent_evidence/validation_result.json")


def _read(path):
    return json.loads(Path(path).read_text("utf-8"))


def _reference_snapshot(directory):
    directory = Path(directory)
    return {name: sha(directory / name) for name in REFERENCE_FILES}


def _sources():
    return dict(wrapper=sha(__file__), attribution=sha(attribution_source.__file__),
        adapter=sha(adapter.__file__), models=sha(adapter.model_source.__file__),
        datasets=sha(adapter.dataset_source.__file__), trace_recorder=sha(adapter.trace_source.__file__))


def _input_identity(batch):
    return {name: dict(dtype=str(value.dtype), shape=list(value.shape),
                       sha256=hashlib.sha256(_raw(value)).hexdigest())
            for name, value in batch.items() if isinstance(value, torch.Tensor)}


def _compare_input(reference_tensors, batch):
    expected = {key[6:]: value for key, value in reference_tensors.items() if key.startswith("input/")}
    actual = {key: value for key, value in batch.items() if isinstance(value, torch.Tensor)}
    if (set(expected) != set(actual)
            or any(value.dtype != expected[key].dtype or value.shape != expected[key].shape
                   or _raw(value) != _raw(expected[key]) for key, value in actual.items())):
        raise ValueError("Actual prepared attribution input bytes differ from fixed reference trace")


def run_iemocap_attribution(binding, manifest, splits, *, fold, partition, sample_id,
                            reference_directory, plan, directory, prepared_locator=None,
                            device="cpu", precision="fp32", max_seconds=120,
                            model_factory=build_model, forward_equivalence_policy=None):
    """Execute one fixed IEMOCAP train/val attribution, <=120 cooperative seconds.

    The raw evidence is always in directory/attribution. Its schema2 report is
    still numerical engineering evidence, with no quality or ranking approval.
    The wrapper never changes the original 001/002 equivalence or IG residuals.
    """
    adapter._scope(fold, partition, sample_id, max_seconds)
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError("IEMOCAP attribution directories are immutable")
    reference_directory = Path(reference_directory)
    output_path, reference_path = directory.resolve(), reference_directory.resolve()
    if output_path.is_relative_to(reference_path) or reference_path.is_relative_to(output_path):
        raise ValueError("Attribution output and sealed reference must not contain one another")
    if (precision != "fp32" or plan.get("partition") != partition or plan.get("branch") != "audio"
            or plan.get("sample_id") != sample_id or plan.get("target_class") not in adapter.CLASSES):
        raise ValueError("Fixed four-class FP32 standalone audio attribution plan required")
    synthetic = model_factory is not build_model
    if binding.get("synthetic") is not synthetic:
        raise ValueError("Injected attribution models require explicit synthetic parent identity")
    started, sources = time.monotonic(), _sources()
    directory.mkdir(parents=True, exist_ok=False)
    _write(directory / "plan.json", plan)
    _write(directory / "execution_claim.json", dict(work_package="IEMOCAP-INPUT-ATTRIBUTION-001",
        schema_version=2, class_contract=IEMOCAP_AUDIO_ONLY_CONTRACT, classes=adapter.CLASSES,
        dataset="iemocap", protocol_id=adapter.PROTOCOL, input_modalities=["audio"],
        eligible_as_paired_AV_parent=False, parent_binding=binding, fold=fold, partition=partition,
        sample_id=sample_id, reference_directory=str(reference_directory), precision=precision,
        device=str(torch.device(device)), synthetic=synthetic, source_sha256=sources,
        explanation_faithfulness_verified=False, ranking_eligible=False,
        plan_sha256=sha(directory / "plan.json"), max_seconds=max_seconds,
        deadline_kind="cooperative_checks_not_native_operator_interrupt"))

    def remaining():
        value = max_seconds - (time.monotonic() - started)
        if value <= 0:
            raise TimeoutError("Original cooperative IEMOCAP attribution deadline exceeded")
        return value

    try:
        reference_hashes = _reference_snapshot(reference_directory)
        reference = adapter.verify_iemocap_audio(reference_directory)
        trace, context = reference["trace"], reference["trace"]["context"]
        expected_origin = "verified_synthetic_registered_parent" if synthetic else "verified_registered_parent"
        if (_reference_snapshot(reference_directory) != reference_hashes
                or reference["adapter_report"]["parent_binding"] != binding
                or reference["adapter_report"]["sample_id"] != sample_id
                or context["sample_ids"] != [sample_id] or context["fold"] != fold
                or context["partition"] != partition or context["origin"] != expected_origin
                or trace["precision"] != precision or trace["device"] != str(torch.device(device))
                or trace["torch_version"] != torch.__version__
                or trace["tf32_matmul"] != bool(torch.backends.cuda.matmul.allow_tf32)
                or trace["tf32_cudnn"] != bool(torch.backends.cudnn.allow_tf32)
                or context["execution_source_sha256"] != {key: sources[key] for key in
                                                          ("models", "datasets", "adapter", "trace_recorder")}):
            raise ValueError("Fixed reference parent/sample/source/execution identity differs")
        frozen_reference = directory / "reference_evidence"
        for name in REFERENCE_FILES:
            remaining()
            destination = frozen_reference / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with (reference_directory / name).open("rb") as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
        if _reference_snapshot(frozen_reference) != reference_hashes:
            raise ValueError("Frozen reference bytes differ from original sealed adapter")
        adapter.verify_iemocap_audio(frozen_reference)
        case = adapter.prepare_iemocap_audio_case(manifest, splits, fold=fold, partition=partition,
            sample_id=sample_id, expected_manifest_sha256=binding["manifest_sha256"],
            expected_split_sha256=binding["split_sha256"], prepared_locator=prepared_locator,
            synthetic=synthetic, max_seconds=remaining())
        if (any(context.get(key) != value for key, value in case["identities"].items())
                or context["windows"] != case["windows"]
                or context["prepared_metadata"] != case["prepared_metadata"]
                or context["protocol_paths"] != case["protocol_paths"]
                or context["prepared_locator"] != case["prepared_locator"]):
            raise ValueError("Actual source/protocol/prepared crop differs from fixed reference")
        _compare_input(reference["tensors"], case["batch"])
        model, parent_paths, loading_override, completion = adapter._load_parent(binding, case, fold, device, model_factory)
        if (completion != reference["adapter_report"]["parent_completion_contract"]
                or loading_override != reference["adapter_report"]["model_loading_override"]):
            raise ValueError("Loaded parent completion or execution loading identity differs")

        def unchanged():
            remaining()
            if (sha(manifest) != case["identities"]["manifest_sha256"]
                    or sha(splits) != case["identities"]["split_sha256"]
                    or sha(case["prepared_locator"]["prepared_path"]) != case["identities"]["prepared_sha256"]
                    or sha(case["prepared_locator"]["source_audio_path"]) != case["identities"]["source_audio_sha256"]
                    or any(sha(path) != binding[key] for key, path in parent_paths.items())
                    or _reference_snapshot(reference_directory) != reference_hashes
                    or _reference_snapshot(frozen_reference) != reference_hashes or _sources() != sources):
                raise ValueError("Attribution parent/source/protocol/reference bytes changed")
            remaining()

        unchanged()
        _write(directory / "prepared_binding.json", dict(parent_binding=binding, identities=case["identities"],
            prepared_locator=case["prepared_locator"], protocol_paths=case["protocol_paths"],
            windows=case["windows"], parent_completion_contract=completion,
            reference_evidence_sha256=reference_hashes, input_tensor_identity=_input_identity(case["batch"])))
        # Preserve the fixed reference context across all numerical-grid steps.
        # Only the direct executor's provenance is deliberately unverified.
        raw_context = dict(context, origin="synthetic_fixture" if synthetic else "provided_model_unverified")
        raw = run_input_attribution(model, case["batch"], "audio", raw_context, plan,
            directory / "attribution", precision=precision, max_seconds=remaining(),
            class_contract=IEMOCAP_AUDIO_ONLY_CONTRACT,
            forward_equivalence_policy=forward_equivalence_policy)
        unchanged()
        original_logits = raw["tensors"]["attribution.npz"]["original_logits"].float().cpu()
        reference_exact = torch.equal(original_logits, reference["tensors"]["output/logits"].float().cpu())
        usable = reference_exact and raw["report"]["status"] == "complete"
        report = dict(work_package="IEMOCAP-INPUT-ATTRIBUTION-001", schema_version=2,
            class_contract=IEMOCAP_AUDIO_ONLY_CONTRACT, classes=adapter.CLASSES, dataset="iemocap",
            protocol_id=adapter.PROTOCOL, input_modalities=["audio"], eligible_as_paired_AV_parent=False,
            status="inconclusive_reference_drift" if not reference_exact else raw["report"]["status"],
            origin=expected_origin, synthetic=synthetic, actual_trained_parent_bound=not synthetic,
            execution_source_sha256=sources, precision=precision, device=trace["device"],
            parent_identity_verified=True, parent_binding=binding, sample_id=sample_id, fold=fold,
            partition=partition, fixed_target_class=plan["target_class"],
            fixed_target_index=adapter.CLASSES.index(plan["target_class"]), reference_baseline_exact=reference_exact,
            reference_evidence_sha256=reference_hashes, raw_directory="attribution",
            raw_report_sha256=sha(directory / "attribution/report.json"),
            raw_manifest_sha256=sha(directory / "attribution/manifest.json"), attribution_usable=usable,
            usable_scope="engineering_generated_for_numerical_assessment_only", ranking_eligible=False,
            numerical_quality_status=raw["report"]["numerical_quality_status"],
            completeness_residual=raw["report"]["completeness_residual"],
            forward_equivalence_gate=raw["report"]["forward_equivalence_gate"],
            total_forward_count=raw["report"]["total_forward_count"], extra_reference_forwards=0,
            explanation_faithfulness_verified=False, human_emotion_causality_verified=False,
            test_or_fit_performed=False, elapsed_seconds=time.monotonic() - started)
        _write(directory / "report.json", report)
        paths = sorted(path for path in directory.rglob("*") if path.is_file())
        _write(directory / "manifest.json", dict(files=[dict(path=path.relative_to(directory).as_posix(),
            bytes=path.stat().st_size, sha256=sha(path)) for path in paths]))
        verified = verify_iemocap_attribution(directory)
        unchanged()
        return verified
    except BaseException as error:
        _write(directory / "failure.json", dict(error_type=type(error).__name__, message=str(error),
                                               retry_same_directory_allowed=False))
        raise


def verify_iemocap_attribution(directory, *, reference_directory=None):
    """Verify sealed binding/inputs/raw results; no model or original media I/O."""
    directory = Path(directory)
    if (directory / "failure.json").exists():
        raise ValueError("Failed IEMOCAP attribution cannot be verified")
    manifest, report = _read(directory / "manifest.json"), _read(directory / "report.json")
    claim, prepared = _read(directory / "execution_claim.json"), _read(directory / "prepared_binding.json")
    raw_manifest = _read(directory / "attribution/manifest.json")
    expected = {"plan.json", "execution_claim.json", "prepared_binding.json", "report.json", "attribution/manifest.json"}
    expected |= {"attribution/" + item["path"] for item in raw_manifest["files"]}
    expected |= {"reference_evidence/" + name for name in REFERENCE_FILES}
    if len(manifest["files"]) != len(expected) or {item["path"] for item in manifest["files"]} != expected:
        raise ValueError("Incomplete IEMOCAP attribution manifest")
    hashes = {}
    for item in manifest["files"]:
        path = directory / item["path"]
        if (path.is_symlink() or any(parent.is_symlink() for parent in path.parents if parent != directory)
                or path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]):
            raise ValueError("IEMOCAP attribution evidence bytes changed")
        hashes[item["path"]] = item["sha256"]
    reference = adapter.verify_iemocap_audio(directory / "reference_evidence")
    raw = verify_attribution(directory / "attribution")
    reference_hashes = _reference_snapshot(directory / "reference_evidence")
    context = reference["trace"]["context"]
    raw_claim = _read(directory / "attribution/execution_claim.json")
    outer_plan, raw_plan = _read(directory / "plan.json"), _read(directory / "attribution/plan.json")
    saved_sources = claim["source_sha256"]
    expected_context = dict(context, origin="synthetic_fixture" if reference["adapter_report"]["synthetic"]
                            else "provided_model_unverified")
    if (outer_plan != raw_plan or claim["plan_sha256"] != sha(directory / "plan.json")
            or raw_claim["context"] != expected_context
            or set(saved_sources) != {"wrapper", "attribution", "adapter", "models", "datasets", "trace_recorder"}
            or any(not isinstance(value, str) or len(value) != 64
                   or any(character not in "0123456789abcdef" for character in value) for value in saved_sources.values())
            or report["execution_source_sha256"] != saved_sources
            or {key: saved_sources[key] for key in ("adapter", "models", "datasets", "trace_recorder")}
                != context["execution_source_sha256"]
            or raw_claim["source_sha256"] != saved_sources["attribution"]
            or raw_claim["model_implementation_sha256"] != saved_sources["models"]
            or raw_claim["precision"] != claim["precision"] or report["precision"] != claim["precision"]
            or raw_claim["device"] != claim["device"] or report["device"] != claim["device"]
            or claim["precision"] != reference["trace"]["precision"]
            or claim["device"] != reference["trace"]["device"]):
        raise ValueError("Saved raw/outer plan, context, source or execution identities differ")
    for field in ("identities", "windows", "prepared_locator", "protocol_paths", "parent_completion_contract"):
        expected_value = (reference["adapter_report"][field] if field in {"identities", "parent_completion_contract"}
                          else context[field])
        if prepared[field] != expected_value:
            raise ValueError("Saved prepared source/protocol/crop/completion identity differs")
    if (report["schema_version"] != 2 or claim["schema_version"] != 2
            or report["class_contract"] != IEMOCAP_AUDIO_ONLY_CONTRACT
            or claim["class_contract"] != IEMOCAP_AUDIO_ONLY_CONTRACT
            or raw["report"].get("class_contract") != IEMOCAP_AUDIO_ONLY_CONTRACT
            or report["classes"] != adapter.CLASSES or claim["classes"] != adapter.CLASSES
            or report["origin"] != reference["adapter_report"]["origin"]
            or report["parent_binding"] != reference["adapter_report"]["parent_binding"]
            or claim["parent_binding"] != report["parent_binding"] or prepared["parent_binding"] != report["parent_binding"]
            or report["reference_evidence_sha256"] != reference_hashes
            or prepared["reference_evidence_sha256"] != reference_hashes
            or report["raw_report_sha256"] != sha(directory / "attribution/report.json")
            or report["raw_manifest_sha256"] != sha(directory / "attribution/manifest.json")
            or raw["report"]["fixed_target_class"] != report["fixed_target_class"]
            or report["fixed_target_index"] != adapter.CLASSES.index(report["fixed_target_class"])):
        raise ValueError("IEMOCAP attribution binding/class/reference identity differs")
    if (claim["sample_id"] != context["sample_ids"][0] or report["sample_id"] != claim["sample_id"]
            or report["fold"] != context["fold"] or claim["fold"] != context["fold"]
            or report["partition"] != context["partition"] or claim["partition"] != context["partition"]
            or report["eligible_as_paired_AV_parent"] is not False or claim["eligible_as_paired_AV_parent"] is not False
            or report["input_modalities"] != ["audio"] or claim["input_modalities"] != ["audio"]
            or report["synthetic"] != reference["adapter_report"]["synthetic"]
            or report["actual_trained_parent_bound"] != reference["adapter_report"]["actual_real_trained_parent"]):
        raise ValueError("IEMOCAP attribution standalone execution scope differs")
    if (report.get("parent_identity_verified") is not True or report["raw_directory"] != "attribution"
            or raw["report"]["origin"] != expected_context["origin"]
            or raw["report"]["model_identity"] != "provided_model_unverified"
            or raw["report"]["actual_trained_parent_bound"] is not False
            or claim.get("explanation_faithfulness_verified") is not False
            or claim.get("ranking_eligible") is not False
            or report.get("explanation_faithfulness_verified") is not False
            or report.get("human_emotion_causality_verified") is not False
            or report.get("test_or_fit_performed") is not False
            or raw["report"].get("explanation_faithfulness_verified") is not False
            or raw["report"].get("human_emotion_causality_verified") is not False
            or raw["report"].get("test_or_fit_performed") is not False):
        raise ValueError("Saved attribution provenance or scientific-status flags differ")
    for item in (report, claim, raw["report"], raw_claim):
        if (item.get("schema_version") != 2 or item.get("class_contract") != IEMOCAP_AUDIO_ONLY_CONTRACT
                or item.get("classes") != adapter.CLASSES or item.get("dataset") != "iemocap"
                or item.get("protocol_id") != adapter.PROTOCOL or item.get("input_modalities") != ["audio"]
                or item.get("eligible_as_paired_AV_parent") is not False):
            raise ValueError("Saved attribution schema/protocol/standalone flags differ")
    inputs = {key: value for key, value in raw["tensors"]["inputs.npz"].items() if key != "baseline"}
    _compare_input(reference["tensors"], inputs)
    if _input_identity(inputs) != prepared["input_tensor_identity"]:
        raise ValueError("Frozen prepared input identity differs")
    exact = torch.equal(raw["tensors"]["attribution.npz"]["original_logits"].float().cpu(),
                        reference["tensors"]["output/logits"].float().cpu())
    status = "inconclusive_reference_drift" if not exact else raw["report"]["status"]
    if (report["reference_baseline_exact"] != exact or report["status"] != status
            or report["attribution_usable"] != (exact and raw["report"]["status"] == "complete")
            or report["usable_scope"] != "engineering_generated_for_numerical_assessment_only"
            or report["ranking_eligible"] is not False
            or report["numerical_quality_status"] != raw["report"]["numerical_quality_status"]
            or report["completeness_residual"] != raw["report"]["completeness_residual"]
            or report["total_forward_count"] != raw["report"]["total_forward_count"]
            or report["extra_reference_forwards"] != 0):
        raise ValueError("IEMOCAP attribution numerical/reference status differs")
    if reference_directory is not None:
        external_hashes = _reference_snapshot(reference_directory)
        if external_hashes != reference_hashes:
            raise ValueError("External fixed IEMOCAP reference differs from frozen evidence")
        adapter.verify_iemocap_audio(reference_directory)
        if _reference_snapshot(reference_directory) != external_hashes:
            raise ValueError("External IEMOCAP reference changed during readback")
    if any(sha(directory / name) != digest for name, digest in hashes.items()):
        raise ValueError("IEMOCAP attribution evidence changed during readback")
    return dict(adapter_report=report, raw_directory=str((directory / "attribution").resolve()),
                verification_scope="sealed_attribution_binding_not_current_parent_reload", **raw)
