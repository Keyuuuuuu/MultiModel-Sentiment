"""Fixed manual input-window controls bound to an A000 audio reference.

This CPU/FP32 tool reopens the actual registered parent and selected train/val
media before executing at most five forwards. Saved readback is a separate
operation: it checks the closed evidence bundle without reopening that parent.
Normalized zeros do not represent natural silence or modality absence.
"""
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from avemotion.models import build_model
from . import capture_iemocap_audio as audio
from . import trace_recorder, window_controls
from .trace_recorder import IEMOCAP_AUDIO_ONLY_CONTRACT, _raw, sha
from .window_controls import _write, prepare_windows, run_window_controls, seal_controls, verify_controls

REFERENCE_FILES = {"manifest.json", "execution_claim.json", "report.json", "trace/trace.json",
                   "trace/receipt.json", "trace/tensors.npz", "parent_evidence/operation_terminal.json",
                   "parent_evidence/validation_result.json"}


def _read(path):
    return json.loads(Path(path).read_text("utf-8"))


def _reference_snapshot(directory):
    directory = Path(directory)
    if (directory / "failure.json").exists():
        raise ValueError("Failed reference adapter refused")
    values = {}
    for name in sorted(REFERENCE_FILES):
        path = directory / name
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError("Linked reference evidence refused")
        values[name] = sha(path)
    return values


def _sources():
    return dict(adapter=sha(__file__), controls=sha(window_controls.__file__),
                parent_adapter=sha(audio.__file__), trace_recorder=sha(trace_recorder.__file__),
                models=sha(audio.model_source.__file__), datasets=sha(audio.dataset_source.__file__))


def _batch(reference):
    return dict(ids=reference["trace"]["context"]["sample_ids"], **{
        name.removeprefix("input/"): value for name, value in reference["tensors"].items() if name.startswith("input/")})


def _raw_assessment(reference, raw, plan):
    batch = _batch(reference)
    context = dict(reference["trace"]["context"], origin="provided_model_unverified")
    _, _, counts = prepare_windows(batch, SimpleNamespace(variant="a0", sample_rate=16000), "audio", context, plan,
                                    class_contract=IEMOCAP_AUDIO_ONLY_CONTRACT)
    if (raw["classes"] != audio.CLASSES or raw["fixed_target_class"] != plan["target_class"]
            or raw["class_contract"] != IEMOCAP_AUDIO_ONLY_CONTRACT or raw["valid_counts"] != counts
            or raw["model_identity"] != "provided_model_unverified" or raw["actual_trained_parent_bound"] is not False
            or raw["explanation_faithfulness_verified"] is not False):
        raise ValueError("Raw four-class control contract differs")
    observations = raw["observations"]
    if not 2 <= len(observations) <= 5:
        raise ValueError("At most five fixed control observations required")
    logits = []
    for observation in observations:
        value = torch.tensor(observation["logits"], dtype=torch.float32)
        probabilities = torch.tensor(observation["probabilities"], dtype=torch.float32)
        if (value.shape != (4,) or probabilities.shape != (4,) or not torch.isfinite(value).all()
                or not torch.isfinite(probabilities).all()
                or not torch.allclose(value.softmax(-1), probabilities, atol=1e-6, rtol=0)
                or observation["prediction"] != audio.CLASSES[int(value.argmax())]):
            raise ValueError("Raw four-class output probabilities/argmax differ")
        logits.append(value)
    clone_exact = torch.equal(logits[0], logits[1])
    expected_conditions = ["original", "identity_clone_control"]
    if clone_exact:
        expected_conditions += ["target_window"] + [f"matched_window_{index+1}" for index in range(len(counts)-1)]
    if ([item["condition"] for item in observations] != expected_conditions
            or raw["baseline_repeat_exact"] is not clone_exact
            or raw["status"] != ("complete" if clone_exact else "inconclusive_repeat_drift")
            or [item["altered_valid_inputs"] for item in observations] != ([0, 0] + counts if clone_exact else [0, 0])):
        raise ValueError("Fixed control execution order/counts/clone gate differ")
    effects = None
    if clone_exact:
        target = audio.CLASSES.index(plan["target_class"])
        drops = [observations[0]["probabilities"][target] - item["probabilities"][target] for item in observations[2:]]
        effects = dict(target_probability_drop=drops[0], matched_probability_drops=drops[1:],
                       target_drop_minus_control_mean=drops[0] - sum(drops[1:]) / len(drops[1:]))
    if raw["effects"] != effects:
        raise ValueError("Saved descriptive control effects differ from actual outputs")
    reference_exact = torch.equal(logits[0], reference["tensors"]["output/logits"][0].float().cpu())
    status = ("complete" if reference_exact and clone_exact else "inconclusive_reference_drift"
              if not reference_exact else "inconclusive_repeat_drift")
    return status, effects if status == "complete" else None, reference_exact


def _target_effects(raw, plan, valid):
    if not valid:
        return None, None
    target = audio.CLASSES.index(plan["target_class"])
    observations = raw["observations"]
    logit_drops = [observations[0]["logits"][target] - item["logits"][target] for item in observations[2:]]
    pp_drops = [100 * (observations[0]["probabilities"][target] - item["probabilities"][target]) for item in observations[2:]]
    return (dict(target_logit_drop=logit_drops[0], matched_logit_drops=logit_drops[1:],
                 target_drop_minus_control_mean=logit_drops[0] - sum(logit_drops[1:]) / len(logit_drops[1:])),
            dict(target_probability_drop_pp=pp_drops[0], matched_probability_drops_pp=pp_drops[1:],
                 target_drop_minus_control_mean_pp=pp_drops[0] - sum(pp_drops[1:]) / len(pp_drops[1:])))


def run_iemocap_controls(reference_directory, manifest, splits, *, fold, partition, sample_id,
                         controls_plan, directory, prepared_locator=None, max_seconds=120,
                         model_factory=build_model):
    """Bind fixed manual windows to one existing A000 CPU/FP32 reference.

    The claim predates this executor's reads/forwards, not the earlier trace or
    historical development exposure. No automatic attribution ranking or window
    search is performed. Test is rejected before opening reference or protocol.
    """
    audio._scope(fold, partition, sample_id, max_seconds)
    directory, reference_directory = Path(directory), Path(reference_directory)
    if directory.exists():
        raise FileExistsError("One immutable IEMOCAP controls directory required")
    if directory.resolve().is_relative_to(reference_directory.resolve()) or reference_directory.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Reference and new controls directories must be separate")
    started = time.monotonic()
    sources = _sources()
    directory.mkdir(parents=True, exist_ok=False)
    _write(directory / "plan.json", controls_plan)
    _write(directory / "execution_claim.json", dict(work_package="IEMOCAP-CONTROLS-001", execution_id=directory.name,
        reference_directory=str(reference_directory), fold=fold, partition=partition, sample_id=sample_id,
        precision="fp32", device="cpu", class_contract=IEMOCAP_AUDIO_ONLY_CONTRACT,
        requested_prepared_locator=prepared_locator, sources_sha256=sources, max_seconds=max_seconds,
        plan_sha256=sha(directory / "plan.json"), claim_scope="before_this_executor_not_before_reference_trace",
        historical_development_exposure_preserved=True, attribution_ranking_used=False))

    def remaining():
        value = max_seconds - (time.monotonic() - started)
        if value <= 0:
            raise TimeoutError("Original cooperative IEMOCAP controls deadline exceeded")
        return value

    try:
        reference_hashes = _reference_snapshot(reference_directory)
        reference = audio.verify_iemocap_audio(reference_directory)
        if _reference_snapshot(reference_directory) != reference_hashes:
            raise ValueError("Reference adapter changed during initial read")
        context, trace = reference["trace"]["context"], reference["trace"]
        binding = reference["adapter_report"]["parent_binding"]
        synthetic = model_factory is not build_model
        if (binding["synthetic"] is not synthetic or context["partition"] != partition or context["fold"] != fold
                or context["sample_ids"] != [sample_id] or trace["device"] != "cpu" or trace["precision"] != "fp32"
                or trace["torch_version"] != torch.__version__
                or trace["tf32_matmul"] != bool(torch.backends.cuda.matmul.allow_tf32)
                or trace["tf32_cudnn"] != bool(torch.backends.cudnn.allow_tf32)
                or context["model_source_sha256"] != sources["models"]
                or context["dataset_source_sha256"] != sources["datasets"]
                or context["adapter_source_sha256"] != sources["parent_adapter"]
                or trace["source_sha256"] != sources["trace_recorder"]):
            raise ValueError("Exact registered reference/sample/source/CPU precision and synthetic boundary required")
        locator = context["prepared_locator"] if prepared_locator is None else prepared_locator
        case = audio.prepare_iemocap_audio_case(manifest, splits, fold=fold, partition=partition, sample_id=sample_id,
            expected_manifest_sha256=binding["manifest_sha256"], expected_split_sha256=binding["split_sha256"],
            prepared_locator=locator, synthetic=synthetic, max_seconds=remaining())
        if (case["identities"] != reference["adapter_report"]["identities"] or case["windows"] != context["windows"]
                or case["protocol_paths"] != context["protocol_paths"] or case["prepared_metadata"] != context["prepared_metadata"]
                or case["time_coordinate"] != context["time_coordinate"]):
            raise ValueError("Original protocol/media/crop identity differs from registered reference")
        current = {"input/" + key: value for key, value in case["batch"].items() if isinstance(value, torch.Tensor)}
        old = {key: value for key, value in reference["tensors"].items() if key.startswith("input/")}
        if (current.keys() != old.keys() or any(value.dtype != old[key].dtype or value.shape != old[key].shape
                or _raw(value) != _raw(old[key]) for key, value in current.items())):
            raise ValueError("Actual re-prepared input bytes differ from reference")
        model, parent_paths, override, completion = audio._load_parent(binding, case, fold, "cpu", model_factory)
        if override != context["model_loading_override"] or completion != context["parent_completion_contract"]:
            raise ValueError("Actual parent loading/completion contract differs from reference")
        direct_context = dict(context, origin="synthetic_fixture" if synthetic else "provided_model_unverified",
                              trace_id=directory.name)
        prepare_windows(case["batch"], model, "audio", direct_context, controls_plan,
                        class_contract=IEMOCAP_AUDIO_ONLY_CONTRACT)
        for name in sorted(REFERENCE_FILES):
            remaining()
            destination = directory / "reference" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with (reference_directory / name).open("rb") as source, destination.open("xb") as target:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    remaining(); target.write(block)
            if sha(destination) != reference_hashes[name]:
                raise ValueError("Reference evidence changed during exact freezing")
        frozen_reference = audio.verify_iemocap_audio(directory / "reference")

        def unchanged():
            remaining()
            if (_sources() != sources or _reference_snapshot(reference_directory) != reference_hashes
                    or sha(manifest) != binding["manifest_sha256"] or sha(splits) != binding["split_sha256"]
                    or any(sha(path) != binding[key] for key, path in parent_paths.items())
                    or sha(locator["prepared_path"]) != case["identities"]["prepared_sha256"]
                    or sha(locator["source_audio_path"]) != case["identities"]["source_audio_sha256"]):
                raise ValueError("Parent/protocol/reference/media/implementation changed during controls")
            remaining()

        unchanged()
        raw = run_window_controls(model, case["batch"], "audio", direct_context, controls_plan, directory / "controls",
            precision="fp32", max_seconds=remaining(), class_contract=IEMOCAP_AUDIO_ONLY_CONTRACT)
        seal_controls(directory / "controls")
        unchanged()
        status, effects, exact = _raw_assessment(frozen_reference, raw, controls_plan)
        logit_effects, pp_effects = _target_effects(raw, controls_plan, status == "complete")
        report = dict(work_package="IEMOCAP-CONTROLS-001", status=status, origin=context["origin"],
            dataset="iemocap", protocol_id=audio.PROTOCOL, classes=audio.CLASSES, input_modalities=["audio"],
            eligible_as_paired_AV_parent=False, fold=fold, partition=partition, sample_id=sample_id,
            synthetic=synthetic, actual_real_trained_parent=not synthetic, parent_binding=binding,
            reference_files_sha256=reference_hashes, reference_trace_files_sha256=reference["adapter_report"]["trace_files_sha256"],
            current_prepared_locator=locator, source_identities=case["identities"], sources_sha256=sources,
            reference_baseline_exact=exact, effects=effects, observations=raw["observations"],
            fixed_target_class=controls_plan["target_class"], fixed_target_index=audio.CLASSES.index(controls_plan["target_class"]),
            fixed_target_logit_effects=logit_effects, probability_drop_pp=pp_effects,
            plan_sha256=sha(directory / "plan.json"), raw_report_sha256=sha(directory / "controls/report.json"),
            attribution_ranking_used=False, existing_ranking_labels_changed=False, comparisons_are_descriptive=True,
            explanation_faithfulness_verified=False, human_emotion_causality_verified=False,
            modality_absence_simulated=False, fit_or_test_performed=False,
            intervention_domain="post_preprocessing_normalized_model_input", future_context="full_prepared_clip_available",
            time_coordinate=case["time_coordinate"], historical_development_exposure_preserved=True,
            elapsed_seconds=time.monotonic() - started)
        _write(directory / "report.json", report)
        relative = {"plan.json", "execution_claim.json", "report.json"}
        relative |= {"reference/" + name for name in REFERENCE_FILES}
        relative |= {"controls/manifest.json"} | {"controls/" + item["path"] for item in _read(directory / "controls/manifest.json")["files"]}
        _write(directory / "manifest.json", dict(files=[dict(path=name, bytes=(directory / name).stat().st_size,
            sha256=sha(directory / name)) for name in sorted(relative)]))
        result = verify_iemocap_controls(directory)
        unchanged()
        return result
    except BaseException as error:
        _write(directory / "failure.json", dict(error_type=type(error).__name__, message=str(error),
                                               retry_same_directory_allowed=False))
        raise


def verify_iemocap_controls(directory):
    """Verify closed execution evidence only; no parent reload or new forward."""
    directory = Path(directory)
    if (directory / "failure.json").exists():
        raise ValueError("Failed IEMOCAP controls cannot be verified")
    manifest_sha = sha(directory / "manifest.json")
    manifest = _read(directory / "manifest.json")
    if (not 1 <= len(manifest["files"]) <= 32 or len({item["path"] for item in manifest["files"]}) != len(manifest["files"])
            or sum(item["bytes"] for item in manifest["files"]) > 129 * 1024 * 1024):
        raise ValueError("Finite unique controls evidence manifest required")
    hashes = {}
    for item in manifest["files"]:
        relative = Path(item["path"])
        path = directory / relative
        if (relative.is_absolute() or ".." in relative.parts or "\\" in item["path"]
                or path.is_symlink() or path.parent.is_symlink() or path.stat().st_size != item["bytes"]
                or sha(path) != item["sha256"]):
            raise ValueError("Controls evidence bytes changed or redirected")
        hashes[item["path"]] = item["sha256"]
    reference = audio.verify_iemocap_audio(directory / "reference")
    raw = verify_controls(directory / "controls")
    expected = {"plan.json", "execution_claim.json", "report.json", "controls/manifest.json"}
    expected |= {"reference/" + name for name in REFERENCE_FILES}
    expected |= {"controls/" + item["path"] for item in _read(directory / "controls/manifest.json")["files"]}
    if set(hashes) != expected:
        raise ValueError("Controls manifest does not contain the complete original reference and observations")
    claim, report, plan = _read(directory / "execution_claim.json"), _read(directory / "report.json"), _read(directory / "plan.json")
    context = reference["trace"]["context"]
    binding = reference["adapter_report"]["parent_binding"]
    raw_claim = _read(directory / "controls/execution_claim.json")
    raw_context = dict(context, origin="synthetic_fixture" if binding["synthetic"] else "provided_model_unverified",
                       trace_id=claim["execution_id"])
    reference_hashes = {name: hashes["reference/" + name] for name in REFERENCE_FILES}
    expected_inputs = {key: hashlib.sha256(_raw(value)).hexdigest() for key, value in _batch(reference).items() if isinstance(value, torch.Tensor)}
    expected_locator = context["prepared_locator"] if claim["requested_prepared_locator"] is None else claim["requested_prepared_locator"]
    source_bindings = dict(models=context["model_source_sha256"], datasets=context["dataset_source_sha256"],
                           parent_adapter=context["adapter_source_sha256"], trace_recorder=reference["trace"]["source_sha256"])
    if (claim["plan_sha256"] != sha(directory / "plan.json") or report["plan_sha256"] != claim["plan_sha256"]
            or plan != _read(directory / "controls/plan.json") or report["raw_report_sha256"] != hashes["controls/report.json"]
            or report["sources_sha256"] != claim["sources_sha256"] or raw_claim["source_sha256"] != claim["sources_sha256"]["controls"]
            or any(claim["sources_sha256"].get(key) != value for key, value in source_bindings.items())
            or claim["class_contract"] != IEMOCAP_AUDIO_ONLY_CONTRACT or claim["precision"] != "fp32" or claim["device"] != "cpu"
            or report["current_prepared_locator"] != expected_locator
            or claim["attribution_ranking_used"] is not False or report["attribution_ranking_used"] is not False
            or raw_claim["context"] != raw_context or raw_claim["input_sha256"] != expected_inputs
            or raw_claim["class_contract"] != IEMOCAP_AUDIO_ONLY_CONTRACT
            or raw_claim["branch"] != "audio" or raw_claim["device"] != "cpu" or raw_claim["precision"] != "fp32"
            or report["parent_binding"] != binding or report["origin"] != context["origin"]
            or report["synthetic"] is not binding["synthetic"] or report["actual_real_trained_parent"] is not (not binding["synthetic"])
            or report["reference_files_sha256"] != reference_hashes
            or report["reference_trace_files_sha256"] != reference["adapter_report"]["trace_files_sha256"]
            or report["source_identities"] != reference["adapter_report"]["identities"]
            or any(report[key] != claim[key] or context[key] != claim[key] for key in ("fold", "partition"))
            or report["sample_id"] != claim["sample_id"] or context["sample_ids"] != [claim["sample_id"]]
            or report["classes"] != audio.CLASSES or report["protocol_id"] != audio.PROTOCOL or report["dataset"] != "iemocap"
            or report["eligible_as_paired_AV_parent"] is not False or report["input_modalities"] != ["audio"]
            or report["explanation_faithfulness_verified"] is not False or report["existing_ranking_labels_changed"] is not False):
        raise ValueError("Saved IEMOCAP controls/reference/run/protocol/input binding differs")
    status, effects, reference_exact = _raw_assessment(reference, raw, plan)
    logit_effects, pp_effects = _target_effects(raw, plan, status == "complete")
    if (report["status"] != status or report["effects"] != effects or report["reference_baseline_exact"] is not reference_exact
            or report["fixed_target_class"] != plan["target_class"] or report["fixed_target_index"] != audio.CLASSES.index(plan["target_class"])
            or report["fixed_target_logit_effects"] != logit_effects or report["probability_drop_pp"] != pp_effects
            or report["observations"] != raw["observations"]):
        raise ValueError("Saved baseline gate or descriptive effects differ")
    if (sha(directory / "manifest.json") != manifest_sha
            or any(sha(directory / name) != digest for name, digest in hashes.items())):
        raise ValueError("Controls bundle changed during final readback")
    return dict(report=report, raw_report=raw, verification_scope="sealed_execution_controls_evidence_only")
