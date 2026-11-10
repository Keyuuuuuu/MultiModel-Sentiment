"""Derive plans under one frozen signed-IG window policy; never execute edits.

The direct parser has no verified model or numerical provenance. The optional
registered adapter first independently checks a complete fixed numerical grid.
Both return attribution-driven plans incompatible with the old manual executor.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch

from . import iemocap_analysis_view as analysis
from .iemocap_attribution import verify_iemocap_attribution
from .trace_recorder import canonical, sha

POLICY_SHA256 = "ef51b95fa00e7a8e39513f41f7a632a87b72a071b01f52065690c707de5f1a7d"
WORK_PACKAGE = "IEMOCAP-RANKED-WINDOW-PLAN-001"


def _policy(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != POLICY_SHA256:
        raise ValueError("Only the independently frozen IEMOCAP pilot v1 policy is supported")
    return json.loads(raw)


def _identity(source_identity, policy):
    keys = set(policy["windows"]["source_identity_sha256_keys"])
    if (not isinstance(source_identity, dict) or set(source_identity) != keys
            or any(not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None
                   for value in source_identity.values())):
        raise ValueError("All17 explicit lowercase SHA256 source identities are required; no defaults or guesses")
    return dict(source_identity)


def _base(policy, source_identity, sample_id, target_class):
    if not isinstance(sample_id, str) or re.fullmatch("[A-Za-z0-9_.-]+", sample_id) is None or target_class not in policy["classes"]:
        raise ValueError("One explicit safe sample identity and fixed four-class target required")
    return dict(schema_version=1, work_package=WORK_PACKAGE, policy_id=policy["policy_id"], policy_sha256=POLICY_SHA256,
        planner_source_sha256=sha(__file__),
        dataset=policy["dataset"], protocol_id=policy["protocol_id"], classes=policy["classes"], input_modalities=["audio"],
        eligible_as_paired_AV_parent=False, sample_id=sample_id, fixed_target_class=target_class,
        fixed_target_index=policy["classes"].index(target_class), seed=policy["seed"],
        source_identity=source_identity, source_identity_sha256=hashlib.sha256(canonical(source_identity)).hexdigest(),
        selection_policy=policy["windows"]["selection_policy"], attribution_driven=True,
        manual_controls_compatible=False, execution_performed=False, eligible_for_execution=False,
        registered_ranked_executor_required=True, maximum_future_forwards_per_case=policy["intervention"]["maximum_forwards_per_case"],
        primary_endpoint=policy["statistics"]["primary_endpoint"], secondary_endpoint=policy["statistics"]["secondary_endpoint"],
        future_drop_definition=policy["statistics"]["drop_definition"], intervention_effects=None,
        explanation_faithfulness_verified=False, human_emotion_causality_verified=False,
        numerical_ranking_eligibility_verified=False, cohort_membership_verified=False,
        policy_preceded_attribution_execution_verified=False, historical_development_exposure_preserved=True,
        origin="direct_unverified", source_reference_real_trained_parent=False, parent_identity_promoted_by_planner=False,
        parent_evidence_verification_scope="unverified_direct_input",
        selected_windows=None, complete_block_scores=None, random_candidates=None)


def _arrays(attribution, audio_mask):
    if isinstance(attribution, torch.Tensor):
        if attribution.dtype != torch.float32:
            raise ValueError("Original signed FP32 attribution required")
        attribution = attribution.detach().cpu().numpy()
    if isinstance(audio_mask, torch.Tensor):
        if audio_mask.dtype != torch.bool:
            raise ValueError("Original boolean valid-sample mask required")
        audio_mask = audio_mask.detach().cpu().numpy()
    if (not isinstance(attribution, np.ndarray) or attribution.dtype != np.float32
            or not isinstance(audio_mask, np.ndarray) or audio_mask.dtype != np.bool_
            or attribution.ndim != 2 or attribution.shape[0] != 1 or attribution.shape != audio_mask.shape
            or not np.isfinite(attribution).all()):
        raise ValueError("One finite signed FP32 array and exactly aligned boolean mask required")
    valid = int(audio_mask.sum())
    if not np.array_equal(audio_mask[0], np.arange(audio_mask.shape[1]) < valid):
        raise ValueError("Valid samples must be a contiguous prefix followed by right padding")
    if np.count_nonzero(attribution[~audio_mask]):
        raise ValueError("Padding attribution must remain exactly zero")
    return np.array(attribution, copy=True, order="C"), np.array(audio_mask, copy=True, order="C"), valid


def _random_digest(policy, source_identity, sample_id, target_class, block_index):
    material = dict(domain=policy["windows"]["random_domain"], seed=policy["seed"], source_identity=source_identity,
        sample_id=sample_id, target_class=target_class, target_index=policy["classes"].index(target_class), block_index=block_index)
    return hashlib.sha256(canonical(material)).hexdigest()


def derive_ranked_window_plan(attribution, audio_mask, *, sample_id, target_class, source_identity, policy_path):
    """Pure unverified parser for a fixed signed array; no model, quality or I/O proof.

    Returns exact half-open integer sample coordinates. A derived direct plan
    remains unverified even if its source descriptors look like registered SHA
    values. Tail samples never enter a score and no control is independently
    random sampling. No old manual-control API is called or made compatible.
    """
    policy = _policy(policy_path)
    source_identity = _identity(source_identity, policy)
    result = _base(policy, source_identity, sample_id, target_class)
    values, mask, valid = _arrays(attribution, audio_mask)
    if hashlib.sha256(mask.tobytes()).hexdigest() != source_identity["input_mask_sha256"]:
        raise ValueError("Provided mask identity differs from the actual original mask bytes")
    block_size, rate = policy["windows"]["block_size_samples"], policy["windows"]["sample_rate"]
    full_blocks = valid // block_size
    result.update(attribution_tensor_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
        attribution_tensor_shape=list(values.shape), sample_rate=rate, block_size_samples=block_size,
        grid_origin_sample=0, grid_stride_samples=block_size, valid_input_samples=valid,
        complete_block_count=full_blocks, excluded_tail_samples=valid % block_size,
        excluded_padding_samples=values.shape[1] - valid, authoritative_coordinates="half_open_integer_sample_indices")
    if full_blocks < policy["windows"]["minimum_complete_blocks"]:
        result.update(status="excluded_insufficient_complete_blocks")
    else:
        blocks = [dict(block_index=index, start_sample=index * block_size, end_sample_exclusive=(index + 1) * block_size,
            valid_sample_count=block_size, start_s=index * block_size / rate, end_s=(index + 1) * block_size / rate,
            signed_score=float(values[0, index * block_size:(index + 1) * block_size].sum(dtype=np.float64)))
            for index in range(full_blocks)]
        result["complete_block_scores"] = blocks
        positive = [block for block in blocks if block["signed_score"] > 0]
        if not positive:
            result.update(status="excluded_no_positive_support")
        else:
            target = min(positive, key=lambda block: (-block["signed_score"], block["block_index"]))
            remaining = [block for block in blocks if block["block_index"] != target["block_index"]]
            low = min(remaining, key=lambda block: (block["signed_score"], block["block_index"]))
            candidates = [dict(block_index=block["block_index"], selection_sha256=_random_digest(
                policy, source_identity, sample_id, target_class, block["block_index"]))
                for block in remaining if block["block_index"] != low["block_index"]]
            chosen = min(candidates, key=lambda item: (item["selection_sha256"], item["block_index"]))
            random = dict(blocks[chosen["block_index"]], selection_sha256=chosen["selection_sha256"])
            result.update(status="derived_direct_unverified", selection_order=["target", "low", "random"],
                selected_windows=dict(target=target, low=low, random=random), random_candidates=candidates,
                random_selection_kind="deterministic_sha256_not_independent_sampling_or_significance_evidence")
    if sha(policy_path) != POLICY_SHA256:
        raise ValueError("Frozen window policy changed during plan derivation")
    canonical(result)
    return result


def _registered_identity(payload):
    reference, quality = payload["reference"], payload["quality"]
    parent, sources, trace = reference["parent_identity"], reference["source_identity"], reference["reference_trace_files_sha256"]
    return dict(reference_manifest_sha256=reference["adapter_files_sha256"]["manifest.json"],
        reference_trace_sha256=trace["trace.json"], reference_receipt_sha256=trace["receipt.json"],
        reference_tensors_sha256=trace["tensors.npz"],
        **{key: parent[key] for key in ("checkpoint_sha256", "config_sha256", "validation_job_sha256", "operation_terminal_sha256", "validation_result_sha256")},
        **{key: sources[key] for key in ("manifest_sha256", "split_sha256", "prepared_sha256", "source_audio_sha256")},
        input_audio_sha256=sources["input_tensor_sha256"]["audio"], input_mask_sha256=sources["input_tensor_sha256"]["audio_mask"],
        quality_manifest_sha256=quality["source_files_sha256"]["manifest.json"],
        attribution_64_manifest_sha256=quality["attribution_sources"][-1]["raw_manifest_sha256"])


def _qualified_snapshots(payload, reference_directory, quality_directory, attribution_directories):
    """Bind fresh complete snapshots to the already verified view identities."""
    reference, quality = payload["reference"], payload["quality"]
    watched = []
    for path, expected in ((Path(reference_directory), reference["adapter_files_sha256"]),
                           (Path(quality_directory), quality["source_files_sha256"])):
        snapshot = analysis._snapshot(path)
        if snapshot != expected:
            raise ValueError("Registered reference or quality source changed after strict verification")
        watched.append((path, snapshot))
    for path, expected in zip(attribution_directories, quality["attribution_sources"]):
        path = Path(path)
        outer, raw = analysis._snapshot(path), analysis._snapshot(path / "attribution")
        if (outer["manifest.json"] != expected["outer_manifest_sha256"]
                or raw["manifest.json"] != expected["raw_manifest_sha256"]
                or hashlib.sha256(canonical(raw)).hexdigest() != expected["source_snapshot_sha256"]):
            raise ValueError("Registered attribution source changed after strict verification")
        watched.extend(((path, outer), (path / "attribution", raw)))
    return watched


def derive_registered_ranked_window_plan(reference_directory, *, quality_directory, attribution_directories, policy_path):
    """Read qualified registered evidence, then derive; no new model execution.

    Failed numeric/ranking gates return excluded_quality_gate before this
    planner reopens the 64-step ranking array. The analysis verifier itself
    necessarily reads all three raw arrays to independently check the grid.
    Cohort selection and chronology are not certified by this adapter.
    """
    policy = _policy(policy_path)
    payload = analysis.build_analysis_comparison(reference_directory, quality_directory=quality_directory,
                                                attribution_directories=attribution_directories)
    quality = payload["quality"]
    if (payload["fold"] != policy["fold"] or payload["partition"] not in policy["cohort"]["partitions"]
            or quality["fixed_target_class"] != payload["reference"]["label_name"]
            or quality["fixed_target_index"] != payload["reference"]["label_index"]):
        raise ValueError("Frozen pilot scope requires fold0 train/val and the registered ground-truth target/index")
    source_identity = _identity(_registered_identity(payload), policy)
    result = _base(policy, source_identity, payload["sample_id"], quality["fixed_target_class"])
    result.update(origin=payload["origin"], synthetic=payload["synthetic"],
        source_reference_real_trained_parent=payload["real_trained_parent"],
        parent_evidence_verification_scope="sealed_reference_execution_not_current_parent_reload",
        source_verification_scope=payload["verification_scope"], source_quality_status=quality["status"],
        source_ranking_status=quality["ranking_status"], raw_ranking_array_accessed=False,
        quality_arrays_independently_recomputed_by_verifier=True)
    if quality["numerically_supported_under_policy"] is not True or quality["ranking_eligible"] is not True:
        result.update(status="excluded_quality_gate")
        if sha(policy_path) != POLICY_SHA256:
            raise ValueError("Frozen policy changed during failed-quality verification")
        return result
    watched = _qualified_snapshots(payload, reference_directory, quality_directory, attribution_directories)
    final = Path(attribution_directories[-1])
    before = next(snapshot for path, snapshot in watched if path == final)
    raw = verify_iemocap_attribution(final, reference_directory=reference_directory)
    if (analysis._snapshot(final) != before or raw["adapter_report"]["raw_manifest_sha256"] != source_identity["attribution_64_manifest_sha256"]
            or raw["report"]["steps"] != 64):
        raise ValueError("Original registered 64-step attribution identity differs")
    tensors = raw["tensors"]
    values, mask = tensors["attribution.npz"]["attribution"], tensors["inputs.npz"]["audio_mask"]
    audio_values = tensors["inputs.npz"]["audio"]
    if hashlib.sha256(audio_values.contiguous().numpy().tobytes()).hexdigest() != source_identity["input_audio_sha256"]:
        raise ValueError("Qualified ranking input differs from the registered audio identity")
    derived = derive_ranked_window_plan(values, mask, sample_id=payload["sample_id"], target_class=quality["fixed_target_class"],
        source_identity=source_identity, policy_path=policy_path)
    result.update(derived)
    result.update(origin=payload["origin"], synthetic=payload["synthetic"], source_reference_real_trained_parent=payload["real_trained_parent"],
        parent_evidence_verification_scope="sealed_reference_execution_not_current_parent_reload",
        numerical_ranking_eligibility_verified=True, source_quality_status=quality["status"], source_ranking_status=quality["ranking_status"],
        source_verification_scope=payload["verification_scope"], raw_ranking_array_accessed=True,
        quality_arrays_independently_recomputed_by_verifier=True)
    if result["status"] == "derived_direct_unverified":
        result["status"] = "derived_registered_numerically_qualified"
    if analysis._snapshot(final) != before or sha(policy_path) != POLICY_SHA256:
        raise ValueError("Frozen source or policy changed before derived plan publication")
    for path, snapshot in watched:
        if analysis._snapshot(path) != snapshot:
            raise ValueError("Complete registered source snapshot changed before derived plan publication")
    canonical(result)
    return result
