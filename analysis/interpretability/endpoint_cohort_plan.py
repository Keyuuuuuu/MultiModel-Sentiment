"""Four-class, frozen-label endpoint windows; arithmetic and bytes only.

The caller supplies already frozen cohort bindings and the target derivative.
This planner does not authenticate those sources, execute a model, certify a
gradient, or select a target from a prediction. Original ``exc`` labels are
deliberately not compared: the cohort's frozen four-class mapping is authoritative
for this contract, including exc -> hap. All source authentication remains outer.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from . import endpoint_window_plan as _base

WORK_PACKAGE = "ENDPOINT-COHORT-PLAN-001"
CLASSES = ["ang", "hap", "neu", "sad"]
SAMPLE_RATE = 16000
BLOCK_SIZE = 3200
MAX_SAMPLES = 48000
BASE_SEED = 2026
SEED_DOMAIN = "IEMOCAP_A000_ENDPOINT_COHORT_WINDOWS_V1"
SEED_RECIPE = ("canonical_UTF8_JSON(sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)"
    "({domain,base_seed:2026,sample_id})->SHA256->first_8_bytes_big_endian_unsigned_uint64"
    "->Generator(PCG64(seed)).choice(len(ascending_candidates))_once")
FROZEN_COHORT_JSON_SHA256 = "833fc039f97449501f04fb7c379286a502b936651ff1128b54d0604c51fc173d"
PLAN_FILES = _base.PLAN_FILES
CONDITION_ORDER = _base.CONDITION_ORDER.copy()


def _sample_id(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 256 or any(ord(c) < 32 for c in value):
        raise ValueError("A bounded stable sample_id without control characters is required")
    return value


def derive_endpoint_cohort_seed(sample_id):
    """Derive a local uint64 seed; no RNG is read or advanced by this helper."""
    sample_id = _sample_id(sample_id)
    message = dict(domain=SEED_DOMAIN, base_seed=BASE_SEED, sample_id=sample_id)
    digest = hashlib.sha256(_base._canonical(message)).digest()
    seed = int.from_bytes(digest[:8], "big", signed=False)
    return dict(seed=seed, seed_decimal=str(seed), seed_hex=f"{seed:016x}", digest_sha256=digest.hex(),
        sample_id_sha256=hashlib.sha256(sample_id.encode("utf-8")).hexdigest(),
        domain=SEED_DOMAIN, base_seed=BASE_SEED, recipe=SEED_RECIPE)


def endpoint_cohort_window_policy():
    """Same arithmetic/edit policy, with fixed cohort labels and per-ID seeds."""
    policy = _base.endpoint_window_policy()
    for name in ("target_index", "target_class", "random_seed"):
        policy.pop(name)
    policy.update(policy_id="endpoint_cohort_frozen_label_signed_gxi_zero_window_3200_v1",
        allowed_target_indices=[0, 1, 2, 3], classes=CLASSES.copy(),
        target_binding="exact_frozen_cohort_record_target_index_and_target_class_not_prediction_argmax",
        original_label_mapping="use_frozen_four_class_target_fields_including_exc_to_hap",
        random_rule="one_local_PCG64_draw_from_ascending_indices_excluding_target_and_low",
        random_seed_recipe=SEED_RECIPE, random_seed_domain=SEED_DOMAIN, random_base_seed=BASE_SEED,
        max_samples_resource_bound=MAX_SAMPLES, max_crop_seconds=3,
        provided_cohort_binding_only=True, frozen_cohort_source_authenticated=False,
        gradient_target_or_execution_source_authenticated=False)
    return policy


def _inputs(x, gradient, mask):
    valid = _base._inputs(x, gradient, mask)
    if x.shape[1] > MAX_SAMPLES:
        raise ValueError("Cohort input including padding must not exceed 48000 samples / 3 seconds")
    return valid


def _binding(sample_id, target_index, record, cohort_manifest_sha256, cohort_json_sha256, valid):
    sample_id = _sample_id(sample_id)
    if type(target_index) is not int or target_index not in range(4):
        raise ValueError("Fixed cohort target_index must be an integer in 0..3, excluding bool")
    if not _base._hex(cohort_manifest_sha256) or not _base._hex(cohort_json_sha256):
        raise ValueError("Externally fixed cohort manifest and cohort JSON SHA256 bindings are required")
    if not isinstance(record, dict):
        raise ValueError("A frozen cohort record is required")
    encoded = _base._canonical(record)
    if len(encoded) > 65536:
        raise ValueError("Bounded frozen cohort record required")
    record = json.loads(encoded)
    if (record.get("sample_id") != sample_id or type(record.get("target_index")) is not int
            or record["target_index"] != target_index or record.get("target_class") != CLASSES[target_index]):
        raise ValueError("Target must exactly equal this sample's frozen cohort target, never argmax")
    if record.get("partition") not in ("train", "val"):
        raise ValueError("Frozen cohort partition must be train or val; no test selection")
    for field in ("case_id", "speaker", "session"):
        if not isinstance(record.get(field), str) or not 1 <= len(record[field]) <= 512:
            raise ValueError("Frozen cohort case_id, speaker and session are required")
    if not _base._hex(record.get("selection_sha256")):
        raise ValueError("Frozen cohort selection SHA256 is required")
    if any(field in record and record[field] is not True for field in ("selected", "eligible")):
        raise ValueError("The provided frozen cohort record must be selected and eligible")
    if ("prepared_samples" in record and (type(record["prepared_samples"]) is not int or record["prepared_samples"] != valid)
            or "sample_rate" in record and (type(record["sample_rate"]) is not int or record["sample_rate"] != SAMPLE_RATE)):
        raise ValueError("Prepared cohort sample count or rate differs from the provided input")
    return dict(sample_id=sample_id, case_id=record["case_id"], partition=record["partition"],
        target_index=target_index, target_class=CLASSES[target_index],
        provided_frozen_cohort_record=record,
        provided_frozen_cohort_record_sha256=hashlib.sha256(encoded + b"\n").hexdigest(),
        provided_cohort_manifest_sha256=cohort_manifest_sha256,
        provided_cohort_json_sha256=cohort_json_sha256)


def _derive(x, gradient, mask, binding, expected_gxi_sha256, expected_input_sha256):
    """Thin adaptation of the sealed single-target arithmetic; no model code."""
    valid = _inputs(x, gradient, mask)
    for name, value in (("gxi", expected_gxi_sha256), ("input", expected_input_sha256)):
        if value is not None and not _base._hex(value):
            raise ValueError("Expected " + name + " identity must be a lowercase SHA256")
    if expected_input_sha256 is not None and _base._tensor_sha(x) != expected_input_sha256:
        raise ValueError("Expected saved input bytes differ")
    gxi = np.zeros_like(x)
    with np.errstate(over="ignore", invalid="ignore"):
        gxi[mask] = np.multiply(x[mask], gradient[mask], dtype=np.float32)
    if not np.isfinite(gxi).all():
        raise ValueError("Nonfinite FP32 signed gradient times input")
    gxi_sha = _base._tensor_sha(gxi)
    if expected_gxi_sha256 is not None and gxi_sha != expected_gxi_sha256:
        raise ValueError("Expected saved gxi bytes differ from FP32 endpoint arithmetic")
    count, blocks = valid // BLOCK_SIZE, []
    for i in range(count):
        values = x[0, i * BLOCK_SIZE:(i + 1) * BLOCK_SIZE]
        values64 = values.astype(np.float64)
        squared_l2 = float(np.square(values64).sum(dtype=np.float64))
        blocks.append(dict(block_index=i, start_sample=i * BLOCK_SIZE, end_sample_exclusive=(i + 1) * BLOCK_SIZE,
            start_s=i * BLOCK_SIZE / SAMPLE_RATE, end_s=(i + 1) * BLOCK_SIZE / SAMPLE_RATE,
            valid_sample_count=BLOCK_SIZE,
            signed_score=float(gxi[0, i * BLOCK_SIZE:(i + 1) * BLOCK_SIZE].sum(dtype=np.float64)),
            input_l1=float(np.abs(values64).sum(dtype=np.float64)), input_l2=float(np.sqrt(squared_l2)),
            input_rms=float(np.sqrt(squared_l2 / BLOCK_SIZE)), original_nonzero_samples=int(np.count_nonzero(values)),
            zeroing_actual_changed_samples_by_bits=int(np.count_nonzero(values.view(np.uint32)))))
    target_order = sorted(range(count), key=lambda i: (-blocks[i]["signed_score"], i))
    low_order, random_candidates, random_position, selected = [], [], None, None
    eligible = count >= 3 and blocks[target_order[0]]["signed_score"] > 0
    if count < 3:
        status = "ineligible_insufficient_complete_blocks"
    elif not eligible:
        status = "ineligible_no_positive_signed_support"
    else:
        status = "eligible_unverified_endpoint_window_candidates"
        target = target_order[0]
        low_order = sorted((i for i in range(count) if i != target), key=lambda i: (blocks[i]["signed_score"], i))
        low = low_order[0]
        random_candidates = [i for i in range(count) if i not in (target, low)]
        rng = np.random.Generator(np.random.PCG64(derive_endpoint_cohort_seed(binding["sample_id"])["seed"]))
        random_position = int(rng.choice(len(random_candidates)))
        selected = dict(target=blocks[target].copy(), low=blocks[low].copy(),
            random=blocks[random_candidates[random_position]].copy())
    names = CONDITION_ORDER if eligible else CONDITION_ORDER[:2]
    conditions, rows = [], []
    for index, name in enumerate(names):
        value = x.copy()
        role = name.removesuffix("_zero")
        window = selected[role] if role in ("target", "low", "random") else None
        if window is not None:
            value[0, window["start_sample"]:window["end_sample_exclusive"]] = np.float32(0)
        rows.append(dict(index=index, condition=name, input_tensor_sha256=_base._tensor_sha(value),
            edited_window=window.copy() if window is not None else None,
            assigned_support_samples=BLOCK_SIZE if window is not None else 0,
            changed_samples_by_original_bits=int(np.count_nonzero(value.view(np.uint32) != x.view(np.uint32))),
            mask_sha256=_base._tensor_sha(mask), target_index=binding["target_index"], target_class=binding["target_class"]))
        conditions.append(value)
    seed = derive_endpoint_cohort_seed(binding["sample_id"])
    plan = dict(schema_version=1, work_package=WORK_PACKAGE,
        study_scope="frozen_cohort_label_exploratory_endpoint_gradient_x_input_window_intervention",
        planner_source_sha256=_base._sha(__file__), arithmetic_contract_dependency_source_sha256=_base._sha(_base.__file__),
        policy_sha256=hashlib.sha256(_base._canonical(endpoint_cohort_window_policy()) + b"\n").hexdigest(),
        numpy_version=np.__version__, classes=CLASSES.copy(), **binding,
        sample_rate=SAMPLE_RATE, block_size_samples=BLOCK_SIZE, max_samples_resource_bound=MAX_SAMPLES,
        seed=seed["seed"], seed_decimal=seed["seed_decimal"], seed_hex=seed["seed_hex"],
        random_seed_derivation=seed, bit_generator="PCG64",
        candidate_method="signed_endpoint_gradient_x_input", product_dtype="float32", reduction_dtype="float64",
        input_shape=list(x.shape), input_tensor_sha256=_base._tensor_sha(x), raw_gradient_sha256=_base._tensor_sha(gradient),
        mask_sha256=_base._tensor_sha(mask), gxi_sha256=gxi_sha, provided_expected_gxi_sha256=expected_gxi_sha256,
        provided_expected_input_sha256=expected_input_sha256,
        valid_samples=valid, complete_block_count=count, excluded_tail_samples=valid % BLOCK_SIZE,
        excluded_tail_start_sample=count * BLOCK_SIZE, excluded_tail_end_sample_exclusive=valid,
        excluded_padding_samples=x.shape[1] - valid, complete_block_scores=blocks,
        target_candidates_descending=target_order, low_candidates_ascending_excluding_target=low_order,
        random_candidates_ascending_excluding_target_low=random_candidates, random_selected_position=random_position,
        random_choice_recipe=SEED_RECIPE, selected_windows=selected, status=status, eligible=eligible,
        eligibility_scope="only_block_count_and_strictly_positive_signed_support_not_model_or_gradient_quality",
        invalid_numeric_target_input_or_binding="failure_not_eligibility_exclusion", numerical_candidate_selection_only=True,
        low_control_semantics="minimum_signed_score_not_low_absolute_importance",
        matched_dimensions=["3200_valid_samples", "0.2_seconds", "pairwise_nonoverlapping"],
        energy_or_content_matching=False, input_energy_diagnostics_change_selection=False,
        condition_order=list(names), required_eligible_condition_order=CONDITION_ORDER.copy(), conditions=rows,
        matched_window_width_valid_support_and_nonoverlap_verified=bool(eligible),
        padding_input_original_bytes_preserved=True, mask_and_fixed_target_unchanged=True,
        normalized_input_window_zero_only=True, renormalization_or_clipping=False,
        provided_cohort_binding_only=True, frozen_cohort_source_authenticated=False,
        actual_parent_or_execution_source_authenticated=False, numerical_gradient_quality_authenticated=False,
        gradient_target_or_execution_source_authenticated=False, full_gradient_certificate=False,
        IG_or_power8_qualification=False, ranking_qualification_authenticated=False,
        intervention_execution_performed=False, explanation_faithfulness_verified=False, human_emotion_causality_verified=False)
    return plan, gxi, np.stack(conditions)


def plan_endpoint_cohort_interventions(x, raw_gradient, mask, directory, *, sample_id, target_index,
        frozen_cohort_record, expected_cohort_manifest_sha256, cohort_json_sha256=FROZEN_COHORT_JSON_SHA256,
        sample_rate=SAMPLE_RATE, expected_gxi_sha256=None, expected_input_sha256=None):
    """Freeze exact inputs using a provided frozen true-class target, never argmax."""
    if type(sample_rate) is not int or sample_rate != SAMPLE_RATE:
        raise ValueError("Cohort window policy fixes sample_rate=16000")
    valid = _inputs(x, raw_gradient, mask)
    binding = _binding(sample_id, target_index, frozen_cohort_record, expected_cohort_manifest_sha256, cohort_json_sha256, valid)
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError("Cohort endpoint plans are immutable; use a new directory")
    x, gradient, mask = (np.array(value, copy=True, order="C") for value in (x, raw_gradient, mask))
    plan, gxi, conditions = _derive(x, gradient, mask, binding, expected_gxi_sha256, expected_input_sha256)
    plan["created_at"] = datetime.now(timezone.utc).isoformat()
    directory.mkdir(parents=True)
    _base._write(directory / "policy.json", endpoint_cohort_window_policy())
    _base._write(directory / "plan.json", plan)
    with (directory / "inputs.npz").open("xb") as stream:
        np.savez(stream, x=x, raw_gradient=gradient, mask=mask, gxi=gxi)
    with (directory / "conditions.npz").open("xb") as stream:
        np.savez(stream, conditions=conditions)
    inventory = {name: dict(bytes=(directory / name).stat().st_size, sha256=_base._sha(directory / name)) for name in PLAN_FILES}
    _base._write(directory / "manifest.json", dict(schema_version=1, files=inventory))
    return dict(plan=plan, conditions=conditions, gxi=gxi, directory=str(directory.resolve()),
        manifest_sha256=_base._sha(directory / "manifest.json"))


def verify_endpoint_cohort_plan(directory, *, expected_manifest_sha256=None, expected_cohort_manifest_sha256=None,
        expected_cohort_json_sha256=None, expected_frozen_cohort_record_sha256=None):
    """Recompute the complete plan and all bytes; external bindings stay provided."""
    directory = Path(directory)
    if expected_manifest_sha256 is not None and (not _base._hex(expected_manifest_sha256)
            or _base._sha(directory / "manifest.json") != expected_manifest_sha256):
        raise ValueError("Externally fixed cohort endpoint manifest differs")
    if set(p.name for p in directory.iterdir()) != set(PLAN_FILES) | {"manifest.json"}:
        raise ValueError("Cohort endpoint plan requires a closed file inventory")
    manifest = _base._read(directory / "manifest.json")
    if manifest.get("schema_version") != 1 or set(manifest.get("files", {})) != set(PLAN_FILES):
        raise ValueError("Cohort endpoint manifest inventory differs")
    for name, item in manifest["files"].items():
        path = directory / name
        if path.is_symlink() or path.stat().st_size != item["bytes"] or _base._sha(path) != item["sha256"]:
            raise ValueError("Cohort endpoint saved bytes changed")
    if _base._canonical(_base._read(directory / "policy.json")) != _base._canonical(endpoint_cohort_window_policy()):
        raise ValueError("Cohort endpoint fixed policy differs")
    plan = _base._read(directory / "plan.json")
    for expected, key in ((expected_cohort_manifest_sha256, "provided_cohort_manifest_sha256"),
            (expected_cohort_json_sha256, "provided_cohort_json_sha256"),
            (expected_frozen_cohort_record_sha256, "provided_frozen_cohort_record_sha256")):
        if expected is not None and (not _base._hex(expected) or expected != plan.get(key)):
            raise ValueError("Externally fixed cohort source binding differs")
    inputs = _base._arrays(directory / "inputs.npz", ("x", "raw_gradient", "mask", "gxi"))
    saved_conditions = _base._arrays(directory / "conditions.npz", ("conditions",))["conditions"]
    valid = _inputs(inputs["x"], inputs["raw_gradient"], inputs["mask"])
    binding = _binding(plan.get("sample_id"), plan.get("target_index"), plan.get("provided_frozen_cohort_record"),
        plan.get("provided_cohort_manifest_sha256"), plan.get("provided_cohort_json_sha256"), valid)
    computed, gxi, conditions = _derive(inputs["x"], inputs["raw_gradient"], inputs["mask"], binding,
        plan.get("provided_expected_gxi_sha256"), plan.get("provided_expected_input_sha256"))
    observed = dict(plan)
    stamp = observed.pop("created_at", None)
    if (not isinstance(stamp, str) or len(stamp) > 64
            or datetime.fromisoformat(stamp).utcoffset() != timezone.utc.utcoffset(None)):
        raise ValueError("Cohort endpoint creation timestamp must be UTC")
    if (_base._canonical(observed) != _base._canonical(computed) or inputs["gxi"].dtype != np.float32
            or inputs["gxi"].shape != gxi.shape or inputs["gxi"].tobytes() != gxi.tobytes()
            or saved_conditions.dtype != np.float32 or saved_conditions.shape != conditions.shape
            or saved_conditions.tobytes() != conditions.tobytes()):
        raise ValueError("Cohort endpoint scores, target, seed, provenance or exact edited inputs differ")
    return dict(plan=plan, conditions=saved_conditions, gxi=inputs["gxi"], inputs=inputs,
        directory=str(directory.resolve()), manifest_sha256=_base._sha(directory / "manifest.json"))
