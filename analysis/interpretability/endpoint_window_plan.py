"""Pure endpoint-gradient window candidates and exact FP32 edited inputs.

This module authenticates arithmetic, not a model, derivative execution, media,
numerical gradient quality, IG, power8, ranking qualification or faithfulness.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

WORK_PACKAGE = "ENDPOINT-WINDOW-PLAN-001"
CLASSES = ["ang", "hap", "neu", "sad"]
TARGET_INDEX = 2
SAMPLE_RATE = 16000
BLOCK_SIZE = 3200
SEED = 2026
MAX_SAMPLES = 1000000
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
PLAN_FILES = ("policy.json", "plan.json", "inputs.npz", "conditions.npz")
CONDITION_ORDER = ["original", "identity", "target_zero", "low_zero", "random_zero"]


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _tensor_sha(value):
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _write(path, value):
    with Path(path).open("xb") as stream:
        stream.write(_canonical(value) + b"\n")


def _read(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate endpoint JSON field")
            result[key] = value
        return result
    path = Path(path)
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("Bounded endpoint JSON required")
    value = json.loads(path.read_text("utf-8"), object_pairs_hook=pairs)
    _canonical(value)
    return value


def endpoint_window_policy():
    """Return the explicit tool policy proposal; an outer scope must preregister it."""
    return dict(schema_version=1, policy_id="endpoint_signed_gxi_zero_window_3200_v1",
        proposal_status="tool_contract_suggestion_requires_outer_preregistration",
        classes=CLASSES.copy(), target_index=TARGET_INDEX, target_class="neu", sample_rate=SAMPLE_RATE,
        block_size_samples=BLOCK_SIZE, grid_origin_sample=0, grid_stride_samples=BLOCK_SIZE,
        minimum_complete_blocks=3, valid_mask="nonempty_contiguous_prefix_then_right_padding",
        candidate_method="signed_endpoint_gradient_x_input", product_dtype="float32",
        reduction_dtype="float64", padding_gxi="canonical_positive_zero",
        target_rule="maximum_signed_score_strictly_positive_then_smallest_block_index",
        low_rule="minimum_signed_score_excluding_target_then_smallest_block_index",
        low_control_semantics="minimum_signed_score_not_low_absolute_importance",
        random_rule="PCG64_seed_2026_choice_of_ascending_indices_excluding_target_and_low",
        random_seed=SEED, random_bit_generator="PCG64", excluded_tail=True,
        coordinates="integer_samples_end_exclusive_seconds_derived_only",
        edit_domain="already_normalized_model_input", edit="set_selected_window_to_FP32_positive_zero",
        renormalize=False, alter_mask=False, alter_label=False,
        condition_order=CONDITION_ORDER.copy(), ineligible_condition_order=CONDITION_ORDER[:2],
        matched_support="three_disjoint_full_valid_3200_sample_windows",
        energy_or_content_matching=False, input_energy_diagnostics_change_selection=False,
        max_samples_resource_bound=MAX_SAMPLES,
        actual_parent_or_execution_source_authenticated=False,
        numerical_gradient_quality_authenticated=False, IG_or_power8_qualification=False,
        explanation_faithfulness_verified=False)


def _inputs(x, gradient, mask):
    if (not isinstance(x, np.ndarray) or not isinstance(gradient, np.ndarray) or not isinstance(mask, np.ndarray)
            or x.dtype != np.float32 or gradient.dtype != np.float32 or mask.dtype != np.bool_
            or x.ndim != 2 or x.shape[0] != 1 or not 1 <= x.shape[1] <= MAX_SAMPLES
            or gradient.shape != x.shape or mask.shape != x.shape or not mask.any()
            or not np.isfinite(x).all() or not np.isfinite(gradient).all()):
        raise ValueError("One aligned finite FP32 [1,T] input/gradient and nonempty bool mask required")
    valid = int(mask.sum())
    if not np.array_equal(mask[0], np.arange(x.shape[1]) < valid):
        raise ValueError("Valid mask must be a contiguous prefix followed by right padding")
    return valid


def _derive(x, gradient, mask, expected_gxi_sha256):
    valid = _inputs(x, gradient, mask)
    if expected_gxi_sha256 is not None and not _hex(expected_gxi_sha256):
        raise ValueError("Explicit expected gxi identity must be a lowercase SHA256")
    gxi = np.zeros_like(x)
    with np.errstate(over="ignore", invalid="ignore"):
        gxi[mask] = np.multiply(x[mask], gradient[mask], dtype=np.float32)
    if not np.isfinite(gxi).all():
        raise ValueError("Nonfinite FP32 signed gradient times input")
    gxi_sha = _tensor_sha(gxi)
    if expected_gxi_sha256 is not None and gxi_sha != expected_gxi_sha256:
        raise ValueError("Expected saved gxi bytes differ from FP32 endpoint arithmetic")
    count = valid // BLOCK_SIZE
    blocks = []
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
        generator = np.random.Generator(np.random.PCG64(SEED))
        random_position = int(generator.choice(len(random_candidates)))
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
        rows.append(dict(index=index, condition=name, input_tensor_sha256=_tensor_sha(value),
            edited_window=window.copy() if window is not None else None,
            assigned_support_samples=BLOCK_SIZE if window is not None else 0,
            changed_samples_by_original_bits=int(np.count_nonzero(value.view(np.uint32) != x.view(np.uint32))),
            mask_sha256=_tensor_sha(mask), target_index=TARGET_INDEX, target_class="neu"))
        conditions.append(value)
    plan = dict(schema_version=1, work_package=WORK_PACKAGE,
        study_scope="single_case_exploratory_endpoint_gradient_x_input_window_intervention",
        planner_source_sha256=_sha(__file__), policy_sha256=hashlib.sha256(_canonical(endpoint_window_policy()) + b"\n").hexdigest(),
        numpy_version=np.__version__, classes=CLASSES.copy(), target_index=TARGET_INDEX, target_class="neu",
        sample_rate=SAMPLE_RATE, block_size_samples=BLOCK_SIZE, seed=SEED, bit_generator="PCG64",
        candidate_method="signed_endpoint_gradient_x_input", product_dtype="float32", reduction_dtype="float64",
        input_shape=list(x.shape), input_tensor_sha256=_tensor_sha(x), raw_gradient_sha256=_tensor_sha(gradient),
        mask_sha256=_tensor_sha(mask), gxi_sha256=gxi_sha, provided_expected_gxi_sha256=expected_gxi_sha256,
        valid_samples=valid, complete_block_count=count, excluded_tail_samples=valid % BLOCK_SIZE,
        excluded_tail_start_sample=count * BLOCK_SIZE, excluded_tail_end_sample_exclusive=valid,
        excluded_padding_samples=x.shape[1] - valid, complete_block_scores=blocks,
        target_candidates_descending=target_order, low_candidates_ascending_excluding_target=low_order,
        random_candidates_ascending_excluding_target_low=random_candidates, random_selected_position=random_position,
        random_choice_recipe="Generator(PCG64(2026)).choice(len(ascending_candidates))",
        selected_windows=selected, status=status, eligible=eligible, numerical_candidate_selection_only=True,
        low_control_semantics="minimum_signed_score_not_low_absolute_importance",
        matched_dimensions=["3200_valid_samples", "0.2_seconds", "pairwise_nonoverlapping"],
        energy_or_content_matching=False, input_energy_diagnostics_change_selection=False,
        condition_order=list(names), required_eligible_condition_order=CONDITION_ORDER.copy(), conditions=rows,
        matched_window_width_valid_support_and_nonoverlap_verified=bool(eligible),
        padding_input_original_bytes_preserved=True, mask_and_fixed_target_unchanged=True,
        normalized_input_window_zero_only=True, renormalization_or_clipping=False,
        actual_parent_or_execution_source_authenticated=False, numerical_gradient_quality_authenticated=False,
        full_gradient_certificate=False, IG_or_power8_qualification=False, ranking_qualification_authenticated=False,
        intervention_execution_performed=False, explanation_faithfulness_verified=False,
        human_emotion_causality_verified=False)
    return plan, gxi, np.stack(conditions)


def plan_endpoint_window_interventions(x, raw_gradient, mask, directory, *, sample_rate=SAMPLE_RATE,
                                        target_index=TARGET_INDEX, expected_gxi_sha256=None):
    """Freeze all blocks, selection order and 5 exact inputs (2 when ineligible)."""
    if type(sample_rate) is not int or sample_rate != SAMPLE_RATE or type(target_index) is not int or target_index != TARGET_INDEX:
        raise ValueError("This endpoint window policy fixes 16000Hz and target2 / neu")
    _inputs(x, raw_gradient, mask)
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError("Endpoint plans are immutable; use a new directory")
    x, gradient, mask = (np.array(value, copy=True, order="C") for value in (x, raw_gradient, mask))
    plan, gxi, conditions = _derive(x, gradient, mask, expected_gxi_sha256)
    plan["created_at"] = datetime.now(timezone.utc).isoformat()
    directory.mkdir(parents=True)
    _write(directory / "policy.json", endpoint_window_policy())
    _write(directory / "plan.json", plan)
    with (directory / "inputs.npz").open("xb") as stream:
        np.savez(stream, x=x, raw_gradient=gradient, mask=mask, gxi=gxi)
    with (directory / "conditions.npz").open("xb") as stream:
        np.savez(stream, conditions=conditions)
    inventory = {name: dict(bytes=(directory / name).stat().st_size, sha256=_sha(directory / name)) for name in PLAN_FILES}
    _write(directory / "manifest.json", dict(schema_version=1, files=inventory))
    return dict(plan=plan, conditions=conditions, gxi=gxi, directory=str(directory.resolve()),
        manifest_sha256=_sha(directory / "manifest.json"))


def _arrays(path, keys):
    with zipfile.ZipFile(path) as archive:
        if sum(item.file_size for item in archive.infolist()) > MAX_ARCHIVE_BYTES:
            raise ValueError("Endpoint array evidence exceeds resource bound")
    with np.load(path, allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)) or set(archive.files) != set(keys):
            raise ValueError("Endpoint array fields differ")
        return {key: np.array(archive[key], copy=True) for key in keys}


def verify_endpoint_window_plan(directory, *, expected_manifest_sha256=None):
    """Independently recalculate scores, random choice, hashes and edit boundaries."""
    directory = Path(directory)
    if expected_manifest_sha256 is not None and (not _hex(expected_manifest_sha256)
            or _sha(directory / "manifest.json") != expected_manifest_sha256):
        raise ValueError("Externally fixed endpoint manifest differs")
    if set(p.name for p in directory.iterdir()) != set(PLAN_FILES) | {"manifest.json"}:
        raise ValueError("Endpoint plan requires a closed file inventory")
    manifest = _read(directory / "manifest.json")
    if manifest.get("schema_version") != 1 or set(manifest.get("files", {})) != set(PLAN_FILES):
        raise ValueError("Endpoint manifest inventory differs")
    for name, item in manifest["files"].items():
        path = directory / name
        if path.is_symlink() or path.stat().st_size != item["bytes"] or _sha(path) != item["sha256"]:
            raise ValueError("Endpoint saved bytes changed")
    policy = _read(directory / "policy.json")
    if _canonical(policy) != _canonical(endpoint_window_policy()):
        raise ValueError("Endpoint fixed policy differs")
    plan = _read(directory / "plan.json")
    inputs = _arrays(directory / "inputs.npz", ("x", "raw_gradient", "mask", "gxi"))
    saved_conditions = _arrays(directory / "conditions.npz", ("conditions",))["conditions"]
    computed, gxi, conditions = _derive(inputs["x"], inputs["raw_gradient"], inputs["mask"], plan.get("provided_expected_gxi_sha256"))
    observed = dict(plan)
    stamp = observed.pop("created_at", None)
    if (not isinstance(stamp, str) or len(stamp) > 64
            or datetime.fromisoformat(stamp).utcoffset() != timezone.utc.utcoffset(None)):
        raise ValueError("Endpoint creation timestamp must be UTC")
    if (_canonical(observed) != _canonical(computed) or inputs["gxi"].dtype != np.float32
            or inputs["gxi"].shape != gxi.shape or inputs["gxi"].tobytes() != gxi.tobytes()
            or saved_conditions.dtype != np.float32 or saved_conditions.shape != conditions.shape
            or saved_conditions.tobytes() != conditions.tobytes()):
        raise ValueError("Endpoint scores, selection, gradient product or edited inputs differ")
    return dict(plan=plan, conditions=saved_conditions, gxi=inputs["gxi"], inputs=inputs,
        directory=str(directory.resolve()), manifest_sha256=_sha(directory / "manifest.json"))
