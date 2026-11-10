"""Source-pinned reuse of the original 32 metadata cases for a new method.

Registration opens protocol JSON only. It does not load media, construct a
model, authenticate a gradient, or authorize a worker. Missing/failed cases
cannot be replaced. The old IG/power8 designs and results remain separate.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from .endpoint_cohort_plan import derive_endpoint_cohort_seed
from .endpoint_window_plan import _canonical, _hex, _read, _sha, _write
from .iemocap_cohort import verify_iemocap_cohort

POLICY_ID = "IEMOCAP_A000_ENDPOINT_GXI_COHORT_V1"
POLICY_SHA256 = "927934f1aa583b51159897ebcff5b849e7a93bf4dcead3fb6aaea319e289aad1"
COHORT_MANIFEST_SHA256 = "6ac3edddb5ddeeb496b69ad44cce61bb8a97cc0114701b821272916f770721bf"
COHORT_JSON_SHA256 = "833fc039f97449501f04fb7c379286a502b936651ff1128b54d0604c51fc173d"
CLASSES = ["ang", "hap", "neu", "sad"]
DROP_FIELDS = [f"{role}_{metric}_drop{suffix}" for metric, suffix in (("logit", ""), ("probability", "_pp"))
               for role in ("target", "low", "random")]
FILES = {"policy.json", "registry.json", "outcomes_not_executed.json", "registration.json"}


def read_endpoint_cohort_policy(path, *, expected_policy_sha256):
    """Require both the explicit caller pin and this reviewed method version."""
    if expected_policy_sha256 != POLICY_SHA256 or _sha(path) != expected_policy_sha256:
        raise ValueError("Externally pinned endpoint cohort policy differs")
    policy = _read(path)
    if (policy.get("policy_id") != POLICY_ID or policy.get("classes") != CLASSES
            or policy["cohort"]["manifest_sha256"] != COHORT_MANIFEST_SHA256
            or policy["cohort"]["cohort_json_sha256"] != COHORT_JSON_SHA256):
        raise ValueError("Endpoint method or exact original cohort binding differs")
    return policy


def _load_cohort(directory, *, manifest=None, splits=None):
    directory = Path(directory)
    if (not directory.is_dir() or directory.is_symlink()
            or {p.name for p in directory.iterdir()} != {"manifest.json", "execution_claim.json", "policy.json", "candidates.json", "cohort.json"}
            or any(not p.is_file() or p.is_symlink() for p in directory.iterdir())
            or _sha(directory / "manifest.json") != COHORT_MANIFEST_SHA256
            or _sha(directory / "cohort.json") != COHORT_JSON_SHA256):
        raise ValueError("Exact closed original metadata cohort inventory required")
    result = verify_iemocap_cohort(directory, manifest=manifest, splits=splits)
    cohort = result["cohort"]
    if (cohort["synthetic"] is not False or cohort["selected_counts"] != {"train": 24, "val": 8}
            or len(cohort["cases"]) != 32 or cohort["test_ids_included"] is not False):
        raise ValueError("Keep all original 24train/8val metadata cases without replacement")
    return result


def _registry(cohort):
    rows = []
    for index, case in enumerate(cohort["cases"]):
        # Preserve the entire original row, including crop/hash and exc->hap mapping.
        original = json.loads(_canonical(case))
        seed = derive_endpoint_cohort_seed(case["sample_id"])
        rows.append(dict(registry_index=index, case_id=case["case_id"], sample_id=case["sample_id"],
            partition=case["partition"], speaker=case["speaker"], session=case["session"],
            target_index=case["target_index"], target_class=case["target_class"],
            frozen_cohort_record=original,
            frozen_cohort_record_sha256=hashlib.sha256(_canonical(original) + b"\n").hexdigest(),
            endpoint_random_seed=seed,
            endpoint_random_seed_decimal=str(seed["seed"]), endpoint_random_seed_hex=f'{seed["seed"]:016x}',
            window_selection_performed=False, media_or_input_readiness="not_assessed_by_protocol_registration",
            gradient_quality="not_executed", control_execution="not_executed", effect_values=None))
    return dict(schema_version=1, work_package="ENDPOINT-COHORT-PROTOCOL-001", policy_id=POLICY_ID,
        policy_sha256=POLICY_SHA256, original_cohort_manifest_sha256=COHORT_MANIFEST_SHA256,
        original_cohort_json_sha256=COHORT_JSON_SHA256, classes=CLASSES, cases=rows,
        selected_counts={"train": 24, "val": 8},
        engineering_first_case_id=cohort["engineering_first_case_id"],
        exact_original_rows_and_order_preserved=True, new_method_uses_original_metadata_only=True,
        target_is_frozen_true_class=True, targets_from_predictions=False,
        test_ids_included=False, replacement_or_reselection_allowed=False,
        paired_AV=False, numerical_or_ranking_quality_authenticated=False,
        actual_model_execution_performed=False, execution_authorized=False,
        cohort_effects_observed=False, full_research_complete=False)


def _empty_outcomes(registry):
    return [dict(case_id=row["case_id"], status="not_executed", reason="prospective_endpoint_method_not_executed",
                 **{field: None for field in DROP_FIELDS}) for row in registry["cases"]]


def freeze_endpoint_cohort_protocol(policy_path, cohort_directory, original_manifest, original_splits,
                                    directory, *, expected_policy_sha256):
    """Bind the new design to actual original JSON and emit 32 null outcomes.

    This is one immutable registration, separate from local media readiness and
    future source-pinned model workers. It cannot confer execution eligibility.
    """
    policy_path, directory = Path(policy_path), Path(directory)
    if directory.exists():
        raise FileExistsError("Endpoint protocol registrations are immutable; choose a new directory")
    policy = read_endpoint_cohort_policy(policy_path, expected_policy_sha256=expected_policy_sha256)
    result = _load_cohort(cohort_directory, manifest=original_manifest, splits=original_splits)
    assert result["verification_scope"] == "original_JSON_metadata_and_selection_consistency"
    if (_sha(original_manifest) != policy["manifest_sha256"] or _sha(original_splits) != policy["split_sha256"]):
        raise ValueError("Original dataset/splits JSON differs")
    registry = _registry(result["cohort"])
    registration = dict(schema_version=1, registered_at=datetime.now(timezone.utc).isoformat(),
        verification_scope=result["verification_scope"], source_path=str(Path(cohort_directory).resolve()),
        original_manifest_sha256=_sha(original_manifest), original_splits_sha256=_sha(original_splits),
        source_sha256=_sha(__file__), target_seed_helper_source_sha256=_sha(Path(__file__).with_name("endpoint_cohort_plan.py")),
        actual_model_forwards=0, actual_input_backwards=0, media_opened_by_registration=False,
        prospective_for_selected_32=True, post_development_exposure_exploratory=True,
        prior_F002_case_is_not_cohort_member=all(x["sample_id"] != "Ses03F_impro01_F002" for x in registry["cases"]),
        execution_authorized=False, original_IG_or_power8_mutated_or_promoted=False)
    if _sha(policy_path) != expected_policy_sha256:
        raise ValueError("Endpoint policy changed during metadata readback")
    directory.mkdir(parents=True)
    with (directory / "policy.json").open("xb") as f:
        f.write(policy_path.read_bytes())
    _write(directory / "registry.json", registry)
    _write(directory / "outcomes_not_executed.json", _empty_outcomes(registry))
    _write(directory / "registration.json", registration)
    _write(directory / "manifest.json", dict(schema_version=1,
        files={name: dict(bytes=(directory / name).stat().st_size, sha256=_sha(directory / name)) for name in sorted(FILES)}))
    return dict(directory=str(directory.resolve()), manifest_sha256=_sha(directory / "manifest.json"), registry=registry)


def verify_endpoint_cohort_registration(directory, *, expected_manifest_sha256, cohort_directory):
    """Recompute all registered metadata and seeds, without running a model."""
    directory = Path(directory)
    if (not _hex(expected_manifest_sha256) or directory.is_symlink()
            or _sha(directory / "manifest.json") != expected_manifest_sha256
            or {p.name for p in directory.iterdir()} != FILES | {"manifest.json"}):
        raise ValueError("Externally pinned closed endpoint registration required")
    manifest = _read(directory / "manifest.json")
    if set(manifest.get("files", {})) != FILES:
        raise ValueError("Endpoint registration inventory differs")
    for name, item in manifest["files"].items():
        p = directory / name
        if (not p.is_file() or p.is_symlink() or p.stat().st_size > 1024 * 1024
                or p.stat().st_size != item["bytes"] or _sha(p) != item["sha256"]):
            raise ValueError("Endpoint registration bytes differ")
    policy = read_endpoint_cohort_policy(directory / "policy.json", expected_policy_sha256=POLICY_SHA256)
    original = _load_cohort(cohort_directory)["cohort"]
    expected = _registry(original)
    if _read(directory / "registry.json") != expected or _read(directory / "outcomes_not_executed.json") != _empty_outcomes(expected):
        raise ValueError("Frozen cases, crop identity, fixed targets, seeds or null outcomes differ")
    registration = _read(directory / "registration.json")
    if (registration.get("verification_scope") != "original_JSON_metadata_and_selection_consistency"
            or registration.get("original_manifest_sha256") != policy["manifest_sha256"]
            or registration.get("original_splits_sha256") != policy["split_sha256"]
            or registration.get("actual_model_forwards") != 0 or registration.get("actual_input_backwards") != 0
            or registration.get("media_opened_by_registration") is not False
            or registration.get("execution_authorized") is not False
            or registration.get("prior_F002_case_is_not_cohort_member") is not True):
        raise ValueError("Metadata registration scope or source identity differs")
    if _sha(directory / "manifest.json") != expected_manifest_sha256:
        raise ValueError("Endpoint registration changed during readback")
    return dict(registry=expected, registration=registration, policy=policy,
        verification_scope="pinned_metadata_and_seed_registration_not_media_gradient_or_execution")
