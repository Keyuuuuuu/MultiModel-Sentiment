"""Read the frozen exclusions' declared directions and realized FP32 stencils."""

import argparse
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median
import zipfile

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
AUDIT_PATH = HERE.parent / "FROZEN_AUDIO_NUMERIC_AUDIT_20261109R1/numeric_R1.json"
AUDIT_SHA = "b7eaf0aaa1a1b3b642c032a094fa0debf96462b73e057da93cec944a7b9fcbe6"
PRODUCER = HERE.parent / "ENDPOINT_COHORT_TRAIN_EXECUTION_001_20261105/p"
OUTPUT = HERE / "directions_R1.json"
STEPS = ("0.0001", "0.00003", "0.00001")
CLASSES = ["ang", "hap", "neu", "sad"]
IDENTITY = ("case_id", "sample_id", "partition", "target_class")
MAX_FILE = 2_500_000
BIN_COUNT = 80


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def tensor_sha(values):
    return sha(values.tobytes(order="C"))


def read(path, pin):
    target = path.resolve(strict=True)
    length = target.stat().st_size
    require(target.is_relative_to(ROOT) and target.is_file() and not path.is_symlink()
            and 0 < length <= MAX_FILE and length == pin.get("bytes", length), f"Out of scope: {path}")
    raw = target.read_bytes()
    require(len(raw) == length and sha(raw) == pin["sha256"], f"Saved bytes differ: {path}")
    return raw


def source(path, raw):
    return {"path": path.relative_to(ROOT).as_posix(), "bytes": len(raw), "sha256": sha(raw)}


def read_source(pin):
    return read(ROOT / pin["path"], pin)


def arrays(raw, expected):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        members = archive.infolist()
        require(sorted(member.filename for member in members) == sorted(f"{key}.npy" for key in expected)
                and sum(member.file_size for member in members) <= MAX_FILE, "Unexpected NPZ members or size")
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        return {key: archive[key] for key in expected}


def match(left, right, message):
    require(math.isclose(left, right, rel_tol=2e-12, abs_tol=1e-12), message)


def read_case(row, policy):
    proof = row["proof"]
    case_file = ROOT / proof["case_manifest"]["path"]
    directory = case_file.parent
    require(case_file.name == "manifest.json" and directory.parent == PRODUCER
            and row["partition"] == "train", "Only registered excluded train case paths are permitted")
    case_manifest = json.loads(read_source(proof["case_manifest"]))["files"]
    worker = json.loads(read_source(proof["worker_manifest"]))["files"]
    quality = json.loads(read_source(proof["quality_manifest"]))["files"]
    report = json.loads(read_source(proof["quality_report"]))
    verdict = json.loads(read_source(proof["reader_verdict"]))
    for key in ("worker_manifest", "quality_manifest", "quality_report"):
        name = (ROOT / proof[key]["path"]).relative_to(directory).as_posix()
        require(case_manifest[name]["sha256"] == proof[key]["sha256"], f"Case does not pin {key}")
    require(verdict["status"] == "passed" and verdict["endpoint_status"] == row["status"]
            and verdict["case_id"] == row["case_id"] and verdict["actual_trained_parent_bound"] is True
            and verdict["manifest_sha256"] == proof["case_manifest"]["sha256"], "Independent source verdict differs")

    bound = {key: value for key, value in proof.items() if isinstance(value, dict)}

    def member(key, name):
        pin = case_manifest[name]
        require(pin == worker[name], f"Worker and case pin differ: {name}")
        path = directory / name
        raw = read(path, pin)
        bound[key] = source(path, raw)
        return raw

    local = json.loads(member("local_plan_manifest", "local_plan/manifest.json"))["files"]
    require(case_manifest["local_plan/manifest.json"] == quality["plan_evidence/manifest.json"]
            and report["plan_manifest_sha256"] == bound["local_plan_manifest"]["sha256"],
            "Quality dossier local-plan manifest pin differs")

    def local_member(key, name):
        require(local[name] == case_manifest["local_plan/" + name] == quality["plan_evidence/" + name],
                f"Local and quality-plan pins differ: {name}")
        return member(key, "local_plan/" + name)

    def quality_member(key, name):
        require(quality[name] == case_manifest["quality/" + name], f"Quality pin differs: {name}")
        return member(key, "quality/" + name)

    plan = json.loads(local_member("plan", "plan.json"))
    original_record = plan["provided_frozen_cohort_record"]
    target = plan["target_index"]
    require(all(row[key] == plan[key] == original_record[key] for key in IDENTITY)
            and all(report[key] == row[key] for key in ("case_id", "sample_id", "target_class"))
            and plan["classes"] == report["classes"] == CLASSES
            and CLASSES[target] == row["target_class"] and report["target_index"] == original_record["target_index"] == target
            and plan["sample_rate"] == original_record["sample_rate"] == 16000
            and plan["numerical_policy"] == policy
            and plan["h_decimals"] == list(STEPS) and plan["assessment_h"] == list(STEPS[1:])
            and plan["seed"] == 2026 and plan["bit_generator"] == "PCG64"
            and plan["direction_count"] == 2 and plan["point_count"] == 12
            and plan["point_order"] == "direction_then_h_then_plus_minus"
            and plan["target_score"] == "raw_frozen_true_class_logit", "Frozen direction or target definition differs")
    require(json.loads(quality_member("policy", "policy.json")) == policy
            and bound["policy"]["sha256"] == report["policy_sha256"] == plan["numerical_policy_sha256"],
            "Frozen quality threshold policy differs")
    x, gradient, mask = arrays(local_member("inputs", "inputs.npz"), ("x", "raw_gradient", "mask")).values()
    directions = arrays(local_member("directions", "directions.npz"), ("directions",))["directions"]
    points = arrays(local_member("points", "points.npz"), ("points",))["points"]
    logits = arrays(quality_member("logits", "logits.npz"), ("logits",))["logits"]
    observations = json.loads(quality_member("observations", "observations.json"))
    require(bound["logits"]["sha256"] == report["logits_sha256"]
            and bound["observations"]["sha256"] == report["observations_sha256"], "Quality observation pin differs")
    count = plan["valid_samples"]
    require(x.ndim == 2 and x.shape[0] == 1 and BIN_COUNT <= count <= x.shape[1] <= 48000
            and x.shape == tuple(plan["input_shape"]) == gradient.shape == mask.shape
            and mask.dtype == np.bool_ and mask[0, :count].all() and not mask[0, count:].any()
            and original_record["last_source_sample_exclusive"] - original_record["first_source_sample"] == count
            and directions.dtype == np.int8 and directions.shape == (2, *x.shape)
            and np.all(np.abs(directions[:, 0, :count]) == 1) and not directions[:, 0, count:].any()
            and points.shape == (12, *x.shape) and logits.shape == (12, 4)
            and all(value.dtype == np.dtype("<f4") and np.isfinite(value).all()
                    for value in (x, gradient, points, logits)), "Saved tensor shape, valid prefix or dtype differs")
    require(tensor_sha(x) == plan["input_tensor_sha256"] and tensor_sha(gradient) == plan["raw_gradient_sha256"]
            and tensor_sha(mask) == plan["mask_sha256"]
            and [tensor_sha(direction) for direction in directions] == plan["direction_sha256"],
            "Saved direction, mask, input or gradient words differ")
    require(len(plan["points"]) == len(observations) == 12, "Missing frozen stencil observations")
    for index, (point, observed) in enumerate(zip(plan["points"], observations, strict=True)):
        step, sign = STEPS[(index % 6) // 2], ("plus" if index % 2 == 0 else "minus")
        require(point["index"] == index and point["direction_index"] == index // 6
                and point["h_decimal"] == step and point["sign"] == sign
                and point["input_tensor_sha256"] == tensor_sha(points[index])
                and points[index, 0, count:].tobytes() == x[0, count:].tobytes()
                and observed == {**{k: row[k] for k in ("case_id", "sample_id", "target_class")},
                                 "target_index": target, "point_id": point["point_id"],
                                 "input_tensor_sha256": point["input_tensor_sha256"]}, "Saved stencil observation differs")

    bounds = [i * count // BIN_COUNT for i in range(BIN_COUNT + 1)]
    bins = [{"start_sample": start, "end_sample": end} for start, end in zip(bounds[:-1], bounds[1:], strict=True)]
    reports = {(item["direction_index"], item["h_decimal"]): item
               for item in report["numerical_results"]["pairs"] if item["role"] == "assessment"}
    audited = {(item["direction"], item["step"]): item for item in row["pairs"]}
    require(len(audited) == len(reports) == 4 and report["numerical_results"]["admission_status"] == row["status"]
            and report["numerical_results"]["numerically_supported_under_policy"] is False,
            "Original exclusion or assessment set differs")
    grad = gradient[0, :count].astype(np.float64)
    direction_rows = []
    for index, stored_direction in enumerate(directions[:, 0, :count]):
        nominal = stored_direction.astype(np.float64)
        nominal_dot = math.fsum((grad * nominal).tolist())
        steps = []
        for step_number, step in enumerate(STEPS[1:], start=1):
            first = index * 6 + step_number * 2
            effective = (points[first, 0, :count].astype(np.float64)
                         - points[first + 1, 0, :count].astype(np.float64)) / (2 * float(step))
            deviation = effective - nominal
            effective_dot = math.fsum((grad * effective).tolist())
            correction = math.fsum((grad * deviation).tolist())
            maximum = float(np.max(np.abs(deviation)))
            saved = reports[index, step]
            audit = audited[index, step]
            require(saved["plus_point_id"] == plan["points"][first]["point_id"]
                    and saved["minus_point_id"] == plan["points"][first + 1]["point_id"]
                    and (saved["target_plus_logit"], saved["target_minus_logit"])
                    == (float(logits[first, target]), float(logits[first + 1, target]))
                    and (saved["finite_difference_FP64"], saved["effective_gradient_dot"],
                         saved["residual_FD_minus_effective_dot"], saved["absolute_error"],
                         saved["absolute_error_limit"], saved["numerical_agreement"], saved["resolved_above_declared_floor"])
                    == tuple(audit[key] for key in ("fd", "dot", "residual", "error", "limit", "agreement", "resolved"))
                    and saved["effective_direction_nominal_max_abs"] == maximum,
                    "Saved assessment or realized maximum differs")
            match(nominal_dot, saved["nominal_gradient_dot"], "Nominal gradient dot differs")
            match(effective_dot, audit["dot"], "Effective gradient dot differs")
            match(correction, saved["effective_minus_nominal_dot"], "Mechanical dot correction differs")
            steps.append({**audit,
                          "nominal_dot": saved["nominal_gradient_dot"],
                          "effective_minus_nominal_dot": correction,
                          "effective_minus_nominal_dot_abs": abs(correction),
                          "mechanical_correction_over_abs_residual": abs(correction) / audit["error"] if audit["error"] else None,
                          "realized_step_rms_global": rms(effective),
                          "effective_deviation_rms_global": rms(deviation),
                          "effective_deviation_max_abs": maximum,
                          "effective_deviation_rms": [rms(deviation[b["start_sample"]:b["end_sample"]]) for b in bins]})
        direction_summary = row["directions"][index]
        require(direction_summary["direction"] == index, "Direction order differs")
        direction_rows.append({**direction_summary, "assessed_steps": steps,
                               "nominal_rms": [rms(nominal[b["start_sample"]:b["end_sample"]]) for b in bins],
                               "nominal_mean": [float(np.mean(nominal[b["start_sample"]:b["end_sample"]])) for b in bins]})
    return {**{key: row[key] for key in (*IDENTITY, "status", "failure_reasons", "local_quality_status")},
            "target_index": target, "valid_samples": count, "sample_rate": plan["sample_rate"],
            "source_samples": [original_record["first_source_sample"], original_record["last_source_sample_exclusive"]],
            "bins": bins, "directions": direction_rows, "proof": bound}


def rms(values):
    return math.sqrt(math.fsum((values * values).tolist()) / len(values))


def extrema(values):
    return {"min": min(values), "median": median(values), "max": max(values)}


def build():
    raw = read(AUDIT_PATH, {"sha256": AUDIT_SHA})
    audit = json.loads(raw)
    require(Counter((row["partition"], row["status"]) for row in audit["rows"])
            == {("train", "complete"): 17, ("train", "excluded_quality_gate"): 7, ("val", "withheld"): 8},
            "Original train and withheld validation coverage differs")
    rows = [read_case(row, audit["policy"]) for row in audit["rows"] if row["status"] == "excluded_quality_gate"]
    steps = [step for row in rows for direction in row["directions"] for step in direction["assessed_steps"]]
    failed = [step for step in steps if not step["agreement"]]
    ratios = [step["mechanical_correction_over_abs_residual"] for step in failed]
    require(len(steps) == 28 and failed and all(value is not None for value in ratios)
            and all(value == 1.0 for row in rows for direction in row["directions"]
                    for value in direction["nominal_rms"]), "Expected dense Rademacher coverage differs")
    summary = {"train_excluded_cases": len(rows), "train_complete_not_read": 17, "validation_withheld_not_read": 8,
               "assessed_rows": len(steps), "agreement_failed_assessed_rows": len(failed),
               "direction_stability_failed": sum(not d["stable"] for row in rows for d in row["directions"]),
               "failed_rows_abs_mechanical_dot_correction": extrema([s["effective_minus_nominal_dot_abs"] for s in failed]),
               "failed_rows_abs_fd_effective_residual": extrema([s["error"] for s in failed]),
               "failed_rows_correction_over_abs_residual": extrema(ratios),
               "failed_rows_correction_smaller_than_abs_residual": sum(ratio < 1 for ratio in ratios),
               "precision": "Saved finite FP32 stencil, gradient and target logits; FP64 effective direction using the declared decimal step parsed as binary64; math.fsum over binary64 products for the mechanical correction. Residuals/flags from the independently pinned original assessment."}
    return {"schema_version": "frozen_train_exclusion_directions.v1", "rows": rows, "summary": summary,
            "sources": {"numeric_audit": source(AUDIT_PATH, raw)},
            "scope": {"bins": "Half-open model-crop sample intervals [floor(i*N/80),floor((i+1)*N/80)), valid prefix only.",
                      "nominal": "Seeded Rademacher direction; valid coordinates are ±1, so every RMS is exactly one. Signed bin mean only describes sign balance.",
                      "effective_deviation": "RMS of (saved plus−minus)/(2h)−nominal, a mechanical difference on the normalized-input stencil. It does not measure local model response, saliency, attribution, or the location/cause of failure.",
                      "global_comparison": "Whole-crop fixed-class logit derivatives and their policy comparisons. The original effective prediction already accounts for realized perturbations; descriptive correction ratios do not identify other sources of residual.",
                      "eligibility": "All seven stay excluded; no new admission, attribution, ranking or explanation claim."},
            "model_calls": 0, "validation_tensor_reads": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = build()
    rendered = (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if args.check:
        require(OUTPUT.read_bytes() == rendered, "Exclusion directions byte readback differs")
    else:
        with OUTPUT.open("xb") as stream:
            stream.write(rendered)
    print(sha(rendered), json.dumps(result["summary"], ensure_ascii=True))


if __name__ == "__main__":
    main()
