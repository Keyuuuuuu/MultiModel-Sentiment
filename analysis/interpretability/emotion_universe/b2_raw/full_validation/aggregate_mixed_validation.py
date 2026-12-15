"""Read back accepted CREMA-D B2 results and aggregate a fixed Fold 0 cohort."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from freeze_validation_manifest import B2_RUN, C010, MAE, SEEDS, sha256

HERE = Path(__file__).resolve().parent
CONDITIONS = ("clean", "zero_top", "zero_match", *(f"noise_{seed}_{window}" for seed in SEEDS for window in ("top", "match")))
N_BOOTSTRAP = 5000
BOOTSTRAP_SEED = 20261125


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def probability_vector(values, n):
    require(len(values) == n and all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in values), "malformed probability vector")
    require(abs(sum(values) - 1.0) <= 3e-6, "probability vector not normalized")
    return values


from functools import lru_cache


@lru_cache(maxsize=None)
def qualified_gate(path, digest):
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        return False
    record = path / "rtx_comparison" / ("gate_" + digest + ".json")
    if not record.is_file() or sha256(record) != digest:
        return False
    gate = read(record)
    return gate["passed"] and gate["numeric_agreement"] and gate["faster"] and "3060" in gate["gpu_name"]


def accepted_backend(source, case):
    if source["precision"] == "cpu_fp32":
        return True
    if source["precision"] != "cuda_fp32" or source.get("tf32") is not False or "3060" not in source.get("gpu_model", ""):
        return False
    return qualified_gate(case.parent.parent, source.get("device_comparison_sha256", ""))


def readback(row, result, case, classes, weights):
    sid = row["sample_id"]
    fixed = row["fixed_class_index"]
    inp = read(case / "input_receipt.json")
    windows = inp["windows"]
    require(result["sample_id"] == inp["sample_id"] == sid and result["split"] == inp["split"] == "fold0_val", "case/split differs")
    require(result["classes"] == classes and result["fixed_class"] == inp["fixed_class"] == row["fixed_class"] == classes[fixed],
            "fixed class differs from frozen B1 class")
    require(result["fixed_class_source"] == "Archived full-val B1 l_pred", "wrong class-source claim")
    require(inp["fixed_class_index"] == fixed and inp["preparation"] == row["preparation"], "prepared input identity differs")
    require(result["prepared_sha256"] == inp["rebuilt_npz_sha256"]
            and inp["original_manifest_npz_sha256"] == row["prepared_sha256"], "prepared digest differs")
    require(result["windows"] == windows and windows["duration_samples"] == 4000, "result windows differ")
    seen = set()
    witness = row["historical_window_witness"]
    for name in ("top", "match"):
        window = windows[name]
        start, end = window["start_sample"], window["end_sample"]
        require(start >= 0 and start % 4000 == 0 and end == start + 4000 and end <= row["audio_samples"] and start not in seen,
                "window is not a distinct valid historical grid point")
        require(window["historical_rms"] == witness[name + "_rms"]
                and window["start_s"] == start / 16000 and window["end_s"] == end / 16000, "RMS witness or time address differs")
        seen.add(start)
    gap = witness["match_rel_rms_diff"]
    require(windows["match_relative_error"] == gap and windows["within_15pct_rms_gap"] == (gap <= .15), "archived RMS pair differs")
    require(result["checkpoint"] == (B2_RUN / "fit/best.pt").as_posix()
            and result["checkpoint_sha256"] == weights["fusion"], "wrong fusion checkpoint")
    require(result["uses_actual_raw_visual_without_substitution"] is True, "raw visual stage missing")
    backends = []
    for key, location in (("audio", C010), ("visual", MAE)):
        path = case / (key + ".json")
        source = read(path)
        require(sha256(path) == result["stage1_artifacts_sha256"][key], key + " provenance digest differs")
        require(source["sample_id"] == sid and source["split"] == "fold0_val" and source["classes"] == classes
                and accepted_backend(source, case) and source["prepared_sha256"] == result["prepared_sha256"]
                and source["checkpoint"] == location.as_posix() and source["checkpoint_sha256"] == weights[key], key + " model identity differs")
        backends.append((source["precision"], source.get("device_comparison_sha256")))
        if key == "audio":
            audio = source["conditions"]
            require(set(audio) == set(CONDITIONS) and source["windows"] == windows, "audio conditions not complete")
            require(audio["clean"]["mode"] == "clean", "bad audio baseline metadata")
            for name in ("top", "match"):
                zero = audio[f"zero_{name}"]
                require(zero["mode"] == "prenorm_zero" and zero["window"] == name and zero["replacement_window_rms"] == 0,
                        "zero metadata outside protocol")
                for seed in SEEDS:
                    noise = audio[f"noise_{seed}_{name}"]
                    original_rms = windows[name]["rms"]
                    require(noise["mode"] == "energy_matched_noise" and noise["window"] == name and noise["seed"] == seed
                            and math.isclose(noise["original_window_rms"], original_rms, rel_tol=2e-6, abs_tol=2e-9)
                            and math.isclose(noise["replacement_window_rms"], original_rms, rel_tol=1e-5, abs_tol=2e-9),
                            "noise seed or RMS outside protocol")
    require(backends[0] == backends[1], "branch device or pilot evidence differs within a case")
    adjudication = case / "adjudication.json"
    if adjudication.is_file():
        note = read(adjudication)
        require(backends[0][0] == note["selected_backend"] == "cpu_fp32" and note["sample_id"] == sid
                and qualified_gate(case.parent.parent, note["gate_sha256"])
                and note["cpu_fusion_sha256"] == sha256(case / "fusion.json")
                and bool(note["affected"]), "boundary case lacks applicable CPU readback")
    conditions = result["conditions"]
    require(set(conditions) == set(CONDITIONS), "incomplete fusion conditions")
    baseline = probability_vector(conditions["clean"]["learnable_probs"], len(classes))[fixed]
    drops = {}
    for key, value in conditions.items():
        delta = baseline - probability_vector(value["learnable_probs"], len(classes))[fixed]
        require(abs(delta - value["fixed_class_drop"]) <= 6e-8, "fixed class drop does not reconstruct")
        drops[key] = delta * 100
    err = result["absolute_clean_probability_error_vs_cached"]
    require(math.isfinite(err) and 0.0 <= err <= 1.0, "invalid baseline cache error")
    return {
        "sample_id": sid, "actor": row["speaker"], "fixed_class": row["fixed_class"], "rms_gap": gap, "backend": source["precision"], "cpu_boundary_readback": (case / "adjudication.json").is_file(),
        "strict15": gap <= .15, "drops_pp": drops, "clean_cache_error_pp": err * 100,
        "clean_cache_same_argmax": result["clean_argmax_same_as_cached"],
    }


def stage_status(case, row):
    receipt = case / "input_receipt.json"
    if not receipt.is_file():
        issue = case / "input_issue.json"
        if issue.is_file():
            reason = read(issue)
            require(reason.get("sample_id") == row["sample_id"], "input issue belongs to another sample")
            return "input_issue", reason.get("reason")
        return "awaiting_input", None
    if not (case / "audio.json").is_file():
        return "awaiting_audio", None
    if set(read(case / "audio.json")["conditions"]) != set(CONDITIONS):
        return "incomplete_audio", None
    if not (case / "visual.json").is_file():
        return "awaiting_visual", None
    return "awaiting_fusion", None


def describe(rows):
    """Paired utterance metrics, with whole-actor weighted intervals."""
    if not rows:
        return None
    groups = defaultdict(list)
    operator_metrics = ["zero"] + [f"noise_{seed}" for seed in SEEDS]
    for row in rows:
        d = row["drops_pp"]
        margins = {op: d[op + "_match"] - d[op + "_top"] for op in operator_metrics}
        median = statistics.median([margins[f"noise_{seed}"] for seed in SEEDS])
        actual = {
            **{op + "_margin_pp": value for op, value in margins.items()},
            **{op + "_reverse_pct": 100 * (value > 0) for op, value in margins.items()},
            **{op + "_reverse_and_drops_pct": 100 * (value > 0 and d[op + "_match"] > 0) for op, value in margins.items()},
            **{op + "_tie_pct": 100 * (value == 0) for op, value in margins.items()},
            **{f"noise_{seed}_minus_zero_reverse_pp": 100 * ((margins[f"noise_{seed}"] > 0) - (margins["zero"] > 0)) for seed in SEEDS},
            "noise_median_margin_pp": median,
            "noise_median_reverse_pct": 100 * (median > 0),
            "noise_any_seed_reverse_pct": 100 * any(margins[op] > 0 for op in operator_metrics[1:]),
            "noise_all_seeds_reverse_pct": 100 * all(margins[op] > 0 for op in operator_metrics[1:]),
        }
        groups[row["actor"]].append(actual)
    names = tuple(next(iter(groups.values()))[0])
    sums = [(len(g), [sum(r[name] for r in g) for name in names]) for _, g in sorted(groups.items())]
    point = {name: sum(t[1][i] for t in sums) / len(rows) for i, name in enumerate(names)}
    rng = random.Random(BOOTSTRAP_SEED)
    samples = [[] for _ in names]
    for _ in range(N_BOOTSTRAP):
        clusters = rng.choices(sums, k=len(sums))
        n = sum(size for size, _ in clusters)
        for target, col in zip(samples, zip(*(vals for _, vals in clusters), strict=True), strict=True):
            target.append(sum(col) / n)
    ci = {}
    for name, column in zip(names, samples, strict=True):
        intervals = statistics.quantiles(column, n=40, method="inclusive")
        ci[name] = [intervals[0], intervals[-1]]
    return {"n": len(rows), "actors": len(sums), "metrics": point, "actor_paired_bootstrap_95": ci}


def markdown(stage):
    lines = ["# CREMA-D B2 Fold 0 验证集回读", "",
             f"完成校验的五种子配对为 {stage['accepted_n']}/{stage['expected_n']} 句，涵盖 {stage['accepted_actors']}/18 名演员。"
             f"其中 {stage['accepted_strict15_n']} 句的原窗 RMS 相对差不超过 15%。", ""]
    if stage["status"] != "complete":
        lines += ["当前仍在执行，以下是工序状态。全折统计与区间待所有锁定样本通过回读后生成。", ""]
        lines += [f"- {name}：{count} 句" for name, count in stage["nonaccepted_by_status"].items()]
    else:
        lines += ["反转按固定 B1 原始融合类计算，表示对照窗干预后的 B2 融合概率低于目标窗。", "",
                  "| 范围 | 样本数 | 置零 | " + " | ".join(f"噪声 {seed}" for seed in SEEDS) + " | 五种子中位排序 |",
                  "| --- | ---: | ---: |" + " ---: |" * (len(SEEDS) + 1)]
        for key, label in (("all", "全验证集"), ("rms_le_15pct", "RMS 差 ≤15%")):
            score = stage["statistics"][key]
            if score is None:
                continue
            cols = ["zero_reverse_pct", *(f"noise_{seed}_reverse_pct" for seed in SEEDS), "noise_median_reverse_pct"]
            formatted = []
            for col in cols:
                point = score["metrics"][col]
                lo, hi = score["actor_paired_bootstrap_95"][col]
                formatted.append(f"{point:.2f}% [{lo:.2f}, {hi:.2f}]")
            lines.append(f"| {label} | {score['n']} | " + " | ".join(formatted) + " |")
        lines += ["", f"区间按演员整组有放回重采样 {N_BOOTSTRAP} 次。同一句的五个噪声种子属于重复测量。"
                  "每个种子的完整配对效应、任一／所有种子反转比例及正式缓存对照见全量 JSON。"]
    lines += ["", "逐例向量的固定类别降幅由原始与各条件概率独立复算，存于 accepted_pair_effects.csv。"]
    return "\n".join(lines) + "\n"


def snapshot(args):
    lock = read(args.readiness)
    require(sha256(args.manifest) == lock["freeze_manifest_sha256"], "frozen cohort hash changed")
    records = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8-sig").splitlines() if line]
    ids = {r["sample_id"] for r in records}
    require(len(records) == len(ids) == 1460 and len({r["speaker"] for r in records}) == 18, "frozen cohort size differs")
    require(all(r["speaker"] == r["sample_id"].split("_")[0] for r in records), "invalid actor identity")
    files = lock["fit_metadata"]
    weights = {k: files[p.with_name("fit_summary.json").as_posix()]["recorded_weight_sha256"]
               for k, p in (("audio", C010), ("visual", MAE), ("fusion", B2_RUN / "fit/best.pt"))}
    require(all(isinstance(h, str) and len(h) == 64 for h in weights.values()), "missing frozen weight identity")
    require(set(lock["noise_seeds"]) == set(SEEDS), "frozen noise seeds changed")
    unexpected = sorted(p.parent.name for p in args.cases.glob("*/fusion.json") if p.parent.name not in ids)
    require(not unexpected, "fusion outputs contain IDs outside frozen val: " + ", ".join(unexpected))
    accepted, details = [], []
    for row in records:
        sid = row["sample_id"]
        case = args.cases / sid
        p = case / "fusion.json"
        try:
            if p.is_file():
                accepted.append(readback(row, read(p), case, lock["classes"], weights))
                continue
            status, reason = stage_status(case, row)
        except (OSError, RuntimeError, ValueError, TypeError, IndexError, KeyError) as error:
            status, reason = "rejected_readback", str(error)
        details.append({"sample_id": sid, "status": status, **({"reason": reason} if reason else {})})
    complete = len(accepted) == len(records)
    counts = Counter(row["status"] for row in details)
    stage = {
        "backend_counts": dict(Counter(r["backend"] for r in accepted)), "cpu_boundary_readback_n": sum(r["cpu_boundary_readback"] for r in accepted), "expected_n": len(records), "status": "complete" if complete else "incomplete",
        "accepted_n": len(accepted), "accepted_actors": len({r["actor"] for r in accepted}),
        "accepted_strict15_n": sum(r["strict15"] for r in accepted),
        "nonaccepted_by_status": dict(sorted(counts.items())),
        "nonaccepted": details, "statistics": None,
        "lineage": {"manifest_sha256": lock["freeze_manifest_sha256"], "checkpoint_sha256": weights,
                    "seeds": SEEDS, "unit": "paired utterance inside actor", "fold": 0},
    }
    if complete:
        stage["statistics"] = {
            "all": describe(accepted), "rms_le_15pct": describe([r for r in accepted if r["strict15"]]),
            "admitted_clean_max_deviation_pp": max(r["clean_cache_error_pp"] for r in accepted),
            "admitted_clean_same_argmax_n": sum(r["clean_cache_same_argmax"] for r in accepted),
            "bootstrap_replicates": N_BOOTSTRAP, "bootstrap_seed": BOOTSTRAP_SEED,
        }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "full_validation_aggregation.json"
    path.write_text(json.dumps(stage, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    require(read(path) == stage, "aggregate output did not read back")
    csv_path = args.out / "accepted_pair_effects.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "actor", "fixed_class", "rms_gap_pct", "strict15", "clean_cache_error_pp",
                         "clean_cache_same_argmax", *(k + "_drop_pp" for k in CONDITIONS)])
        for r in accepted:
            writer.writerow([r["sample_id"], r["actor"], r["fixed_class"], 100*r["rms_gap"], r["strict15"],
                             r["clean_cache_error_pp"], r["clean_cache_same_argmax"],
                             *(r["drops_pp"][k] for k in CONDITIONS)])
    (args.out / "REPORT.md").write_text(markdown(stage), encoding="utf-8")
    print(json.dumps({k: stage[k] for k in ("status", "expected_n", "accepted_n", "accepted_actors", "accepted_strict15_n", "nonaccepted_by_status")},
                     ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=HERE / "manifest.jsonl")
    p.add_argument("--readiness", type=Path, default=HERE / "readiness.json")
    p.add_argument("--cases", type=Path, default=HERE / "cases")
    p.add_argument("--out", type=Path, default=HERE / "aggregate")
    snapshot(p.parse_args())


if __name__ == "__main__":
    main()
