"""Independent matched-device comparison and single-writer transfer of pending rows."""
import contextlib
import csv
import json
import math
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np

import rtx_validation as exp
from prepare_full_validation import HERE, read, write, sha256

OUT = exp.OUT
LIMIT = exp.LIMIT


def compare_result(reference, candidate, fixed):
    maxes = dict.fromkeys(("max_fused_probability", "max_audio_probability", "max_visual_probability",
                           "max_logit", "max_embedding", "direction_mismatches", "argmax_mismatches"), 0)
    ref, trial = [read(path / "fusion.json") for path in (reference, candidate)]
    same_fields = ("sample_id", "classes", "checkpoint_sha256", "prepared_sha256", "windows", "fixed_class")
    if any(ref[k] != trial[k] for k in same_fields):
        raise ValueError("Pilot fusion provenance changed")
    def check(a, b, field, labels=False):
        a, b = np.array(a), np.array(b)
        if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError("Compared arrays differ in shape or have nonfinite values")
        maxes[field] = max(maxes[field], float(np.max(np.abs(a - b))))
        if labels:
            maxes["argmax_mismatches"] += int(a.argmax() != b.argmax())
    for cond in exp.base.CONDITIONS:
        check(ref["conditions"][cond]["learnable_probs"], trial["conditions"][cond]["learnable_probs"],
              "max_fused_probability", True)
        if cond != "clean":
            a = ref["conditions"][cond]["fixed_class_drop"]
            b = trial["conditions"][cond]["fixed_class_drop"]
            maxes["direction_mismatches"] += int(np.sign(a) != np.sign(b))
    ma, mb = exp.margins(ref, fixed), exp.margins(trial, fixed)
    maxes["direction_mismatches"] += sum(int(np.sign(ma[op]) != np.sign(mb[op])) for op in ma)
    for branch in ("audio", "visual"):
        a, b = [read(path / (branch + ".json")) for path in (reference, candidate)]
        if any(a[k] != b[k] for k in ("sample_id", "classes", "checkpoint_sha256", "prepared_sha256")):
            raise ValueError("Pilot branch input/weight identity changed")
        a, b = [(o["conditions"] if branch == "audio" else {"clean": o["clean"]}) for o in (a, b)]
        for cond in a:
            x, y = a[cond], b[cond]
            if branch == "audio" and x["input_sha256"] != y["input_sha256"]:
                raise ValueError("Actual perturbation differs")
            if x["sequence_shape"] != y["sequence_shape"]:
                raise ValueError("Branch sequence shape differs")
            check(x["probabilities"], y["probabilities"], "max_" + branch + "_probability", True)
            check(x["logits"], y["logits"], "max_logit")
            check(x["backbone_embed"], y["backbone_embed"], "max_embedding")
    return maxes


def compare():
    cpu, gpu = [read(OUT / ("latest_" + k + ".json")) for k in ("cpu", "cuda")]
    for report, expected in ((cpu, "cpu"), (gpu, "cuda")):
        if (report["device"] != expected or report["samples"] != list(exp.PILOT) or report["tf32"]
                or not report["fp32"] or report["source_sha256"] != sha256(Path(exp.__file__))):
            raise ValueError("Pilot identity or FP32 configuration changed")
    rows = []
    for sid in exp.PILOT:
        stored = exp.REAL_CASES / sid
        idx = read(stored / "input_receipt.json")["fixed_class_index"]
        cpu_result, gpu_result = [OUT / r["folder"] / sid for r in (cpu, gpu)]
        rows.append({"sample_id": sid, "cpu_vs_gpu": compare_result(cpu_result, gpu_result, idx),
                     "stored_vs_cpu": compare_result(stored, cpu_result, idx),
                     "stored_vs_gpu": compare_result(stored, gpu_result, idx)})
    groups = [r[pair] for r in rows for pair in ("cpu_vs_gpu", "stored_vs_cpu", "stored_vs_gpu")]
    errors = {key: (sum(x[key] for x in groups) if key.endswith("mismatches") else max(x[key] for x in groups))
              for key in groups[0]}
    thresholds = {"max_fused_probability": LIMIT, "max_audio_probability": LIMIT, "max_visual_probability": LIMIT,
                  "max_logit": 5e-4, "max_embedding": 1e-3, "direction_mismatches": 0, "argmax_mismatches": 0}
    timing = {
        "cpu_seconds": cpu["seconds"], "gpu_seconds": gpu["seconds"],
        "end_to_end_speedup": cpu["seconds"] / gpu["seconds"],
        "cpu_forward_seconds": cpu["forward_seconds"], "gpu_forward_seconds": gpu["forward_seconds"],
        "forward_speedup": cpu["forward_seconds"] / gpu["forward_seconds"],
        "cpu_stage_seconds": cpu["stage_seconds"], "gpu_stage_seconds": gpu["stage_seconds"],
    }
    agreement = all(errors[k] <= thresholds[k] for k in thresholds)
    faster = min(timing["end_to_end_speedup"], timing["forward_speedup"]) > 1
    report = {
        "schema_version": 1, "passed": agreement and faster, "numeric_agreement": agreement, "faster": faster,
        "samples": list(exp.PILOT), "conditions_per_sample": 13, "thresholds": thresholds, "timing": timing,
        "errors": errors, "gpu_name": gpu["gpu_name"], "torch": {"cpu": cpu["torch"], "cuda": gpu["torch"]},
        "cuda_build": gpu["cuda_build"], "precision": "FP32; TF32 off; C010 + MAE-DFER on chosen device, fusion on CPU",
        "timing_scope": "Same four fresh rows in order, no output reuse; seconds include checkpoint checks and loading, input preparation, inference, fusion, output I/O. Python imports excluded.",
        "pilot_runs": {"cpu": cpu["folder"], "cuda": gpu["folder"]}, "rows": rows,
        "source_sha256": gpu["source_sha256"],
    }
    write(OUT / "benchmark.json", report)
    digest = sha256(OUT / "benchmark.json")
    sealed = OUT / ("gate_" + digest + ".json")
    if not sealed.exists():
        shutil.copyfile(OUT / "benchmark.json", sealed)
    if sha256(sealed) != digest:
        raise ValueError("Pilot record copy changed")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if not report["passed"]:
        raise ValueError("Benchmark did not qualify the GPU for handoff")
    return digest


@contextlib.contextmanager
def queue_lock():
    import msvcrt
    with (HERE / "queue_run.lock").open("r+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("Original CPU queue still owns the writer lock") from error
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def publish(source, target):
    if target.exists():
        if sha256(target) != sha256(source):
            raise ValueError(f"Conflicting previously saved output: {target}")
        return
    try:
        os.link(source, target)
    except OSError:
        temp = target.with_suffix(".publish-tmp")
        shutil.copyfile(source, temp)
        temp.replace(target)


def near_boundary(result, idx):
    # A target-vs-match margin or clean-vs-condition drop is the difference of two probabilities.
    # Use the preregistered vector tolerance for both terms, including exact ties.
    at_risk = [op for op, margin in exp.margins(result, idx).items() if abs(margin) <= 2 * LIMIT]
    for op in exp.OPS:
        for win in ("top", "match"):
            key = op + "_" + win
            if abs(result["conditions"][key]["fixed_class_drop"]) <= 2 * LIMIT:
                at_risk.append(key + "_drop")
    return at_risk


def process_batch(repo, batch, classes, val, gate):
    gpu_stage = OUT / "candidate_results"
    cpu_stage = OUT / "boundary_readback"
    missing = [r for r in batch if not (gpu_stage / r["sample_id"] / "fusion.json").exists()]
    if missing:
        exp.inference(repo, missing, classes, val, "cuda", gpu_stage, gate)
    boundary = []
    for row in batch:
        sid = row["sample_id"]
        trial = read(gpu_stage / sid / "fusion.json")
        risk = near_boundary(trial, row["fixed_class_index"])
        if risk:
            boundary.append((row, risk))
    verify = [r for r, risk in boundary if not (cpu_stage / r["sample_id"] / "fusion.json").is_file()]
    if verify:
        exp.inference(repo, verify, classes, val, "cpu", cpu_stage)
    close = {row["sample_id"]: risk for row, risk in boundary}
    for row in batch:
        sid, idx = row["sample_id"], row["fixed_class_index"]
        dest = exp.REAL_CASES / sid
        if sid in close:
            source = cpu_stage / sid
            g, c = [read(folder / sid / "fusion.json") for folder in (gpu_stage, cpu_stage)]
            report = {"sample_id": sid, "selected_backend": "cpu_fp32", "reason": "within two FP32 probability tolerances",
                      "threshold": 2 * LIMIT, "affected": close[sid], "gate_sha256": gate,
                      "gpu_margins": exp.margins(g, idx), "cpu_margins": exp.margins(c, idx),
                      "gpu_fusion_sha256": sha256(gpu_stage / sid / "fusion.json"),
                      "cpu_fusion_sha256": sha256(cpu_stage / sid / "fusion.json")}
            write(dest / "adjudication.json", report)
        else:
            source = gpu_stage / sid
        for stage in ("audio", "visual", "fusion"):
            publish(source / (stage + ".json"), dest / (stage + ".json"))
        if not exp.base.completed_fusion(row):
            raise ValueError(f"{sid} did not publish")


def remaining(repo, batch_size):
    import aggregate_mixed_validation as agg
    from run_validation_queue import snapshot
    if batch_size < 1:
        raise ValueError("Positive batch size required")
    gate = sha256(OUT / "benchmark.json")
    cert = read(OUT / ("gate_" + gate + ".json"))
    if (not cert["passed"] or not cert["faster"] or not cert["numeric_agreement"]
            or cert["source_sha256"] != sha256(Path(exp.__file__))):
        raise ValueError("Need a passed benchmark for this inference program")
    with queue_lock():
        classes, val, manifest = exp.runtime(repo, "cuda")
        expected = [r["sample_id"] for r in manifest]
        args = SimpleNamespace(manifest=HERE/"manifest.jsonl", readiness=HERE/"readiness.json",
                               cases=exp.REAL_CASES, out=HERE/"aggregate")
        def audit(phase):
            agg.snapshot(args)
            state = snapshot(expected, phase)
            if state["rejected"]:
                raise ValueError("At least one output rejected in mixed backend readback")
            return state
        try:
            audit("running")
            pending = [r for r in manifest if not (exp.REAL_CASES / r["sample_id"] / "fusion.json").exists()]
            # Finish a CPU writer's partial group on its original backend. Completed rows are immutable.
            partial = []
            for r in pending:
                case = exp.REAL_CASES / r["sample_id"]
                audio = case / "audio.json"
                gpu_staged = OUT / "candidate_results" / r["sample_id"] / "fusion.json"
                if audio.is_file() and not gpu_staged.is_file():
                    if read(audio)["precision"] != "cpu_fp32":
                        raise ValueError("Unrecognized partial branch")
                    partial.append(r)
            if partial:
                with exp.base.torch.inference_mode():
                    exp.base.audio_stage(repo, partial, classes)
                    exp.base.visual_stage(repo, partial, classes)
                    exp.base.fuse_stage(repo, partial, val, classes)
                audit("running")
            pending = [r for r in pending if not (exp.REAL_CASES / r["sample_id"] / "fusion.json").exists()]
            for start in range(0, len(pending), batch_size):
                process_batch(repo, pending[start:start + batch_size], classes, val, gate)
                audit("running")
            state = snapshot(expected, "complete")
            if state["completed"] != len(expected):
                raise ValueError("Missing accepted outputs")
        except Exception as error:
            snapshot(expected, "stage_error", error)
            raise
