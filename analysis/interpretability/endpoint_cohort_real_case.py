"""Frozen cohort source input and finite phase-A reader; no target relabeling.

Preparing an input or reading a sealed case never constructs a model. The only
real phase-A producer is separately source-pinned and supervised after reaping.
Local numerical quality, ranking, controls, cohort completion and AV are separate.
"""
import hashlib
import json
import ast
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np

from .endpoint_cohort_protocol import verify_endpoint_cohort_registration

QUEUE_PIN = "265b00fc32a3f3b31c3fa84cbb5737f75d9c0115c01ce27152419f23f8bfd303"
REGISTRATION_PIN = "a4bf5e6a29393f78e4d03b02b439f0ac1a26cb70a6bdf78c00c85e539de44718"
METHOD_PIN = "927934f1aa583b51159897ebcff5b849e7a93bf4dcead3fb6aaea319e289aad1"
CLASSES = ["ang", "hap", "neu", "sad"]
FIRST_SAMPLE = "Ses03F_impro02_F007"
CHECKPOINT_SHA256 = "6ccbcdbab94da1ffc51623805c6e5e7638a35774fdfcc4a546dbf348d6ddcd07"
FIRST_INPUT_SHA256 = "a174d29ecd7e9ea15bf8e4e44613dba944e475b69bba786aafe7d859b1e8cd98"
FIRST_AUDIO_SHA256 = "f881a05f0961ba712e86290638bcf9ecb2519fbee1262227b60d815986e07892"
APPROVED_PHASE_A_PRODUCER_SHA256 = "5b886266082199caa1d0ba79d27126b857ce34ca2c89d6ab84ef5060b43c7936"


def _sha(p):
    result = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            result.update(b)
    return result.hexdigest()


def _json(p):
    p = Path(p)
    if not p.is_file() or p.is_symlink() or p.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("Bounded regular JSON evidence required")
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError("Duplicate evidence JSON field")
            result[k] = v
        return result
    value = json.loads(p.read_text("utf-8"), object_pairs_hook=pairs)
    json.dumps(value, allow_nan=False)
    return value


def _tensor_sha(x):
    return hashlib.sha256(x.tobytes(order="C")).hexdigest()


def load_registered_source_row(queue_path, *, expected_queue_sha256, registration_directory,
                               expected_registration_sha256, cohort_directory, sample_id):
    """Verify the exact original source row and target, opening no media/model."""
    if expected_queue_sha256 != QUEUE_PIN or _sha(queue_path) != QUEUE_PIN:
        raise ValueError("Fixed source-bound32 queue pin differs")
    if expected_registration_sha256 != REGISTRATION_PIN:
        raise ValueError("Fixed new-method registration pin differs")
    result = verify_endpoint_cohort_registration(registration_directory,
        expected_manifest_sha256=expected_registration_sha256, cohort_directory=cohort_directory)
    queue = _json(queue_path)
    if (queue.get("protocol_policy_sha256") != METHOD_PIN or queue.get("actual_cohort_model_forwards") != 0
            or queue.get("all_scientific_effects_null") is not True or len(queue.get("cases", [])) != 32):
        raise ValueError("Prospective frozen queue scope differs")
    records = {r["sample_id"]: r for r in result["registry"]["cases"]}
    matching = [r for r in queue["cases"] if r["sample_id"] == sample_id]
    if len(matching) != 1 or sample_id not in records:
        raise ValueError("Exact selected original train/val sample required; no replacement")
    selected, frozen = matching[0], records[sample_id]
    original = frozen["frozen_cohort_record"]
    keys = ("case_id", "partition", "speaker", "session", "frozen_cohort_record_sha256")
    if (any(selected[k] != frozen[k] for k in keys)
            or type(selected["fixed_target_index"]) is not int
            or selected["fixed_target_index"] != original["target_index"]
            or selected["fixed_target_class"] != original["target_class"]
            or selected["source_audio_sha256"] != original["source_audio_sha256"]
            or selected["prepared_file_sha256"] != original["prepared_sha256"]
            or selected["source_crop_first_sample"] != original["first_source_sample"]
            or selected["source_crop_end_sample_exclusive"] != original["last_source_sample_exclusive"]
            or selected["valid_samples"] != original["prepared_samples"]):
        raise ValueError("Exact frozen true label, crop or original input identity differs")
    return dict(queue_row=selected, frozen_row=original, frozen_record_sha256=frozen["frozen_cohort_record_sha256"],
        policy_sha256=METHOD_PIN, source_metadata_verified=True, model_execution_authenticated=False)


def prepare_registered_cohort_input(request, *, max_seconds=120):
    """Use the actual original dataset/PCM adapter, with the frozen true label."""
    bound = load_registered_source_row(request["queue_path"], expected_queue_sha256=request["queue_sha256"],
        registration_directory=request["registration_directory"],
        expected_registration_sha256=request["registration_sha256"],
        cohort_directory=request["cohort_directory"], sample_id=request["sample_id"])
    from . import capture_iemocap_audio as adapter
    row, original = bound["queue_row"], bound["frozen_row"]
    case = adapter.prepare_iemocap_audio_case(request["manifest"], request["splits"], fold=0,
        partition=row["partition"], sample_id=row["sample_id"],
        expected_manifest_sha256=original["manifest_sha256"], expected_split_sha256=original["split_sha256"],
        prepared_locator=dict(sample_id=row["sample_id"], prepared_path=row["prepared_path"],
                              source_audio_path=row["source_audio_path"]), synthetic=False, max_seconds=max_seconds)
    batch = case["batch"]
    if (batch["labels"].tolist() != [row["fixed_target_index"]]
            or batch["ids"] != [row["sample_id"]] or int(batch["audio_mask"].sum()) != row["valid_samples"]
            or _tensor_sha(batch["audio"].numpy()) != row["normalized_model_input_sha256"]
            or case["identities"]["source_audio_sha256"] != row["source_audio_sha256"]
            or case["prepared_metadata"]["first_source_sample"] != row["source_crop_first_sample"]
            or case["prepared_metadata"]["last_source_sample_exclusive"] != row["source_crop_end_sample_exclusive"]):
        raise ValueError("Actual normalized batch/PCM/crop or frozen target differs")
    return dict(case=case, **bound)


def _arrays(path):
    with zipfile.ZipFile(path) as z:
        if sum(v.file_size for v in z.infolist()) > 8 * 1024 * 1024:
            raise ValueError("Bounded phase-A tensor archive required")
    with np.load(path, allow_pickle=False) as data:
        if len(data.files) != len(set(data.files)):
            raise ValueError("Duplicate phase-A array")
        return {k: np.array(data[k], copy=True) for k in data.files}


def verify_endpoint_cohort_phase_a(directory, *, expected_manifest_sha256):
    """Recheck an actual completed2-forward/1-backward phase; no weight reload."""
    directory = Path(directory)
    if (not isinstance(expected_manifest_sha256, str) or len(expected_manifest_sha256) != 64
            or _sha(directory / "manifest.json") != expected_manifest_sha256 or directory.is_symlink()):
        raise ValueError("External final phase-A manifest pin required")
    inventory = _json(directory / "manifest.json").get("files", {})
    if not isinstance(inventory, dict) or not 10 <= len(inventory) <= 80:
        raise ValueError("Finite phase-A closed inventory required")
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    if actual != set(inventory) | {"manifest.json"}:
        raise ValueError("Unlisted phase-A files")
    total = 0
    for name, item in inventory.items():
        p = directory / name
        if (p.is_symlink() or not p.resolve().is_relative_to(directory.resolve())
                or p.stat().st_size > 8 * 1024 * 1024 or p.stat().st_size != item["bytes"] or _sha(p) != item["sha256"]):
            raise ValueError("Phase-A evidence bytes or bounded path differs")
        total += p.stat().st_size
    if total > 32 * 1024 * 1024:
        raise ValueError("Phase-A evidence total exceeds bound")
    request = _json(directory / "request.json")
    report = _json(directory / "phase_a_report.json")
    supervision = _json(directory / "supervision/process_receipt.json")
    source = request["producer_source_path"]
    expected_producer = "artifacts/interpretability/COHORT_ENGINEERING_PHASE_A_001_20261105/run_registered_phase_a_R1.py"
    if source != expected_producer:
        raise ValueError("Fixed actual phase-A producer path required")
    source_root = directory / "source_before_execution"
    for name in request["source_sha256"]:
        rel = PurePosixPath(name)
        if (rel.is_absolute() or ".." in rel.parts or "\\" in name or ":" in name
                or not (source_root / name).resolve().is_relative_to(source_root.resolve())):
            raise ValueError("Closed relative pre-execution source paths required")
    if (request["source_sha256"].get(source) != APPROVED_PHASE_A_PRODUCER_SHA256
            or _sha(directory / "source_before_execution" / source) != APPROVED_PHASE_A_PRODUCER_SHA256):
        raise ValueError("Reviewed real phase-A producer source differs")
    for path, pin in request["source_sha256"].items():
        if _sha(directory / "source_before_execution" / path) != pin:
            raise ValueError("Frozen pre-execution source differs")
    # Read the reviewed producer's literal dependency list; never execute it.
    tree = ast.parse((source_root / source).read_text("utf-8"))
    supervisor_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "supervise")
    names_node = next(n.value for n in supervisor_fn.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "names" for t in n.targets))
    declared = []
    for value in names_node.elts:
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            declared.append(value.value)
        elif isinstance(value, ast.Name) and value.id == "producer":
            declared.append(source)
        else:
            raise ValueError("Literal reviewed dependency whitelist required")
    if len(declared) != len(set(declared)) or set(declared) != set(request["source_sha256"]):
        raise ValueError("Complete reviewed producer dependency whitelist differs")
    if (request["queue_sha256"] != QUEUE_PIN or request["registration_sha256"] != REGISTRATION_PIN
            or request["method_policy_sha256"] != METHOD_PIN or request["sample_id"] != FIRST_SAMPLE
            or request["binding"]["checkpoint_sha256"] != CHECKPOINT_SHA256
            or request["binding"]["run_id"] != "IEMO4_A000_b0dda52caf23_f0_s2026"
            or request["binding"]["classes"] != CLASSES or request["binding"]["fold"] != 0
            or report.get("status") != "actual_cohort_engineering_phase_a_complete"
            or report.get("sample_id") != FIRST_SAMPLE or report.get("fixed_target_index") != 1
            or report.get("fixed_target_class") != "hap" or report.get("actual_model_forwards") != 2
            or report.get("actual_input_backward_calls") != 1 or report.get("valid_samples") != 48000
            or report.get("actual_trained_parent_bound") is not True
            or report.get("parent_binding") != request["binding"]
            or report.get("source_audio_sha256") != FIRST_AUDIO_SHA256
            or report.get("normalized_input_sha256") != FIRST_INPUT_SHA256
            or supervision.get("status") != "completed" or supervision.get("worker_reaped") is not True
            or supervision.get("exit_code") != 0):
        raise ValueError("Completed actual3-second engineering phase and supervision required")
    pinned_sources = {
        "src/avemotion/models.py": "f8a30473570a67039c47f4a70978d2ba93106f02e135e8f38935d942d8cd0952",
        "src/avemotion/datasets.py": "4c904d79de24ff07afe827e14e493b9d37845196cea5a7a947354110a058dc79",
        "analysis/interpretability/fixed_target_gradient_probe.py": "e8bf1fcb21458f9165febf393ad96d1110b184480085bb85f616f869edd05c39",
        "analysis/interpretability/cpu_math_profile.py": "b2726eba1a8d981243696a321b3191c746afbe9bfee0b3f7049e3e379958bf72",
        "analysis/interpretability/endpoint_cohort_cpu_scope.py": "52c1c2a7b8a9852c9ce6570a4e939026852d265f142526e62d14072d423b0bc9",
        "analysis/interpretability/windows_memory_job.py": "7cc5f042558541a08b7312ada6f068831e0b32681c9a963105cc3f29dd9dd815",
        "analysis/interpretability/capture_iemocap_audio.py": "dd583c4baa48938e25de4b06a0dd4677b1b35a84c2162b1865b50efa20264e65",
        "analysis/interpretability/iemocap_mmap_parent.py": "8ceea31c67278fc10eb24d7199b82a95047c1eac8b339580b85ba2009eac1ef6",
        "configs/interpretability_endpoint_cohort_phase_a_cpu_v1.json": "3f785e8bc0775035a96ead19baa27870f6b9ba26c3c2ae045ea0cd2f1860fbea",
        "configs/interpretability_endpoint_cohort_v1.json": METHOD_PIN,
    }
    if any(request["source_sha256"].get(k) != v for k, v in pinned_sources.items()):
        raise ValueError("Original model/preprocessing/gradient/profile or phase policy version differs")
    phase_policy = _json(source_root / "configs/interpretability_endpoint_cohort_phase_a_cpu_v1.json")
    if (request["phase_policy"] != phase_policy or request["resource_policy"] != phase_policy["resource_policy"]
            or request["phase_policy_sha256"] != pinned_sources["configs/interpretability_endpoint_cohort_phase_a_cpu_v1.json"]):
        raise ValueError("Exact frozen inline phase/resource policy differs")
    parent = _json(directory / "prepared_parent_input_binding.json")
    if parent["parent_binding"] != request["binding"] or parent["parent_completion_contract"] != report["parent_completion_contract"]:
        raise ValueError("Actual prepared parent bridge differs")
    raw_record = json.dumps(parent["frozen_cohort_record"], sort_keys=True, separators=(",", ":"),
                            ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
    if (hashlib.sha256(raw_record).hexdigest() != "e4f36394b3f36ae5b2a9784b7e242aecc96936767a6532279e98b08d7e8eb8d5"
            or parent["frozen_cohort_record_sha256"] != report["frozen_cohort_record_sha256"]):
        raise ValueError("Original frozen engineering record differs")
    request_sha = _sha(directory / "request.json")
    claim = _json(directory / "supervision/supervisor_claim.json")
    assigned = _json(directory / "supervision/OS_job_assigned_before_handshake.json")
    admission = _json(directory / "supervision/admission.json")
    from .endpoint_cohort_cpu_scope import decide
    if decide(admission["snapshot"], phase_policy["resource_policy"]) != admission["decision"]:
        raise ValueError("Historical admission arithmetic differs")
    h = assigned["handshake"]
    if (any(v.get("request_sha256") != request_sha for v in [supervision, claim, h, admission])
            or h["producer_source_sha256"] != APPROVED_PHASE_A_PRODUCER_SHA256
            or h["worker_pid"] != supervision["worker_pid"] or h["supervisor_pid"] != supervision["supervisor_pid"]
            or claim["supervisor_pid"] != h["supervisor_pid"] or assigned["job"]["assigned_pid"] != h["worker_pid"]
            or claim["python_executable_sha256"] != request["python_executable_sha256"]
            or claim["heavy_imports_performed_by_supervisor"] is not False
            or admission["decision"]["admitted"] is not True
            or h["process_commit_limit_bytes"] != 2684354560 or h["maximum_worker_seconds"] != 150
            or assigned["job"]["configured_process_commit_limit_bytes"] != 2684354560
            or assigned["job"]["kill_on_close"] is not True or assigned["job"]["maximum_active_processes"] != 1
            or supervision["job"]["assigned_pid"] != h["worker_pid"]
            or supervision["job"]["configured_process_commit_limit_bytes"] != 2684354560
            or supervision["job"]["peak_process_commit_bytes"] > 2684354560
            or supervision["termination_reason"] is not None
            or not any(v.get("status") == "observed" for v in supervision["memory_observations"])):
        raise ValueError("Same request/PID/Job/admission/finite supervisor closure differs")
    for name in ("stdout", "stderr"):
        if _sha(directory / "supervision" / (name + ".log")) != supervision[name + "_sha256"]:
            raise ValueError("Actual supervisor console log differs")
    for key, name in (("config_sha256", "config.json"), ("validation_job_sha256", "validation_job.json"),
                      ("operation_terminal_sha256", "operation_terminal.json"), ("validation_result_sha256", "validation_result.json")):
        if _sha(directory / "parent_evidence" / name) != request["binding"][key]:
            raise ValueError("Actual completed-parent small evidence differs")
    gradient = _json(directory / "gradient/report.json")
    if (gradient["status"] != "complete" or gradient["fixed_target_index"] != 1
            or gradient["gradient_backward_count"] != 1 or gradient["total_forward_count"] != 1
            or gradient["gradient_valid_for_probe"] is not True or gradient["target_equals_saved_true_label"] is not True
            or gradient["model_integrity_verified"] is not True
            or gradient["model_state_before"] != report["model_state_before"]
            or gradient["model_state_after"] != report["model_state_after"]
            or report["model_state_before"] != report["model_state_after"]):
        raise ValueError("Actual input-only gradient/state/true-class contract differs")
    x = _arrays(directory / "gradient/inputs.npz")
    a = _arrays(directory / "gradient/probe_arrays.npz")
    if (x["audio"].dtype != np.float32 or x["audio"].shape != (1, 48000)
            or x["audio_mask"].dtype != np.bool_ or x["audio_mask"].shape != x["audio"].shape or not x["audio_mask"].all()
            or x["labels"].dtype != np.int64 or x["labels"].tolist() != [1]
            or _tensor_sha(x["audio"]) != report["normalized_input_sha256"]
            or not np.isfinite(a["raw_input_gradient"]).all()
            or a["raw_input_gradient"].dtype != np.float32 or a["raw_input_gradient"].shape != x["audio"].shape
            or a["gradient_x_input"].tobytes() != np.multiply(x["audio"], a["raw_input_gradient"], dtype=np.float32).tobytes()):
        raise ValueError("Saved fixed input/label/gradient/GxI arithmetic differs")
    ref, grad = a["reference_logits"], a["differentiable_logits"]
    def prob(v):
        exp = np.exp(v.astype(np.float64) - v.max(axis=-1, keepdims=True))
        return exp / exp.sum(axis=-1, keepdims=True)
    if (ref.shape != (1, 4) or grad.shape != (1, 4) or not np.isfinite(ref).all() or not np.isfinite(grad).all()
            or np.max(np.abs(ref.astype(np.float64) - grad)) > 1e-6
            or np.max(np.abs(prob(ref) - prob(grad))) > 1e-6 or ref.argmax() != grad.argmax()):
        raise ValueError("Saved full four-class forward equivalence differs")
    if ref.tobytes() != x["reference_logits"].tobytes():
        raise ValueError("Gradient input reference differs")
    for i, expected_logits in enumerate((ref, grad)):
        before = _json(directory / f"actual_before_{i:02d}.json")
        after = _json(directory / f"actual_after_{i:02d}.json")
        arrays = _arrays(directory / f"actual_forward_{i:02d}.npz")
        if (before["index"] != i or before["sample_id"] != FIRST_SAMPLE or before["labels"] != [1]
                or before["fixed_target_index"] != 1 or before["input_tensor_sha256"] != FIRST_INPUT_SHA256
                or before["valid_samples"] != 48000 or before["input_requires_grad"] is not (i == 1)
                or before["backbone_no_grad_bypassed"] is not (i == 1)
                or before["all_eval"] is not True or before["all_parameters_frozen"] is not True
                or arrays["logits"].tobytes() != expected_logits.tobytes()
                or set(arrays) != {"logits", "sequence", "mask", "anchor_times", "module_00", "module_01", "module_02"}
                or any(_tensor_sha(v) != after["tensors"][k]["sha256"]
                       or list(v.shape) != after["tensors"][k]["shape"] for k, v in arrays.items())):
            raise ValueError("Actual per-call input/route/output/layer witness differs")
    backend = _json(directory / "backend_profile_execution.json")
    if (backend.get("restored") is not True or backend.get("before") != backend.get("after")
            or backend["active"]["mkldnn_enabled"] is not False or backend["active"]["sdp_math_enabled"] is not True
            or any(backend["active"][k] is not False for k in ["sdp_flash_enabled", "sdp_mem_efficient_enabled", "sdp_cudnn_enabled", "sdp_overrideable_enabled"])
            or report["execution_backend_profile"] != "cpu_math_sdpa_mkldnn_disabled_v1"):
        raise ValueError("Controlled CPU backend or restore differs")
    if _sha(directory / "manifest.json") != expected_manifest_sha256:
        raise ValueError("Phase-A evidence changed during readback")
    return dict(report=report, gradient_report=gradient, inputs=x, arrays=a, request=request,
        supervision=supervision, backend=backend, actual_trained_parent_bound=True,
        numerical_quality_assessed=False, ranking_qualified=False, controls_executed=False,
        original_engineering_case_completed=False, ready_for_same_source_phase_b=True)
