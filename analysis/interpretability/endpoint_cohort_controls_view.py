"""Bound phase-A/phase-B real five-condition playback, with no model execution.

The core control reader remains provided-model-only. This exporter additionally
requires the reviewed real producer, supervised/reaped phase-B case, exact saved
phase-A parent/input/gradient, frozen cohort row and completed local check.
Original PCM is reused losslessly from an externally pinned real reference view.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

import numpy as np

from . import endpoint_cohort_real_case as _real
from . import endpoint_cohort_local_gradient_quality as _quality
from . import endpoint_cohort_control_execution as _core
from . import endpoint_cohort_reference_view as _reference
from . import endpoint_control_payload as _display

TEMPLATE = Path(__file__).with_name("endpoint_cohort_controls_viewer.html")
MARKER = "__ENDPOINT_COHORT_CONTROLS_PAYLOAD__"
PHASE_A_PIN = "08d1da6a32d580aaad9bf27bcd4b9ce4bedb08c19d3bcab832a99b45f679a313"
REFERENCE_VIEW_PIN = "cccbd08af3218e47246db7c531babd80349d695bb86fed694c0a0ed0f330b914"
COHORT_PIN = "6ac3edddb5ddeeb496b69ad44cce61bb8a97cc0114701b821272916f770721bf"
PRODUCER = "artifacts/interpretability/COHORT_ENGINEERING_PHASE_B_001_20261105/run_registered_phase_b_R1.py"
PRODUCER_PIN = "d71baa373677d516e1890b11fd13d75eee44299afe558b5ea269aea794692c9e"
ORDER = ["original", "identity", "target_zero", "low_zero", "random_zero"]


def _sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _tensor_sha(value): return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def _closed_phase_b(directory, expected):
    if (not isinstance(expected, str) or re.fullmatch("[0-9a-f]{64}", expected) is None
            or directory.is_symlink() or _sha(directory / "manifest.json") != expected):
        raise ValueError("External actual phase-B manifest pin differs")
    inventory = _real._json(directory / "manifest.json")["files"]
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    if actual != set(inventory) | {"manifest.json"} or not 40 <= len(inventory) <= 180:
        raise ValueError("Closed finite actual phase-B inventory required")
    total = 0
    for name, item in inventory.items():
        rel, path = PurePosixPath(name), directory / name
        if (rel.is_absolute() or ".." in rel.parts or "\\" in name or ":" in name
                or path.is_symlink() or not path.resolve().is_relative_to(directory)
                or path.stat().st_size != item["bytes"] or item["bytes"] > 8 * 1024 * 1024
                or _sha(path) != item["sha256"]):
            raise ValueError("Actual phase-B bounded source/evidence bytes differ")
        total += item["bytes"]
    if total > 64 * 1024 * 1024: raise ValueError("Phase-B evidence exceeds bound")
    return inventory


def _sequence(arrays):
    raw, valid = arrays["sequence"], arrays["mask"][0]
    values = raw[0, valid]
    times = arrays["anchor_times"].reshape(-1)[valid].astype(np.float64)
    if np.any(np.diff(times) <= 0) or not len(times): raise ValueError("Actual saved sequence anchors required")
    preview = _display._matrix(values, 64, 24)
    rows = preview["row_index_ranges"]
    return dict(values=preview["rows"], times_s=[float(times[a:b].mean()) for a,b in rows],
        rms=[float(np.sqrt(np.square(values[a:b].astype(np.float64)).mean())) for a,b in rows],
        original_shape=list(raw.shape), sha256=_tensor_sha(raw),
        row_index_ranges=rows, column_index_ranges=preview["column_index_ranges"], reduction=preview["reduction"])


def _condition(condition, scale, bins, target, original_logits, original_prob):
    arrays = condition["tensors"]
    modules = []
    for record in condition["module_records"]:
        value = arrays[record["array_key"]]
        preview = _display._matrix(value, 20, 32)
        modules.append(dict(name=record["name"], type="saved_module", shape=record["shape"],
            sha256=record["sha256"], time_axis=None, **preview))
    x = arrays["audio"][0]
    return dict(path=condition["condition"], condition=condition["condition"],
        audio_key="original" if condition["condition"] == "identity" else condition["condition"],
        waveform=[float(x[a:b].mean(dtype=np.float64)) for a,b in bins],
        times_s=[(a+b)/(2*16000) for a,b in bins],
        logits=arrays["logits"][0].tolist(), probabilities=arrays["probabilities"][0].tolist(),
        logit_drop=float(original_logits[target])-float(arrays["logits"][0,target]),
        probability_drop_pp=100*(float(original_prob[target])-float(arrays["probabilities"][0,target])),
        window=condition["selected_window"], sequence=_sequence(arrays), modules=modules,
        source_npz=condition["npz_file"], source_npz_sha256=condition["npz_sha256"],
        input_tensor_sha256=_tensor_sha(arrays["audio"]))


def _compact(payload):
    value = json.loads(json.dumps(payload, allow_nan=False))
    for condition in value["paths"]:
        condition["waveform"] = [float(f"{v:.7g}") for v in condition["waveform"]]
        condition["sequence"]["values"] = _reference._round_preview(condition["sequence"]["values"])
        for module in condition["modules"]: module["rows"] = _reference._round_preview(module["rows"])
    value["sensitivity"]["signed_bin_sums"] = [float(f"{v:.7g}") for v in value["sensitivity"]["signed_bin_sums"]]
    return value


def build_endpoint_cohort_controls_view(phase_b_directory, output, *, expected_manifest_sha256,
        reference_fragment, expected_reference_fragment_sha256=REFERENCE_VIEW_PIN,
        full_payload_output=None):
    """Verify once per component, bind both phases, then export actual controls."""
    directory, output = Path(phase_b_directory).resolve(), Path(output).resolve()
    if output.exists(): raise FileExistsError("Real controls views are immutable")
    if not output.is_relative_to(_reference.VISUALIZATION_DIRECTORY.resolve()):
        raise ValueError("Visible controls must remain in this chat visualization directory")
    inventory = _closed_phase_b(directory, expected_manifest_sha256)
    read = lambda name: _reference._checked(directory, inventory, name, _real._json)
    report, request, process = read("phase_b_report.json"), read("request.json"), read("supervision/process_receipt.json")
    if (request["producer_entrypoint"] != PRODUCER or request["source_sha256"].get(PRODUCER) != PRODUCER_PIN
            or _sha(directory / "source_before_execution" / PRODUCER) != PRODUCER_PIN):
        raise ValueError("Reviewed actual phase-B producer required")
    for name,pin in request["source_sha256"].items():
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
            raise ValueError("Closed relative phase-B source required")
        if _sha(directory / "source_before_execution" / name) != pin:
            raise ValueError("Actual frozen phase-B source differs")
    claim, assigned, admission = (read("supervision/"+name) for name in
        ("supervisor_claim.json", "OS_job_assigned_before_handshake.json", "admission.json"))
    handshake = assigned["handshake"]
    if (any(v.get("request_sha256") != _sha(directory / "request.json") for v in (process,claim,handshake,admission))
            or process["status"] != "completed" or process["exit_code"] != 0 or process["worker_reaped"] is not True
            or process["worker_pid"] != handshake["worker_pid"] or process["worker_pid"] != assigned["job"]["assigned_pid"]
            or process["worker_pid"] != process["job"]["assigned_pid"] or process["termination_reason"] is not None
            or handshake["producer_source_sha256"] != PRODUCER_PIN or handshake["process_commit_limit_bytes"] != 2684354560):
        raise ValueError("Actual same-request phase-B worker reaping/Job closure differs")
    if (report["phase_a_manifest_sha256"] != PHASE_A_PIN or report["actual_trained_parent_bound"] is not True
            or report["endpoint_status"] != "complete" or report["controls_executed"] is not True
            or report["actual_phase_b_forwards"] != 17 or report["actual_phase_b_backwards"] != 0
            or report["full_gradient_or_ranking_certificate"] is not False or report["faithfulness_verified"] is not False):
        raise ValueError("Actual complete exploratory phase-B scope required")
    phase_a = _real.verify_endpoint_cohort_phase_a(request["phase_a_directory"], expected_manifest_sha256=PHASE_A_PIN)
    if (report["parent_binding"] != phase_a["report"]["parent_binding"]
            or report["model_state_before"] != report["model_state_after"]
            or report["model_state_after"] != phase_a["report"]["model_state_after"]
            or report["input_sha256"] != _tensor_sha(phase_a["inputs"]["audio"])
            or report["raw_gradient_sha256"] != _tensor_sha(phase_a["arrays"]["raw_input_gradient"])):
        raise ValueError("Actual phases must retain identical parent/input/raw gradient")
    row_pin = phase_a["report"]["frozen_cohort_record_sha256"]
    quality = _quality.verify_endpoint_cohort_local_quality(directory / "quality", expected_manifest_sha256=report["quality_manifest_sha256"],
        expected_cohort_manifest_sha256=COHORT_PIN, expected_frozen_cohort_record_sha256=row_pin)
    if (quality["numerical_results"] != report["local_quality"] or not quality["numerical_results"]["numerically_supported_under_policy"]):
        raise ValueError("The declared two-direction local quality gate did not pass")
    qinput = _reference._checked(directory, inventory, "quality/plan_evidence/inputs.npz", _real._arrays)
    if qinput["x"].tobytes() != phase_a["inputs"]["audio"].tobytes() or qinput["raw_gradient"].tobytes() != phase_a["arrays"]["raw_input_gradient"].tobytes():
        raise ValueError("Local quality does not bind the actual phase-A derivative")
    control = _core.verify_endpoint_cohort_window_controls(directory / "controls", expected_manifest_sha256=report["controls_manifest_sha256"],
        expected_cohort_manifest_sha256=COHORT_PIN, expected_frozen_cohort_record_sha256=row_pin, window_plan_directory=directory / "window_plan")
    if (control["report"]["status"] != "complete" or control["report"]["effects"] != report["effects"]
            or control["report"]["identity_all_saved_tensors_exact"] is not True
            or control["report"]["model_state_after"] != report["model_state_after"]):
        raise ValueError("Actual controls/effects/state do not match the real phase")
    target = report["fixed_target_index"]
    if type(target) is not int or target not in range(4) or target != phase_a["report"]["fixed_target_index"] or report["fixed_target_class"] != _core.planner.CLASSES[target]:
        raise ValueError("The fixed true-class target changed between phases")
    conditions = control["conditions"]
    if [c["condition"] for c in conditions] != ORDER or conditions[0]["tensors"]["audio"].tobytes() != phase_a["inputs"]["audio"].tobytes():
        raise ValueError("Same-input actual five conditions required")
    for i,c in enumerate(conditions):
        witness = read(f"actual_after_{12+i:02d}.json")
        for key in ("logits", "sequence", "mask"):
            if _tensor_sha(c["tensors"][key]) != witness[key+"_sha256"]:
                raise ValueError("Actual phase-B control witness differs")
    reference_fragment = Path(reference_fragment)
    if expected_reference_fragment_sha256 != REFERENCE_VIEW_PIN or _sha(reference_fragment) != REFERENCE_VIEW_PIN:
        raise ValueError("Exact verified real reference PCM cache required")
    cached = json.loads(re.search(r'<script id="cr-payload" type="application/json">(.*?)</script>', reference_fragment.read_text("utf-8"), re.S)[1])
    original = cached["original_audio"]
    if (cached["phase_a_manifest_sha256"] != PHASE_A_PIN or cached["sample_id"] != report["sample_id"]
            or original["source_audio_sha256"] != phase_a["report"]["source_audio_sha256"]
            or _reference._normalize_original_excerpt(original).tobytes() != phase_a["inputs"]["audio"].tobytes()):
        raise ValueError("Reference PCM cache is not the actual phase-A source crop")
    x = conditions[0]["tensors"]["audio"][0]
    peak, scale = float(np.abs(x).max()), 1. / max(1., float(np.abs(x).max()))
    bins = _display._bins(len(x), maximum=480)
    original_logits, original_prob = (conditions[0]["tensors"][k][0] for k in ("logits", "probabilities"))
    paths = [_condition(c, scale, bins, target, original_logits, original_prob) for c in conditions]
    sources = {c["condition"]: _display._playback(c["tensors"]["audio"][0], scale)["audio_data_uri"]
               for c in conditions if c["condition"] != "identity"}
    gxi = np.multiply(x, phase_a["arrays"]["raw_input_gradient"][0], dtype=np.float32)
    gbins = _display._bins(len(x), maximum=320)
    payload = dict(schema_version=1, kind="real_endpoint_cohort_five_controls_v1", actual_trained_parent_bound=True,
        sample_id=report["sample_id"], case_id=quality["case_id"], partition=report["partition"], fold=0,
        classes=_core.planner.CLASSES.copy(), fixed_target_index=target, fixed_target_class=report["fixed_target_class"],
        phase_a_manifest_sha256=PHASE_A_PIN, phase_b_manifest_sha256=expected_manifest_sha256,
        path_order=ORDER.copy(), paths=paths, original_audio=original,
        audio=dict(sample_rate=16000, valid_samples=len(x), duration_s=len(x)/16000, original_peak=peak,
            normalized_input_sha256=report["input_sha256"], model_input_playback_scale=scale,
            sources=sources, identity_audio_losslessly_shared_after_full_tensor_equality=True),
        sensitivity=dict(scope="original_reference_only", method="signed_endpoint_gradient_x_input",
            local_numerical_check_passed=True, numerical_scope=quality["numerical_results"]["numerical_scope"],
            signed_bin_sums=[float(gxi[a:b].sum(dtype=np.float64)) for a,b in gbins],
            times_s=[(a+b)/(2*16000) for a,b in gbins], index_ranges=gbins,
            raw_gradient_sha256=report["raw_gradient_sha256"], ranking_certificate=False),
        role_windows={c["condition"]:c["selected_window"] for c in conditions[2:]}, effects=report["effects"],
        local_quality_assessed=True, candidate_sensitivity_displayed=True, controls_executed=True, paired_AV=False,
        provenance=dict(parent_run_id=report["parent_binding"]["run_id"], checkpoint_sha256=report["parent_binding"]["checkpoint_sha256"],
            original_manifest_sha256=report["parent_binding"]["manifest_sha256"], original_split_sha256=report["parent_binding"]["split_sha256"],
            frozen_cohort_record_sha256=row_pin, execution_backend_profile=report["execution_backend_profile"],
            total_actual_model_forwards=19, total_actual_input_backward_calls=1,
            quality_manifest_sha256=report["quality_manifest_sha256"], controls_manifest_sha256=report["controls_manifest_sha256"],
            remaining31_not_executed=True, whole_gradient_or_ranking_certificate=False, faithfulness_verified=False))
    compact = _compact(payload)
    text = TEMPLATE.read_text("utf-8")
    if text.count(MARKER) != 1: raise ValueError("One controls payload marker required")
    fragment = text.replace(MARKER, json.dumps(compact, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"))
    if len(fragment.encode("utf-8")) >= 1000000: raise ValueError("Actual controls fragment exceeds1MB")
    if _sha(directory / "manifest.json") != expected_manifest_sha256: raise ValueError("Phase-B source changed during export")
    if full_payload_output is not None:
        with Path(full_payload_output).open("x", encoding="utf-8") as f: json.dump(payload,f,ensure_ascii=False,separators=(",", ":"),allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as f: f.write(fragment)
    return dict(output=str(output), bytes=output.stat().st_size, fragment_sha256=_sha(output),
        phase_b_manifest_sha256=expected_manifest_sha256, payload=compact,
        component_reader_calls=dict(phase_a=1, local_quality=1, controls=1), model_calls=0, source_WAV_reads=0)
