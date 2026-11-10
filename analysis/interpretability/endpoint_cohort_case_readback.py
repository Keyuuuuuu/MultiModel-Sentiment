"""Read one source-pinned, finite train endpoint case without loading a model.

The public reader authenticates the separately reviewed producer and original
frozen row. Numerical sub-readers retain their provided-source False flags.
Two local directions do not certify a full gradient, ranking, IG or AV.
"""
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np

from . import endpoint_cohort_real_case as source

PRODUCER_PATH = "analysis/interpretability/execute_endpoint_cohort_case.py"
# Separately reviewed train-only entry; source/row/arrays are still checked below.
APPROVED_PRODUCER_SHA256 = "173c32494a522bc071b140989ff9b11d49fca7eebcf14940e2e6b0c6bf661232"
ENGINEERING_PIN = "a2a8a1830b52287fdf55cc9197d4325ef40d00a2ec4b8f2d6c6d9202739f0f5f"
PROFILE = "cpu_math_sdpa_mkldnn_disabled_v1"
COHORT_PIN = "6ac3edddb5ddeeb496b69ad44cce61bb8a97cc0114701b821272916f770721bf"
COHORT_JSON_PIN = "833fc039f97449501f04fb7c379286a502b936651ff1128b54d0604c51fc173d"
CLASSES = ["ang", "hap", "neu", "sad"]
ORDER = ["original", "identity", "target_zero", "low_zero", "random_zero"]
OUTPUT_KEYS = {"logits", "probabilities", "sequence", "mask", "anchor_times", "module_00", "module_01", "module_02"}
HOOKS = [("backbone.feature_projection.projection", []), ("backbone.encoder.layers.0", [0]), ("classifier", [])]
STATE_KEYS = {"model_state_sha256", "model_buffers_sha256", "model_computation_sha256"}
FIXED_PARENT = dict(dataset="iemocap", classes=CLASSES, experiment_id="IEMO4-A000", fold=0, seed=2026,
    run_id="IEMO4_A000_b0dda52caf23_f0_s2026", synthetic=False, eligible_as_paired_AV_parent=False,
    checkpoint_sha256=source.CHECKPOINT_SHA256,
    manifest_sha256="41176f851ecc0414872640ee34f1d7651dd7cde81a405cc4e5f3a1e6ea37db9a",
    split_sha256="7ec394e38a590969a89cdb56dffae3c2b655d6b089a3c20f56978a8e364f0c2a",
    config_sha256="eafcd79b5e416729bbca71579e911a147bff213aa71509534178ede4fe01882d",
    validation_job_sha256="ea3c72822d98ae69e0a7e817cd19ca6588d847759b60679f76887322e5f1c9a8",
    operation_terminal_sha256="9199e6f1aa69af93a38021545318292da486a1305e133410b3f97af2e7aa8ce9",
    validation_result_sha256="23d37f766401b3ef78264f9cf5b5c1d45b6786928c9affe9fd6102fff538332e")
FIXED_SOURCES = {
    "src/avemotion/models.py": "f8a30473570a67039c47f4a70978d2ba93106f02e135e8f38935d942d8cd0952",
    "src/avemotion/datasets.py": "4c904d79de24ff07afe827e14e493b9d37845196cea5a7a947354110a058dc79",
    "analysis/interpretability/fixed_target_gradient_probe.py": "e8bf1fcb21458f9165febf393ad96d1110b184480085bb85f616f869edd05c39",
    "analysis/interpretability/cpu_math_profile.py": "b2726eba1a8d981243696a321b3191c746afbe9bfee0b3f7049e3e379958bf72",
    "analysis/interpretability/iemocap_mmap_parent.py": "8ceea31c67278fc10eb24d7199b82a95047c1eac8b339580b85ba2009eac1ef6",
    "analysis/interpretability/capture_iemocap_audio.py": "dd583c4baa48938e25de4b06a0dd4677b1b35a84c2162b1865b50efa20264e65",
    "configs/interpretability_endpoint_cohort_v1.json": source.METHOD_PIN,
    "configs/interpretability_endpoint_cohort_case_cpu_v1.json": "04933b3dee70754abc23388afc77c30609a65c2485047bdf0007843e4a419172",
    "analysis/interpretability/endpoint_cohort_real_case.py": "ec77d1df881c241fb9ff856922a9432137a8c598b3d512dd3b03494b381bc7b9",
    "analysis/interpretability/endpoint_cohort_protocol.py": "c9f2d464f8d49a02caff389d792d91833b5724fe205193635530edba03c84c2f",
    "analysis/interpretability/endpoint_cohort_plan.py": "4ef751e2a0ff480c5124d5c806f58c266befee65c700f27d0ec1aa01c2954e93",
    "analysis/interpretability/endpoint_window_plan.py": "e34e75606265358998f2f5e9351a8043d5357ea831cbb1f618677f00fce6f1ee",
    "analysis/interpretability/iemocap_cohort.py": "7f8c859607e1834f8bb476284d2bdd39cfe1c223c89c886a90e5e3882a84e2a5",
    "analysis/interpretability/input_attribution.py": "78117dd99daaa96997f5d2162053d04e3ea226b445cdc3e6ea10766f136a72f9",
    "analysis/interpretability/endpoint_cohort_local_gradient_quality.py": "83206268059e4496a3f8708594116cf9b0e321f5b2a42cc19fd1908ac63b92b7",
    "analysis/interpretability/local_gradient_refinement.py": "1e26dbff6531346473b72827b92c2c5f262f4763282cedb2527135e1135a3c38",
    "analysis/interpretability/directional_gradient_quality.py": "39fd06c10b8850934ef8c49d1a9e5e0329d07316efef8e8ff8d03ec866409677",
    "analysis/interpretability/endpoint_cohort_control_execution.py": "f48090c87bb9ae73b02c3d36afb6e0b56a6eba7d0653aeb161b3116a7b46ca9b",
    "analysis/interpretability/endpoint_control_execution.py": "a059b70f738fa6d1ac920b12b29a5fef583593d5383e983c5b62f4f03e9e24a0",
    "analysis/interpretability/trace_recorder.py": "619f2a2240fd7548d80725b81601a4408d31cb953eff58d8a270eb32d23f23c2",
    "analysis/interpretability/window_controls.py": "325c320a74144bce814823716051710c704578fc96393ee3ebbd45e77aa2c8a4",
    "analysis/interpretability/windows_memory_job.py": "7cc5f042558541a08b7312ada6f068831e0b32681c9a963105cc3f29dd9dd815",
    "analysis/interpretability/endpoint_cohort_cpu_scope.py": "52c1c2a7b8a9852c9ce6570a4e939026852d265f142526e62d14072d423b0bc9",
    "analysis/interpretability/endpoint_cohort_case_cpu_scope.py": "19da01bf977d1d568799dbf7a6d4e390db774f87a254d8611f1aa7b4f8775c0a",
}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _sha(path):
    return source._sha(path)


def _require(value, message):
    if not value:
        raise ValueError(message)


def _same(a, b):
    return _canonical(a) == _canonical(b)


def _relative(name):
    _require(isinstance(name, str) and name and "\\" not in name and ":" not in name,
             "Closed relative evidence/source path required")
    rel = PurePosixPath(name)
    _require(not rel.is_absolute() and ".." not in rel.parts and "." not in rel.parts,
             "Closed relative evidence/source path required")
    return rel


def _inventory(directory, expected, *, maximum_files=256, maximum_total=128 * 1024 * 1024):
    directory = Path(directory)
    _require(_hex(expected) and directory.is_dir() and not directory.is_symlink()
        and _sha(directory / "manifest.json") == expected, "External final case manifest pin required")
    record = source._json(directory / "manifest.json")
    files = record.get("files")
    _require(isinstance(files, dict) and 1 <= len(files) <= maximum_files, "Finite closed case inventory required")
    actual = set()
    for path in directory.rglob("*"):
        _require(not path.is_symlink(), "Linked case evidence refused")
        if path.is_file():
            actual.add(path.relative_to(directory).as_posix())
    _require(actual == set(files) | {"manifest.json"}, "Unlisted or missing case evidence")
    total = 0
    for name, item in files.items():
        _relative(name)
        path = directory / name
        _require(path.resolve().is_relative_to(directory.resolve()) and isinstance(item, dict)
            and set(item) == {"bytes", "sha256"} and type(item["bytes"]) is int
            and 0 <= item["bytes"] <= 8 * 1024 * 1024 and _hex(item["sha256"])
            and path.stat().st_size == item["bytes"] and _sha(path) == item["sha256"],
            "Bounded case evidence bytes differ")
        total += item["bytes"]
    _require(total <= maximum_total, "Case evidence exceeds finite byte budget")
    return files


def _arrays(path, keys=None):
    path = Path(path)
    _require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 8 * 1024 * 1024,
             "Bounded regular saved array required")
    with zipfile.ZipFile(path) as archive:
        names = [item.filename for item in archive.infolist()]
        _require(len(names) == len(set(names)) and sum(item.file_size for item in archive.infolist()) <= 8 * 1024 * 1024,
                 "Bounded unique NPZ members required")
    with np.load(path, allow_pickle=False) as archive:
        _require(keys is None or set(archive.files) == set(keys), "Exact saved array keys required")
        values = {name: np.array(archive[name], copy=True) for name in archive.files}
    _require(all(v.dtype.kind != "O" and (v.dtype.kind not in "fc" or np.isfinite(v).all()) for v in values.values()),
             "Finite non-object saved tensors required")
    return values


def _raw_equal(a, b):
    return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _tensor_sha(value):
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def _probabilities(logits):
    # The producer uses saved FP32 CPU Torch softmax. This independent FP64
    # calculation has a fixed small FP32 rounding allowance, not a new gate.
    values = logits.astype(np.float64)
    exp = np.exp(values - values.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def _forward_gate(reference, current):
    _require(all(isinstance(v, np.ndarray) and v.dtype == np.float32 and v.shape == (1, 4)
        and np.isfinite(v).all() for v in (reference, current)), "Finite full four-class FP32 logits required")
    return bool(np.max(np.abs(reference.astype(np.float64) - current.astype(np.float64))) <= 1e-6
        and np.max(np.abs(_probabilities(reference) - _probabilities(current))) <= 1e-6
        and np.array_equal(reference.argmax(-1), current.argmax(-1)))


def _sources(directory, request):
    _require(_hex(APPROVED_PRODUCER_SHA256), "Reviewed generic producer has not been approved")
    _require(request.get("producer_entrypoint") == PRODUCER_PATH, "Reviewed generic train producer required")
    declared = request.get("source_sha256")
    _require(isinstance(declared, dict) and 4 <= len(declared) <= 128
        and declared.get(PRODUCER_PATH) == APPROVED_PRODUCER_SHA256, "Reviewed producer source pin differs")
    root = directory / "source_before_execution"
    for name, digest in declared.items():
        _relative(name)
        _require(_hex(digest) and (root / name).resolve().is_relative_to(root.resolve())
            and _sha(root / name) == digest, "Pre-execution frozen source differs")
    tree = ast.parse((root / PRODUCER_PATH).read_text("utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "SOURCE_PATHS" for t in n.targets)]
    _require(len(nodes) == 1, "Producer literal SOURCE_PATHS whitelist required")
    try:
        whitelist = ast.literal_eval(nodes[0].value)
    except (ValueError, TypeError, SyntaxError) as error:
        raise ValueError("Producer source whitelist must be literal") from error
    _require(isinstance(whitelist, (list, tuple)) and all(isinstance(v, str) for v in whitelist)
        and len(whitelist) == len(set(whitelist)) and set(whitelist) == set(declared),
        "Complete reviewed dependency whitelist differs")
    _require(all(declared.get(k) == v for k, v in FIXED_SOURCES.items()), "Frozen model/preprocessing/method sources differ")
    project = Path(__file__).resolve().parents[2]
    # Arithmetic is re-read using the same implementations as the producer.
    for name in ("analysis/interpretability/endpoint_cohort_plan.py",
                 "analysis/interpretability/endpoint_cohort_local_gradient_quality.py",
                 "analysis/interpretability/endpoint_cohort_control_execution.py"):
        _require(name in declared and _sha(project / name) == declared[name], "Current numerical reader implementation differs")


def _metadata(directory, request, report, bound):
    row, frozen = bound["queue_row"], bound["frozen_row"]
    target = row["fixed_target_index"]
    common = dict(sample_id=row["sample_id"], partition=row["partition"], target_index=target,
                  target_class=CLASSES[target], classes=CLASSES)
    _require(row["partition"] == "train" and row["sample_id"] != source.FIRST_SAMPLE,
             "Approved generic producer is remaining-train-only; val admission and engineering case are separate")
    for key, value in common.items():
        _require(_same(request.get(key), value) and _same(report.get(key), value), "Original frozen true label/partition differs")
    _require(request.get("queue_sha256") == source.QUEUE_PIN
        and request.get("registration_sha256") == source.REGISTRATION_PIN
        and request.get("method_policy_sha256") == source.METHOD_PIN
        and request.get("frozen_record_sha256") == bound["frozen_record_sha256"]
        and report.get("frozen_record_sha256") == bound["frozen_record_sha256"], "Frozen source registration binding differs")
    _require(report.get("status") == "actual_frozen_endpoint_cohort_case_measured"
        and type(report.get("fold")) is int and report["fold"] == 0
        and type(report.get("seed")) is int and report["seed"] == 2026
        and report.get("valid_samples") == row["valid_samples"]
        and report.get("normalized_input_sha256") == row["normalized_model_input_sha256"]
        and report.get("source_audio_sha256") == row["source_audio_sha256"]
        and report.get("actual_trained_parent_bound") is True and report.get("paired_AV") is False
        and report.get("ranking_certificate") is False and report.get("IG_or_power8") is False
        and report.get("case_id") == row["case_id"]
        and report.get("queue_sha256") == source.QUEUE_PIN and report.get("method_policy_sha256") == source.METHOD_PIN
        and report.get("sample_rate") == 16000 and report.get("error") is None, "Measured original input/case status differs")
    bridge = source._json(directory / "parent_input_binding.json")
    _require(_same(bridge.get("frozen_cohort_record"), frozen)
        and bridge.get("frozen_record_sha256") == bound["frozen_record_sha256"]
        and _same(bridge.get("parent_binding"), request.get("binding"))
        and _same(report.get("parent_binding"), request.get("binding")), "Actual parent/row bridge differs")
    binding = request["binding"]
    _require(all(_same(binding.get(k), v) for k, v in FIXED_PARENT.items()), "Fixed trained A000 parent binding differs")
    for key, filename in (("config_sha256", "config.json"), ("validation_job_sha256", "validation_job.json"),
                          ("operation_terminal_sha256", "operation_terminal.json"), ("validation_result_sha256", "validation_result.json")):
        _require(_sha(directory / "parent_evidence" / filename) == binding[key], "Completed-parent small evidence differs")
    completion = dict(training_source_sha256="d3a1509b402f504b50708ec6b5595ac9e2fe2dd820f3112e64d252f4df123f19", checkpoint_bytes=1266159746)
    _require(_same(bridge.get("parent_completion_contract"), completion)
        and _same(report.get("parent_completion_contract"), completion), "Completed trained-parent contract differs")
    identities, prepared = bridge.get("identities", {}), bridge.get("prepared_metadata", {})
    _require(identities.get("source_audio_sha256") == row["source_audio_sha256"]
        and identities.get("prepared_sha256") == row["prepared_file_sha256"]
        and identities.get("manifest_sha256") == binding["manifest_sha256"]
        and identities.get("split_sha256") == binding["split_sha256"]
        and prepared.get("sample_id") == row["sample_id"]
        and prepared.get("source_audio_sha256") == row["source_audio_sha256"]
        and prepared.get("first_source_sample") == row["source_crop_first_sample"]
        and prepared.get("last_source_sample_exclusive") == row["source_crop_end_sample_exclusive"]
        and prepared.get("source_rate") == 16000 and prepared.get("source_channels") == 1
        and prepared.get("AV_alignment_verified") is False
        and prepared.get("eligible_as_paired_AV_parent") is False, "Original prepared crop/PCM identity differs")
    override = bridge.get("model_loading_override", {})
    profile = override.get("analysis_loading_profile", {})
    _require(_same(override, report.get("model_loading_override")) and override.get("local_files_only") is True
        and profile.get("profile_id") == "mmap_meta_assign_cpu_v1"
        and profile.get("loader_source_sha256") == FIXED_SOURCES["analysis/interpretability/iemocap_mmap_parent.py"]
        and profile.get("model_source_sha256") == FIXED_SOURCES["src/avemotion/models.py"]
        and profile.get("pretrained_weights_loaded") is False and profile.get("network_or_HF_cache_action") is False
        and profile.get("all_parameters_and_buffers_materialized") is True
        and profile.get("all_parameters_and_buffers_finite_CPU_FP32") is True
        and profile.get("optimizer_or_training_state_loaded") is False, "Exact CPU mmap trained-parent loading override differs")
    return bridge


def _engineering_baseline(request, report, bridge):
    """Only the old external manifest and two small records, never its weights."""
    directory = Path(request["engineering_case_directory"])
    manifest = source._json(directory / "manifest.json")
    _require(_sha(directory / "manifest.json") == ENGINEERING_PIN, "Fixed engineering baseline manifest pin differs")
    evidence = {}
    for name in ("backend_profile_execution.json", "phase_b_report.json"):
        item = manifest["files"][name]; path = directory / name
        evidence[name] = source._json(path)
        _require(path.stat().st_size == item["bytes"] and _sha(path) == item["sha256"], "Pinned engineering state/backend evidence differs")
    backend = evidence["backend_profile_execution.json"]; baseline = evidence["phase_b_report.json"]
    expected = dict(manifest_sha256=ENGINEERING_PIN,
        backend_sha256=manifest["files"]["backend_profile_execution.json"]["sha256"],
        report_sha256=manifest["files"]["phase_b_report.json"]["sha256"],
        active_backend=backend["active"], model_state=baseline["model_state_after"])
    _require(_same(bridge.get("engineering_baseline"), expected)
        and _same(report["model_state_before"], expected["model_state"])
        and _same(report["model_state_after"], expected["model_state"]),
        "Full model state/active backend must match the pinned engineering baseline")
    return expected


def _input_gradient(directory, row, report, *, expected_sources=None):
    gradient = source._json(directory / "gradient/report.json")
    claim = source._json(directory / "gradient/execution_claim.json")
    inputs = _arrays(directory / "gradient/inputs.npz", {"audio", "audio_mask", "labels", "reference_logits"})
    arrays = _arrays(directory / "gradient/probe_arrays.npz")
    x, mask, labels = (inputs[k] for k in ("audio", "audio_mask", "labels"))
    n, target = row["valid_samples"], row["fixed_target_index"]
    _require(x.dtype == np.float32 and x.ndim == 2 and x.shape[0] == 1 and 0 < n <= x.shape[1] <= 48000
        and mask.dtype == np.bool_ and mask.shape == x.shape and mask[0, :n].all() and not mask[0, n:].any()
        and labels.dtype == np.int64 and labels.shape == (1,) and labels.tolist() == [target]
        and _tensor_sha(x) == row["normalized_model_input_sha256"], "Saved normalized input/mask/frozen true label differs")
    state = report.get("model_state_before")
    _require(isinstance(state, dict) and set(state) == STATE_KEYS and all(_hex(v) for v in state.values())
        and _same(state, report.get("model_state_after")) and _same(state, gradient.get("model_state_before"))
        and _same(state, gradient.get("model_state_after")) and gradient.get("model_integrity_verified") is True
        and gradient.get("model_integrity_guard_errors") == [], "Model state/buffer/computation integrity differs")
    _require(type(gradient.get("fixed_target_index")) is int and gradient["fixed_target_index"] == target
        and gradient.get("fixed_target_class") == CLASSES[target]
        and gradient.get("target_equals_saved_true_label") is True
        and gradient.get("total_forward_count") == 1 and type(gradient.get("total_forward_count")) is int
        and gradient.get("actual_trained_parent_bound") is False and gradient.get("parent_provenance_authenticated") is False
        and claim.get("actual_trained_parent_bound") is False and claim.get("parent_provenance_authenticated") is False
        and gradient.get("original_training_flags_restored") is True and gradient.get("backbone_frozen_restored") is True,
        "Input-only gradient target/route/provided provenance differs")
    _require(type(claim.get("fixed_target_index")) is int and claim["fixed_target_index"] == target
        and claim.get("fixed_target_class") == CLASSES[target] and claim.get("classes") == CLASSES
        and claim.get("ids") == [row["sample_id"]]
        and claim.get("input_tensor_sha256") == {k: _tensor_sha(inputs[k]) for k in ("audio", "audio_mask", "labels")}
        and all(claim.get(k) == v for k, v in state.items())
        and claim.get("device") == "cpu" and claim.get("precision") == "fp32" and claim.get("torch_threads") == 1
        and claim.get("execution_training") is False and claim.get("temporary_backbone_frozen") is False
        and gradient.get("parameter_requires_grad_changed_by_probe") is False
        and gradient.get("parameter_grad_accumulated_by_probe") is False
        and gradient.get("entire_weight_snapshot_cloned") is False, "Gradient claim input/target/frozen state route differs")
    if expected_sources is not None:
        _require(claim.get("source_sha256") == expected_sources.get("analysis/interpretability/fixed_target_gradient_probe.py")
            and claim.get("input_attribution_source_sha256") == expected_sources.get("analysis/interpretability/input_attribution.py")
            and claim.get("model_implementation_sha256") == expected_sources.get("src/avemotion/models.py")
            and claim.get("model_type") == "AudioBranch", "Gradient actual source implementation differs")
    reference, differentiated = arrays.get("reference_logits"), arrays.get("differentiable_logits")
    _forward_gate(reference, differentiated)  # Validate full4 dtype/shape/finite.
    for key, logits in (("reference_probabilities", reference), ("differentiable_probabilities", differentiated)):
        p = arrays.get(key)
        _require(isinstance(p, np.ndarray) and p.dtype == np.float32 and p.shape == (1, 4)
            and np.max(np.abs(p.astype(np.float64) - _probabilities(logits))) <= 1e-7, "Saved full-class probability arithmetic differs")
    # Reproduce the frozen policy's FP32 subtraction/CPU softmax exactly; this
    # imports arithmetic only and never constructs a model or opens weights.
    from . import input_attribution as attribution
    import torch
    gate, ref_prob, diff_prob = attribution._forward_gate(torch.from_numpy(reference), torch.from_numpy(differentiated),
                                                       attribution.FORWARD_EQUIVALENCE_POLICY)
    accepted = gate["accepted"]
    _require(_raw_equal(reference, inputs["reference_logits"])
        and _same(gradient.get("forward_equivalence_gate"), gate)
        and _raw_equal(arrays["reference_probabilities"], ref_prob.numpy())
        and _raw_equal(arrays["differentiable_probabilities"], diff_prob.numpy()), "Four-class saved reference gate differs")
    if accepted:
        _require(gradient.get("status") == "complete" and _same(gradient.get("gradient_backward_count"), 1)
            and _same(gradient.get("gradient_backward_attempt_count"), 1) and gradient.get("gradient_valid_for_probe") is True,
            "Accepted gradient must have exactly one backward")
        raw, masked, product = (arrays.get(k) for k in ("raw_input_gradient", "masked_input_gradient", "gradient_x_input"))
        _require(isinstance(raw, np.ndarray) and raw.dtype == np.float32 and raw.shape == x.shape
            and np.isfinite(raw).all(), "Finite saved FP32 raw input gradient required")
        expected_masked = raw.copy(); expected_masked[~mask] = np.float32(0)
        _require(_raw_equal(masked, expected_masked)
            and _raw_equal(product, np.multiply(expected_masked, x, dtype=np.float32)), "Signed GxI must use exact saved raw gradient and input")
    else:
        _require(gradient.get("status") == "inconclusive_forward_path_drift"
            and _same(gradient.get("gradient_backward_count"), 0) and _same(gradient.get("gradient_backward_attempt_count"), 0)
            and gradient.get("gradient_valid_for_probe") is False
            and not {"raw_input_gradient", "masked_input_gradient", "gradient_x_input"} & set(arrays),
            "Reference drift cannot generate or certify a gradient")
    return dict(report=gradient, claim=claim, inputs=inputs, arrays=arrays, reference_gate_accepted=accepted)


def _counts(report, accepted, quality_passed=None, eligible=None, controls_status=None):
    endpoint = report.get("endpoint_status")
    if not accepted:
        expected = ("reference_drift", 2, 0, False, True)
    elif quality_passed is False:
        expected = ("excluded_quality_gate", 14, 1, False, False)
    elif eligible is False:
        _require(endpoint in ("excluded_no_positive_support", "excluded_insufficient_complete_blocks"), "Window exclusion reason differs")
        expected = (endpoint, 14, 1, False, False)
    elif controls_status == "complete":
        expected = ("complete", 19, 1, True, False)
    else:
        raise ValueError("Published case lacks a terminal measured stage")
    observed = (endpoint, report.get("actual_model_forwards"), report.get("actual_input_backward_calls"),
                report.get("controls_executed"), report.get("candidate_batch_stop"))
    _require(_same(observed, expected), "Terminal status/actual call budget/batch-stop differs")
    _require((endpoint == "complete") is (report.get("effects") is not None), "Only complete controls may have effects")
    return expected[1], expected[2]


def _endpoint_reason(report, quality, window):
    if report["endpoint_status"] == "reference_drift":
        expected = "full_class_ordinary_differentiable_path_drift"
    elif quality is not None and not quality["numerical_results"]["numerically_supported_under_policy"]:
        expected = quality["numerical_results"]["status"]
    elif window is not None and not window["plan"]["eligible"]:
        expected = window["plan"]["status"]
        endpoint = ("excluded_no_positive_support" if expected == "ineligible_no_positive_signed_support"
                    else "excluded_insufficient_complete_blocks" if expected == "ineligible_insufficient_complete_blocks" else None)
        _require(endpoint is not None and report["endpoint_status"] == endpoint, "Exact window exclusion status differs")
    else:
        expected = None
    _require(_same(report.get("endpoint_reason"), expected), "Endpoint reason must come from the actual measured stage")


def _witness(before, after, index, row, expected_input, expected_mask, logits, *, stage, condition, tensors=None, point_id=None):
    target = row["fixed_target_index"]
    fields = dict(index=index, stage=stage, condition=condition, sample_id=row["sample_id"], case_id=row["case_id"],
        target_index=target, target_class=CLASSES[target], labels=[target], valid_samples=row["valid_samples"],
        input_tensor_sha256=_tensor_sha(expected_input), mask_sha256=_tensor_sha(expected_mask),
        input_requires_grad=index != 0, backbone_no_grad_bypassed=index != 0,
        all_eval=True, all_parameters_frozen=True)
    _require(all(_same(before.get(k), value) for k, value in fields.items()), "Actual call input/true target/route witness differs")
    if point_id is not None:
        _require(before.get("point_id") == point_id, "FD point order witness differs")
    _require(_same(after.get("index"), index) and after.get("stage") == stage and after.get("condition") == condition
        and after.get("logits") == logits[0].tolist() and after.get("logits_sha256") == _tensor_sha(logits),
        "Actual call logits/order witness differs")
    _require(all(_hex(after.get(k + "_sha256")) for k in ("sequence", "mask")),
             "Actual output sequence/mask digest observations required")
    if tensors is not None:
        _require(all(after.get(k + "_sha256") == _tensor_sha(tensors[k]) for k in ("sequence", "mask")),
                 "Actual saved sequence/mask witness differs")
        if index < 2:
            records = {k: dict(shape=list(v.shape), dtype="torch." + str(v.dtype), sha256=_tensor_sha(v)) for k, v in tensors.items()}
            modules = [dict(name=name, selector=selector, array_key=f"module_{j:02d}", time_axis=None)
                       for j, (name, selector) in enumerate(HOOKS)]
            _require(_same(after.get("tensors"), records) and _same(after.get("modules"), modules),
                     "Actual named module/raw tensor metadata differs")


def _outputs(arrays):
    _require(set(arrays) == OUTPUT_KEYS and arrays["logits"].dtype == np.float32 and arrays["logits"].shape == (1, 4)
        and arrays["probabilities"].dtype == np.float32 and arrays["probabilities"].shape == (1, 4)
        and np.max(np.abs(arrays["probabilities"].astype(np.float64) - _probabilities(arrays["logits"]))) <= 1e-7,
        "Saved full-class output/probabilities differ")
    seq, mask, times = (arrays[k] for k in ("sequence", "mask", "anchor_times"))
    _require(seq.dtype == np.float32 and seq.ndim == 3 and seq.shape[0] == 1 and mask.dtype == np.bool_
        and mask.shape == seq.shape[:2] and times.dtype == np.float32 and times.shape == (seq.shape[1],)
        and np.all(np.diff(times) > 0) and np.all(times >= 0)
        and all(arrays[k].dtype == np.float32 for k in ("module_00", "module_01", "module_02"))
        and _raw_equal(arrays["module_02"], arrays["logits"]),
        "Actual sequence/mask/one-dimensional anchors/module capture differs")


def verify_endpoint_cohort_case(directory, *, expected_manifest_sha256, expected_request_sha256=None,
        queue_path, registration_directory, cohort_directory):
    """Recompute one sealed case's evidence; no model, weights or media opened."""
    directory = Path(directory)
    inventory = _inventory(directory, expected_manifest_sha256)
    request_sha = _sha(directory / "request.json")
    _require(expected_request_sha256 is None or _hex(expected_request_sha256) and request_sha == expected_request_sha256,
             "External request pin differs")
    request, report = source._json(directory / "request.json"), source._json(directory / "case_report.json")
    _sources(directory, request)
    bound = source.load_registered_source_row(queue_path, expected_queue_sha256=source.QUEUE_PIN,
        registration_directory=registration_directory, expected_registration_sha256=source.REGISTRATION_PIN,
        cohort_directory=cohort_directory, sample_id=request.get("sample_id"))
    bridge = _metadata(directory, request, report, bound)
    engineering = _engineering_baseline(request, report, bridge)
    row, record_sha = bound["queue_row"], bound["frozen_record_sha256"]
    gradient = _input_gradient(directory, row, report, expected_sources=request["source_sha256"])
    _require(_sha(directory / "gradient/manifest.json") == report.get("gradient_manifest_sha256"), "Gradient manifest pin differs")
    _inventory(directory / "gradient", report["gradient_manifest_sha256"], maximum_files=12, maximum_total=8 * 1024 * 1024)
    quality = local = window = controls = None
    accepted = gradient["reference_gate_accepted"]
    if accepted:
        from .endpoint_cohort_local_gradient_quality import verify_endpoint_cohort_local_plan, verify_endpoint_cohort_local_quality
        local = verify_endpoint_cohort_local_plan(directory / "local_plan", expected_manifest_sha256=report["local_plan_manifest_sha256"],
            expected_cohort_manifest_sha256=COHORT_PIN, expected_cohort_json_sha256=COHORT_JSON_PIN,
            expected_frozen_cohort_record_sha256=record_sha)
        quality = verify_endpoint_cohort_local_quality(directory / "quality", expected_manifest_sha256=report["quality_manifest_sha256"],
            expected_cohort_manifest_sha256=COHORT_PIN, expected_cohort_json_sha256=COHORT_JSON_PIN,
            expected_frozen_cohort_record_sha256=record_sha)
        _require(_raw_equal(local["inputs"]["x"], gradient["inputs"]["audio"])
            and _raw_equal(local["inputs"]["mask"], gradient["inputs"]["audio_mask"])
            and _raw_equal(local["inputs"]["raw_gradient"], gradient["arrays"]["raw_input_gradient"])
            and quality["plan_manifest_sha256"] == local["manifest_sha256"]
            and _same(report.get("local_quality"), quality["numerical_results"]), "FD must bind saved true-target gradient/current input and exact plan")
        if quality["numerical_results"]["numerically_supported_under_policy"]:
            from .endpoint_cohort_plan import verify_endpoint_cohort_plan
            window = verify_endpoint_cohort_plan(directory / "window_plan", expected_manifest_sha256=report["window_plan_manifest_sha256"],
                expected_cohort_manifest_sha256=COHORT_PIN, expected_cohort_json_sha256=COHORT_JSON_PIN,
                expected_frozen_cohort_record_sha256=record_sha)
            _require(_raw_equal(window["inputs"]["x"], gradient["inputs"]["audio"])
                and _raw_equal(window["inputs"]["raw_gradient"], gradient["arrays"]["raw_input_gradient"])
                and _raw_equal(window["inputs"]["mask"], gradient["inputs"]["audio_mask"]), "Window ranking must use the same saved input/true-target gradient")
            if window["plan"]["eligible"]:
                from .endpoint_cohort_control_execution import verify_endpoint_cohort_window_controls
                controls = verify_endpoint_cohort_window_controls(directory / "controls", expected_manifest_sha256=report["controls_manifest_sha256"],
                    expected_cohort_manifest_sha256=COHORT_PIN, expected_frozen_cohort_record_sha256=record_sha,
                    window_plan_directory=directory / "window_plan")
                _require(controls["report"]["status"] == "complete"
                    and _same(controls["report"]["model_state_before"], report["model_state_before"])
                    and _same(controls["report"]["effects"], report.get("effects")), "Actual controls state/effects differ")
                saved_reference = _arrays(directory / "controls/saved_reference_logits.npz", {"reference_logits"})["reference_logits"]
                _require(_raw_equal(saved_reference, gradient["arrays"]["reference_logits"]),
                         "Controls must use the same ordinary full-class reference")
                aliases = dict(executor="endpoint_cohort_control_execution.py", generic_capture_io="endpoint_control_execution.py",
                    cohort_planner="endpoint_cohort_plan.py", cohort_protocol="endpoint_cohort_protocol.py",
                    input_attribution="input_attribution.py", trace_io="trace_recorder.py", parameter_guards="fixed_target_gradient_probe.py")
                fingerprints = {k: request["source_sha256"]["analysis/interpretability/" + name] for k, name in aliases.items()}
                fingerprints["model_implementation"] = request["source_sha256"]["src/avemotion/models.py"]
                _require(_same(controls["report"]["source_fingerprints_before"], fingerprints),
                         "Control core actual source fingerprints differ from frozen execution")
    count, backward = _counts(report, accepted,
        None if quality is None else quality["numerical_results"]["numerically_supported_under_policy"],
        None if window is None else window["plan"]["eligible"], None if controls is None else controls["report"]["status"])
    _endpoint_reason(report, quality, window)
    _require(_same(report.get("local_quality"), None if quality is None else quality["numerical_results"]),
             "Unexecuted local quality cannot have a numerical result")
    _require(len(list(directory.glob("actual_before_*.json"))) == len(list(directory.glob("actual_after_*.json"))) == count,
             "Exact total actual pre/post call witnesses required")
    for name, exists in (("local_plan", accepted), ("quality", accepted), ("window_plan", window is not None), ("controls", controls is not None)):
        _require((directory / name).exists() is exists, "Unexecuted downstream stage cannot carry saved effects")
        _require((report.get(name + "_manifest_sha256") is not None) is exists,
                 "Unexecuted stage must have null manifest pin")
    ref = _arrays(directory / "reference_arrays.npz", OUTPUT_KEYS); _outputs(ref)
    _require(_raw_equal(ref["logits"], gradient["arrays"]["reference_logits"]), "Ordinary reference differs from gradient source")
    x, mask = gradient["inputs"]["audio"], gradient["inputs"]["audio_mask"]
    for i in range(count):
        before, after = source._json(directory / f"actual_before_{i:02d}.json"), source._json(directory / f"actual_after_{i:02d}.json")
        tensors = None; point_id = None
        if i < 2:
            tensors = _arrays(directory / f"actual_forward_{i:02d}.npz", OUTPUT_KEYS); _outputs(tensors)
            logits = gradient["arrays"]["reference_logits" if i == 0 else "differentiable_logits"]
            _require(_raw_equal(tensors["logits"], logits) and (i != 0 or all(_raw_equal(ref[k], tensors[k]) for k in OUTPUT_KEYS)),
                     "Ordinary/differentiable saved actual output differs")
            stage, condition, input_x = ("ordinary_reference" if i == 0 else "gradient"), ("ordinary_reference" if i == 0 else "gradient"), x
        elif i < 14:
            stage = "FD"; point = local["plan"]["points"][i - 2]; point_id = point["point_id"]
            condition = point_id; input_x = local["points"][i - 2]
            logits = _arrays(directory / "quality/logits.npz", {"logits"})["logits"][i - 2:i - 1]
        else:
            stage, condition = "controls", ORDER[i - 14]
            tensors = controls["conditions"][i - 14]["tensors"]; input_x, logits = tensors["audio"], tensors["logits"]
        _witness(before, after, i, row, input_x, mask, logits, stage=stage, condition=condition, tensors=tensors, point_id=point_id)
    backend = source._json(directory / "backend_profile_execution.json")
    active = backend.get("active", {})
    _require(backend.get("restored") is True and _same(backend.get("before"), backend.get("after"))
        and _same(active, engineering["active_backend"])
        and active.get("mkldnn_enabled") is False and active.get("sdp_math_enabled") is True
        and all(active.get(k) is False for k in ("sdp_flash_enabled", "sdp_mem_efficient_enabled", "sdp_cudnn_enabled", "sdp_overrideable_enabled"))
        and report.get("execution_backend_profile") == PROFILE and report.get("backend_profile_restored") is True,
        "Same controlled CPU backend profile and restoration required")
    process = _supervision(directory, request, request_sha)
    worker = source._json(directory / "worker_manifest.json").get("files")
    expected_worker = {name: item for name, item in inventory.items() if name not in {"worker_manifest.json", "request.json"}
                       and not name.startswith(("supervision/", "source_before_execution/"))}
    _require(isinstance(worker, dict) and worker and _same(worker, expected_worker),
             "Worker-before-supervisor execution evidence manifest differs")
    _require(_sha(directory / "manifest.json") == expected_manifest_sha256 and _sha(directory / "request.json") == request_sha,
             "Case changed during readback")
    verdict = dict(schema_version=1, status="passed", case_id=row["case_id"], sample_id=row["sample_id"],
        partition=row["partition"], target_index=row["fixed_target_index"], target_class=row["fixed_target_class"],
        endpoint_status=report["endpoint_status"], actual_model_forwards=count, actual_input_backward_calls=backward,
        manifest_sha256=expected_manifest_sha256, request_sha256=request_sha,
        producer_source_sha256=APPROVED_PRODUCER_SHA256, source_sha256=request["source_sha256"],
        engineering_baseline_manifest_sha256=ENGINEERING_PIN,
        frozen_record_sha256=record_sha, queue_sha256=source.QUEUE_PIN, method_policy_sha256=source.METHOD_PIN,
        actual_trained_parent_bound=True, frozen_cohort_source_authenticated=True,
        backend_profile_verified=True, model_state_verified=True, process_reaped_verified=True,
        effects=report["effects"], candidate_batch_stop=report["candidate_batch_stop"],
        controls_executed=controls is not None, identity_exact=None if controls is None else controls["report"]["identity_exact"],
        local_quality=None if quality is None else quality["numerical_results"]["status"],
        local_quality_scope="two_fixed_local_directions_two_assessment_scales_only", full_gradient_certificate=False,
        ranking_certificate=False, IG_computed=False, paired_AV=False, cohort_complete=False, model_or_weight_reload=False)
    return dict(report=report, request=request, binding=bridge, gradient=gradient, quality=quality, controls=controls,
        local_plan=local, window_plan=window, inputs=gradient["inputs"], supervision=process, backend=backend,
        manifest_sha256=expected_manifest_sha256, request_sha256=request_sha, files=len(inventory),
        actual_trained_parent_bound=True, frozen_cohort_source_authenticated=True, actual_model_forwards=count,
        actual_input_backward_calls=backward, endpoint_complete=report["endpoint_status"] == "complete",
        local_quality_scope="two_fixed_local_directions_two_assessment_scales_only", full_gradient_certificate=False,
        ranking_certificate=False, IG_computed=False, paired_AV=False, cohort_complete=False, model_or_weight_reload=False,
        verdict=verdict)


def _supervision(directory, request, request_sha):
    """Finite process evidence; resource completion alone is not science."""
    process = source._json(directory / "supervision/process_receipt.json")
    claim = source._json(directory / "supervision/supervisor_claim.json")
    assigned = source._json(directory / "supervision/OS_job_assigned_before_handshake.json")
    admission = source._json(directory / "supervision/admission.json")
    handshake = assigned["handshake"]; policy = request["resource_policy"]
    from . import endpoint_cohort_case_cpu_scope as scope
    _require(_sha(Path(scope.__file__)) == request["source_sha256"].get(scope.SCOPE_SOURCE),
             "Current finite-scope arithmetic implementation differs")
    _require(_same(scope.decide(admission["snapshot"], policy), admission.get("decision")),
             "Historical physical/commit/disk admission arithmetic differs")
    execution_policy_name = "configs/interpretability_endpoint_cohort_case_cpu_v1.json"
    execution_policy = source._json(directory / "source_before_execution" / execution_policy_name)
    _require(_sha(directory / "source_before_execution" / execution_policy_name) == request.get("execution_policy_sha256")
        == request["source_sha256"].get(execution_policy_name)
        and _same(execution_policy.get("resource_policy"), policy)
        and execution_policy.get("method_policy_sha256") == source.METHOD_PIN
        and execution_policy.get("batch", {}).get("validation_execution_authorized") is False,
        "Frozen train execution policy bytes or resource policy differs")
    for evidence in (claim, handshake, process):
        _require(evidence.get("phase_id") == scope.PHASE_ID
            and all(_same(evidence.get(k), request[k]) for k in scope.CASE_KEYS),
            "Same finite process case declaration required")
    _require(type(policy.get("maximum_model_forwards")) is int and policy["maximum_model_forwards"] == 19
        and type(policy.get("maximum_input_backward_calls")) is int and policy["maximum_input_backward_calls"] == 1
        and policy.get("maximum_process_commit_bytes") == 2684354560
        and policy.get("maximum_worker_seconds") == 150 and policy.get("cooperative_worker_seconds") == 120,
        "Finite single-worker19/1 resource policy differs")
    _require(all(v.get("request_sha256") == request_sha for v in (process, claim, handshake, admission))
        and process.get("status") == "completed" and process.get("exit_code") == 0
        and process.get("worker_reaped") is True and process.get("worker_spawned") is True
        and process.get("termination_reason") is None and 0 < process.get("elapsed_seconds", 0) <= 155
        and claim.get("producer_entrypoint") == PRODUCER_PATH
        and claim.get("python_executable_sha256") == request.get("python_executable_sha256")
        and claim.get("import_contract", {}).get("package_import_performed") is False
        and handshake.get("producer_source_sha256") == APPROVED_PRODUCER_SHA256
        and _hex(handshake.get("nonce")) and handshake.get("worker_pid") == process.get("worker_pid")
        and type(handshake.get("worker_pid")) is int and handshake["worker_pid"] > 0
        and type(handshake.get("supervisor_pid")) is int and handshake["supervisor_pid"] > 0
        and handshake.get("supervisor_pid") == process.get("supervisor_pid")
        and handshake.get("handshake_id") == scope.HANDSHAKE_ID
        and handshake.get("maximum_model_forwards") == 19 and handshake.get("maximum_input_backward_calls") == 1
        and handshake.get("process_commit_limit_bytes") == 2684354560
        and handshake.get("maximum_worker_seconds") == 150
        and admission.get("decision", {}).get("admitted") is True,
        "Same actual request/PID/nonce/finite process closure required")
    _require(_same(claim.get("forced_worker_environment"), scope.WORKER_ENV)
        and claim.get("scope_source_sha256") == request["source_sha256"].get(scope.SCOPE_SOURCE)
        and claim.get("base_helpers_source_sha256") == scope.BASE_SOURCE_SHA256,
        "Exact CPU/offline environment and finite scope source required")
    project = Path(__file__).resolve().parents[2]
    expected_paths = [str(project), str(project / "src"), str(project / ".venv/Lib/site-packages")]
    _require(_same(claim.get("controlled_PYTHONPATH"), expected_paths)
        and claim.get("import_contract", {}).get("torch_spec_origin") == str(project / ".venv/Lib/site-packages/torch/__init__.py")
        and isinstance(claim.get("command"), list) and len(claim["command"]) == 6
        and claim["command"][:4] == [request.get("python_executable"), "-S", "-u", str(project / PRODUCER_PATH)]
        and claim["command"][4] == "--worker"
        and Path(claim["command"][5]).is_absolute() and Path(claim["command"][5]).suffix == ".json",
        "Exact base-Python/import-path/entry command required")
    for job in (assigned["job"], process["job"]):
        _require(job.get("assigned_pid") == process["worker_pid"] and job.get("configured_process_commit_limit_bytes") == 2684354560
            and job.get("kill_on_close") is True and job.get("maximum_active_processes") == 1, "Exact-PID bounded Windows Job differs")
    _require(0 < process["job"].get("peak_process_commit_bytes", 0) <= 2684354560
        and any(v.get("status") == "observed" for v in process.get("memory_observations", [])), "Actual committed-memory observations required")
    for name in ("stdout", "stderr"):
        _require(_sha(directory / "supervision" / (name + ".log")) == process[name + "_sha256"], "Actual supervisor log hash differs")
    return process


def main(argv=None):
    """Run this only after the caller's independent readback Job handshake."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--expected-request-sha256")
    parser.add_argument("--queue-path", required=True)
    parser.add_argument("--registration-directory", required=True)
    parser.add_argument("--cohort-directory", required=True)
    parser.add_argument("--output-verdict", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output_verdict)
    _require(not output.exists(), "Readback verdict must be a new immutable file")
    result = verify_endpoint_cohort_case(args.case, expected_manifest_sha256=args.expected_manifest_sha256,
        expected_request_sha256=args.expected_request_sha256, queue_path=args.queue_path,
        registration_directory=args.registration_directory, cohort_directory=args.cohort_directory)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result["verdict"], ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return result["verdict"]


if __name__ == "__main__":
    main()
