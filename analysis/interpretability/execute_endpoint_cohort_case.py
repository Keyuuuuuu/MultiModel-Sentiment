"""One frozen train case, at most19 real forwards and1 input backward.

This new entry preserves all sealed engineering producers. It refuses val;
the frozen validation gate needs a separately reviewed entry after train.
"""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATHS = [
    "analysis/interpretability/execute_endpoint_cohort_case.py",
    "analysis/interpretability/endpoint_cohort_case_cpu_scope.py",
    "analysis/interpretability/endpoint_cohort_case_readback.py",
    "analysis/interpretability/endpoint_cohort_cpu_scope.py",
    "analysis/interpretability/windows_memory_job.py",
    "analysis/interpretability/endpoint_cohort_real_case.py",
    "analysis/interpretability/endpoint_cohort_protocol.py",
    "analysis/interpretability/endpoint_cohort_plan.py",
    "analysis/interpretability/endpoint_window_plan.py",
    "analysis/interpretability/iemocap_cohort.py",
    "analysis/interpretability/fixed_target_gradient_probe.py",
    "analysis/interpretability/input_attribution.py",
    "analysis/interpretability/capture_iemocap_audio.py",
    "analysis/interpretability/iemocap_mmap_parent.py",
    "analysis/interpretability/cpu_math_profile.py",
    "analysis/interpretability/trace_recorder.py",
    "analysis/interpretability/window_controls.py",
    "analysis/interpretability/endpoint_cohort_local_gradient_quality.py",
    "analysis/interpretability/local_gradient_refinement.py",
    "analysis/interpretability/directional_gradient_quality.py",
    "analysis/interpretability/endpoint_cohort_control_execution.py",
    "analysis/interpretability/endpoint_control_execution.py",
    "src/avemotion/models.py", "src/avemotion/datasets.py", "src/avemotion/train.py",
    "src/avemotion/manifest.py", "src/avemotion/splits.py",
    "configs/interpretability_forward_equivalence_v1.json",
    "configs/interpretability_endpoint_cohort_v1.json",
    "configs/interpretability_endpoint_cohort_case_cpu_v1.json",
    "artifacts/interpretability/A000_LOCAL_PARENT_READINESS_001_20261105/assets/wavlm_large_c142_config_R2.json",
]


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text("utf-8"))


def write(p, value):
    with Path(p).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def worker(request_path):
    sys.path.insert(0, str(ROOT))
    from analysis.interpretability.endpoint_cohort_case_cpu_scope import validate_cohort_case_handshake
    validate_cohort_case_handshake(request_path)
    request = read(request_path)
    execution_policy_path = ROOT / "configs/interpretability_endpoint_cohort_case_cpu_v1.json"
    execution_policy = read(execution_policy_path)
    if (sha(execution_policy_path) != request["execution_policy_sha256"]
            or request["resource_policy"] != execution_policy["resource_policy"]
            or request["method_policy_sha256"] != execution_policy["method_policy_sha256"]):
        raise ValueError("Exact frozen per-case resource and method policy required")
    if request["partition"] != "train":
        raise ValueError("This reviewed train entry refuses val before protocol coverage admission")
    if set(request["source_sha256"]) != set(SOURCE_PATHS):
        raise ValueError("Complete reviewed literal dependency whitelist required")
    output = Path(request["case_directory"])
    if (not output.is_dir() or output.is_symlink() or list(output.iterdir())
            or not output.resolve().is_relative_to((ROOT / "artifacts/interpretability").resolve())):
        raise ValueError("New empty regular independent case directory required")
    packages = ROOT / ".venv/Lib/site-packages"
    sys.path.insert(0, str(packages));sys.path.insert(0, str(ROOT / "src"))
    for name in ("numpy", "torch"):
        spec = importlib.util.find_spec(name)
        if spec is None or not Path(spec.origin).resolve().is_relative_to(packages.resolve()):
            raise ValueError("Exact project venv dependencies required after Job handshake")
    import numpy as np
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from analysis.interpretability.endpoint_cohort_real_case import prepare_registered_cohort_input
    from analysis.interpretability import capture_iemocap_audio as adapter, input_attribution as ia
    from analysis.interpretability.cpu_math_profile import controlled_cpu_math_profile
    from analysis.interpretability.fixed_target_gradient_probe import run_fixed_target_gradient_probe
    from analysis.interpretability.endpoint_cohort_local_gradient_quality import plan_endpoint_cohort_local_quality, assess_endpoint_cohort_local_quality
    from analysis.interpretability.endpoint_cohort_plan import plan_endpoint_cohort_interventions
    from analysis.interpretability.endpoint_cohort_control_execution import run_endpoint_cohort_window_controls
    started = time.monotonic();before = [];after = [];handles = [];captured = {}
    fd = windows = quality = controls = gradient = backend = None
    def remaining():
        left = request["resource_policy"]["cooperative_worker_seconds"] - (time.monotonic() - started)
        if left <= 0:
            raise TimeoutError("Finite frozen-cohort cooperative case deadline")
        return min(120, left)
    def th(value):
        return hashlib.sha256(value.detach().contiguous().numpy().tobytes()).hexdigest()
    def state(model):
        return dict(model_state_sha256=ia.model_state_sha256(model, remaining),
            model_buffers_sha256=ia.model_buffers_sha256(model, remaining),
            model_computation_sha256=ia.model_computation_sha256(model, remaining))
    def unchanged():
        remaining()
        for name, pin in request["source_sha256"].items():
            if sha(ROOT / name) != pin:
                raise ValueError("Frozen calculation source changed during case")
        for key, path in request["parent_files"].items():
            if sha(path) != request["binding"][key]:
                raise ValueError("Exact completed parent bytes changed during case")
        if sha(request["queue_path"]) != request["queue_sha256"]:
            raise ValueError("Frozen source-bound original cohort changed")
        remaining()
    try:
        bound = prepare_registered_cohort_input(request, max_seconds=remaining())
        case = bound["case"];row = bound["queue_row"];target = row["fixed_target_index"]
        if (target != request["target_index"] or row["fixed_target_class"] != request["target_class"]
                or bound["frozen_record_sha256"] != request["frozen_record_sha256"]
                or row["partition"] != "train" or row["sample_id"] == "Ses03F_impro02_F007"):
            raise ValueError("New remaining-train frozen true-class binding required; never rerun engineering case")
        method = read(ROOT / "configs/interpretability_endpoint_cohort_v1.json")
        if (sha(ROOT / "configs/interpretability_endpoint_cohort_v1.json") != request["method_policy_sha256"]
                or request["binding"]["checkpoint_sha256"] != method["checkpoint_sha256"]
                or request["binding"]["run_id"] != method["parent_run_id"]
                or sha(ROOT / "src/avemotion/models.py") != method["model_source_sha256"]):
            raise ValueError("Exact original frozen method/model version required")
        baseline_directory = Path(request["engineering_case_directory"])
        if sha(baseline_directory / "manifest.json") != execution_policy["engineering_phase_b_manifest_sha256"]:
            raise ValueError("Original completed engineering baseline pin required")
        baseline_inventory = read(baseline_directory / "manifest.json")["files"]
        for name in ("backend_profile_execution.json", "phase_b_report.json"):
            if sha(baseline_directory / name) != baseline_inventory[name]["sha256"]:
                raise ValueError("Pinned engineering backend/state evidence differs")
        baseline_backend = read(baseline_directory / "backend_profile_execution.json")
        baseline_report = read(baseline_directory / "phase_b_report.json")
        model, paths, override, completion = adapter._load_parent(request["binding"], case, 0, "cpu", adapter.build_model)
        if {k: str(v) for k, v in paths.items()} != request["parent_files"] or type(model).__name__ != "AudioBranch":
            raise ValueError("Original default-factory completed AudioBranch required")
        write(output / "parent_input_binding.json", dict(parent_binding=request["binding"], identities=case["identities"],
            windows=case["windows"], prepared_metadata=case["prepared_metadata"], protocol_paths=case["protocol_paths"],
            prepared_locator=case["prepared_locator"], parent_completion_contract=completion, model_loading_override=override,
            frozen_cohort_record=bound["frozen_row"], frozen_record_sha256=bound["frozen_record_sha256"],
            engineering_baseline=dict(manifest_sha256=execution_policy["engineering_phase_b_manifest_sha256"],
                backend_sha256=baseline_inventory["backend_profile_execution.json"]["sha256"],
                report_sha256=baseline_inventory["phase_b_report.json"]["sha256"],
                active_backend=baseline_backend["active"],model_state=baseline_report["model_state_after"])))
        (output / "parent_evidence").mkdir()
        for key, path in paths.items():
            if key == "checkpoint_sha256":
                continue
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != request["binding"][key]:
                raise ValueError("Small parent evidence changed")
            with (output / "parent_evidence" / path.name).open("xb") as f:f.write(data)
        hooks = [("backbone.feature_projection.projection", []), ("backbone.encoder.layers.0", [0]), ("classifier", [])]
        def pre(module, args):
            if type(module).__name__ != "AudioBranch":
                return
            i = len(before);batch = args[0];x = batch["audio"]
            if i < 2:
                stage = "ordinary_reference" if i == 0 else "gradient"
                name = stage;expected = row["normalized_model_input_sha256"]
            elif i < 14 and fd is not None:
                stage = "FD";meta = fd["plan"]["points"][i - 2]
                name = meta["point_id"];expected = meta["input_tensor_sha256"]
            elif i < 19 and windows is not None:
                stage = "controls";meta = windows["plan"]["conditions"][i - 14]
                name = meta["condition"];expected = meta["input_tensor_sha256"]
            else:
                raise ValueError("No forward outside declared reference/gradient12FD/5control order")
            need_grad = i != 0
            if (x.dtype != torch.float32 or x.device.type != "cpu" or th(x) != expected
                    or x.requires_grad is not need_grad or module.backbone_frozen is not (not need_grad)
                    or batch["ids"] != [row["sample_id"]] or batch["labels"].tolist() != [target]
                    or not torch.equal(batch["audio_mask"], case["batch"]["audio_mask"])
                    or any(m.training for m in module.modules()) or any(p.requires_grad for p in module.parameters())
                    or torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1
                    or torch.is_inference_mode_enabled()):
                raise ValueError("Actual case input/route/frozen target/CPU state differs")
            captured.clear()
            event = dict(index=i, stage=stage, condition=name, sample_id=row["sample_id"], case_id=row["case_id"],
                target_index=target, target_class=row["fixed_target_class"], labels=[target], valid_samples=row["valid_samples"],
                input_tensor_sha256=th(x), mask_sha256=th(batch["audio_mask"]), input_requires_grad=need_grad,
                backbone_no_grad_bypassed=need_grad, all_eval=True, all_parameters_frozen=True)
            if stage == "FD":event["point_id"] = name
            before.append(event);write(output / f"actual_before_{i:02d}.json", event)
        def capture(name, selector):
            def hook(module, args, out):
                if len(before) > 2:
                    return
                value = out
                for key in selector:value = value[key]
                if name in captured or not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
                    raise ValueError("One FP32 module capture per initial forward required")
                if value.numel() * value.element_size() > 2 * 1024 * 1024:
                    raise ValueError("Bounded initial actual module tensor required")
                captured[name] = value.detach().clone()
            return hook
        def post(module, args, out):
            if type(module).__name__ != "AudioBranch":
                return
            i = len(after)
            if i >= len(before) or out["logits"].shape != (1, 4) or not torch.isfinite(out["logits"]).all():
                raise ValueError("Finite actual four-class forward in order required")
            event = dict(index=i, stage=before[i]["stage"], condition=before[i]["condition"], logits=out["logits"].detach()[0].tolist(),
                logits_sha256=th(out["logits"]), sequence_sha256=th(out["sequence"]), mask_sha256=th(out["mask"]))
            if i < 2:
                if set(captured) != {name for name, _ in hooks}:
                    raise ValueError("Every initial named layer must be captured independently")
                tensors = {k: out[k].detach().clone() for k in ("logits", "sequence", "mask")}
                tensors["probabilities"] = out["logits"].detach().softmax(-1)
                tensors["anchor_times"] = module._times(out["sequence"].shape[1], out["sequence"].device).detach().clone()
                tensors.update({f"module_{j:02d}": captured[name] for j, (name, _) in enumerate(hooks)})
                if sum(v.numel() * v.element_size() for v in tensors.values()) > 8 * 1024 * 1024:
                    raise ValueError("Bounded initial actual tensor archive required")
                arrays = {k: v.numpy() for k, v in tensors.items()}
                with (output / f"actual_forward_{i:02d}.npz").open("xb") as f:np.savez(f, **arrays)
                if i == 0:
                    with (output / "reference_arrays.npz").open("xb") as f:np.savez(f, **arrays)
                event["tensors"] = {k: dict(shape=list(v.shape), dtype=str(v.dtype), sha256=th(v)) for k, v in tensors.items()}
                event["modules"] = [dict(name=name, selector=sel, array_key=f"module_{j:02d}", time_axis=None) for j, (name, sel) in enumerate(hooks)]
            after.append(event);write(output / f"actual_after_{i:02d}.json", event)
        handles.append(torch.nn.modules.module.register_module_forward_pre_hook(pre))
        modules = dict(model.named_modules())
        for name, selector in hooks:handles.append(modules[name].register_forward_hook(capture(name, selector)))
        handles.append(torch.nn.modules.module.register_module_forward_hook(post))
        initial = state(model);unchanged()
        if initial != baseline_report["model_state_after"]:
            raise ValueError("Same full model state as engineering baseline required")
        with controlled_cpu_math_profile() as backend:
            if backend["active"] != baseline_backend["active"]:
                raise ValueError("Exact engineering active backend profile required")
            with torch.inference_mode(False), torch.no_grad(), torch.autocast("cpu", enabled=False):
                original_out = model(case["batch"]);reference = original_out["logits"].detach().clone();del original_out
            gradient = run_fixed_target_gradient_probe(model, case["batch"], target_index=target,
                reference_logits=reference, directory=output / "gradient", max_seconds=remaining())
            g = gradient["report"]
            if g["model_state_before"] != initial or g["model_state_after"] != initial:
                raise ValueError("Model changed across reference and gradient")
            if g["status"] != "complete":
                endpoint = "reference_drift";reason = "full_class_ordinary_differentiable_path_drift"
            else:
                x = case["batch"]["audio"].numpy();mask = case["batch"]["audio_mask"].numpy()
                raw = gradient["tensors"]["raw_input_gradient"].numpy()
                fd = plan_endpoint_cohort_local_quality(x, raw, mask, output / "local_plan", sample_id=row["sample_id"],
                    target_index=target, frozen_cohort_record=bound["frozen_row"],
                    expected_cohort_manifest_sha256=request["original_cohort_manifest_sha256"],
                    expected_input_sha256=row["normalized_model_input_sha256"], expected_gradient_sha256=hashlib.sha256(raw.tobytes()).hexdigest())
                logits = [];old_flag = model.backbone_frozen
                try:
                    model.backbone_frozen = False
                    for point in fd["points"]:
                        remaining();batch = dict(case["batch"]);batch["audio"] = torch.from_numpy(point.copy()).requires_grad_(True)
                        with torch.inference_mode(False), torch.enable_grad(), torch.autocast("cpu", enabled=False):
                            out = model(batch);logits.append(out["logits"].detach()[0].numpy().copy())
                        del out, batch
                finally:model.backbone_frozen = old_flag
                observations = [{k: r[k] for k in ("point_id", "input_tensor_sha256", "sample_id", "case_id", "target_index", "target_class")}
                                for r in before[2:14]]
                quality = assess_endpoint_cohort_local_quality(output / "local_plan", np.stack(logits), observations,
                    output / "quality", expected_plan_manifest_sha256=fd["manifest_sha256"])
                if not quality["numerical_results"]["numerically_supported_under_policy"]:
                    endpoint = "excluded_quality_gate";reason = quality["numerical_results"]["status"]
                else:
                    windows = plan_endpoint_cohort_interventions(x, raw, mask, output / "window_plan", sample_id=row["sample_id"],
                        target_index=target, frozen_cohort_record=bound["frozen_row"],
                        expected_cohort_manifest_sha256=request["original_cohort_manifest_sha256"],
                        expected_input_sha256=row["normalized_model_input_sha256"],
                        expected_gxi_sha256=th(gradient["tensors"]["gradient_x_input"]))
                    if not windows["plan"]["eligible"]:
                        endpoint = ("excluded_no_positive_support" if windows["plan"]["status"] == "ineligible_no_positive_signed_support"
                                    else "excluded_insufficient_complete_blocks")
                        reason = windows["plan"]["status"]
                    else:
                        controls = run_endpoint_cohort_window_controls(model, case["batch"], output / "window_plan", output / "controls",
                            expected_window_plan_manifest_sha256=windows["manifest_sha256"],
                            expected_cohort_manifest_sha256=request["original_cohort_manifest_sha256"],
                            expected_frozen_cohort_record_sha256=request["frozen_record_sha256"], reference_logits=reference, max_seconds=remaining())
                        if controls["report"]["status"] != "complete" or controls["report"]["identity_exact"] is not True:
                            raise ValueError("Complete actual five controls and exact identity required")
                        for j, condition in enumerate(controls["conditions"]):
                            for key in ("logits", "sequence", "mask"):
                                tensor = condition["tensors"][key]
                                digest = th(tensor) if isinstance(tensor, torch.Tensor) else hashlib.sha256(tensor.tobytes()).hexdigest()
                                if digest != after[14 + j][key + "_sha256"]:
                                    raise ValueError("Control core saved tensors differ from actual observed output")
                        endpoint = "complete";reason = None
        write(output / "backend_profile_execution.json", backend)
        final = state(model)
        if not backend["restored"] or final != initial:
            raise ValueError("Whole-case state or backend integrity failed")
        unchanged()
        count, backs = ((19, 1) if controls is not None else (14, 1) if fd is not None else (2, 0))
        if len(before) != count or len(after) != count or gradient["report"]["gradient_backward_count"] != backs:
            raise ValueError("Exact bounded case call counts differ")
        report = dict(schema_version=1, status="actual_frozen_endpoint_cohort_case_measured", case_id=row["case_id"],
            sample_id=row["sample_id"], partition="train", fold=0, seed=2026, classes=request["classes"],
            target_index=target, target_class=row["fixed_target_class"], valid_samples=row["valid_samples"], sample_rate=16000,
            source_audio_sha256=row["source_audio_sha256"], normalized_input_sha256=row["normalized_model_input_sha256"],
            endpoint_status=endpoint, endpoint_reason=reason, actual_model_forwards=count, actual_input_backward_calls=backs,
            controls_executed=controls is not None, local_quality=None if quality is None else quality["numerical_results"],
            effects=None if controls is None else controls["report"]["effects"], candidate_batch_stop=endpoint == "reference_drift",
            actual_trained_parent_bound=True, parent_binding=request["binding"], parent_completion_contract=completion, model_loading_override=override,
            frozen_record_sha256=request["frozen_record_sha256"], queue_sha256=request["queue_sha256"], method_policy_sha256=request["method_policy_sha256"],
            model_state_before=initial, model_state_after=final, execution_backend_profile="cpu_math_sdpa_mkldnn_disabled_v1", backend_profile_restored=True,
            gradient_manifest_sha256=sha(output / "gradient/manifest.json"), local_plan_manifest_sha256=None if fd is None else fd["manifest_sha256"],
            quality_manifest_sha256=None if quality is None else sha(output / "quality/manifest.json"),
            window_plan_manifest_sha256=None if windows is None else windows["manifest_sha256"],
            controls_manifest_sha256=None if controls is None else sha(output / "controls/manifest.json"),
            elapsed_seconds=time.monotonic() - started, error=None, paired_AV=False, ranking_certificate=False, IG_or_power8=False,
            resource_scope="one_case19_max_forwards1_max_backward_not_whole_cohort_or_physical_memory_guarantee")
        write(output / "case_report.json", report)
        write(output / "worker_manifest.json", dict(files={p.relative_to(output).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(output.rglob("*")) if p.is_file()}))
        print(json.dumps(dict(sample_id=row["sample_id"], status=endpoint, forwards=count, backwards=backs)))
    except BaseException as error:
        if backend is not None and not (output / "backend_profile_execution.json").exists():
            write(output / "backend_profile_execution.json", backend)
        write(output / "failure.json", dict(type=type(error).__name__, message=str(error), forward_starts=len(before),
            completed_forwards=len(after), elapsed_seconds=time.monotonic() - started, same_attempt_retry=False))
        raise
    finally:
        for h in handles:h.remove()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":worker(sys.argv[2])
    else:raise SystemExit("This frozen train producer runs only inside its exact-PID finite scope")
