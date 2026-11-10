"""Analytic numerical checks and explicit synthetic tiny-HF adapter checks."""
from contextlib import nullcontext
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import analysis.interpretability.input_attribution as attribution
from test_frozen_features import tiny_factory

POLICY = Path(__file__).parents[1] / "configs/interpretability_forward_equivalence_v1.json"


class AnalyticBranch(torch.nn.Module):
    def __init__(self, branch="audio", power=2, drift=False):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.25))
        self.dropout = torch.nn.Dropout(.75)
        self.variant = "a0" if branch == "audio" else "v1"
        self.sample_rate = 16000
        self.backbone_frozen = True
        self.branch, self.power, self.drift = branch, power, drift

    def terms(self, batch):
        x = batch["audio" if self.branch == "audio" else "frames"]
        mask = batch["audio_mask" if self.branch == "audio" else "frame_mask"]
        expanded = mask.view(*mask.shape, *([1] * (x.ndim - 2))).expand_as(x)
        weights = (torch.arange(x.numel(), device=x.device).view_as(x) % 3 - 1).float()
        return x, expanded, weights

    def forward(self, batch):
        x, mask, weights = self.terms(batch)
        with torch.no_grad() if self.backbone_frozen else nullcontext():
            score = self.dropout((x.pow(self.power) * weights).masked_fill(~mask, 0)).sum()
        score = score * self.scale
        logits = torch.stack([(index + 1) * score + index * 10 for index in range(6)])[None]
        if self.drift and not self.backbone_frozen:
            logits = logits + .125
        return dict(logits=logits)


@pytest.fixture
def case():
    torch.set_num_threads(1)
    def make(branch="audio", method="integrated_gradients", power=2):
        model = AnalyticBranch(branch, power)
        model.scale.grad = torch.tensor(7.)
        model.dropout.training = False
        batch = dict(ids=["SYNTHETIC_ATTRIBUTION"], labels=torch.tensor([1]))
        if branch == "audio":
            batch.update(audio=torch.tensor([[2., -1., 3., 99., 99.]]),
                         audio_mask=torch.tensor([[True, True, True, False, False]]))
            duration = 3 / 16000
        else:
            batch.update(frames=torch.arange(1., 37.).view(1, 3, 3, 2, 2),
                         frame_mask=torch.tensor([[True, False, True]]),
                         frame_times_s=torch.tensor([[0., .02, .04]]))
            duration = .06
        context = dict(trace_id="SYNTHETIC_ATTRIBUTION", origin="synthetic_fixture", partition="train",
            sample_ids=batch["ids"], windows=[dict(start_s=2., end_s=2. + duration, mode="full_clip")])
        plan = dict(schema_version=1, plan_id="ATTRIBUTION_SYNTHETIC_FIXED", partition="train", branch=branch,
            sample_id=batch["ids"][0], target_class="dis", method=method,
            steps=8 if method == "integrated_gradients" else 1,
            baseline_domain="zero_in_normalized_model_input",
            aggregation="signed_sum_over_non_time_input_axes", score="target_logit")
        return model, batch, context, plan
    return make


@pytest.mark.parametrize("branch", ["audio", "visual"])
@pytest.mark.parametrize("power", [1, 2])
def test_trapezoidal_ig_matches_analytic_signed_contribution_and_completeness(tmp_path, case, branch, power):
    model, batch, context, plan = case(branch, power=power)
    flags = [m.training for m in model.modules()]
    state = {k: v.clone() for k, v in model.state_dict().items()}
    grad = model.scale.grad
    rng = torch.random.get_rng_state().clone()
    result = attribution.run_input_attribution(model, batch, branch, context, plan, tmp_path / "ig")
    report = result["report"]
    x, mask, weights = model.terms(batch)
    expected = (x.pow(power) * weights * model.scale.detach() * 2).masked_fill(~mask, 0)
    saved = result["tensors"]["attribution.npz"]
    torch.testing.assert_close(saved["attribution"], expected, rtol=1e-6, atol=1e-6)
    assert report["status"] == "complete" and report["forward_path_exact"]
    assert report["gradient_forward_count"] == plan["steps"] + 1
    assert report["total_forward_count"] == plan["steps"] + 2
    assert abs(report["completeness_residual"]) < 1e-4
    assert report["numerical_quality_status"] == "unassessed_no_predeclared_acceptance_threshold"
    assert saved["attribution"][~mask].count_nonzero() == 0
    assert (saved["attribution"] < 0).any() and (saved["attribution"] > 0).any()
    assert not report["explanation_faithfulness_verified"] and not report["actual_trained_parent_bound"]
    baseline = result["tensors"]["inputs.npz"]["baseline"]
    assert torch.equal(baseline[~mask], x[~mask]) and baseline[mask].count_nonzero() == 0
    assert flags == [m.training for m in model.modules()]
    assert model.backbone_frozen is True and model.scale.requires_grad
    assert model.scale.grad is grad and torch.equal(grad, torch.tensor(7.))
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in state.items())
    assert torch.equal(rng, torch.random.get_rng_state())
    assert attribution.verify_attribution(tmp_path / "ig")["report"] == report


def test_gradient_times_input_uses_fixed_target_logit_and_preserves_signed_raw_values(tmp_path, case):
    model, batch, context, plan = case(method="gradient_x_input")
    result = attribution.run_input_attribution(model, batch, "audio", context, plan, tmp_path / "gx")
    x, mask, weights = model.terms(batch)
    expected = (2 * x.square() * weights * model.scale.detach() * 2).masked_fill(~mask, 0)
    torch.testing.assert_close(result["tensors"]["attribution.npz"]["attribution"], expected)
    assert result["report"]["fixed_target_class"] == "dis"
    assert result["report"]["completeness_residual"] is None
    assert result["report"]["normalization"] == "none"
    other_plan = dict(plan, target_class="sad")
    other = attribution.run_input_attribution(model, batch, "audio", context, other_plan, tmp_path / "gx_other_target")
    torch.testing.assert_close(other["tensors"]["attribution.npz"]["attribution"], expected * 3)
    assert all(item["fixed_target_class"] == "sad" for item in other["report"]["observations"])


def test_differentiable_path_drift_is_inconclusive_and_does_not_publish_attribution(tmp_path, case):
    model, batch, context, plan = case()
    model.drift = True
    result = attribution.run_input_attribution(model, batch, "audio", context, plan, tmp_path / "drift")
    assert result["report"]["status"] == "inconclusive_forward_path_drift"
    assert not result["report"]["attribution_generated"] and result["report"]["gradient_forward_count"] == 0
    assert "attribution" not in result["tensors"]["attribution.npz"]
    assert model.backbone_frozen is True


@pytest.mark.parametrize("fault", ["test", "target", "steps", "baseline", "cached_features", "dtype", "time", "precision"])
def test_invalid_scope_or_contract_is_rejected_before_claim_or_forward(tmp_path, case, monkeypatch, fault):
    model, batch, context, plan = case()
    options = {}
    if fault == "test": context["partition"] = plan["partition"] = "test"
    if fault == "target": plan["target_class"] = "surprise"
    if fault == "steps": plan["steps"] = 0
    if fault == "baseline": plan["baseline_domain"] = "physical_silence"
    if fault == "cached_features": batch["frame_features"] = torch.zeros(1, 2)
    if fault == "dtype": batch["audio"] = batch["audio"].double()
    if fault == "time": context["windows"][0]["end_s"] += .01
    if fault == "precision": options["precision"] = "bf16"
    monkeypatch.setattr(model, "forward", lambda *a: pytest.fail("Invalid contract must not forward"))
    with pytest.raises(ValueError):
        attribution.run_input_attribution(model, batch, "audio", context, plan, tmp_path / "no", **options)
    assert not (tmp_path / "no").exists()


def test_failure_preserves_claim_exact_flags_grad_and_rng_and_refuses_reuse(tmp_path, case, monkeypatch):
    model, batch, context, plan = case()
    original = model.forward
    flags = [m.training for m in model.modules()]
    grad = model.scale.grad
    rng = torch.random.get_rng_state().clone()
    calls = []
    def fail(inputs):
        torch.rand(4)
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("synthetic IG baseline failure")
        return original(inputs)
    monkeypatch.setattr(model, "forward", fail)
    with pytest.raises(RuntimeError, match="synthetic IG"):
        attribution.run_input_attribution(model, batch, "audio", context, plan, tmp_path / "failed")
    assert (tmp_path / "failed/execution_claim.json").is_file()
    assert (tmp_path / "failed/inputs.npz").is_file() and (tmp_path / "failed/failure.json").is_file()
    assert model.backbone_frozen is True and flags == [m.training for m in model.modules()]
    assert model.scale.grad is grad and grad == 7
    assert torch.equal(rng, torch.random.get_rng_state())
    with pytest.raises(FileExistsError):
        attribution.run_input_attribution(model, batch, "audio", context, plan, tmp_path / "failed")
    with pytest.raises(ValueError): attribution.verify_attribution(tmp_path / "failed")


def test_after_readback_deadline_is_still_failure_and_restores_path(tmp_path, case, monkeypatch):
    model, batch, context, plan = case()
    clock = {"expired": False}
    monkeypatch.setattr(attribution, "time", SimpleNamespace(monotonic=lambda: 121. if clock["expired"] else 0.))
    actual = attribution.verify_attribution
    def late(path):
        result = actual(path)
        clock["expired"] = True
        return result
    monkeypatch.setattr(attribution, "verify_attribution", late)
    with pytest.raises(TimeoutError):
        attribution.run_input_attribution(model, batch, "audio", context, plan, tmp_path / "late")
    assert model.backbone_frozen is True and (tmp_path / "late/failure.json").is_file()
    with pytest.raises(ValueError): actual(tmp_path / "late")


def test_explicit_grad_context_works_even_when_caller_disables_gradients(tmp_path, case):
    model, batch, context, plan = case(method="gradient_x_input")
    with torch.inference_mode():
        result = attribution.run_input_attribution(model, batch, "audio", context, plan, tmp_path / "outer_inference")
    assert result["report"]["status"] == "complete"
    assert model.backbone_frozen is True


@pytest.mark.parametrize("branch", ["audio", "visual"])
@pytest.mark.parametrize("method", ["gradient_x_input", "integrated_gradients"])
@pytest.mark.parametrize("policy", [False, True])
def test_actual_tiny_hf_branch_adaptation_or_explicit_path_drift(tmp_path, branch, method, policy):
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    cfg = dict(branch=branch, variant="a0" if branch == "audio" else "v1", freeze_backbone=True,
               unfreeze_last_n=0, temporal_dim=16, temporal_heads=2, temporal_layers=1, dropout=.2)
    model = tiny_factory(cfg, 6)
    batch = dict(ids=["SYNTHETIC_TINY_HF_ONLY"], labels=torch.tensor([0]))
    if branch == "audio":
        batch.update(audio=torch.randn(1, 1600), audio_mask=torch.ones(1, 1600, dtype=torch.bool))
    else:
        batch.update(frames=torch.randn(1, 2, 3, 224, 224), frame_mask=torch.ones(1, 2, dtype=torch.bool),
                     frame_times_s=torch.tensor([[.02, .08]]))
    context = dict(trace_id="SYNTHETIC_TINY_HF_ONLY", origin="synthetic_fixture", partition="val",
                   sample_ids=batch["ids"], windows=[dict(start_s=0., end_s=.1, mode="full_clip")])
    plan = dict(schema_version=1, plan_id="SYNTHETIC_TINY_HF_ONLY", partition="val", branch=branch,
        sample_id=batch["ids"][0], target_class="ang", method=method, steps=1 if method == "gradient_x_input" else 2,
        baseline_domain="zero_in_normalized_model_input", aggregation="signed_sum_over_non_time_input_axes",
        score="target_logit")
    flags = [m.training for m in model.modules()]
    state = {k: v.clone() for k, v in model.state_dict().items()}
    result = attribution.run_input_attribution(model, batch, branch, context, plan, tmp_path / branch,
                                               forward_equivalence_policy=POLICY if policy else None)
    report = result["report"]
    assert report["status"] in {"complete", "inconclusive_forward_path_drift"}
    assert report["numerical_quality_status"] == "unassessed_no_predeclared_acceptance_threshold"
    assert report["attribution_generated"] == report["forward_equivalence_gate"]["accepted"]
    if policy:
        assert report["status"] == "complete"
        assert report["work_package"] == "INPUT-ATTRIBUTION-002"
        assert report["parent_work_package"] == "INPUT-ATTRIBUTION-001"
        assert report["forward_equivalence_policy_sha256"] == attribution.sha(POLICY)
        assert report["gradient_forward_count"] == (1 if method == "gradient_x_input" else 3)
        assert not report["engineering_equivalence_is_faithfulness"]
        assert not report["completeness_acceptance_assessed"]
        assert report["completeness_threshold"] is None and not report["integration_convergence_assessed"]
    else:
        assert report["work_package"] == "INPUT-ATTRIBUTION-001"
    if report["attribution_generated"]:
        assert result["tensors"]["attribution.npz"]["attribution"].count_nonzero() > 0
    assert model.backbone_frozen is True and flags == [m.training for m in model.modules()]
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in state.items())


def test_readback_refuses_modified_input_or_raw_attribution(tmp_path, case):
    model, batch, context, plan = case()
    attribution.run_input_attribution(model, batch, "audio", context, plan, tmp_path / "sealed")
    with (tmp_path / "sealed/attribution.npz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError): attribution.verify_attribution(tmp_path / "sealed")


class ControlledPathLogits(AnalyticBranch):
    """Synthetic gate fixture; its detach operation is not a scientific model."""
    def __init__(self, first, second, dtype=torch.float32):
        super().__init__()
        self.first, self.second, self.output_dtype = first, second, dtype

    def forward(self, batch):
        value = batch["audio"].masked_fill(~batch["audio_mask"], 0).sum()
        logits = value.new_tensor(self.first if self.backbone_frozen else self.second)[None]
        logits = logits + (value - value.detach()) * self.scale
        if not self.backbone_frozen:
            logits = logits.to(self.output_dtype)
        return dict(logits=logits)


@pytest.mark.parametrize("first,second,accepted", [
    ([0., -1., -2., -3., -4., -5.], [1e-6, -1., -2., -3., -4., -5.], True),
    ([0., -1., -2., -3., -4., -5.], [1.0001e-6, -1., -2., -3., -4., -5.], False),
    ([0., -1., -2., -3., -4., -5.], [2e-6, -1., -2., -3., -4., -5.], False),
    ([1000., 900., 800., 700., 600., 500.], [1000.000061, 900., 800., 700., 600., 500.], False),
    ([0., 4e-7, -1., -1., -1., -1.], [4e-7, 0., -1., -1., -1., -1.], False),
])
def test_explicit_fp32_policy_enforces_absolute_limits_and_identical_argmax(tmp_path, case, first, second, accepted):
    _, batch, context, plan = case(method="gradient_x_input")
    model = ControlledPathLogits(first, second)
    result = attribution.run_input_attribution(model, batch, "audio", context, plan, tmp_path / "gate",
                                               forward_equivalence_policy=POLICY)
    report = result["report"]
    assert report["forward_equivalence_gate"]["accepted"] is accepted
    assert report["attribution_generated"] is accepted
    assert report["forward_equivalence_gate"]["relative_tolerance"] == 0.
    assert report["forward_equivalence_gate"]["logit_absolute_error_limit"] == 1e-6
    assert report["forward_equivalence_gate"]["probability_absolute_error_limit"] == 1e-6
    assert model.backbone_frozen is True


@pytest.mark.parametrize("fault", ["nonfinite", "dtype", "model_dtype", "policy_threshold"])
def test_fp32_policy_rejects_nonfinite_dtype_drift_and_undeclared_policy(tmp_path, case, fault):
    _, batch, context, plan = case(method="gradient_x_input")
    first, second = [0., -1., -2., -3., -4., -5.], [0., -1., -2., -3., -4., -5.]
    if fault == "nonfinite": second[0] = float("nan")
    model = ControlledPathLogits(first, second, dtype=torch.float64 if fault == "dtype" else torch.float32)
    policy = POLICY
    if fault == "model_dtype": model.double()
    if fault == "policy_threshold":
        policy = tmp_path / "unsupported_policy.json"
        content = json.loads(POLICY.read_text())
        content["logit_max_absolute_error"] = 1e-5
        policy.write_text(json.dumps(content))
    with pytest.raises(ValueError):
        attribution.run_input_attribution(model, batch, "audio", context, plan, tmp_path / "rejected",
                                           forward_equivalence_policy=policy)
    assert model.backbone_frozen is True
    if fault in {"nonfinite", "dtype"}:
        assert (tmp_path / "rejected/failure.json").is_file()
    else:
        assert not (tmp_path / "rejected").exists()
