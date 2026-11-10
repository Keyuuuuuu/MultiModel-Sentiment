from copy import deepcopy
from pathlib import Path
import importlib.util
import pytest

path=Path(__file__).resolve().parents[1]/"scripts/ser_adaptive_batch_planner.py"
spec=importlib.util.spec_from_file_location("adaptive_batch",path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def row(fold=0,uar=.7,f1=.7,experiment="candidate"):
    return dict(dataset="iemocap",protocol="full4",manifest_sha256="a"*64,split_sha256="b"*64,
                fold=fold,seed=2026,classes=["ang","hap","neu","sad"],experiment_id=experiment,
                config_sha256="c"*64,source_sha256="d"*64,partition="val",status="completed",
                evidence_verified=True,metrics=dict(uar=uar,wa=.75,macro_f1=f1,n=40,support=[10]*4))

def policy():
    return dict(required_screening_folds=[0,2],
                promotion=dict(min_mean_uar_gain=.005,max_fold_uar_drop=.01,max_mean_f1_drop=.005))

def strategy():
    return dict(jobs=[
        dict(job_id="a",priority=10,requires=["media","source"],depends_on=[],test_enabled=False),
        dict(job_id="b",priority=5,requires=["media","source","parent_gate"],depends_on=["a"],test_enabled=False)])

def test_unknown_readiness_is_not_ready():
    result=m.propose_queue(strategy(),dict(owner_state="none"))
    assert result["proposed_jobs"]==[] and result["dispatch_allowed"] is False

@pytest.mark.parametrize("owner,action",[("active","observe_existing_owner_only"),("unknown","resolve_owner_first")])
def test_existing_or_unresolved_owner_prevents_new_proposal(owner,action):
    assert m.propose_queue(strategy(),dict(owner_state=owner))["action"]==action

def test_eligible_jobs_are_only_proposals_and_gate_is_not_completion():
    context=dict(owner_state="none",ready_flags=dict(media=True,source=True),completed_jobs=["a"])
    result=m.propose_queue(strategy(),context)
    assert result["proposed_jobs"]==[]
    context["ready_flags"]["parent_gate"]=True
    result=m.propose_queue(strategy(),context)
    assert [j["job_id"] for j in result["proposed_jobs"]]==["b"]
    assert result["dispatch_allowed"] is False and result["financial_admission_performed"] is False

def test_string_true_does_not_pass_a_gate():
    result=m.propose_queue(strategy(),dict(owner_state="none",ready_flags=dict(media="true",source=True)))
    assert result["proposed_jobs"]==[]

def test_unregistered_completion_is_refused():
    with pytest.raises(ValueError,match="Unregistered completion"):
        m.propose_queue(strategy(),dict(owner_state="none",completed_jobs=["old_other_scope"]))

def test_test_result_is_report_only_even_with_high_score():
    candidate=row(uar=.99);candidate["partition"]="test"
    result=m.review_result(candidate,row(uar=.5))
    assert result["action"]=="report_only_no_tuning" and result["next_candidate_proposals"]==[]

@pytest.mark.parametrize("key,value",[("dataset","crema"),("manifest_sha256","e"*64),("fold",2),("seed",7)])
def test_different_comparison_identity_is_refused(key,value):
    candidate=row();candidate[key]=value
    with pytest.raises(ValueError):
        m.review_result(candidate,row(experiment="reference"))

def test_missing_or_unverified_results_are_not_promoted():
    candidate=row();del candidate["metrics"]["macro_f1"]
    assert m.review_result(candidate)["action"]=="collect_missing_evidence"
    candidate=row();candidate["evidence_verified"]=False
    assert m.review_result(candidate)["action"]=="collect_missing_evidence"

@pytest.mark.parametrize("value",[float("nan"),float("inf"),70,True,-.1])
def test_wrong_units_and_nonfinite_scores_are_refused(value):
    candidate=row();candidate["metrics"]["uar"]=value
    with pytest.raises(ValueError):
        m.review_result(candidate)

def test_online_train_scores_do_not_create_an_overfitting_diagnosis():
    candidate=row();candidate.update(train_metric_mode="online_augmented",train_metrics={"uar":.99})
    result=m.review_result(candidate)
    assert "train_val_UAR_gap_pp" not in result and "not_compared" in result["train_val_gap_status"]

def test_actual_data_wait_can_request_profiling_but_never_dispatch():
    candidate=row();candidate["timing"]={"gpu_seconds":100,"samples_per_second":12,"data_wait_fraction":.4}
    result=m.review_result(candidate)
    assert result["next_candidate_proposals"]==["profile_input_pipeline_before_next_sealed_batch"]
    assert result["dispatch_allowed"] is False

def test_failed_fit_is_preserved_not_converted_to_zero_score():
    candidate=row();candidate["status"]="failed";candidate.pop("metrics")
    assert m.review_result(candidate)["action"]=="preserve_and_diagnose"

def test_single_good_fold_is_provisional():
    result=m.review_result(row(uar=.72),row(uar=.7,experiment="reference"))
    assert result["action"]=="confirm_on_required_validation_folds"
    assert result["scientific_promotion"] is False
    gate=m.paired_promotion([row(uar=.72)],[row(uar=.7,experiment="reference")],policy())
    assert gate["promotion_passed"] is None and gate["missing_folds"]==[2]

def test_two_matching_validation_folds_can_pass_registered_gate():
    result=m.paired_promotion([row(0,.72),row(2,.73)],
                              [row(0,.7,experiment="reference"),row(2,.7,experiment="reference")],policy())
    assert result["promotion_passed"] is True and result["test_used"] is False
    assert result["dispatch_allowed"] is False

def test_mean_gain_does_not_hide_a_large_fold_regression():
    result=m.paired_promotion([row(0,.75),row(2,.68)],
                              [row(0,.7,experiment="reference"),row(2,.7,experiment="reference")],policy())
    assert result["mean_UAR_gain_pp"]>0 and result["promotion_passed"] is False

def test_promotion_rejects_test_and_duplicate_fold_and_config_drift():
    refs=[row(0,.7,experiment="reference"),row(2,.7,experiment="reference")]
    candidates=[row(0,.72),row(2,.72)];candidates[1]["partition"]="test"
    with pytest.raises(ValueError):m.paired_promotion(candidates,refs,policy())
    with pytest.raises(ValueError):m.paired_promotion([row(0),row(0)],refs,policy())
    candidates=[row(0,.72),row(2,.72)];candidates[1]["config_sha256"]="e"*64
    with pytest.raises(ValueError):m.paired_promotion(candidates,refs,policy())

def test_support_mismatch_or_prediction_count_drift_is_refused():
    candidate=row();candidate["metrics"]["support"]=[1]*4
    with pytest.raises(ValueError):m.review_result(candidate)
    candidate=row();candidate["metrics"]["n"]=44;candidate["metrics"]["support"]=[11]*4
    with pytest.raises(ValueError):m.review_result(candidate,row(experiment="reference"))


def test_cli_binds_exact_input_bytes_and_preserves_previous_decision(tmp_path):
    import json,hashlib,subprocess,sys
    strategy_path=tmp_path/'strategy.json';result_path=tmp_path/'result.json';output=tmp_path/'decision.json'
    strategy_path.write_text(json.dumps({'result_policy':policy()}),encoding='utf-8')
    result_path.write_text(json.dumps(row()),encoding='utf-8')
    args=[sys.executable,'-B',str(path),'--action','review','--strategy',str(strategy_path),'--result',str(result_path),'--output',str(output)]
    first=subprocess.run(args,capture_output=True);assert first.returncode==0
    decision=json.loads(output.read_text(encoding='utf-8'));assert decision['input_file_sha256']['result']==hashlib.sha256(result_path.read_bytes()).hexdigest()
    before=output.read_bytes();second=subprocess.run(args,capture_output=True)
    assert second.returncode!=0 and output.read_bytes()==before
