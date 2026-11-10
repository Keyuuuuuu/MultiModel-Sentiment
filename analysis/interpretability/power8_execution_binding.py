"""One source-bound power8 case: generation, role sealing, then observations.

The hooks witness this synchronous call path and compare actual inputs/logits
with sealed producer observations. Hash chains are integrity records, not an
independent trusted clock, signatures, or proof of unseen historical evidence.
Synthetic execution is useful engineering evidence and never real-pilot or
paid-resource admission. This module does not construct models or edit inputs.
"""
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from . import capture_iemocap_audio as reference_reader
from . import iemocap_power8 as outer_reader
from . import input_attribution as identity_reader
from . import power8_controls as controls_reader
from . import power8_ranked_window_plan as planner
from . import reparameterized_ig_quality as quality_reader
from .iemocap_cohort import verify_iemocap_cohort
from .trace_recorder import canonical, sha

WORK_PACKAGE="IEMOCAP-POWER8-EXECUTION-BINDING-001"
VERIFY_SCOPE="same_process_instrumented_call_order_and_sealed_source_consistency_not_independent_time_attestation"
CONDITIONS=["original","identity_clone","target","low","random"]
MODEL_KEYS=("model_state_sha256","model_buffers_sha256","model_computation_sha256","model_implementation_sha256")


def _read(path):
    return json.loads(Path(path).read_text("utf-8"))


def _write(path,value):
    with Path(path).open("xb") as stream:stream.write(canonical(value)+b"\n")


def _signature(value):
    if not isinstance(value,torch.Tensor):raise ValueError("Actual tensor observation required")
    array=value.detach().cpu().contiguous().numpy()
    return dict(dtype=str(value.dtype),shape=list(value.shape),sha256=hashlib.sha256(array.tobytes()).hexdigest())


def _source_paths(producer,model,execution_plan):
    return dict(binding=Path(__file__),producer=Path(producer),model=Path(model),execution_plan=Path(execution_plan),
        reference_adapter=Path(reference_reader.__file__),outer_adapter=Path(outer_reader.__file__),
        controls=Path(controls_reader.__file__),quality=Path(quality_reader.__file__),planner=Path(planner.__file__),
        raw=Path(outer_reader.power8.__file__),input_attribution=Path(identity_reader.__file__),
        diagnostic=Path(outer_reader.power8.diagnostic.__file__),trace_recorder=Path(reference_reader.trace_source.__file__),
        window_controls=Path(outer_reader.power8.diagnostic._write.__code__.co_filename),
        attribution_binding=Path(outer_reader.registered.__file__),datasets=Path(reference_reader.dataset_source.__file__),
        models=Path(reference_reader.model_source.__file__))


def _execution_plan(plan,mode,sample,target,index,valid,model_sha):
    recipe=plan.get("input_recipe",{});method=plan.get("attribution",{});execution=plan.get("execution",{})
    expected=dict(method="reparameterized_integrated_gradients",parameterization="alpha_equals_t_power",power=8,
                  steps=[32,64,128],model_gradient_precision="fp32",accumulation_precision="fp64",
                  quality_policy_sha256=quality_reader.POLICY_SHA256)
    if (plan.get("mode")!=mode or plan.get("window_policy_sha256")!=planner.POLICY_SHA256
            or plan.get("model_source_sha256")!=model_sha or recipe.get("expected_sample_id")!=sample
            or recipe.get("fixed_truth_class")!=target or recipe.get("fixed_truth_index")!=index
            or recipe.get("valid_samples")!=valid or recipe.get("sample_rate")!=16000
            or any(method.get(k)!=v for k,v in expected.items())
            or execution.get("maximum_forward_counts")!={"reference":1,"attribution":454,"controls":5,"total":460}
            or execution.get("paid_or_GPU_or_training_actions") is not False):
        raise ValueError("The predeclared finite execution plan must bind this exact source/input/truth/power8 case")


def _copy_reference(source,destination):
    for name in outer_reader.REFERENCE_FILES:
        target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
        with (source/name).open("rb") as src,target.open("xb") as dst:shutil.copyfileobj(src,dst)


def _generation_sources(source_files):
    names=dict(wrapper="outer_adapter",power8="raw",diagnostic="diagnostic",input_attribution="input_attribution",
        attribution_binding="attribution_binding",adapter="reference_adapter",models="models",datasets="datasets",
        trace_recorder="trace_recorder",window_controls="window_controls")
    return {key:source_files[name]["sha256"] for key,name in names.items()}


def _real_cohort(policy,reference,cohort_directory,manifest,splits):
    if cohort_directory is None or manifest is None or splits is None:
        raise ValueError("Real mode requires the original frozen cohort and explicit original manifest/split JSON")
    expected=policy["cohort_binding"];directory=Path(cohort_directory)
    for name,key in (("manifest.json","manifest_sha256"),("cohort.json","cohort_json_sha256"),("candidates.json","candidates_json_sha256")):
        if sha(directory/name)!=expected[key]:raise ValueError("Real V2 cohort bytes differ from their original frozen selection")
    verified=verify_iemocap_cohort(directory,manifest=manifest,splits=splits)
    report=reference["adapter_report"];context=reference["trace"]["context"]
    truth=int(reference["tensors"]["input/labels"][0]);case_id=f"fold0:{context['partition']}:{context['sample_ids'][0]}:{policy['classes'][truth]}"
    members=[c for c in verified["cohort"]["cases"] if c["case_id"]==case_id]
    if (len(members)!=1 or report["synthetic"] is not False or report["actual_real_trained_parent"] is not True
            or sha(manifest)!=policy["manifest_sha256"] or sha(splits)!=policy["split_sha256"]):
        raise ValueError("Real case must be an original selected Full5531 cohort member with a real parent")
    member=members[0]
    if (not member["selected"] or member["target_index"]!=truth
            or any(member[k]!=report["identities"][k] for k in ("prepared_sha256","source_audio_sha256","manifest_sha256","split_sha256"))
            or int(reference["tensors"]["input/audio_mask"].sum())!=member["prepared_samples"]):
        raise ValueError("Real selected-case truth/media/preparation bytes differ from the captured reference")
    return dict(case=member,cohort_manifest_sha256=expected["manifest_sha256"],verification_scope=verified["verification_scope"])


def _model_identity(model):
    implementation=inspect.getsourcefile(type(model))
    if implementation is None:raise ValueError("Readable actual model implementation required")
    return dict(model_state_sha256=identity_reader.model_state_sha256(model),
        model_buffers_sha256=identity_reader.model_buffers_sha256(model),
        model_computation_sha256=identity_reader.model_computation_sha256(model),model_implementation_sha256=sha(implementation))


class _ForwardRecorder:
    """Observe a root module through real torch pre/post hooks, without edits."""
    def __init__(self,binding,stage,count,controls=False):
        self.binding,self.stage,self.expected,self.controls=binding,stage,count,controls
        self.records=[];self.handles=[];self.ready=None;self.pending=None;self.inflight=None;self.after_count=0

    def on_model_ready(self,model):
        if self.ready is not None or not isinstance(model,torch.nn.Module) or getattr(model,"variant",None)!="a0":
            raise ValueError("One actual A000 root module must be instrumented per producer")
        self.binding._gate(self.stage)
        identity=_model_identity(model)
        if identity["model_implementation_sha256"]!=self.binding.claim["source_files"]["model"]["sha256"]:
            raise ValueError("Actual loaded model implementation differs from the pre-generation source claim")
        self.ready=dict(model=identity,case_claim_sha256=self.binding.claim_sha,
            instrumentation_source_sha256=self.binding.claim["source_files"]["binding"]["sha256"])
        self.handles=[model.register_forward_pre_hook(self._before),model.register_forward_hook(self._after)]

    def before_forward(self,condition,index):
        if (not self.controls or self.pending is not None or index!=len(self.records)+1
                or index>5 or condition!=CONDITIONS[index-1]):
            raise ValueError("Exactly five ordered condition callbacks required before actual calls")
        self.binding._gate(self.stage);self.pending=(condition,index)

    def _before(self,model,args):
        self.binding._gate(self.stage)
        if self.inflight is not None or len(self.records)>=self.expected or not args or not isinstance(args[0],dict):
            raise ValueError("Unexpected/reentrant/extra observed model call")
        batch=args[0]
        if batch.get("ids")!=[self.binding.claim["sample_id"]]:raise ValueError("Actual call sample differs from the case claim")
        inputs={k:_signature(batch[k]) for k in ("audio","audio_mask","labels")}
        if any(inputs[k]!=self.binding.claim["input_tensor_identity"][k] for k in ("audio_mask","labels")):
            raise ValueError("Actual call mask/truth differs from the pre-generation case")
        self.inflight=dict(index=len(self.records)+1,input_tensor_identity=inputs,case_claim_sha256=self.binding.claim_sha)
        if self.controls:
            if self.pending!=(CONDITIONS[len(self.records)],len(self.records)+1):raise ValueError("Actual control call lacks its before callback")
            self.inflight.update(condition=self.pending[0],role_plan_sha256=self.binding.role_sha)

    def _after(self,model,args,output):
        if self.inflight is None or not isinstance(output,dict):raise ValueError("Actual model output lacked its matching pre-hook")
        logits=output.get("logits")
        if not isinstance(logits,torch.Tensor) or logits.dtype!=torch.float32 or logits.shape!=(1,4) or not torch.isfinite(logits).all():
            raise ValueError("Actual finite FP32 four-class logits required")
        self.inflight["logits"]=logits.detach().cpu()[0].tolist()
        self.records.append(self.inflight);self.inflight=None

    def after_forward(self,condition,index,logits):
        if (not self.controls or self.pending!=(condition,index) or len(self.records)!=index
                or self.records[-1]["logits"]!=logits.detach().cpu()[0].tolist()):
            raise ValueError("After callback differs from the actual observed control output")
        self.pending=None;self.after_count+=1

    def close(self):
        for handle in self.handles:handle.remove()
        self.handles=[]

    def finish(self):
        if (self.ready is None or len(self.records)!=self.expected or self.inflight is not None
                or (self.controls and (self.pending is not None or self.after_count!=5))):
            raise ValueError("Missing actual model instrumentation or incomplete actual forward sequence")
        return dict(stage=self.stage,model_ready=self.ready,observed_forward_count=len(self.records),observations=self.records,
            after_condition_callback_count=self.after_count if self.controls else None)


def _compare_observations(proof,source,controls=False):
    if controls:
        records=_read(source/"report.json")["observations"]
    else:
        count=_read(source/"attribution/report.json")["total_forward_count"]
        records=[_read(source/"attribution"/f"forward_{i:03d}.json") for i in range(1,count+1)]
    if len(records)!=proof["observed_forward_count"]:raise ValueError("Saved producer forward count differs from actual hook observations")
    for actual,saved in zip(proof["observations"],records):
        if actual["index"]!=saved["index"] or actual["logits"]!=saved["logits"]:
            raise ValueError("Saved producer output differs from actual observed forward")
        if controls:
            if actual["condition"]!=saved["condition"] or actual["input_tensor_identity"]!=saved["input_tensor_identity"]:
                raise ValueError("Saved control condition/input differs from actual observed call")
        elif actual["input_tensor_identity"]["audio"]["sha256"]!=saved["input_tensor_sha256"]:
            raise ValueError("Saved alpha input differs from actual observed call")
    claim=_read(source/("execution_claim.json" if controls else "attribution/execution_claim.json"))
    if proof["model_ready"]["model"]!={k:claim[k] for k in MODEL_KEYS}:
        raise ValueError("Loaded pre-forward model differs from sealed producer function/state")


def _control_context(directory,case):
    raw_directory=_controls_directory(directory,case)
    if case.get("mode")=="real_pilot":
        from . import iemocap_power8_controls as real_controls
        real_controls.preflight_iemocap_power8_controls(directory/"controls")
    claim,report=(_read(raw_directory/name) for name in ("execution_claim.json","report.json"))
    for record in (claim,report):
        context=record.get("context",{})
        if context.get("partition") not in {"train","val"}:
            raise ValueError("Control reader refuses test before tensor reads")
        if (record.get("schema_version")!=2 or record.get("classes")!=case["classes"]
                or record.get("class_contract")!=reference_reader.IEMOCAP_AUDIO_ONLY_CONTRACT
                or context.get("partition")!=case["partition"] or context.get("sample_ids")!=[case["sample_id"]]
                or context.get("fold")!=case["fold"]):
            raise ValueError("Control JSON-only class/context differs from its bound case")
    if claim["context"]!=report["context"]:raise ValueError("Control claim/report JSON context differs")
    expected=dict(_read(directory/"reference/trace/trace.json")["context"],
        origin="provided_model_unverified" if case.get("mode")=="real_pilot" else "synthetic_fixture")
    actual=dict(claim["context"]);actual.pop("trace_id",None);expected.pop("trace_id",None)
    if outer_reader.ANCHOR in actual:
        raw_context=_read(directory/"attribution_32/attribution/execution_claim.json")["context"]
        if actual.pop(outer_reader.ANCHOR)!=raw_context[outer_reader.ANCHOR]:raise ValueError("Control shared registration anchor differs")
    if actual!=expected:raise ValueError("Control parent/source/time context differs from the exact frozen reference")
    return claim


def _controls_directory(directory,case):
    """Keep the unregistered engineering layout readable without upgrading it."""
    output=Path(directory)/"controls"
    return output/"controls" if case.get("mode")=="real_pilot" else output


def _verified_controls(directory,case):
    """Real cases require the registered parent adapter, never raw self-flags."""
    output=Path(directory)/"controls"
    if case.get("mode")!="real_pilot":
        return controls_reader.verify_power8_controls(output)
    from . import iemocap_power8_controls as real_controls
    if not planner._hex(case.get("cpu_admission_sha256")):
        raise ValueError("Real controls require the pre-generation CPU admission identity")
    result=real_controls.verify_iemocap_power8_controls(output,reference_directory=Path(directory)/"reference")
    report=result["adapter_report"]
    expected=case["source_files"].get("real_controls_adapter",{}).get("sha256")
    if (expected is None or report.get("execution_source_sha256",{}).get("wrapper")!=expected
            or report.get("synthetic") is not False or report.get("actual_trained_parent_bound") is not True
            or report.get("parent_binding")!=case["parent_binding"]
            or report.get("reference_files_sha256")!=case["reference_files_sha256"]
            or report.get("cpu_admission_sha256")!=case.get("cpu_admission_sha256")):
        raise ValueError("Real controls must retain the pre-generation adapter and verified real parent")
    return result


def _cpu_admission(directory,case,*,execution=False,phase="case",path=None):
    """Historical readback never probes resources or demands a live old worker."""
    if case.get("mode")!="real_pilot":return None
    if execution and torch.get_num_threads()!=1:
        raise ValueError("Real CPU execution requires exactly one observed Torch thread")
    expected=case.get("cpu_admission_sha256")
    if not planner._hex(expected):raise ValueError("Real case requires its externally pinned CPU admission")
    source=case.get("source_files",{}).get("cpu_admission",{})
    if source.get("sha256")!=expected:raise ValueError("Real case CPU source snapshot differs from its admission")
    if path is None:
        relative=Path(source.get("snapshot",""))
        if not relative.parts or relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Safe relative frozen CPU admission snapshot required")
        path=Path(directory)/relative
    from . import power8_cpu_admission as admission
    result=admission.verify_power8_cpu_admission(path,expected_sha256=expected,phase=phase,
        binding=case["parent_binding"],fold=case["fold"],partition=case["partition"],sample_id=case["sample_id"],
        execution=execution)
    _cpu_sources(result,case["source_files"]["producer"]["sha256"],case["source_files"]["execution_plan"]["sha256"])
    return result


def _cpu_sources(admitted,producer_sha,request_sha):
    if (not planner._hex(producer_sha) or not planner._hex(request_sha)
            or admitted.get("producer_sha256")!=producer_sha or admitted.get("request_sha256")!=request_sha):
        raise ValueError("CPU admission producer/request source differs from the pre-generation case")


def _cpu_probe(directory,case,name,phase,expected_sha):
    if case.get("mode")!="real_pilot":return
    from . import power8_cpu_admission as admission
    result=_cpu_admission(directory,case,execution=False,phase=phase)
    path=Path(directory)/name
    if not planner._hex(expected_sha) or sha(path)!=expected_sha:
        raise ValueError("The pre-forward CPU execution probe differs from its bound event")
    probe=_read(path)
    if probe.get("phase")!=phase:raise ValueError("CPU execution probe belongs to a different case phase")
    admission.verify_power8_cpu_execution_probe(probe,result)


def _control_sources(case,claim):
    sources=dict(source_sha256="controls",planner_source_sha256="planner",diagnostic_source_sha256="diagnostic",
        input_attribution_source_sha256="input_attribution",trace_recorder_source_sha256="trace_recorder",window_controls_source_sha256="window_controls")
    if any(claim.get(k)!=case["source_files"][name]["sha256"] for k,name in sources.items()):
        raise ValueError("Actual control/helper sources differ from the pre-generation source snapshots")
    for name in ("on_model_ready","before_forward","after_forward"):
        hook=claim.get("instrumentation_hooks",{}).get(name)
        if (not isinstance(hook,dict) or hook.get("implementation_sha256")!=case["source_files"]["binding"]["sha256"]
                or hook.get("name")!="_ForwardRecorder."+name):
            raise ValueError("The saved control producer must consume this case's actual instrumentation callbacks")


def _events(directory,claim_sha):
    events=[];previous=None
    for index,path in enumerate(sorted((directory/"events").glob("*.json")),1):
        event=_read(path)
        if path.name!=f"{index:02d}.json" or event.get("index")!=index or event.get("previous_event_sha256")!=previous or event.get("case_claim_sha256")!=claim_sha:
            raise ValueError("Execution order event chain differs")
        previous=sha(path);events.append(event)
    return events


class Power8ExecutionBinding:
    """One synchronous source producer; failed/old output directories are never reused."""
    def __init__(self,directory,claim,source_paths,real_metadata):
        self.directory=Path(directory);self.claim=claim;self.claim_sha=sha(self.directory/"case_claim.json")
        self.source_paths=source_paths;self.real_metadata=real_metadata;self.completed=[];self.role_sha=None;self.role_manifest_sha=None
        self.active=None;self.failed=False;self.controls_done=False

    def _event(self,kind,**details):
        existing=sorted((self.directory/"events").glob("*.json"));index=len(existing)+1
        _write(self.directory/"events"/f"{index:02d}.json",dict(index=index,kind=kind,case_claim_sha256=self.claim_sha,
            previous_event_sha256=None if not existing else sha(existing[-1]),**details))

    def _sources(self):
        if any(sha(path)!=self.claim["source_files"][key]["sha256"] for key,path in self.source_paths.items()):
            raise ValueError("A frozen producer/model/tool source changed during the bound case")

    def _gate(self,stage):
        if self.failed or self.active!=stage or sha(self.directory/"case_claim.json")!=self.claim_sha:
            raise ValueError("Actual forward is outside its pre-sealed case generation stage")
        if self.claim.get("mode")=="real_pilot" and torch.get_num_threads()!=1:
            raise ValueError("Actual real CPU forward requires exactly one observed Torch thread")
        if stage=="controls":
            if (self.role_sha is None or sha(self.directory/"role_plan.json")!=self.role_sha
                    or sha(self.directory/"role_plan_manifest.json")!=self.role_manifest_sha):
                raise ValueError("A sealed role plan is required before every actual control forward")

    def _producer(self,producer):
        source=inspect.getsourcefile(producer)
        if source is None or sha(source)!=self.claim["source_files"]["producer"]["sha256"]:
            raise ValueError("Producer callback differs from its pre-generation source claim")
        self._sources()

    def _failure(self,error,observer=None):
        self.failed=True
        if not (self.directory/"failure.json").exists():
            _write(self.directory/"failure.json",dict(error_type=type(error).__name__,message=str(error),stage=self.active,
                completed_steps=self.completed,retry_same_directory_allowed=False,
                observed_partial_forwards=[] if observer is None else observer.records))

    def run_attribution(self,steps,producer):
        if self.failed or self.controls_done or len(self.completed)>=3 or steps!=[32,64,128][len(self.completed)]:
            raise ValueError("New bound attributions must execute exactly32,64,128 once in order")
        self._producer(producer)
        admitted=_cpu_admission(self.directory,self.claim,execution=True,phase="attribution",path=self.source_paths.get("cpu_admission"))
        output=self.directory/f"attribution_{steps}"
        if output.exists():raise FileExistsError("A producer may only create its new owned output directory")
        stage=f"attribution_{steps}";self.active=stage
        details={}
        if admitted is not None:
            probe_path=self.directory/f"cpu_{stage}_probe.json";_write(probe_path,admitted["execution_probe"])
            details["cpu_execution_probe_sha256"]=sha(probe_path)
        self._event(stage+"_before",output_directory=output.name,planned_forward_count=2*(steps+1),**details)
        observer=_ForwardRecorder(self,stage,2*(steps+1))
        try:
            producer(output,observer.on_model_ready)
            proof=observer.finish();observer.close();self._sources()
            verified=outer_reader.verify_iemocap_power8(output,reference_directory=self.directory/"reference")
            _compare_observations(proof,output)
            if verified["adapter_report"]["execution_source_sha256"]["wrapper"]!=self.claim["source_files"]["outer_adapter"]["sha256"]:
                raise ValueError("An old wrapper execution cannot be promoted into the new source producer")
            _write(self.directory/f"{stage}_observations.json",proof)
            self._event(stage+"_after",output_manifest_sha256=sha(output/"manifest.json"),
                observed_forward_count=proof["observed_forward_count"],observations_sha256=sha(self.directory/f"{stage}_observations.json"))
            self.completed.append(steps);self.active=None
            return verified
        except BaseException as error:self._failure(error,observer);raise
        finally:observer.close()

    def seal_role_plan(self):
        if self.failed or self.completed!=[32,64,128] or self.role_sha is not None:
            raise ValueError("All three newly observed generations are required before sealing roles")
        self._sources()
        paths=[self.directory/f"attribution_{n}" for n in (32,64,128)]
        qplan=dict(schema_version=1,plan_id=self.claim["case_id"]+":power8_quality",partition=self.claim["partition"],branch="audio",
            sample_id=self.claim["sample_id"],target_class=self.claim["target_class"],runs=[dict(steps=n,directory=str(p/"attribution"),
                manifest_sha256=sha(p/"attribution/manifest.json")) for n,p in zip((32,64,128),paths)])
        try:
            qpolicy=Path(__file__).resolve().parents[2]/"configs/interpretability_reparameterized_ig_quality_v1.json"
            assessed=quality_reader.assess_reparameterized_ig_quality(qplan,qpolicy,self.directory/"quality")
            derived=planner.derive_registered_power8_ranked_window_plan(self.directory/"reference",quality_directory=self.directory/"quality",
                attribution_directories=paths,policy_path=self.directory/"policy.json")
            if derived["status"]!="derived_registered_numerically_qualified":
                raise ValueError("Quality/ranking/complete-window gate failed; no intervention may execute")
            _write(self.directory/"role_plan.json",derived);self.role_sha=sha(self.directory/"role_plan.json")
            role_claim=dict(case_claim_sha256=self.claim_sha,role_plan_sha256=self.role_sha,source_identity=derived["source_identity"],
                source_identity_sha256=derived["source_identity_sha256"],generation_events_sha256=[sha(p) for p in sorted((self.directory/"events").glob("*.json"))],
                generation_before_observed_calls_verified=True,scope=self.claim["mode"],paid_resource_authorization=False,
                real_pilot_execution_admitted=False,role_plan_precedes_controls_required=True)
            _write(self.directory/"role_claim.json",role_claim)
            self._event("role_plan_sealed",role_plan_sha256=self.role_sha,role_claim_sha256=sha(self.directory/"role_claim.json"))
            inventory={p.relative_to(self.directory).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in self.directory.rglob("*") if p.is_file()}
            _write(self.directory/"role_plan_manifest.json",dict(schema_version=1,files=inventory));self.role_manifest_sha=sha(self.directory/"role_plan_manifest.json")
            self._sources()
            return dict(role_plan=derived,quality=assessed,role_plan_path=str(self.directory/"role_plan.json"),
                role_plan_sha256=self.role_sha,role_claim_sha256=sha(self.directory/"role_claim.json"))
        except BaseException as error:self._failure(error);raise

    def run_controls(self,producer):
        if self.failed or self.role_sha is None or self.controls_done:
            raise ValueError("One sealed source-bound role plan is required before controls")
        self._producer(producer);_verify_role(self.directory,self.claim,self.real_metadata)
        admitted=_cpu_admission(self.directory,self.claim,execution=True,phase="controls",path=self.source_paths.get("cpu_admission"))
        output=self.directory/"controls"
        if output.exists():raise FileExistsError("Controls require their unique new output directory")
        self.active="controls"
        details={}
        if admitted is not None:
            probe_path=self.directory/"cpu_controls_probe.json";_write(probe_path,admitted["execution_probe"])
            details["cpu_execution_probe_sha256"]=sha(probe_path)
        self._event("controls_before",role_plan_sha256=self.role_sha,role_manifest_sha256=self.role_manifest_sha,planned_forward_count=5,**details)
        observer=_ForwardRecorder(self,"controls",5,controls=True)
        try:
            producer(output,_read(self.directory/"role_plan.json"),observer.on_model_ready,observer.before_forward,observer.after_forward)
            proof=observer.finish();observer.close();self._sources()
            _control_context(self.directory,self.claim)
            result=_verified_controls(self.directory,self.claim)
            raw_directory=_controls_directory(self.directory,self.claim)
            _compare_observations(proof,raw_directory,controls=True)
            if (result["report"]["status"]!="complete" or result["report"]["effects"] is None
                    or _read(raw_directory/"derived_plan.json")!=_read(self.directory/"role_plan.json")):
                raise ValueError("The five saved control outcomes do not complete the sealed role plan")
            claim=_read(raw_directory/"execution_claim.json")
            _control_sources(self.claim,claim)
            if claim["source_sha256"]!=self.claim["source_files"]["controls"]["sha256"]:
                raise ValueError("Control producer implementation differs from the generation source claim")
            first=_read(self.directory/"attribution_32/attribution/execution_claim.json")
            reference=reference_reader.verify_iemocap_audio(self.directory/"reference")
            if (proof["model_ready"]["model"]!={k:first[k] for k in MODEL_KEYS}
                    or any(claim[k]!=first[k] for k in ("original_backbone_frozen","original_training_flags","parameter_requires_grad"))
                    or _signature(result["tensors"]["reference_logits"])!=_signature(reference["tensors"]["output/logits"])):
                raise ValueError("Control model state/function differs from the generated attribution model")
            _write(self.directory/"controls_observations.json",proof)
            self._event("controls_after",output_manifest_sha256=sha(output/"manifest.json"),observed_forward_count=5,
                observations_sha256=sha(self.directory/"controls_observations.json"))
            self.controls_done=True;self.active=None
            report=_expected_report(self.directory,self.claim)
            _write(self.directory/"binding_report.json",report)
            inventory={p.relative_to(self.directory).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in self.directory.rglob("*") if p.is_file()}
            _write(self.directory/"manifest.json",dict(schema_version=1,files=inventory))
            return self.finalize()
        except BaseException as error:self._failure(error,observer);raise
        finally:observer.close()

    def finalize(self):
        return verify_power8_execution_binding(self.directory,**self.real_metadata)


def begin_power8_execution_binding(reference_directory,policy_path,directory,*,mode,producer_source_path,model_source_path,
                                   execution_plan_path,cohort_directory=None,manifest=None,splits=None,
                                   cpu_admission_path=None,expected_cpu_admission_sha256=None):
    if mode not in {"synthetic_engineering","real_pilot"}:raise ValueError("One explicit engineering or real-pilot case mode required")
    if mode=="real_pilot" and (cohort_directory is None or manifest is None or splits is None):
        raise ValueError("Real mode requires original cohort/manifest/split JSON before any source/tensor read")
    if mode=="real_pilot" and (cpu_admission_path is None or not planner._hex(expected_cpu_admission_sha256)):
        raise ValueError("Real mode requires an externally pinned supervised CPU admission before source/tensor reads")
    if mode=="real_pilot" and torch.get_num_threads()!=1:
        raise ValueError("Real CPU execution requires exactly one observed Torch thread")
    directory,reference_directory=Path(directory).resolve(),Path(reference_directory).resolve()
    if directory.exists():raise FileExistsError("One immutable source-generation binding directory per case")
    if directory.is_relative_to(reference_directory) or reference_directory.is_relative_to(directory):raise ValueError("Reference and new binding may not contain each other")
    policy=planner._policy(policy_path);reference_metadata=outer_reader._metadata_scope(reference_directory)
    if mode=="real_pilot":
        from . import power8_cpu_admission as admission
        reference_claim,_=reference_metadata
        admitted=admission.verify_power8_cpu_admission(cpu_admission_path,expected_sha256=expected_cpu_admission_sha256,
            phase="before_generation",binding=reference_claim["parent_binding"],fold=reference_claim["fold"],
            partition=reference_claim["partition"],sample_id=reference_claim["sample_id"],execution=True)
        for path in (Path(producer_source_path),Path(execution_plan_path)):
            if not path.is_file() or path.is_symlink() or path.stat().st_size>2*1024*1024:
                raise ValueError("Finite explicit CPU producer/request source files required")
        _cpu_sources(admitted,sha(producer_source_path),sha(execution_plan_path))
    reference=reference_reader.verify_iemocap_audio(reference_directory);context=reference["trace"]["context"];report=reference["adapter_report"]
    if context["fold"]!=0 or context["partition"] not in {"train","val"}:raise ValueError("Fixed fold0 train/val case required")
    if mode=="synthetic_engineering" and report["synthetic"] is not True:raise ValueError("Engineering mode cannot relabel a real reference")
    member=None if mode=="synthetic_engineering" else _real_cohort(policy,reference,cohort_directory,manifest,splits)
    generation_sources=outer_reader._sources()
    if report["execution_source_sha256"]!={k:generation_sources[k] for k in ("models","datasets","adapter","trace_recorder")}:
        raise ValueError("Captured reference execution differs from the pre-generation producer sources")
    sources=_source_paths(producer_source_path,model_source_path,execution_plan_path)
    if mode=="real_pilot":
        from . import iemocap_power8_controls as real_controls
        sources["real_controls_adapter"]=Path(real_controls.__file__)
        sources.update(cpu_admission=Path(cpu_admission_path),cpu_admission_verifier=Path(admission.__file__),
            cpu_policy=Path(admission.POLICY_PATH))
    for key,path in sources.items():
        if not path.is_file() or path.is_symlink() or path.stat().st_size>2*1024*1024:raise ValueError("Finite explicit source/plan files required")
    execution_plan=_read(execution_plan_path)
    if mode=="synthetic_engineering" and execution_plan.get("synthetic") is False:raise ValueError("Engineering plan cannot declare a real study")
    truth=int(reference["tensors"]["input/labels"][0]);sample=context["sample_ids"][0];target=policy["classes"][truth]
    _execution_plan(execution_plan,mode,sample,target,truth,int(reference["tensors"]["input/audio_mask"].sum()),sha(model_source_path))
    directory.mkdir(parents=True,exist_ok=False);(directory/"events").mkdir();(directory/"source_snapshot").mkdir()
    _copy_reference(reference_directory,directory/"reference")
    with (directory/"policy.json").open("xb") as stream:stream.write(Path(policy_path).read_bytes())
    inventory={}
    for key,path in sources.items():
        snapshot_path=directory/"source_snapshot"/(key+path.suffix)
        with path.open("rb") as src,snapshot_path.open("xb") as dst:shutil.copyfileobj(src,dst)
        inventory[key]=dict(sha256=sha(path),snapshot=snapshot_path.relative_to(directory).as_posix())
    if generation_sources!=_generation_sources(inventory):raise ValueError("Generation source bytes changed while sealing the initial case claim")
    claim=dict(schema_version=1,work_package=WORK_PACKAGE,created_at=datetime.now(timezone.utc).isoformat(),mode=mode,
        policy_sha256=planner.POLICY_SHA256,case_id=f"fold0:{context['partition']}:{sample}:{target}",sample_id=sample,partition=context["partition"],fold=0,
        classes=policy["classes"],target_class=target,target_index=truth,parent_binding=report["parent_binding"],
        reference_files_sha256=outer_reader.registered._reference_snapshot(directory/"reference"),
        input_tensor_identity={k:_signature(reference["tensors"]["input/"+k]) for k in ("audio","audio_mask","labels")},
        source_files=inventory,cohort_binding=policy["cohort_binding"],real_cohort_evidence=member,
        reference_execution_source_sha256=report["execution_source_sha256"],generation_execution_source_sha256=generation_sources,
        cohort_real_member_verified=member is not None,paid_resource_authorization=False,real_pilot_execution_admitted=False,
        chronology_scope=VERIFY_SCOPE,old_standalone_generation_upgrade_allowed=False)
    if mode=="real_pilot":
        _write(directory/"cpu_before_generation_probe.json",admitted["execution_probe"])
        claim.update(cpu_admission_sha256=expected_cpu_admission_sha256,
            cpu_before_generation_probe_sha256=sha(directory/"cpu_before_generation_probe.json"))
    _write(directory/"case_claim.json",claim)
    binding=Power8ExecutionBinding(directory,claim,sources,dict(manifest=manifest,splits=splits) if member is not None else {})
    binding._event("case_claim_sealed",reference_manifest_sha256=claim["reference_files_sha256"]["manifest.json"])
    return binding


def _check_role_inventory(directory):
    manifest=_read(directory/"role_plan_manifest.json")
    files=manifest.get("files")
    if manifest.get("schema_version")!=1 or not isinstance(files,dict) or not 1<=len(files)<=10000:
        raise ValueError("Complete finite pre-controls role seal required")
    for name,item in files.items():
        p=Path(name)
        if p.is_absolute() or ".." in p.parts or "\\" in name or (directory/p).is_symlink():
            raise ValueError("Safe pre-controls source inventory required")
        path=directory/p
        if path.stat().st_size!=item["bytes"] or sha(path)!=item["sha256"]:
            raise ValueError("A source sealed before controls changed")


def _case_preflight(directory,claim):
    if (claim.get("work_package")!=WORK_PACKAGE or claim.get("schema_version")!=1
            or claim.get("partition") not in {"train","val"} or claim.get("fold")!=0
            or claim.get("mode") not in {"synthetic_engineering","real_pilot"}):
        raise ValueError("Bound case reader refuses unsupported/test scope before tensors")
    if (claim.get("paid_resource_authorization") is not False or claim.get("real_pilot_execution_admitted") is not False
            or claim.get("old_standalone_generation_upgrade_allowed") is not False or claim.get("chronology_scope")!=VERIFY_SCOPE
            or claim.get("case_id")!=f"fold0:{claim['partition']}:{claim['sample_id']}:{claim['target_class']}"):
        raise ValueError("A bound case cannot promote payment, real execution or historical chronology")
    if claim["mode"]=="real_pilot":
        _cpu_probe(directory,claim,"cpu_before_generation_probe.json","before_generation",claim.get("cpu_before_generation_probe_sha256"))
    outer_reader._metadata_scope(directory/"reference")
    for n in (32,64,128):outer_reader.preflight_iemocap_power8(directory/f"attribution_{n}")
    policy=planner._policy(directory/"policy.json")
    paths=[directory/f"attribution_{n}" for n in (32,64,128)]
    planner._preflight(directory/"reference",directory/"quality",paths,policy)
    return policy


def _verify_role(directory,claim,real_metadata=None):
    policy=_case_preflight(directory,claim)
    claim_sha=sha(directory/"case_claim.json")
    if claim["policy_sha256"]!=planner.POLICY_SHA256 or claim["cohort_binding"]!=policy["cohort_binding"]:
        raise ValueError("Pre-generation policy/cohort source identities differ")
    if claim["generation_execution_source_sha256"]!=_generation_sources(claim["source_files"]):
        raise ValueError("Actual generation source map is not connected to the pre-generation snapshots")
    for item in claim["source_files"].values():
        p=Path(item["snapshot"])
        if p.is_absolute() or ".." in p.parts or sha(directory/p)!=item["sha256"]:
            raise ValueError("Pre-generation source snapshot differs")
    reference=reference_reader.verify_iemocap_audio(directory/"reference")
    report=reference["adapter_report"];context=reference["trace"]["context"]
    truth=int(reference["tensors"]["input/labels"][0])
    if (outer_reader.registered._reference_snapshot(directory/"reference")!=claim["reference_files_sha256"]
            or report["parent_binding"]!=claim["parent_binding"] or context["partition"]!=claim["partition"]
            or context["sample_ids"]!=[claim["sample_id"]] or truth!=claim["target_index"]
            or policy["classes"][truth]!=claim["target_class"]
            or {k:_signature(reference["tensors"]["input/"+k]) for k in ("audio","audio_mask","labels")}!=claim["input_tensor_identity"]):
        raise ValueError("Case claim reference/parent/input/truth source differs")
    if (report["execution_source_sha256"]!=claim["reference_execution_source_sha256"]
            or any(report["execution_source_sha256"][k]!=claim["source_files"][name]["sha256"]
                for k,name in dict(adapter="reference_adapter",models="models",datasets="datasets",trace_recorder="trace_recorder").items())):
        raise ValueError("Actual reference execution source differs from its pre-generation source claim")
    _execution_plan(_read(directory/claim["source_files"]["execution_plan"]["snapshot"]),claim["mode"],claim["sample_id"],claim["target_class"],truth,
                    int(reference["tensors"]["input/audio_mask"].sum()),claim["source_files"]["model"]["sha256"])
    if claim["mode"]=="real_pilot":
        real_metadata={} if real_metadata is None else real_metadata
        cohort_directory=Path(__file__).resolve().parents[2]/policy["cohort_binding"]["frozen_metadata_directory"]
        evidence=_real_cohort(policy,reference,cohort_directory,real_metadata.get("manifest"),real_metadata.get("splits"))
        if evidence!=claim["real_cohort_evidence"] or claim["cohort_real_member_verified"] is not True:
            raise ValueError("Real V2 cohort proof differs")
    elif claim["real_cohort_evidence"] is not None or claim["cohort_real_member_verified"] is not False or report["synthetic"] is not True:
        raise ValueError("Engineering mode cannot promote real cohort/parent status")
    events=_events(directory,claim_sha)
    expected=["case_claim_sealed"]+[f"attribution_{n}_{phase}" for n in (32,64,128) for phase in ("before","after")]+["role_plan_sealed"]
    if [e["kind"] for e in events[:8]]!=expected or len(events) not in (8,10):raise ValueError("Three new generations must precede the role-plan seal")
    for index,n in enumerate((32,64,128)):
        source=directory/f"attribution_{n}";proof_path=directory/f"attribution_{n}_observations.json";proof=_read(proof_path)
        before,after=events[1+2*index:3+2*index]
        if claim["mode"]=="real_pilot":
            _cpu_probe(directory,claim,f"cpu_attribution_{n}_probe.json","attribution",before.get("cpu_execution_probe_sha256"))
        if (before["planned_forward_count"]!=2*(n+1) or before["output_directory"]!=source.name
                or after["output_manifest_sha256"]!=sha(source/"manifest.json") or after["observations_sha256"]!=sha(proof_path)
                or after["observed_forward_count"]!=proof["observed_forward_count"] or proof["observed_forward_count"]!=2*(n+1)
                or proof["model_ready"]["case_claim_sha256"]!=claim_sha
                or proof["model_ready"]["instrumentation_source_sha256"]!=claim["source_files"]["binding"]["sha256"]
                or proof["model_ready"]["model"]["model_implementation_sha256"]!=claim["source_files"]["model"]["sha256"]
                or any(r["case_claim_sha256"]!=claim_sha or any(r["input_tensor_identity"][k]!=claim["input_tensor_identity"][k]
                       for k in ("audio_mask","labels")) for r in proof["observations"])):
            raise ValueError("Observed generation events are not connected to their pre-generation source claim")
        outer=outer_reader.verify_iemocap_power8(source,reference_directory=directory/"reference")
        if (outer["adapter_report"]["execution_source_sha256"]!=claim["generation_execution_source_sha256"]
                or outer["adapter_report"]["execution_source_sha256"]["wrapper"]!=claim["source_files"]["outer_adapter"]["sha256"]
                or outer["adapter_report"]["execution_source_sha256"]["power8"]!=claim["source_files"]["raw"]["sha256"]):
            raise ValueError("Old standalone/wrapper output cannot be upgraded")
        _compare_observations(proof,source)
    role=_read(directory/"role_plan.json");role_claim=_read(directory/"role_claim.json")
    derived=planner.derive_registered_power8_ranked_window_plan(directory/"reference",quality_directory=directory/"quality",
        attribution_directories=[directory/f"attribution_{n}" for n in (32,64,128)],policy_path=directory/"policy.json")
    if _read(directory/"quality/execution_claim.json")["source_sha256"]!=claim["source_files"]["quality"]["sha256"]:
        raise ValueError("Actual quality assessor source differs from the pre-generation claim")
    # Historical readback authenticates the saved producer source, not today's
    # filename hash embedded by a newly called planner.
    derived["planner_source_sha256"]=claim["source_files"]["planner"]["sha256"]
    if (role!=derived or role["status"]!="derived_registered_numerically_qualified"
            or role_claim["case_claim_sha256"]!=claim_sha or role_claim["role_plan_sha256"]!=sha(directory/"role_plan.json")
            or role_claim["source_identity"]!=role["source_identity"] or role_claim["source_identity_sha256"]!=role["source_identity_sha256"]
            or role_claim["generation_events_sha256"]!=[sha(directory/"events"/f"{i:02d}.json") for i in range(1,8)]
            or role_claim["scope"]!=claim["mode"] or role_claim["generation_before_observed_calls_verified"] is not True
            or role_claim["paid_resource_authorization"] is not False or role_claim["real_pilot_execution_admitted"] is not False
            or role_claim["role_plan_precedes_controls_required"] is not True
            or events[7]["role_plan_sha256"]!=sha(directory/"role_plan.json") or events[7]["role_claim_sha256"]!=sha(directory/"role_claim.json")):
        raise ValueError("The source-bound twenty-identity role plan differs from the sealed generation")
    _check_role_inventory(directory)
    return role


def _expected_report(directory,claim):
    control=_read(_controls_directory(directory,claim)/"report.json")
    real=claim["mode"]=="real_pilot"
    report=dict(schema_version=1,work_package=WORK_PACKAGE,
        status="observed_real_parent_case_complete" if real else "observed_synthetic_engineering_case_complete",
        case_id=claim["case_id"],mode=claim["mode"],case_claim_sha256=sha(directory/"case_claim.json"),
        role_plan_sha256=sha(directory/"role_plan.json"),role_claim_sha256=sha(directory/"role_claim.json"),
        role_manifest_sha256=sha(directory/"role_plan_manifest.json"),controls_manifest_sha256=sha(directory/"controls/manifest.json"),
        events_last_sha256=sha(directory/"events/10.json"),generation_case_claim_before_observed_attribution_calls=True,
        role_plan_sealed_before_observed_controls_calls=True,observed_generation_forward_count=454,observed_control_forward_count=5,
        observed_controls_executed=True,synthetic_engineering_execution_complete=not real,reference_capture_not_observed_here=True,
        cohort_real_member_verified=real,paid_resource_authorization=False,real_pilot_execution_admitted=False,
        historical_unseen_evidence_proven=False,independent_timestamp_attestation=False,explanation_faithfulness_verified=False,
        verification_scope=VERIFY_SCOPE,control_effects=control["effects"])
    if real:report.update(real_parent_case_execution_complete=True,cpu_admission_sha256=claim["cpu_admission_sha256"],
        historical_cpu_execution_probes_consistent=True)
    return report


def verify_power8_execution_binding(directory,*,reference_directory=None,manifest=None,splits=None):
    """Strict readback of the complete same-process proof; no model/media reload."""
    directory=Path(directory).resolve()
    if (directory/"failure.json").exists():raise ValueError("Failed source-generation binding cannot be promoted")
    claim=_read(directory/"case_claim.json")
    _case_preflight(directory,claim)
    control_claim=_control_context(directory,claim)
    _control_sources(claim,control_claim)
    if reference_directory is not None:outer_reader._metadata_scope(reference_directory)
    initial=planner._snapshot(directory)
    role=_verify_role(directory,claim,dict(manifest=manifest,splits=splits))
    events=_events(directory,sha(directory/"case_claim.json"))
    if len(events)!=10 or [e["kind"] for e in events[8:]]!=["controls_before","controls_after"]:
        raise ValueError("Complete controls must follow the sealed generation and role plan")
    before,after=events[8:];proof=_read(directory/"controls_observations.json")
    if claim["mode"]=="real_pilot":
        _cpu_probe(directory,claim,"cpu_controls_probe.json","controls",before.get("cpu_execution_probe_sha256"))
    if (before["role_plan_sha256"]!=sha(directory/"role_plan.json") or before["role_manifest_sha256"]!=sha(directory/"role_plan_manifest.json")
            or before["planned_forward_count"]!=5 or after["observed_forward_count"]!=5 or proof["observed_forward_count"]!=5
            or after["output_manifest_sha256"]!=sha(directory/"controls/manifest.json")
            or after["observations_sha256"]!=sha(directory/"controls_observations.json") or proof["after_condition_callback_count"]!=5
            or any(r["role_plan_sha256"]!=sha(directory/"role_plan.json") or r["case_claim_sha256"]!=sha(directory/"case_claim.json") for r in proof["observations"])):
        raise ValueError("Actual controls are not bound to the previously sealed role plan")
    controls=_verified_controls(directory,claim)
    raw_directory=_controls_directory(directory,claim)
    _compare_observations(proof,raw_directory,controls=True)
    first=_read(directory/"attribution_32/attribution/execution_claim.json")
    reference=reference_reader.verify_iemocap_audio(directory/"reference")
    if (proof["model_ready"]["model"]!={k:first[k] for k in MODEL_KEYS}
            or any(control_claim[k]!=first[k] for k in ("original_backbone_frozen","original_training_flags","parameter_requires_grad"))
            or _signature(controls["tensors"]["reference_logits"])!=_signature(reference["tensors"]["output/logits"])
            or proof["model_ready"]["case_claim_sha256"]!=sha(directory/"case_claim.json")
            or proof["model_ready"]["instrumentation_source_sha256"]!=claim["source_files"]["binding"]["sha256"]
            or control_claim["source_sha256"]!=claim["source_files"]["controls"]["sha256"]
            or _read(raw_directory/"derived_plan.json")!=role or controls["report"]["effects"] is None
            or controls["report"]["status"]!="complete"):
        raise ValueError("Control state/source/outcomes differ from the generated source-bound case")
    for key in ("audio","audio_mask","labels"):
        if _signature(controls["tensors"]["inputs.npz"][key])!=claim["input_tensor_identity"][key]:
            raise ValueError("Original control input differs from the pre-generation reference bytes")
    if reference_directory is not None and outer_reader.registered._reference_snapshot(reference_directory)!=claim["reference_files_sha256"]:
        raise ValueError("Explicit external reference differs from this generated case")
    expected=_expected_report(directory,claim)
    if _read(directory/"binding_report.json")!=expected:raise ValueError("Saved ordered-execution report differs")
    if planner._snapshot(directory)!=initial:raise ValueError("Bound case evidence changed during readback")
    return dict(binding_report=expected,controls_result=controls,directory=str(directory),manifest_sha256=sha(directory/"manifest.json"),verification_scope=VERIFY_SCOPE)
