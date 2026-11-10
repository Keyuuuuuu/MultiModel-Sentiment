"""Native-FP64 power-eight window candidates; no intervention execution.

The direct interface is unverified. The registered interface binds three new
outer execution records and an independently recalculated quality bundle.
Neither interface certifies cohort membership or two-stage pilot chronology.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import torch

from . import reparameterized_ig_quality as quality_reader
from .capture_iemocap_audio import verify_iemocap_audio
from .trace_recorder import IEMOCAP_AUDIO_ONLY_CONTRACT, _contract_context, canonical, sha

POLICY_SHA256 = "f1639bae6b0a95339009efdfa77a1fdbb06ae98dbc888b5a86ea314c5285e304"
WORK_PACKAGE = "IEMOCAP-POWER8-RANKED-WINDOW-PLAN-001"
OUTER_WORK_PACKAGE = "IEMOCAP-POWER8-ATTRIBUTION-001"
STEPS = [32, 64, 128]
MAX_EVIDENCE_BYTES = 512 * 1024 * 1024


def _read(path):
    return json.loads(Path(path).read_text("utf-8"))


def _hex(value):
    return isinstance(value,str) and re.fullmatch("[0-9a-f]{64}",value) is not None


def _policy(path):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=POLICY_SHA256:
        raise ValueError("Only the separately frozen linked power8 FP64 pilot v2 policy is supported")
    return json.loads(raw)


def _identity(source_identity,policy):
    if (not isinstance(source_identity,dict) or set(source_identity)!=set(policy["windows"]["source_identity_sha256_keys"])
            or not all(_hex(v) for v in source_identity.values())):
        raise ValueError("All20 explicit power8 source SHA256 identities, including three registered outers, are required")
    return dict(source_identity)


def _base(policy,source_identity,sample_id,target_class):
    if not isinstance(sample_id,str) or re.fullmatch("[A-Za-z0-9_.-]+",sample_id) is None or target_class not in policy["classes"]:
        raise ValueError("One explicit safe sample and fixed A000 four-class target required")
    return dict(schema_version=1,work_package=WORK_PACKAGE,policy_id=policy["policy_id"],policy_sha256=POLICY_SHA256,
        planner_source_sha256=sha(__file__),dataset=policy["dataset"],protocol_id=policy["protocol_id"],classes=policy["classes"],
        input_modalities=["audio"],eligible_as_paired_AV_parent=False,sample_id=sample_id,fixed_target_class=target_class,
        fixed_target_index=policy["classes"].index(target_class),seed=policy["seed"],source_identity=source_identity,
        source_identity_sha256=hashlib.sha256(canonical(source_identity)).hexdigest(),method="reparameterized_integrated_gradients",
        parameterization="alpha_equals_t_power",power=8,quadrature="trapezoid_in_t",attribution_component_dtype="float64",
        selection_policy=policy["windows"]["selection_policy"],attribution_driven=True,manual_controls_compatible=False,
        execution_performed=False,eligible_for_execution=False,execution_admitted=False,execution_ready=False,
        registered_ranked_executor_required=True,maximum_future_forwards_per_case=policy["intervention"]["maximum_forwards_per_case"],
        primary_endpoint=policy["statistics"]["primary_endpoint"],secondary_endpoint=policy["statistics"]["secondary_endpoint"],
        future_drop_definition=policy["statistics"]["drop_definition"],intervention_effects=None,
        explanation_faithfulness_verified=False,human_emotion_causality_verified=False,
        numerical_ranking_eligibility_verified=False,cohort_membership_verified=False,
        policy_preceded_attribution_execution_verified=False,two_stage_generation_execution_chronology_verified=False,
        historical_development_exposure_preserved=True,origin="direct_unverified",source_reference_real_trained_parent=False,
        parent_identity_promoted_by_planner=False,parent_evidence_verification_scope="unverified_direct_input",
        old_uniform_FP32_planner_compatible=False,old_manual_executor_compatible=False,
        selected_windows=None,complete_block_scores=None,random_candidates=None)


def _numpy(value):
    return value.detach().cpu().numpy() if isinstance(value,torch.Tensor) else value


def _arrays(attribution,audio_mask):
    if isinstance(attribution,torch.Tensor) and attribution.dtype!=torch.float64:
        raise ValueError("Original native FP64 attribution is required; no FP32 conversion")
    if isinstance(audio_mask,torch.Tensor) and audio_mask.dtype!=torch.bool:
        raise ValueError("Original boolean sample mask required")
    attribution,audio_mask=_numpy(attribution),_numpy(audio_mask)
    if (not isinstance(attribution,np.ndarray) or attribution.dtype!=np.float64
            or not isinstance(audio_mask,np.ndarray) or audio_mask.dtype!=np.bool_
            or attribution.ndim!=2 or attribution.shape[0]!=1 or attribution.shape!=audio_mask.shape
            or not np.isfinite(attribution).all()):
        raise ValueError("One finite original signed FP64 array and aligned boolean mask required")
    valid=int(audio_mask.sum())
    if not np.array_equal(audio_mask[0],np.arange(audio_mask.shape[1])<valid):
        raise ValueError("Valid samples must be a contiguous prefix with right padding")
    if np.count_nonzero(attribution[~audio_mask]):
        raise ValueError("Padding attribution must remain exactly zero")
    return np.array(attribution,copy=True,order="C"),np.array(audio_mask,copy=True,order="C"),valid


def _random_digest(policy,source_identity,sample_id,target_class,block_index):
    material=dict(domain=policy["windows"]["random_domain"],seed=policy["seed"],source_identity=source_identity,
        sample_id=sample_id,target_class=target_class,target_index=policy["classes"].index(target_class),block_index=block_index)
    return hashlib.sha256(canonical(material)).hexdigest()


def derive_power8_ranked_window_plan(attribution,audio_mask,*,sample_id,target_class,source_identity,policy_path):
    """Pure FP64 parser; SHA descriptors cannot promote direct provenance."""
    policy=_policy(policy_path)
    source_identity=_identity(source_identity,policy)
    result=_base(policy,source_identity,sample_id,target_class)
    values,mask,valid=_arrays(attribution,audio_mask)
    if hashlib.sha256(mask.tobytes()).hexdigest()!=source_identity["input_mask_sha256"]:
        raise ValueError("Provided mask SHA differs from its actual original bytes")
    size,rate=policy["windows"]["block_size_samples"],policy["windows"]["sample_rate"]
    full=valid//size
    result.update(attribution_tensor_sha256=hashlib.sha256(values.tobytes()).hexdigest(),attribution_tensor_shape=list(values.shape),
        sample_rate=rate,block_size_samples=size,grid_origin_sample=0,grid_stride_samples=size,valid_input_samples=valid,
        complete_block_count=full,excluded_tail_samples=valid%size,excluded_padding_samples=values.shape[1]-valid,
        authoritative_coordinates="half_open_integer_sample_indices")
    if full<policy["windows"]["minimum_complete_blocks"]:
        result["status"]="excluded_insufficient_complete_blocks"
    else:
        blocks=[dict(block_index=i,start_sample=i*size,end_sample_exclusive=(i+1)*size,valid_sample_count=size,
            start_s=i*size/rate,end_s=(i+1)*size/rate,signed_score=float(np.sum(values[0,i*size:(i+1)*size],dtype=np.float64))) for i in range(full)]
        if any(not math.isfinite(b["signed_score"]) for b in blocks):
            raise ValueError("Finite FP64 complete-block scores required")
        result["complete_block_scores"]=blocks
        positive=[b for b in blocks if b["signed_score"]>0]
        if not positive:
            result["status"]="excluded_no_positive_support"
        else:
            target=min(positive,key=lambda b:(-b["signed_score"],b["block_index"]))
            remaining=[b for b in blocks if b["block_index"]!=target["block_index"]]
            low=min(remaining,key=lambda b:(b["signed_score"],b["block_index"]))
            candidates=[dict(block_index=b["block_index"],selection_sha256=_random_digest(policy,source_identity,sample_id,target_class,b["block_index"]))
                        for b in remaining if b["block_index"]!=low["block_index"]]
            chosen=min(candidates,key=lambda b:(b["selection_sha256"],b["block_index"]))
            random=dict(blocks[chosen["block_index"]],selection_sha256=chosen["selection_sha256"])
            result.update(status="derived_direct_unverified",selection_order=["target","low","random"],
                selected_windows=dict(target=target,low=low,random=random),random_candidates=candidates,
                random_selection_kind="deterministic_sha256_not_independent_sampling_or_significance_evidence")
    if sha(policy_path)!=POLICY_SHA256:
        raise ValueError("Frozen power8 policy changed during plan derivation")
    canonical(result)
    return result


def _snapshot(directory,check=lambda:None):
    """Complete file inventories for outer-list, quality-dict and raw-map seals."""
    directory=Path(directory)
    if directory.is_symlink() or (directory/"failure.json").exists():
        raise ValueError("Failed or linked registered evidence refused")
    manifest=_read(directory/"manifest.json")
    if "files_sha256" in manifest:
        records={k:dict(sha256=v) for k,v in manifest["files_sha256"].items()}
    elif isinstance(manifest.get("files"),list):
        items=manifest["files"]
        if len({x["path"] for x in items})!=len(items):
            raise ValueError("Duplicate source manifest paths")
        records={x["path"]:dict(sha256=x["sha256"],bytes=x["bytes"]) for x in items}
    else:
        records=manifest.get("files")
    if not isinstance(records,dict) or not 1<=len(records)<=10000:
        raise ValueError("Finite complete registered source inventory required")
    actual={p.relative_to(directory).as_posix():p for p in directory.rglob("*") if p.is_file()}
    if (set(records)!=set(actual)-{"manifest.json"} or any(p.is_symlink() for p in directory.rglob("*"))
            or sum(p.stat().st_size for p in actual.values())>MAX_EVIDENCE_BYTES):
        raise ValueError("Registered exact file inventory or byte budget differs")
    result={"manifest.json":sha(directory/"manifest.json")}
    for name,item in records.items():
        check()
        relative=Path(name)
        if (relative.is_absolute() or ".." in relative.parts or "\\" in name or name=="manifest.json"
                or not _hex(item.get("sha256"))):
            raise ValueError("Safe content-addressed source paths required")
        path=directory/relative
        if (sha(path)!=item["sha256"] or ("bytes" in item and path.stat().st_size!=item["bytes"])):
            raise ValueError("Registered source bytes changed")
        result[name]=item["sha256"]
    return result


def _verify_outer(directory,reference_directory):
    from .iemocap_power8 import verify_iemocap_power8
    return verify_iemocap_power8(directory,reference_directory=reference_directory)


def _preflight_outer(directory):
    from .iemocap_power8 import preflight_iemocap_power8
    return preflight_iemocap_power8(directory)


def _preflight(reference_directory,quality_directory,outers,policy):
    outer_reports=[_read(path/"report.json") for path in outers]
    # A legacy raw record is not a test record: reject its API kind first.
    if any(r.get("work_package")!=OUTER_WORK_PACKAGE for r in outer_reports):
        raise ValueError("Three new registered power8 outer bundles are required; standalone raw refused")
    context=_read(reference_directory/"trace/trace.json")["context"]
    if context.get("partition") not in {"train","val"}:
        raise ValueError("Power8 planner refuses test before tensor reads")
    _contract_context(context,IEMOCAP_AUDIO_ONLY_CONTRACT)
    if context.get("fold")!=policy["fold"] or context["partition"] not in policy["cohort"]["partitions"]:
        raise ValueError("Frozen power8 pilot requires fold0 train/val")
    for name in ("execution_claim.json","report.json"):
        record=_read(reference_directory/name)
        if record.get("partition") not in {"train","val"}:
            raise ValueError("Reference planner refuses test before tensor reads")
        if (record.get("partition")!=context["partition"] or record.get("fold")!=context["fold"]
                or record.get("sample_id")!=context["sample_ids"][0]
                or record.get("protocol_id")!=policy["protocol_id"] or record.get("input_modalities")!=["audio"]
                or record.get("eligible_as_paired_AV_parent") is not False):
            raise ValueError("Reference JSON-only scope differs before tensor reads")
        if name=="report.json" and (record.get("schema_version")!=2 or record.get("classes")!=policy["classes"]):
            raise ValueError("Reference JSON-only class scope differs before tensor reads")
    qplan=_read(quality_directory/"plan.json")
    quality_reader._plan(qplan)
    if qplan["sample_id"]!=context["sample_ids"][0] or qplan["partition"]!=context["partition"]:
        raise ValueError("Quality plan/reference JSON-only sample scope differs")
    for name in ("execution_claim.json","report.json"):
        record=_read(quality_directory/name)
        if record.get("partition") not in {"train","val"}:
            raise ValueError("Quality planner refuses test before tensor reads")
        if any(record.get(k)!=v for k,v in quality_reader._metadata(qplan).items()):
            raise ValueError("Quality JSON-only scope/classes differ before tensor reads")
    for n in STEPS:
        quality_reader._preflight(quality_directory/"source_evidence"/f"steps_{n}",qplan)
    for n,path,report in zip(STEPS,outers,outer_reports):
        if report.get("partition") not in {"train","val"}:
            raise ValueError("Power8 outer planner refuses test before tensor reads")
        if (report.get("work_package")!=OUTER_WORK_PACKAGE or report.get("steps")!=n
                or report.get("schema_version")!=2 or report.get("class_contract")!=IEMOCAP_AUDIO_ONLY_CONTRACT
                or report.get("classes")!=policy["classes"] or report.get("raw_directory")!="attribution"
                or report.get("partition")!=context["partition"] or report.get("fold")!=context["fold"]
                or report.get("sample_id")!=context["sample_ids"][0]):
            raise ValueError("Three new registered power8 outer bundles in32/64/128 order are required; standalone raw refused")
        _preflight_outer(path)
        quality_reader._preflight(path/"attribution",qplan)
    return context,qplan


def _registered_identity(reference,snapshots,outers,quality_directory):
    report=reference["adapter_report"];parent=report["parent_binding"];source=report["identities"]
    inputs=reference["tensors"]
    trace=report["trace_files_sha256"]
    result=dict(reference_manifest_sha256=snapshots[0][1]["manifest.json"],reference_trace_sha256=trace["trace.json"],
        reference_receipt_sha256=trace["receipt.json"],reference_tensors_sha256=trace["tensors.npz"],
        **{k:parent[k] for k in ("checkpoint_sha256","config_sha256","validation_job_sha256","operation_terminal_sha256","validation_result_sha256")},
        **{k:source[k] for k in ("manifest_sha256","split_sha256","prepared_sha256","source_audio_sha256")},
        input_audio_sha256=hashlib.sha256(_numpy(inputs["input/audio"]).tobytes()).hexdigest(),
        input_mask_sha256=hashlib.sha256(_numpy(inputs["input/audio_mask"]).tobytes()).hexdigest(),
        quality_manifest_sha256=next(s for p,s in snapshots if p==quality_directory)["manifest.json"],
        attribution_128_manifest_sha256=outers[-1]["adapter_report"]["raw_manifest_sha256"])
    for n,path in zip(STEPS,[p for p,_ in snapshots[2:]]):
        result[f"registered_attribution_{n}_manifest_sha256"]=next(s for p,s in snapshots if p==path)["manifest.json"]
    return result


def derive_registered_power8_ranked_window_plan(reference_directory,*,quality_directory,attribution_directories,policy_path,max_seconds=120):
    """Verify new outer bindings and the independent grid, then derive only.

    Cohort membership, the policy-before-generation claim and the derived-plan
    before-intervention stage remain unverified here and block execution.
    """
    policy=_policy(policy_path)
    if (not isinstance(attribution_directories,(list,tuple)) or len(attribution_directories)!=3
            or type(max_seconds) not in (int,float) or not math.isfinite(max_seconds) or not 0<max_seconds<=120):
        raise ValueError("Three explicit new registered outer directories and finite read budget required")
    reference_directory,quality_directory=Path(reference_directory).resolve(),Path(quality_directory).resolve()
    paths=[Path(p).resolve() for p in attribution_directories]
    watched_paths=[reference_directory,quality_directory,*paths]
    if len({str(p).casefold() for p in watched_paths})!=5:
        raise ValueError("Distinct reference, quality and three outer directories required")
    started=time.monotonic()
    def check():
        if time.monotonic()-started>=max_seconds:
            raise TimeoutError("Cooperative power8 planner read budget exceeded")
    context,qplan=_preflight(reference_directory,quality_directory,paths,policy)
    watched=[(p,_snapshot(p,check)) for p in watched_paths]
    reference=verify_iemocap_audio(reference_directory)
    outers=[_verify_outer(p,reference_directory) for p in paths]
    raw_paths=[]
    registration=[]
    for n,p,outer in zip(STEPS,paths,outers):
        check()
        raw=p/"attribution"
        if Path(outer["raw_directory"]).resolve()!=raw or outer["adapter_report"]["steps"]!=n:
            raise ValueError("Registered raw directory/interval identity differs")
        claim=_read(raw/"execution_claim.json")
        anchor=claim["context"].get("registered_power8_claim_sha256")
        if not _hex(anchor) or sha(p/"registration_claim.json")!=anchor:
            raise ValueError("New pre-call registered power8 anchor is required; standalone evidence cannot upgrade")
        registration.append(anchor);raw_paths.append(raw)
        for key in ("audio","audio_mask","labels"):
            first,second=_numpy(outer["tensors"]["inputs.npz"][key]),_numpy(reference["tensors"]["input/"+key])
            if first.dtype!=second.dtype or first.shape!=second.shape or first.tobytes()!=second.tobytes():
                raise ValueError("Registered power8 input/label bytes differ from the exact reference")
    if len(set(registration))!=1:
        raise ValueError("All three new outer records require the same source-bound registration claim")
    assessed=quality_reader.verify_reparameterized_ig_quality(quality_directory,source_directories=dict(zip(STEPS,raw_paths)))
    q=assessed["report"]
    target=int(_numpy(reference["tensors"]["input/labels"])[0])
    if (qplan["sample_id"]!=context["sample_ids"][0] or qplan["partition"]!=context["partition"]
            or qplan["target_class"]!=policy["classes"][target] or q["fixed_target_index"]!=target):
        raise ValueError("Registered quality must use the same reference and ground-truth target")
    for outer,raw in zip(outers,raw_paths):
        report=outer["adapter_report"]
        if (report["fixed_target_class"]!=qplan["target_class"] or report["fixed_target_index"]!=target
                or report["reference_evidence_sha256"]!={name:s for name,s in watched[0][1].items()}
                or report.get("reference_endpoint_exact") is not True):
            raise ValueError("Registered outer reference/truth/endpoint binding differs")
        identity=quality_reader._identity(_read(raw/"execution_claim.json"),outer["report"],qplan,outer["tensors"]["inputs.npz"])
        if q.get("shared_identity") is not None and identity!=q["shared_identity"]:
            raise ValueError("Quality shared function/context/input source differs from registered raw evidence")
    source_identity=_identity(_registered_identity(reference,watched,outers,quality_directory),policy)
    result=_base(policy,source_identity,qplan["sample_id"],qplan["target_class"])
    source=reference["adapter_report"]
    provenance=dict(origin=source["origin"],synthetic=source["synthetic"],source_reference_real_trained_parent=source["actual_real_trained_parent"],
        parent_evidence_verification_scope="sealed_reference_execution_not_current_parent_reload",
        source_verification_scope="three_registered_power8_outers_and_complete_independent_quality_raw_snapshots",
        source_quality_status=q["status"],source_ranking_status=q.get("ranking_status"),registered_outer_bindings_verified=True,
        quality_arrays_independently_recomputed_by_verifier=True,registered_power8_claim_sha256=registration[0],raw_ranking_array_accessed=False)
    result.update(provenance)
    if q["numerically_supported_under_policy"] is not True or q["ranking_eligible"] is not True:
        result["status"]="excluded_quality_gate"
    else:
        derived=derive_power8_ranked_window_plan(outers[-1]["tensors"]["attribution.npz"]["attribution"],
            outers[-1]["tensors"]["inputs.npz"]["audio_mask"],sample_id=qplan["sample_id"],target_class=qplan["target_class"],
            source_identity=source_identity,policy_path=policy_path)
        result.update(derived);result.update(provenance)
        result.update(numerical_ranking_eligibility_verified=True,raw_ranking_array_accessed=True)
        if result["status"]=="derived_direct_unverified":
            result["status"]="derived_registered_numerically_qualified"
    for p,before in watched:
        if _snapshot(p,check)!=before:
            raise ValueError("Complete registered source snapshot changed before plan publication")
    if sha(policy_path)!=POLICY_SHA256:
        raise ValueError("Frozen power8 pilot policy changed before publication")
    check();canonical(result)
    return result
