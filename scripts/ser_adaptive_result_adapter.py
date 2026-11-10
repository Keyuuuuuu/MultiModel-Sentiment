"""Offline validation-result adapter for frozen completed fit artifacts.

No model loading, test evaluation, dispatch, power, money, or cloud API.
Evidence verification covers the listed small validation/source artifacts;
checkpoint bytes and cloud backup require their independent verification.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import struct
import zlib
import sys
from datetime import datetime

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from avemotion.splits import validate_splits

SHA = re.compile(r"[a-f0-9]{64}")
CLASSES = {"iemocap": ["ang", "hap", "neu", "sad"],
           "crema": ["ang", "dis", "fea", "hap", "neu", "sad"]}
REQUIRED = ("run_status.json", "config.json", "metadata.json", "fit_summary.json",
            "epochs.jsonl", "run.log", "report.txt", "epochs.csv",
            "learning_curves.png", "learning_rate_curve.png",
            "protocol/manifest.jsonl", "protocol/splits.json",
            "best_validation/metrics.json", "best_validation/predictions.csv",
            "best_validation/per_class.csv", "best_validation/report.txt",
            "best_validation/confusion_matrix.csv", "best_validation/confusion_matrix.png")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def member(name):
    if (not isinstance(name, str) or not name or "\\" in name or ":" in name
            or "\0" in name or name.startswith("/")
            or any(x in ("", ".", "..") for x in name.split("/"))):
        raise ValueError("Safe exact artifact-relative path required")
    return PurePosixPath(name)


def regular(root, name):
    rel = member(name);root = Path(root)
    p = root.joinpath(*rel.parts)
    if any(q.is_symlink() for q in (p, *p.parents)) or not p.is_file():
        raise ValueError("Regular non-symlink artifact required: " + name)
    if not p.resolve().is_relative_to(root.resolve()):
        raise ValueError("Artifact escaped frozen fit root")
    return p


def stable_bytes(root, name, limit=64*1024**2):
    p = regular(root, name);before = p.stat()
    if not 0 <= before.st_size <= limit:
        raise ValueError("Artifact exceeds bounded small-evidence scope")
    data = p.read_bytes();after = p.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or len(data) != before.st_size:
        raise ValueError("Artifact changed while reading")
    return data


def positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError("Positive integer required: " + name)
    return value


def finite(value, name, upper=None):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (upper is not None and value > upper):
        raise ValueError("Finite metric in correct units required: " + name)
    return float(value)


def validate_job(job):
    if (type(job.get("schema_version")) is not int or job.get("schema_version") != 1 or job.get("partition") != "val"
            or job.get("test_enabled") is not False or job.get("fit_only") is not True
            or job.get("training_entry") != "avemotion.train.run_training"
            or job.get("dataset") not in CLASSES or job.get("classes") != CLASSES[job["dataset"]]
            or type(job.get("fold")) is not int or job["fold"] not in range(5)
            or type(job.get("seed")) is not int or job["seed"] < 0):
        raise ValueError("Exact dataset-specific validation-only fit job required")
    for key in ("run_id", "experiment_id", "config_experiment_name", "protocol"):
        if not isinstance(job.get(key), str) or not job[key]:
            raise ValueError("Nonempty sealed identity required: " + key)
    for key in ("manifest_sha256", "split_sha256", "config_sha256", "source_sha256"):
        if SHA.fullmatch(job.get(key, "")) is None:
            raise ValueError("Fixed identity SHA required: " + key)
    sources = job.get("source_files", {})
    if (not isinstance(sources, dict) or not sources
            or not {"source/avemotion/train.py", "source/avemotion/metrics.py",
                    "source/avemotion/models.py", "source/avemotion/reporting.py",
                    "source/avemotion/manifest.py", "source/avemotion/splits.py"} <= set(sources)):
        raise ValueError("Complete sealed training source snapshot required")
    for path, wanted in sources.items():
        member(path)
        if (not re.fullmatch(r"source/avemotion/[A-Za-z0-9_]+\.py", path)
                or SHA.fullmatch(wanted) is None):
            raise ValueError("Whitelisted package source file/SHA required")
    if digest(canonical(sources)) != job["source_sha256"]:
        raise ValueError("Source-bundle identity differs")
    return job


def freeze_fit(root, job):
    """Prepare a fixed small-evidence manifest; caller writes it once with x mode."""
    validate_job(job);rows={}
    for name in (*REQUIRED, *sorted(job["source_files"])):
        data=stable_bytes(root,name)
        rows[name]=dict(bytes=len(data),sha256=digest(data))
    state=json.loads(stable_bytes(root,"run_status.json"))
    if state.get("stage") != "run_training" or state.get("status") != "completed":
        raise ValueError("Completed fit status required before freezing")
    if rows["run_status.json"]["sha256"] != digest(stable_bytes(root,"run_status.json")):
        raise ValueError("Fit state changed during snapshot")
    return dict(schema_version=1,run_id=job["run_id"],job_sha256=digest(canonical(job)),
                files=rows,contains_raw_media=False,contains_credentials=False,
                checkpoint_bytes_included=False,cloud_backup_verified=False)


class Evidence:
    def __init__(self, root, snapshot, job):
        if (snapshot.get("schema_version") != 1 or snapshot.get("run_id") != job["run_id"]
                or snapshot.get("job_sha256") != digest(canonical(job))
                or snapshot.get("contains_raw_media") is not False
                or snapshot.get("contains_credentials") is not False):
            raise ValueError("Fixed snapshot belongs to another job/scope")
        self.root=Path(root);self.rows=snapshot["files"];self.reads={}
        expected=set(REQUIRED)|set(job["source_files"])
        if set(self.rows) != expected:
            raise ValueError("Exact small validation artifact whitelist required")

    def data(self, name):
        data=stable_bytes(self.root,name);row=self.rows[name]
        if type(row.get("bytes")) is not int or row["bytes"] != len(data) or row.get("sha256") != digest(data):
            raise ValueError("Frozen artifact bytes/SHA differ: " + name)
        self.reads[name]=digest(data)
        return data

    def json(self,name):
        return json.loads(self.data(name))


def metrics_from_predictions(rows, classes, val_ids, by_id):
    expected=["sample_id","label","prediction",*["p_"+c for c in classes]]
    reader=csv.DictReader(io.StringIO(rows.decode("utf-8")))
    if reader.fieldnames != expected:
        raise ValueError("Exact class-ordered validation prediction columns required")
    seen=set();cm=[[0]*len(classes) for _ in classes]
    for row in reader:
        sid=row["sample_id"]
        if sid not in val_ids or sid in seen:
            raise ValueError("Validation cohort coverage/identity differs")
        seen.add(sid)
        try:y=int(row["label"]);pred=int(row["prediction"]);probs=[float(row["p_"+c]) for c in classes]
        except (TypeError,ValueError):raise ValueError("Invalid prediction record") from None
        if (y != by_id[sid]["label"] or y not in range(len(classes)) or pred not in range(len(classes))
                or any(not math.isfinite(p) or not 0<=p<=1 for p in probs)
                or abs(sum(probs)-1)>1e-5 or pred != max(range(len(probs)),key=probs.__getitem__)):
            raise ValueError("Prediction labels/probabilities/argmax differ")
        cm[y][pred]+=1
    if seen != val_ids:
        raise ValueError("Every fixed validation sample needs one prediction")
    support=[sum(r) for r in cm]
    if min(support)<1:raise ValueError("All classes required for comparable UAR")
    recall=[cm[k][k]/support[k] for k in range(len(classes))]
    precision=[cm[k][k]/sum(row[k] for row in cm) if sum(row[k] for row in cm) else 0. for k in range(len(classes))]
    f1=[2*p*r/(p+r) if p+r else 0. for p,r in zip(precision,recall)]
    return dict(n=len(seen),wa=sum(cm[k][k] for k in range(len(classes)))/len(seen),
                uar=sum(recall)/len(classes),macro_f1=sum(f1)/len(classes),
                precision=precision,recall=recall,f1=f1,support=support,confusion_matrix=cm)


def equal_metrics(reported, actual):
    for key in ("n","support","confusion_matrix"):
        if reported.get(key) != actual[key]:raise ValueError("Actual validation counts/confusion differ")
    for key in ("wa","uar","macro_f1"):
        if abs(finite(reported.get(key),key,1)-actual[key])>1e-8:
            raise ValueError("Validation metric differs from predictions: "+key)
    for key in ("precision","recall","f1"):
        values=reported.get(key,[])
        if len(values)!=len(actual[key]) or any(abs(finite(v,key,1)-a)>1e-8 for v,a in zip(values,actual[key])):
            raise ValueError("Classwise validation metric differs")


def png_valid(data):
    """Check real bounded PNG chunk structure and CRC, not just a filename."""
    if data[:8]!=b"\x89PNG\r\n\x1a\n":return False
    at=8;first=True;ended=False;image_data=False
    while at<len(data):
        if at+12>len(data):return False
        size=struct.unpack(">I",data[at:at+4])[0];kind=data[at+4:at+8];end=at+12+size
        if end>len(data):return False
        payload=data[at+8:at+8+size];crc=struct.unpack(">I",data[at+8+size:end])[0]
        if zlib.crc32(kind+payload)&0xffffffff!=crc:return False
        if first:
            if kind!=b"IHDR" or size!=13 or min(struct.unpack(">II",payload[:8]))<1:return False
            first=False
        if kind==b"IDAT":image_data=True
        if kind==b"IEND":
            if size!=0:return False
            ended=True;at=end;break
        at=end
    return ended and image_data and at==len(data)


def adapt_fit(root, job, snapshot):
    validate_job(job);e=Evidence(root,snapshot,job)
    # Read only the explicit whitelist, never enumerate/open test outputs/media.
    for name in e.rows:e.data(name)
    status=e.json("run_status.json");config=e.json("config.json");meta=e.json("metadata.json")
    summary=e.json("fit_summary.json");saved=e.json("best_validation/metrics.json")
    if (status.get("status")!="completed" or status.get("stage")!="run_training"
            or summary.get("test_evaluated") is not False):
        raise ValueError("Completed validation-only fit required")
    if (digest(e.data("config.json"))!=job["config_sha256"] or meta.get("config")!=config
            or config.get("dataset")!=job["dataset"] or config.get("seed")!=job["seed"]
            or config.get("experiment_name")!=job["config_experiment_name"]):
        raise ValueError("Exact resolved config/dataset/seed/experiment required")
    if type(meta.get("fold")) is not int:raise ValueError("Integer actual fold required")
    for key in ("manifest_sha256","split_sha256","fold","classes","protocol"):
        if meta.get(key)!=job[key]:raise ValueError("Metadata identity mismatch: "+key)
    if (digest(e.data("protocol/manifest.jsonl"))!=job["manifest_sha256"]
            or digest(e.data("protocol/splits.json"))!=job["split_sha256"]):
        raise ValueError("Actual protocol bytes differ")
    for name,wanted in job["source_files"].items():
        if digest(e.data(name))!=wanted:raise ValueError("Source snapshot changed")
    env=meta.get("environment",{}).get("source_sha256",{})
    if env != {PurePosixPath(k).name:v for k,v in job["source_files"].items()}:
        raise ValueError("Actual runtime source hashes differ from sealed snapshot")
    records=[json.loads(s) for s in e.data("protocol/manifest.jsonl").decode().splitlines() if s]
    by_id={r["sample_id"]:r for r in records}
    if len(by_id)!=len(records) or any(r.get("dataset")!=job["dataset"] for r in records):
        raise ValueError("Unique dataset-specific manifest required")
    splits=e.json("protocol/splits.json")
    validate_splits(records,splits) # Metadata only; never reads any train/test media.
    if splits.get("manifest_sha256")!=job["manifest_sha256"] or splits.get("classes")!=job["classes"] or splits.get("protocol")!=job["protocol"]:
        raise ValueError("Split/protocol identity mismatch")
    selected=[x for x in splits["folds"] if x["fold"]==job["fold"]]
    if len(selected)!=1:raise ValueError("One fixed fold required")
    parts=selected[0];groups=[]
    for name in ("train","val","test"):
        ids=parts[name]
        if not ids or len(set(ids))!=len(ids) or not set(ids)<=set(by_id):raise ValueError("Invalid partition IDs")
        groups.append(set(ids))
    if any(groups[i]&groups[j] for i,j in ((0,1),(0,2),(1,2))) or set.union(*groups)!=set(by_id):
        raise ValueError("Train/val/test sample leakage or incomplete split")
    val_ids=groups[1];n_train=len(groups[0])
    if meta.get("train_samples")!=n_train or meta.get("val_samples")!=len(val_ids):
        raise ValueError("Actual train/validation counts differ")
    for key in ("started_at_utc","finished_at_utc"):
        stamp=datetime.fromisoformat(status.get(key,""))
        if stamp.tzinfo is None:raise ValueError("Aware actual run timestamps required")
    if datetime.fromisoformat(status["finished_at_utc"])<datetime.fromisoformat(status["started_at_utc"]):
        raise ValueError("Run finished before it started")
    actual=metrics_from_predictions(e.data("best_validation/predictions.csv"),job["classes"],val_ids,by_id)
    equal_metrics(saved["metrics"],actual)
    report=list(csv.DictReader(io.StringIO(e.data("best_validation/per_class.csv").decode())))
    if len(report)!=len(job["classes"]):raise ValueError("Complete classwise report required")
    for k,row in enumerate(report):
        if row.get("class")!=job["classes"][k] or int(row["support"])!=actual["support"][k]:
            raise ValueError("Classwise report vocabulary/support differs")
        for score in ("precision","recall","f1"):
            if abs(finite(float(row[score]),score,1)-actual[score][k])>1e-8:raise ValueError("Classwise report differs")
    matrix=list(csv.reader(io.StringIO(e.data("best_validation/confusion_matrix.csv").decode())))
    if matrix[0]!=["true/predicted",*job["classes"]] or len(matrix)!=len(job["classes"])+1:
        raise ValueError("Confusion CSV vocabulary differs")
    for k,row in enumerate(matrix[1:]):
        if row[0]!=job["classes"][k] or [int(x) for x in row[1:]]!=actual["confusion_matrix"][k]:
            raise ValueError("Confusion CSV differs")
    epochs=[json.loads(s) for s in e.data("epochs.jsonl").decode().splitlines() if s]
    positive_int(summary.get("epochs_completed"),"epochs_completed")
    best_epoch=positive_int(summary.get("best_epoch"),"best_epoch")
    training=config["training"];selection=training.get("selection_metric")
    positive_int(training.get("patience"),"patience")
    positive_int(saved.get("epoch"),"saved validation epoch")
    if type(saved.get("fold")) is not int:raise ValueError("Integer saved fold required")
    if selection not in ("uar","macro_f1") or summary.get("selection_metric")!=selection:
        raise ValueError("Predeclared validation selection metric required")
    if not 1<=len(epochs)<=positive_int(training["epochs"],"planned epochs") or len(epochs)!=summary["epochs_completed"]:
        raise ValueError("Complete contiguous epoch history required")
    best=-1.;selected_epoch=0;stale=0;seconds=0.
    for k,row in enumerate(epochs,1):
        if type(row.get("epoch")) is not int or row.get("epoch")!=k:raise ValueError("Epoch history has gaps or duplicates")
        for part,n in (("train",n_train),("val",len(val_ids))):
            if row[part].get("n")!=n:raise ValueError("Epoch cohort count changed")
            for score in ("uar","wa","macro_f1"):finite(row[part][score],score,1)
            finite(row[part]["loss"],"loss")
        seconds+=finite(row["seconds"],"epoch wall seconds")
        if not row.get("lr") or any(finite(v,"learning rate")<0 for v in row["lr"]):raise ValueError("Learning-rate history required")
        improved=row["val"][selection]>best
        if row.get("selected") is not improved:raise ValueError("Best-epoch history inconsistent")
        if improved:best=row["val"][selection];selected_epoch=k;stale=0
        else:stale+=1
        if k<len(epochs) and stale>=training["patience"]:raise ValueError("Fit continued past registered early stop")
    if (selected_epoch!=best_epoch or saved.get("epoch")!=best_epoch or saved.get("fold")!=job["fold"]
            or saved.get("classes")!=job["classes"] or abs(finite(summary["best_validation_value"],"selected score",1)-best)>1e-8
            or (len(epochs)<training["epochs"] and stale<training["patience"])):
        raise ValueError("Selected epoch/early stopping mismatch")
    for score in ("uar","wa","macro_f1"):
        if abs(epochs[best_epoch-1]["val"][score]-actual[score])>1e-8:
            raise ValueError("Best validation predictions do not match selected epoch")
    if not seconds>0:raise ValueError("Actual positive epoch timing required")
    if SHA.fullmatch(summary.get("checkpoint_sha256","")) is None:raise ValueError("Retained checkpoint SHA required")
    for name in REQUIRED:
        data=e.data(name)
        if name.endswith(".png") and not png_valid(data):raise ValueError("Real PNG required: "+name)
        if name.endswith((".txt",".log")) and not data.strip():raise ValueError("Nonempty log/report required")
    # Reopen frozen status after every evidence read to reject an active rewrite.
    if status!=e.json("run_status.json"):raise ValueError("Run status changed")
    result={k:job[k] for k in ("dataset","protocol","experiment_id","manifest_sha256","split_sha256","fold","seed","classes","config_sha256","source_sha256","run_id")}
    synthetic=config.get("evidence_kind")=="synthetic_offline_smoke_only"
    result.update(partition="val",status="completed",evidence_verified=not synthetic,
        validation_artifacts_verified=True,evidence_kind=config.get("evidence_kind","real_dataset_expected_by_sealed_job"),
        scientific_promotion_allowed=not synthetic,plots_visually_reviewed=False,
        evidence_scope="validation_metrics_protocol_and_source_snapshot_only",metrics=actual,
        train_metric_mode="online_augmented",original_train_metric_mode=meta.get("training_metric_mode","unknown"),
        timing=dict(epoch_train_val_wall_seconds=seconds,mean_epoch_wall_seconds=seconds/len(epochs),
            effective_train_samples_per_epoch_wall_second=n_train*len(epochs)/seconds,
            excludes_model_initialization_and_cache_preparation=True,gpu_utilization_measured=False),
        best_epoch=best_epoch,epochs_completed=len(epochs),checkpoint_sha256=summary["checkpoint_sha256"],
        checkpoint_bytes_verified_by_adapter=False,parent_gate_passed=False,cloud_backup_verified=False,
        snapshot_sha256=digest(canonical(snapshot)),artifact_sha256=e.reads,dispatch_allowed=False,test_used_for_decision=False)
    return result


def write_new(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write("\n")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("freeze","adapt"))
    p.add_argument("--fit",required=True);p.add_argument("--job",required=True)
    p.add_argument("--snapshot");p.add_argument("--snapshot-sha256");p.add_argument("--output",required=True)
    args=p.parse_args();job_bytes=Path(args.job).read_bytes();job=json.loads(job_bytes)
    if args.action=="freeze":result=freeze_fit(args.fit,job)
    else:
        if not args.snapshot or not args.snapshot_sha256:p.error("adapt requires fixed snapshot and its actual byte SHA")
        snap=Path(args.snapshot).read_bytes()
        if digest(snap)!=args.snapshot_sha256:raise ValueError("Snapshot receipt SHA differs")
        result=adapt_fit(args.fit,job,json.loads(snap));result.update(job_input_file_sha256=digest(job_bytes),snapshot_file_sha256=digest(snap))
        # Connect existing validation-only decision logic; neither module dispatches.
        from ser_adaptive_batch_planner import review_result
        result["next_round_decision"]=review_result(result)
    write_new(args.output,result)
    print(json.dumps(dict(output=args.output,dispatch_allowed=False,partition="val",checkpoint_bytes_verified=False)))


if __name__=="__main__":main()