"""Run the fixed CREMA-D validation job in resumable local CPU batches."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

HERE = Path(__file__).resolve().parent
TAIPEI = timezone(timedelta(hours=8))


def ids():
    return [json.loads(line)["sample_id"] for line in (HERE/"manifest.jsonl").read_text(encoding="utf-8-sig").splitlines() if line]


def snapshot(expected, phase, error=None):
    cases = HERE / "cases"
    parent = HERE / "aggregate" / "full_validation_aggregation.json"
    audited = json.loads(parent.read_text(encoding="utf-8")) if parent.is_file() else {}
    status = {
        "expected": len(expected), "phase": phase,
        "timestamp_local": datetime.now(TAIPEI).strftime("%Y-%m-%d %H:%M:%S UTC+8"),
        "verified_media": sum((HERE/"source"/(sample+".json")).is_file() for sample in expected),
        "prepared": sum((cases/sample/"input_receipt.json").is_file() for sample in expected),
        "completed": audited.get("accepted_n", 0),
        "fusion_files": sum((cases/sample/"fusion.json").is_file() for sample in expected),
        "rejected": audited.get("nonaccepted_by_status", {}).get("rejected_readback", 0),
        "preparation_issues": sum((cases/sample/"input_issue.json").is_file() and not
                                  (cases/sample/"input_receipt.json").is_file() for sample in expected),
    }
    if error:
        status["error"] = str(error)
    path = HERE / "progress.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    tmp.replace(path)
    print(json.dumps(status, ensure_ascii=False),flush=True)
    return status


def call(script, args, env):
    command = [sys.executable, "-B", str(HERE/script), *args]
    subprocess.run(command, env=env, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def run(repo, batch_size, dependencies=None):
    expected = ids()
    if len(expected) != 1460 or len(set(expected)) != 1460:
        raise ValueError("Expected exactly 1460 frozen validation IDs")
    env = os.environ.copy()
    runtime = str(dependencies.resolve() if dependencies else HERE.parent/"dependencies-local")
    env["PYTHONPATH"] = os.pathsep.join(x for x in (runtime, env.get("PYTHONPATH","")) if x)
    env["PYTHONIOENCODING"] = "utf-8"
    call("aggregate_full_validation.py",[],env)
    while True:
        status = snapshot(expected,"running")
        if status["rejected"]:
            snapshot(expected,"readback_failed","At least one fusion output failed acceptance. See aggregate JSON.")
            return 2
        if status["completed"] == len(expected):
            snapshot(expected,"complete")
            return 0
        if status["prepared"] == status["fusion_files"]:
            if status["prepared"] + status["preparation_issues"] == len(expected):
                snapshot(expected,"blocked_input","Some cases have source or reconstruction issues. See per-case receipts.")
                return 2
            snapshot(expected,"preparation_running")
            sleep(20)
            continue
        try:
            call("run_full_validation.py", ["batch","--repo",str(repo),"--limit",str(batch_size)],env)
            call("aggregate_full_validation.py",[],env)
        except (OSError, subprocess.CalledProcessError) as error:
            snapshot(expected,"stage_error",error)
            return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--snapshot", action="store_true")
    parser.add_argument("--dependencies", type=Path)
    args = parser.parse_args()
    if args.snapshot:
        snapshot(ids(),"recorded")
    else:
        import msvcrt
        with (HERE/"queue_run.lock").open("a+b") as lock:
            lock.seek(0, 2)
            if not lock.tell():
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:
                raise SystemExit("The fixed validation queue already has a local worker.")
            raise SystemExit(run(args.repo.resolve(),args.batch_size,args.dependencies))
