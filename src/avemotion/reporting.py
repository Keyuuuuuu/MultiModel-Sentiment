"""Durable text, tabular and figure artifacts for training and evaluation runs."""
from __future__ import annotations

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from functools import wraps
import csv
import inspect
import json
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np


class _Tee:
    """Mirror Python output while preserving the original stream API."""
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


@contextmanager
def logged_output(path):
    """Nested stages mirror to their own log and the parent exactly once."""
    path = Path(path).resolve()
    stream = sys.stdout
    while isinstance(stream, _Tee):
        if Path(stream.log.name).resolve() == path:
            yield
            return
        stream = stream.stream
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(_Tee(sys.stdout, log)), redirect_stderr(_Tee(sys.stderr, log)):
            try:
                yield
            except BaseException:
                traceback.print_exc()
                raise


def record_run(function):
    """Reserve a fresh output directory and retain failures as well as successes."""
    signature = inspect.signature(function)

    @wraps(function)
    def wrapped(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        out = Path(bound.arguments["output_dir"])
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"Run directory must be new/empty: {out}")
        out.mkdir(parents=True, exist_ok=True)
        status = {"stage": function.__name__, "started_at_utc": datetime.now(timezone.utc).isoformat(),
                  "command": sys.argv, "working_directory": str(Path.cwd()), "status": "running"}
        status_path = out / "run_status.json"
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        with logged_output(out / "run.log"):
            print(json.dumps(status), flush=True)
            try:
                result = function(*args, **kwargs)
                print(json.dumps({"event": "completed", "result": result}, ensure_ascii=False), flush=True)
                status["status"] = "completed"
                return result
            except BaseException as error:
                status.update(status="failed", error=f"{type(error).__name__}: {error}")
                raise
            finally:
                status["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
                status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    return wrapped


def snapshot_inputs(out, manifest, splits):
    """Copy small reproducibility inputs; never copy dataset media or weights."""
    out = Path(out)
    protocol = out / "protocol"
    protocol.mkdir()
    shutil.copyfile(manifest, protocol / "manifest.jsonl")
    shutil.copyfile(splits, protocol / "splits.json")
    package = Path(__file__).resolve().parent
    source = out / "source" / "avemotion"
    source.mkdir(parents=True)
    for path in sorted(package.glob("*.py")):
        shutil.copyfile(path, source / path.name)
    project = package.parents[1]
    # Explicit source whitelist for the C010 fine-tuning queue; no private ops,
    # credentials, data caches or generated deployment bundles are included.
    for relative in ("scripts/run_c010_audio_fold.py", "scripts/prepare_crema_c010_av.py"):
        path = project / relative
        if path.is_file():
            target = out / "source" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    for relative in ("pyproject.toml", "scripts/run_web_experiment.py", "scripts/run_v004.py", "scripts/run_crema_queue.py", "scripts/run_fusion_reference.py", "scripts/run_crema_audio_fold.py", "scripts/run_fixed_fusion.py", "scripts/prepare_crema_audio_av.py", "scripts/prepare_crema_stream.py",
                     "scripts/publish_crema_reviewed_cohort.py", "scripts/verify_crema_media_alignment.py",
                     "scripts/fetch_crema.py", "scripts/fetch_backbones.py", "scripts/setup_gpu_environment.py"):
        path = project / relative
        if path.is_file():
            target = out / "source" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    # Small protocol evidence only; review galleries contain source media and
    # must not enter the training/cloud snapshot.
    manifest_path = Path(manifest)
    if manifest_path.name == "crema_prepared_v2.jsonl":
        for relative in ("crema_prepared_v2.jsonl.audit.json", "crema_quality_exclusions_v2.json",
                         "crema_media_review_v2/alignment_report.json", "crema_media_review_v2/review_receipt.json"):
            path = manifest_path.parent / relative
            if path.is_file():
                shutil.copyfile(path, protocol / path.name)


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def write_predictions(path, rows, classes):
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["sample_id", "label", "prediction", *[f"p_{c}" for c in classes]])
        for row in rows:
            writer.writerow([row["sample_id"], row["label"], row["prediction"], *row["probabilities"]])


def write_classification_report(out, metrics, classes, title):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lines = [title, "Metric values are fractions; confusion rows=true, columns=predicted.",
             json.dumps({key: metrics[key] for key in ("n", "loss", "wa", "uar", "macro_f1") if key in metrics}),
             "class\tprecision\trecall\tf1\tsupport"]
    with (out / "per_class.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "precision", "recall", "f1", "support"])
        for index, name in enumerate(classes):
            row = [name, *[metrics[key][index] for key in ("precision", "recall", "f1", "support")]]
            writer.writerow(row)
            lines.append("\t".join(str(value) for value in row))
    cm = np.asarray(metrics["confusion_matrix"])
    lines.extend(["confusion_matrix:", json.dumps(cm.tolist())])
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (out / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true/predicted", *classes])
        writer.writerows([name, *row] for name, row in zip(classes, cm.tolist()))
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(max(11, len(classes) * 1.8), 5), layout="constrained")
    normalized = np.divide(cm, cm.sum(1, keepdims=True), out=np.zeros_like(cm, dtype=float),
                           where=cm.sum(1, keepdims=True) != 0)
    for ax, values, subtitle in zip(axes, (cm, normalized), ("Counts", "Recall by true class")):
        image = ax.imshow(values, cmap="Blues", vmin=0, vmax=None if subtitle == "Counts" else 1)
        ax.set(xticks=range(len(classes)), yticks=range(len(classes)), xticklabels=classes,
               yticklabels=classes, xlabel="Predicted", ylabel="True", title=subtitle)
        ax.tick_params(axis="x", labelrotation=45)
        for (row, column), value in np.ndenumerate(values):
            text = str(int(value)) if subtitle == "Counts" else f"{value:.2f}"
            ax.text(column, row, text, ha="center", va="center",
                    color="white" if value > max(float(values.max()), .01) / 2 else "black")
        fig.colorbar(image, ax=ax, shrink=.75)
    fig.suptitle(title)
    fig.savefig(out / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def write_fit_report(out, history, result):
    out = Path(out)
    keys = ("loss", "wa", "uar", "macro_f1")
    header = ["epoch", *[f"{part}_{key}" for part in ("train", "val") for key in keys],
              "seconds", "selected", "optimizer_steps", "amp_skipped_steps", "learning_rates"]
    rows = [[log["epoch"], *[log[part][key] for part in ("train", "val") for key in keys],
             log["seconds"], log["selected"], log["train"]["optimizer_steps"],
             log["train"]["amp_skipped_steps"], json.dumps(log["lr"])] for log in history]
    with (out / "epochs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    lines = ["Training report (test is not evaluated during fitting)",
             "Training metrics use predictions collected during optimization with dropout/augmentation active.",
             "Training loss includes label smoothing; validation loss is plain cross entropy.",
             "All WA/UAR/macro-F1 values are fractions.", json.dumps(result, indent=2), "\t".join(header)]
    lines.extend("\t".join(str(value) for value in row) for row in rows)
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plt = _pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    epochs = [log["epoch"] for log in history]
    for ax, key in zip(axes.flat, keys):
        for part in ("train", "val"):
            ax.plot(epochs, [log[part][key] for log in history], marker="o", label=part)
        ax.axvline(result["best_epoch"], linestyle="--", color="gray", label="selected epoch")
        ax.set(xlabel="Epoch", ylabel=key, title=key.upper() if key != "loss" else "Loss (train: smoothed CE)")
        if key != "loss":
            ax.set_ylim(0, 1)
        ax.set_xticks(epochs if len(epochs) < 15 else epochs[::max(1, len(epochs) // 10)])
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle("Train metrics during optimization / held-out validation")
    fig.savefig(out / "learning_curves.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    for group in range(len(history[0]["lr"])):
        ax.plot(epochs, [row["lr"][group] for row in history], label=f"optimizer group {group}")
    ax.set(xlabel="Epoch", ylabel="Learning rate", title="Learning rates at epoch end")
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(out / "learning_rate_curve.png", dpi=160)
    plt.close(fig)
