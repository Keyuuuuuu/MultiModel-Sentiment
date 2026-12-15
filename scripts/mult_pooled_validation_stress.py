"""Paired validation replay of the frozen pooled MulT, current B2 and fixed PoE heads."""
from __future__ import annotations

import csv
from functools import cache
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avemotion.b2_sota_baselines import build_b2_oof_model, evaluate_b2_split
from b2_five_fold_validation_stress import CORPORA, CPU, OUT as PARENT, cib, file_hash, score
from b2_validation_ood_intervention import matching_order
from run_mult_pooled import ARCH, save_json

RESULT = ROOT / "results/MULT_STRESS_001"
MULT = ROOT / "results/MULT_POOLED_001/within"
SEEDS = (2026, 2027, 2028)
CONDITIONS = ("waveform_clean", "audio_snr_0db", "cached_clean", "same_speaker_different_label")
BRANCH_KEYS = ("logits_a", "backbone_a", "logits_v", "backbone_v")
digest = cache(file_hash)


def read_json(path):
    return json.loads(path.read_bytes())


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_rows(path, fields, rows):
    temp = path.with_suffix(".partial")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def cpu_tensor_file(path):
    return torch.load(path, map_location=CPU, weights_only=True)


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def wave_split(corpus, fold, val, classes, condition, sources):
    split = {k: val[k] for k in BRANCH_KEYS}
    ref = PARENT / "ood_intervention" / corpus / f"fold{fold}" / f"{condition}.json"
    contract = read_json(ref)
    require((contract["head_revision"], contract["fold"], contract["classes"]) ==
            ("current", fold, classes), ref)
    for name, expected in contract["inputs"].items():
        path = ROOT / name
        require(digest(path) == expected, f"Input digest mismatch: {path}")
        sources[name] = expected
    if corpus == "CREMA-D":
        wave = ROOT / "results/CREMA-D/robustness/b2_validation_0db_20261128" / f"fold{fold}"
        key = "clean" if condition == "waveform_clean" else "snr_0db"
        path = wave / f"audio_{key}.pt"
        audio = cpu_tensor_file(path)
        manifest = wave / "waveforms.csv"
        require(set(r["sample_id"] for r in read_rows(manifest)) == set(val["sample_ids"]), manifest)
        require(read_json(wave / "summary.json")["waveform_manifest_sha256"] == digest(manifest), manifest)
        require(path.relative_to(ROOT).as_posix() in sources, path)
        ai = matching_order(audio, val, path)
        require(torch.equal(torch.as_tensor(audio["labels"])[ai], val["labels"]), path)
        split.update(logits_a=audio["logits_a"][ai], backbone_a=audio["backbone_a"][ai])
    else:
        wave = PARENT / "IEMOCAP_original_A001_waveform" / f"fold{fold}"
        manifest = wave / "inputs.json"
        info = read_json(manifest)
        rows = {r["sample_id"]: r for r in info["rows"]}
        require(len(rows) == len(info["rows"]) == len(val["sample_ids"]) and
                info["classes"] == classes and info["fold"] == fold and
                all(rows[uid]["speaker"] == sp and rows[uid]["label"] == lab
                    for uid, sp, lab in zip(val["sample_ids"], val["speakers"], val["labels"].tolist(), strict=True)), manifest)
        for mode, branch, key in (("a", "audio", "clean" if condition == "waveform_clean" else "noise"),
                                  ("v", "visual", "clean")):
            path = wave / f"{branch}.pt"
            require(path.relative_to(ROOT).as_posix() in sources, path)
            data = cpu_tensor_file(path)
            require(data["fold"] == fold and data["inputs_sha256"] == digest(manifest), path)
            order = matching_order(data, val, path)
            split["logits_" + mode] = data[key]["logits"][order]
            split["backbone_" + mode] = data[key]["backbone"][order]
    sources[manifest.relative_to(ROOT).as_posix()] = digest(manifest)
    require(digest(ref.with_suffix(".csv")) == contract["rows_sha256"], ref)
    return split, ref.with_suffix(".csv")


def aligned_inputs(corpus, fold, val, classes, condition, sources):
    mismatch = condition == "same_speaker_different_label"
    if condition in ("waveform_clean", "audio_snr_0db"):
        split, reference = wave_split(corpus, fold, val, classes, condition, sources)
    else:
        split = {k: val[k] for k in BRANCH_KEYS}
        if mismatch:
            reference = PARENT / "within_speaker" / corpus / f"fold{fold}/different_label.csv"
        else:
            reference = PARENT / corpus / f"fold{fold}/clean.csv"
    reference_rows = read_rows(reference)
    ids, speakers, labels = val["sample_ids"], val["speakers"], val["labels"].tolist()
    require([r["target_id"] for r in reference_rows] == ids and len(set(ids)) == len(labels), reference)
    index = {uid: i for i, uid in enumerate(ids)}
    donors = []
    for i, entry in enumerate(reference_rows):
        j = index[entry["donor_id"]]
        require((entry["target_speaker"], int(entry["target_label"]), int(entry["donor_label"])) ==
                (speakers[i], labels[i], labels[j]), f"Reference identity: {reference} row {i}")
        require(entry.get("donor_speaker", speakers[j]) == speakers[j], reference)
        if mismatch:
            require(speakers[i] == speakers[j] and i != j and labels[i] != labels[j], reference)
        else:
            require(i == j, reference)
        donors.append(j)
    if mismatch:
        for k in ("logits_v", "backbone_v"):
            split[k] = split[k][donors]
    split["labels"] = val["labels"]
    sources[reference.relative_to(ROOT).as_posix()] = digest(reference)
    return split, donors, reference_rows


def load_mult(directory, fold, seed, cache_path, classes, sources):
    path = directory / "best.pt"
    config, fit = (read_json(directory / name) for name in ("config.json", "fit_summary.json"))
    require(config["architecture"] == ARCH and config["fold"] == fold and config["seed"] == seed
            and config["classes"] == classes and config["source"]["train_val_sha256"] == digest(cache_path)
            and fit["best_sha256"] == digest(path), directory)
    saved = cpu_tensor_file(path)
    require(saved["architecture"] == ARCH and saved["classes"] == classes and
            saved["best_epoch"] == fit["best_epoch"], path)
    model = build_b2_oof_model(ARCH, saved["audio_dim"], saved["visual_dim"], len(classes))
    model.load_state_dict(saved["state_dict"], strict=True)
    require(model.pooled_only, path)
    sources[path.relative_to(ROOT).as_posix()] = digest(path)
    return model.eval(), fit["best_val_uar"]


def score_mult(model, split, classes):
    counts = {k: 0 for k in ("proj_a", "proj_v", "seq_proj_a", "seq_proj_v")}

    def count_rows(key):
        def hook(_module, inputs, _output):
            counts[key] += inputs[0].shape[0]
        return hook

    hooks = [getattr(model, name).register_forward_hook(count_rows(name)) for name in counts]
    try:
        out = evaluate_b2_split(model, split, len(classes), CPU, embed_source="backbone_embed",
                                return_probabilities=True)
    finally:
        for hook in hooks:
            hook.remove()
    n = len(split["labels"])
    require(counts == dict(proj_a=n, proj_v=n, seq_proj_a=0, seq_proj_v=0), counts)
    probabilities = np.asarray(out["probabilities"])
    require(np.isfinite(probabilities).all() and np.allclose(probabilities.sum(1), 1, atol=2e-6, rtol=0)
            and np.array_equal(probabilities.argmax(1), out["predictions"])
            and np.array_equal(out["labels"], split["labels"]), "MulT probabilities or labels")
    return probabilities, out["uar"], counts


def write_predictions(path, val, donors, preds):
    grouped = [(name, p.argmax(1), p.tolist()) for name, p in preds.items()]
    fields = ["target_id", "target_speaker", "target_label", "donor_id", "donor_speaker", "donor_label"]
    for name, _, probabilities in grouped:
        fields.extend([name + "_pred", *(f"{name}_p{c}" for c in range(len(probabilities[0])))])
    ids, sp, labels = val["sample_ids"], val["speakers"], val["labels"].tolist()
    temp = path.with_suffix(".partial")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for i, j in enumerate(donors):
            row = [ids[i], sp[i], labels[i], ids[j], sp[j], labels[j]]
            for _, decisions, probabilities in grouped:
                row.extend([decisions[i], *probabilities[i]])
            writer.writerow(row)
    temp.replace(path)


def score_fold(corpus, fold):
    base = ROOT / "results" / corpus / "multimodal" / CORPORA[corpus][0] / f"fold{fold}"
    cache_path = base / "oof_stage1_cache.pt"
    parent_ckpt = base / "fit/best.pt"
    data = torch.load(cache_path, map_location=CPU, weights_only=True, mmap=True)
    val, classes = data["val"], data["classes"]
    require(data["fold"] == fold, cache_path)
    require(cpu_tensor_file(parent_ckpt)["seed"] == 2030, parent_ckpt)
    b2 = cib._load_b1_fusion_adapter(parent_ckpt, CPU)
    sources = {p.relative_to(ROOT).as_posix(): digest(p) for p in (cache_path, parent_ckpt)}
    models = {seed: load_mult(MULT / data["dataset"] / f"fold{fold}/seed{seed}", fold, seed,
                              cache_path, classes, sources) for seed in SEEDS}
    destination = RESULT / corpus / f"fold{fold}"
    destination.mkdir(parents=True, exist_ok=True)
    rows, provenance = [], {}
    for cond in CONDITIONS:
        split, donors, reference = aligned_inputs(corpus, fold, val, classes, cond, sources)
        metrics, probs = score(b2, val["labels"].numpy(), *(split[k] for k in BRANCH_KEYS))
        errors = {}
        for name, p in probs.items():
            archival = np.array([[float(r[f"{name}_p{c}"]) for c in range(len(classes))] for r in reference])
            error = float(np.max(np.abs(archival - p)))
            require(error <= 1e-6 and np.array_equal(archival.argmax(1), p.argmax(1)),
                    f"{corpus} fold {fold} {cond} {name} differs from archive: {error}")
            errors[name] = error
        r = dict(corpus=corpus, fold=fold, condition=cond, n=len(donors),
                 n_speakers=len(set(val["speakers"])), b2_uar=metrics["b2"]["uar"],
                 fixed_poe_uar=metrics["fixed_poe"]["uar"])
        routes = {}
        for seed, (model, best_uar) in models.items():
            key = f"mult_{seed}"
            probs[key], r[key + "_uar"], routes[str(seed)] = score_mult(model, split, classes)
            if cond == "cached_clean":
                require(abs(r[key + "_uar"] - best_uar) < 1e-9, f"Clean checkpoint mismatch: {r}")
        r["mult_uar"] = mean(r[f"mult_{s}_uar"] for s in SEEDS)
        r["b2_minus_mult_pp"] = 100 * (r["b2_uar"] - r["mult_uar"])
        r["b2_minus_fixed_pp"] = 100 * (r["b2_uar"] - r["fixed_poe_uar"])
        r["mult_minus_fixed_pp"] = 100 * (r["mult_uar"] - r["fixed_poe_uar"])
        out = destination / (cond + ".csv")
        write_predictions(out, val, donors, probs)
        provenance[cond] = dict(rows_sha256=file_hash(out), max_reference_probability_errors=errors,
                                projection_rows=routes)
        rows.append(r)
        print(corpus, fold, cond, f"B2 minus MulT {r['b2_minus_mult_pp']:+.3f} pp", flush=True)
    save_json(destination / "provenance.json", dict(classes=classes, input_sha256=sources, conditions=provenance))
    return rows


def main():
    torch.set_num_threads(2)
    rows = []
    for corpus in CORPORA:
        for fold in range(5):
            rows.extend(score_fold(corpus, fold))
    save_rows(RESULT / "fold_metrics.csv", list(rows[0]), rows)
    summary = []
    metrics = [k for k in rows[0] if k.endswith(("_uar", "_pp"))]
    for corpus in CORPORA:
        for cond in CONDITIONS:
            subset = [r for r in rows if r["corpus"] == corpus and r["condition"] == cond]
            require([r["fold"] for r in subset] == list(range(5)), subset)
            summary.append(dict(corpus=corpus, condition=cond, n=sum(r["n"] for r in subset),
                                folds_b2_above_mult=sum(r["b2_minus_mult_pp"] > 0 for r in subset),
                                **{k: mean(r[k] for r in subset) for k in metrics}))
    save_rows(RESULT / "mean_metrics.csv", list(summary[0]), summary)
    save_json(RESULT / "run.json", dict(experiment="MULT-STRESS-001", mult_seeds=SEEDS, b2_seed=2030,
                                        torch=torch.__version__, numpy=np.__version__, threads=torch.get_num_threads(),
                                        protocol_sha256=file_hash(RESULT / "protocol.md"), code_sha256=file_hash(Path(__file__)),
                                        fold_metrics_sha256=file_hash(RESULT / "fold_metrics.csv"),
                                        mean_metrics_sha256=file_hash(RESULT / "mean_metrics.csv")))


if __name__ == "__main__":
    main()
