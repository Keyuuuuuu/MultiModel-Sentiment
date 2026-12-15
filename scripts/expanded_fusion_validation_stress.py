"""Replay selected fusion heads on the six matched validation conditions."""
from __future__ import annotations

from pathlib import Path
from statistics import mean
import shutil
import sys

import numpy as np
import torch

import mult_pooled_validation_stress as replay
from avemotion.b2_sota_baselines import build_b2_oof_model, evaluate_b2_split


ROOT = replay.ROOT
OUT = ROOT / "results/FUSION_STRESS_002"
HEADS = {"static": ("static_cal_poe", 2026), "tmc": ("tmc_oof", 2027), "qmf": ("qmf_oof", 2028)}
CONDITIONS = ("waveform_clean", "audio_snr_0db", "waveform_different_label", "cached_clean",
              "same_speaker_same_label", "same_speaker_different_label")
METHODS = ("fixed_poe", "static", "tmc", "qmf", "b2", "mult")


def posterior_columns(rows, method, classes):
    return np.asarray([[float(r[f"{method}_p{k}"]) for k in range(len(classes))] for r in rows])


def indexed_rows(path, key, ids):
    rows = replay.read_rows(path)
    by_id = {r[key]: r for r in rows}
    replay.require(len(rows) == len(by_id) == len(ids) and set(by_id) == set(ids), path)
    return [by_id[sid] for sid in ids]


def added_condition(corpus, fold, val, classes, condition, sources):
    ids, labels, speakers = val["sample_ids"], val["labels"].tolist(), val["speakers"]
    methods = ("b2", "fixed_poe")
    if condition == "same_speaker_same_label":
        split = {k: val[k] for k in replay.BRANCH_KEYS}
        path = replay.PARENT / "within_speaker" / corpus / f"fold{fold}/same_label.csv"
        rows = indexed_rows(path, "target_id", ids)
        donor_ids = [r["donor_id"] for r in rows]
        replay.require([int(r["target_label"]) for r in rows] == labels, path)
        reference = {k: posterior_columns(rows, k, classes) for k in methods}
    else:
        split, _, _ = replay.aligned_inputs(corpus, fold, val, classes, "waveform_clean", sources)
        if corpus == "CREMA-D":
            path = ROOT / "results/CREMA-D/robustness/b2_validation_0db_20261128" / f"fold{fold}/predictions_visual_conflict.npz"
            with np.load(path, allow_pickle=False) as data:
                indices = {sid: i for i, sid in enumerate(data["sample_ids"].tolist())}
                replay.require(len(indices) == len(data["labels"]) == len(ids) and set(indices) == set(ids), path)
                order = [indices[sid] for sid in ids]
                replay.require(data["labels"][order].tolist() == labels, path)
                donor_ids = data["visual_donor_ids"][order].tolist()
                reference = {k: data[k][order] for k in methods}
        else:
            path = replay.PARENT / "IEMOCAP_original_A001_waveform" / f"fold{fold}/visual_conflict.csv"
            rows = indexed_rows(path, "sample_id", ids)
            replay.require([int(r["label"]) for r in rows] == labels, path)
            donor_ids = [r["visual_donor_id"] for r in rows]
            reference = {k: np.array([[float(r[f"{k}_{c}"]) for c in classes] for r in rows]) for k in methods}
    index = {sid: i for i, sid in enumerate(ids)}
    donors = [index[sid] for sid in donor_ids]
    same = condition == "same_speaker_same_label"
    replay.require(all(i != j and (labels[i] == labels[j]) == same for i, j in enumerate(donors)), path)
    if same:
        replay.require(all(speakers[i] == speakers[j] == r["donor_speaker"] == r["target_speaker"]
                           and labels[j] == int(r["donor_label"]) for i, (j, r) in enumerate(zip(donors, rows))), path)
    for k in ("logits_v", "backbone_v"):
        split[k] = split[k][donors]
    split["labels"] = val["labels"]
    sources[path.relative_to(ROOT).as_posix()] = replay.digest(path)
    return split, donors, reference


def matched_inputs(corpus, fold, val, classes, condition, sources):
    if condition not in replay.CONDITIONS:
        return added_condition(corpus, fold, val, classes, condition, sources)
    split, donors, _ = replay.aligned_inputs(corpus, fold, val, classes, condition, sources)
    path = replay.RESULT / corpus / f"fold{fold}/{condition}.csv"
    rows = indexed_rows(path, "target_id", val["sample_ids"])
    replay.require([r["donor_id"] for r in rows] == [val["sample_ids"][j] for j in donors], path)
    reference = {k: posterior_columns(rows, k, classes) for k in
                 ("b2", "fixed_poe", *(f"mult_{s}" for s in replay.SEEDS))}
    sources[path.relative_to(ROOT).as_posix()] = replay.digest(path)
    return split, donors, reference


def load_head(path, architecture, expected_seed, classes, sources):
    ck = replay.cpu_tensor_file(path)
    replay.require((ck["arch"], ck["seed"], ck["classes"], ck["embed_source"]) ==
                   (architecture, expected_seed, classes, "backbone_embed"), path)
    model = build_b2_oof_model(architecture, ck["audio_dim"], ck["visual_dim"], len(classes), **ck["config"])
    model.load_state_dict(ck["state_dict"], strict=True)
    sources[path.relative_to(ROOT).as_posix()] = replay.digest(path)
    return model.eval(), ck["best_validation_uar"]


def checked_uar(labels, p):
    replay.require(np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=2e-6, rtol=0), "Probabilities")
    confusion = np.zeros((p.shape[1], p.shape[1]), dtype=np.int64)
    np.add.at(confusion, (labels, p.argmax(1)), 1)
    replay.require((confusion.sum(1) > 0).all(), "Class support")
    return (confusion.diagonal() / confusion.sum(1)).mean().item()


def score_fold(corpus, fold):
    base = ROOT / "results" / corpus / "multimodal" / replay.CORPORA[corpus][0] / f"fold{fold}"
    cache, b2_path = base / "oof_stage1_cache.pt", base / "fit/best.pt"
    data = torch.load(cache, map_location="cpu", weights_only=True, mmap=True)
    val, classes = data["val"], data["classes"]
    replay.require(data["fold"] == fold and replay.cpu_tensor_file(b2_path)["seed"] == 2030, base)
    sources = {p.relative_to(ROOT).as_posix(): replay.digest(p) for p in (cache, b2_path)}
    b2 = replay.cib._load_b1_fusion_adapter(b2_path, replay.CPU)
    models = {k: load_head(base / "stage2_baselines_fit" / f"{arch}_best.pt", arch, seed, classes, sources)
              for k, (arch, seed) in HEADS.items()}
    mult = {s: replay.load_mult(replay.MULT / data["dataset"] / f"fold{fold}/seed{s}", fold, s, cache, classes, sources)
            for s in replay.SEEDS}
    dest = OUT / corpus / f"fold{fold}"
    dest.mkdir(parents=True, exist_ok=True)
    provenance, scores = {}, []
    for condition in CONDITIONS:
        split, donors, ref = matched_inputs(corpus, fold, val, classes, condition, sources)
        labels = val["labels"].numpy()
        _, probs = replay.score(b2, labels, *(split[k] for k in replay.BRANCH_KEYS))
        for s, (fit, _) in mult.items():
            probs[f"mult_{s}"] = replay.score_mult(fit, split, classes)[0]
        for k, (fit, _) in models.items():
            result = evaluate_b2_split(fit, split, len(classes), replay.CPU, embed_source="backbone_embed", return_probabilities=True)
            probs[k] = np.asarray(result["probabilities"])
        errors = {}
        for k, archived in ref.items():
            errors[k] = float(np.abs(probs[k] - archived).max())
            replay.require(errors[k] <= 1e-6 and np.array_equal(probs[k].argmax(1), archived.argmax(1)),
                           (corpus, fold, condition, k, errors[k]))
        out = dest / f"{condition}.csv"
        replay.write_predictions(out, val, donors, probs)
        saved = replay.read_rows(out)
        replay.require([r["target_id"] for r in saved] == val["sample_ids"] and
                       [int(r["target_label"]) for r in saved] == labels.tolist() and
                       [r["donor_id"] for r in saved] == [val["sample_ids"][j] for j in donors], out)
        uar = {}
        for k, p in probs.items():
            exported = posterior_columns(saved, k, classes)
            replay.require(np.array_equal(exported, p) and exported.argmax(1).tolist() ==
                           [int(r[k+"_pred"]) for r in saved], out)
            uar[k] = checked_uar(labels, exported)
        if condition == "cached_clean":
            for k, (_, expected) in {**models, **{f"mult_{s}": item for s, item in mult.items()}}.items():
                replay.require(abs(uar[k]-expected) < 1e-8, (corpus, fold, k, uar[k], expected))
        uar["mult"] = mean(uar[f"mult_{s}"] for s in replay.SEEDS)
        scores.append(dict(corpus=corpus, fold=fold, condition=condition, n=len(labels), **uar))
        provenance[condition] = dict(posterior_sha256=replay.digest(out), max_archived_probability_errors=errors)
        print(corpus, fold, condition, {k:round(100*uar[k],3) for k in METHODS}, flush=True)
    replay.save_json(dest / "provenance.json", dict(classes=classes, inputs=sources, conditions=provenance))
    return scores


def main():
    torch.set_num_threads(2)
    all_scores = [r for corpus in replay.CORPORA for fold in range(5) for r in score_fold(corpus, fold)]
    replay.save_rows(OUT/"fold_metrics.csv", list(all_scores[0]), all_scores)
    summary = []
    for corpus in replay.CORPORA:
        for condition in CONDITIONS:
            rows = [r for r in all_scores if r["condition"] == condition and r["corpus"] == corpus]
            replay.require([r["fold"] for r in rows] == list(range(5)), rows)
            rates = {k:mean(r[k] for r in rows) for k in (*METHODS, *(f"mult_{s}" for s in replay.SEEDS))}
            summary.append(dict(corpus=corpus, condition=condition, n=sum(r["n"] for r in rows), **rates))
    replay.save_rows(OUT/"mean_metrics.csv", list(summary[0]), summary)
    code = OUT/"code"
    code.mkdir(exist_ok=True)
    shutil.copyfile(__file__, code/Path(__file__).name)
    replay.save_json(OUT/"run.json", dict(corpus_folds=len({(r["corpus"],r["fold"]) for r in all_scores}),
                     fold_conditions=len(all_scores), torch=torch.__version__, numpy=np.__version__,
                     python=sys.version, threads=torch.get_num_threads(), protocol_sha256=replay.digest(OUT/"protocol.md"),
                     script_sha256=replay.digest(Path(__file__)), fold_sha256=replay.digest(OUT/"fold_metrics.csv"),
                     summary_sha256=replay.digest(OUT/"mean_metrics.csv")))


if __name__ == "__main__":
    main()
