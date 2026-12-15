"""Recompute pooled MulT metrics from saved post-selection probabilities and their input cohorts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
RUN = RESULTS / "MULT_POOLED_001"
WITHIN = {
    "CREMA-D": ("crema", "crema", "ckpt6_tdqpoe_mae_crema"),
    "IEMOCAP": ("iemocap", "iemo", "ckpt6_tdqpoe_mae_7s"),
}
CROSS = {
    "CREMA-D_to_IEMOCAP": "cross_crema_to_iemo.pt",
    "CREMA-D_to_MELD": "cross_crema_to_meld.pt",
    "IEMOCAP_to_MELD": "cross_iemo_to_meld.pt",
}
PROTOCOLS = {"direct": "three_way_crosscorpus_pure_zeroshot_summary.json",
             "transductive": "three_way_crosscorpus_summary.json"}
SEEDS = (2026, 2027, 2028)
METRICS = ("uar", "wa", "macro_f1", "nll", "brier", "ece")
ARCHIVE_KEYS = {"uar": "uar_mean", "wa": "wa_mean", "macro_f1": "f1_mean", "nll": "nll_mean",
                "brier": "brier_mean", "ece": "ece_mean"}
MULT = "mult_b2"
POOLED = "mult_b2_pooled"


def read(path):
    return json.loads(path.read_bytes())


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_cache(path):
    return torch.load(path, mmap=True, weights_only=False, map_location="cpu")


def classification_readback(path, cohort, columns):
    """Match rows to the frozen cohort, then recompute scores without the training evaluator."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert [key for key in reader.fieldnames if key.startswith("p_")] == columns, path
        rows = list(reader)
    ids = [row["sample_id"] for row in rows]
    reference = dict(zip(cohort["sample_ids"], zip(cohort["labels"].tolist(), cohort["speakers"], strict=True), strict=True))
    assert len(ids) == len(set(ids)) == len(reference) == len(cohort["labels"]) and set(ids) == reference.keys(), path
    labels = np.asarray([int(row["label"]) for row in rows])
    assert np.array_equal(labels, [reference[uid][0] for uid in ids]), path
    if "speaker" in rows[0]:
        assert all(row["speaker"] == str(reference[row["sample_id"]][1]) for row in rows), path
    p = np.asarray([[float(row[key]) for key in columns] for row in rows], dtype=np.float64)
    assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1)), path
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=3e-6, rtol=0, err_msg=str(path))
    pred = np.argmax(p, axis=1)
    assert np.array_equal(pred, [int(row["prediction"]) for row in rows]), path
    n, c = p.shape
    cm = np.bincount(labels*c + pred, minlength=c*c).reshape(c, c)
    assert np.all(cm.sum(axis=1) > 0), path
    score = {
        "uar": float(np.mean(cm.diagonal() / cm.sum(axis=1))),
        "wa": float(cm.trace() / n),
        "macro_f1": float(np.mean(2 * cm.diagonal() / (cm.sum(axis=1) + cm.sum(axis=0)))),
    }
    p = np.clip(p, 1e-12, 1)
    p /= p.sum(axis=1, keepdims=True)
    score["nll"] = float(-np.log(p[np.arange(n), labels]).mean())
    score["brier"] = float(np.mean(((p - np.eye(c)[labels])**2).sum(axis=1)))
    confidence = p.max(axis=1)
    matched = pred == labels
    bins = np.searchsorted(np.linspace(0, 1, 16)[1:-1], confidence, side="right")
    score["ece"] = float(sum(abs(matched[bins == i].sum() - confidence[bins == i].sum()) for i in range(15)) / n)
    return score, cm.tolist(), hashlib.sha256(path.read_bytes()).hexdigest()


def averages(records):
    return {k: mean(row[k] for row in records) for k in METRICS}


def historical_routes(split):
    routes = {}
    for modality in ("a", "v"):
        seq = split.get("seq_" + modality)
        pooled = split["backbone_" + modality]
        routes[modality] = "sequence" if seq is not None and seq.ndim == 3 and seq.shape[-1] == pooled.shape[-1] else "pooled"
    return routes


def ranked(scores, higher=True):
    return {k: 1 + sum((v > score if higher else v < score) for v in scores.values()) for k, score in scores.items()}


def check_fit(directory, seed, fold, classes, epochs, batch_size):
    setting = read(directory / "config.json")
    assert (setting["architecture"], setting["seed"], setting["fold"], setting["classes"]) == (POOLED, seed, fold, classes)
    assert (setting["epochs"], setting["patience"], setting["batch_size"]) == (epochs, 10, batch_size)
    assert setting["embed_source"] == "backbone_embed" and setting["corrupt_loss_weight"] == 0.25
    fit = read(directory / "fit_summary.json")
    with (directory / "epochs.csv").open(encoding="utf-8", newline="") as stream:
        history = list(csv.DictReader(stream))
    assert [int(r["epoch"]) for r in history] == list(range(1, fit["epochs_run"] + 1))
    best_uar, best_nll, best_epoch = -1.0, float("inf"), 0
    for epoch, row in enumerate(history, 1):
        uar, nll = float(row["val_uar"]), float(row["val_loss"])
        selected = uar > best_uar + 1e-6 or (abs(uar-best_uar) <= 1e-6 and nll < best_nll)
        if selected:
            best_uar, best_nll, best_epoch = uar, nll, epoch
        assert row["selected"] == str(selected) and int(row["best_epoch"]) == best_epoch
    assert (best_epoch, best_uar, best_nll) == (fit["best_epoch"], fit["best_val_uar"], fit["best_val_nll"])
    assert hashlib.sha256((directory / "best.pt").read_bytes()).hexdigest() == fit["best_sha256"]
    return setting


def verify_within():
    official = read(RUN / "within/summary.json")
    assert set(official) == {v[0] for v in WITHIN.values()}
    verified = {}
    for corpus, (label, short, config) in WITHIN.items():
        baseline = read(RESULTS / f"TDQ_{short}/sota_{short}_mae_aug_on/b2_sota_benchmark_summary.json")
        assert baseline["seeds"] == list(SEEDS) and baseline["folds_evaluated"] == list(range(5))
        folds = []
        seen_ids, seen_speakers = set(), set()
        files = {}
        for fold in range(5):
            cache_dir = RESULTS / corpus / "multimodal" / config / f"fold{fold}"
            training = load_cache(cache_dir / "oof_stage1_cache.pt")
            target = load_cache(cache_dir / "test/test_stage1_cache.pt")
            input_digest = file_digest(cache_dir / "oof_stage1_cache.pt")
            test_digest = file_digest(cache_dir / "test/test_stage1_cache.pt")
            assert training["dataset"] == label and training["fold"] == fold
            ids, speakers = set(target["sample_ids"]), set(target["speakers"])
            assert not ids & seen_ids and not speakers & seen_speakers
            seen_ids.update(ids)
            seen_speakers.update(speakers)
            for partition in ("oof_train", "val"):
                assert ids.isdisjoint(training[partition]["sample_ids"])
                assert speakers.isdisjoint(training[partition]["speakers"])
                assert historical_routes(training[partition]) == {"a": "pooled", "v": "pooled"}
            old_fold = baseline["per_fold"][fold]
            assert old_fold["fold"] == fold
            old_fit = old_fold["architectures"][MULT]
            seed_metrics = {}
            selection = {}
            for seed in SEEDS:
                seed_dir = RUN / "within" / label / f"fold{fold}/seed{seed}"
                setting = check_fit(seed_dir, seed, fold, training["classes"], 40, 128)
                assert ROOT / setting["source"]["train_val"].replace("\\", "/") == cache_dir / "oof_stage1_cache.pt"
                assert ROOT / setting["source"]["test"].replace("\\", "/") == cache_dir / "test/test_stage1_cache.pt"
                assert setting["source"]["train_val_sha256"] == input_digest
                seed_summary = read(seed_dir / "run_summary.json")
                assert (seed_summary["dataset"], seed_summary["fold"], seed_summary["seed"], seed_summary["test_sha256"]) == (label, fold, seed, test_digest)
                path = seed_dir / "test/predictions.csv"
                score, cm, fingerprint = classification_readback(path, target, [f"p_{i}" for i in range(len(training["classes"]))])
                files[str(path.relative_to(RUN).as_posix())] = fingerprint
                reported = read(path.with_name("metrics.json"))
                calibration = reported["calibration_metrics"]
                for k in METRICS:
                    expected = reported[k] if k in reported else calibration[k]
                    np.testing.assert_allclose(score[k], expected, atol=1e-6, rtol=0, err_msg=f"{path}:{k}")
                    np.testing.assert_allclose(score[k], seed_summary[k], atol=1e-6, rtol=0, err_msg=f"{path}:{k}")
                assert cm == reported["confusion_matrix"]
                seed_metrics[str(seed)] = score
                current_fit = read(seed_dir / "fit_summary.json")
                selection[str(seed)] = {
                    "pooled_epoch": current_fit["best_epoch"], "archived_epoch": old_fit["best_epochs"][SEEDS.index(seed)],
                    "pooled_val_uar": current_fit["best_val_uar"], "archived_val_uar": old_fit["seed_uars"][str(seed)]}
            old = old_fit["test"]
            folds.append({"fold": fold, "n": len(ids), "speakers": len(speakers), "classes": training["classes"],
                          "pooled": averages(seed_metrics.values()), "seed_metrics": seed_metrics,
                          "selection": selection, "historical_test_routes": historical_routes(target),
                          "archived_mult": {k: old[v] for k, v in ARCHIVE_KEYS.items()}})
        scores = averages([f["pooled"] for f in folds])
        main = official[label]
        assert len(main["runs"]) == 15 and {(r["fold"], r["seed"]) for r in main["runs"]} == {(f, s) for f in range(5) for s in SEEDS}
        for key in METRICS:
            np.testing.assert_allclose(scores[key], main["mean"][key], rtol=0, atol=1e-6)
            np.testing.assert_allclose([f["pooled"][key] for f in folds], [f[key] for f in main["fold_mean"]], rtol=0, atol=1e-6)
        competitors = {name: {k: entry["test"][v] for k, v in ARCHIVE_KEYS.items()}
                       for name, entry in baseline["multi_fold_summary"].items()}
        assert len(competitors) == 7 and MULT in competitors
        del competitors[MULT]
        competitors[POOLED] = scores
        ranks = {k: ranked({name: record[k] for name, record in competitors.items()}, k in ("uar", "wa", "macro_f1")) for k in METRICS}
        verified[corpus] = {"folds": folds, "averages": scores, "n_distinct_test": len(seen_ids),
                            "n_distinct_speakers": len(seen_speakers), "models": competitors, "ranks": ranks,
                            "predictions_sha256": files}
    return verified


def verify_cross():
    benchmark = read(RUN / "cross/summary.json")
    setting = read(RUN / "cross/config.json")
    assert setting["archive"] == PROTOCOLS
    for file, sha in setting["sha256"].items():
        assert file_digest(ROOT / file.replace("\\", "/")) == sha, file
    verified = {}
    targets = {}
    for direction, cache in CROSS.items():
        data = load_cache(RESULTS / "MELD" / cache)
        assert data["target_part"] == "test" and data["target_fold"] == 0
        targets[direction] = data
    a, b = [targets[name]["cross_eval"] for name in ("CREMA-D_to_MELD", "IEMOCAP_to_MELD")]
    assert a["sample_ids"] == b["sample_ids"] and a["speakers"] == b["speakers"] and np.array_equal(a["labels"], b["labels"])
    assert all(uid.startswith("meld_test_") for uid in a["sample_ids"])
    iemo = load_cache(RESULTS / "IEMOCAP/multimodal/ckpt6_tdqpoe_mae_7s/fold0/test/test_stage1_cache.pt")
    def roster(split):
        return dict(zip(split["sample_ids"], zip(split["labels"].tolist(), split["speakers"], strict=True), strict=True))
    assert roster(targets["CREMA-D_to_IEMOCAP"]["cross_eval"]) == roster(iemo)
    fit_summaries = {}
    for source in ("CREMA-D", "IEMOCAP"):
        fit_dir = RUN / "cross/sources" / source
        fit_config = check_fit(fit_dir, 2026, 0, ["ang", "hap", "neu", "sad"], 35, 128)
        assert fit_config["dataset"] == source
        fit_summaries[source] = read(fit_dir / "fit_summary.json")
        expected = {"best_epoch": fit_summaries[source]["best_epoch"], "n_train": fit_config["n_train"], "n_val": fit_config["n_val"]}
        assert benchmark["source_fits"][source] == expected
    for protocol, filename in PROTOCOLS.items():
        reported = benchmark["protocols"][protocol]
        old = read(RESULTS / "TDQ_iemo/crosscorpus_3way" / filename)
        assert set(reported) == set(old["directions"]) == set(CROSS)
        verified[protocol] = {}
        for direction, cache in CROSS.items():
            target = targets[direction]
            classes = target["classes"]
            assert classes == ["ang", "hap", "neu", "sad"] and target["target_part"] == "test"
            path = RUN / "cross" / protocol / direction / "predictions.csv"
            score, cm, sha = classification_readback(path, target["cross_eval"], ["p_" + c for c in classes])
            previous = old["directions"][direction]
            source = direction.split("_to_")[0]
            assert reported[direction]["model_source"] == "sources/" + source
            prior = {k: v["uar"] for k, v in previous["models"].items()}
            assert len(prior) == 10 and MULT in prior and sum(map(sum, cm)) == previous["n_target"]
            updated = {k: v for k, v in prior.items() if k != MULT}
            updated[POOLED] = score["uar"]
            observed = reported[direction]["models"]
            assert set(updated) == set(observed)
            for key, uar in updated.items():
                np.testing.assert_allclose(uar, observed[key]["uar"], atol=1e-9, rtol=0,
                                           err_msg=f"{protocol}/{direction}/{key}")
            assert cm == observed[POOLED]["confusion_matrix"]
            for key, value in score.items():
                recorded = observed[POOLED] if key in observed[POOLED] else observed[POOLED]["calibration"]
                np.testing.assert_allclose(value, recorded[key], atol=1e-6, rtol=0, err_msg=f"{protocol}/{direction}/{key}")
            before, after = ranked(prior), ranked(updated)
            assert before == reported[direction]["rank_before"] and after == reported[direction]["rank_after"]
            verified[protocol][direction] = {"n": previous["n_target"], "classes": classes, "models": updated,
                                             "source_seed": 2026, "source_checkpoint_sha256": fit_summaries[source]["best_sha256"],
                                             "archived_mult_uar": prior[MULT], "pooled": score,
                                             "confusion_matrix": cm, "ranks_before": before, "ranks_after": after,
                                             "predictions_sha256": {str(path.relative_to(RUN).as_posix()): sha}}
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("within", "cross", "all"), default="all")
    part = parser.parse_args().part
    result = {"experiment": "MULT_POOLED_001"}
    if part in ("within", "all"):
        result["within"] = verify_within()
    if part in ("cross", "all"):
        result["cross"] = verify_cross()
    filename = "metrics.json" if part == "all" else part + ".json"
    out = RUN / "verification" / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(".partial")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(out)
    print(f"Verified {part}: {out}")


if __name__ == "__main__":
    main()
