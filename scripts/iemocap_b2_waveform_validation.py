"""Replay the five IEMOCAP validation folds using the November 18 A001 checkpoints."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tarfile
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RAW_CODE = ROOT / "analysis/interpretability/emotion_universe/b2_raw"
sys.path[:0] = [str(ROOT / "src"), str(RAW_CODE)]
import xai_iemocap_and_robustness as audit
from b2_five_fold_validation_stress import CPU, score
from run_b2_raw_branch import load_audio, load_visual

OUT = ROOT / "results/B2_FIVE_FOLD_VALIDATION_STRESS/IEMOCAP_original_A001_waveform"
WORK = ROOT / "tmp/iemocap_b2_waveform_validation"
DATA = ROOT / "tmp/f0_sync/prepared_iemo_av_7s_16f.tar"
DATA_GROUP = "av_minimal_7s_5492"
ARCH = ROOT / "tmp/prepared_b2_pretrained.tar"
CLASSES = ["ang", "hap", "neu", "sad"]
RECEIPT = ROOT / "results/ARCHIVE_RECEIPT_20261118_CKPT3_WEIGHTS.json"
ARCHIVE_KEY = "IEMOCAP/audio/A001_a1_ft16_7s"
SEED = 2026


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    part = path.with_suffix(path.suffix + ".partial")
    part.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    part.replace(path)


def prepare(fold):
    """Save exact validation waveforms, realized noise, historical conflict donors and provenance."""
    target = OUT / f"fold{fold}"
    scratch = WORK / f"fold{fold}"
    scratch.mkdir(parents=True, exist_ok=True)
    with tarfile.open(DATA, "r:") as archive:
        manifest_bytes = archive.extractfile(f"{DATA_GROUP}/manifest_av.jsonl").read()
        splits_bytes = archive.extractfile(f"{DATA_GROUP}/splits_av.json").read()
        manifest = {r["sample_id"]: r for r in map(json.loads, manifest_bytes.splitlines())}
        splits = json.loads(splits_bytes)
        split = next(s for s in splits["folds"] if s["fold"] == fold)
        ids = split["val"]
        assert splits["classes"] == CLASSES and len(ids) == len(set(ids))
        assert not (set(ids) & (set(split["test"]) | set(split["train"])))
        rows = [manifest[sid] for sid in ids]
        waves, mask_lengths, digests = [], [], []
        for r in rows:
            payload = archive.extractfile(f"{DATA_GROUP}/npz/{r['sample_id']}.npz").read()
            assert hashlib.sha256(payload).hexdigest() == r["prepared_sha256"]
            with np.load(io.BytesIO(payload), allow_pickle=False) as item:
                assert int(item["sample_rate"]) == 16000
                wav = item["audio"].astype(np.float32)
                assert wav.ndim == 1 and len(wav) == r["audio_samples"]
                waves.append(wav)
                mask_lengths.append(int(np.asarray(item["frame_mask"], dtype=bool).sum()))
                digests.append(hashlib.sha256(wav.tobytes()).hexdigest())
    labels = np.asarray([r["label"] for r in rows])
    rng = np.random.default_rng(SEED)
    # Match run_robustness_audit's preceding RNG calls. All reverse/roll operations are deterministic.
    for wav in waves:
        audit.perturb_waveform(wav, "chunk_shuffle", rng)
    for n_valid in mask_lengths:
        if n_valid > 1:
            rng.shuffle(np.arange(n_valid))
    audit.build_derangement_indices(labels, False, rng)
    visual_donors = audit.build_derangement_indices(labels, True, rng)
    audit.build_derangement_indices(labels, True, rng)
    for wav in waves:
        audit.perturb_waveform_snr(wav, 5.0, rng)
    wave_lengths = [len(wav) for wav in waves]
    offsets = np.cumsum([0, *wave_lengths])
    with (scratch / "audio.f32.partial").open("wb") as clean, (scratch / "audio_0db.f32.partial").open("wb") as noise:
        details = []
        for i, wav in enumerate(waves):
            noisy = audit.perturb_waveform_snr(wav, 0.0, rng)
            clean.write(wav.tobytes())
            noise.write(noisy.tobytes())
            noise_rms = np.sqrt(np.mean((noisy.astype(np.float64) - wav) ** 2))
            snr = float(20 * np.log10(np.sqrt(np.mean(wav.astype(np.float64) ** 2)) / noise_rms))
            details.append(dict(sample_id=ids[i], speaker=rows[i]["speaker"], label=int(labels[i]),
                                prepared_sha256=rows[i]["prepared_sha256"], clean_wave_sha256=digests[i],
                                noisy_wave_sha256=hashlib.sha256(noisy.tobytes()).hexdigest(),
                                offset=int(offsets[i]), length=wave_lengths[i], measured_snr_db=snr,
                                conflict_visual_donor=ids[visual_donors[i]]))
    for name in ("audio.f32", "audio_0db.f32"):
        (scratch / (name + ".partial")).replace(scratch / name)
    write_json(target / "inputs.json", dict(fold=fold, partition="val", seed=SEED,
               manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(), splits_sha256=hashlib.sha256(splits_bytes).hexdigest(),
               prepared_archive=str(DATA.relative_to(ROOT)), classes=CLASSES, rows=details))
    print(f"fold {fold}: prepared {len(rows)} validation waveforms, {len(set(r['speaker'] for r in rows))} speakers", flush=True)


def official_checkpoint(branch, fold):
    if branch == "audio":
        return ROOT / f"results/IEMOCAP/audio/A001_a1_ft16_7s/fold{fold}/fit/best.pt"
    if branch == "visual":
        return ROOT / f"results/B2_colab/visual_iemo_7s_v3_mae_dfer/fold{fold}/fit/best.pt"
    return ROOT / f"results/IEMOCAP/multimodal/ckpt6_tdqpoe_mae_7s/fold{fold}/fit/best.pt"


def fit_result(branch, fold):
    summary = official_checkpoint(branch, fold).with_name("fit_summary.json")
    if summary.exists():
        return read(summary)
    if branch != "visual":
        raise FileNotFoundError(summary)
    # Visual folds 2–4 retained the selected weight and the shared training stdout.
    log = ROOT / "results/TDQ_iemo/iemo_mae_dfer_f1_4.log"
    lines = log.read_text(encoding="utf-8").splitlines()
    i = next(i for i,line in enumerate(lines) if line.startswith(f"[b2-visual] Fold {fold} val_UAR="))
    event = json.loads(lines[i-1])
    assert event["event"] == "completed"
    return event["result"]


def checkpoint(branch, fold, audio_path=None):
    original = official_checkpoint(branch, fold)
    path = audio_path if branch == "audio" and audio_path else original
    expected = fit_result(branch, fold)["checkpoint_sha256"]
    if branch == "audio":
        item = read(RECEIPT)["groups"][ARCHIVE_KEY]["folds"][f"fold{fold}"]["members"][0]
        assert item["sha256"] == expected and path.stat().st_size == item["bytes"]
    if sha(path) != expected:
        raise ValueError(f"Wrong trained {branch} checkpoint for fold {fold} at {path}")
    return path, expected


def restore(fold, download_dir):
    item = read(RECEIPT)["groups"][ARCHIVE_KEY]["folds"][f"fold{fold}"]
    package = download_dir / item["filename"]
    destination = official_checkpoint("audio", fold)
    if destination.exists():
        checkpoint("audio", fold)
        return
    if package.stat().st_size != item["bytes"] or sha(package) != item["sha256"]:
        raise ValueError(f"Archive differs from original readback: {package}")
    member = item["members"][0]
    part = destination.with_suffix(".pt.partial")
    with tarfile.open(package, "r:gz") as archive:
        entry = archive.getmember(member["path"])
        assert entry.isfile() and entry.size == member["bytes"]
        with archive.extractfile(entry) as source, part.open("wb") as dest:
            shutil.copyfileobj(source, dest, length=4*1024*1024)
    if sha(part) != member["sha256"]:
        raise ValueError(f"Archive member differs from original readback: {part}")
    part.replace(destination)
    write_json(OUT / f"fold{fold}" / "restored_audio.json", dict(archive_file=package.name,
        archive_sha256=item["sha256"], member=member, cloud_file_id=item["file_id"],
        local_path=str(destination.relative_to(ROOT))))
    print(f"fold {fold}: archive and restored A001 checkpoint verified", flush=True)


def forward(branch, fold, device, batch_size, audio_path):
    target = OUT / f"fold{fold}"
    info = read(target / "inputs.json")
    rows = info["rows"]
    path, digest = checkpoint(branch, fold, audio_path)
    trained = torch.load(path, map_location=CPU, mmap=True, weights_only=True)
    meta = trained["metadata"]
    assert meta["classes"] == CLASSES and int(meta["fold"]) == fold
    loader = load_audio if branch == "audio" else load_visual
    model = loader(ARCH, meta["config"]["model"], len(CLASSES))
    model.load_state_dict(trained["state_dict"], strict=True, assign=True)
    model.eval().to(device)
    del trained
    records = dict(sample_ids=[r["sample_id"] for r in rows], fold=fold, branch=branch,
                   partition="val", checkpoint_sha256=digest, checkpoint_path=str(path),
                   batch_size=batch_size, device=str(device), precision="bf16" if device.type == "cuda" else "fp32",
                   inputs_sha256=sha(target / "inputs.json"), torch_version=str(torch.__version__))
    if branch == "audio":
        for name, scratch_name in (("clean", "audio.f32"), ("noise", "audio_0db.f32")):
            buf = np.memmap(WORK / f"fold{fold}" / scratch_name, mode="r", dtype=np.float32)
            wavs = [buf[r["offset"]:r["offset"] + r["length"]] for r in rows]
            logits, _, embeds = audit.forward_audio_from_wavs(model, wavs, device, batch_size, return_backbone_embed=True)
            records[name] = dict(logits=logits, backbone=embeds)
    else:
        logits_all, embeds_all = [], []
        with tarfile.open(DATA, "r:") as archive:
            for start in range(0, len(rows), batch_size):
                frames, masks, times = [], [], []
                for r in rows[start:start+batch_size]:
                    content = archive.extractfile(f"{DATA_GROUP}/npz/{r['sample_id']}.npz").read()
                    with np.load(io.BytesIO(content), allow_pickle=False) as item:
                        pixels = audit.cib._decode_npz_frames(item, r["sample_id"])
                        frames.append(audit.cib._visual_normalize_frames(pixels))
                        masks.append(torch.from_numpy(item["frame_mask"].astype(bool)))
                        times.append(torch.from_numpy(item["frame_times_s"].astype(np.float32)))
                logits, _, bb = audit.cib._visual_forward_batch(model, torch.stack(frames), torch.stack(masks),
                    torch.stack(times), device, records["precision"], return_backbone_embed=True)
                logits_all.append(logits)
                embeds_all.append(bb)
        records["clean"] = dict(logits=torch.cat(logits_all), backbone=torch.cat(embeds_all))
    path_out = target / f"{branch}.pt"
    part = path_out.with_suffix(".pt.partial")
    torch.save(records, part)
    part.replace(path_out)
    labels = np.array([r["label"] for r in rows])
    branch_choices = {"clean":records["clean"]} if branch == "visual" else {k:records[k] for k in ("clean","noise")}
    report = dict(n=len(rows), fold=fold, speakers=sorted({r["speaker"] for r in rows}), checkpoint_sha256=digest,
                  conditions={k:audit.classification_metrics(labels,obj["logits"].argmax(1).numpy(),len(CLASSES))
                              for k,obj in branch_choices.items()}, device=records["device"], precision=records["precision"])
    if fold == 0:
        historical = ROOT / "results/TDQ_iemo/iemo_f0_mae_dfer_xai_aligned/sample_level_effects.csv"
        with historical.open(encoding="utf-8") as stream:
            old = list(csv.DictReader(stream))
        assert [r["sample_id"] for r in old] == records["sample_ids"]
        pred = np.asarray([int(r[branch + "_pred"]) for r in old])
        report["history_aligned_clean_argmax_disagreements"] = int(np.sum(pred != records["clean"]["logits"].argmax(1).numpy()))
    write_json(target / f"{branch}_summary.json",report)
    print(f"fold {fold}: completed {branch} for {len(rows)} validation utterances", flush=True)


def score_fold(fold):
    target = OUT / f"fold{fold}"
    info_path = target / "inputs.json"
    source = read(info_path)
    rows = source["rows"]
    ids = [r["sample_id"] for r in rows]
    labels = np.array([r["label"] for r in rows])
    archive_inputs = {}
    for branch in ("audio", "visual"):
        obj = torch.load(target / f"{branch}.pt", map_location=CPU, weights_only=True)
        trained_sha = fit_result(branch, fold)["checkpoint_sha256"]
        assert obj["sample_ids"] == ids and obj["fold"] == fold and obj["partition"] == "val"
        assert obj["inputs_sha256"] == sha(info_path) and obj["checkpoint_sha256"] == trained_sha
        archive_inputs[branch] = obj
    path, head_sha = checkpoint("fusion", fold)
    head = audit.cib._load_b1_fusion_adapter(path, CPU)
    assert head.embed_source == "backbone_embed"
    id_index = {sid: i for i, sid in enumerate(ids)}
    conflict = np.array([id_index[r["conflict_visual_donor"]] for r in rows])
    assert np.all(labels[conflict] != labels)
    unchanged = np.arange(len(rows))
    outputs = {}
    branches = archive_inputs
    controls = {}
    for branch in ("audio","visual"):
        training_csv = official_checkpoint(branch, fold).parent / "best_validation/predictions.csv"
        if not training_csv.exists():
            controls[f"{branch}_vs_original_fit_validation"] = dict(
                prediction_disagreements=None, fit_record_uar=fit_result(branch,fold)["best_validation_value"],
                raw_replay_uar=audit.classification_metrics(labels,branches[branch]["clean"]["logits"].argmax(1).numpy(),4)["uar"],
                detail="Selected validation UAR is available in training stdout; per-utterance fit CSV unavailable.")
            continue
        with training_csv.open(encoding="utf-8") as stream:
            recorded = {r["sample_id"]:r for r in csv.DictReader(stream)}
        assert set(recorded) == set(ids) and all(int(recorded[sid]["label"]) == labels[i] for i,sid in enumerate(ids))
        from_fit = np.array([int(recorded[sid]["prediction"]) for sid in ids])
        from_raw = branches[branch]["clean"]["logits"].argmax(1).numpy()
        controls[f"{branch}_vs_original_fit_validation"] = dict(
            prediction_disagreements=int(np.sum(from_fit != from_raw)),
            fit_record_uar=audit.classification_metrics(labels,from_fit,4)["uar"],
            raw_replay_uar=audit.classification_metrics(labels,from_raw,4)["uar"])
    if fold == 0:
        aligned = ROOT / "results/TDQ_iemo/iemo_f0_mae_dfer_xai_aligned/sample_level_effects.csv"
        with aligned.open(encoding="utf-8") as stream:
            old = list(csv.DictReader(stream))
        assert [r["sample_id"] for r in old] == ids and np.array_equal([int(r["true_label"]) for r in old],labels)
        for branch in ("audio","visual"):
            original_pred = np.array([int(r[branch + "_pred"]) for r in old])
            current_pred = branches[branch]["clean"]["logits"].argmax(1).numpy()
            controls[f"{branch}_vs_november_24_aligned_raw"] = dict(
                prediction_disagreements=int(np.sum(current_pred != original_pred)),
                historical_uar=audit.classification_metrics(labels,original_pred,4)["uar"])
    cache_path = path.parents[1] / "oof_stage1_cache.pt"
    cache = torch.load(cache_path, map_location=CPU, weights_only=False, mmap=True)["val"]
    cached_index = {sid:i for i,sid in enumerate(cache["sample_ids"])}
    assert set(cached_index) == set(ids)
    ordered = [cached_index[sid] for sid in ids]
    assert np.array_equal(cache["labels"][ordered], labels)
    alternate = {}
    for audio_name in ("clean","noise"):
        alternate[audio_name], _ = score(head,labels,branches["audio"][audio_name]["logits"],
            branches["audio"][audio_name]["backbone"],cache["logits_v"][ordered],cache["backbone_v"][ordered])
    controls["same_raw_audio_with_formal_cached_visual"] = alternate
    write_json(target / "source_controls.json",controls)
    for cond, audio_name, v_idx in (("clean", "clean", unchanged), ("audio_0db", "noise", unchanged),
                                    ("visual_conflict", "clean", conflict)):
        al, ab = (branches["audio"][audio_name][key] for key in ("logits","backbone"))
        vl, vb = (branches["visual"]["clean"][key][v_idx] for key in ("logits","backbone"))
        metrics, prob = score(head, labels, al, ab, vl, vb)
        pa, pv, lin, _ = audit._baseline_probs_from_logits(al, vl)
        prob.update(audio=pa.numpy(), visual=pv.numpy(), linear=lin.numpy())
        for key in ("audio", "visual", "linear"):
            metrics[key] = audit.classification_metrics(labels, prob[key].argmax(1), len(CLASSES))
        metrics["b2_vs_fixed_poe_paired_correctness"] = audit._mcnemar_exact(
            labels, prob["b2"].argmax(1), prob["fixed_poe"].argmax(1))
        path_out = target / f"{cond}.csv"
        with path_out.open("w", newline="", encoding="utf-8") as stream:
            fields = ["sample_id","speaker","label","visual_donor_id",*[f"{k}_{c}" for k in prob for c in CLASSES]]
            writer = csv.writer(stream)
            writer.writerow(fields)
            for i,r in enumerate(rows):
                writer.writerow([r["sample_id"],r["speaker"],r["label"],ids[v_idx[i]],
                                 *(float(p) for k in prob for p in prob[k][i])])
        with path_out.open(encoding="utf-8") as stream:
            exported = list(csv.DictReader(stream))
        assert [r["sample_id"] for r in exported] == ids
        for key in prob:
            arr = np.array([[float(r[f"{key}_{c}"]) for c in CLASSES] for r in exported])
            assert np.allclose(arr.sum(1), 1., atol=1e-6) and np.array_equal(arr, prob[key])
            assert metrics[key]["confusion_matrix"] == audit.classification_metrics(labels, arr.argmax(1), 4)["confusion_matrix"]
        outputs[cond] = {**metrics, "rows_sha256":sha(path_out)}
    write_json(target / "scores.json", dict(fold=fold, n=len(ids), speakers=sorted(set(r["speaker"] for r in rows)), classes=CLASSES,
        conditions=outputs, checkpoint_sha256={**{k: v["checkpoint_sha256"] for k,v in branches.items()}, "fusion":head_sha},
        branch_device={k:v["device"] for k,v in branches.items()}, branch_precision={k:v["precision"] for k,v in branches.items()},
        inputs_sha256=sha(info_path)))
    print(f"fold {fold}: clean, waveform and conflict UAR verified against exported rows", flush=True)


def summarize():
    scores = [read(OUT / f"fold{fold}/scores.json") for fold in range(5)]
    data = [read(OUT / f"fold{fold}/inputs.json") for fold in range(5)]
    ids = [r["sample_id"] for source in data for r in source["rows"]]
    speakers = [speaker for result in scores for speaker in result["speakers"]]
    if len(set(ids)) != len(ids) or len(set(speakers)) != len(speakers):
        raise ValueError("Validation partitions overlap in utterances or speakers")
    conditions = {}
    for key in scores[0]["conditions"]:
        results = [s["conditions"][key] for s in scores]
        delta = [e["delta_uar_pp"] for e in results]
        means = {name:np.mean([r[name]["uar"] for r in results]).item()
                 for name in ("b2", "fixed_poe", "linear", "audio", "visual")}
        conditions[key] = dict(fold_mean_uar=means, b2_minus_fixed_poe_pp=float(np.mean(delta)),
            by_fold_delta_pp=delta, folds_positive=sum(v>0 for v in delta))
    write_json(OUT / "summary.json", dict(n=len(ids), speakers=sorted(speakers), n_folds=5, classes=CLASSES,
        aggregation="equal-weight mean of five validation-fold UARs", conditions=conditions, folds=scores,
        waveform_inputs="7-s 16-frame distribution; November 18 A001 and original five MAE-DFER/B2 weights",
        historical_f0="November 24 aligned experiment used a separately retrained A001 Fold 0.",
        script_sha256=sha(Path(__file__))))
    lines = ["# IEMOCAP 原始 A001 五折验证集压测", "",
             "五折合计 5,487 条不同发言，来自五个会话、十位说话人。表中两个 UAR 均按百分数显示，差值以百分点表示。均值对五个验证折等权。",
             "", "| 条件 | 折 | 发言数 | B2 UAR | 固定 PoE UAR | B2 − 固定 PoE |",
             "|---|---:|---:|---:|---:|---:|"]
    for key,title in (("clean","原始输入"),("audio_0db","0 dB 声噪"),("visual_conflict","异类画面")):
        for s in scores:
            e = s["conditions"][key]
            lines.append(f"| {title} | {s['fold']} | {s['n']} | {100*e['b2']['uar']:.2f} | "
                         f"{100*e['fixed_poe']['uar']:.2f} | {e['delta_uar_pp']:+.2f} |")
        m = conditions[key]
        lines.append(f"| **{title}** | **折均值** | **{len(ids):,}** | **{100*m['fold_mean_uar']['b2']:.2f}** | "
                     f"**{100*m['fold_mean_uar']['fixed_poe']:.2f}** | **{m['b2_minus_fixed_poe_pp']:+.2f}** |")
    lines.extend(["", "每折使用 11 月 18 日同一组 A001 选中权重，MAE-DFER 与 B2 按折加载。"
                  "11 月 24 日对齐版 Fold 0 的 A001 是另行重训的版本。"
                  "两份 Fold 0 视觉和融合权重已逐字节核对。[历史版本对照](aligned_fold0_identity.json)",
                  "", "逐句配对预测、分类指标、源模型核对、同音频替换为正式视觉缓存的结果均在各 fold 目录。"
                  "[干预协议](protocol.md) · [折均值及逐折结果](summary.json) · [原句与噪声验证](prepared_audit.json)",""])
    (OUT / "report.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps(conditions, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "restore", "audio", "visual", "score", "evaluate", "visual-score", "summarize"])
    p.add_argument("--folds", type=int, nargs="+", default=list(range(5)), choices=range(5))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--audio-path", type=Path, help="Resolved, checksum-matched best.pt for a single fold")
    p.add_argument("--download-dir", type=Path, default=ROOT / "tmp/iemo_five_fold_original_weights")
    args = p.parse_args()
    if args.audio_path and len(args.folds) != 1:
        p.error("specify one fold per --audio-path")
    torch.set_num_threads(2)
    if args.stage == "summarize":
        summarize()
        return
    for fold in args.folds:
        (OUT / f"fold{fold}").mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        if args.stage == "prepare":
            prepare(fold)
        elif args.stage == "restore":
            restore(fold, args.download_dir)
        elif args.stage == "score":
            score_fold(fold)
        elif args.stage in ("evaluate","visual-score"):
            branch = "audio" if args.stage == "evaluate" else "visual"
            forward(branch, fold, torch.device(args.device), args.batch_size, args.audio_path)
            score_fold(fold)
        else:
            forward(args.stage, fold, torch.device(args.device), args.batch_size, args.audio_path)
        print(f"{args.stage} fold {fold}: {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
