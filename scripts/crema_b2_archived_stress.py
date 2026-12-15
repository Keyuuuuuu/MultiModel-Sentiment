"""Evaluate the original Colab B2 code and five first-transfer heads on the paired waveforms."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import tarfile

import numpy as np
import torch

from b2_five_fold_validation_stress import CPU, cib, score
from crema_b2_validation_paired_stress import ROOT, RUN, write_json

SOURCES = RUN / "source_comparison"
CODE = "tmp/colab_tdqpoe_code_only.tar.gz"
TRANSFER = "tmp/crema_results.tar.gz"


def prepare_sources():
    SOURCES.mkdir(parents=True, exist_ok=True)
    name = "src/avemotion/dynamic_oof_fusion.py"
    with tarfile.open(ROOT / CODE) as archive:
        (SOURCES / "dynamic_oof_fusion.py").write_bytes(archive.extractfile(name).read())
    source_manifest = {"fusion_source_member": name, "code_package": CODE, "results_package": TRANSFER, "folds": {}}
    with tarfile.open(ROOT / TRANSFER, "r|gz") as archive:
        for member in archive:
            match = re.fullmatch(r"(?:\./)?results/CREMA-D/multimodal/ckpt6_tdqpoe_mae_crema/fold([0-4])/(fit/best.pt|oof_stage1_cache.pt)", member.name)
            if not match:
                continue
            fold, kind = match.groups()
            record = source_manifest["folds"].setdefault(fold, {})
            stream = archive.extractfile(member)
            local = ROOT / member.name
            if kind == "fit/best.pt":
                blob = stream.read()
                (SOURCES / f"fold{fold}_best.pt").write_bytes(blob)
                original = hashlib.sha256(blob).hexdigest()
            else:
                sha = hashlib.sha256()
                while block := stream.read(1024 * 1024):
                    sha.update(block)
                original = sha.hexdigest()
            with local.open("rb") as current:
                current_hash = hashlib.file_digest(current, "sha256").hexdigest()
            record[kind] = dict(member=member.name, original_sha256=original, current_sha256=current_hash)
            if kind == "oof_stage1_cache.pt" and original != current_hash:
                raise ValueError("The original and current validation feature archives differ")
    if len(source_manifest["folds"]) != 5 or any(len(v) != 2 for v in source_manifest["folds"].values()):
        raise ValueError("Incomplete first-transfer source package")
    source_manifest["original_fusion_source_sha256"] = hashlib.sha256((SOURCES / Path(name).name).read_bytes()).hexdigest()
    source_manifest["current_fusion_source_sha256"] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    write_json(SOURCES / "source_manifest.json", source_manifest)


def load_original_head(fold):
    path = SOURCES / "dynamic_oof_fusion.py"
    spec = importlib.util.spec_from_file_location("avemotion._colab_first_transfer_dynamic", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ck = torch.load(SOURCES / f"fold{fold}_best.pt", weights_only=True, map_location=CPU)
    core = module.build_stage2_oof_model(ck["arch"], audio_dim=ck["audio_dim"], visual_dim=ck["visual_dim"],
                                         num_classes=ck["num_classes"], **ck["config"])
    core.load_state_dict(ck["state_dict"], strict=True)
    return cib.B1FusionAdapter(core, embed_source=ck["embed_source"]).eval()


def main():
    torch.set_num_threads(2)
    prepare_sources()
    results = []
    for fold in range(5):
        out = RUN / f"fold{fold}"
        original = load_original_head(fold)
        meta = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        val = torch.load(ROOT / meta["frozen_cache"], map_location=CPU, weights_only=True, mmap=True)["val"]
        by_id = {sid: i for i, sid in enumerate(val["sample_ids"])}
        with (out / "paired_predictions.csv").open(encoding="utf-8") as handle:
            pairs = list(csv.DictReader(handle))
        summaries = {}
        for name in ("clean", "snr_0db", "visual_conflict"):
            audio_name = "snr_0db" if name == "snr_0db" else "clean"
            a = torch.load(out / f"audio_{audio_name}.pt", weights_only=True, map_location=CPU)
            rows = [r for r in pairs if r["condition"] == name]
            if [r["sample_id"] for r in rows] != a["sample_ids"]:
                raise ValueError("The historical vs current head comparison is misaligned")
            donors = [by_id[r["visual_donor_id"]] for r in rows]
            metrics, probs = score(original, a["labels"].numpy(), a["logits_a"], a["backbone_a"],
                                   val["logits_v"][donors], val["backbone_v"][donors])
            with np.load(out / f"predictions_{name}.npz", allow_pickle=False) as current:
                np.testing.assert_array_equal(probs["fixed_poe"], current["fixed_poe"])
            summaries[name] = metrics
            np.savez_compressed(out / f"colab_head_predictions_{name}.npz", sample_ids=np.asarray(a["sample_ids"]),
                                labels=a["labels"].numpy(), **probs)
            results.append(dict(fold=fold, n=len(rows), condition=name, b2=metrics["b2"]["uar"],
                                fixed_poe=metrics["fixed_poe"]["uar"], delta_uar_pp=metrics["delta_uar_pp"]))
        write_json(out / "colab_head_summary.json", summaries)
    with (RUN / "colab_head_fold_uar.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    write_json(RUN / "colab_head_summary.json", {
        name: {key: float(np.mean([r[key] for r in results if r["condition"] == name]))
               for key in ("b2", "fixed_poe", "delta_uar_pp")} for name in ("clean", "snr_0db", "visual_conflict")})


if __name__ == "__main__":
    main()
