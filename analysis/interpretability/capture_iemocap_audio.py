"""Standalone Full-IEMOCAP four-class audio trace adapter; no AV promotion.

Protocol files retain their original bytes and training paths. A separately
declared single-sample locator can map those identities to local files, whose
prepared/source bytes and exact PCM crop are independently checked.
"""
from fractions import Fraction
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import time
import wave

import numpy as np
import torch

import avemotion.datasets as dataset_source
import avemotion.models as model_source
from . import trace_recorder as trace_source
from avemotion.datasets import EmotionDataset, collate_batch
from avemotion.models import build_model
from avemotion.train import load_protocol
from .trace_recorder import (IEMOCAP_AUDIO_ONLY_CONTRACT, capture_branch, canonical, sha, verify_replay)
from .window_controls import _write

CLASSES = ["ang", "hap", "neu", "sad"]
PROTOCOL = "iemocap_full4_audio_only_3train_1val_1test_v1"
REAL_MANIFEST_SHA256 = "41176f851ecc0414872640ee34f1d7651dd7cde81a405cc4e5f3a1e6ea37db9a"
REAL_SPLIT_SHA256 = "7ec394e38a590969a89cdb56dffae3c2b655d6b089a3c20f56978a8e364f0c2a"


def _read(path):
    return json.loads(Path(path).read_text("utf-8"))


def _hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _completion_contract(binding, terminal, result, contract):
    """Check the production actor's independent run-to-checkpoint bridge."""
    synthetic = binding["synthetic"]
    if (not _hash(contract.get("training_source_sha256"))
            or type(contract.get("checkpoint_bytes")) is not int or contract["checkpoint_bytes"] <= 0
            or any(terminal.get(key) != value for key, value in dict(
                job_id=binding["run_id"], training_status="completed", fit_only=True, test_evaluated=False,
                checkpoint_sha256=binding["checkpoint_sha256"],
                validation_result_sha256=binding["validation_result_sha256"]).items())
            or terminal.get("synthetic") is not synthetic
            or terminal.get("validation_evidence_verified") is not (not synthetic)):
        raise ValueError("Completed operation run-to-checkpoint SHA binding differs")
    expected = dict(dataset="iemocap", protocol=PROTOCOL, experiment_id="IEMO4-A000", classes=CLASSES,
        fold=binding["fold"], seed=2026, run_id=binding["run_id"], partition="val", status="completed",
        manifest_sha256=binding["manifest_sha256"], split_sha256=binding["split_sha256"],
        config_sha256=binding["config_sha256"], source_sha256=contract["training_source_sha256"],
        checkpoint_sha256=binding["checkpoint_sha256"], checkpoint_bytes=contract["checkpoint_bytes"])
    if (any(result.get(key) != value for key, value in expected.items())
            or result.get("synthetic") is not synthetic or result.get("evidence_verified") is not (not synthetic)
            or result.get("validation_artifacts_verified") is not True
            or result.get("checkpoint_bytes_verified_by_operation") is not True
            or result.get("eligible_as_paired_AV_parent") is not False
            or result.get("test_used_for_decision") is not False):
        raise ValueError("Validation completion evidence does not bind this run and retained checkpoint")


def _scope(fold, partition, sample_id, max_seconds):
    if partition not in {"train", "val"}:
        raise ValueError("IEMOCAP trace refuses test before opening protocol or media")
    if (type(fold) is not int or fold not in range(5)
            or not isinstance(sample_id, str)
            or re.fullmatch(r"Ses0[1-5][FM]_[A-Za-z0-9_]+_[FM][0-9]{3}", sample_id) is None
            or not math.isfinite(max_seconds) or not 0 < max_seconds <= 120):
        raise ValueError("One exact IEMOCAP sample/fold and finite cooperative budget required")


def prepare_iemocap_audio_case(manifest, splits, *, fold, partition, sample_id,
                               expected_manifest_sha256, expected_split_sha256,
                               prepared_locator=None, synthetic=False, max_seconds=120):
    """Read one train/val input without loading or running any model.

    prepared_locator, when provided, is exactly {sample_id, prepared_path,
    source_audio_path}; it never rewrites the original protocol manifest.
    Synthetic mode is explicit and cannot establish real-cohort provenance.
    """
    _scope(fold, partition, sample_id, max_seconds)
    started = time.monotonic()
    if type(synthetic) is not bool or not _hash(expected_manifest_sha256) or not _hash(expected_split_sha256):
        raise ValueError("Explicit provenance and pinned protocol hashes required")
    if not synthetic and (expected_manifest_sha256 != REAL_MANIFEST_SHA256 or expected_split_sha256 != REAL_SPLIT_SHA256):
        raise ValueError("Original Full5531 A000 protocol bytes required; local path manifests are separate identities")
    expected = {"manifest_sha256": expected_manifest_sha256, "split_sha256": expected_split_sha256}
    if sha(manifest) != expected_manifest_sha256 or sha(splits) != expected_split_sha256:
        raise ValueError("Original protocol bytes differ")
    by_id, split, parts = load_protocol(manifest, splits, fold)
    if (split.get("dataset") != "iemocap" or split.get("classes") != CLASSES or split.get("protocol") != PROTOCOL
            or split.get("input_modalities") != ["audio"] or split.get("eligible_as_paired_AV_parent") is not False
            or split.get("seed") != 2026
            or any(r.get("cohort_protocol_id") != PROTOCOL or r.get("input_modalities") != ["audio"]
                   or r.get("eligible_as_paired_AV_parent") is not False for r in by_id.values())):
        raise ValueError("Fixed standalone four-class session protocol required")
    if not synthetic:
        counts = [sum(r["label"] == label for r in by_id.values()) for label in range(4)]
        if len(by_id) != 5531 or counts != [1103, 1636, 1708, 1084]:
            raise ValueError("Actual Full5531 class/cohort coverage differs")
    if sample_id not in parts[partition]:
        raise ValueError("Sample outside explicit registered train/val partition")
    row = by_id[sample_id]
    protocol_paths = dict(prepared_path=row["prepared_path"], source_audio_path=row["audio_path"],
                          source_audio_member=row["audio_member"])
    if prepared_locator is None:
        locator = dict(sample_id=sample_id, prepared_path=row["prepared_path"], source_audio_path=row["audio_path"])
    else:
        if set(prepared_locator) != {"sample_id", "prepared_path", "source_audio_path"} or prepared_locator["sample_id"] != sample_id:
            raise ValueError("One explicit sample-specific prepared/source locator required")
        locator = dict(prepared_locator)
    if any(not isinstance(locator[k], str) or not locator[k] for k in ("prepared_path", "source_audio_path")):
        raise ValueError("Explicit regular prepared/source paths required")
    prepared, source = Path(locator["prepared_path"]), Path(locator["source_audio_path"])
    member = PurePosixPath(row["audio_member"])
    if (prepared.name != sample_id + ".npz" or source.name != sample_id + ".wav"
            or member.is_absolute() or not member.parts or member.parts[0] != "IEMOCAP_full_release"
            or ".." in member.parts or "\\" in row["audio_member"] or member.name != sample_id + ".wav"
            or prepared.is_symlink() or source.is_symlink()):
        raise ValueError("Safe exact source member and matching regular single-sample files required")
    if (not 0 < prepared.stat().st_size <= 2 * 1024 * 1024
            or prepared.stat().st_size != row["prepared_bytes"] or sha(prepared) != row["prepared_sha256"]):
        raise ValueError("Prepared sample size/SHA differs from original protocol")
    with np.load(prepared, allow_pickle=False) as archive:
        if set(archive.files) != {"audio", "sample_rate", "metadata_json"} or int(archive["sample_rate"]) != 16000:
            raise ValueError("Exact audio-only prepared NPZ required; no synthetic visual branch")
        audio = np.array(archive["audio"], copy=True)
        metadata = json.loads(str(archive["metadata_json"]))
    if (metadata != row["preparation"] or metadata.get("sample_id") != sample_id
            or metadata.get("source_audio_member") != row["audio_member"]
            or metadata.get("input_modalities") != ["audio"] or metadata.get("standalone_protocol") != PROTOCOL
            or metadata.get("eligible_as_paired_AV_parent") is not False
            or metadata.get("AV_alignment_verified") is not False
            or metadata.get("target_speaker_ROI_verified") is not False
            or metadata.get("temporal_policy") != "center_of_common_audio_annotation_interval_max3seconds"
            or metadata.get("normalization") != "none; original PCM amplitude preserved as float32"
            or audio.dtype != np.float32 or audio.ndim != 1 or not 1600 <= audio.size <= 48000
            or not np.isfinite(audio).all()):
        raise ValueError("Prepared waveform/provenance does not match standalone audio contract")
    before = source.stat()
    if not 0 < before.st_size <= 32 * 1024 * 1024:
        raise ValueError("Finite original utterance WAV required")
    raw = source.read_bytes()
    after = source.stat()
    if ((before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
            or len(raw) != metadata["source_audio_bytes"]
            or hashlib.sha256(raw).hexdigest() != metadata["source_audio_sha256"]):
        raise ValueError("Original utterance WAV changed or source size/SHA differs")
    with wave.open(io.BytesIO(raw)) as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth(), wav.getcomptype()) != (1, 16000, 2, "NONE"):
            raise ValueError("Original mono16k PCM16 WAV required")
        frames = wav.getnframes()
        pcm = wav.readframes(frames)
    if (len(pcm) != frames * 2 or metadata["source_frames"] != frames
            or metadata["source_rate"] != 16000 or metadata["source_channels"] != 1
            or row.get("audio_start_s") != 0.0):
        raise ValueError("Utterance sample-coordinate/source format differs")
    duration = Fraction(str(row["duration_s"]))
    common = min(Fraction(frames, 16000), duration)
    if duration <= 0 or abs(duration - Fraction(frames, 16000)) > Fraction(1, 4):
        raise ValueError("Original annotation/source duration differs")
    crop = min(common, Fraction(3))
    first, last = round((common - crop) / 2 * 16000), round((common + crop) / 2 * 16000)
    if (metadata["first_source_sample"] != first or metadata["last_source_sample_exclusive"] != last
            or not 0 <= first < last <= frames or audio.size != last - first
            or Fraction(metadata["crop_duration_s"]) != Fraction(last - first, 16000)
            or not np.array_equal(audio, np.frombuffer(pcm, dtype="<i2")[first:last].astype(np.float32) / 32768.)):
        raise ValueError("Prepared samples are not the recorded original PCM center crop")
    local_record = dict(row, prepared_path=str(prepared))
    batch = collate_batch([EmotionDataset([local_record], "audio", training=False)[0]])
    identities = dict(**expected, prepared_sha256=row["prepared_sha256"], source_audio_sha256=metadata["source_audio_sha256"])
    if (sha(manifest) != expected_manifest_sha256 or sha(splits) != expected_split_sha256
            or sha(prepared) != identities["prepared_sha256"] or sha(source) != identities["source_audio_sha256"]):
        raise ValueError("Protocol/source/prepared bytes changed while preparing analysis input")
    if time.monotonic() - started >= max_seconds:
        raise TimeoutError("Original cooperative preparation deadline exceeded")
    return dict(batch=batch, record=row, split=split, parts=parts, identities=identities,
        protocol_paths=protocol_paths, prepared_locator=locator,
        protocol_paths_sha256=hashlib.sha256(canonical(protocol_paths)).hexdigest(),
        prepared_locator_sha256=hashlib.sha256(canonical(locator)).hexdigest(), prepared_metadata=metadata,
        windows=[dict(start_s=first / 16000, end_s=last / 16000, mode="full_clip")],
        time_coordinate="original_utterance_wav_seconds_not_AV_timeline", synthetic=synthetic,
        eligible_as_paired_AV_parent=False, model_loaded=False, model_forward_performed=False)


def _load_parent(binding, case, fold, device, factory):
    synthetic = factory is not build_model
    profile = binding.get("analysis_loading_profile")
    if profile is not None and (synthetic or str(device) != "cpu"):
        raise ValueError("Explicit mmap loading profile is only supported by the real default CPU parent path")
    if (binding.get("dataset") != "iemocap" or binding.get("classes") != CLASSES
            or binding.get("protocol") != PROTOCOL or binding.get("experiment_id") != "IEMO4-A000"
            or binding.get("fold") != fold or binding.get("seed") != 2026
            or binding.get("eligible_as_paired_AV_parent") is not False or binding.get("synthetic") is not synthetic
            or re.fullmatch("[A-Za-z0-9_-]{1,100}", binding.get("run_id", "")) is None):
        raise ValueError("Exact standalone A000 parent identity and explicit synthetic boundary required")
    base = Path(binding["output_dir"])
    paths = {"checkpoint_sha256": base / "fit/best.pt", "config_sha256": base / "fit/config.json",
             "validation_job_sha256": base / "validation_job.json",
             "operation_terminal_sha256": base / "operation_terminal.json",
             "validation_result_sha256": base / "validation_result.json"}
    if any(not _hash(binding.get(key)) or not path.is_file() or path.is_symlink() or sha(path) != binding[key] for key, path in paths.items()):
        raise ValueError("Pinned parent/checkpoint/config/run-binding bytes differ")
    cfg, spec = _read(paths["config_sha256"]), _read(paths["validation_job_sha256"])
    identities = case["identities"]
    if (cfg.get("dataset") != "iemocap" or cfg.get("experiment_name") != "IEMO4-A000" or cfg.get("seed") != 2026
            or cfg.get("protocol_id") != PROTOCOL or cfg.get("eligible_as_paired_AV_parent") is not False
            or cfg["model"].get("branch") != "audio" or cfg["model"].get("variant") != "a0"
            or cfg["model"].get("freeze_backbone") is not True or cfg["model"].get("unfreeze_last_n") != 0
            or cfg["model"].get("sample_rate") != 16000
            or any(spec.get(key) != value for key, value in dict(dataset="iemocap", classes=CLASSES,
                run_id=binding["run_id"], experiment_id="IEMO4-A000", config_experiment_name="IEMO4-A000",
                protocol=PROTOCOL, fold=fold, seed=2026, partition="val", test_enabled=False, fit_only=True,
                training_entry="avemotion.train.run_training", config_sha256=binding["config_sha256"],
                manifest_sha256=identities["manifest_sha256"], split_sha256=identities["split_sha256"], synthetic=synthetic).items())):
        raise ValueError("Actual A000 configuration/validation_job protocol differs")
    source_files = spec.get("source_files")
    if (not isinstance(source_files, dict) or not source_files
            or any(re.fullmatch(r"source/avemotion/[A-Za-z0-9_]+\.py", key) is None or not _hash(value)
                   for key, value in source_files.items())
            or not _hash(spec.get("source_sha256"))
            or hashlib.sha256(canonical(source_files)).hexdigest() != spec["source_sha256"]):
        raise ValueError("Bound validation_job training-source manifest identity differs")
    current_source = {"models.py": sha(model_source.__file__), "datasets.py": sha(dataset_source.__file__)}
    if any(source_files.get("source/avemotion/" + name) != digest for name, digest in current_source.items()):
        raise ValueError("Parent model/preprocessing source differs from current inference implementation")
    completion = dict(training_source_sha256=spec["source_sha256"], checkpoint_bytes=paths["checkpoint_sha256"].stat().st_size)
    _completion_contract(binding, _read(paths["operation_terminal_sha256"]), _read(paths["validation_result_sha256"]), completion)
    if not synthetic and (cfg["model"].get("pretrained_name") != "microsoft/wavlm-large"
            or cfg["model"].get("revision") != "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c"):
        raise ValueError("Pinned original A000 WavLM-Large source required")
    profile_override = None
    if profile is not None:
        from . import iemocap_mmap_parent as mmap_parent
        backbone_cfg, profile_override = mmap_parent.validate_mmap_loading_profile(binding, cfg, device=device)
        payload, private_mapping = mmap_parent.load_private_mapped_checkpoint(paths["checkpoint_sha256"])
        profile_override.update(private_mapping)
    else:
        payload = torch.load(paths["checkpoint_sha256"], map_location="cpu", weights_only=True)
    meta = payload["metadata"]
    if (meta.get("config") != cfg or meta.get("fold") != fold or meta.get("classes") != CLASSES
            or meta.get("manifest_sha256") != identities["manifest_sha256"]
            or meta.get("split_sha256") != identities["split_sha256"] or meta.get("protocol") != PROTOCOL
            or meta.get("group_assignments") != case["parts"]["group_assignments"]
            or meta.get("train_samples") != len(case["parts"]["train"])
            or meta.get("val_samples") != len(case["parts"]["val"])):
        raise ValueError("Actual checkpoint metadata/config/session protocol differs")
    environment_sources = meta.get("environment", {}).get("source_sha256")
    if environment_sources is not None and (not isinstance(environment_sources, dict)
            or any(environment_sources.get(name) != digest for name, digest in current_source.items())):
        raise ValueError("Checkpoint environment model/preprocessing source differs")
    load_cfg = dict(cfg["model"], local_files_only=True)
    if profile is not None:
        model, materialization = mmap_parent.materialize_mmap_audio_parent(load_cfg, backbone_cfg, payload["state_dict"])
        profile_override.update(materialization)
        # Revalidate the exact configuration after construction; no pretrained
        # cache, source model or original parent configuration is rewritten.
        mmap_parent.validate_mmap_loading_profile(binding, cfg, device=device)
    else:
        with torch.random.fork_rng(devices=[]):
            model = factory(load_cfg, 4)
        model.load_state_dict(payload["state_dict"], strict=True)
    model.requires_grad_(False).eval().to(device)
    if model.variant != "a0" or any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Independent audio A0 frozen eval analysis model required")
    override = dict(local_files_only=True, parent_config_had_local_files_only="local_files_only" in cfg["model"],
                    parent_config_local_files_only=cfg["model"].get("local_files_only"),
                    scope="analysis_loading_IO_only_original_parent_configuration_bytes_preserved")
    if profile_override is not None:
        override.update(scope="analysis_mmap_meta_assign_initialization_only_original_parent_bytes_preserved",
                        analysis_loading_profile=profile_override)
    return model, paths, override, completion


def capture_iemocap_audio(binding, manifest, splits, *, fold, partition, sample_id,
                          directory, prepared_locator=None, device="cpu", precision="fp32",
                          max_seconds=120, model_factory=build_model):
    """Strictly bind one A000 parent and one train/val utterance to schema2.

    Default factory enforces real Full5531 protocol hashes and local-only model
    construction. Any injected factory is synthetic and cannot be promoted.
    Output/claim is unique, preparation/loading count towards the original
    cooperative deadline, and failures are retained without directory reuse.
    The schema2 audio contract does not enable four-class IG or controls.
    """
    _scope(fold, partition, sample_id, max_seconds)
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError("IEMOCAP analysis directories are immutable")
    if precision not in {"fp32", "bf16"}:
        raise ValueError("Explicit supported trace precision required")
    started = time.monotonic()
    execution_sources = dict(models=sha(model_source.__file__), datasets=sha(dataset_source.__file__),
                             adapter=sha(__file__), trace_recorder=sha(trace_source.__file__))
    synthetic = model_factory is not build_model
    if binding.get("synthetic") is not synthetic:
        raise ValueError("Injected model factories require explicit synthetic parent identity")
    directory.mkdir(parents=True, exist_ok=False)
    _write(directory / "execution_claim.json", dict(
        work_package="IEMOCAP-AUDIO-TRACE-001", parent_binding=binding,
        expected_manifest_sha256=binding.get("manifest_sha256"), expected_split_sha256=binding.get("split_sha256"),
        fold=fold, partition=partition, sample_id=sample_id, prepared_locator=prepared_locator,
        device=str(torch.device(device)), precision=precision, synthetic=synthetic,
        source_sha256=sha(__file__), max_seconds=max_seconds, eligible_as_paired_AV_parent=False,
        execution_source_sha256=execution_sources,
        input_modalities=["audio"], protocol_id=PROTOCOL,
        deadline_kind="cooperative_checks_not_native_operator_interrupt"))

    def remaining():
        value = max_seconds - (time.monotonic() - started)
        if value <= 0:
            raise TimeoutError("Original cooperative IEMOCAP trace deadline exceeded")
        return value

    try:
        case = prepare_iemocap_audio_case(manifest, splits, fold=fold, partition=partition, sample_id=sample_id,
            expected_manifest_sha256=binding["manifest_sha256"], expected_split_sha256=binding["split_sha256"],
            prepared_locator=prepared_locator, synthetic=synthetic, max_seconds=remaining())
        model, parent_paths, loading_override, completion = _load_parent(binding, case, fold, device, model_factory)

        def unchanged():
            remaining()
            if (sha(manifest) != case["identities"]["manifest_sha256"] or sha(splits) != case["identities"]["split_sha256"]
                    or sha(case["prepared_locator"]["prepared_path"]) != case["identities"]["prepared_sha256"]
                    or sha(case["prepared_locator"]["source_audio_path"]) != case["identities"]["source_audio_sha256"]
                    or any(sha(path) != binding[key] for key, path in parent_paths.items())
                    or dict(models=sha(model_source.__file__), datasets=sha(dataset_source.__file__),
                            adapter=sha(__file__), trace_recorder=sha(trace_source.__file__)) != execution_sources):
                raise ValueError("Parent/protocol/prepared/source bytes changed during analysis")
            remaining()

        unchanged()
        evidence_dir = directory / "parent_evidence"
        evidence_dir.mkdir()
        evidence_paths = []
        for key in ("operation_terminal_sha256", "validation_result_sha256"):
            raw = parent_paths[key].read_bytes()
            if hashlib.sha256(raw).hexdigest() != binding[key]:
                raise ValueError("Parent completion evidence changed while freezing exact bytes")
            destination = evidence_dir / parent_paths[key].name
            with destination.open("xb") as stream:
                stream.write(raw)
            evidence_paths.append(destination)
        context = dict(trace_id=directory.name, origin="provided_model_unverified", dataset="iemocap",
            protocol_id=PROTOCOL, input_modalities=["audio"], eligible_as_paired_AV_parent=False,
            partition=partition, sample_ids=[sample_id], windows=case["windows"], fold=fold, seed=2026,
            parent_binding=binding, manifest_sha256=case["identities"]["manifest_sha256"],
            split_sha256=case["identities"]["split_sha256"], prepared_metadata=case["prepared_metadata"],
            protocol_paths=case["protocol_paths"], prepared_locator=case["prepared_locator"],
            protocol_paths_sha256=case["protocol_paths_sha256"], prepared_locator_sha256=case["prepared_locator_sha256"],
            prepared_sha256=case["identities"]["prepared_sha256"],
            source_audio_sha256=case["identities"]["source_audio_sha256"],
            time_coordinate=case["time_coordinate"], model_source_sha256=sha(model_source.__file__),
            dataset_source_sha256=sha(dataset_source.__file__), adapter_source_sha256=sha(__file__),
            preprocessing="EmotionDataset(training=False); original utterance PCM center crop; valid-only normalization",
            AV_alignment_verified=False, target_speaker_ROI_verified=False,
            parent_validation_run_binding_sha256=binding["validation_job_sha256"])
        context.update(model_loading_override=loading_override, execution_source_sha256=execution_sources,
                       successful_adapter_completion_required=True, parent_completion_contract=completion)
        trace_dir = directory / "trace"
        capture_branch(model, case["batch"], "audio", context, trace_dir, precision=precision,
                       max_seconds=remaining(), class_contract=IEMOCAP_AUDIO_ONLY_CONTRACT)
        unchanged()
        trace = _read(trace_dir / "trace.json")
        trace["context"]["origin"] = "verified_synthetic_registered_parent" if synthetic else "verified_registered_parent"
        trace["parent_identity_verified"] = True
        (trace_dir / "trace.json").write_bytes(canonical(trace) + b"\n")
        receipt = _read(trace_dir / "receipt.json")
        receipt["trace_sha256"] = sha(trace_dir / "trace.json")
        (trace_dir / "receipt.json").write_bytes(canonical(receipt) + b"\n")
        replay = verify_replay(trace_dir)
        unchanged()
        report = dict(work_package="IEMOCAP-AUDIO-TRACE-001", status="verified_registered_audio_trace",
            schema_version=2, classes=CLASSES, dataset="iemocap", protocol_id=PROTOCOL,
            fold=fold, partition=partition, sample_id=sample_id, parent_binding=binding,
            precision=precision, device=replay["trace"]["device"],
            origin=trace["context"]["origin"], synthetic=synthetic, parent_identity_verified=True,
            actual_real_trained_parent=not synthetic, input_modalities=["audio"], eligible_as_paired_AV_parent=False,
            AV_alignment_verified=False, target_speaker_ROI_verified=False,
            explanation_faithfulness_verified=False, fit_or_test_performed=False,
            trace_directory="trace", trace_sha256=sha(trace_dir / "trace.json"),
            prepared_locator=case["prepared_locator"], protocol_paths=case["protocol_paths"],
            protocol_paths_sha256=case["protocol_paths_sha256"], prepared_locator_sha256=case["prepared_locator_sha256"],
            identities=case["identities"], elapsed_seconds=time.monotonic() - started)
        report.update(model_loading_override=loading_override, execution_source_sha256=execution_sources,
                      parent_completion_contract=completion)
        report["trace_files_sha256"] = {name: sha(trace_dir / name) for name in ("trace.json", "receipt.json", "tensors.npz")}
        _write(directory / "report.json", report)
        paths = [directory / "execution_claim.json", directory / "report.json"] + sorted(trace_dir.iterdir()) + evidence_paths
        _write(directory / "manifest.json", dict(files=[dict(path=p.relative_to(directory).as_posix(),
            bytes=p.stat().st_size, sha256=sha(p)) for p in paths if p.is_file()]))
        verified = verify_iemocap_audio(directory)
        unchanged()
        return verified
    except BaseException as error:
        _write(directory / "failure.json", dict(error_type=type(error).__name__, message=str(error),
                                               retry_same_directory_allowed=False))
        raise


def verify_iemocap_audio(directory):
    """Read the sealed adapter execution evidence; do not reload current parents.

    This verifies saved binding/trace identities and exact bytes only. External
    checkpoint, source WAV, prepared NPZ and protocol files are not reopened.
    A failed/incomplete adapter is rejected even if its raw trace is readable.
    """
    directory = Path(directory)
    if (directory / "failure.json").exists():
        raise ValueError("Failed IEMOCAP adapter cannot be verified")
    expected = {"execution_claim.json", "report.json", "trace/trace.json", "trace/receipt.json", "trace/tensors.npz",
                "parent_evidence/operation_terminal.json", "parent_evidence/validation_result.json"}
    if (directory / "manifest.json").is_symlink():
        raise ValueError("Linked IEMOCAP adapter manifest refused")
    manifest_sha = sha(directory / "manifest.json")
    manifest = _read(directory / "manifest.json")
    if len(manifest["files"]) != len(expected) or {item["path"] for item in manifest["files"]} != expected:
        raise ValueError("Incomplete or redirected IEMOCAP adapter bundle")
    hashes = {}
    for item in manifest["files"]:
        path = directory / item["path"]
        if path.is_symlink() or (path.parent != directory and path.parent.is_symlink()):
            raise ValueError("Linked IEMOCAP evidence refused")
        digest = sha(path)
        if digest != item["sha256"] or path.stat().st_size != item["bytes"]:
            raise ValueError("IEMOCAP adapter evidence bytes changed")
        hashes[item["path"]] = digest
    claim, report = _read(directory / "execution_claim.json"), _read(directory / "report.json")
    replay = verify_replay(directory / "trace")
    trace, context = replay["trace"], replay["trace"]["context"]
    binding = claim["parent_binding"]
    synthetic = claim["synthetic"]
    origin = "verified_synthetic_registered_parent" if synthetic else "verified_registered_parent"
    if (type(synthetic) is not bool or binding.get("synthetic") is not synthetic
            or report.get("synthetic") is not synthetic or report.get("actual_real_trained_parent") is not (not synthetic)
            or report.get("status") != "verified_registered_audio_trace"
            or report.get("parent_binding") != binding or context.get("parent_binding") != binding
            or report.get("origin") != origin or context.get("origin") != origin
            or trace.get("parent_identity_verified") is not True or report.get("parent_identity_verified") is not True
            or trace.get("schema_version") != 2 or trace.get("class_contract") != IEMOCAP_AUDIO_ONLY_CONTRACT
            or trace.get("classes") != CLASSES or report.get("classes") != CLASSES
            or trace.get("branch") != "audio" or trace.get("variant") != "a0"
            or binding.get("dataset") != "iemocap" or binding.get("classes") != CLASSES
            or binding.get("protocol") != PROTOCOL or binding.get("experiment_id") != "IEMO4-A000"
            or binding.get("seed") != 2026 or context.get("seed") != 2026
            or any(item.get("dataset") != "iemocap" or item.get("protocol_id") != PROTOCOL
                   or item.get("input_modalities") != ["audio"] or item.get("eligible_as_paired_AV_parent") is not False
                   for item in (report, context))
            or claim.get("input_modalities") != ["audio"] or claim.get("protocol_id") != PROTOCOL
            or claim.get("eligible_as_paired_AV_parent") is not False or binding.get("eligible_as_paired_AV_parent") is not False):
        raise ValueError("Saved IEMOCAP parent/synthetic/standalone contract differs")
    if (claim["partition"] not in {"train", "val"} or report.get("partition") != claim["partition"]
            or context.get("partition") != claim["partition"] or report.get("fold") != claim["fold"]
            or context.get("fold") != claim["fold"] or binding.get("fold") != claim["fold"]
            or report.get("sample_id") != claim["sample_id"] or context.get("sample_ids") != [claim["sample_id"]]
            or report.get("precision") != claim["precision"] or trace["precision"] != claim["precision"]
            or report.get("device") != trace["device"]):
        raise ValueError("Saved IEMOCAP sample/fold/partition/execution identity differs")
    required_hashes = ("manifest_sha256", "split_sha256", "checkpoint_sha256", "config_sha256", "validation_job_sha256",
                       "operation_terminal_sha256", "validation_result_sha256")
    if (any(not _hash(binding.get(key)) for key in required_hashes)
            or not isinstance(binding.get("run_id"), str)
            or re.fullmatch("[A-Za-z0-9_-]{1,100}", binding["run_id"]) is None
            or claim["expected_manifest_sha256"] != binding["manifest_sha256"]
            or claim["expected_split_sha256"] != binding["split_sha256"]
            or context.get("parent_validation_run_binding_sha256") != binding["validation_job_sha256"]
            or any(report["identities"].get(key) != binding[key] or context.get(key) != binding[key]
                   for key in ("manifest_sha256", "split_sha256"))):
        raise ValueError("Saved IEMOCAP protocol/checkpoint/run hashes differ")
    if not synthetic and (binding["manifest_sha256"] != REAL_MANIFEST_SHA256 or binding["split_sha256"] != REAL_SPLIT_SHA256):
        raise ValueError("Real IEMOCAP binding must retain original Full5531 protocol hashes")
    for name, key in (("operation_terminal.json", "operation_terminal_sha256"), ("validation_result.json", "validation_result_sha256")):
        if hashes["parent_evidence/" + name] != binding[key]:
            raise ValueError("Frozen completion evidence differs from original parent binding")
    completion = report.get("parent_completion_contract")
    if not isinstance(completion, dict) or completion != context.get("parent_completion_contract"):
        raise ValueError("Saved parent completion contract differs")
    _completion_contract(binding, _read(directory / "parent_evidence/operation_terminal.json"),
                         _read(directory / "parent_evidence/validation_result.json"), completion)
    sources = claim["execution_source_sha256"]
    if (set(sources) != {"models", "datasets", "adapter", "trace_recorder"} or any(not _hash(value) for value in sources.values())
            or sources != report.get("execution_source_sha256") or sources != context.get("execution_source_sha256")
            or claim["source_sha256"] != sources["adapter"] or context.get("adapter_source_sha256") != sources["adapter"]
            or context.get("model_source_sha256") != sources["models"] or context.get("dataset_source_sha256") != sources["datasets"]
            or trace["source_sha256"] != sources["trace_recorder"]
            or context.get("successful_adapter_completion_required") is not True):
        raise ValueError("Saved IEMOCAP execution source identities differ")
    for field in ("protocol_paths", "prepared_locator"):
        value = report[field]
        digest = hashlib.sha256(canonical(value)).hexdigest()
        if value != context.get(field) or report.get(field + "_sha256") != digest or context.get(field + "_sha256") != digest:
            raise ValueError("Saved original protocol paths or explicit locator differ")
    requested_locator = claim["prepared_locator"]
    expected_locator = (requested_locator if requested_locator is not None else dict(sample_id=claim["sample_id"],
        prepared_path=context["protocol_paths"]["prepared_path"], source_audio_path=context["protocol_paths"]["source_audio_path"]))
    if (context["prepared_locator"] != expected_locator or context["prepared_locator"].get("sample_id") != claim["sample_id"]
            or report["model_loading_override"] != context.get("model_loading_override")
            or report["model_loading_override"].get("local_files_only") is not True):
        raise ValueError("Saved explicit locator or offline loading override differs")
    trace_hashes = {name: hashes["trace/" + name] for name in ("trace.json", "receipt.json", "tensors.npz")}
    if report.get("trace_files_sha256") != trace_hashes or report["trace_sha256"] != trace_hashes["trace.json"]:
        raise ValueError("Saved IEMOCAP report/trace three-file binding differs")
    if sha(directory / "manifest.json") != manifest_sha or any(sha(directory / name) != digest for name, digest in hashes.items()):
        raise ValueError("IEMOCAP adapter bytes changed during readback")
    return dict(adapter_report=report, verification_scope="sealed_execution_evidence_not_current_parent_reload", **replay)
