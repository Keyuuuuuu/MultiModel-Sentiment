"""Explicitly untrained, original B16-geometry TWO-FRAME synthetic tool fixture.

Only generate_native_geometry_fixture imports a tensor runtime. It constructs
one random CPU backbone/branch, saves one standard selection-format payload and
never trains, evaluates, deserializes or forwards a model. Compatibility metric,
ROI and run-status literals are prominently marked unobserved synthetic values.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
import time
import zipfile

from .visual_v0_checkpoint_contract import MODEL_CONFIG
from .visual_v0_mmap_contract import REAL_ARCHITECTURE, REAL_MODE, POSITION_NAME, POSITION_SHA256, state_shape_summary
from .visual_v0_native_two_frame_scope_contract import LUT_SOURCE, LUT_SHA256, REQUIRED_SOURCES, validate_native_geometry_run_id
from .visual_v0_parent_contract import scope_flags as parent_scope_flags, validate_visual_v0_parent_spec
from .visual_v0_parent_files import REVIEWED_SOURCES, PROTOCOL

CASE_ORIGIN = 'synthetic_untrained_native_B16_T2_geometry_tool_fixture'
CLASSES = ['ang', 'hap', 'neu', 'sad']
SELECTED_SAMPLE = 'SYNTHETIC_B16_T2_Session3_hap_000'
WORK_PACKAGE = 'VISUAL-V0-SYNTHETIC-NATIVE-TWO-FRAME-GEOMETRY-FIXTURE-001'


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_native_geometry_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _hex(value):
    return type(value) is str and len(value) == 64 and all(item in '0123456789abcdef' for item in value)


def _markers():
    return dict(case_origin=CASE_ORIGIN, synthetic_untrained=True, actual_optimizer_steps=0, actual_evaluation_calls=0, synthetic_input_family='new_distinct_RGB_T2_two_valid_frames')


def build_native_geometry_config():
    # Exact original V001 settings are schema values, not a trained-run claim.
    return dict(schema_version=1, experiment_name='IEMO4-V001', dataset='iemocap', seed=2026,
        model=dict(MODEL_CONFIG), training=dict(batch_size=8, accumulation_steps=4, epochs=20,
            patience=5, num_workers=0, backbone_lr=5e-6, head_lr=.0001, layer_mix_lr=.001,
            weight_decay=.001, warmup_fraction=.1, label_smoothing=.1, gradient_clip=1.,
            precision='bf16', selection_metric='uar', cache_visual_features=True))


def build_native_geometry_metrics(*, multiplier=1):
    """Declared chance-level arithmetic CM; no predictions or loss were evaluated."""
    _require(type(multiplier) is int and multiplier in (1, 3), 'Only four-val or twelve-train symbolic support sizes required')
    matrix = [[multiplier, 0, 0, 0] for _ in range(4)]
    return dict(n=4 * multiplier, wa=.25, uar=.25, macro_f1=.1,
        precision=[.25, 0., 0., 0.], recall=[1., 0., 0., 0.], f1=[.4, 0., 0., 0.],
        support=[multiplier] * 4, confusion_matrix=matrix, loss=1.)


def native_geometry_cases():
    return [dict(sample_id=f'SYNTHETIC_B16_T2_Session{session}_{name}_000', session=f'Session{session}', label=label,
        label_name=name) for session in range(1, 6) for label, name in enumerate(CLASSES)]


def native_geometry_preparation(sample_id):
    _require(sample_id in {row['sample_id'] for row in native_geometry_cases()}, 'An exact new synthetic cohort ID is required')
    return dict(sample_id=sample_id, crop_start_s=0., crop_duration_s=1., audio_source_start_s=0.,
        video_source_start_s=10., audio_source_rate=16000, audio_source_channels=1,
        audio_original_duration_s=1., video_original_duration_s=100., video_fps=25.,
        timestamp_source='frame_index/fps; constant-frame-rate assumption requires source audit',
        video_offset=dict(video_offset_s=0., reason='synthetic recipe placeholder; no source media exists'),
        target_roi_normalized=[0., 0., 1., 1.], target_identity_source='manually_confirmed_roi',
        face_model_sha256=None, normalization='none; raw amplitude retained', temporal_policy='fixed_center_shared_window',
        crop_policy='clip_union_square_margin_1.15_target_clipped_replicate_letterbox')


def _npy(dtype, shape, payload):
    header = repr(dict(descr=dtype, fortran_order=False, shape=tuple(shape))).encode('latin1')
    header += b' ' * ((-10 - len(header) - 1) % 64) + b'\n'
    return b'\x93NUMPY\x01\x00' + struct.pack('<H', len(header)) + header + payload


def native_geometry_npz_members(sample_id):
    case = next((row for row in native_geometry_cases() if row['sample_id'] == sample_id), None)
    _require(case is not None, 'Exact synthetic cohort ID required')
    preparation = native_geometry_preparation(sample_id)
    session = int(case['session'][-1])
    rgb = bytes((pixel + 17 * channel + 23 * session + 31 * case['label'] + 97 * frame) % 256
        for frame in range(2) for pixel in range(224 * 224) for channel in range(3))
    metadata = canonical_native_geometry_json(preparation).decode('utf-8')
    return {
        'audio.npy': _npy('<f4', [16000], bytes(16000 * 4)),
        'sample_rate.npy': _npy('<i4', [], struct.pack('<i', 16000)),
        'metadata_json.npy': _npy('<U' + str(len(metadata)), [], metadata.encode('utf-32-le')),
        'frames.npy': _npy('|u1', [2, 224, 224, 3], rgb),
        'frame_mask.npy': _npy('|b1', [2], b'\x01\x01'),
        'frame_times_s.npy': _npy('<f4', [2], struct.pack('<2f', 262 / 25 - 10, 272 / 25 - 10)),
        'frame_indices.npy': _npy('<i8', [2], struct.pack('<2q', 262, 272)),
        'face_boxes_xyxy.npy': _npy('<f4', [2, 4], struct.pack('<8f', 10., 10., 210., 210., 10., 10., 210., 210.)),
        'crop_box_xyxy.npy': _npy('<i4', [4], struct.pack('<4i', 0, 0, 224, 224)),
    }


def build_native_geometry_declarations(run_id, *, prepared_records):
    """Pure original-format metadata from twenty separately bound synthetic NPZs."""
    validate_native_geometry_run_id(run_id)
    _require(type(prepared_records) is list and len(prepared_records) == 20, 'Twenty explicit new prepared-file bindings required')
    by_id = {}
    for row in prepared_records:
        _require(type(row) is dict and set(row) == {'sample_id', 'prepared_path', 'prepared_sha256', 'prepared_bytes', 'preparation', 'num_frames'}
            and row['sample_id'] not in by_id and type(row['prepared_path']) is str
            and row['prepared_path'].replace('\\', '/').rsplit('/', 1)[-1] == row['sample_id'] + '.npz'
            and _hex(row['prepared_sha256']) and type(row['prepared_bytes']) is int and 0 < row['prepared_bytes'] <= 32 * 1024**2
            and type(row['num_frames']) is int and row['num_frames'] == 2,
            'Exact T2 sample-bound synthetic prepared descriptors required')
        _require(canonical_native_geometry_json(row['preparation']) == canonical_native_geometry_json(native_geometry_preparation(row['sample_id'])),
            'Synthetic preparation must preserve exact original-format placeholders')
        by_id[row['sample_id']] = row
    _require(set(by_id) == {case['sample_id'] for case in native_geometry_cases()}, 'Synthetic cohort IDs differ')
    records = []
    for case in native_geometry_cases():
        session = case['session']
        records.append(dict(sample_id=case['sample_id'], dataset='iemocap', label=case['label'], label_name=case['label_name'],
            speaker='SYNTHETIC_' + session + '_F', session=session, group_id=session, dialog_id='SYNTHETIC_dialog_' + session,
            input_modalities=['visual'], **{key: by_id[case['sample_id']][key] for key in ('prepared_path', 'prepared_sha256', 'prepared_bytes', 'preparation', 'num_frames')},
            **_markers()))
    manifest_raw = b''.join(canonical_native_geometry_json(row) + b'\n' for row in records)
    folds = []
    for index in range(5):
        test, val = f'Session{index + 1}', f'Session{(index + 1) % 5 + 1}'
        fold = dict(fold=index, train=[], val=[], test=[])
        for row in records:
            partition = 'test' if row['session'] == test else 'val' if row['session'] == val else 'train'
            fold[partition].append(row['sample_id'])
        fold['group_assignments'] = {part: sorted({row['session'] for row in records if row['sample_id'] in set(fold[part])})
            for part in ('train', 'val', 'test')}
        folds.append(fold)
    splits = dict(schema_version=1, dataset='iemocap', protocol=PROTOCOL, seed=2026, classes=list(CLASSES),
        manifest_sha256=_sha(manifest_raw), input_modalities=['visual'], folds=folds,
        selection_policy='synthetic fixture first strict maximum; no training or model evaluation occurred', **_markers())
    split_raw = canonical_native_geometry_json(splits) + b'\n'
    config = build_native_geometry_config()
    metadata = dict(config=config, manifest_sha256=_sha(manifest_raw), split_sha256=_sha(split_raw), fold=0,
        classes=list(CLASSES), environment=dict(source_sha256=dict(REVIEWED_SOURCES), context='synthetic generator only, not a training environment'),
        initialization=dict(kind='synthetic_random_CPU_initialization_no_pretrained_weights', seed=2026),
        protocol=PROTOCOL, group_assignments=folds[0]['group_assignments'], train_samples=12, val_samples=4,
        training_metric_mode='generated arithmetic fixture declarations; no optimization or augmentation executed',
        validation_metric_mode='generated arithmetic fixture declarations; no predictions or loss evaluated',
        actual_training_epochs=0, generated_epoch_declarations=6, metrics_are_unobserved_fixture_values=True,
        pretrained_weights_loaded=False, **_markers())
    epochs = [dict(epoch=index, train=build_native_geometry_metrics(multiplier=3), val=build_native_geometry_metrics(),
        seconds=0., lr=[.0001], selected=index == 1, declaration_only=True, **_markers()) for index in range(1, 7)]
    status = dict(stage='run_training', status='completed', started_at_utc='1970-01-01T00:00:00+00:00',
        finished_at_utc='1970-01-01T00:00:00+00:00', stage_status_and_UTC_times_are_unobserved_schema_placeholders=True, **_markers())
    return dict(case_origin=CASE_ORIGIN, config=config, records=records, splits=splits,
        metadata=metadata, epochs=epochs, run_status=status, selected_val_metrics=build_native_geometry_metrics())


def build_native_geometry_fit_summary(checkpoint_sha256):
    _require(_hex(checkpoint_sha256), 'Saved synthetic checkpoint SHA is required after serialization')
    return dict(best_epoch=1, selection_metric='uar', best_validation_value=.25, epochs_completed=6,
        test_evaluated=False, checkpoint_sha256=checkpoint_sha256, peak_cuda_memory_bytes=None,
        declared_first_maximum_and_early_stop_only=True, actual_training_epochs=0, generated_epoch_declarations=6, **_markers())


def _linked(path):
    return path.is_symlink() or bool(getattr(path, 'is_junction', lambda: False)())


def _stream_hash(path, deadline, maximum=512 * 1024**2):
    _require(path.is_file() and not _linked(path) and 0 < path.stat().st_size <= maximum, 'Bounded regular generated file required')
    before = path.stat()
    identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
    digest, count = hashlib.sha256(), 0
    with path.open('rb') as stream:
        for raw in iter(lambda: stream.read(1024**2), b''):
            deadline(); count += len(raw); _require(count <= maximum, 'Generated file exceeded bound'); digest.update(raw)
    after = path.stat()
    _require((after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) == identity and count == before.st_size,
        'Generated file identity changed while streamed')
    return dict(bytes=count, sha256=digest.hexdigest())


def _write(path, value):
    raw = canonical_native_geometry_json(value) + b'\n'
    with path.open('xb') as stream:
        stream.write(raw)


def generate_native_geometry_fixture(new_directory, *, run_id, max_seconds=90):
    """One separately admitted random full-geometry CPU construction/save, 0F0B."""
    validate_native_geometry_run_id(run_id)
    _require(type(max_seconds) in (int, float) and math.isfinite(max_seconds) and 0 < max_seconds <= 120, 'Finite generator deadline required')
    root = Path(__file__).resolve().parents[2]
    directory = Path(new_directory).absolute()
    _require(not directory.exists() and directory.parent.is_dir() and not _linked(directory)
        and not any(_linked(parent) for parent in directory.parents)
        and directory.resolve().is_relative_to((root / 'artifacts/interpretability').resolve()), 'Exclusive independent synthetic output required')
    directory.mkdir(exist_ok=False)
    started = time.monotonic()
    phase = 'synthetic_file_preparation'
    ledger = dict(CPU_backbone_attempted=0, CPU_backbone_completed=0, CPU_branch_attempted=0,
        CPU_branch_completed=0, checkpoint_save_attempted=0, checkpoint_save_completed=0)
    def deadline():
        if time.monotonic() - started > max_seconds:
            raise TimeoutError('Native-geometry generator cooperative deadline exceeded')
    try:
        from .visual_v0_mmap_parent import _runtime, _rng, _checked_state
        from .visual_v0_rgb_export import export_visual_v0_rgb
        sources = {name: _stream_hash(root / name, deadline, 1024**2) for name in REQUIRED_SOURCES}
        _require(sources[LUT_SOURCE]['sha256'] == LUT_SHA256, 'Fixed prior runtime LUT input differs')
        run_root = directory / 'run' / run_id
        run_root.mkdir(parents=True, exist_ok=False)
        protocol_root, source_root, prepared_root, bundle = (directory / name for name in ('protocol', 'sources', 'prepared', 'bundle'))
        for path in (protocol_root, source_root, prepared_root, bundle):
            path.mkdir(exist_ok=False)
        for basename, expected in REVIEWED_SOURCES.items():
            original = root / 'src/avemotion' / basename
            raw = original.read_bytes()
            _require(_sha(raw) == expected, 'Original reviewed public source differs')
            with (source_root / basename).open('xb') as stream:
                stream.write(raw)
        prepared_records = []
        for case in native_geometry_cases():
            deadline()
            path = prepared_root / (case['sample_id'] + '.npz')
            with zipfile.ZipFile(path, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
                for key, value in native_geometry_npz_members(case['sample_id']).items():
                    archive.writestr(key, value)
            fixed = _stream_hash(path, deadline, 32 * 1024**2)
            prepared_records.append(dict(sample_id=case['sample_id'], prepared_path=str(path),
                prepared_sha256=fixed['sha256'], prepared_bytes=fixed['bytes'],
                preparation=native_geometry_preparation(case['sample_id']), num_frames=2))
        declarations = build_native_geometry_declarations(run_id, prepared_records=prepared_records)
        with (protocol_root / 'manifest.jsonl').open('xb') as stream:
            for row in declarations['records']:
                stream.write(canonical_native_geometry_json(row) + b'\n')
        _write(protocol_root / 'splits.json', declarations['splits'])
        _write(run_root / 'config.json', declarations['config'])
        _write(run_root / 'run_status.json', declarations['run_status'])
        with (run_root / 'epochs.jsonl').open('xb') as stream:
            for row in declarations['epochs']:
                stream.write(canonical_native_geometry_json(row) + b'\n')
        architecture_path = bundle / 'architecture.json'
        _write(architecture_path, REAL_ARCHITECTURE)
        phase = 'reviewed_lazy_runtime_import'
        runtime = _runtime()
        torch, np, CLIPVisionConfig, CLIPVisionModel, model_source = runtime
        from .input_attribution import model_state_sha256, model_buffers_sha256
        before = _rng(torch, np)
        phase = 'random_CPU_construction_and_save'
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2026)
            configuration = CLIPVisionConfig.from_dict(dict(REAL_ARCHITECTURE))
            configuration._attn_implementation = 'eager'
            with torch.device('cpu'):
                ledger['CPU_backbone_attempted'] += 1
                backbone = CLIPVisionModel(configuration)
                ledger['CPU_backbone_completed'] += 1
                ledger['CPU_branch_attempted'] += 1
                model = model_source.VisualBranch(dict(declarations['config']['model']), 4, backbone=backbone)
                ledger['CPU_branch_completed'] += 1
            model.requires_grad_(False).eval()
            state = model.state_dict()
            _checked_state(state, dict(configuration=REAL_ARCHITECTURE), REAL_MODE, torch, deadline)
            _require(state_shape_summary(REAL_ARCHITECTURE, mode=REAL_MODE) ==
                dict(state_tensor_count=203, total_numel=85804036, total_bytes=343216144), 'Full B16 symbolic state geometry differs')
            position = dict(model.named_buffers())[POSITION_NAME]
            position_raw = position.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            _require(position.dtype == torch.int64 and list(position.shape) == [1, 197]
                and _sha(position_raw) == POSITION_SHA256 and POSITION_NAME not in state, 'Original CPU nonpersistent positions197 differ')
            generated_state_sha256 = model_state_sha256(model, deadline)
            generated_buffers_sha256 = model_buffers_sha256(model, deadline)
            declarations['metadata']['generated_initial_state_sha256'] = generated_state_sha256
            declarations['metadata']['generated_nonpersistent_buffers_sha256'] = generated_buffers_sha256
            _write(run_root / 'metadata.json', declarations['metadata'])
            checkpoint = run_root / 'synthetic_selection.pt'
            with checkpoint.open('xb') as stream:
                ledger['checkpoint_save_attempted'] += 1
                torch.save(dict(state_dict=state, metadata=declarations['metadata'], epoch=1,
                    val_metrics=declarations['selected_val_metrics']), stream)
                ledger['checkpoint_save_completed'] += 1
            del state, model, backbone, configuration
        after = _rng(torch, np)
        _require(before == after and all(value == 1 for value in ledger.values()), 'RNG drift or extra construction/save work detected')
        phase = 'bind_saved_synthetic_payload_and_export'
        checkpoint_fixed = _stream_hash(checkpoint, deadline)
        fit = build_native_geometry_fit_summary(checkpoint_fixed['sha256'])
        _write(run_root / 'fit_summary.json', fit)
        (run_root / 'best_validation').mkdir(exist_ok=False)
        _write(run_root / 'best_validation/metrics.json', dict(fold=0, epoch=1, classes=list(CLASSES),
            metrics=declarations['selected_val_metrics'], **_markers()))
        role_files = dict(configuration=('run', 'config.json'), training_metadata=('run', 'metadata.json'),
            fit_summary=('run', 'fit_summary.json'), run_status=('run', 'run_status.json'), epochs=('run', 'epochs.jsonl'),
            checkpoint=('run', 'synthetic_selection.pt'), manifest=('protocol', 'manifest.jsonl'), splits=('protocol', 'splits.json'),
            model_source=('sources', 'models.py'), dataset_source=('sources', 'datasets.py'), train_source=('sources', 'train.py'),
            prepared_npz=('prepared', SELECTED_SAMPLE + '.npz'))
        roots = dict(run=run_root, protocol=protocol_root, sources=source_root, prepared=prepared_root)
        artifacts = {}
        for role, (kind, relative) in role_files.items():
            fixed = checkpoint_fixed if role == 'checkpoint' else _stream_hash(roots[kind] / relative, deadline)
            artifacts[role] = dict(root=kind, path=relative, **fixed)
        spec = dict(schema_version=1, work_package='VISUAL-V0-PARENT-EVIDENCE-001',
            parent=dict(dataset='iemocap', experiment_id='IEMO4-V001', run_id=run_id, fold=0, seed=2026,
                classes=list(CLASSES), protocol_id=PROTOCOL), sample=dict(sample_id=SELECTED_SAMPLE, partition='train'),
            artifacts=artifacts, analysis_view=dict(mode='fixed_analysis_eval_no_flip', precision='fp32',
                historical_training_step_replayed=False, feature_cache_accepted_as_RGB=False), scope=parent_scope_flags())
        spec = validate_visual_v0_parent_spec(spec)
        spec_path = bundle / 'parent_spec.json'
        _write(spec_path, spec)
        selected = next(row for row in prepared_records if row['sample_id'] == SELECTED_SAMPLE)
        exported = export_visual_v0_rgb(selected['prepared_path'], root / LUT_SOURCE, bundle / 'RGB_export',
            expected_prepared_sha256=selected['prepared_sha256'], expected_prepared_bytes=selected['prepared_bytes'],
            expected_lut_sha256=LUT_SHA256, sample_id=SELECTED_SAMPLE, partition='train', origin='synthetic_fixture',
            label_index=1, expected_preparation=selected['preparation'], expected_num_frames=2,
            max_seconds=min(30., max_seconds - (time.monotonic() - started)))
        origin = dict(schema_version=1, case_origin=CASE_ORIGIN, synthetic_untrained=True,
            actual_optimizer_steps=0, actual_training_epochs=0, actual_evaluation_calls=0,
            actual_neural_model_forwards=0, actual_input_backwards=0,
            source_media_exists=False, people_or_ROI_observed=False, source_ROI_identity_verified=False,
            physical_or_global_AV_verified=False, original_IEMOCAP_data_or_results=False,
            run_id_is_only_explicit_synthetic_tool_naming=run_id,
            schema_literals_not_observed=['dataset_iemocap', 'experiment_IEMO4_V001', 'Session_names', 'class_names',
                'run_training_completed', '1970_UTC_times', 'six_epoch_rows', 'train_and_val_metric_values',
                'manually_confirmed_roi', 'source_video_metadata', 'face_boxes'],
            synthetic_input_family='new_distinct_RGB_T2_two_valid_frames', original_T1_case_replayed=False,
            compatibility_metric_semantics='declared_arithmetic_chance_CM_not_model_predictions_or_losses',
            checkpoint_semantics='random_untrained_standard_selection_payload_not_resume_or_trained_parent',
            artifact_role_bindings=artifacts, trained_parent_bound=False, real_visual_numeric_admission=False)
        _write(directory / 'origin_manifest.json', origin)
        _require(_stream_hash(checkpoint, deadline) == checkpoint_fixed, 'Generated checkpoint changed after serialization')
        _require({name: _stream_hash(root / name, deadline, 1024**2) for name in REQUIRED_SOURCES} == sources,
            'Frozen generator input/source bytes changed')
        counts = dict(CPU_backbone_constructions=1, CPU_branch_constructions=1, checkpoint_saves=1,
            checkpoint_loads=0, meta_constructions=0, forward_attempts=0, input_backward_calls=0)
        report = dict(schema_version=1, work_package=WORK_PACKAGE, status='untrained_native_B16_T2_geometry_fixture_generated_not_research_results',
            case_origin=CASE_ORIGIN, synthetic_untrained=True, run_id=run_id,
            operation_counts=counts, actual_dispatch_and_completion_ledger=ledger,
            actual_optimizer_steps=0, actual_training_epochs=0, actual_evaluation_calls=0,
            generated_epoch_declarations=6, generated_NPZ_files=20, selected_sample_id=SELECTED_SAMPLE,
            selected_frame_count=2, selected_valid_frame_count=2, selected_label_index=1,
            roots={key: str(path.resolve()) for key, path in roots.items()}, bundle_root=str(bundle.resolve()),
            parent_spec_path=str(spec_path.resolve()), parent_spec_file_binding=_stream_hash(spec_path, deadline, 128 * 1024),
            architecture_path=str(architecture_path.resolve()), architecture_file_binding=_stream_hash(architecture_path, deadline, 65536),
            checkpoint_binding=checkpoint_fixed, state_geometry=state_shape_summary(REAL_ARCHITECTURE, mode=REAL_MODE),
            generated_initial_state_sha256=generated_state_sha256,
            generated_nonpersistent_buffers_sha256=generated_buffers_sha256,
            nonpersistent_position_ids=dict(dtype='torch.int64', shape=[1, 197], sha256=POSITION_SHA256),
            RGB_export=exported, frozen_LUT_sha256=LUT_SHA256, Dataset_or_old_probe_calls=0,
            RNG_before=before, RNG_after=after, RNG_preserved=True,
            source_bindings=sources, pretrained_weights_loaded=False, network_or_HF_cache_actions=False,
            trained_parent_bound=False, real_visual_numeric_admission=False, resource_capacity_authenticated=False,
            generator_peak_transferred_to_forward_capacity=False, source_ROI_identity_verified=False,
            physical_or_global_AV_verified=False, execution_authorized=False,
            elapsed_seconds=time.monotonic() - started, max_seconds=max_seconds)
        _write(directory / 'generation_report.json', report)
        members = {}
        for path in sorted(directory.rglob('*')):
            if path.is_file():
                members[path.relative_to(directory).as_posix()] = _stream_hash(path, deadline)
        _require(sum(row['bytes'] for row in members.values()) + 65536 <= 512 * 1024**2, 'Finite generator output bound exceeded')
        deadline()
        _write(directory / 'manifest.json', dict(schema_version=1, files=members))
        return dict(status=report['status'], case_origin=CASE_ORIGIN,
            manifest_sha256=_stream_hash(directory / 'manifest.json', deadline, 65536)['sha256'],
            operation_counts=counts, roots=report['roots'], bundle_root=report['bundle_root'],
            parent_spec_file_binding=report['parent_spec_file_binding'], architecture_file_binding=report['architecture_file_binding'],
            generated_initial_state_sha256=generated_state_sha256,
            generated_nonpersistent_buffers_sha256=generated_buffers_sha256,
            RGB_export_manifest_sha256=exported['manifest_sha256'], synthetic_untrained=True,
            actual_optimizer_steps=0, actual_evaluation_calls=0, trained_parent_bound=False,
            real_visual_numeric_admission=False, resource_capacity_authenticated=False)
    except Exception as error:
        marker = directory / 'manifest.json'
        if marker.exists():
            marker.rename(directory / 'incomplete_manifest.json')
        _write(directory / 'failure.json', dict(schema_version=1, case_origin=CASE_ORIGIN,
            status='failed_incomplete_untrained_T2_geometry_generation', phase=phase,
            error_type=type(error).__name__, error=str(error), actual_dispatch_and_completion_ledger=ledger,
            actual_optimizer_steps=0, actual_evaluation_calls=0, checkpoint_loads=0, meta_constructions=0,
            forward_attempts=0, input_backward_calls=0, same_request_automatic_retry_allowed=False,
            trained_parent_bound=False, real_visual_numeric_admission=False))
        raise
