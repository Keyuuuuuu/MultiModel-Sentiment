"""Offline CLIP V0 private-mmap/meta/strict-assign mechanism.

Imports are stdlib-only until an explicit heavy API is called by a separately
admitted CPU worker. No network, pretrained loader, forward, optimizer or
training entry point exists. The tiny fixture has its own non-real mode.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import time

from .visual_v0_mmap_contract import (
    INSTALLED_SOURCES, MODEL_SOURCE_SHA256, POSITION_NAME, REAL_MODE, SOURCE_NAMES,
    TINY_ARCHITECTURE, TINY_MODE, TORCH_VERSION, TRANSFORMERS_VERSION, WORK_PACKAGE,
    canonical_mmap_json, expected_state_shapes, materializer_scope,
    private_mmap_declaration, state_shape_summary, validate_clip_vision_architecture,
    validate_materializer_report,
)


def _require(value, message):
    if not value:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _hex(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _linked(path):
    return path.is_symlink() or bool(getattr(path, 'is_junction', lambda: False)())


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _hash_pinned(path, *, expected_sha256, expected_bytes, maximum, deadline):
    _require(_hex(expected_sha256) and type(expected_bytes) is int and 0 < expected_bytes <= maximum,
        'Explicit bounded external file SHA/size required')
    path = Path(path).absolute()
    _require(path.is_file() and not _linked(path) and not any(_linked(parent) for parent in path.parents),
        'Regular unlinked pinned architecture/checkpoint required')
    before = _identity(path.stat())
    _require(before[2] == expected_bytes, 'Pinned file size differs')
    with path.open('rb') as stream:
        opened = _identity(os.fstat(stream.fileno()))
        _require(opened[:4] == before[:4], 'Pinned file changed before open')
        digest = hashlib.sha256()
        count = 0
        while True:
            deadline()
            raw = stream.read(1024 * 1024)
            if not raw:
                break
            count += len(raw)
            _require(count <= expected_bytes, 'Pinned file grew during hash')
            digest.update(raw)
        _require(_identity(os.fstat(stream.fileno())) == opened, 'Pinned stream changed during hash')
    _require(count == expected_bytes and digest.hexdigest() == expected_sha256
        and path.is_file() and not _linked(path) and not any(_linked(parent) for parent in path.parents)
        and _identity(path.stat()) == before, 'Pinned file bytes or identity differ')
    return path, before


def _json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, 'Duplicate architecture JSON keys refused')
            result[key] = value
        return result

    def constant(_value):
        raise ValueError('Nonfinite architecture JSON refused')

    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
    canonical_mmap_json(value)
    return value


def _architecture_file(path, expected_sha256, expected_bytes, mode, deadline):
    path, before = _hash_pinned(path, expected_sha256=expected_sha256, expected_bytes=expected_bytes,
        maximum=65536, deadline=deadline)
    raw = path.read_bytes()
    _require(len(raw) == expected_bytes and _sha(raw) == expected_sha256 and _identity(path.stat()) == before,
        'Pinned architecture changed after hash')
    value = _json(raw)
    declared = validate_clip_vision_architecture(value, mode=mode)
    vision = value['vision_config'] if declared['json_form'] == 'full_CLIP_config_vision_subconfig' else value
    return dict(declared, sha256=expected_sha256, bytes=expected_bytes), dict(vision)


def _project_pins():
    root = Path(__file__).resolve().parents[2]
    pins = {}
    for name in SOURCE_NAMES:
        path = root / name
        _require(path.is_file() and not _linked(path) and path.stat().st_size <= 1024 * 1024,
            'Reviewed regular project source required')
        pins[name] = _sha(path.read_bytes())
    _require(pins['src/avemotion/models.py'] == MODEL_SOURCE_SHA256, 'Original reviewed VisualBranch source differs')
    return pins


def _runtime():
    # These imports occur only after the caller's separate worker admission.
    import torch
    import transformers
    import numpy as np
    from transformers import CLIPVisionConfig, CLIPVisionModel
    import avemotion.models as model_source

    _require(os.name == 'nt' and torch.serialization.IS_WINDOWS
        and str(torch.__version__) == TORCH_VERSION and str(transformers.__version__) == TRANSFORMERS_VERSION,
        'Reviewed Windows Torch2.10.0+cpu/Transformers4.57.6 runtime required')
    _require(torch.get_num_threads() == 1 and torch.get_default_dtype() == torch.float32,
        'One-thread CPU worker with default FP32 construction required')
    files = dict(torch_serialization_sha256=Path(torch.serialization.__file__),
        torch_module_source_sha256=Path(inspect.getfile(torch.nn.Module)),
        transformers_CLIP_config_source_sha256=Path(inspect.getfile(CLIPVisionConfig)),
        transformers_CLIP_modeling_source_sha256=Path(inspect.getfile(CLIPVisionModel)))
    _require(all(_sha(path.read_bytes()) == INSTALLED_SOURCES[name] for name, path in files.items()),
        'Installed private-mmap/meta/CLIP implementation source differs')
    _require(_sha(Path(model_source.__file__).read_bytes()) == MODEL_SOURCE_SHA256,
        'Imported original VisualBranch implementation differs')
    # On this exact Windows serialization source, torch.load sets shared=False
    # directly. MAP_PRIVATE/MAP_SHARED are None here and are not compared.
    return torch, np, CLIPVisionConfig, CLIPVisionModel, model_source


def _rng(torch, np):
    numpy_state = np.random.get_state()
    digest = hashlib.sha256(str(numpy_state[0]).encode('ascii'))
    digest.update(numpy_state[1].tobytes())
    digest.update(repr(numpy_state[2:]).encode('ascii'))
    return dict(torch_CPU=_sha(bytes(torch.random.get_rng_state().tolist())),
        python=_sha(repr(random.getstate()).encode('ascii')), numpy=digest.hexdigest())


def _load_private(path, expected_sha256, expected_bytes, torch, deadline, *, operation_ledger=None):
    path, before = _hash_pinned(path, expected_sha256=expected_sha256, expected_bytes=expected_bytes,
        maximum=4 * 1024**3, deadline=deadline)
    deadline()
    if operation_ledger is not None:
        operation_ledger['torch_load_dispatch_attempts'] += 1
    payload = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if operation_ledger is not None:
        operation_ledger['torch_load_completed'] += 1
    deadline()
    _require(_identity(path.stat()) == before, 'Mapped checkpoint identity changed during load')
    _hash_pinned(path, expected_sha256=expected_sha256, expected_bytes=expected_bytes,
        maximum=4 * 1024**3, deadline=deadline)
    _require(type(payload) is dict and set(payload) == {'state_dict', 'metadata', 'epoch', 'val_metrics'},
        'Exact selection-weight payload required; optimizer/RNG resume payloads refused')
    return payload


def load_private_mapped_visual_checkpoint(path, *, expected_sha256, expected_bytes):
    """Mechanism only: one pinned weights-only private CPU mmap, no model build."""
    torch, _np, _config, _model, _source = _runtime()
    payload = _load_private(path, expected_sha256, expected_bytes, torch, lambda: None)
    return payload, private_mmap_declaration()


def _checked_state(state, architecture, mode, torch, deadline):
    shapes = expected_state_shapes(architecture['configuration'], mode=mode)
    _require(isinstance(state, dict) and set(state) == set(shapes), 'Complete exact CLIP V0 persistent state names required')
    for name, shape in shapes.items():
        deadline()
        value = state[name]
        _require(isinstance(value, torch.Tensor) and not value.is_meta and value.device.type == 'cpu'
            and value.dtype == torch.float32 and value.layout == torch.strided
            and list(value.shape) == shape and value.is_contiguous() and not value.requires_grad
            and bool(torch.isfinite(value).all()), 'Finite contiguous CPU FP32 checkpoint tensor required: ' + name)
    return shapes


def _assign(state, architecture, model_config, mode, runtime, deadline, *, operation_ledger=None):
    torch, _np, CLIPVisionConfig, CLIPVisionModel, model_source = runtime
    shapes = _checked_state(state, architecture, mode, torch, deadline)
    # Preserve the raw architecture metadata. Only the separate analysis backend
    # is explicitly selected; it is never asserted to reproduce training BF16.
    configuration = CLIPVisionConfig.from_dict(dict(architecture['vision_raw']))
    configuration._attn_implementation = 'eager'
    with torch.device('meta'):
        if operation_ledger is not None:
            operation_ledger['meta_CLIP_backbone_construction_attempts'] += 1
        backbone = CLIPVisionModel(configuration)
        if operation_ledger is not None:
            operation_ledger['meta_CLIP_backbone_constructions_completed'] += 1
            operation_ledger['meta_VisualBranch_construction_attempts'] += 1
        model = model_source.VisualBranch(dict(model_config), 4, backbone=backbone)
        if operation_ledger is not None:
            operation_ledger['meta_VisualBranch_constructions_completed'] += 1
    _require(model.backbone.config._attn_implementation == 'eager'
        and all(value.is_meta for value in model.state_dict().values()), 'CLIP model must be wholly meta before strict assign')
    _require(set(model.state_dict()) == set(shapes), 'Constructed original V0 state topology differs')
    incompatible = model.load_state_dict(state, strict=True, assign=True)
    _require(not incompatible.missing_keys and not incompatible.unexpected_keys, 'Strict trained-state assign must be complete')
    embeddings = model.backbone.vision_model.embeddings
    _require('position_ids' in embeddings._non_persistent_buffers_set
        and embeddings.position_ids.is_meta and tuple(embeddings.position_ids.shape) == (1, 197),
        'Only the expected meta nonpersistent position_ids buffer may need reconstruction')
    embeddings.register_buffer('position_ids', torch.arange(197, device='cpu', dtype=torch.int64).expand((1, -1)), persistent=False)
    model.requires_grad_(False).eval()
    deadline()
    observed = model.state_dict()
    _require(set(observed) == set(state) and POSITION_NAME not in observed, 'Nonpersistent positions must remain outside persistent state')
    rows = []
    for name, shape in shapes.items():
        deadline()
        value, supplied = observed[name], state[name]
        retained = (value.untyped_storage().data_ptr() == supplied.untyped_storage().data_ptr()
            and value.storage_offset() == supplied.storage_offset() and value.stride() == supplied.stride())
        _require(retained and value.device.type == 'cpu' and value.dtype == torch.float32
            and not value.is_meta and bool(torch.isfinite(value).all()), 'Assigned storage/state must be retained without a full weight copy')
        rows.append(dict(name=name, dtype='torch.float32', device='cpu', shape=shape,
            numel=math.prod(shape), bytes=math.prod(shape) * 4, mapped_storage_retained=True, finite=True))
    nonpersistent = [(name, value) for name, value in model.named_buffers() if name not in observed]
    _require(len(nonpersistent) == 1 and nonpersistent[0][0] == POSITION_NAME, 'Unexpected nonpersistent model buffer')
    position = nonpersistent[0][1]
    _require(position.device.type == 'cpu' and position.dtype == torch.int64 and tuple(position.shape) == (1, 197)
        and torch.equal(position, torch.arange(197, dtype=torch.int64, device='cpu').reshape(1, 197)),
        'Explicit CPU int64 positions0..196 required')
    _require(all(not value.is_meta and value.device.type == 'cpu' and value.dtype == torch.float32
        and not value.requires_grad and value.grad is None and bool(torch.isfinite(value).all()) for value in model.parameters()),
        'All materialized parameters must be finite frozen CPU FP32 with no gradients')
    _require(all(not module.training for module in model.modules()) and model.variant == 'v0'
        and model.backbone_frozen is True and 'temporal' not in dict(model.named_modules()), 'Original frozen V0 eval topology required')
    position_raw = position.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    buffers = [dict(name=POSITION_NAME, dtype='torch.int64', device='cpu', shape=[1, 197],
        numel=197, bytes=len(position_raw), sha256=_sha(position_raw), rebuilt_explicitly=True,
        persistent=False, contents='arange_0_to_196')]
    return model, rows, buffers


def _report(*, mode, architecture, checkpoint_sha256, checkpoint_bytes, payload,
        rows, buffers, before, after, pins, started, max_seconds):
    _require(before == after, 'Loading/construction changed RNG state; discard worker')
    rng = {family + suffix + '_sha256': values[family] for family in ('torch_CPU', 'python', 'numpy')
        for suffix, values in (('_before', before), ('_after', after))}
    rng.update(unchanged=True, boundary='after_lazy_dependency_imports_before_construction_through_materialization')
    materialization = dict(construction='CLIPVisionModel_on_meta_injected_into_original_VisualBranch', strict_assign=True,
        **state_shape_summary(architecture['configuration'], mode=mode), all_CPU_FP32_finite=True,
        all_parameters_requires_grad_false=True, all_modules_eval=True, all_parameter_grads_None=True,
        no_meta_tensors_remaining=True, all_mapped_storages_retained=True,
        fixture_CPU_branch_constructions=1 if mode == TINY_MODE else 0,
        materialized_meta_branch_constructions=1, total_CLIP_backbone_constructions=2 if mode == TINY_MODE else 1,
        torch_load_calls=1)
    report = dict(schema_version=1, work_package=WORK_PACKAGE, mode=mode,
        architecture={key: architecture[key] for key in ('configuration', 'sha256', 'bytes', 'json_form', 'analysis_attention_backend')},
        checkpoint=dict(sha256=checkpoint_sha256, bytes=checkpoint_bytes, private_mmap=private_mmap_declaration(),
            payload_top_level_keys=sorted(payload), payload_metadata_sha256=_sha(canonical_mmap_json(payload['metadata'])),
            selection_weights_not_resume=True, external_real_payload_metadata_contract_checked=mode == REAL_MODE),
        model_source_sha256=MODEL_SOURCE_SHA256, materialization=materialization,
        persistent_state=rows, nonpersistent_buffers=buffers, RNG=rng, source_sha256=pins,
        scope=materializer_scope(mode), model_forwards=0, input_backwards=0,
        elapsed_seconds=time.monotonic() - started, max_seconds=max_seconds)
    return validate_materializer_report(report)


def load_mmap_visual_v0_parent(parent_spec_path, architecture_path, *, expected_spec_sha256,
        roots, expected_architecture_sha256, expected_architecture_bytes, max_seconds=90):
    """Rebind original files then load a real candidate, without promotion.

    Expected config/metadata/metrics are read from their externally pinned
    original roles here. Caller-provided dictionaries cannot replace them.
    """
    from .visual_v0_checkpoint_contract import validate_visual_v0_checkpoint_payload_metadata
    from .visual_v0_parent_contract import validate_visual_v0_parent_spec
    from .visual_v0_parent_files import verify_visual_v0_parent_files

    _require(type(max_seconds) in (int, float) and math.isfinite(max_seconds) and 0 < max_seconds <= 120,
        'Finite cooperative real materialization deadline required')
    started = time.monotonic()

    def deadline():
        if time.monotonic() - started > max_seconds:
            raise TimeoutError('Cooperative CLIP materialization deadline exceeded')

    _require(type(roots) is dict and set(roots) == {'run', 'protocol', 'sources', 'prepared'},
        'Four original local evidence roots required')
    # Freeze locators without resolving away symlinks before the file layer
    # validates them. This layer never accepts a caller-supplied evidence report.
    frozen_roots = {name: Path(path) for name, path in roots.items()}
    file_evidence = verify_visual_v0_parent_files(parent_spec_path,
        expected_spec_sha256=expected_spec_sha256, roots=frozen_roots,
        max_seconds=min(30., max_seconds - (time.monotonic() - started)))
    spec_path = Path(parent_spec_path).absolute()
    spec_size = spec_path.stat().st_size
    _hash_pinned(spec_path, expected_sha256=expected_spec_sha256, expected_bytes=spec_size,
        maximum=128 * 1024, deadline=deadline)
    spec_raw = spec_path.read_bytes()
    _require(len(spec_raw) == spec_size and _sha(spec_raw) == expected_spec_sha256,
        'Original external parent spec changed after file evidence verification')
    parent_spec = validate_visual_v0_parent_spec(_json(spec_raw))
    locations = {name: path.resolve() for name, path in frozen_roots.items()}
    original_small = {}
    original_paths = {}
    for role in ('configuration', 'training_metadata', 'fit_summary', 'epochs'):
        fixed = parent_spec['artifacts'][role]
        path = locations[fixed['root']] / fixed['path']
        _require(path.resolve().is_relative_to(locations[fixed['root']]), 'Original expected evidence escaped its root')
        _hash_pinned(path, expected_sha256=fixed['sha256'], expected_bytes=fixed['bytes'],
            maximum=2 * 1024 * 1024, deadline=deadline)
        raw = path.read_bytes()
        _require(len(raw) == fixed['bytes'] and _sha(raw) == fixed['sha256'], 'Original expected evidence bytes changed after hash')
        original_small[role] = raw
        original_paths[role] = path
    config = _json(original_small['configuration'])
    training_metadata = _json(original_small['training_metadata'])
    fit_summary = _json(original_small['fit_summary'])
    epochs = [_json(line) for line in original_small['epochs'].decode('utf-8-sig').splitlines() if line.strip()]
    best_epoch = fit_summary.get('best_epoch')
    _require(type(best_epoch) is int and 1 <= best_epoch <= len(epochs)
        and epochs[best_epoch - 1].get('epoch') == best_epoch
        and epochs[best_epoch - 1].get('selected') is True,
        'Full selected validation metrics must come from the actual original selected epoch')
    selected_val_metrics = epochs[best_epoch - 1]['val']
    checkpoint_fixed = parent_spec['artifacts']['checkpoint']
    checkpoint_path = locations[checkpoint_fixed['root']] / checkpoint_fixed['path']
    expected_checkpoint_sha256 = checkpoint_fixed['sha256']
    expected_checkpoint_bytes = checkpoint_fixed['bytes']
    arguments = dict(parent_spec=parent_spec, expected_config=config,
        expected_training_metadata=training_metadata, expected_fit_summary=fit_summary,
        expected_selected_val_metrics=selected_val_metrics, file_evidence=file_evidence)
    # Validate the original file evidence and selection metadata before heavy IO.
    validate_visual_v0_checkpoint_payload_metadata(training_metadata, fit_summary['best_epoch'], selected_val_metrics, **arguments)
    _require(expected_checkpoint_sha256 == parent_spec['artifacts']['checkpoint']['sha256']
        and expected_checkpoint_bytes == parent_spec['artifacts']['checkpoint']['bytes'], 'Original checkpoint artifact binding differs')
    architecture, raw_vision = _architecture_file(architecture_path, expected_architecture_sha256,
        expected_architecture_bytes, REAL_MODE, deadline)
    architecture['vision_raw'] = raw_vision
    pins = _project_pins()
    runtime = _runtime()
    torch, np = runtime[:2]
    before = _rng(torch, np)
    checkpoint_identity = _identity(Path(checkpoint_path).stat())
    payload = _load_private(checkpoint_path, expected_checkpoint_sha256, expected_checkpoint_bytes, torch, deadline)
    validate_visual_v0_checkpoint_payload_metadata(payload['metadata'], payload['epoch'], payload['val_metrics'], **arguments)
    with torch.random.fork_rng(devices=[]):
        model, rows, buffers = _assign(payload['state_dict'], architecture, config['model'], REAL_MODE, runtime, deadline)
    after = _rng(torch, np)
    _require(_project_pins() == pins, 'Project source changed during materialization')
    _hash_pinned(architecture_path, expected_sha256=expected_architecture_sha256,
        expected_bytes=expected_architecture_bytes, maximum=65536, deadline=deadline)
    for role, path in original_paths.items():
        fixed = parent_spec['artifacts'][role]
        _hash_pinned(path, expected_sha256=fixed['sha256'], expected_bytes=fixed['bytes'],
            maximum=2 * 1024 * 1024, deadline=deadline)
    _hash_pinned(spec_path, expected_sha256=expected_spec_sha256, expected_bytes=spec_size,
        maximum=128 * 1024, deadline=deadline)
    _hash_pinned(checkpoint_path, expected_sha256=expected_checkpoint_sha256,
        expected_bytes=expected_checkpoint_bytes, maximum=4 * 1024**3, deadline=deadline)
    _require(_identity(Path(checkpoint_path).stat()) == checkpoint_identity,
        'Original mapped checkpoint identity changed through materialization')
    report = _report(mode=REAL_MODE, architecture=architecture, checkpoint_sha256=expected_checkpoint_sha256,
        checkpoint_bytes=expected_checkpoint_bytes, payload=payload, rows=rows, buffers=buffers,
        before=before, after=after, pins=pins, started=started, max_seconds=max_seconds)
    return model, report


def exercise_tiny_visual_v0_materializer(newdir, *, max_seconds=30):
    """One fresh synthetic CPU save/mmap/meta/assign exercise, never a forward."""
    _require(type(max_seconds) in (int, float) and math.isfinite(max_seconds) and 0 < max_seconds <= 120,
        'Finite cooperative tiny mechanism deadline required')
    directory = Path(newdir).absolute()
    _require(not directory.exists() and not _linked(directory) and directory.parent.is_dir()
        and not any(_linked(parent) for parent in directory.parents)
        and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', directory.name), 'Immutable new unlinked tiny fixture directory required')
    directory.mkdir(exist_ok=False)
    started = time.monotonic()
    phase = 'before_lazy_imports'
    fixture_constructions = meta_helper_operations = load_helper_operations = 0
    operation_ledger = dict(torch_load_dispatch_attempts=0, torch_load_completed=0,
        CPU_CLIP_backbone_construction_attempts=0, CPU_CLIP_backbone_constructions_completed=0,
        CPU_VisualBranch_construction_attempts=0, CPU_VisualBranch_constructions_completed=0,
        meta_CLIP_backbone_construction_attempts=0, meta_CLIP_backbone_constructions_completed=0,
        meta_VisualBranch_construction_attempts=0, meta_VisualBranch_constructions_completed=0)

    def deadline():
        if time.monotonic() - started > max_seconds:
            raise TimeoutError('Cooperative tiny CLIP materializer deadline exceeded; discard worker')

    try:
        pins = _project_pins()
        runtime = _runtime()
        torch, np, CLIPVisionConfig, CLIPVisionModel, model_source = runtime
        before = _rng(torch, np)
        architecture_raw = canonical_mmap_json(TINY_ARCHITECTURE) + b'\n'
        architecture_path = directory / 'architecture.json'
        with architecture_path.open('xb') as stream:
            stream.write(architecture_raw)
        architecture, raw_vision = _architecture_file(architecture_path, _sha(architecture_raw),
            len(architecture_raw), TINY_MODE, deadline)
        architecture['vision_raw'] = raw_vision
        tiny_model_config = dict(branch='visual', variant='v0', freeze_backbone=True,
            unfreeze_last_n=0, dropout=.2, classifier_hidden_dim=0)
        metadata = dict(synthetic_fixture=True, fixture_id='tiny_CLIP_V0_meta_assign_H8_L1_F16_B16_224_v1',
            trained_parent=False, architecture_json_sha256=_sha(architecture_raw), model_config=tiny_model_config,
            no_training_or_validation_performed=True)
        checkpoint = directory / 'synthetic_selection.pt'
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(20261106)
            phase = 'CPU_fixture_construction'
            configuration = CLIPVisionConfig.from_dict(dict(raw_vision))
            configuration._attn_implementation = 'eager'
            with torch.device('cpu'):
                operation_ledger['CPU_CLIP_backbone_construction_attempts'] += 1
                backbone = CLIPVisionModel(configuration)
                operation_ledger['CPU_CLIP_backbone_constructions_completed'] += 1
                operation_ledger['CPU_VisualBranch_construction_attempts'] += 1
                fixture = model_source.VisualBranch(dict(tiny_model_config), 4, backbone=backbone)
                operation_ledger['CPU_VisualBranch_constructions_completed'] += 1
            fixture_constructions += 1
            fixture_state = fixture.state_dict()
            _checked_state(fixture_state, architecture, TINY_MODE, torch, deadline)
            phase = 'synthetic_checkpoint_save'
            with checkpoint.open('xb') as stream:
                torch.save(dict(state_dict=fixture_state, metadata=metadata, epoch=0,
                    val_metrics=dict(synthetic_not_evaluated=True)), stream)
            del fixture_state, fixture, backbone, configuration
            checkpoint_bytes = checkpoint.stat().st_size
            _require(0 < checkpoint_bytes <= 32 * 1024 * 1024, 'Tiny synthetic checkpoint must remain at most32MiB')
            checkpoint_sha256 = _sha(checkpoint.read_bytes())
            checkpoint_identity = _identity(checkpoint.stat())
            phase = 'private_mmap_load'
            load_helper_operations += 1
            payload = _load_private(checkpoint, checkpoint_sha256, checkpoint_bytes, torch, deadline,
                operation_ledger=operation_ledger)
            _require(payload['metadata'] == metadata and payload['epoch'] == 0
                and payload['val_metrics'] == {'synthetic_not_evaluated': True}, 'Explicit untrained synthetic payload marker required')
            phase = 'meta_construct_and_assign'
            meta_helper_operations += 1
            model, rows, buffers = _assign(payload['state_dict'], architecture, tiny_model_config,
                TINY_MODE, runtime, deadline, operation_ledger=operation_ledger)
        after = _rng(torch, np)
        _require(fixture_constructions == meta_helper_operations == load_helper_operations == 1
            and all(value == 1 for value in operation_ledger.values()),
            'Exactly one CPU fixture, one meta branch and one mmap load required')
        _require(_project_pins() == pins, 'Project source changed during tiny mechanism exercise')
        _hash_pinned(checkpoint, expected_sha256=checkpoint_sha256, expected_bytes=checkpoint_bytes,
            maximum=32 * 1024 * 1024, deadline=deadline)
        _require(_identity(checkpoint.stat()) == checkpoint_identity,
            'Synthetic mapped checkpoint identity changed through materialization')
        report = _report(mode=TINY_MODE, architecture=architecture, checkpoint_sha256=checkpoint_sha256,
            checkpoint_bytes=checkpoint_bytes, payload=payload, rows=rows, buffers=buffers,
            before=before, after=after, pins=pins, started=started, max_seconds=max_seconds)
        del model, payload
        report_raw = canonical_mmap_json(report) + b'\n'
        with (directory / 'mechanism_report.json').open('xb') as stream:
            stream.write(report_raw)
        members = {}
        for name in ('architecture.json', 'synthetic_selection.pt', 'mechanism_report.json'):
            path = directory / name
            members[name] = dict(bytes=path.stat().st_size, sha256=_sha(path.read_bytes()))
        manifest_raw = canonical_mmap_json(dict(schema_version=1, files=members)) + b'\n'
        deadline()
        with (directory / 'manifest.json').open('xb') as stream:
            stream.write(manifest_raw)
        return dict(status='synthetic_tiny_CLIP_private_mmap_meta_assign_position_buffer_mechanism_complete',
            directory=str(directory.resolve()), manifest_sha256=_sha(manifest_raw),
            CPU_fixture_branch_constructions=1, meta_branch_constructions=1, torch_load_calls=1,
            model_forwards=0, input_backwards=0, trained_parent_bound=False,
            real_visual_numeric_admission=False, resource_admission=False, execution_authorized=False)
    except Exception as error:
        marker = directory / 'manifest.json'
        if marker.exists():
            marker.rename(directory / 'incomplete_manifest.json')
        failure = dict(schema_version=1, status='failed_incomplete_tiny_materializer_no_complete_manifest',
            at=datetime.now(timezone.utc).isoformat(), phase=phase, error_type=type(error).__name__, error=str(error),
            CPU_fixture_constructions_completed=fixture_constructions,
            meta_helper_operations_started=meta_helper_operations, load_helper_operations_started=load_helper_operations,
            actual_dispatch_and_completion_ledger=operation_ledger, model_forwards=0, input_backwards=0,
            same_request_automatic_retry_allowed=False, discard_worker_required=True,
            trained_parent_bound=False, execution_authorized=False)
        with (directory / 'failure.json').open('xb') as stream:
            stream.write(canonical_mmap_json(failure) + b'\n')
        raise
