"""Stdlib readback of one synthetic tiny-CLIP materialization artifact.

Checkpoint bytes are hashed, never deserialized. Tensor state/storage/finite
claims remain producer declarations. Real-weight artifacts are refused.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import time

from .visual_v0_mmap_contract import (
    TINY_MODE, canonical_mmap_json, state_shape_summary,
    validate_clip_vision_architecture, validate_materializer_report,
)

MEMBERS = {'architecture.json', 'synthetic_selection.pt', 'mechanism_report.json'}
LIMITS = {'architecture.json': 64*1024, 'synthetic_selection.pt': 32*1024*1024,
    'mechanism_report.json': 2*1024*1024}


def _require(value, message):
    if not value:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _hex(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _pairs(items):
    result = {}
    for key, value in items:
        _require(key not in result, 'Duplicate saved JSON keys refused')
        result[key] = value
    return result


def _json(raw):
    def invalid(_value):
        raise ValueError('Nonfinite saved JSON refused')
    value = json.loads(raw, object_pairs_hook=_pairs, parse_constant=invalid)
    canonical_mmap_json(value)
    return value


def _linked(path):
    return path.is_symlink() or bool(getattr(path, 'is_junction', lambda: False)())


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _inventory(directory):
    path = Path(directory).absolute()
    _require(path.is_dir() and not _linked(path) and not any(_linked(parent) for parent in path.parents),
        'Regular unlinked tiny mechanical directory required')
    root = path.resolve()
    files = list(itertools.islice(root.iterdir(), 5))
    _require(len(files) == 4 and {file.name for file in files} == MEMBERS | {'manifest.json'}
        and all(file.is_file() and not _linked(file) for file in files), 'Exactly four closed tiny mechanical files required')
    return root, {file.name: _identity(file.stat()) for file in files}


def _manifest(raw):
    value = _json(raw)
    _require(type(value) is dict and set(value) == {'schema_version', 'files'}
        and type(value['schema_version']) is int and value['schema_version'] == 1
        and type(value['files']) is dict and set(value['files']) == MEMBERS, 'Exactly three declared tiny mechanical members required')
    for key, row in value['files'].items():
        _require(type(row) is dict and set(row) == {'bytes', 'sha256'}
            and type(row['bytes']) is int and 0 < row['bytes'] <= LIMITS[key] and _hex(row['sha256']),
            'Bounded tiny-only member size and SHA required')
    _require(raw == canonical_mmap_json(value) + b'\n', 'Canonical tiny manifest plus one LF required')
    return value['files']


def _synthetic_report(raw):
    value = _json(raw)
    _require(type(value) is dict and value.get('mode') == TINY_MODE,
        'This independent reader refuses all real-weight profiles before checkpoint IO')
    expected = validate_materializer_report(value)
    _require(raw == canonical_mmap_json(expected) + b'\n', 'Canonical complete tiny mechanism report required')
    return expected


def verify_visual_v0_synthetic_materializer(directory, *, expected_manifest_sha256, max_seconds=10):
    """Check saved hashes/report arithmetic only; never deserialize a checkpoint."""
    _require(_hex(expected_manifest_sha256) and type(max_seconds) in (int, float)
        and 0 < max_seconds <= 60, 'External pin and finite bounded readback deadline required')
    started = time.monotonic()

    def deadline():
        if time.monotonic()-started > max_seconds:
            raise TimeoutError('Tiny mechanical readback cooperative deadline exceeded')

    try:
        root, identities = _inventory(directory)

        def read(key, bound):
            deadline();path = root/key;before = _identity(path.stat())
            _require(path.is_file() and not _linked(path) and 0 < before[2] <= bound, 'Bounded regular saved metadata required')
            raw = path.read_bytes()
            _require(_identity(path.stat()) == before and len(raw) == before[2], 'Saved metadata changed while read')
            return raw

        manifest_raw = read('manifest.json', 64*1024)
        _require(_sha(manifest_raw) == expected_manifest_sha256, 'External tiny manifest pin differs')
        files = _manifest(manifest_raw)
        _require(all(identities[key][2] == row['bytes'] for key,row in files.items()), 'Saved member size differs from manifest')
        report_raw = read('mechanism_report.json', files['mechanism_report.json']['bytes'])
        _require(_sha(report_raw) == files['mechanism_report.json']['sha256'], 'Saved mechanical report SHA differs')
        report = _synthetic_report(report_raw)  # Real profiles refused before any checkpoint-byte read.
        architecture_raw = read('architecture.json', files['architecture.json']['bytes'])
        _require(_sha(architecture_raw) == files['architecture.json']['sha256'] == report['architecture']['sha256']
            and len(architecture_raw) == report['architecture']['bytes'], 'External architecture/report file binding differs')
        architecture = _json(architecture_raw)
        checked = validate_clip_vision_architecture(architecture, mode=TINY_MODE)
        _require(architecture_raw == canonical_mmap_json(architecture) + b'\n'
            and checked['configuration'] == report['architecture']['configuration']
            and checked['json_form'] == report['architecture']['json_form'], 'Explicit tiny architecture values/form differ')
        declared = files['synthetic_selection.pt']
        _require(declared == {key:report['checkpoint'][key] for key in ('bytes','sha256')}, 'Tiny checkpoint hash/size declaration differs')
        checkpoint = root/'synthetic_selection.pt';before = _identity(checkpoint.stat())
        digest = hashlib.sha256();count = 0
        with checkpoint.open('rb') as stream:
            opened = _identity(os.fstat(stream.fileno()))
            _require(opened[:4] == before[:4], 'Tiny checkpoint changed before open')
            while True:
                deadline();block = stream.read(64*1024)
                if not block:break
                count += len(block)
                _require(count <= declared['bytes'], 'Tiny checkpoint stream exceeded declaration')
                digest.update(block)
            _require(_identity(os.fstat(stream.fileno())) == opened, 'Tiny checkpoint stream identity changed')
        _require(count == declared['bytes'] and digest.hexdigest() == declared['sha256']
            and _identity(checkpoint.stat()) == before, 'Tiny checkpoint bytes or identity differ')
        final_root, final_identities = _inventory(root)
        _require(final_root == root and final_identities == identities
            and (root/'manifest.json').read_bytes() == manifest_raw
            and (root/'mechanism_report.json').read_bytes() == report_raw
            and (root/'architecture.json').read_bytes() == architecture_raw, 'Tiny saved artifact changed during consumption')
        deadline()
        summary = state_shape_summary(checked['configuration'], mode=TINY_MODE)
        return dict(schema_version=1, work_package='VISUAL-V0-TINY-MATERIALIZER-READBACK-001',
            status='saved_tiny_mechanism_report_and_file_hashes_consistent_not_independent_tensor_verification',
            expected_manifest_sha256=expected_manifest_sha256, mechanism_report_sha256=_sha(report_raw),
            architecture_sha256=_sha(architecture_raw), checkpoint_sha256=digest.hexdigest(), checkpoint_bytes=count,
            checkpoint_hash_passes=1, checkpoint_payload_deserialized=False,
            declared_tensor_shape_arithmetic=summary, declared_position_ids=report['nonpersistent_buffers'][0],
            declared_private_mmap=report['checkpoint']['private_mmap'],
            tensor_state_storage_dtype_finiteness_RNG_and_execution_are_producer_declarations=True,
            independently_recomputed_checkpoint_tensor_state=False, independently_authenticated_payload_metadata=False,
            real_architecture_or_weights_read=False, trained_parent_bound=False,
            actual_parent_classes_authenticated=False, training_prepared_RGB_authenticated=False,
            source_ROI_identity_verified=False, physical_or_global_AV_verified=False,
            real_visual_numeric_admission=False, resource_admission=False, execution_authorized=False,
            new_Torch_imports=0, new_torch_load_calls=0, new_model_constructions=0,
            new_model_forwards=0, new_input_backwards=0, elapsed_seconds=time.monotonic()-started)
    except (OSError, UnicodeError, KeyError, RecursionError, OverflowError) as error:
        raise ValueError('Bounded stable synthetic-only mechanical artifact required') from error
