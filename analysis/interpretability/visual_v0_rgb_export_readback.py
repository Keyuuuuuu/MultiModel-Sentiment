"""Independent stdlib saved-RGB/LUT-bit readback; no exporter or model calls.

This checks a new pinned export against its pinned prepared NPZ. LUT runtime
execution, trained-parent identity, historical BF16 results and physical media
claims are not authenticated by byte consistency.
"""
from __future__ import annotations

import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import re
import struct
import time
import zipfile

from .visual_v0_rgb_export_contract import (
    MAX_LUT_BYTES, MAX_OUTPUT_BYTES, MEMBER_KEYS, canonical_export_json,
    validate_normalization_lut, validate_visual_v0_rgb_export_descriptor,
)
from .visual_v0_prepared_npz import (
    MAX_HEADER_BYTES, MAX_METADATA_BYTES, _central_directory_bound,
    _header as _prepared_header, inspect_visual_prepared_npz,
)

MAX_DESCRIPTOR_BYTES = 256 * 1024
MAX_MANIFEST_BYTES = 64 * 1024
MAX_READER_SECONDS = 60


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _hex(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _pairs(items):
    value = {}
    for key, item in items:
        _require(key not in value, 'Duplicate JSON keys refused')
        value[key] = item
    return value


def _json(raw):
    def invalid(_value):
        raise ValueError('Nonfinite JSON refused')
    value = json.loads(raw, object_pairs_hook=_pairs, parse_constant=invalid)
    canonical_export_json(value)
    return value


def _linked(path):
    return path.is_symlink() or bool(getattr(path, 'is_junction', lambda: False)())


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _inventory(directory):
    directory = Path(directory).absolute()
    _require(directory.is_dir() and not _linked(directory)
        and not any(_linked(parent) for parent in directory.parents), 'Regular unlinked export directory required')
    root = directory.resolve()
    paths = list(itertools.islice(root.iterdir(), len(MEMBER_KEYS) + 2))
    expected = MEMBER_KEYS | {'manifest.json'}
    _require(len(paths) == len(expected) and {path.name for path in paths} == expected,
        'Exactly eight closed export files required')
    identities = {}
    for path in paths:
        _require(path.is_file() and not _linked(path) and path.resolve().is_relative_to(root), 'Regular contained export file required')
        identities[path.name] = _identity(path.stat())
    return root, identities


def _regular(path, limit):
    _require(path.is_file() and not _linked(path), 'Regular unlinked saved file required')
    before = _identity(path.stat())
    _require(0 < before[2] <= limit, 'Saved file exceeds bounded size')
    raw = path.read_bytes()
    _require(len(raw) == before[2] and path.is_file() and not _linked(path)
        and _identity(path.stat()) == before, 'Saved file changed during consumption')
    return raw


def _manifest(raw):
    value = _json(raw)
    _require(type(value) is dict and set(value) == {'schema_version', 'files'}
        and type(value['schema_version']) is int and value['schema_version'] == 1, 'Exact export manifest schema1 required')
    files = value['files']
    _require(type(files) is dict and set(files) == MEMBER_KEYS, 'Exactly seven declared export members required')
    limits = {'export.json': MAX_DESCRIPTOR_BYTES, 'normalization_lut.json': MAX_LUT_BYTES,
        'frames.bin': 16*3*224*224*4, 'source_RGB.bin': 16*224*224*3,
        'frame_mask.bin': 16, 'frame_times_s.bin': 64, 'labels.bin': 8}
    for key, row in files.items():
        _require(type(row) is dict and set(row) == {'bytes', 'sha256'}
            and type(row['bytes']) is int and 0 < row['bytes'] <= limits[key] and _hex(row['sha256']),
            'Exact bounded export member size and SHA required')
    _require(sum(row['bytes'] for row in files.values()) <= MAX_OUTPUT_BYTES,
        'Saved export exceeds16MiB aggregate bound')
    _require(raw == canonical_export_json(value) + b'\n', 'Canonical export manifest plus one LF required')
    return files


def _metadata(raw, validator):
    value = validator(_json(raw))
    _require(raw == canonical_export_json(value) + b'\n', 'Canonical validated metadata plus one LF required')
    return value


def _source_array(path, expected_bytes, member_name, deadline):
    """Read one bounded NPY member with CRC, without a numerical/image library."""
    _require(path.is_file() and not _linked(path) and not any(_linked(parent) for parent in path.parents),
        'Regular unlinked prepared source required')
    before = _identity(path.stat())
    _require(before[2] == expected_bytes, 'Prepared source size differs')
    with path.open('rb') as stream:
        opened = _identity(os.fstat(stream.fileno()))
        _require(opened[:4] == before[:4], 'Prepared source changed before stream open')
        _central_directory_bound(stream, expected_bytes)
        deadline()
        with zipfile.ZipFile(stream) as archive:
            info = archive.getinfo(member_name)
            bound = MAX_METADATA_BYTES + MAX_HEADER_BYTES + 12 if member_name == 'metadata_json.npy' else 16*224*224*3 + MAX_HEADER_BYTES + 12
            _require(info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                and not info.flag_bits & 1 and 0 < info.file_size <= bound, 'Bounded primitive prepared member required')
            with archive.open(info) as member:
                raw = member.read(info.file_size + 1)
                _require(len(raw) == info.file_size and member.read(1) == b'', 'Complete bounded source NPY and CRC required')
            view = io.BytesIO(raw)
            header = _prepared_header(view, info)
            body = view.read()
            _require(len(body) == header['payload_bytes'], 'Source NPY body length differs')
        deadline()
        _require(_identity(os.fstat(stream.fileno())) == opened, 'Prepared stream changed during member read')
    _require(path.is_file() and not _linked(path) and _identity(path.stat()) == before, 'Prepared source changed during member read')
    return header, body, info.CRC


def _context_binding(context, inspected):
    _require(context['frame_count'] == inspected['frame_count']
        and context['frame_mask'] == inspected['frame_mask']
        and canonical_export_json(context['frame_times_s']) == canonical_export_json(inspected['frame_times_s'])
        and context['sample_id'] == inspected['metadata']['sample_id']
        and context['prepared_duration_s'] == inspected['metadata']['crop_duration_s']
        and context['preparation_metadata_sha256'] == _sha(canonical_export_json(inspected['metadata'])),
        'Export context differs from independent prepared provenance')


def _verify_all_normalized_bits(source, normalized, table, count, deadline):
    _require(len(source) == count*224*224*3 and len(normalized) == len(source)*4,
        'Exact source/normalized payload lengths required')
    bits = [[bytes.fromhex(value) for value in row] for row in table]
    # Walk source THWC order; the producer writes channel planes in TCHW order.
    # No mask filtering: invalid-frame RGB receives the same normalization.
    for offset, value in enumerate(source):
        if offset % 4096 == 0:
            deadline()
        frame, within = divmod(offset, 224*224*3)
        pixel, channel = divmod(within, 3)
        destination = 4*((frame*3+channel)*224*224+pixel)
        _require(normalized[destination:destination+4] == bits[channel][value],
            'Saved normalized FP32 bits differ from source RGB and declared LUT')
    return len(source)


def verify_visual_v0_rgb_export(directory, *, expected_manifest_sha256, prepared_npz_path):
    """Verify one new externally pinned export; execute no exporter or dataset."""
    _require(_hex(expected_manifest_sha256), 'External lowercase export manifest SHA required')
    started = time.monotonic()

    def deadline():
        if time.monotonic() - started > MAX_READER_SECONDS:
            raise TimeoutError('RGB export readback cooperative deadline exceeded')

    try:
        root, identities = _inventory(directory)
        manifest_raw = _regular(root/'manifest.json', MAX_MANIFEST_BYTES)
        _require(_sha(manifest_raw) == expected_manifest_sha256, 'External export manifest pin differs')
        files = _manifest(manifest_raw)
        _require(all(identities[key][2] == row['bytes'] for key, row in files.items()), 'Actual member sizes differ from export manifest')

        def member(key):
            deadline()
            declared = files[key]
            raw = _regular(root/key, declared['bytes'])
            _require(len(raw) == declared['bytes'] and _sha(raw) == declared['sha256'], 'Saved export member SHA or size differs')
            return raw

        descriptor_raw = member('export.json')
        descriptor = _metadata(descriptor_raw, validate_visual_v0_rgb_export_descriptor)
        lut_raw = member('normalization_lut.json')
        lut = _metadata(lut_raw, validate_normalization_lut)
        normalization = descriptor['normalization']
        _require(normalization['lut_sha256'] == _sha(lut_raw) and normalization['lut_bytes'] == len(lut_raw)
            and normalization['lut_kind'] == lut['kind'], 'Export LUT bytes/kind binding differs')
        _require(lut['kind'] != 'unit_only_fixture' or descriptor['context']['origin'] == 'synthetic_fixture',
            'Unit-only LUT may describe synthetic fixtures only')
        records = {row['name']: row for row in descriptor['records']}
        _require(all(files[row['key']] == {'bytes': row['bytes'], 'sha256': row['sha256']}
            for row in records.values()), 'Descriptor record differs from outer manifest')
        context = descriptor['context']
        prepared = descriptor['source_prepared']
        source_path = Path(prepared_npz_path).absolute()
        _require(source_path.is_file() and not _linked(source_path), 'Explicit original prepared NPZ path required')
        source_identity = _identity(source_path.stat())
        meta_header, meta_body, _ = _source_array(source_path, prepared['bytes'], 'metadata_json.npy', deadline)
        _require(meta_header['shape'] == [] and re.fullmatch(r'<U[1-9][0-9]*', meta_header['dtype']), 'Original scalar Unicode metadata required')
        text = meta_body.decode('utf-32-le')
        _require('\x00' not in text, 'Padded source metadata string refused')
        preparation = _json(text)
        _require(_sha(canonical_export_json(preparation)) == context['preparation_metadata_sha256'],
            'Original preparation metadata SHA differs from export')
        inspected = inspect_visual_prepared_npz(source_path, expected_sha256=prepared['sha256'],
            expected_bytes=prepared['bytes'], sample_id=context['sample_id'], expected_preparation=preparation,
            expected_num_frames=context['frame_count'], max_seconds=min(10., MAX_READER_SECONDS-(time.monotonic()-started)))
        _context_binding(context, inspected)
        frame_header, original_RGB, frame_crc = _source_array(source_path, prepared['bytes'], 'frames.npy', deadline)
        _require(frame_header == inspected['headers']['frames']
            and frame_header['header_sha256'] == prepared['frames_npy_header_sha256']
            and frame_header['member_bytes'] == prepared['frames_npy_member_bytes']
            and frame_header['payload_bytes'] == prepared['frames_npy_payload_bytes']
            and frame_crc == prepared['frames_npy_CRC32'], 'Complete original frames NPY binding differs')
        source_RGB = member('source_RGB.bin')
        _require(source_RGB == original_RGB, 'Saved source_RGB differs from original NPZ pixel payload')
        mask = member('frame_mask.bin')
        times = member('frame_times_s.bin')
        labels = member('labels.bin')
        _require(mask == bytes(inspected['frame_mask'])
            and times == b''.join(struct.pack('<f', value) for value in inspected['frame_times_s'])
            and labels == struct.pack('<q', context['label_index']), 'Saved exact mask/time/fixed-label bytes differ')
        normalized = member('frames.bin')
        scalars = _verify_all_normalized_bits(source_RGB, normalized, lut['lookup_bits_le'], context['frame_count'], deadline)
        final_root, final_identities = _inventory(root)
        _require(final_root == root and identities == final_identities
            and (root/'manifest.json').read_bytes() == manifest_raw
            and (root/'export.json').read_bytes() == descriptor_raw
            and (root/'normalization_lut.json').read_bytes() == lut_raw,
            'Export identities or metadata changed during readback')
        _require(source_path.is_file() and not _linked(source_path)
            and not any(_linked(parent) for parent in source_path.parents)
            and _identity(source_path.stat()) == source_identity, 'Prepared source identity changed during complete readback')
        deadline()
        return dict(schema_version=1, work_package='VISUAL-V0-RGB-EXPORT-READBACK-001',
            status='verified_saved_RGB_and_all_FP32_bits_against_declared_LUT_not_parent_or_kernel_proof',
            expected_manifest_sha256=expected_manifest_sha256, export_sha256=_sha(descriptor_raw),
            saved_member_count=7, total_saved_member_bytes=sum(row['bytes'] for row in files.values()),
            prepared_file_sha256=inspected['observed_file_sha256'], prepared_file_bytes=inspected['observed_file_bytes'],
            prepared_file_hash_passes=inspected['file_hash_passes'], complete_frames_npy_CRC_verified=True,
            source_RGB_sha256=_sha(source_RGB), normalized_frames_sha256=_sha(normalized),
            normalized_scalar_bits_checked=scalars, all_frames_including_mask_false_checked=True,
            frame_count=context['frame_count'], frame_mask=inspected['frame_mask'], frame_times_s=inspected['frame_times_s'],
            fixed_label_index=context['label_index'], sample_id=context['sample_id'], partition=context['partition'],
            lut_kind=lut['kind'], lut_sha256=_sha(lut_raw), declared_lut_probe_evidence=lut['probe_evidence'],
            producer_execution_and_LUT_runtime_claims_are_declarations=True,
            independently_authenticated_dataset_execution=False, general_Torch_kernel_or_formal_rounding_proof=False,
            historical_BF16_training_probabilities_reproduced=False, trained_parent_bound=False,
            actual_parent_classes_authenticated=False, prepared_RGB_authenticity_verified=False,
            source_ROI_identity_verified=False, physical_or_global_AV_verified=False,
            real_visual_numeric_admission=False, resource_admission=False, execution_authorized=False,
            reader_imported_Torch_NumPy_PIL_model_or_exporter=False, new_dataset_calls=0,
            new_model_forwards=0, new_input_backwards=0, new_exporter_calls=0,
            reader_source_sha256=_sha(Path(__file__).read_bytes()), elapsed_seconds=time.monotonic()-started)
    except (OSError, UnicodeError, zipfile.BadZipFile, struct.error, KeyError, RecursionError, OverflowError) as error:
        raise ValueError('Regular stable bounded original RGB/LUT export required') from error
