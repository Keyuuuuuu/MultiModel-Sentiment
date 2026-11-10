"""Bounded model-free prepared uint8 RGB to fixed-eval FP32 byte export.

The mapping comes from an externally pinned runtime lookup table. This module
never imports Torch/NumPy or assumes ideal scalar rounding matches a kernel.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import re
import struct
import time
import zipfile
import zlib

from .visual_v0_prepared_npz import (
    MAX_FILE_BYTES, _header, inspect_visual_prepared_npz,
)
from .visual_v0_rgb_export_contract import (
    CLASSES, EXPORT_WORK_PACKAGE, MAX_LUT_BYTES, MAX_OUTPUT_BYTES,
    RECORD_NAMES, SOURCE_NAMES, canonical_export_json, export_scope_flags,
    make_export_record, validate_normalization_lut,
    validate_visual_v0_rgb_export_descriptor,
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _hex(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _linked(path):
    return path.is_symlink() or bool(getattr(path, 'is_junction', lambda: False)())


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _read_pinned(path, *, expected_sha256, maximum, deadline, expected_bytes=None):
    path = Path(path).absolute()
    _require(path.is_file() and not _linked(path) and not any(_linked(parent) for parent in path.parents),
        'Regular unlinked pinned input file required')
    before = _identity(path.stat())
    _require(0 < before[2] <= maximum and (expected_bytes is None or before[2] == expected_bytes),
        'Pinned file size differs or exceeds bound')
    with path.open('rb') as stream:
        opened = _identity(os.fstat(stream.fileno()))
        _require(opened[:4] == before[:4], 'Pinned file changed before open')
        raw = bytearray()
        while True:
            deadline()
            chunk = stream.read(min(64 * 1024, maximum + 1 - len(raw)))
            if not chunk:
                break
            raw.extend(chunk)
            _require(len(raw) <= before[2] <= maximum, 'Pinned input grew while reading')
        _require(_identity(os.fstat(stream.fileno())) == opened, 'Pinned stream changed while reading')
    _require(path.is_file() and not _linked(path) and not any(_linked(parent) for parent in path.parents)
        and _identity(path.stat()) == before and len(raw) == before[2]
        and _sha(raw) == expected_sha256, 'Pinned file bytes or identity differ')
    return bytes(raw)


def _strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, 'Duplicate JSON keys refused')
            result[key] = value
        return result

    def constant(_value):
        raise ValueError('Nonfinite JSON constants refused')

    try:
        value = json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
        canonical_export_json(value)
        return value
    except (UnicodeError, json.JSONDecodeError, RecursionError, OverflowError) as error:
        raise ValueError('Bounded finite UTF-8 JSON required') from error


def export_visual_v0_rgb(npz_path, lut_path, newdir, *, expected_prepared_sha256,
        expected_prepared_bytes, expected_lut_sha256, sample_id, partition,
        origin, label_index, expected_preparation, expected_num_frames, max_seconds=30):
    """Export one new closed case; no model invocation or implicit normalization.

    Mask-false source frames pass through the same channel lookup as all other
    frames. Masks, F32 times and fixed int64 label are separately byte-bound.
    The table kind remains explicit, including unit-only synthetic LUTs.
    """
    from .visual_v0_rgb_export_contract import _finite

    _require(partition in ('train', 'val'), 'RGB export refuses test before reading files')
    _require(origin in ('synthetic_fixture', 'provided_prepared_unverified'), 'Unverified prepared or synthetic origin required')
    _require(type(sample_id) is str and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', sample_id), 'Explicit bounded sample ID required')
    _require(type(label_index) is int and 0 <= label_index < 4, 'Fixed int label index0..3 required')
    _require(type(expected_num_frames) is int and 1 <= expected_num_frames <= 16, 'Explicit one to16 source frame count required')
    _require(_hex(expected_prepared_sha256) and type(expected_prepared_bytes) is int
        and 0 < expected_prepared_bytes <= MAX_FILE_BYTES and _hex(expected_lut_sha256), 'Exact bounded source and LUT pins required')
    _require(_finite(max_seconds) and 0 < max_seconds <= 60, 'Finite cooperative deadline at most60 seconds required')
    directory = Path(newdir).absolute()
    _require(not directory.exists() and not _linked(directory)
        and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', directory.name), 'Immutable new bounded export directory required')
    _require(directory.parent.is_dir() and not any(_linked(parent) for parent in directory.parents), 'Existing unlinked export parent required')
    root = Path(__file__).resolve().parents[2]
    pins = {name: _sha((root / name).read_bytes()) for name in SOURCE_NAMES}
    started = time.monotonic()

    def deadline():
        if time.monotonic() - started > max_seconds:
            raise TimeoutError('Cooperative RGB export deadline exceeded')

    # All file/format/mapping checks precede creation of the output claim.
    inspection = inspect_visual_prepared_npz(npz_path,
        expected_sha256=expected_prepared_sha256, expected_bytes=expected_prepared_bytes,
        sample_id=sample_id, expected_preparation=expected_preparation,
        expected_num_frames=expected_num_frames, max_seconds=max_seconds)
    deadline()
    npz_raw = _read_pinned(npz_path, expected_sha256=expected_prepared_sha256,
        expected_bytes=expected_prepared_bytes, maximum=MAX_FILE_BYTES, deadline=deadline)
    lut_raw = _read_pinned(lut_path, expected_sha256=expected_lut_sha256,
        maximum=MAX_LUT_BYTES, deadline=deadline)
    lut = validate_normalization_lut(_strict_json(lut_raw))
    _require(lut_raw == canonical_export_json(lut) + b'\n', 'Pinned LUT must be canonical JSON plus one newline')
    _require(lut['kind'] != 'unit_only_fixture' or origin == 'synthetic_fixture',
        'Unit-only fake LUTs are confined to synthetic fixtures')
    try:
        with zipfile.ZipFile(io.BytesIO(npz_raw)) as archive:
            info = archive.getinfo('frames.npy')
            _require(info.file_size == inspection['headers']['frames']['member_bytes'], 'Frames NPY member size changed')
            with archive.open(info) as member:
                frame_npy = member.read(info.file_size + 1)
                _require(len(frame_npy) == info.file_size and member.read(1) == b'', 'Complete bounded frames NPY required')
            _require(zlib.crc32(frame_npy) == info.CRC, 'Full frames NPY CRC differs')
            stream = io.BytesIO(frame_npy)
            header = _header(stream, info)
            _require(header == inspection['headers']['frames'], 'Full frames NPY header differs from inspected C-order uint8 geometry')
            rgb = stream.read(header['payload_bytes'] + 1)
            _require(len(rgb) == header['payload_bytes'] == expected_num_frames * 224 * 224 * 3,
                'Exact bounded original RGB payload required')
            # These small payloads were semantically validated by the inspector.
            side = {}
            for name in ('frame_mask', 'frame_times_s'):
                side_info = archive.getinfo(name + '.npy')
                with archive.open(side_info) as member:
                    side_header = _header(member, side_info)
                    payload = member.read(side_header['payload_bytes'] + 1)
                    _require(len(payload) == side_header['payload_bytes'] and member.read(1) == b'', 'Complete small metadata payload required')
                _require(_sha(payload) == inspection['small_payload_sha256'][name], 'Small payload differs from semantic inspection')
                side[name] = payload
    except (OSError, zipfile.BadZipFile, KeyError, struct.error) as error:
        raise ValueError('Full original frames NPY bytes and CRC required') from error
    deadline()
    lookup = [[bytes.fromhex(bits) for bits in row] for row in lut['lookup_bits_le']]
    frame_pixels = 224 * 224
    # Explicit THWC -> 1TCHW. Each source channel is walked independently;
    # no floating-point arithmetic or invalid-mask replacement takes place.
    normalized = bytearray(expected_num_frames * 3 * frame_pixels * 4)
    for frame in range(expected_num_frames):
        deadline()
        for channel in range(3):
            source_start = frame * frame_pixels * 3 + channel
            values = rgb[source_start:source_start + frame_pixels * 3:3]
            mapped = b''.join(lookup[channel][value] for value in values)
            target_start = (frame * 3 + channel) * frame_pixels * 4
            normalized[target_start:target_start + frame_pixels * 4] = mapped
    payloads = dict(frames=bytes(normalized), source_RGB=rgb,
        frame_mask=side['frame_mask'], frame_times_s=side['frame_times_s'], labels=struct.pack('<q', label_index))
    records = [make_export_record(name, expected_num_frames, _sha(payloads[name])) for name in RECORD_NAMES]
    for row in records:
        _require(len(payloads[row['name']]) == row['bytes'], 'Output binary payload length differs from fixed descriptor')
    descriptor = dict(schema_version=1, work_package=EXPORT_WORK_PACKAGE,
        context=dict(sample_id=sample_id, partition=partition, origin=origin, label_index=label_index,
            classes=list(CLASSES), frame_count=expected_num_frames, frame_mask=inspection['frame_mask'],
            frame_times_s=inspection['frame_times_s'], prepared_duration_s=inspection['metadata']['crop_duration_s'],
            preparation_metadata_sha256=_sha(canonical_export_json(inspection['metadata']))),
        source_prepared=dict(sha256=expected_prepared_sha256, bytes=expected_prepared_bytes,
            frames_npy_header_sha256=header['header_sha256'], frames_npy_member_bytes=header['member_bytes'],
            frames_npy_payload_bytes=header['payload_bytes'], frames_npy_CRC32=info.CRC,
            full_frames_npy_CRC_verified=True, audio_payload_CRC_verified=False),
        normalization=dict(lut_sha256=expected_lut_sha256, lut_bytes=len(lut_raw), lut_kind=lut['kind'],
            mode='fixed_eval_per_channel_runtime_LUT_no_flip', all_frames_including_mask_false_normalized=True,
            historical_training_probability_reproduction_claim=False), records=records, source_sha256=pins,
        elapsed_seconds=time.monotonic() - started, max_seconds=max_seconds,
        deadline_kind='cooperative_checks_not_native_operator_interrupt', scope=export_scope_flags())
    descriptor = validate_visual_v0_rgb_export_descriptor(descriptor)
    descriptor_raw = canonical_export_json(descriptor) + b'\n'
    all_payloads = {row['key']: payloads[row['name']] for row in records}
    all_payloads.update({'export.json': descriptor_raw, 'normalization_lut.json': lut_raw})
    _require(sum(len(raw) for raw in all_payloads.values()) < MAX_OUTPUT_BYTES - 64 * 1024, 'Finite total output bound exceeded')
    deadline()
    _require({name: _sha((root / name).read_bytes()) for name in SOURCE_NAMES} == pins, 'Exporter dependency source changed before output')
    directory.mkdir(exist_ok=False)
    try:
        for name, raw in all_payloads.items():
            deadline()
            with (directory / name).open('xb') as stream:
                stream.write(raw)
        manifest = dict(schema_version=1, files={name: dict(bytes=len(raw), sha256=_sha(raw)) for name, raw in all_payloads.items()})
        manifest_raw = canonical_export_json(manifest) + b'\n'
        with (directory / 'manifest.json').open('xb') as stream:
            stream.write(manifest_raw)
        deadline()
        _require({name: _sha((root / name).read_bytes()) for name in SOURCE_NAMES} == pins, 'Exporter source changed during output')
        _require(sum(path.stat().st_size for path in directory.iterdir()) <= MAX_OUTPUT_BYTES, 'Saved output bound exceeded')
        return dict(status='fixed_eval_RGB_bytes_exported_not_parent_or_runtime_authenticated',
            directory=str(directory.resolve()), manifest_sha256=_sha(manifest_raw),
            source_prepared_sha256=expected_prepared_sha256, source_RGB_sha256=_sha(rgb),
            frames_sha256=_sha(payloads['frames']), normalization_lut_sha256=expected_lut_sha256,
            lut_kind=lut['kind'], model_forwards=0, input_backwards=0,
            real_visual_numeric_admission=False, trained_parent_bound=False, execution_authorized=False)
    except Exception as error:
        marker = directory / 'manifest.json'
        if marker.exists():
            marker.rename(directory / 'incomplete_manifest.json')
        failure = dict(schema_version=1, status='failed_incomplete_no_complete_manifest',
            error_type=type(error).__name__, error=str(error), same_request_automatic_retry_allowed=False,
            model_forwards=0, input_backwards=0, trained_parent_bound=False, execution_authorized=False)
        with (directory / 'failure.json').open('xb') as stream:
            stream.write(canonical_export_json(failure) + b'\n')
        raise
