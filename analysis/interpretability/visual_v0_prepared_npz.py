"""Bounded stdlib inspection of original paired prepared NPZ provenance.

Only NPY headers and seven small provenance arrays are decoded. RGB/audio
payloads, their CRCs, normalized pixels and model provenance are not verified.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import struct
import time
import zipfile

MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_TOTAL_UNCOMPRESSED_BYTES = 64 * 1024 * 1024
MAX_HEADER_BYTES = 16 * 1024
MAX_METADATA_BYTES = 256 * 1024
MAX_CENTRAL_DIRECTORY_BYTES = 128 * 1024
MAX_FRAMES = 16
MEMBERS = {'audio', 'sample_rate', 'metadata_json', 'frames', 'frame_mask',
    'frame_times_s', 'frame_indices', 'face_boxes_xyxy', 'crop_box_xyxy'}
SMALL_MEMBERS = MEMBERS - {'audio', 'frames'}
PREPARATION_FIELDS = {'sample_id', 'crop_start_s', 'crop_duration_s',
    'audio_source_start_s', 'video_source_start_s', 'audio_source_rate',
    'audio_source_channels', 'audio_original_duration_s', 'video_original_duration_s',
    'video_fps', 'timestamp_source', 'video_offset', 'target_roi_normalized',
    'target_identity_source', 'face_model_sha256', 'normalization', 'temporal_policy', 'crop_policy'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(',', ':')).encode('utf-8')


def _pairs(items):
    result = {}
    for key, value in items:
        _require(key not in result, 'Duplicate JSON/header keys refused')
        result[key] = value
    return result


def _json(raw):
    def invalid(_value):
        raise ValueError('Nonfinite metadata refused')
    value = json.loads(raw, object_pairs_hook=_pairs, parse_constant=invalid)
    _canonical(value)
    return value


def _hex(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _linked(path):
    return path.is_symlink() or bool(getattr(path, 'is_junction', lambda: False)())


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _central_directory_bound(stream, size):
    """Bound allocation by ZipFile before it parses any directory entries."""
    tail_size = min(size, 22 + 65535)
    stream.seek(size - tail_size)
    tail = stream.read(tail_size)
    position = tail.rfind(b'PK\x05\x06')
    _require(position >= 0 and len(tail) - position >= 22, 'Complete ordinary ZIP end record required')
    signature, disk, central_disk, disk_count, total_count, central_bytes, central_offset, comment_bytes = \
        struct.unpack_from('<4s4H2IH', tail, position)
    end_offset = size - tail_size + position
    _require(signature == b'PK\x05\x06' and disk == 0 and central_disk == 0
        and disk_count == len(MEMBERS) and total_count == len(MEMBERS)
        and 0 < central_bytes <= MAX_CENTRAL_DIRECTORY_BYTES
        and central_offset != 0xffffffff and central_offset + central_bytes == end_offset
        and position + 22 + comment_bytes == len(tail),
        'Single-disk nine-entry bounded central directory required; ZIP64 end records refused')
    stream.seek(0)
    _require(stream.read(4) == b'PK\x03\x04', 'Original ZIP local header must start the file')
    stream.seek(0)
    return dict(entries=total_count, bytes=central_bytes, offset=central_offset)


def _preparation(value, sample_id):
    _require(type(value) is dict and set(value) == PREPARATION_FIELDS,
        'Exact original preparation metadata fields required')
    raw = _canonical(value)
    _require(len(raw) <= MAX_METADATA_BYTES and value['sample_id'] == sample_id,
        'Bounded sample-bound preparation metadata required')
    for key in ('crop_start_s', 'audio_source_start_s', 'video_source_start_s'):
        _require(_number(value[key]) and value[key] >= 0, 'Finite nonnegative source/window starts required')
    duration = value['crop_duration_s']
    _require(_number(duration) and 0 < duration <= 30, 'Prepared duration must be0..30 seconds')
    for key in ('audio_original_duration_s', 'video_original_duration_s', 'video_fps'):
        _require(_number(value[key]) and value[key] > 0, 'Finite positive source durations and FPS required')
    _require(value['video_source_start_s'] + duration <= value['video_original_duration_s'] + 1e-6,
        'Prepared interval exceeds declared source video')
    _require(type(value['audio_source_rate']) is int and value['audio_source_rate'] > 0
        and type(value['audio_source_channels']) is int and value['audio_source_channels'] == 1,
        'Original positive integer audio rate and mono channel metadata required')
    offset = value['video_offset']
    _require(type(offset) is dict and set(offset) == {'video_offset_s', 'reason'}
        and _number(offset['video_offset_s']) and type(offset['reason']) is str and bool(offset['reason'].strip()),
        'Exact explicit video offset hypothesis and reason required')
    roi = value['target_roi_normalized']
    if roi is None:
        _require(value['target_identity_source'] == 'single_face_in_CREMA_frame', 'Missing ROI source declaration differs')
    else:
        _require(type(roi) is list and len(roi) == 4 and all(_number(v) for v in roi)
            and 0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1
            and value['target_identity_source'] == 'manually_confirmed_roi', 'Declared normalized ROI geometry differs')
    _require(value['face_model_sha256'] is None or _hex(value['face_model_sha256']), 'Face-model declaration must be SHA256 or unknown')
    _require(value['timestamp_source'] == 'frame_index/fps; constant-frame-rate assumption requires source audit'
        and value['normalization'] == 'none; raw amplitude retained'
        and value['temporal_policy'] == 'fixed_center_shared_window'
        and value['crop_policy'] == 'clip_union_square_margin_1.15_target_clipped_replicate_letterbox',
        'Original preparation recipe required; diagnostic/alternate sampling is not interchangeable')
    return value


def _header(stream, info):
    prefix = stream.read(8)
    _require(len(prefix) == 8 and prefix[:6] == b'\x93NUMPY' and prefix[6:] in (b'\x01\x00', b'\x02\x00'),
        'Primitive NPY version1/2 required')
    length_size = 2 if prefix[6] == 1 else 4
    length_raw = stream.read(length_size)
    _require(len(length_raw) == length_size, 'Incomplete NPY header length')
    length = int.from_bytes(length_raw, 'little')
    _require(0 < length <= MAX_HEADER_BYTES and 8 + length_size + length <= info.file_size,
        'Bounded NPY header must fit its declared member')
    raw = stream.read(length)
    _require(len(raw) == length and raw.endswith(b'\n'), 'Complete newline-terminated NPY header required')
    text = raw.decode('latin1')
    tree = ast.parse(text, mode='eval')
    _require(isinstance(tree.body, ast.Dict), 'Literal NPY header dictionary required')
    keys = [ast.literal_eval(key) for key in tree.body.keys]
    _require(len(keys) == len(set(keys)) and set(keys) == {'descr', 'fortran_order', 'shape'},
        'Exact unique NPY header fields required')
    value = ast.literal_eval(tree)
    _require(value['fortran_order'] is False and type(value['descr']) is str
        and type(value['shape']) is tuple and len(value['shape']) <= 4
        and all(type(n) is int and 0 <= n <= 1_000_000 for n in value['shape']),
        'C-order bounded primitive NPY shape required; Fortran/object payloads refused')
    dtype = value['descr']
    sizes = {'|u1': 1, '|b1': 1, '<f4': 4, '<i4': 4, '<i8': 8}
    if dtype in sizes:
        itemsize = sizes[dtype]
    else:
        match = re.fullmatch(r'<U([1-9][0-9]{0,4})', dtype)
        _require(match is not None and int(match[1]) <= MAX_METADATA_BYTES // 4,
            'Only little-endian original primitive dtypes or bounded Unicode are supported')
        itemsize = 4 * int(match[1])
    offset = 8 + length_size + length
    payload_bytes = math.prod(value['shape']) * itemsize
    _require(offset + payload_bytes == info.file_size, 'NPY dtype/shape and declared uncompressed size differ')
    return dict(dtype=dtype, shape=list(value['shape']), header_bytes=offset,
        payload_bytes=payload_bytes, member_bytes=info.file_size,
        header_sha256=hashlib.sha256(prefix + length_raw + raw).hexdigest())


def inspect_visual_prepared_npz(path, *, expected_sha256, expected_bytes, sample_id,
        expected_preparation, expected_num_frames=None, max_seconds=10):
    """Hash one file once; inspect original headers/small provenance, never pixels."""
    _require(_hex(expected_sha256) and type(expected_bytes) is int and 0 < expected_bytes <= MAX_FILE_BYTES,
        'External lowercase SHA256 and bounded exact file size required')
    _require(type(sample_id) is str and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', sample_id),
        'Explicit bounded sample identifier required')
    _require(expected_num_frames is None or type(expected_num_frames) is int and 1 <= expected_num_frames <= MAX_FRAMES,
        'Expected frame count must be one to16 or unknown')
    _require(_number(max_seconds) and 0 < max_seconds <= 60, 'Finite cooperative inspection deadline at most60 seconds required')
    expected_metadata_raw = _canonical(_preparation(expected_preparation, sample_id))
    expected_preparation = _json(expected_metadata_raw)  # Freeze caller-owned nested metadata.
    started = time.monotonic()

    def deadline():
        if time.monotonic() - started > max_seconds:
            raise TimeoutError('Prepared NPZ inspection cooperative deadline exceeded')

    path = Path(path).absolute()
    _require(path.is_file() and not _linked(path) and not any(_linked(p) for p in path.parents),
        'Regular unlinked prepared NPZ required')
    before = _identity(path.stat())
    _require(before[2] == expected_bytes, 'Prepared NPZ exact file size differs')
    headers, small = {}, {}
    try:
        with path.open('rb') as stream:
            opened = _identity(os.fstat(stream.fileno()))
            # Windows path.stat and fstat expose different ctime semantics.
            # Compare file identity/size/mtime across APIs, each ctime within its API.
            _require(opened[:4] == before[:4], 'Prepared file changed before stream open')
            digest = hashlib.sha256()
            observed_bytes = 0
            while True:
                deadline()
                chunk = stream.read(64 * 1024)
                if not chunk:
                    break
                observed_bytes += len(chunk)
                _require(observed_bytes <= expected_bytes, 'Prepared stream exceeds external size')
                digest.update(chunk)
            observed_sha = digest.hexdigest()
            _require(observed_bytes == expected_bytes and observed_sha == expected_sha256,
                'Prepared stream differs from external file SHA/size')
            central = _central_directory_bound(stream, observed_bytes)
            deadline()
            with zipfile.ZipFile(stream) as archive:
                infos = archive.infolist()
                expected_names = {name + '.npy' for name in MEMBERS}
                _require(len(infos) == len(MEMBERS) and {item.filename for item in infos} == expected_names,
                    'Exactly nine unique original paired prepared NPY members required')
                _require(sum(item.file_size for item in infos) <= MAX_TOTAL_UNCOMPRESSED_BYTES,
                    'Declared uncompressed NPZ exceeds bounded total')
                for info in infos:
                    deadline()
                    name = PurePosixPath(info.filename)
                    _require(not name.is_absolute() and '..' not in name.parts and '\\' not in info.filename
                        and ':' not in info.filename and not info.is_dir() and not info.flag_bits & 1
                        and info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                        and (info.external_attr >> 16) & 0o170000 != 0o120000
                        and 0 < info.file_size <= MAX_TOTAL_UNCOMPRESSED_BYTES,
                        'Unsafe path, encryption, symlink or unsupported ZIP compression refused')
                    key = info.filename[:-4]
                    with archive.open(info) as member:
                        header = _header(member, info)
                        headers[key] = header
                        if key in SMALL_MEMBERS:
                            _require(header['payload_bytes'] <= MAX_METADATA_BYTES, 'Small provenance payload exceeds bound')
                            payload = member.read(header['payload_bytes'] + 1)
                            _require(len(payload) == header['payload_bytes'] and member.read(1) == b'',
                                'Small provenance payload differs from NPY declaration')
                            small[key] = payload
            deadline()
            _require(_identity(os.fstat(stream.fileno())) == opened, 'Prepared stream identity changed')
        _require(path.is_file() and not _linked(path) and not any(_linked(p) for p in path.parents)
            and _identity(path.stat()) == before, 'Prepared file identity changed during inspection')

        frame = headers['frames']
        _require(frame['dtype'] == '|u1' and len(frame['shape']) == 4
            and 1 <= frame['shape'][0] <= MAX_FRAMES and frame['shape'][1:] == [224, 224, 3],
            'Original uint8 THWC RGB224 header required; pixels were not decoded')
        count = frame['shape'][0]
        _require(expected_num_frames is None or count == expected_num_frames, 'Frame count differs from original manifest')
        expected = {'sample_rate': ('<i4', []), 'frame_mask': ('|b1', [count]),
            'frame_times_s': ('<f4', [count]), 'frame_indices': ('<i8', [count]),
            'face_boxes_xyxy': ('<f4', [count, 4]), 'crop_box_xyxy': ('<i4', [4])}
        for key, (dtype, shape) in expected.items():
            _require(headers[key]['dtype'] == dtype and headers[key]['shape'] == shape,
                'Original small provenance dtype/shape differs: ' + key)
        audio = headers['audio']
        _require(audio['dtype'] == '<f4' and len(audio['shape']) == 1 and 1600 <= audio['shape'][0] <= 480000,
            'Bounded original mono FP32 audio header required; audio values were not read')
        _require(struct.unpack('<i', small['sample_rate'])[0] == 16000, 'Prepared sample rate must be int32 16000')
        _require(all(value in (0, 1) for value in small['frame_mask']) and any(small['frame_mask']),
            'Canonical nonempty boolean frame mask required')
        mask = [bool(value) for value in small['frame_mask']]
        times = list(struct.unpack('<' + 'f' * count, small['frame_times_s']))
        indices = list(struct.unpack('<' + 'q' * count, small['frame_indices']))
        _require(all(math.isfinite(value) for value in times), 'All FP32 frame times must be finite')
        valid = [value for value, keep in zip(times, mask) if keep]
        duration = expected_preparation['crop_duration_s']
        _require(valid == sorted(valid) and all(0 <= value <= duration for value in valid),
            'Valid relative frame times must be ordered inside prepared duration')
        fps = expected_preparation['video_fps']
        start = expected_preparation['video_source_start_s']
        source_frames_upper = math.ceil(expected_preparation['video_original_duration_s'] * fps)
        _require(indices == sorted(indices) and all(0 <= index < source_frames_upper for index in indices),
            'Ordered nonnegative source frame indices must fit declared video')
        _require(b''.join(struct.pack('<f', index / fps - start) for index in indices) == small['frame_times_s'],
            'Saved FP32 times must exactly follow original frame_index/fps minus source start')
        boxes_flat = list(struct.unpack('<' + 'f' * (count * 4), small['face_boxes_xyxy']))
        boxes = [boxes_flat[index:index + 4] for index in range(0, len(boxes_flat), 4)]
        _require(all(all(math.isfinite(value) for value in box) and box[0] < box[2] and box[1] < box[3] for box in boxes),
            'Finite positive-extent per-frame source face boxes required')
        crop = list(struct.unpack('<4i', small['crop_box_xyxy']))
        _require(crop[0] >= 0 and crop[1] >= 0 and crop[2] - crop[0] >= 8 and crop[3] - crop[1] >= 8,
            'Nonnegative source crop with minimum eight-pixel extent required')
        meta_header = headers['metadata_json']
        _require(meta_header['shape'] == [] and re.fullmatch(r'<U[1-9][0-9]*', meta_header['dtype']),
            'Original Unicode scalar metadata_json required')
        text = small['metadata_json'].decode('utf-32-le')
        _require('\x00' not in text, 'Padded or embedded-NUL metadata string refused')
        metadata = _preparation(_json(text), sample_id)
        _require(_canonical(metadata) == expected_metadata_raw, 'Prepared metadata differs from exact manifest preparation')
        deadline()
        return dict(schema_version=1, work_package='VISUAL-V0-PREPARED-NPZ-INSPECTION-001',
            status='verified_original_headers_and_small_provenance_not_RGB_payload_or_model',
            observed_file_sha256=observed_sha, observed_file_bytes=observed_bytes, file_hash_passes=1,
            frame_count=count, frame_mask=mask, frame_times_s=times, metadata=metadata,
            prepared_shape=list(frame['shape']), frame_indices=indices, face_boxes_xyxy=boxes, crop_box_xyxy=crop,
            headers=headers, bounded_central_directory=central, header_and_small_provenance_verified=True,
            small_payload_sha256={key: hashlib.sha256(raw).hexdigest() for key, raw in small.items()},
            frames_payload_materialized=False, frames_payload_bytes_inspected=0,
            ZIP_decoder_may_buffer_small_uninspected_payload_prefix=True,
            audio_payload_materialized=False, full_payload_CRCs_verified=False,
            normalized_pixels_produced=False, prepared_RGB_authenticity_verified=False,
            source_ROI_identity_verified=False, face_boxes_source_image_bounds_verified=False,
            physical_or_global_AV_verified=False, trained_parent_bound=False,
            numerical_quality_verified=False, execution_authorized=False,
            model_forwards=0, input_backwards=0, elapsed_seconds=time.monotonic() - started)
    except (OSError, zipfile.BadZipFile, UnicodeError, SyntaxError, TypeError, KeyError,
            struct.error, OverflowError, RecursionError) as error:
        raise ValueError('Bounded stable original paired NPZ header/provenance required') from error
