"""Compare pinned prepared F007 RGB bytes with a complete local source window.

The checked relationship is crop pixel origin. Model admission, the production
ROI decision and physical audiovisual synchronization are separate evidence.
"""

from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time
import zipfile

from . import f007_visual_timeline_handoff as legacy
from .f007_real_media_preview import AVI, SOURCES
from .f007_visual_full_timeline import (
    FIRST_ORDINAL, FULL_END, FULL_RECEIPT_SHA, FULL_START, LAST_ORDINAL,
    map_prepared_frames_to_full_replay,
)
from .visual_v0_prepared_npz import MAX_FILE_BYTES, _header, inspect_visual_prepared_npz
from .visual_v0_rgb_export import _identity, _linked, _read_pinned


DECODER = legacy.ROOT / 'artifacts/interpretability/F007_VISUAL_FULL_TIMELINE_20261109R1/decoder/decoder_readback_R1.json'
DECODER_SHA = 'e6009d9df3884839f1e4e7c0daf759e30b48c5aa01ee80ecc63ee9d467dfaa89'
PREPARE_RECIPE_SHA = '27ff45ff4b6578f69710b54a5c53ad195dd014367e5d83a60b437b2b47e1334f'
WIDTH, HEIGHT = 720, 480
SLOT_BYTES = 224 * 224 * 3
FPS = 29.97


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def receipt_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode()


def rgb224(frame_bgr, crop):
    """Recreate prepare.py's saved integer crop without refitting face geometry."""
    import cv2
    import numpy as np

    _require(frame_bgr.ndim == 3 and frame_bgr.shape[2] == 3 and frame_bgr.dtype == np.uint8,
             'Native uint8 BGR frame required')
    height, width = frame_bgr.shape[:2]
    x0, y0, x1, y1 = crop
    _require(all(type(coord) is int for coord in crop)
             and 0 <= x0 <= x1 - 8 and x1 <= width and 0 <= y0 <= y1 - 8 and y1 <= height,
             'Saved half-open crop must be contained in the native image')
    rgb = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    square = cv2.copyMakeBorder(rgb, top, side - h - top, left, side - w - left, cv2.BORDER_REPLICATE)
    return cv2.resize(square, (224, 224), interpolation=cv2.INTER_CUBIC)


def _slot_matches(inspection, rgb_bytes, candidates):
    count = inspection['frame_count']
    indices, mask = inspection['frame_indices'], inspection['frame_mask']
    _require(type(count) is int and 1 <= count <= 16 and count == len(indices) == len(mask)
             and type(rgb_bytes) is bytes and len(rgb_bytes) == count * SLOT_BYTES
             and all(type(index) is int and index >= 0 for index in indices) and sorted(indices) == list(indices)
             and all(type(keep) is bool for keep in mask) and any(mask), 'Invalid prepared RGB slot description')
    slots = [rgb_bytes[start:start + SLOT_BYTES] for start in range(0, len(rgb_bytes), SLOT_BYTES)]
    _require(all(a != b or slots[i] == slots[i + 1] for i, (a, b) in enumerate(zip(indices, indices[1:]))),
             'Repeated prepared indices carry different RGB bytes')
    buckets = {}
    for slot, pixels in enumerate(slots):
        buckets.setdefault(sha(pixels), []).append(slot)
    matches = [None] * count
    previous = -1
    for ordinal, pixels in candidates:
        _require(type(ordinal) is int and ordinal > previous and type(pixels) is bytes and len(pixels) == SLOT_BYTES,
                 'Native candidates must be strictly ordered exact RGB224 bytes')
        previous = ordinal
        for slot in buckets.get(sha(pixels), ()):
            if slots[slot] == pixels:
                _require(matches[slot] is None, f'Ambiguous original native RGB for prepared slot {slot}')
                matches[slot] = ordinal
    _require(all(ordinal is not None for ordinal in matches), 'No exact original native RGB match for one or more prepared slots')
    _require(all((a == b and left == right) or (a < b and left < right)
                 for a, b, left, right in zip(indices, indices[1:], matches, matches[1:])),
             'Original matches do not preserve prepared frame order and repeats')
    return matches


def _prepared_rgb(path, inspection, deadline):
    raw = _read_pinned(path, expected_sha256=inspection['observed_file_sha256'],
                       expected_bytes=inspection['observed_file_bytes'], maximum=MAX_FILE_BYTES, deadline=deadline)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        info = archive.getinfo('frames.npy')
        expected = inspection['headers']['frames']
        _require(info.file_size == expected['member_bytes'], 'Original prepared frames member size differs')
        with archive.open(info) as member:
            header = _header(member, info)
            _require(header == expected, 'Original prepared RGB header differs')
            rgb = member.read(expected['payload_bytes'] + 1)
            _require(len(rgb) == inspection['frame_count'] * SLOT_BYTES and member.read(1) == b'',
                     'Complete original prepared RGB payload and ZIP CRC required')
    deadline()
    return rgb


def _verify_original_avi(deadline):
    _require(AVI.is_file() and not _linked(AVI) and not any(_linked(p) for p in AVI.parents),
             'Original F007 AVI must be a regular unlinked file')
    identity = _identity(AVI.stat())
    _, size, expected = SOURCES['avi']
    _require(identity[2] == size, 'Original F007 AVI size differs')
    digest = hashlib.sha256()
    count = 0
    with AVI.open('rb') as stream:
        opened = _identity(os.fstat(stream.fileno()))
        _require(opened[:4] == identity[:4], 'Original F007 AVI changed before reading')
        while block := stream.read(256 * 1024):
            deadline()
            count += len(block)
            _require(count <= size, 'Original F007 AVI grew during hash read')
            digest.update(block)
        _require(_identity(os.fstat(stream.fileno())) == opened, 'Original AVI changed during hash read')
    _require(count == size and digest.hexdigest() == expected and _identity(AVI.stat()) == identity,
             'Original F007 AVI identity differs')
    return identity


def _candidates(inspection, rows, deadline):
    import cv2

    metadata = inspection['metadata']
    crop = inspection['crop_box_xyxy']
    rx0, ry0, rx1, ry1 = metadata['target_roi_normalized']
    x0, y0, x1, y1 = crop
    _require(int(rx0 * WIDTH) <= x0 <= x1 - 8 and x1 <= math.ceil(rx1 * WIDTH)
             and int(ry0 * HEIGHT) <= y0 <= y1 - 8 and y1 <= math.ceil(ry1 * HEIGHT),
             'Saved crop falls outside the declared source ROI')
    identity = _verify_original_avi(deadline)
    capture = cv2.VideoCapture(str(AVI), cv2.CAP_FFMPEG,
                               [cv2.CAP_PROP_N_THREADS, 1, cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])
    try:
        _require(capture.isOpened() and capture.getBackendName() == 'FFMPEG'
                 and capture.get(cv2.CAP_PROP_FPS) == FPS
                 and capture.get(cv2.CAP_PROP_FRAME_COUNT) == legacy.FRAME_COUNT
                 and capture.get(cv2.CAP_PROP_N_THREADS) == 1, 'Local original AVI capture metadata differs')
        for ordinal in range(LAST_ORDINAL + 1):
            deadline()
            ok, frame = capture.read()
            _require(ok and frame is not None and frame.shape == (HEIGHT, WIDTH, 3)
                     and int(round(capture.get(cv2.CAP_PROP_POS_FRAMES))) - 1 == ordinal,
                     f'Original AVI decode failed at display ordinal {ordinal}')
            if ordinal < FIRST_ORDINAL:
                continue
            _require(sha(frame.tobytes()) == rows[ordinal]['native_bgr_sha256'],
                     f'Original AVI BGR differs from independent native decode at {ordinal}')
            yield ordinal, rgb224(frame, crop).tobytes()
        _require(_identity(AVI.stat()) == identity, 'Original F007 AVI changed during decode')
    finally:
        capture.release()


def authenticate_f007_prepared_rgb(npz_path, *, expected_prepared_sha256, expected_prepared_bytes,
                                   expected_preparation, expected_num_frames, max_seconds=30):
    """Reconstruct RGB for each slot before creating a full replay timing crosswalk."""
    import cv2

    _require(type(max_seconds) in (int, float) and 0 < max_seconds <= 60, 'Finite deadline at most 60 seconds required')
    _require(type(expected_num_frames) is int and 1 <= expected_num_frames <= 16, 'Exact prepared frame count required')
    start_time = time.monotonic()

    def deadline():
        if time.monotonic() - start_time > max_seconds:
            raise TimeoutError('Prepared F007 RGB identity deadline exceeded')

    inspection = inspect_visual_prepared_npz(npz_path, expected_sha256=expected_prepared_sha256,
        expected_bytes=expected_prepared_bytes, sample_id=legacy.SAMPLE, expected_preparation=expected_preparation,
        expected_num_frames=expected_num_frames, max_seconds=max_seconds)
    metadata = inspection['metadata']
    start = Fraction(str(metadata['video_source_start_s']))
    end = start + Fraction(str(metadata['crop_duration_s']))
    _require(FULL_START <= start < end <= FULL_END and metadata['video_fps'] == FPS
             and math.isclose(metadata['video_original_duration_s'], legacy.FRAME_COUNT / FPS, rel_tol=0, abs_tol=1e-9)
             and metadata['target_roi_normalized'] is not None,
             'Prepared video interval, clock or ROI outside the registered full F007 evidence scope')
    readback = legacy._sealed_json(DECODER.read_bytes(), DECODER_SHA)
    rows = {row['display_ordinal']: row for row in readback['rows']}
    _require(list(rows) == list(range(FIRST_ORDINAL, LAST_ORDINAL + 1))
             and readback['source_pins']['original_avi']['sha256'] == legacy.AVI_SHA
             and readback['source_pins']['full_replay_receipt']['sha256'] == FULL_RECEIPT_SHA,
             'Independent native decode report does not cover the full F007 source')
    rgb = _prepared_rgb(Path(npz_path), inspection, deadline)
    stream = _candidates(inspection, rows, deadline)
    try:
        matches = _slot_matches(inspection, rgb, stream)
    finally:
        stream.close()
    slots = []
    for slot, (index, keep, ordinal) in enumerate(zip(inspection['frame_indices'], inspection['frame_mask'], matches)):
        row = rows[ordinal]
        source_time = row['source_time_seconds_rational']
        _require(start <= Fraction(source_time) < end, 'Matched original frame falls outside the declared prepared interval')
        slots.append(dict(prepared_slot=slot, prepared_frame_index=index, valid=keep,
                          recovered_display_ordinal=ordinal, coded_VOP_clock=row['coded_vop_clock'],
                          decoder_original_pts=row['native_decoder_pts'], source_time_rational_seconds=source_time,
                          native_bgr_sha256=row['native_bgr_sha256'],
                          exact_rgb224_sha256=sha(rgb[slot * SLOT_BYTES:(slot + 1) * SLOT_BYTES])))
    evidence = dict(schema_version=1, sample_id=legacy.SAMPLE, case_id=legacy.CASE,
        status='supplied_prepared_RGB_origin_verified_in_registered_F007_window',
        prepared_npz_sha256=inspection['observed_file_sha256'], source_avi_sha256=legacy.AVI_SHA,
        recovered_timeline_sha256=legacy.TIMELINE_SHA, decoder_readback_sha256=DECODER_SHA,
        prepare_recipe_reference_sha256=PREPARE_RECIPE_SHA,
        declared_crop_xyxy=inspection['crop_box_xyxy'], declared_roi_normalized=metadata['target_roi_normalized'],
        prepared_source_interval_seconds=[str(start), str(end)], candidate_native_frames=len(rows),
        transform='native BGR half-open crop, BGR-to-RGB, replicate pad to square, INTER_CUBIC RGB224',
        opencv_version=cv2.__version__, slots=slots, prepared_RGB_matches_registered_native_frames=True,
        production_prepared_npz_qualified=False, production_roi_qualified=False, training_parent_qualified=False,
        physical_lip_synchrony_verified=False, model_calls=0)
    crosswalk = dict(schema_version=1, case_id=legacy.CASE, sample_id=legacy.SAMPLE, fold=0, split='train',
                     target_class='hap', source_avi_sha256=legacy.AVI_SHA, recovered_timeline_sha256=legacy.TIMELINE_SHA,
                     prepared_npz_sha256=inspection['observed_file_sha256'], frame_identity_evidence_sha256=sha(receipt_bytes(evidence)),
                     frames=slots)
    raw = receipt_bytes(crosswalk)
    mapping = map_prepared_frames_to_full_replay(inspection, raw, expected_crosswalk_sha256=sha(raw))
    deadline()
    return dict(pixel_evidence=evidence, crosswalk=crosswalk, full_replay_mapping=mapping)
