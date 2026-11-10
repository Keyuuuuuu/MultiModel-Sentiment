"""Check F007's archived preparation recipe before binding pixels to native replay."""

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import time

from .f007_prepared_rgb_identity import (
    DECODER, DECODER_SHA, FPS, HEIGHT, WIDTH, authenticate_f007_prepared_rgb,
)
from .f007_visual_full_timeline import FULL_END, FULL_START
from .f007_visual_timeline_handoff import AVI_SHA, CASE, FRAME_COUNT, ROOT, SAMPLE
from .visual_v0_crop_recipe import PREPARE_SOURCE_SHA256, audit_crop_recipe
from .visual_v0_frame_schedule import audit_frame_schedule
from .visual_v0_prepared_npz import inspect_visual_prepared_npz


PREPARE_SOURCE = ROOT / 'src/avemotion/prepare.py'
AUDIT_ID = 'F007-VISUAL-V0-PREPARATION-RECIPE-001'


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def pinned(path, expected):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, f'Sealed preparation evidence differs: {path.name}')
    return raw


def audit_f007_inspection(inspection):
    """Apply the independent recipe audit to inspected provenance metadata."""
    pinned(PREPARE_SOURCE, PREPARE_SOURCE_SHA256)
    decoder = json.loads(pinned(DECODER, DECODER_SHA))
    clock = decoder['opencv']
    require(decoder['sample_id'] == SAMPLE and decoder['source_pins']['original_avi']['sha256'] == AVI_SHA and
            (clock['nominal_fps'], clock['reported_frame_count']) == (FPS, FRAME_COUNT),
            'Sealed F007 nominal capture metadata differs')
    metadata = inspection['metadata']
    require(metadata['sample_id'] == SAMPLE and metadata['target_roi_normalized'] is not None and
            metadata['target_identity_source'] == 'manually_confirmed_roi' and
            metadata['temporal_policy'] == 'fixed_center_shared_window' and
            metadata['crop_policy'] == 'clip_union_square_margin_1.15_target_clipped_replicate_letterbox',
            'F007 declared ROI and original preparation recipe required')
    start = Fraction(str(metadata['video_source_start_s']))
    end = start + Fraction(str(metadata['crop_duration_s']))
    require(FULL_START <= start < end <= FULL_END, 'Prepared interval leaves the registered full F007 window')
    require(inspection['frame_count'] == len(inspection['face_boxes_xyxy']), 'One archived face box per slot required')
    crop = audit_crop_recipe(inspection['face_boxes_xyxy'], inspection['crop_box_xyxy'],
                             metadata['target_roi_normalized'], WIDTH, HEIGHT)
    schedule = audit_frame_schedule(inspection, source_fps=clock['nominal_fps'],
                                    source_frame_count=clock['reported_frame_count'])
    passed = crop['status'] == 'forced' and schedule['status'] == 'matched_nominal_schedule'
    return dict(schema_version=1, work_package=AUDIT_ID, case_id=CASE, sample_id=SAMPLE,
                status='ready_for_pixel_origin_check' if passed else 'recipe_requires_resolution',
                recipe_gate_passed=passed, crop=crop, frame_schedule=schedule,
                prepared_npz_sha256=inspection['observed_file_sha256'],
                prepared_source_interval_s=[str(start), str(end)], prepare_source_sha256=PREPARE_SOURCE_SHA256,
                decoder_metadata_receipt_sha256=DECODER_SHA, source_avi_sha256=AVI_SHA,
                prepared_RGB_matches_registered_native_frames=False,
                prepared_frame_indices_match_native_ordinals=False,
                production_prepared_npz_qualified=False, production_roi_qualified=False,
                trained_visual_parent_bound=False, physical_lip_synchrony_verified=False, model_calls=0)


def audit_f007_prepared_npz(path, *, expected_prepared_sha256, expected_prepared_bytes, expected_preparation,
                           expected_num_frames, verify_pixels=False, max_seconds=30):
    """Inspect a pinned prepared archive, optionally matching its complete RGB payload."""
    require(type(verify_pixels) is bool and type(max_seconds) in (int, float) and math.isfinite(max_seconds) and
            0 < max_seconds <= 60 and type(expected_num_frames) is int and 1 <= expected_num_frames <= 16,
            'Explicit bounded frame count, Boolean pixel check and finite deadline required')
    deadline = time.monotonic() + max_seconds
    path = Path(path)
    inspection = inspect_visual_prepared_npz(path, expected_sha256=expected_prepared_sha256,
        expected_bytes=expected_prepared_bytes, sample_id=SAMPLE, expected_preparation=expected_preparation,
        expected_num_frames=expected_num_frames, max_seconds=max_seconds)
    audit = audit_f007_inspection(inspection)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('F007 preparation audit deadline exceeded')
    if not verify_pixels:
        return audit
    require(audit['recipe_gate_passed'], 'Resolve crop recipe and nominal frame schedule before pixel binding')
    origin = authenticate_f007_prepared_rgb(path, expected_prepared_sha256=expected_prepared_sha256,
        expected_prepared_bytes=expected_prepared_bytes, expected_preparation=inspection['metadata'],
        expected_num_frames=expected_num_frames, max_seconds=remaining)
    frames = origin['crosswalk']['frames']
    indices = audit['frame_schedule']['expected_frame_indices']
    require(origin['crosswalk']['prepared_npz_sha256'] == audit['prepared_npz_sha256'] and
            origin['pixel_evidence']['declared_crop_xyxy'] == inspection['crop_box_xyxy'] and
            origin['pixel_evidence']['prepared_RGB_matches_registered_native_frames'] is True and
            [row['prepared_frame_index'] for row in frames] == [row['recovered_display_ordinal'] for row in frames] == indices,
            'Prepared indices and independently recovered original display ordinals disagree')
    if time.monotonic() > deadline:
        raise TimeoutError('F007 preparation and pixel-origin audit deadline exceeded')
    audit.update(status='recipe_and_pixel_origin_match', prepared_RGB_matches_registered_native_frames=True,
                 prepared_frame_indices_match_native_ordinals=True, pixel_binding=origin)
    return audit
