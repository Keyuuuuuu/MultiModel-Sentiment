"""Audit the nominal OpenCV sampling schedule from saved preparation metadata."""

from hashlib import sha256
import math
from pathlib import Path
import re
import struct


PREPARE_SOURCE = Path(__file__).resolve().parents[2] / 'src' / 'avemotion' / 'prepare.py'
PREPARE_SHA256 = '27ff45ff4b6578f69710b54a5c53ad195dd014367e5d83a60b437b2b47e1334f'
MAX_SOURCE_FRAMES = 10_000_000
MAX_SOURCE_SECONDS = 10_000_000
MAX_SOURCE_FPS = 1_000
MAX_PREPARED_SECONDS = 30
MAX_SLOTS = 16
WINDOW_EPSILON = 1e-6


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _bounded_number(value, limit, name):
    _require(type(value) in (int, float) and -limit <= value <= limit and math.isfinite(value),
             f'Expected a finite bounded {name}')
    return float(value)


def _source_pin():
    _require(PREPARE_SOURCE.is_file() and PREPARE_SOURCE.stat().st_size <= 64 * 1024,
             'Pinned preparation source is unavailable')
    _require(sha256(PREPARE_SOURCE.read_bytes()).hexdigest() == PREPARE_SHA256,
             'Original prepare.py source digest differs')


def _slots(inspection):
    count = inspection.get('frame_count')
    _require(type(count) is int and 1 <= count <= MAX_SLOTS, 'Expected one to sixteen prepared slots')
    arrays = [inspection.get(key) for key in ('frame_indices', 'frame_times_s', 'frame_mask')]
    _require(all(type(values) in (list, tuple) and len(values) == count for values in arrays),
             'Prepared index, time, and mask arrays must match the slot count')
    indices, times, mask = arrays
    _require(all(type(index) is int and 0 <= index < MAX_SOURCE_FRAMES for index in indices),
             'Observed indices must be bounded nonnegative integers')
    _require(all(type(value) is bool for value in mask), 'Observed frame mask must contain booleans')
    words = []
    for value in times:
        time = _bounded_number(value, MAX_SOURCE_SECONDS, 'observed nominal time')
        word = struct.pack('<f', time)
        _require(struct.unpack('<f', word)[0] == time, 'Observed time must already be a decoded FP32 word')
        words.append(word)
    return count, list(indices), words, list(mask)


def _schedule(start, duration, fps, frames, slots):
    end = start + duration
    # These operations mirror the pinned NumPy recipe, including the order of
    # binary64 operations and nearest-even rounding before clipping.
    first = math.ceil(start * fps - WINDOW_EPSILON)
    last = math.ceil(end * fps - WINDOW_EPSILON) - 1
    _require(first <= last, 'No nominal frame index inside the prepared window')
    unclipped = []
    for slot in range(slots):
        weighted_center = (slot + .5) * duration
        requested = start + weighted_center / slots
        unclipped.append(round(requested * fps))
    indices = [min(last, max(first, index)) for index in unclipped]
    _require(all(0 <= index < frames for index in indices),
             'Production schedule selects an index outside the independently supplied frame count')
    words = [struct.pack('<f', index / fps - start) for index in indices]
    return first, last, unclipped, indices, words


def audit_frame_schedule(inspection, *, source_fps, source_frame_count):
    """Compare saved slot indices, FP32 nominal times, and masks to prepare.py.

    The caller supplies FPS and frame count independently of the prepared NPZ.
    Agreement is limited to the nominal seek schedule and its saved time words.
    """
    _source_pin()
    _require(type(inspection) is dict and type(inspection.get('metadata')) is dict,
             'Expected prepared NPZ inspection with metadata')
    fps = _bounded_number(source_fps, MAX_SOURCE_FPS, 'independent source FPS')
    _require(fps > 0 and type(source_frame_count) is int and 1 <= source_frame_count <= MAX_SOURCE_FRAMES,
             'Expected positive independent source FPS and bounded integral frame count')
    source_duration = float(source_frame_count) / fps
    _require(0 < source_duration <= MAX_SOURCE_SECONDS, 'Independent source duration outside audit bounds')

    metadata = inspection['metadata']
    declared_fps = _bounded_number(metadata.get('video_fps'), MAX_SOURCE_FPS, 'declared source FPS')
    declared_duration = _bounded_number(metadata.get('video_original_duration_s'), MAX_SOURCE_SECONDS,
                                        'declared source duration')
    start = _bounded_number(metadata.get('video_source_start_s'), MAX_SOURCE_SECONDS, 'prepared source start')
    duration = _bounded_number(metadata.get('crop_duration_s'), MAX_PREPARED_SECONDS, 'prepared duration')
    _require(declared_fps > 0 and declared_duration > 0 and start >= 0 and duration > 0,
             'Prepared source clock or duration is not positive')
    _require(start + duration <= source_duration + WINDOW_EPSILON,
             'Prepared source window extends beyond independently supplied source duration')
    slots, observed, observed_words, mask = _slots(inspection)
    first, last, unclipped, indices, words = _schedule(start, duration, fps, source_frame_count, slots)

    recorded_pins = inspection.get('small_payload_sha256', {})
    _require(type(recorded_pins) is dict, 'Expected small payload digest mapping')
    time_pin = recorded_pins.get('frame_times_s')
    _require(time_pin is None or type(time_pin) is str and re.fullmatch('[a-f0-9]{64}', time_pin),
             'Malformed inspected frame time payload digest')
    observed_time_sha = sha256(b''.join(observed_words)).hexdigest()
    checks = dict(metadata_clock_matches=declared_fps == fps and declared_duration == source_duration,
                  frame_indices_match=observed == indices,
                  float32_time_words_match=observed_words == words,
                  all_true_production_mask=all(mask),
                  inspected_time_payload_matches=time_pin is None or time_pin == observed_time_sha)
    issues = [name for name, passed in checks.items() if not passed]
    return dict(schema_version=1, status='matched_nominal_schedule' if not issues else 'mismatch_nominal_schedule',
                prepare_source_sha256=PREPARE_SHA256, source_fps=fps, source_frame_count=source_frame_count,
                source_duration_s=source_duration, declared_fps=declared_fps, declared_source_duration_s=declared_duration,
                video_source_start_s=start, crop_duration_s=duration, first_in_window=first, last_in_window=last,
                unclipped_frame_indices=unclipped, expected_frame_indices=indices, observed_frame_indices=observed,
                expected_frame_times_f32_le_hex=[word.hex() for word in words],
                observed_frame_times_f32_le_hex=[word.hex() for word in observed_words],
                observed_frame_times_sha256=observed_time_sha, inspected_frame_times_sha256=time_pin,
                expected_frame_mask=[True] * slots, observed_frame_mask=mask, issues=issues, **checks,
                nominal_schedule_matched=not issues, native_pts_verified=False, prepared_RGB_authenticity_verified=False,
                production_roi_verified=False, physical_lip_synchrony_verified=False, trained_visual_parent_bound=False,
                source_video_decodes=0, model_calls=0)
