"""Byte-exact, model-free edits of a validated visual-V0 control plan.

This module writes positive F32 zero in the declared normalized-input support.
It does not evaluate a model or establish that this replacement is neutral.
"""
from __future__ import annotations

import hashlib
import math
import struct

from .visual_v0_control_plan import (
    canonical_plan_sha256,
    validate_visual_v0_control_plan,
)


_H = 224
_W = 224
_CHANNELS = 3
_SCALAR_BYTES = 4
_FRAME_BYTES = _CHANNELS * _H * _W * _SCALAR_BYTES
_POSITIVE_ZERO = bytes.fromhex('00000000')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _row_spans(row):
    """Return increasing, disjoint byte spans in [1,T,3,224,224] order."""
    if row['box_xyxy'] is None:
        return []
    x0, y0, x1, y1 = row['box_xyxy']
    spans = []
    for frame in row['frame_indices']:
        for channel in range(_CHANNELS):
            for y in range(y0, y1):
                start = (((frame * _CHANNELS + channel) * _H + y) * _W + x0) * _SCALAR_BYTES
                stop = start + (x1 - x0) * _SCALAR_BYTES
                spans.append((start, stop))
    return sorted(spans)


def _outside_spans_preserved(original, edited, spans):
    cursor = 0
    for start, stop in spans:
        if original[cursor:start] != edited[cursor:start]:
            return False
        cursor = stop
    return original[cursor:] == edited[cursor:]


def edit_visual_v0_control_bytes(original_raw: bytes, plan, condition_name):
    """Apply one canonical condition and return ``{'raw': bytes, 'record': dict}``.

    Input bytes are little-endian F32 normalized model inputs. Nonfinite values
    are refused everywhere, including masked frames. Original bytes, including
    negative zero outside support, are preserved without numeric re-encoding.
    Requested support counts describe writes; actual changes compare F32 bits.
    """
    canonical = validate_visual_v0_control_plan(plan)
    _require(type(original_raw) is bytes, 'Original input must be immutable bytes')
    _require(type(condition_name) is str, 'A named canonical condition is required')
    conditions = canonical['conditions']
    matching = [row for row in conditions if row['name'] == condition_name]
    _require(len(matching) == 1, 'Unknown canonical visual control condition')
    row = matching[0]
    inputs = canonical['inputs']
    frame_count = canonical['frame_shape'][1]
    _require(len(original_raw) == frame_count * _FRAME_BYTES,
        'Raw byte length must match exact 1T3x224x224 little-F32 shape')
    input_sha = _sha(original_raw)
    _require(input_sha == inputs['input_frames_sha256'], 'Original raw input SHA256 differs from plan')
    _require(all(math.isfinite(value[0]) for value in struct.iter_unpack('<f', original_raw)),
        'All original visual F32 scalars, including invalid frames, must be finite')

    spans = _row_spans(row)
    previous = 0
    for start, stop in spans:
        _require(previous <= start < stop <= len(original_raw), 'Control support spans must be disjoint and bounded')
        previous = stop
    written = sum((stop - start) // _SCALAR_BYTES for start, stop in spans)
    _require(written == row['requested_support_scalars'], 'Canonical requested support differs from byte spans')
    _require(written == _CHANNELS * row['requested_support_spatial_pixels'],
        'Spatial support must expand into all three channels')
    edited = bytearray(original_raw)
    changed = 0
    for start, stop in spans:
        before = original_raw[start:stop]
        changed += sum(before[offset:offset + _SCALAR_BYTES] != _POSITIVE_ZERO
            for offset in range(0, len(before), _SCALAR_BYTES))
        edited[start:stop] = _POSITIVE_ZERO * ((stop - start) // _SCALAR_BYTES)
    output = bytes(edited)

    outside_preserved = _outside_spans_preserved(original_raw, output, spans)
    invalid_frames = [index for index, valid in enumerate(inputs['frame_mask']) if not valid]
    invalid_preserved = all(
        original_raw[index * _FRAME_BYTES:(index + 1) * _FRAME_BYTES]
        == output[index * _FRAME_BYTES:(index + 1) * _FRAME_BYTES]
        for index in invalid_frames)
    support_is_positive_zero = all(output[start:stop] == _POSITIVE_ZERO * ((stop - start) // _SCALAR_BYTES)
        for start, stop in spans)
    _require(len(output) == len(original_raw) and outside_preserved and invalid_preserved and support_is_positive_zero,
        'Byte-edit preservation invariant failed')
    _require(_sha(original_raw) == input_sha, 'Original raw input must remain unchanged')

    record = dict(schema_version=1, editor_id='VISUAL_V0_POSITIVE_ZERO_BYTE_EDITOR_V1',
        plan_id=inputs['plan_id'], sample_id=inputs['sample_id'], partition=inputs['partition'],
        origin=inputs['origin'], label_index=inputs['label_index'],
        frame_shape=list(canonical['frame_shape']), raw_encoding='little_endian_FP32_contiguous_1T3HW',
        original_input_sha256=input_sha, canonical_plan_sha256=canonical_plan_sha256(canonical),
        output_sha256=_sha(output), condition_name=condition_name,
        frame_indices=list(row['frame_indices']),
        box_xyxy=None if row['box_xyxy'] is None else list(row['box_xyxy']),
        requested_support_spatial_pixels=row['requested_support_spatial_pixels'],
        requested_support_scalars=row['requested_support_scalars'],
        actually_written_scalars=written, actual_changed_scalars=changed,
        actual_changed_scalar_definition='four_original_bytes_differ_from_positive_FP32_zero',
        support_is_positive_FP32_zero=support_is_positive_zero,
        outside_support_bytes_preserved=outside_preserved,
        invalid_frame_count=len(invalid_frames), invalid_frame_bytes_preserved=invalid_preserved,
        original_input_immutable_and_preserved=True, output_all_finite=True,
        replacement_hex_little_endian='00000000',
        replacement_semantics='positive_FP32_zero_in_normalized_model_input_coordinates',
        replacement_is_claimed_neutral_face=False,
        matched_support_does_not_claim_matched_energy_or_physical_duration_or_ROI=True,
        neural_model_forwards=0, input_backwards=0,
        real_trained_parent_bound=False, trained_parent_analysis_complete=False,
        real_numeric_admission=False, real_visual_numeric_admission=False,
        ROI_alignment_certified=False, audiovisual_alignment_certified=False,
        visual_faithfulness_verified=False, execution_authorized=False)
    return dict(raw=output, record=record)
