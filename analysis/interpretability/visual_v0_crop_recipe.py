"""Conservative readback of the crop coordinates implied by saved FP32 boxes."""

import math
from numbers import Integral, Real
import struct


PREPARE_SOURCE_SHA256 = '27ff45ff4b6578f69710b54a5c53ad195dd014367e5d83a60b437b2b47e1334f'
MARGIN = 1.15
MINIMUM_EXTENT = 8
MAX_BOXES = 16
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1
INT64_MIN, INT64_MAX = -(1 << 63), (1 << 63) - 1
FLOAT32 = struct.Struct('<f')
WORD32 = struct.Struct('<I')
MAX_FINITE_WORD = 0x7f7fffff


def _four(values, label):
    try:
        if len(values) == 4:
            return tuple(values)
    except TypeError:
        pass
    raise ValueError(f'{label} must contain four coordinates')


def _integer(value, lower, upper, label):
    if isinstance(value, bool) or not isinstance(value, Integral) or not lower <= value <= upper:
        raise ValueError(f'{label} must be an integer in [{lower}, {upper}]')
    return int(value)


def _float(value, label):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f'{label} must be a finite real number')
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f'{label} must be a finite real number') from error
    if not math.isfinite(number):
        raise ValueError(f'{label} must be a finite real number')
    return number


def _positive_f32(word):
    return FLOAT32.unpack(WORD32.pack(word))[0]


def _binary32_preimage(value):
    """Closed enclosure of binary64 values that could round to one binary32 word."""
    number = _float(value, 'Saved face coordinate')
    try:
        encoded = FLOAT32.pack(number)
    except (OverflowError, struct.error) as error:
        raise ValueError('Saved face coordinate must be an exact finite binary32 value') from error
    if FLOAT32.unpack(encoded)[0] != value:
        raise ValueError('Saved face coordinate must be an exact finite binary32 value')
    word, = WORD32.unpack(encoded)
    positive = word & 0x7fffffff
    if positive == 0:
        interval = (0.0, math.ldexp(1.0, -150))
    else:
        exact = _positive_f32(positive)
        previous = _positive_f32(positive - 1)
        following = _positive_f32(positive + 1) if positive < MAX_FINITE_WORD else math.ldexp(1.0, 128)
        # Adjacent binary32 midpoints, including the overflow boundary, are
        # exactly representable in binary64. Keep both parity-dependent ties.
        interval = ((previous + exact) / 2, (exact + following) / 2)
    if word >> 31:
        return -interval[1], -interval[0]
    return interval


def _face_intervals(boxes):
    try:
        count = len(boxes)
    except TypeError as error:
        raise ValueError('Expected a finite collection of saved face boxes') from error
    if not 1 <= count <= MAX_BOXES:
        raise ValueError(f'Expected 1–{MAX_BOXES} saved face boxes')
    result = []
    for row in boxes:
        coordinates = _four(row, 'Saved face box')
        preimages = tuple(_binary32_preimage(value) for value in coordinates)
        if coordinates[0] >= coordinates[2] or coordinates[1] >= coordinates[3]:
            raise ValueError('Saved face boxes require positive XYXY extents')
        result.append(preimages)
    return result


def _roi_pixels(normalized_roi, width, height):
    if normalized_roi is None:
        return 0, 0, width, height
    left, top, right, bottom = (_float(value, 'Normalized ROI coordinate')
                                for value in _four(normalized_roi, 'Normalized ROI'))
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError('Normalized ROI must have positive XYXY extents inside [0, 1]')
    # Python binary64 multiplication, truncation, and ceiling match prepare.py.
    return int(left * width), int(top * height), math.ceil(right * width), math.ceil(bottom * height)


def _extrema(boxes, coord, reduce):
    return tuple(reduce(row[coord][bound] for row in boxes) for bound in (0, 1))


def _unclipped_bounds(boxes):
    lo = [_extrema(boxes, axis, min) for axis in (0, 1)]
    hi = [_extrema(boxes, axis, max) for axis in (2, 3)]
    centers = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in zip(lo, hi)]
    widths = [(max(0.0, b[0] - a[1]), b[1] - a[0]) for a, b in zip(lo, hi)]
    # Every binary64 operation below has the same rounding and order as the
    # pinned implementation. Monotone endpoints enclose the feasible values.
    half_minimum = (max(span[0] for span in widths) * MARGIN) / 2
    half_maximum = (max(span[1] for span in widths) * MARGIN) / 2
    lower = [(math.floor(c[0] - half_maximum), math.floor(c[1] - half_minimum)) for c in centers]
    upper = [(math.ceil(c[0] + half_minimum), math.ceil(c[1] + half_maximum)) for c in centers]
    return lower + upper


def _clip(bounds, clip):
    return [tuple(operation(value, edge) for value in interval)
            for interval, edge, operation in zip(bounds, clip, (max, max, min, min))]


def _extent_bounds(bounds):
    return [(hi[0] - lo[1], hi[1] - lo[0]) for lo, hi in zip(bounds[:2], bounds[2:])]


def _within_int64(bounds):
    return all(INT64_MIN <= lo <= hi <= INT64_MAX for lo, hi in bounds)


def audit_crop_recipe(face_boxes_xyxy, declared_crop_xyxy, normalized_roi, width, height):
    """Enclose prepare.py's crop conditional on valid hidden detector boxes.

    Saved face coordinates are exact finite binary32 values, usually decoded
    from a prepared NPZ. The original binary64 coordinates are unknown. A
    singleton final enclosure forces the declared integer crop if processing
    succeeded. Inclusion in a wider enclosure does not construct a witness.
    """
    width = _integer(width, 1, INT64_MAX, 'Image width')
    height = _integer(height, 1, INT64_MAX, 'Image height')
    declared = [_integer(value, INT32_MIN, INT32_MAX, 'Declared crop coordinate')
                for value in _four(declared_crop_xyxy, 'Declared crop')]
    roi = _roi_pixels(normalized_roi, width, height)
    boxes = _face_intervals(face_boxes_xyxy)
    unclipped = _unclipped_bounds(boxes)
    image_bounds = None
    final_bounds = None

    def result(status, reason):
        return dict(schema_version=1, status=status, classification=status, reason=reason,
                    prepare_source_sha256=PREPARE_SOURCE_SHA256, face_box_count=len(boxes),
                    image_size=[width, height], normalized_roi_xyxy=list(roi), declared_crop_xyxy=declared,
                    unclipped_integer_bounds_xyxy=[list(bound) for bound in unclipped],
                    image_clipped_bounds_xyxy=None if image_bounds is None else [list(bound) for bound in image_bounds],
                    coordinate_bounds_xyxy=None if final_bounds is None else [list(bound) for bound in final_bounds],
                    margin_binary64_hex=MARGIN.hex(), minimum_extent=MINIMUM_EXTENT,
                    compatible_witness_proven=False, production_roi_qualified=False,
                    scope='Conservative crop enclosure from rounded metadata, conditional on successful production geometry.')

    roi_width = min(width, roi[2]) - min(width, roi[0])
    roi_height = min(height, roi[3]) - min(height, roi[1])
    if min(roi_width, roi_height) < MINIMUM_EXTENT:
        return result('incompatible', 'detector_region_has_less_than_eight_pixels')
    if not _within_int64(unclipped):
        return result('unresolved', 'possible_numpy_int64_coordinate_cast_overflow')
    image_bounds = _clip(unclipped, (0, 0, width, height))
    final_bounds = _clip(image_bounds, roi)
    image_extents = _extent_bounds(image_bounds)
    final_extents = _extent_bounds(final_bounds)
    if not _within_int64(image_extents) or not _within_int64(final_extents):
        return result('unresolved', 'possible_numpy_int64_extent_overflow')

    # Any accepted crop lies within the image. When dimensions exceed the
    # storage range, refuse cases where narrowing the saved coordinates could
    # depend on overflow rather than treating the declared values as exact.
    if ((width > INT32_MAX or height > INT32_MAX) and
            any(upper > INT32_MAX for _, upper in final_bounds)):
        final_bounds = None
        return result('unresolved', 'possible_saved_int32_crop_cast_overflow')
    if any(upper < MINIMUM_EXTENT for _, upper in image_extents):
        return result('incompatible', 'image_clipped_crop_cannot_reach_minimum_extent')
    if any(upper < MINIMUM_EXTENT for _, upper in final_extents):
        return result('incompatible', 'roi_clipped_crop_cannot_reach_minimum_extent')
    if min(declared[2] - declared[0], declared[3] - declared[1]) < MINIMUM_EXTENT:
        return result('incompatible', 'declared_crop_has_less_than_eight_pixels')
    if any(not lo <= value <= hi for value, (lo, hi) in zip(declared, final_bounds)):
        return result('incompatible', 'declared_coordinate_outside_crop_enclosure')
    if all(lo == hi for lo, hi in final_bounds):
        return result('forced', 'all_clipped_coordinate_bounds_are_singletons')
    return result('unresolved', 'declaration_inside_non_singleton_enclosure')
