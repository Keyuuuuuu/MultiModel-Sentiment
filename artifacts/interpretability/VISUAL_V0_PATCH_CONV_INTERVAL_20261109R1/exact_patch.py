"""Compare selected observed FP32 patch values to exact real dot products."""

from math import prod
import struct

from analysis.interpretability.visual_v0_dyadic_directional import dyadic, word_to_units


FRAME_COUNT = 2
IN_CHANNELS = 3
SIDE = 224
OUT_CHANNELS = 768
PATCH = 16
GRID = SIDE // PATCH
FRAME_SHAPE = (FRAME_COUNT, IN_CHANNELS, SIDE, SIDE)
WEIGHT_SHAPE = (OUT_CHANNELS, IN_CHANNELS, PATCH, PATCH)
OUTPUT_SHAPE = (FRAME_COUNT, OUT_CHANNELS, GRID, GRID)
MAX_AUDITED_POINTS = 72
WORD = struct.Struct('<I')
PATCH_ROW = struct.Struct(f'<{PATCH}I')


def _validate_finite(raw, shape, label):
    if type(raw) is not bytes or len(raw) != WORD.size * prod(shape):
        raise ValueError(f'{label} must be exact little-endian FP32 bytes for shape {shape}')
    if any((word & 0x7f800000) == 0x7f800000 for (word,) in WORD.iter_unpack(raw)):
        raise ValueError(f'{label} contains nonfinite FP32 values')


def _coordinates(values):
    limits = (FRAME_COUNT, OUT_CHANNELS, GRID, GRID)
    if type(values) not in (list, tuple) or not 1 <= len(values) <= MAX_AUDITED_POINTS:
        raise ValueError(f'Choose 1 to {MAX_AUDITED_POINTS} patch coordinates')
    selected = []
    for coordinate in values:
        if (type(coordinate) not in (list, tuple) or len(coordinate) != 4 or
                any(type(value) is not int or not 0 <= value < limit
                    for value, limit in zip(coordinate, limits))):
            raise ValueError('Expected an in-range (frame, channel, patch_y, patch_x) coordinate')
        selected.append(tuple(coordinate))
    if len(set(selected)) != len(selected):
        raise ValueError('Patch coordinates must be unique')
    return selected


def _observations(selected, raw, words):
    if raw is not None:
        if words is not None:
            raise ValueError('Provide either outputs_raw or observed_words')
        _validate_finite(raw, OUTPUT_SHAPE, 'outputs_raw')
        values = []
        for frame, channel, patch_y, patch_x in selected:
            offset = ((frame * OUT_CHANNELS + channel) * GRID + patch_y) * GRID + patch_x
            word, = WORD.unpack_from(raw, WORD.size * offset)
            values.append(word)
        return values
    if type(words) not in (list, tuple) or len(words) != len(selected):
        raise ValueError('Provide one observed binary32 word per coordinate')
    for word in words:
        word_to_units(word)
    return words


def _point(frames, weights, observed_word, coordinate):
    frame, channel, patch_y, patch_x = coordinate
    top, left = patch_y * PATCH, patch_x * PATCH
    dot = 0
    abs_sum = 0
    for input_channel in range(IN_CHANNELS):
        input_plane = (frame * IN_CHANNELS + input_channel) * SIDE * SIDE
        weight_plane = (channel * IN_CHANNELS + input_channel) * PATCH * PATCH
        for ky in range(PATCH):
            input_offset = input_plane + (top + ky) * SIDE + left
            weight_offset = weight_plane + ky * PATCH
            pixels = PATCH_ROW.unpack_from(frames, WORD.size * input_offset)
            coefficients = PATCH_ROW.unpack_from(weights, WORD.size * weight_offset)
            for pixel, weight in zip(pixels, coefficients):
                product = word_to_units(pixel) * word_to_units(weight)
                dot += product
                abs_sum += abs(product)

    observed = word_to_units(observed_word)
    difference = (observed << 149) - dot
    return {
        'coordinate': list(coordinate),
        'observed_word_hex': f'0x{observed_word:08x}',
        'observed': dyadic(observed, -149),
        'exact_dot': dyadic(dot, -298),
        'signed_error_observed_minus_ideal': dyadic(difference, -298),
        'absolute_error': dyadic(abs(difference), -298),
        'sum_absolute_products': dyadic(abs_sum, -298),
    }


def audit_patch_points(*, frames_raw, weights_raw, coordinates, outputs_raw=None, observed_words=None):
    """Return exact point errors for finite FP32 inputs in registration order.

    The ideal operation is no-bias cross-correlation at stride 16, with no
    padding and dilation 1. Each value is coefficient times 2**exponent.
    Use complete outputs or the uint32 words already selected in the same
    coordinate order. These captured points require no kernel model.
    """
    selected = _coordinates(coordinates)
    _validate_finite(frames_raw, FRAME_SHAPE, 'frames_raw')
    _validate_finite(weights_raw, WEIGHT_SHAPE, 'weights_raw')
    observations = _observations(selected, outputs_raw, observed_words)
    return [_point(frames_raw, weights_raw, word, coordinate)
            for word, coordinate in zip(observations, selected)]
