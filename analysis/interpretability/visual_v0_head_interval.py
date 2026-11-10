"""Exact real LayerNorm/affine reference at a captured binary32 head input."""

from fractions import Fraction
import hashlib
import math
import struct

from .visual_v0_dyadic_directional import word_to_units


CLASS_COUNT = 4
MAX_HIDDEN_SIZE = 768
SQRT_PRECISION_BITS = 96
MAX_EPSILON_BITS = 4096
WORD_SCALE = 1 << 149


def _decode(raw, count, name):
    if type(raw) is not bytes or len(raw) != 4 * count:
        raise ValueError(f"{name} must be exactly {count} little-endian binary32 words")
    try:
        return [word_to_units(word) for (word,) in struct.iter_unpack("<I", raw)]
    except ValueError as error:
        raise ValueError(f"{name} must contain only finite binary32 words") from error


def _epsilon(value):
    if type(value) is float and math.isfinite(value):
        value = Fraction.from_float(value)
    if (type(value) is not Fraction or value <= 0 or
            max(value.numerator.bit_length(), value.denominator.bit_length()) > MAX_EPSILON_BITS):
        raise ValueError("eps must be an explicit positive finite float or bounded Fraction")
    return value


def _power_of_two(exponent):
    if exponent >= 0:
        return Fraction(1 << exponent)
    return Fraction(1, 1 << -exponent)


def _floor_log2(value):
    numerator, denominator = value.numerator, value.denominator
    exponent = numerator.bit_length() - denominator.bit_length()
    if (exponent >= 0 and numerator < denominator << exponent or
            exponent < 0 and numerator << -exponent < denominator):
        return exponent - 1
    return exponent


def _sqrt_interval(value):
    """Enclose a positive rational square root on an exact binary grid."""
    exponent = _floor_log2(value) // 2 - SQRT_PRECISION_BITS
    quantum = _power_of_two(exponent)
    scaled_square = value / (quantum * quantum)
    numerator, denominator = scaled_square.numerator, scaled_square.denominator
    lower_units = math.isqrt(numerator // denominator)
    exact = lower_units * lower_units * denominator == numerator
    lower = lower_units * quantum
    upper = lower if exact else (lower_units + 1) * quantum
    return lower, upper, exponent


def _rational(value):
    return {"numerator": str(value.numerator), "denominator": str(value.denominator)}


def certify_visual_v0_head_interval(*, pooled_raw, gamma_raw, beta_raw, weight_raw, bias_raw,
                                    logits_raw, eps, hidden_size=768):
    """Enclose the real LayerNorm and affine head evaluated at the same pooled words.

    Inputs are immutable little-endian finite binary32 bytes. Weights are four
    consecutive rows, each of length hidden_size. The ideal head uses population
    variance, an explicit positive epsilon, affine LayerNorm and evaluation-mode
    dropout identity. A float epsilon denotes its exact binary64 value.

    This function checks arithmetic and input format. A caller must bind the
    supplied words to an actual head execution and its evaluation configuration.
    """
    if type(hidden_size) is not int or not 1 <= hidden_size <= MAX_HIDDEN_SIZE:
        raise ValueError("hidden_size must be an integer between 1 and 768")
    epsilon = _epsilon(eps)
    raw = {
        "pooled": (pooled_raw, hidden_size),
        "gamma": (gamma_raw, hidden_size),
        "beta": (beta_raw, hidden_size),
        "weight": (weight_raw, CLASS_COUNT * hidden_size),
        "bias": (bias_raw, CLASS_COUNT),
        "logits": (logits_raw, CLASS_COUNT),
    }
    decoded = {name: _decode(data, count, name) for name, (data, count) in raw.items()}
    pooled, gamma, beta = (decoded[name] for name in ("pooled", "gamma", "beta"))
    weight, bias, logits = (decoded[name] for name in ("weight", "bias", "logits"))
    total = sum(pooled)
    pooled_mean = Fraction(total, hidden_size * WORD_SCALE)
    variance_numerator = hidden_size * sum(x * x for x in pooled) - total * total
    variance = Fraction(variance_numerator, (hidden_size * WORD_SCALE) ** 2)
    sqrt_low, sqrt_high, exponent = _sqrt_interval(variance + epsilon)
    centered = [hidden_size * x - total for x in pooled]

    rows = []
    for class_index in range(CLASS_COUNT):
        start = class_index * hidden_size
        row_weights = weight[start:start + hidden_size]
        offset = Fraction(bias[class_index] * WORD_SCALE + sum(w * b for w, b in zip(row_weights, beta)),
                          WORD_SCALE ** 2)
        numerator = Fraction(sum(w * g * x for w, g, x in zip(row_weights, gamma, centered)),
                             hidden_size * WORD_SCALE ** 3)
        # The reciprocal is decreasing. A negative numerator reverses the
        # endpoint order, so explicitly order the two exact rational values.
        first, second = offset + numerator / sqrt_high, offset + numerator / sqrt_low
        lower, upper = min(first, second), max(first, second)
        actual = Fraction(logits[class_index], WORD_SCALE)
        error = max(abs(actual - lower), abs(actual - upper))
        rows.append(dict(class_index=class_index, actual_logit=_rational(actual),
                         ideal_logit_lower=_rational(lower), ideal_logit_upper=_rational(upper),
                         absolute_error_upper=_rational(error)))

    return dict(
        schema_version=1,
        status="conditional_head_forward_error_interval",
        hidden_size=hidden_size,
        class_count=CLASS_COUNT,
        reference="real LayerNorm with affine gamma and beta, evaluation dropout identity, then real affine linear",
        epsilon=_rational(epsilon),
        pooled_mean=_rational(pooled_mean),
        pooled_population_variance=_rational(variance),
        sqrt_variance_plus_eps=dict(lower=_rational(sqrt_low), upper=_rational(sqrt_high),
                                    precision_bits=SQRT_PRECISION_BITS, quantum_exponent=exponent),
        input_sha256={name: hashlib.sha256(data).hexdigest() for name, (data, _) in raw.items()},
        class_rows=rows,
        scope=dict(same_captured_pooled_input_only=True, actual_torch_execution_authenticated=False,
                   pooling_error_bounded=False, backbone_error_bounded=False,
                   full_model_forward_error_provider_available=False, Hessian_norm_provider_available=False,
                   third_derivative_norm_provider_available=False, gradient_numerical_quality_qualified=False,
                   trained_parent_bound=False),
    )
