"""Exact masked-mean and real V0 head reference at captured binary32 frames."""

from fractions import Fraction
import hashlib
import json

from .visual_v0_head_interval import (
    CLASS_COUNT,
    MAX_HIDDEN_SIZE,
    SQRT_PRECISION_BITS,
    WORD_SCALE,
    _decode,
    _epsilon,
    _rational,
    _sqrt_interval,
    certify_visual_v0_head_interval,
)


MAX_FRAMES = 16


def _pool_sums(sequence_raw, mask_raw, hidden_size):
    if (type(mask_raw) is not bytes or not 1 <= len(mask_raw) <= MAX_FRAMES
            or any(keep not in (0, 1) for keep in mask_raw) or not any(mask_raw)):
        raise ValueError("mask_raw must be 1–16 canonical Boolean bytes with at least one valid frame")
    frame_bytes = 4 * hidden_size
    if type(sequence_raw) is not bytes or len(sequence_raw) != len(mask_raw) * frame_bytes:
        raise ValueError("sequence_raw must be exact little-endian binary32 [1,T,hidden_size] bytes")
    sums = [0] * hidden_size
    for frame_index, keep in enumerate(mask_raw):
        if keep:
            start = frame_index * frame_bytes
            frame = _decode(sequence_raw[start:start + frame_bytes], hidden_size, f"valid frame {frame_index}")
            for column, word_units in enumerate(frame):
                sums[column] += word_units
    return sums


def _fraction(record):
    return Fraction(int(record["numerator"]), int(record["denominator"]))


def certify_visual_v0_pool_head_interval(*, sequence_raw, mask_raw, pooled_raw, gamma_raw, beta_raw,
                                         weight_raw, bias_raw, logits_raw, eps, hidden_size=768):
    """Bound the conditional V0 pool/head error for one captured sequence.

    The frame mask is a sequence of canonical bool bytes. Invalid frames are
    ignored before numeric decoding, consistent with masked_fill before the
    real masked sum. Valid frames, the observed pool and all head words must
    be finite little-endian binary32. The ideal pool divides its exact sums
    by the valid count without an intermediate binary32 rounding.

    Inputs and the evaluation head must be bound to actual execution by the
    caller. This computation does not bound how CLIP produced the sequence.
    """
    if type(hidden_size) is not int or not 1 <= hidden_size <= MAX_HIDDEN_SIZE:
        raise ValueError("hidden_size must be an integer between 1 and 768")
    sums = _pool_sums(sequence_raw, mask_raw, hidden_size)
    count = sum(mask_raw)
    denominator = count * WORD_SCALE
    epsilon = _epsilon(eps)
    head_only = certify_visual_v0_head_interval(
        pooled_raw=pooled_raw, gamma_raw=gamma_raw, beta_raw=beta_raw, weight_raw=weight_raw,
        bias_raw=bias_raw, logits_raw=logits_raw, eps=epsilon, hidden_size=hidden_size,
    )
    observed_pool = _decode(pooled_raw, hidden_size, "pooled")
    gamma = _decode(gamma_raw, hidden_size, "gamma")
    beta = _decode(beta_raw, hidden_size, "beta")
    weight = _decode(weight_raw, CLASS_COUNT * hidden_size, "weight")
    bias = _decode(bias_raw, CLASS_COUNT, "bias")
    pool_error = [observed * count - ideal for observed, ideal in zip(observed_pool, sums)]
    pool_exact = not any(pool_error)
    witness = max(range(hidden_size), key=lambda index: abs(pool_error[index]))
    exact_pool = json.dumps(dict(coordinate_numerators=[str(value) for value in sums],
                                 common_denominator=str(denominator)),
                            sort_keys=True, separators=(",", ":")).encode("ascii")

    total = sum(sums)
    mean_denominator = hidden_size * denominator
    mean = Fraction(total, mean_denominator)
    variance = Fraction(hidden_size * sum(value * value for value in sums) - total * total,
                        mean_denominator ** 2)
    sqrt_low, sqrt_high, exponent = _sqrt_interval(variance + epsilon)
    centered = [hidden_size * value - total for value in sums]
    rows = []
    for class_index, head in enumerate(head_only["class_rows"]):
        start = class_index * hidden_size
        weights = weight[start:start + hidden_size]
        offset = Fraction(bias[class_index] * WORD_SCALE + sum(w * b for w, b in zip(weights, beta)),
                          WORD_SCALE ** 2)
        numerator = Fraction(sum(w * g * x for w, g, x in zip(weights, gamma, centered)),
                             mean_denominator * WORD_SCALE ** 2)
        first, second = offset + numerator / sqrt_high, offset + numerator / sqrt_low
        lower, upper = min(first, second), max(first, second)
        actual = _fraction(head["actual_logit"])
        direct = max(abs(actual - lower), abs(actual - upper))
        head_lower, head_upper = (_fraction(head[key]) for key in ("ideal_logit_lower", "ideal_logit_upper"))
        propagation = Fraction(0) if pool_exact else max(abs(head_lower - upper), abs(head_upper - lower))
        rows.append(dict(
            class_index=class_index, actual_logit=head["actual_logit"],
            ideal_logit_lower=_rational(lower), ideal_logit_upper=_rational(upper),
            absolute_error_upper=_rational(direct),
            pooling_propagation_absolute_error_upper=_rational(propagation),
            decomposed_absolute_error_upper=_rational(propagation + _fraction(head["absolute_error_upper"])),
        ))

    return dict(
        schema_version=1,
        status="conditional_pool_and_head_forward_error_interval",
        hidden_size=hidden_size,
        class_count=CLASS_COUNT,
        reference="exact real masked mean, affine LayerNorm, evaluation dropout identity, then real affine linear",
        epsilon=_rational(epsilon),
        pooled_mean=_rational(mean),
        pooled_population_variance=_rational(variance),
        sqrt_variance_plus_eps=dict(lower=_rational(sqrt_low), upper=_rational(sqrt_high),
                                    precision_bits=SQRT_PRECISION_BITS, quantum_exponent=exponent),
        pooling=dict(
            frame_count=len(mask_raw), valid_frame_count=count, invalid_frame_count=len(mask_raw) - count,
            max_absolute_error=_rational(Fraction(abs(pool_error[witness]), denominator)),
            squared_l2_error=_rational(Fraction(sum(value * value for value in pool_error), denominator ** 2)),
            max_absolute_error_coordinate=witness,
            ideal_pooled_coordinate_at_max_error=_rational(Fraction(sums[witness], denominator)),
            observed_pooled_coordinate_at_max_error=_rational(Fraction(observed_pool[witness], WORD_SCALE)),
            ideal_pool_sha256=hashlib.sha256(exact_pool).hexdigest(),
            ideal_pool_hash_encoding="sorted compact ASCII JSON of ordered binary32 unit sums and shared denominator",
        ),
        input_sha256=dict(sequence=hashlib.sha256(sequence_raw).hexdigest(),
                          mask=hashlib.sha256(mask_raw).hexdigest(), **head_only["input_sha256"]),
        head_only=head_only,
        class_rows=rows,
        scope=dict(
            same_captured_frame_sequence_only=True, masked_mean_error_bounded=True,
            conditional_pool_and_head_error_bounded=True, invalid_frame_words_ignored=True,
            actual_torch_execution_authenticated=False, backbone_error_bounded=False,
            full_model_forward_error_provider_available=False, Hessian_norm_provider_available=False,
            third_derivative_norm_provider_available=False, gradient_numerical_quality_qualified=False,
            trained_parent_bound=False,
        ),
    )
