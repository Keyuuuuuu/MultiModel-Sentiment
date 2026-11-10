"""Strict metadata contract for an unverified single-case V0 reference trace.

No tensor, model, media, checkpoint or file reader is imported. Valid metadata
does not authenticate physical execution, a trained parent, class order, ROI,
AV alignment, attribution or authority to run another model call.
"""
from __future__ import annotations
import hashlib
import json
import math
import re

from .visual_v0_token_layout import (
    ENCODER, POOLED, CLASSIFIER, build_visual_v0_token_layout,
)

SCHEMA_VERSION = 1
WORK_PACKAGE = 'VISUAL-V0-REFERENCE-TRACE-001'
CLASSES = ['ang', 'hap', 'neu', 'sad']
MAX_FRAMES = 16
MAX_TENSOR_BYTES = 32 * 1024 * 1024
MAX_SECONDS = 120
TENSOR_NAMES = (
    'input/frames', 'input/frame_mask', 'input/frame_times_s', 'input/labels',
    'module/' + ENCODER, 'module/' + POOLED, 'module/' + CLASSIFIER,
    'output/logits', 'output/probabilities', 'output/sequence', 'output/mask',
)
DTYPE_BYTES = {'torch.float32': 4, 'torch.bool': 1, 'torch.int64': 8}
RECORD_FIELDS = {'name', 'key', 'dtype', 'shape', 'bytes', 'sha256'}
CONTEXT_FIELDS = {
    'sample_id', 'origin', 'partition', 'frame_mask', 'frame_times_s',
    'prepared_duration_s', 'input_kind',
}
STATE_GUARD_FIELDS = {
    'state_before_sha256', 'state_after_sha256', 'buffers_before_sha256',
    'buffers_after_sha256', 'rng_preserved', 'training_flags_restored',
}
TRACE_FIELDS = {
    'schema_version', 'work_package', 'trace_id', 'context', 'branch', 'variant',
    'classes', 'precision', 'device', 'records', 'total_tensor_bytes',
    'elapsed_seconds', 'max_seconds', 'deadline_kind', 'source_sha256',
    'state_guards', 'scope', 'model_forward_calls', 'input_backward_calls',
}


def _require(value, message):
    if not value:
        raise ValueError(message)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _hash(value):
    return type(value) is str and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def canonical_json(value):
    """Canonical UTF-8 metadata; nonfinite floats are never serialized."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(',', ':')).encode('utf-8')


def _identifier(value):
    return type(value) is str and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', value) is not None


def scope_flags():
    """These fixed boundaries cannot be upgraded by a direct caller."""
    return dict(
        reference_trace_only=True,
        input_kind='raw_frames',
        ordinary_eval_forward_not_differentiable_attribution=True,
        actual_model_execution_authenticated=False,
        actual_parent_classes_verified=False,
        real_parent_bound=False,
        protocol_or_media_or_prepared_RGB_authenticated=False,
        source_ROI_identity_verified=False,
        physical_or_global_AV_verified=False,
        attribution_computed=False,
        faithful_explanation_verified=False,
        execution_authorized=False,
        fit_or_test_performed=False,
        eligible_as_paired_AV_parent=False,
        time_coordinate='prepared_crop_relative_seconds_only',
        spatial_coordinate='224x224_prepared_model_input_pixels_not_original_camera_pixels',
        endian='little',
        byte_and_time_limits_are_not_model_resource_admission=True,
    )


def _expected_dtype(name):
    if name in ('input/frame_mask', 'output/mask'):
        return 'torch.bool'
    return 'torch.int64' if name == 'input/labels' else 'torch.float32'


def make_tensor_record(name, shape, dtype, raw_sha256):
    """Build a fixed safe path and shape-byte binding; no payload is opened."""
    _require(type(name) is str and name in TENSOR_NAMES, 'Unknown mandatory visual tensor name')
    _require(type(shape) is list and 1 <= len(shape) <= 5
             and all(type(n) is int and 1 <= n <= 65536 for n in shape),
             'One to five positive integer tensor dimensions required')
    _require(dtype == _expected_dtype(name) and type(dtype) is str,
             'Tensor name has an incompatible dtype')
    _require(_hash(raw_sha256), 'Explicit lowercase raw tensor SHA256 required')
    count = math.prod(shape) * DTYPE_BYTES[dtype]
    _require(0 < count <= MAX_TENSOR_BYTES, 'Tensor exceeds finite raw byte bound')
    return dict(name=name, key=f'tensors/tensor_{TENSOR_NAMES.index(name):04d}.bin',
                dtype=dtype, shape=list(shape), bytes=count, sha256=raw_sha256)


def expected_tensor_shapes(frame_mask):
    """Return exact expected single-case shapes after bounded mask checking."""
    _require(type(frame_mask) is list and len(frame_mask) == 1
             and type(frame_mask[0]) is list and 1 <= len(frame_mask[0]) <= MAX_FRAMES
             and all(type(v) is bool for v in frame_mask[0]) and any(frame_mask[0]),
             'Exactly one sample with one to16 boolean frame-mask entries required')
    t, valid = len(frame_mask[0]), sum(frame_mask[0])
    return {
        'input/frames': [1, t, 3, 224, 224],
        'input/frame_mask': [1, t],
        'input/frame_times_s': [1, t],
        'input/labels': [1],
        'module/' + ENCODER: [valid, 197, 768],
        'module/' + POOLED: [valid, 768],
        'module/' + CLASSIFIER: [1, 4],
        'output/logits': [1, 4],
        'output/probabilities': [1, 4],
        'output/sequence': [1, t, 768],
        'output/mask': [1, t],
    }


def finalize_descriptor(*, trace_id, sample_id, origin, partition, frame_mask,
                        frame_times_s, prepared_duration_s, records,
                        source_sha256, elapsed_seconds, max_seconds,
                        state_before_sha256, state_after_sha256,
                        buffers_before_sha256, buffers_after_sha256,
                        rng_preserved, training_flags_restored):
    """Validate declarations and construct a reference-only trace descriptor.

    A completed operation is a producer claim. The separate reader authenticates
    saved bytes and consistency, never the caller's real-parent provenance.
    """
    _require(partition in ('train', 'val'), 'Visual reference refuses test')
    _require(_identifier(trace_id) and _identifier(sample_id), 'Bounded explicit trace and sample IDs required')
    _require(origin in ('synthetic_fixture', 'provided_model_unverified'),
             'Direct capture origin cannot grant trained-parent provenance')
    shapes = expected_tensor_shapes(frame_mask)
    _require(_finite(prepared_duration_s) and 0 < prepared_duration_s <= 30,
             'Explicit positive prepared duration up to30 seconds required')
    _require(_hash(source_sha256), 'Explicit capture source SHA256 required')
    _require(_finite(max_seconds) and 0 < max_seconds <= MAX_SECONDS
             and _finite(elapsed_seconds) and 0 <= elapsed_seconds <= max_seconds,
             'Finite cooperative elapsed/deadline declaration up to120 seconds required')
    guards = dict(state_before_sha256=state_before_sha256, state_after_sha256=state_after_sha256,
                  buffers_before_sha256=buffers_before_sha256, buffers_after_sha256=buffers_after_sha256,
                  rng_preserved=rng_preserved, training_flags_restored=training_flags_restored)
    _require(all(_hash(guards[k]) for k in STATE_GUARD_FIELDS if k.endswith('_sha256'))
             and state_before_sha256 == state_after_sha256
             and buffers_before_sha256 == buffers_after_sha256
             and rng_preserved is True and training_flags_restored is True,
             'Reference state/buffers/RNG/training flags must be declared unchanged')
    _require(type(records) is list and len(records) == len(TENSOR_NAMES),
             'Exactly eleven mandatory tensor records required')
    by_name = {}
    for record in records:
        _require(type(record) is dict and set(record) == RECORD_FIELDS,
                 'Exact tensor record fields required')
        name = record['name']
        _require(type(name) is str and name in shapes and name not in by_name,
                 'Duplicate or unknown tensor record name')
        expected = make_tensor_record(name, record['shape'], record['dtype'], record['sha256'])
        _require(canonical_json(record) == canonical_json(expected)
                 and record['shape'] == shapes[name], 'Tensor path, dtype, shape or byte declaration differs')
        by_name[name] = expected
    ordered = [by_name[name] for name in TENSOR_NAMES]
    total = sum(r['bytes'] for r in ordered)
    _require(total <= MAX_TENSOR_BYTES, 'Total declared tensor payload exceeds32MiB')
    # Reuse the already separately verified pure index geometry, not a model,
    # old reader, old test or real media. It additionally checks finite times.
    for hook in (ENCODER, POOLED, CLASSIFIER):
        build_visual_v0_token_layout(sample_ids=[sample_id], frame_mask=frame_mask,
            frame_times_s=frame_times_s, prepared_duration_s=[prepared_duration_s],
            hook_name=hook, hook_shape=shapes['module/' + hook], input_kind='raw_frames')
    context = dict(sample_id=sample_id, origin=origin, partition=partition,
                   frame_mask=[list(frame_mask[0])],
                   frame_times_s=[list(frame_times_s[0])],
                   prepared_duration_s=prepared_duration_s, input_kind='raw_frames')
    return dict(schema_version=SCHEMA_VERSION, work_package=WORK_PACKAGE,
        trace_id=trace_id, context=context, branch='visual', variant='v0', classes=list(CLASSES),
        precision='fp32', device='cpu', records=ordered, total_tensor_bytes=total,
        elapsed_seconds=elapsed_seconds, max_seconds=max_seconds,
        deadline_kind='cooperative_checks_only_not_native_operator_interrupt',
        source_sha256=source_sha256, state_guards=guards, scope=scope_flags(),
        model_forward_calls=1, input_backward_calls=0)


def validate_descriptor(trace):
    """Reject changed fields/order/claims without reading any raw tensor."""
    _require(type(trace) is dict and set(trace) == TRACE_FIELDS, 'Exact reference trace fields required')
    context, guards = trace['context'], trace['state_guards']
    _require(type(context) is dict and set(context) == CONTEXT_FIELDS
             and context.get('input_kind') == 'raw_frames', 'Exact raw-frame reference context required')
    _require(type(guards) is dict and set(guards) == STATE_GUARD_FIELDS, 'Exact reference state guards required')
    expected = finalize_descriptor(trace_id=trace['trace_id'],
        sample_id=context['sample_id'], origin=context['origin'], partition=context['partition'],
        frame_mask=context['frame_mask'], frame_times_s=context['frame_times_s'],
        prepared_duration_s=context['prepared_duration_s'], records=trace['records'],
        source_sha256=trace['source_sha256'], elapsed_seconds=trace['elapsed_seconds'],
        max_seconds=trace['max_seconds'], **guards)
    _require(canonical_json(trace) == canonical_json(expected),
             'Trace metadata, fixed scope, canonical record order or call counts differ')
    return expected


def manifest_for_trace(trace, trace_bytes):
    """Build the closed12-member manifest; no separate completion receipt."""
    trace = validate_descriptor(trace)
    _require(type(trace_bytes) is bytes and trace_bytes == canonical_json(trace) + b'\n',
             'Manifest must bind canonical trace JSON with one trailing newline')
    files = {'trace.json': dict(bytes=len(trace_bytes), sha256=hashlib.sha256(trace_bytes).hexdigest())}
    for r in trace['records']:
        files[r['key']] = dict(bytes=r['bytes'], sha256=r['sha256'])
    return dict(schema_version=1, files=files)
