"""Strict stdlib contracts for runtime RGB lookup tables and byte exports.

LUT evidence is a declaration until independently checked. Even a verified
runtime probe is an engineering check, not parent, numeric or run admission.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct

LUT_WORK_PACKAGE = 'VISUAL-V0-RUNTIME-EVAL-RGB-LUT-001'
EXPORT_WORK_PACKAGE = 'VISUAL-V0-FIXED-EVAL-RGB-EXPORT-001'
RUNTIME_DATASET_SOURCE_SHA256 = '4c904d79de24ff07afe827e14e493b9d37845196cea5a7a947354110a058dc79'
CLASSES = ['ang', 'hap', 'neu', 'sad']
MAX_LUT_BYTES = 64 * 1024
MAX_OUTPUT_BYTES = 16 * 1024 * 1024
SOURCE_NAMES = (
    'analysis/interpretability/visual_v0_rgb_export.py',
    'analysis/interpretability/visual_v0_rgb_export_contract.py',
    'analysis/interpretability/visual_v0_prepared_npz.py',
)
NORMALIZATION_CONSTANTS = dict(mean=[.48145466, .4578275, .40821073],
    std=[.26862954, .26130258, .27577711])
ANALYSIS_VIEW = dict(training=False, horizontal_flip=False, precision='fp32',
    input_layout='THWC_uint8_RGB', output_layout='TCHW_FP32')
LUT_FIELDS = {'schema_version', 'work_package', 'kind', 'dataset_source_sha256',
    'torch_version', 'normalization_constants', 'analysis_view', 'channel_order',
    'raw_values', 'lookup_bits_le', 'probe_evidence', 'generation_scope'}
EXPORT_FIELDS = {'schema_version', 'work_package', 'context', 'source_prepared',
    'normalization', 'records', 'source_sha256', 'elapsed_seconds', 'max_seconds',
    'deadline_kind', 'scope'}
CONTEXT_FIELDS = {'sample_id', 'partition', 'origin', 'label_index', 'classes',
    'frame_count', 'frame_mask', 'frame_times_s', 'prepared_duration_s', 'preparation_metadata_sha256'}
PREPARED_FIELDS = {'sha256', 'bytes', 'frames_npy_header_sha256', 'frames_npy_member_bytes',
    'frames_npy_payload_bytes', 'frames_npy_CRC32', 'full_frames_npy_CRC_verified', 'audio_payload_CRC_verified'}
NORMALIZATION_FIELDS = {'lut_sha256', 'lut_bytes', 'lut_kind', 'mode',
    'all_frames_including_mask_false_normalized', 'historical_training_probability_reproduction_claim'}
RECORD_NAMES = ('frames', 'source_RGB', 'frame_mask', 'frame_times_s', 'labels')
RECORD_FIELDS = {'name', 'key', 'dtype', 'shape', 'bytes', 'sha256'}
MEMBER_KEYS = {'export.json', 'frames.bin', 'source_RGB.bin', 'frame_mask.bin',
    'frame_times_s.bin', 'labels.bin', 'normalization_lut.json'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_export_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(',', ':')).encode('utf-8')


def _hex(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _fp32(value):
    if type(value) is not float or not math.isfinite(value):
        return False
    try:
        return struct.unpack('<f', struct.pack('<f', value))[0] == value
    except (struct.error, OverflowError):
        return False


def lut_scope_flags():
    return dict(engineering_lookup_data_only=True, model_forwards=0, input_backwards=0,
        actual_dataset_execution_authenticated=False, trained_parent_bound=False,
        raw_media_or_RGB_provenance_authenticated=False, physical_or_global_AV_verified=False,
        real_visual_numeric_admission=False, resource_admission=False,
        execution_authorized=False, historical_training_probability_reproduced=False,
        general_Torch_kernel_or_formal_rounding_proof=False)


def build_normalization_lut(*, kind, dataset_source_sha256, torch_version,
        lookup_bits_le, probe_source_sha256):
    runtime = kind == 'runtime_EmotionDataset_eval'
    _require(runtime or kind == 'unit_only_fixture', 'Explicit runtime or unit-only LUT kind required')
    _require(_hex(dataset_source_sha256) and _hex(probe_source_sha256), 'Explicit dataset/probe source pins required')
    _require(not runtime or dataset_source_sha256 == RUNTIME_DATASET_SOURCE_SHA256,
        'Runtime LUT must bind the explicitly reviewed EmotionDataset source version')
    _require(type(torch_version) is str and 1 <= len(torch_version) <= 128
        and all(ord(value) >= 32 for value in torch_version), 'Bounded declared Torch runtime version required')
    _require(type(lookup_bits_le) is list and len(lookup_bits_le) == 3
        and all(type(row) is list and len(row) == 256 for row in lookup_bits_le), 'Exactly three RGB rows of256 F32 bit strings required')
    for row in lookup_bits_le:
        for bits in row:
            _require(type(bits) is str and re.fullmatch('[0-9a-f]{8}', bits) is not None
                and math.isfinite(struct.unpack('<f', bytes.fromhex(bits))[0]), 'Finite little-endian F32 LUT bit strings required')
    return dict(schema_version=1, work_package=LUT_WORK_PACKAGE, kind=kind,
        dataset_source_sha256=dataset_source_sha256, torch_version=torch_version,
        normalization_constants={key: list(values) for key, values in NORMALIZATION_CONSTANTS.items()},
        analysis_view=dict(ANALYSIS_VIEW), channel_order=['R', 'G', 'B'],
        raw_values=dict(start=0, stop_exclusive=256, step=1),
        lookup_bits_le=[list(row) for row in lookup_bits_le],
        probe_evidence=dict(probe_source_sha256=probe_source_sha256,
            position_parity_frame_counts=[1, 3, 16] if runtime else [],
            all_positions_bits_equal=runtime, dtype_and_layout_checked=runtime),
        generation_scope=lut_scope_flags())


def validate_normalization_lut(value):
    _require(type(value) is dict and set(value) == LUT_FIELDS, 'Exact closed normalization LUT fields required')
    evidence = value['probe_evidence']
    _require(type(evidence) is dict and set(evidence) == {'probe_source_sha256',
        'position_parity_frame_counts', 'all_positions_bits_equal', 'dtype_and_layout_checked'}, 'Exact LUT probe evidence fields required')
    expected = build_normalization_lut(kind=value['kind'], dataset_source_sha256=value['dataset_source_sha256'],
        torch_version=value['torch_version'], lookup_bits_le=value['lookup_bits_le'],
        probe_source_sha256=evidence['probe_source_sha256'])
    _require(canonical_export_json(value) == canonical_export_json(expected), 'LUT constants, order, evidence declarations or scope changed')
    return expected


def export_scope_flags():
    return dict(byte_export_only=True, full_RGB_payload_read=True,
        fixed_eval_no_flip=True, invalid_frame_RGB_is_normalized_not_forced_zero=True,
        model_forwards=0, input_backwards=0, trained_parent_bound=False,
        actual_parent_classes_authenticated=False, prepared_RGB_authenticity_verified=False,
        source_ROI_identity_verified=False, physical_or_global_AV_verified=False,
        real_visual_numeric_admission=False, resource_admission=False,
        execution_authorized=False, historical_training_probability_reproduced=False,
        general_Torch_kernel_or_formal_rounding_proof=False)


def make_export_record(name, count, sha256):
    _require(name in RECORD_NAMES and type(count) is int and 1 <= count <= 16 and _hex(sha256),
        'Fixed exported record name, frame count and SHA required')
    shapes = dict(frames=[1, count, 3, 224, 224], source_RGB=[count, 224, 224, 3],
        frame_mask=[1, count], frame_times_s=[1, count], labels=[1])
    dtypes = dict(frames='<f4', source_RGB='|u1', frame_mask='|b1', frame_times_s='<f4', labels='<i8')
    widths = dict(frames=4, source_RGB=1, frame_mask=1, frame_times_s=4, labels=8)
    return dict(name=name, key=name + '.bin', dtype=dtypes[name], shape=shapes[name],
        bytes=math.prod(shapes[name]) * widths[name], sha256=sha256)


def validate_visual_v0_rgb_export_descriptor(value):
    _require(type(value) is dict and set(value) == EXPORT_FIELDS, 'Exact RGB export descriptor fields required')
    _require(type(value['schema_version']) is int and value['schema_version'] == 1
        and value['work_package'] == EXPORT_WORK_PACKAGE, 'RGB export schema1 work package required')
    context = value['context']
    _require(type(context) is dict and set(context) == CONTEXT_FIELDS, 'Exact exported sample context required')
    _require(type(context['sample_id']) is str and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', context['sample_id'])
        and context['partition'] in ('train', 'val')
        and context['origin'] in ('synthetic_fixture', 'provided_prepared_unverified'), 'One unverified train/val sample required')
    _require(type(context['label_index']) is int and 0 <= context['label_index'] < 4 and context['classes'] == CLASSES,
        'Fixed four-class initial label required')
    count = context['frame_count']
    _require(type(count) is int and 1 <= count <= 16, 'One to16 original frames required')
    mask, times = context['frame_mask'], context['frame_times_s']
    _require(type(mask) is list and len(mask) == count and all(type(keep) is bool for keep in mask) and any(mask), 'Aligned canonical nonempty mask required')
    _require(type(times) is list and len(times) == count and all(_fp32(time) for time in times), 'Aligned actual finite F32 frame times required')
    duration = context['prepared_duration_s']
    valid_times = [time for time, keep in zip(times, mask) if keep]
    _require(_finite(duration) and 0 < duration <= 30 and valid_times == sorted(valid_times)
        and all(0 <= time <= duration for time in valid_times) and _hex(context['preparation_metadata_sha256']),
        'Bounded crop-relative timing and preparation metadata pin required')
    prepared = value['source_prepared']
    _require(type(prepared) is dict and set(prepared) == PREPARED_FIELDS, 'Exact source prepared file/frame declaration required')
    _require(_hex(prepared['sha256']) and _hex(prepared['frames_npy_header_sha256'])
        and type(prepared['bytes']) is int and 0 < prepared['bytes'] <= 64 * 1024 * 1024,
        'Bounded source NPZ SHA/size and NPY header SHA required')
    payload_bytes = count * 224 * 224 * 3
    _require(type(prepared['frames_npy_payload_bytes']) is int and prepared['frames_npy_payload_bytes'] == payload_bytes
        and type(prepared['frames_npy_member_bytes']) is int
        and payload_bytes + 10 <= prepared['frames_npy_member_bytes'] <= payload_bytes + 16396,
        'Exact RGB payload and bounded NPY header/member bytes required')
    _require(type(prepared['frames_npy_CRC32']) is int and 0 <= prepared['frames_npy_CRC32'] <= 0xffffffff
        and prepared['full_frames_npy_CRC_verified'] is True and prepared['audio_payload_CRC_verified'] is False,
        'Only complete frames NPY CRC is verified, never unread audio payload')
    normalization = value['normalization']
    _require(type(normalization) is dict and set(normalization) == NORMALIZATION_FIELDS
        and _hex(normalization['lut_sha256']) and type(normalization['lut_bytes']) is int
        and 0 < normalization['lut_bytes'] <= MAX_LUT_BYTES
        and normalization['lut_kind'] in ('runtime_EmotionDataset_eval', 'unit_only_fixture')
        and normalization['mode'] == 'fixed_eval_per_channel_runtime_LUT_no_flip'
        and normalization['all_frames_including_mask_false_normalized'] is True
        and normalization['historical_training_probability_reproduction_claim'] is False,
        'Exact fixed-eval LUT binding and restricted semantics required')
    _require(normalization['lut_kind'] != 'unit_only_fixture' or context['origin'] == 'synthetic_fixture',
        'Unit-only LUT descriptors cannot qualify provided prepared inputs')
    records = value['records']
    _require(type(records) is list and len(records) == 5, 'Exactly five exported binary records required')
    for name, row in zip(RECORD_NAMES, records):
        _require(type(row) is dict and set(row) == RECORD_FIELDS, 'Exact export record fields required')
        expected = make_export_record(name, count, row['sha256'])
        _require(canonical_export_json(row) == canonical_export_json(expected), 'Export record order/path/dtype/shape/size changed')
    _require(type(value['source_sha256']) is dict and set(value['source_sha256']) == set(SOURCE_NAMES)
        and all(_hex(pin) for pin in value['source_sha256'].values()), 'Exact exporter/contract/inspector source pins required')
    _require(_finite(value['max_seconds']) and 0 < value['max_seconds'] <= 60
        and _finite(value['elapsed_seconds']) and 0 <= value['elapsed_seconds'] <= value['max_seconds']
        and value['deadline_kind'] == 'cooperative_checks_not_native_operator_interrupt', 'Finite cooperative export elapsed/deadline required')
    _require(type(value['scope']) is dict and canonical_export_json(value['scope']) == canonical_export_json(export_scope_flags()),
        'Export scope cannot be promoted')
    return json.loads(canonical_export_json(value))
