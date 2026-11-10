"""Bounded stdlib verification of six saved visual-input byte conditions.

The independent scalar support walk never imports or invokes the byte editor.
Saved-byte integrity is not model execution, parent provenance, ROI/AV evidence,
an identity-forward gate or a scientific explanation-quality certificate.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import struct

from .visual_v0_control_plan import (
    CONDITIONS, canonical_control_json, canonical_plan_sha256,
    validate_visual_v0_control_plan,
)

MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_CASE_BYTES = 256 * 1024
MAX_MANIFEST_BYTES = 64 * 1024
FRAME_BYTES = 3 * 224 * 224 * 4
MAX_FRAME_BYTES = 16 * FRAME_BYTES
ZERO = b'\x00\x00\x00\x00'
FRAME_KEYS = {f'frames/{name}.bin' for name in CONDITIONS}
INPUT_KEYS = {'inputs/frame_mask.bin', 'inputs/frame_times_s.bin', 'inputs/labels.bin'}
EXPECTED_MEMBERS = {'case.json'} | FRAME_KEYS | INPUT_KEYS
CASE_FIELDS = {'schema_version', 'work_package', 'plan', 'records', 'source_sha256', 'scope'}
CASE_SCOPE = dict(byte_edits_only=True, actual_model_forwards_computed=False,
    trained_parent_bound=False, real_visual_numeric_admission=False,
    ROI_or_physical_AV_verified=False, execution_authorized=False)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _hex(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _pairs(items):
    result = {}
    for key, value in items:
        _require(key not in result, 'Duplicate JSON keys refused')
        result[key] = value
    return result


def _json(raw):
    def constant(_value):
        raise ValueError('Nonfinite JSON constants refused')
    try:
        value = json.loads(raw, object_pairs_hook=_pairs, parse_constant=constant)
        canonical_control_json(value)  # Also rejects exponent overflow to infinity.
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, OverflowError) as error:
        raise ValueError('Bounded finite UTF-8 JSON required') from error
    return value


def _linked(path):
    return path.is_symlink() or bool(getattr(path, 'is_junction', lambda: False)())


def _identity(path):
    info = path.stat()
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _regular(path, limit):
    _require(path.is_file() and not _linked(path), 'Regular unlinked case file required')
    before = _identity(path)
    _require(0 < before[2] <= limit, 'Case file exceeds finite size bound')
    raw = path.read_bytes()
    _require(path.is_file() and not _linked(path) and _identity(path) == before
        and len(raw) == before[2], 'Case file changed while read')
    return raw, before


def _inventory(directory):
    directory = directory.absolute()
    _require(directory.is_dir() and not _linked(directory), 'Regular unlinked case directory required')
    _require(not any(_linked(parent) for parent in directory.parents), 'Linked case ancestor refused')
    root = directory.resolve()
    top = list(itertools.islice(root.iterdir(), 5))
    _require(len(top) == 4 and {p.name for p in top} == {'case.json', 'manifest.json', 'inputs', 'frames'}
        and all(not _linked(p) for p in top), 'Exact closed case root inventory required')
    for name, expected in [('inputs', INPUT_KEYS), ('frames', FRAME_KEYS)]:
        subdir = root / name
        _require(subdir.is_dir() and not _linked(subdir), 'Regular unlinked case subdirectory required')
        members = list(itertools.islice(subdir.iterdir(), len(expected) + 1))
        _require(len(members) == len(expected)
            and {name + '/' + p.name for p in members} == expected
            and all(p.is_file() and not _linked(p) and p.resolve().is_relative_to(root) for p in members),
            'Exact regular case member inventory required')
    _require(all((root / name).is_file() for name in ('case.json', 'manifest.json')),
        'Regular case metadata required')
    return root


def _manifest(raw):
    body = _json(raw)
    _require(type(body) is dict and set(body) == {'schema_version', 'files'}
        and type(body['schema_version']) is int and body['schema_version'] == 1,
        'Exact case manifest schema1 required')
    files = body['files']
    _require(type(files) is dict and set(files) == EXPECTED_MEMBERS, 'Exactly ten declared case members required')
    for key, item in files.items():
        limit = (MAX_CASE_BYTES if key == 'case.json' else MAX_FRAME_BYTES if key in FRAME_KEYS
            else 16 if key == 'inputs/frame_mask.bin' else 64 if key == 'inputs/frame_times_s.bin' else 8)
        _require(type(item) is dict and set(item) == {'bytes', 'sha256'}
            and type(item['bytes']) is int and 0 < item['bytes'] <= limit and _hex(item['sha256']),
            'Exact bounded member length and lowercase SHA required')
    _require(sum(item['bytes'] for item in files.values()) <= MAX_TOTAL_BYTES,
        'Declared case exceeds64MiB aggregate bound')
    _require(raw == canonical_control_json(body) + b'\n', 'Canonical manifest JSON plus one LF required')
    return files


def _case(raw):
    case = _json(raw)
    _require(type(case) is dict and set(case) == CASE_FIELDS
        and type(case['schema_version']) is int and case['schema_version'] == 1
        and case['work_package'] == 'VISUAL-V0-MODEL-INPUT-CONTROLS-001', 'Exact saved case schema required')
    plan = validate_visual_v0_control_plan(case['plan'])
    _require(type(case['records']) is list and len(case['records']) == 6
        and all(type(row) is dict for row in case['records']), 'Six ordered editor record dictionaries required')
    pins = case['source_sha256']
    _require(type(pins) is dict and set(pins) == {'planner', 'editor', 'writer'}
        and all(_hex(pin) for pin in pins.values()), 'Three declared source SHA pins required')
    _require(type(case['scope']) is dict
        and canonical_control_json(case['scope']) == canonical_control_json(CASE_SCOPE), 'Saved case scope cannot be promoted')
    _require(raw == canonical_control_json(case) + b'\n', 'Canonical case JSON plus one LF required')
    return case, plan


def _selection(inputs, name):
    """Derive the Cartesian support directly from original plan inputs."""
    if name in ('original', 'identity_clone'):
        return [], None
    frames = inputs['target_frames'] if name in ('target', 'spatial_control') else inputs['control_frames']
    box = inputs['target_box_xyxy'] if name in ('target', 'temporal_control') else inputs['control_box_xyxy']
    return list(frames), list(box)


def _verify_scalar_support(original, variant, inputs, name):
    _require(len(variant) == len(original), 'Variant byte length differs')
    selected, box = _selection(inputs, name)
    if box is None:
        _require(variant == original, 'Original and identity-clone bytes must equal original')
        return 0, 0
    selected = set(selected)
    x0, y0, x1, y1 = box
    requested = changed = 0
    for scalar in range(len(original) // 4):
        frame, within = divmod(scalar, 3 * 224 * 224)
        _channel, pixel = divmod(within, 224 * 224)
        y, x = divmod(pixel, 224)
        start = scalar * 4
        before = original[start:start + 4]
        after = variant[start:start + 4]
        inside = frame in selected and x0 <= x < x1 and y0 <= y < y1
        if inside:
            _require(inputs['frame_mask'][frame] and after == ZERO, 'Selected valid support must be positive FP32 zero')
            requested += 1
            changed += before != ZERO
        else:
            _require(after == before, 'Outside-support or invalid-frame bytes changed')
    return requested, changed


def _expected_record(plan, name, original_sha, output_sha, requested, changed):
    inputs = plan['inputs']
    frames, box = _selection(inputs, name)
    pixels = 0 if box is None else len(frames) * (box[2] - box[0]) * (box[3] - box[1])
    _require(requested == pixels * 3, 'Independent requested scalar count differs')
    return dict(schema_version=1, editor_id='VISUAL_V0_POSITIVE_ZERO_BYTE_EDITOR_V1',
        plan_id=inputs['plan_id'], sample_id=inputs['sample_id'], partition=inputs['partition'],
        origin=inputs['origin'], label_index=inputs['label_index'], frame_shape=list(plan['frame_shape']),
        raw_encoding='little_endian_FP32_contiguous_1T3HW', original_input_sha256=original_sha,
        canonical_plan_sha256=canonical_plan_sha256(plan), output_sha256=output_sha, condition_name=name,
        frame_indices=frames, box_xyxy=box, requested_support_spatial_pixels=pixels,
        requested_support_scalars=requested, actually_written_scalars=requested, actual_changed_scalars=changed,
        actual_changed_scalar_definition='four_original_bytes_differ_from_positive_FP32_zero',
        support_is_positive_FP32_zero=True, outside_support_bytes_preserved=True,
        invalid_frame_count=sum(not valid for valid in inputs['frame_mask']), invalid_frame_bytes_preserved=True,
        original_input_immutable_and_preserved=True, output_all_finite=True,
        replacement_hex_little_endian='00000000', replacement_semantics='positive_FP32_zero_in_normalized_model_input_coordinates',
        replacement_is_claimed_neutral_face=False,
        matched_support_does_not_claim_matched_energy_or_physical_duration_or_ROI=True,
        neural_model_forwards=0, input_backwards=0, real_trained_parent_bound=False,
        trained_parent_analysis_complete=False, real_numeric_admission=False, real_visual_numeric_admission=False,
        ROI_alignment_certified=False, audiovisual_alignment_certified=False,
        visual_faithfulness_verified=False, execution_authorized=False)


def _verify_record(record, expected):
    _require(type(record) is dict and canonical_control_json(record) == canonical_control_json(expected),
        'Saved editor record fields, counts, bytes or scope differ from independent reconstruction')


def verify_visual_v0_control_edits(directory, expected_manifest_sha256):
    """Verify one externally pinned closed byte case without producing edits.

    The original is checked finite once. Each edited scalar must then be either
    exact positive zero on its independent support or the original four bytes.
    Only original plus one variant are retained; no six-way raw array is built.
    """
    _require(_hex(expected_manifest_sha256), 'External lowercase case manifest SHA256 required')
    try:
        root = _inventory(Path(directory))
        manifest_raw, manifest_stat = _regular(root / 'manifest.json', MAX_MANIFEST_BYTES)
        _require(_sha(manifest_raw) == expected_manifest_sha256, 'External case manifest SHA differs')
        files = _manifest(manifest_raw)
        observed = {'manifest.json': manifest_stat}

        def member(key):
            declared = files[key]
            raw, identity = _regular(root / key, declared['bytes'])
            _require(len(raw) == declared['bytes'] and _sha(raw) == declared['sha256'], 'Saved case member length or SHA differs')
            observed[key] = identity
            return raw

        case_raw = member('case.json')
        case, plan = _case(case_raw)
        inputs = plan['inputs']
        frame_count = len(inputs['frame_mask'])
        expected_sizes = {key: frame_count * FRAME_BYTES for key in FRAME_KEYS}
        expected_sizes.update({'inputs/frame_mask.bin': frame_count,
            'inputs/frame_times_s.bin': frame_count * 4, 'inputs/labels.bin': 8})
        _require(all(files[key]['bytes'] == size for key, size in expected_sizes.items()), 'Exact plan-derived payload byte sizes required')
        _require(member('inputs/frame_mask.bin') == bytes(inputs['frame_mask']), 'Saved mask bytes differ from plan')
        times = b''.join(struct.pack('<f', value) for value in inputs['frame_times_s'])
        _require(member('inputs/frame_times_s.bin') == times, 'Saved FP32 timestamp bytes differ from plan')
        _require(member('inputs/labels.bin') == struct.pack('<q', inputs['label_index']), 'Saved int64 label bytes differ from plan')
        original = member('frames/original.bin')
        original_sha = _sha(original)
        _require(original_sha == inputs['input_frames_sha256'], 'Original frame bytes differ from planned SHA')
        _require(all(math.isfinite(value[0]) for value in struct.iter_unpack('<f', original)),
            'Original FP32 values, including invalid frames, must all be finite')
        summaries = []
        for name, record in zip(CONDITIONS, case['records']):
            variant = original if name == 'original' else member(f'frames/{name}.bin')
            requested, changed = _verify_scalar_support(original, variant, inputs, name)
            output_sha = files[f'frames/{name}.bin']['sha256']
            expected = _expected_record(plan, name, original_sha, output_sha, requested, changed)
            _verify_record(record, expected)
            summaries.append(dict(condition_name=name, output_sha256=output_sha,
                requested_support_scalars=requested, actual_changed_scalars=changed,
                selected_support_positive_zero=True, outside_support_and_invalid_bytes_preserved=True))
            del variant
        _require(set(observed) == EXPECTED_MEMBERS | {'manifest.json'}, 'Incomplete saved case readback')
        _require(_inventory(root) == root, 'Case inventory changed during readback')
        for key, identity in observed.items():
            path = root / key
            _require(path.is_file() and not _linked(path) and _identity(path) == identity, 'Case member identity changed after consumption')
        _require((root / 'manifest.json').read_bytes() == manifest_raw and (root / 'case.json').read_bytes() == case_raw,
            'Saved case metadata changed during readback')
        return dict(schema_version=1, work_package='VISUAL-V0-CONTROL-BYTE-READBACK-001',
            status='verified_saved_six_condition_bytes_not_model_interventions', directory=str(root),
            expected_manifest_sha256=expected_manifest_sha256, case_sha256=_sha(case_raw),
            canonical_plan_sha256=canonical_plan_sha256(plan), input_metadata_sha256=plan['input_metadata_sha256'],
            saved_member_count=10, total_saved_member_bytes=sum(item['bytes'] for item in files.values()),
            condition_order=list(CONDITIONS), sample_id=inputs['sample_id'], partition=inputs['partition'],
            fixed_label_index=inputs['label_index'], fixed_planned_class=plan['fixed_target']['name'],
            original_input_sha256=original_sha, sidebuffer_bytes_match_plan=True,
            identity_clone_input_bytes_equal=True, identity_model_forward_gate_passed=False,
            invalid_frame_bytes_and_negative_zero_outside_support_preserved=True,
            independently_walked_cartesian_scalar_support=True, strict_editor_records_reconstructed=True,
            conditions=summaries, declared_producer_source_sha256=case['source_sha256'],
            producer_physical_execution_or_source_identity_authenticated=False,
            reader_source_sha256=_sha(Path(__file__).read_bytes()),
            reader_imported_Torch_NumPy_model_or_editor=False, new_byte_editor_calls=0,
            actual_model_forwards_computed=False, neural_model_forwards=0, input_backwards=0,
            actual_target_matched_model_effects_computed=False, trained_parent_bound=False,
            actual_parent_classes_verified=False, real_visual_numeric_admission=False,
            ROI_or_physical_AV_verified=False, visual_faithfulness_verified=False, execution_authorized=False)
    except (OSError, UnicodeDecodeError, struct.error) as error:
        raise ValueError('Regular stable bounded saved-byte case required') from error
