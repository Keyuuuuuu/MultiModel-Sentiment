"""Independent stdlib readback of a new six-trace supplied-V0 comparison.

Only the six traces inside the externally pinned case are inspected. No model,
editor, execution module or old case is imported or executed. Global guards and
the chronology of an identity gate remain producer declarations.
"""
from __future__ import annotations

import hashlib
import itertools
from pathlib import Path
import struct

from .visual_v0_control_plan import (
    CONDITIONS, canonical_control_json, canonical_plan_sha256, validate_visual_v0_control_plan,
)
from .visual_v0_control_comparison_contract import validate_visual_v0_control_comparison
from .visual_v0_control_readback import (
    _hex, _identity, _json, _linked, _regular, _verify_scalar_support,
)
from .visual_v0_trace_contract import TENSOR_NAMES
from .visual_v0_trace_readback import verify_visual_v0_trace

MAX_CASE_BYTES = 256 * 1024 * 1024
MAX_MANIFEST_BYTES = 128 * 1024
MAX_TOP_JSON_BYTES = 256 * 1024
MAX_TRACE_JSON_BYTES = 128 * 1024
MAX_TRACE_TENSOR_BYTES = 32 * 1024 * 1024
TRACE_DIRECTORIES = tuple(f'traces/c{index:02d}' for index in range(6))
TRACE_MEMBERS = {'trace.json', 'manifest.json'} | {f'tensors/tensor_{index:04d}.bin' for index in range(11)}
EXPECTED_MEMBERS = {'plan.json', 'comparison.json'} | {
    prefix + '/' + member for prefix in TRACE_DIRECTORIES for member in TRACE_MEMBERS}
CAPTURE_SOURCE_NAME = 'analysis/interpretability/visual_v0_reference_capture.py'


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _same(left, right, message):
    _require(canonical_control_json(left) == canonical_control_json(right), message)


def _exact_entries(directory, expected):
    members = list(itertools.islice(directory.iterdir(), len(expected) + 1))
    _require(len(members) == len(expected) and {path.name for path in members} == set(expected)
        and all(not _linked(path) for path in members), 'Closed comparison directory inventory differs')
    return members


def _inventory(directory):
    directory = directory.absolute()
    _require(directory.is_dir() and not _linked(directory)
        and not any(_linked(parent) for parent in directory.parents), 'Regular unlinked comparison root required')
    root = directory.resolve()
    _exact_entries(root, {'plan.json', 'comparison.json', 'manifest.json', 'traces'})
    traces = root / 'traces'
    _require(traces.is_dir(), 'Regular traces directory required')
    children = _exact_entries(traces, {f'c{index:02d}' for index in range(6)})
    for child in children:
        _require(child.is_dir(), 'Six regular trace directories required')
        _exact_entries(child, {'trace.json', 'manifest.json', 'tensors'})
        _require((child / 'tensors').is_dir(), 'Regular trace tensor directory required')
        _exact_entries(child / 'tensors', {f'tensor_{index:04d}.bin' for index in range(11)})
    identities = {}
    for key in EXPECTED_MEMBERS | {'manifest.json'}:
        path = root / key
        _require(path.is_file() and not _linked(path) and path.resolve().is_relative_to(root),
            'Regular contained comparison member required')
        identities[key] = _identity(path)
    return root, identities


def _manifest(raw):
    body = _json(raw)
    _require(type(body) is dict and set(body) == {'schema_version', 'files'}
        and type(body['schema_version']) is int and body['schema_version'] == 1,
        'Exact comparison manifest schema1 required')
    files = body['files']
    _require(type(files) is dict and set(files) == EXPECTED_MEMBERS, 'Exactly eighty comparison members required')
    for key, item in files.items():
        limit = (MAX_TOP_JSON_BYTES if key in ('plan.json', 'comparison.json') else
            MAX_TRACE_JSON_BYTES if key.endswith('.json') else MAX_TRACE_TENSOR_BYTES)
        _require(type(item) is dict and set(item) == {'bytes', 'sha256'}
            and type(item['bytes']) is int and 0 < item['bytes'] <= limit and _hex(item['sha256']),
            'Exact bounded comparison member size and SHA required')
    _require(sum(item['bytes'] for item in files.values()) <= MAX_CASE_BYTES,
        'Comparison exceeds256MiB saved-byte bound')
    _require(raw == canonical_control_json(body) + b'\n', 'Canonical outer manifest plus one LF required')
    return files


def _inner_binding(raw, prefix, outer):
    body = _json(raw)
    _require(type(body) is dict and set(body) == {'schema_version', 'files'}
        and type(body['schema_version']) is int and body['schema_version'] == 1,
        'Exact inner trace manifest required')
    expected = TRACE_MEMBERS - {'manifest.json'}
    _require(type(body['files']) is dict and set(body['files']) == expected, 'Exact inner trace member set required')
    _require(raw == canonical_control_json(body) + b'\n', 'Canonical inner manifest plus one LF required')
    for key, declared in body['files'].items():
        _same(declared, outer[prefix + '/' + key], 'Inner and outer member declarations differ')


def _canonical_metadata(raw, validator, *args):
    value = _json(raw)
    canonical = validator(value, *args)
    _require(raw == canonical_control_json(canonical) + b'\n', 'Canonical metadata plus one LF required')
    return canonical


def _context(readback, plan, comparison):
    inputs = plan['inputs']
    expected = dict(sample_id=inputs['sample_id'], origin=inputs['origin'], partition=inputs['partition'],
        frame_mask=[inputs['frame_mask']], frame_times_s=[inputs['frame_times_s']],
        prepared_duration_s=inputs['prepared_duration_s'], input_kind='raw_frames')
    trace = readback['trace']
    _same(trace['context'], expected, 'Trace input context differs from the fixed original plan')
    _same(trace['classes'], plan['classes'], 'Saved planned class order differs')
    _require(readback['label_index'] == inputs['label_index'], 'Saved label changed across conditions')
    _require(trace['source_sha256'] == comparison['source_sha256'][CAPTURE_SOURCE_NAME], 'Trace capture source declaration differs')
    before = comparison['global_guard']['before']
    for trace_key, global_key in [('state_before_sha256', 'state_sha256'), ('state_after_sha256', 'state_sha256'),
        ('buffers_before_sha256', 'buffers_sha256'), ('buffers_after_sha256', 'buffers_sha256')]:
        _require(trace['state_guards'][trace_key] == before[global_key], 'Per-trace state/buffers differ from global guard declaration')


def _effects(readbacks, label):
    """Recompute the declared operation order from saved FP32 class vectors."""
    _require(type(label) is int and 0 <= label < 4 and type(readbacks) is list and len(readbacks) == 6,
        'Six observations and the fixed original label required')
    rows = []
    baseline_logit = readbacks[0]['logits'][label]
    baseline_probability = readbacks[0]['probabilities'][label]
    for row in readbacks:
        logit = row['logits'][label]
        probability = row['probabilities'][label]
        rows.append(dict(fixed_label_logit=logit, fixed_label_probability=probability,
            logit_effect_base_minus_condition=baseline_logit-logit,
            probability_effect_pp_base_minus_condition=100.*(baseline_probability-probability)))
    contrasts = {}
    for index in (3, 4, 5):
        contrasts['target_minus_' + CONDITIONS[index]] = dict(
            logit_effect_difference=rows[2]['logit_effect_base_minus_condition']-rows[index]['logit_effect_base_minus_condition'],
            probability_effect_difference_pp=rows[2]['probability_effect_pp_base_minus_condition']-rows[index]['probability_effect_pp_base_minus_condition'])
    return rows, contrasts


def verify_visual_v0_control_comparison(directory, expected_manifest_sha256):
    """Read exactly the six new traces once each and verify their comparison.

    Large input frames are additionally read for independent Cartesian support
    checks. Original/clone tensors are compared literally as bytes. Neither is
    a repeated trace verifier or a new model/editor evaluation.
    """
    _require(_hex(expected_manifest_sha256), 'External lowercase comparison manifest SHA required')
    try:
        root, initial_identities = _inventory(Path(directory))
        manifest_raw, _ = _regular(root / 'manifest.json', MAX_MANIFEST_BYTES)
        _require(_sha(manifest_raw) == expected_manifest_sha256, 'External comparison manifest SHA differs')
        files = _manifest(manifest_raw)
        _require(all(initial_identities[key][2] == declared['bytes'] for key, declared in files.items()),
            'Declared outer member sizes differ from saved files')

        def member(key):
            declared = files[key]
            raw, _ = _regular(root / key, declared['bytes'])
            _require(len(raw) == declared['bytes'] and _sha(raw) == declared['sha256'], 'Comparison member bytes or SHA differ')
            return raw

        plan_raw = member('plan.json')
        plan = _canonical_metadata(plan_raw, validate_visual_v0_control_plan)
        comparison_raw = member('comparison.json')
        comparison = _canonical_metadata(comparison_raw, validate_visual_v0_control_comparison, plan)
        readbacks = []
        record_maps = []
        for index, prefix in enumerate(TRACE_DIRECTORIES):
            row = comparison['conditions'][index]
            _require(row['trace_directory'] == prefix
                and row['trace_manifest_sha256'] == files[prefix + '/manifest.json']['sha256'],
                'Trace location or manifest row binding differs')
            _inner_binding(member(prefix + '/manifest.json'), prefix, files)
            readback = verify_visual_v0_trace(root / prefix, expected_manifest_sha256=row['trace_manifest_sha256'])
            _context(readback, plan, comparison)
            _require(readback['trace_sha256'] == row['trace_json_sha256'] == files[prefix + '/trace.json']['sha256'],
                'Trace JSON SHA binding differs')
            _same(readback['logits'], row['logits'], 'Comparison logits differ from saved tensors')
            _same(readback['probabilities'], row['probabilities'], 'Comparison probabilities differ from saved tensors')
            records = {record['name']: record for record in readback['trace']['records']}
            _require(records['input/frames']['sha256'] == row['input_frames_sha256'], 'Comparison input frame SHA differs')
            readbacks.append(readback)
            record_maps.append(records)

        def tensor(index, name):
            record = record_maps[index][name]
            return member(TRACE_DIRECTORIES[index] + '/' + record['key'])

        inputs = plan['inputs']
        expected_side = {'input/frame_mask': bytes(inputs['frame_mask']),
            'input/frame_times_s': b''.join(struct.pack('<f', value) for value in inputs['frame_times_s']),
            'input/labels': struct.pack('<q', inputs['label_index'])}
        original_sides = {}
        clone_sides = {}
        original = tensor(0, 'input/frames')
        _require(_sha(original) == inputs['input_frames_sha256'], 'Original frames differ from planned SHA')
        actual_counts = []
        for index, name in enumerate(CONDITIONS):
            for key, expected in expected_side.items():
                observed = tensor(index, key)
                _require(observed == expected, 'Cross-condition mask, timestamp or label bytes changed')
                if index == 0:
                    original_sides[key] = observed
                elif index == 1:
                    clone_sides[key] = observed
            variant = original if index == 0 else tensor(index, 'input/frames')
            requested, changed = _verify_scalar_support(original, variant, inputs, name)
            row = comparison['conditions'][index]
            _require(requested == row['requested_support_scalars']
                and requested == 3*row['requested_support_spatial_pixels'] and changed == row['actual_changed_scalars'],
                'Independent input support or actual changed count differs')
            actual_counts.append(changed)
            del variant

        for name in TENSOR_NAMES:
            first, second = record_maps[0][name], record_maps[1][name]
            for field in ('dtype', 'shape', 'bytes', 'sha256'):
                _same(first[field], second[field], 'Original/clone tensor layout or SHA differs')
            _require(first['sha256'] == comparison['identity_gate']['tensor_sha256'][name], 'Identity tensor SHA declaration differs')
            if name == 'input/frames':
                # Literal original/clone bytes were compared in scalar-support check.
                continue
            left = original_sides[name] if name in original_sides else tensor(0, name)
            right = clone_sides[name] if name in clone_sides else tensor(1, name)
            _require(left == right, 'Original/clone tensor bytes differ')

        recomputed_effects, contrasts = _effects(readbacks, inputs['label_index'])
        for claimed, expected in zip(comparison['conditions'], recomputed_effects):
            _same({key: claimed[key] for key in expected}, expected, 'Fixed-original-label effect differs from saved tensors')
        _same(comparison['matched_contrasts'], contrasts, 'Target/control effect differences differ')
        final_root, final_identities = _inventory(root)
        _require(final_root == root and final_identities == initial_identities, 'Comparison inventory or member identity changed')
        _require((root / 'manifest.json').read_bytes() == manifest_raw and (root / 'plan.json').read_bytes() == plan_raw
            and (root / 'comparison.json').read_bytes() == comparison_raw, 'Comparison metadata changed after consumption')
        return dict(schema_version=1, work_package='VISUAL-V0-CONTROL-COMPARISON-READBACK-001',
            status='verified_saved_six_supplied_model_traces_and_fixed_label_comparison', directory=str(root),
            expected_manifest_sha256=expected_manifest_sha256, comparison_sha256=_sha(comparison_raw),
            plan_sha256=canonical_plan_sha256(plan), saved_member_count=80,
            total_saved_member_bytes=sum(item['bytes'] for item in files.values()),
            new_trace_readbacks=6, old_trace_cases_opened=0, condition_order=list(CONDITIONS),
            sample_id=inputs['sample_id'], partition=inputs['partition'], fixed_label_index=inputs['label_index'],
            fixed_planned_class=plan['fixed_target']['name'], identity_all_eleven_tensor_raw_bytes_and_SHA_equal=True,
            input_edits_independently_checked=True, sidebuffer_and_invalid_frame_bytes_preserved=True,
            actual_changed_scalars=actual_counts, recomputed_effects=recomputed_effects, matched_contrasts=contrasts,
            recorded_reference_forward_attempts=6, recorded_input_backward_calls=0,
            global_guards_and_identity_before_edit_chronology_are_producer_declarations=True,
            producer_source_execution_or_global_state_independently_authenticated=False,
            declared_source_sha256=comparison['source_sha256'], reader_source_sha256=_sha(Path(__file__).read_bytes()),
            reader_imported_Torch_NumPy_editor_or_execution_module=False, new_model_forwards=0,
            new_input_backwards=0, new_byte_editor_calls=0, trained_parent_bound=False,
            actual_parent_classes_verified=False, real_visual_numeric_admission=False,
            original_media_or_prepared_RGB_authenticated=False, ROI_or_physical_AV_verified=False,
            faithful_explanation_verified=False, temporal_causal_mechanism_verified=False, execution_authorized=False)
    except (OSError, UnicodeDecodeError, struct.error) as error:
        raise ValueError('Regular stable bounded saved six-trace comparison required') from error
