"""Closed stdlib contract for six supplied-model visual V0 captures.

Declarations bind saved evidence. They do not authenticate a trained parent,
real-media provenance, scientific numeric quality, or permission to execute.
"""
from __future__ import annotations

import math
import re
import struct

from .visual_v0_control_plan import (
    CONDITIONS, canonical_control_json, canonical_plan_sha256,
    validate_visual_v0_control_plan,
)
from .visual_v0_trace_contract import TENSOR_NAMES

WORK_PACKAGE = 'VISUAL-V0-SUPPLIED-MODEL-CONTROL-COMPARISON-001'
SOURCE_NAMES = (
    'analysis/interpretability/visual_v0_control_execution.py',
    'analysis/interpretability/visual_v0_control_comparison_contract.py',
    'analysis/interpretability/visual_v0_control_plan.py',
    'analysis/interpretability/visual_v0_control_edit.py',
    'analysis/interpretability/visual_v0_reference_capture.py',
    'analysis/interpretability/visual_v0_trace_contract.py',
    'analysis/interpretability/visual_v0_token_layout.py',
    'analysis/interpretability/input_attribution.py',
    'analysis/interpretability/trace_recorder.py',
    'analysis/interpretability/window_controls.py',
)
GUARD_NAMES = (
    'state_sha256', 'buffers_sha256', 'parameter_gradients_sha256',
    'requires_grad_sha256', 'backbone_frozen_sha256', 'module_graph_sha256',
    'training_flags_sha256', 'hooks_sha256', 'cpu_rng_sha256', 'original_batch_sha256',
)
OBSERVATION_FIELDS = {
    'name', 'trace_directory', 'trace_manifest_sha256', 'trace_json_sha256',
    'input_frames_sha256', 'requested_support_spatial_pixels',
    'requested_support_scalars', 'actual_changed_scalars', 'logits', 'probabilities',
}
ROW_FIELDS = OBSERVATION_FIELDS | {
    'fixed_label_logit', 'fixed_label_probability', 'logit_effect_base_minus_condition',
    'probability_effect_pp_base_minus_condition',
}
COMPARISON_FIELDS = {
    'schema_version', 'work_package', 'plan_sha256', 'condition_order', 'conditions',
    'identity_gate', 'matched_contrasts', 'global_guard', 'source_sha256',
    'reported_forward_attempts', 'completed_reference_captures', 'input_backward_calls', 'scope',
}


def _require(value, message):
    if not value:
        raise ValueError(message)


def _hex(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _fp32(value):
    if type(value) is not float or not math.isfinite(value):
        return False
    try:
        return struct.unpack('<f', struct.pack('<f', value))[0] == value
    except (OverflowError, struct.error):
        return False


def scope_flags():
    return dict(supplied_model_comparison_only=True,
        ordinary_eval_forwards_not_attribution=True, manual_support_not_attribution_ranked=True,
        fixed_target='initial_input_label_not_variant_argmax',
        effect_sign='original_minus_condition', probability_unit='percentage_points',
        matching='valid_frame_count_and_box_width_height_all_three_channels_only',
        physical_duration_or_energy_matched=False, neutral_face_claim=False,
        actual_execution_independently_authenticated=False, actual_parent_classes_verified=False,
        trained_parent_bound=False, original_media_or_prepared_RGB_authenticated=False,
        real_visual_numeric_admission=False, source_ROI_identity_verified=False,
        physical_or_global_AV_verified=False, faithful_explanation_verified=False,
        temporal_causal_mechanism_verified=False, execution_authorized=False, fit_or_test_performed=False)


def build_visual_v0_control_comparison(*, plan, observations, identity_tensor_sha256,
        global_guard, source_sha256, reported_forward_attempts=6, completed_reference_captures=6):
    """Build fixed-label effects from six captured F32 vectors and SHA bindings."""
    plan = validate_visual_v0_control_plan(plan)
    _require(type(source_sha256) is dict and set(source_sha256) == set(SOURCE_NAMES)
        and all(_hex(value) for value in source_sha256.values()), 'Exact supplied-model execution source pins required')
    _require(type(global_guard) is dict and set(global_guard) == {'before', 'after', 'unchanged'},
        'Exact global guard before/after fields required')
    for side in ('before', 'after'):
        _require(type(global_guard[side]) is dict and set(global_guard[side]) == set(GUARD_NAMES)
            and all(_hex(value) for value in global_guard[side].values()), 'All ten global guard SHA fields required')
    _require(global_guard['before'] == global_guard['after'] and global_guard['unchanged'] is True,
        'Every supplied-model and original-batch global guard must be unchanged')
    _require(type(identity_tensor_sha256) is dict and set(identity_tensor_sha256) == set(TENSOR_NAMES)
        and all(_hex(value) for value in identity_tensor_sha256.values()), 'Identity gate must bind all eleven tensor digests')
    _require(type(reported_forward_attempts) is int and reported_forward_attempts == 6
        and type(completed_reference_captures) is int and completed_reference_captures == 6,
        'Complete comparison requires exactly six reported ordinary attempts and captures')
    _require(type(observations) is list and len(observations) == 6, 'Six ordered condition observations required')
    rows = []
    label = plan['inputs']['label_index']
    for index, (name, observed, selected) in enumerate(zip(CONDITIONS, observations, plan['conditions'])):
        _require(type(observed) is dict and set(observed) == OBSERVATION_FIELDS,
            'Exact closed condition-observation fields required')
        _require(observed['name'] == name and observed['trace_directory'] == f'traces/c{index:02d}',
            'Condition order or fixed trace directory differs')
        _require(all(_hex(observed[key]) for key in
            ('trace_manifest_sha256', 'trace_json_sha256', 'input_frames_sha256')), 'Three condition SHA bindings required')
        for key in ('requested_support_spatial_pixels', 'requested_support_scalars'):
            _require(type(observed[key]) is int and observed[key] == selected[key], 'Requested support differs from canonical plan')
        changed = observed['actual_changed_scalars']
        _require(type(changed) is int and 0 <= changed <= selected['requested_support_scalars'],
            'Actual bit changes must be an integer within requested support')
        if index < 2:
            _require(observed['input_frames_sha256'] == plan['inputs']['input_frames_sha256'] and changed == 0,
                'Original and identity clone must bind unchanged frame bytes')
        for key in ('logits', 'probabilities'):
            _require(type(observed[key]) is list and len(observed[key]) == 4 and all(_fp32(value) for value in observed[key]),
                'Exactly four actual finite F32 scores required')
        _require(all(0. <= value <= 1. for value in observed['probabilities'])
            and abs(sum(observed['probabilities']) - 1.) <= 2e-6, 'Finite normalized probability vector required')
        row = {key: list(value) if type(value) is list else value for key, value in observed.items()}
        row['fixed_label_logit'] = observed['logits'][label]
        row['fixed_label_probability'] = observed['probabilities'][label]
        rows.append(row)
    _require(rows[0]['logits'] == rows[1]['logits'] and rows[0]['probabilities'] == rows[1]['probabilities'],
        'Original and identity clone scores must agree before edited-condition effects')
    for row in rows:
        row['logit_effect_base_minus_condition'] = rows[0]['fixed_label_logit'] - row['fixed_label_logit']
        row['probability_effect_pp_base_minus_condition'] = 100. * (rows[0]['fixed_label_probability'] - row['fixed_label_probability'])
    contrasts = {}
    for index in (3, 4, 5):
        contrasts['target_minus_' + CONDITIONS[index]] = dict(
            logit_effect_difference=rows[2]['logit_effect_base_minus_condition'] - rows[index]['logit_effect_base_minus_condition'],
            probability_effect_difference_pp=rows[2]['probability_effect_pp_base_minus_condition'] - rows[index]['probability_effect_pp_base_minus_condition'])
    return dict(schema_version=1, work_package=WORK_PACKAGE, plan_sha256=canonical_plan_sha256(plan),
        condition_order=list(CONDITIONS), conditions=rows,
        identity_gate=dict(all_eleven_tensor_bytes_equal=True, checked_tensor_names=list(TENSOR_NAMES),
            tensor_sha256=dict(identity_tensor_sha256), matched_before_edited_conditions=True),
        matched_contrasts=contrasts,
        global_guard=dict(before=dict(global_guard['before']), after=dict(global_guard['after']), unchanged=True),
        source_sha256={name: source_sha256[name] for name in SOURCE_NAMES},
        reported_forward_attempts=6, completed_reference_captures=6, input_backward_calls=0, scope=scope_flags())


def validate_visual_v0_control_comparison(comparison, plan):
    """Reject changed rows, derived effects, identity claims, scope or extra keys."""
    _require(type(comparison) is dict and set(comparison) == COMPARISON_FIELDS,
        'Exact complete visual control comparison fields required')
    _require(type(comparison.get('identity_gate')) is dict
        and set(comparison['identity_gate']) == {'all_eleven_tensor_bytes_equal', 'checked_tensor_names',
            'tensor_sha256', 'matched_before_edited_conditions'}, 'Exact eleven-tensor identity gate required')
    _require(type(comparison.get('conditions')) is list and len(comparison['conditions']) == 6
        and all(type(row) is dict and set(row) == ROW_FIELDS for row in comparison['conditions']),
        'Six exact derived condition rows required')
    observations = [{key: row[key] for key in OBSERVATION_FIELDS} for row in comparison['conditions']]
    expected = build_visual_v0_control_comparison(plan=plan, observations=observations,
        identity_tensor_sha256=comparison['identity_gate']['tensor_sha256'],
        global_guard=comparison['global_guard'], source_sha256=comparison['source_sha256'],
        reported_forward_attempts=comparison['reported_forward_attempts'],
        completed_reference_captures=comparison['completed_reference_captures'])
    _require(canonical_control_json(comparison) == canonical_control_json(expected),
        'Comparison derived effects, identity gate, fixed target or scope changed')
    return expected
