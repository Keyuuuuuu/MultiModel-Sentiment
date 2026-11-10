"""Pure receipt contracts for prospective loaded-parent visual V0 execution.

These are producer declarations. Matching counts, object tokens, file identities
and tensor hashes never independently authenticates execution or a trained parent.
"""
from __future__ import annotations

import hashlib
import json
from .visual_v0_pipeline_contract import (
    canonical_pipeline_json, pipeline_plan_sha256, validate_visual_v0_pipeline_plan,
)

WORK_PACKAGE = 'VISUAL-V0-LOADED-PARENT-EXECUTION-001'
SUCCESS_STATUS = 'producer_reports_loaded_parent_records_complete_not_parent_or_numeric_authenticated'
FAILURE_STATUS = 'failed_incomplete_loaded_parent_candidate_execution'
SOURCE_NAMES = (
    'analysis/interpretability/visual_v0_loaded_parent_execution.py',
    'analysis/interpretability/visual_v0_loaded_parent_contract.py',
    'analysis/interpretability/visual_v0_pipeline_preflight.py',
    'analysis/interpretability/visual_v0_pipeline_contract.py',
    'analysis/interpretability/visual_v0_clip_resource_inventory.py',
    'analysis/interpretability/visual_v0_mmap_parent.py',
    'analysis/interpretability/visual_v0_mmap_contract.py',
    'analysis/interpretability/visual_v0_checkpoint_contract.py',
    'analysis/interpretability/visual_v0_parent_files.py',
    'analysis/interpretability/visual_v0_parent_contract.py',
    'analysis/interpretability/visual_v0_rgb_export_readback.py',
    'analysis/interpretability/visual_v0_rgb_export_contract.py',
    'analysis/interpretability/visual_v0_prepared_npz.py',
    'analysis/interpretability/visual_v0_reference_capture.py',
    'analysis/interpretability/visual_v0_trace_contract.py',
    'analysis/interpretability/visual_v0_token_layout.py',
    'analysis/interpretability/visual_v0_control_execution.py',
    'analysis/interpretability/visual_v0_control_plan.py',
    'analysis/interpretability/visual_v0_control_edit.py',
    'analysis/interpretability/visual_v0_control_comparison_contract.py',
    'analysis/interpretability/input_attribution.py',
    'analysis/interpretability/trace_recorder.py',
    'analysis/interpretability/window_controls.py',
    'src/avemotion/models.py', 'src/avemotion/datasets.py', 'src/avemotion/train.py',
    'src/avemotion/__init__.py',
    'analysis/interpretability/__init__.py',
)
GUARD_FIELDS = {'model_identity_token', 'state_sha256', 'buffers_sha256'}
TRACE_GUARD_FIELDS = {'state_before_sha256', 'state_after_sha256', 'buffers_before_sha256', 'buffers_after_sha256'}
RECORD_FIELDS = {'trace_id', 'manifest_sha256'} | TRACE_GUARD_FIELDS
COUNT_FIELDS = {'loader_dispatch_attempts', 'checkpoint_loads', 'meta_constructions',
    'forward_attempts', 'forward_attempts_known_lower_bound', 'completed_capture_count', 'input_backward_calls'}
BINDING_HASH_FIELDS = ('plan_file_sha256', 'plan_semantic_sha256', 'preflight_manifest_sha256',
    'preflight_report_sha256', 'materializer_report_sha256', 'parent_spec_file_sha256', 'parent_spec_semantic_sha256')
BASE_FIELDS = {'schema_version', 'work_package', 'status', 'mode', 'case_id', 'sample',
    'target', 'named_layers', 'analysis', 'checkpoint', 'loaded_guard', 'before_call_guard',
    'after_calls_guard', 'records', 'control_global_guard', 'reported_counts', 'source_sha256', 'scope'} | set(BINDING_HASH_FIELDS)
SUCCESS_FIELDS = BASE_FIELDS | {'elapsed_seconds', 'max_seconds'}
FAILURE_FIELDS = BASE_FIELDS | {'phase', 'error_type', 'error', 'unknown_counts_present',
    'same_request_automatic_retry_allowed', 'partial_outputs_preserved'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_loaded_parent_json(value):
    return canonical_pipeline_json(value)


def _hex(value):
    return type(value) is str and len(value) == 64 and all(item in '0123456789abcdef' for item in value)


def _same(left, right, message):
    _require(canonical_loaded_parent_json(left) == canonical_loaded_parent_json(right), message)


def scope_flags():
    return dict(execution_receipt_consistency_only=True,
        same_loaded_object_and_state_chain_are_producer_declarations=True,
        reported_counts_do_not_authenticate_physical_execution=True,
        external_worker_guard_required_before_heavy_calls=True,
        native_scope_implemented=False, OS_scope_independently_authenticated=False,
        composed_heavy_real_execution_ready=False,
        physical_execution_independently_authenticated=False,
        loaded_tensor_state_independently_authenticated=False,
        original_checkpoint_training_history_authenticated=False,
        trained_parent_bound=False, actual_parent_classes_authenticated=False,
        original_media_or_prepared_RGB_authenticated=False,
        source_ROI_identity_verified=False, physical_or_global_AV_verified=False,
        real_visual_numeric_admission=False, resource_admission=False, execution_authorized=False,
        historical_BF16_probabilities_reproduced=False)


def _identity(value):
    _require(type(value) is list and len(value) == 5 and all(type(item) is int and 0 <= item < 2**128 for item in value),
        'Explicit path-stat identity [dev,ino,size,mtime_ns,ctime_ns] required')


def _checkpoint(value, *, success):
    if not success and value is None:
        return
    _require(type(value) is dict and set(value) == {'sha256', 'bytes', 'identity_before', 'identity_after', 'final_sha256'}
        and _hex(value['sha256']) and type(value['bytes']) is int and 0 < value['bytes'] <= 4 * 1024**3,
        'Exact bounded original checkpoint SHA/size/identity declaration required')
    for key in ('identity_before', 'identity_after'):
        if success or value[key] is not None:
            _identity(value[key])
    _require((not success and value['final_sha256'] is None) or _hex(value['final_sha256']), 'Checkpoint final SHA must be explicit or unresolved on failure')
    if success:
        _require(value['identity_before'] == value['identity_after'] and value['identity_before'][2] == value['bytes']
            and value['final_sha256'] == value['sha256'], 'Checkpoint SHA and path identity must remain unchanged through all work')


def _guard(value, *, nullable=False):
    if nullable and value is None:
        return
    _require(type(value) is dict and set(value) == GUARD_FIELDS
        and type(value['model_identity_token']) is int and 0 < value['model_identity_token'] < 2**64
        and _hex(value['state_sha256']) and _hex(value['buffers_sha256']), 'Exact producer model-token/state/all-buffer guard required')


def _trace_guard(value):
    _require(type(value) is dict and set(value) == TRACE_GUARD_FIELDS
        and all(_hex(item) for item in value.values()), 'Exact four trace state/buffer SHA fields required')


def _counts(value, maximum, *, success):
    _require(type(value) is dict and set(value) == COUNT_FIELDS, 'Exact reported count fields required')
    for key in ('loader_dispatch_attempts', 'forward_attempts_known_lower_bound', 'completed_capture_count', 'input_backward_calls'):
        _require(type(value[key]) is int, 'Known attempt/lower-bound/completion/backward fields must be integers')
    _require(0 <= value['loader_dispatch_attempts'] <= 1 and value['input_backward_calls'] == 0
        and 0 <= value['completed_capture_count'] <= value['forward_attempts_known_lower_bound'] <= maximum,
        'Known count bounds differ from fixed 0B and one-or-six-forward mode')
    for key, bound in (('checkpoint_loads', 1), ('meta_constructions', 1), ('forward_attempts', maximum)):
        _require(value[key] is None or type(value[key]) is int and 0 <= value[key] <= bound,
            'Native counts must be bounded integers or explicitly unknown')
    if value['forward_attempts'] is not None:
        _require(value['forward_attempts'] >= value['forward_attempts_known_lower_bound'], 'Reported total cannot be below known lower bound')
    if value['loader_dispatch_attempts'] == 0:
        _require(value['checkpoint_loads'] == value['meta_constructions'] == value['forward_attempts'] == 0
            and value['completed_capture_count'] == value['forward_attempts_known_lower_bound'] == 0,
            'Before loader dispatch no native load, construction or forward is claimed')
    if value['meta_constructions'] == 1 or value['forward_attempts_known_lower_bound'] > 0:
        _require(value['loader_dispatch_attempts'] == value['checkpoint_loads'] == 1, 'Construction/capture requires the completed one-parent load')
    if value['forward_attempts_known_lower_bound'] > 0:
        _require(value['meta_constructions'] == 1, 'A known capture requires a materialized model')
    if success:
        expected = dict(loader_dispatch_attempts=1, checkpoint_loads=1, meta_constructions=1,
            forward_attempts=maximum, forward_attempts_known_lower_bound=maximum,
            completed_capture_count=maximum, input_backward_calls=0)
        _same(value, expected, 'Complete producer claim requires one load, one meta model and exactly mode-specific captures')


def _base(plan, bindings):
    plan = validate_visual_v0_pipeline_plan(plan)
    return dict(schema_version=1, work_package=WORK_PACKAGE, mode=plan['mode'], case_id=plan['outputs']['case_id'],
        sample=plan['sample'], target=plan['target'], named_layers=plan['named_layers'], analysis=plan['analysis'],
        plan_semantic_sha256=pipeline_plan_sha256(plan), parent_spec_file_sha256=plan['bindings']['parent_spec']['sha256'],
        scope=scope_flags(), **bindings)


def _common(value, plan, *, success):
    plan = validate_visual_v0_pipeline_plan(plan)
    _require(type(value) is dict and set(value) == (SUCCESS_FIELDS if success else FAILURE_FIELDS), 'Exact loaded-parent receipt fields required')
    _require(type(value['schema_version']) is int and value['schema_version'] == 1 and value['work_package'] == WORK_PACKAGE,
        'Loaded-parent receipt schema1 work package required')
    for key, expected in (('mode', plan['mode']), ('case_id', plan['outputs']['case_id']), ('sample', plan['sample']),
            ('target', plan['target']), ('named_layers', plan['named_layers']), ('analysis', plan['analysis']),
            ('plan_semantic_sha256', pipeline_plan_sha256(plan)), ('parent_spec_file_sha256', plan['bindings']['parent_spec']['sha256'])):
        _same(value[key], expected, 'Receipt and frozen plan binding differs: ' + key)
    _require(value['plan_file_sha256'] == hashlib.sha256(canonical_pipeline_json(plan) + b'\n').hexdigest(),
        'External plan-file SHA must bind the canonical plan bytes plus one LF')
    for key in BINDING_HASH_FIELDS:
        optional = not success and key in ('preflight_manifest_sha256', 'preflight_report_sha256',
            'materializer_report_sha256', 'parent_spec_semantic_sha256')
        _require(optional and value[key] is None or _hex(value[key]), 'External/semantic receipt hash missing or malformed')
    _checkpoint(value['checkpoint'], success=success)
    for key in ('loaded_guard', 'before_call_guard', 'after_calls_guard'):
        _guard(value[key], nullable=not success)
    records = value['records']
    maximum = plan['resource']['maximum_model_forwards']
    _require(type(records) is list and len(records) <= maximum, 'Bounded ordered new trace records required')
    for index, row in enumerate(records):
        _require(type(row) is dict and set(row) == RECORD_FIELDS
            and row['trace_id'] == plan['outputs']['reference_trace_ids'][index] and _hex(row['manifest_sha256']),
            'New trace record ID/order/manifest differs from frozen mode')
        _trace_guard({key: row[key] for key in TRACE_GUARD_FIELDS})
    if plan['mode'] == 'single_reference':
        _require(value['control_global_guard'] is None, 'Single reference has no extra control call or global guard')
    elif success or value['control_global_guard'] is not None:
        _trace_guard(value['control_global_guard'])
    _counts(value['reported_counts'], maximum, success=success)
    _require(len(records) <= value['reported_counts']['completed_capture_count'], 'Saved trace declarations exceed reported completed captures')
    sources = value['source_sha256']
    _require(type(sources) is dict and set(sources) == set(SOURCE_NAMES) and all(_hex(pin) for pin in sources.values()),
        'Exact orchestration and underlying project source SHA map required')
    _same(value['scope'], scope_flags(), 'Execution receipts cannot grant physical, provenance, numeric, resource or AV qualification')
    return plan


def validate_loaded_parent_receipt(value, plan):
    plan = _common(value, plan, success=True)
    _require(value['status'] == SUCCESS_STATUS, 'Complete producer receipt status required')
    _same(value['loaded_guard'], value['before_call_guard'], 'Loaded model object/state/buffers changed before first capture')
    _same(value['loaded_guard'], value['after_calls_guard'], 'Loaded model object/state/buffers changed through captures')
    guard = value['loaded_guard']
    expected = dict(state_before_sha256=guard['state_sha256'], state_after_sha256=guard['state_sha256'],
        buffers_before_sha256=guard['buffers_sha256'], buffers_after_sha256=guard['buffers_sha256'])
    _require(len(value['records']) == plan['resource']['maximum_model_forwards'], 'Every new trace must bind its own state guards')
    for row in value['records']:
        _same({key: row[key] for key in TRACE_GUARD_FIELDS}, expected, 'New trace state/buffer guard differs from the loaded model')
    if plan['mode'] == 'six_manual_controls':
        _same(value['control_global_guard'], expected, 'Six-control global state/buffer guard differs from loaded model')
    for key in ('elapsed_seconds', 'max_seconds'):
        _require(type(value[key]) in (int, float) and value[key] == value[key] and abs(value[key]) != float('inf'), 'Finite timing declarations required')
    _require(0 <= value['elapsed_seconds'] <= value['max_seconds'] <= 240 and value['max_seconds'] > 0,
        'Bounded cooperative elapsed/deadline required')
    return json.loads(canonical_loaded_parent_json(value))


def build_loaded_parent_receipt(*, plan, plan_file_sha256, preflight_manifest_sha256,
        preflight_report_sha256, materializer_report_sha256, parent_spec_file_sha256,
        parent_spec_semantic_sha256, checkpoint, loaded_guard, before_call_guard,
        after_calls_guard, records, control_global_guard, reported_counts, source_sha256,
        elapsed_seconds, max_seconds):
    _require(parent_spec_file_sha256 == plan['bindings']['parent_spec']['sha256'], 'Explicit original parent spec file pin differs')
    value = _base(plan, dict(plan_file_sha256=plan_file_sha256,
        preflight_manifest_sha256=preflight_manifest_sha256, preflight_report_sha256=preflight_report_sha256,
        materializer_report_sha256=materializer_report_sha256, parent_spec_semantic_sha256=parent_spec_semantic_sha256))
    value.update(status=SUCCESS_STATUS, checkpoint=checkpoint, loaded_guard=loaded_guard,
        before_call_guard=before_call_guard, after_calls_guard=after_calls_guard, records=records,
        control_global_guard=control_global_guard, reported_counts=reported_counts, source_sha256=source_sha256,
        elapsed_seconds=elapsed_seconds, max_seconds=max_seconds)
    return validate_loaded_parent_receipt(value, plan)


def validate_loaded_parent_failure(value, plan):
    _common(value, plan, success=False)
    _require(value['status'] == FAILURE_STATUS and type(value['phase']) is str and 1 <= len(value['phase']) <= 128
        and type(value['error_type']) is str and 1 <= len(value['error_type']) <= 128
        and type(value['error']) is str and 1 <= len(value['error']) <= 4096,
        'Accurate incomplete phase/error fields required')
    unknown = any(value['reported_counts'][key] is None for key in ('checkpoint_loads', 'meta_constructions', 'forward_attempts'))
    _require(value['unknown_counts_present'] is unknown and value['same_request_automatic_retry_allowed'] is False
        and value['partial_outputs_preserved'] is True, 'Failures preserve explicit unknowns and cannot authorize automatic retry')
    return json.loads(canonical_loaded_parent_json(value))


def build_loaded_parent_failure(*, plan, plan_file_sha256, phase, error_type, error,
        reported_counts, source_sha256, preflight_manifest_sha256=None,
        preflight_report_sha256=None, materializer_report_sha256=None,
        parent_spec_semantic_sha256=None, checkpoint=None, loaded_guard=None,
        before_call_guard=None, after_calls_guard=None, records=None, control_global_guard=None):
    value = _base(plan, dict(plan_file_sha256=plan_file_sha256,
        preflight_manifest_sha256=preflight_manifest_sha256, preflight_report_sha256=preflight_report_sha256,
        materializer_report_sha256=materializer_report_sha256, parent_spec_semantic_sha256=parent_spec_semantic_sha256))
    value.update(status=FAILURE_STATUS, phase=phase, error_type=error_type, error=error,
        checkpoint=checkpoint, loaded_guard=loaded_guard, before_call_guard=before_call_guard,
        after_calls_guard=after_calls_guard, records=[] if records is None else records,
        control_global_guard=control_global_guard, reported_counts=reported_counts, source_sha256=source_sha256,
        unknown_counts_present=any(reported_counts[key] is None for key in ('checkpoint_loads', 'meta_constructions', 'forward_attempts')),
        same_request_automatic_retry_allowed=False, partial_outputs_preserved=True)
    return validate_loaded_parent_failure(value, plan)
