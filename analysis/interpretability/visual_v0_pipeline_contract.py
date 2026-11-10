"""Pure frozen plans and metadata joins for prospective visual V0 pipelines.

This module verifies only a plan's external JSON bytes and declaration
consistency. It imports no tensor/model library and grants no execution,
trained-parent, numerical or resource admission.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .visual_v0_control_plan import canonical_plan_sha256, validate_visual_v0_control_plan
from .visual_v0_mmap_contract import REAL_MODE, validate_clip_vision_architecture
from .visual_v0_parent_contract import (
    ROLE_ROOTS, _portable_path, parent_spec_sha256, validate_visual_v0_parent_spec,
)
from .visual_v0_rgb_export_contract import validate_visual_v0_rgb_export_descriptor
from .visual_v0_token_layout import ENCODER, POOLED, CLASSIFIER

WORK_PACKAGE = 'VISUAL-V0-PIPELINE-PLAN-001'
CLASSES = ['ang', 'hap', 'neu', 'sad']
MODES = ('single_reference', 'six_manual_controls')
PROFILES = dict(single_reference='VISUAL_V0_PIPELINE_SINGLE_REFERENCE_CPU_V1',
    six_manual_controls='VISUAL_V0_PIPELINE_SIX_MANUAL_CONTROLS_CPU_V1')
NAMED_LAYERS = [ENCODER, POOLED, CLASSIFIER]
MAX_PLAN_BYTES = 128 * 1024
BINDING_LIMITS = dict(parent_spec=128 * 1024, architecture=65536, control_plan=128 * 1024)
PLAN_FIELDS = {'schema_version', 'work_package', 'plan_id', 'mode', 'evidence_origin',
    'sample', 'bindings', 'target', 'named_layers', 'analysis', 'outputs', 'resource', 'scope'}
ANALYSIS = dict(device='cpu', precision='fp32', attention_backend='eager', eval=True,
    horizontal_flip=False, historical_BF16_reproduction=False)
RESOURCE_LIMIT_FIELDS = {'cooperative_worker_seconds', 'maximum_worker_seconds',
    'maximum_process_commit_bytes', 'maximum_output_bytes'}
REQUIRED_FUTURE_GATES = [
    'external_plan_spec_architecture_RGB_and_control_file_pins_rechecked_in_worker',
    'fresh_independent_mode_specific_CPU_Job_and_exact_PID_resource_admission_before_heavy_imports',
    'original_file_bound_checkpoint_payload_metadata_and_strict_REAL_MODE_materialization',
    'same_loaded_model_object_passed_directly_to_capture_without_substitution',
    'model_state_and_all_buffer_SHA_after_loader_and_immediately_before_capture',
    'new_trace_state_guards_or_control_global_guard_equal_loaded_model_state_and_buffer_SHA',
    'original_checkpoint_SHA_and_identity_rechecked_after_entire_capture_or_control_sequence',
    'original_batch_RNG_training_flags_hooks_and_parameter_gradients_preserved',
    'actual_new_mandatory_named_layer_records_and_independent_saved_byte_readback',
    'initial_input_label_target_fixed_across_all_conditions',
]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_pipeline_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(',', ':')).encode('utf-8')


def _hex(value):
    return type(value) is str and len(value) == 64 and all(character in '0123456789abcdef' for character in value)


def _identifier(value):
    return _portable_path(value) and '/' not in value


def _same(left, right, message):
    _require(canonical_pipeline_json(left) == canonical_pipeline_json(right), message)


def scope_flags():
    return dict(pipeline_plan_only=True, caller_dicts_are_unverified_declarations=True,
        file_pins_alone_are_not_parent_or_media_provenance=True,
        same_model_instance_and_state_buffer_SHA_gates_required=True,
        final_checkpoint_guard_after_all_calls_required=True,
        mode_specific_resource_declarations_are_not_admission=True,
        artifact_file_bytes_independently_authenticated=False,
        trained_parent_bound=False, actual_parent_classes_authenticated=False,
        model_or_tensor_state_verified=False, normalized_batch_materialized=False,
        named_layers_captured=False, heavy_orchestration_executed=False,
        actual_checkpoint_deserializations=0, actual_model_constructions=0,
        actual_model_forwards=0, actual_input_backwards=0,
        real_ready=False, real_visual_numeric_admission=False,
        source_ROI_identity_verified=False, physical_or_global_AV_verified=False,
        resource_admitted=False, execution_authorized=False,
        historical_BF16_probabilities_reproduced=False,
        existing_synthetic_resource_profile_transferred_to_real=False)


def _file_binding(role, value):
    _require(type(value) is dict and set(value) == {'path', 'bytes', 'sha256'}, 'Exact pinned file binding fields required')
    _require(_portable_path(value['path']) and type(value['bytes']) is int
        and 0 < value['bytes'] <= BINDING_LIMITS[role] and _hex(value['sha256']),
        'Safe bounded relative file path, size and external SHA required')
    return dict(path=value['path'], bytes=value['bytes'], sha256=value['sha256'])


def _resource(mode, limits):
    _require(type(limits) is dict and set(limits) == RESOURCE_LIMIT_FIELDS, 'Exact four finite resource limit declarations required')
    cooperative, worker = limits['cooperative_worker_seconds'], limits['maximum_worker_seconds']
    memory, output = limits['maximum_process_commit_bytes'], limits['maximum_output_bytes']
    _require(type(cooperative) is int and 0 < cooperative <= 120
        and type(worker) is int and cooperative < worker <= 240,
        'Finite cooperative and longer external worker deadlines required')
    _require(type(memory) is int and 0 < memory <= 8 * 1024**3
        and type(output) is int and 0 < output <= (32 if mode == 'single_reference' else 256) * 1024**2,
        'Positive bounded process/output declarations required')
    return dict(profile_id=PROFILES[mode], maximum_model_forwards=1 if mode == 'single_reference' else 6,
        maximum_input_backward_calls=0, maximum_checkpoint_loads=1,
        maximum_meta_branch_constructions=1, maximum_torch_threads=1, **limits)


def build_visual_v0_pipeline_plan(*, plan_id, mode, evidence_origin, sample_id,
        partition, label_index, bindings, case_id, resource_limits):
    _require(mode in MODES and type(label_index) is int and 0 <= label_index < 4,
        'Explicit supported mode and initial label index required')
    value = dict(schema_version=1, work_package=WORK_PACKAGE, plan_id=plan_id, mode=mode,
        evidence_origin=evidence_origin, sample=dict(sample_id=sample_id, partition=partition, label_index=label_index),
        bindings=json.loads(canonical_pipeline_json(bindings)),
        target=dict(selector='initial_input_label_not_variant_argmax', index=label_index,
            **{'class': CLASSES[label_index]}, frozen_across_conditions=True),
        named_layers=list(NAMED_LAYERS), analysis=dict(ANALYSIS),
        outputs=dict(case_id=case_id, reference_trace_ids=[case_id] if mode == 'single_reference'
            else [f'c{index:02d}' for index in range(6)], comparison_id=None if mode == 'single_reference' else case_id),
        resource=_resource(mode, dict(resource_limits)), scope=scope_flags())
    return validate_visual_v0_pipeline_plan(value)


def validate_visual_v0_pipeline_plan(value):
    _require(type(value) is dict and set(value) == PLAN_FIELDS, 'Exact frozen visual pipeline plan fields required')
    _require(type(value['schema_version']) is int and value['schema_version'] == 1
        and value['work_package'] == WORK_PACKAGE and _identifier(value['plan_id']), 'Pipeline schema1 and bounded explicit plan identity required')
    mode = value['mode']
    _require(mode in MODES and value['evidence_origin'] in ('synthetic_fixture', 'provided_evidence_unverified'),
        'Supported prospective pipeline mode and unverified evidence origin required')
    sample = value['sample']
    _require(type(sample) is dict and set(sample) == {'sample_id', 'partition', 'label_index'}
        and _identifier(sample['sample_id']) and sample['partition'] in ('train', 'val')
        and type(sample['label_index']) is int and 0 <= sample['label_index'] < 4,
        'Exactly one initial-label train/val sample required; test is refused')
    bindings = value['bindings']
    _require(type(bindings) is dict and set(bindings) == {'parent_spec', 'architecture', 'rgb_export', 'control_plan'}, 'Exact four evidence binding roles required')
    canonical_bindings = {role: _file_binding(role, bindings[role]) for role in ('parent_spec', 'architecture')}
    rgb = bindings['rgb_export']
    _require(type(rgb) is dict and set(rgb) == {'directory', 'manifest_bytes', 'manifest_sha256'}
        and _portable_path(rgb['directory']) and type(rgb['manifest_bytes']) is int
        and 0 < rgb['manifest_bytes'] <= 65536 and _hex(rgb['manifest_sha256']), 'Bounded relative RGB directory and external manifest file pin required')
    canonical_bindings['rgb_export'] = dict(rgb)
    if mode == 'single_reference':
        _require(bindings['control_plan'] is None, 'Single fresh reference does not include a control plan or extra baseline')
        canonical_bindings['control_plan'] = None
    else:
        canonical_bindings['control_plan'] = _file_binding('control_plan', bindings['control_plan'])
    paths = [row['path'].casefold() for role, row in canonical_bindings.items() if role != 'rgb_export' and row is not None]
    _require(len(paths) == len(set(paths)), 'Pinned pipeline files cannot alias by path or case')
    rgb_directory = rgb['directory'].casefold()
    _require(all(path != rgb_directory and not path.startswith(rgb_directory + '/') for path in paths),
        'Evidence files cannot be inside or alias the closed RGB export directory')
    target = dict(selector='initial_input_label_not_variant_argmax', index=sample['label_index'],
        **{'class': CLASSES[sample['label_index']]}, frozen_across_conditions=True)
    _same(value['target'], target, 'Only the original fixed truth label is supported; prediction selectors are refused')
    _same(value['named_layers'], NAMED_LAYERS, 'The exact three supported V0 named layers are required')
    _same(value['analysis'], ANALYSIS, 'Fixed CPU/eager/FP32 eval analysis declaration required')
    output = value['outputs']
    _require(type(output) is dict and set(output) == {'case_id', 'reference_trace_ids', 'comparison_id'}
        and _identifier(output['case_id']), 'Exact bounded new output identities required')
    expected_output = dict(case_id=output['case_id'], reference_trace_ids=[output['case_id']] if mode == 'single_reference'
        else [f'c{index:02d}' for index in range(6)], comparison_id=None if mode == 'single_reference' else output['case_id'])
    _same(output, expected_output, 'Output IDs must represent one fresh reference or the six internal fresh traces; no extra reference reuse')
    resource = value['resource']
    fixed_resource_fields = {'profile_id', 'maximum_model_forwards', 'maximum_input_backward_calls',
        'maximum_checkpoint_loads', 'maximum_meta_branch_constructions', 'maximum_torch_threads'}
    _require(type(resource) is dict and set(resource) == fixed_resource_fields | RESOURCE_LIMIT_FIELDS,
        'Exact independent mode-specific finite resource declaration required')
    expected_resource = _resource(mode, {name: resource[name] for name in RESOURCE_LIMIT_FIELDS})
    _same(resource, expected_resource, 'Resource identity/counts cannot transfer another mode or synthetic profile')
    _same(value['scope'], scope_flags(), 'Pipeline declarations cannot promote resource, execution or scientific eligibility')
    expected = dict(schema_version=1, work_package=WORK_PACKAGE, plan_id=value['plan_id'], mode=mode,
        evidence_origin=value['evidence_origin'], sample=dict(sample), bindings=canonical_bindings,
        target=target, named_layers=list(NAMED_LAYERS), analysis=dict(ANALYSIS), outputs=expected_output,
        resource=expected_resource, scope=scope_flags())
    _same(value, expected, 'Pipeline declaration differs from canonical frozen schema')
    return json.loads(canonical_pipeline_json(expected))


def pipeline_plan_sha256(value):
    """Semantic canonical SHA without LF; distinct from a plan file's external SHA."""
    return hashlib.sha256(canonical_pipeline_json(validate_visual_v0_pipeline_plan(value))).hexdigest()


def _linked(path):
    return path.is_symlink() or bool(getattr(path, 'is_junction', lambda: False)())


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def load_visual_v0_pipeline_plan(path, *, expected_sha256):
    """Read a stable externally pinned canonical plan file; never an unpinned dict."""
    _require(_hex(expected_sha256), 'Explicit external lowercase plan-file SHA required')
    path = Path(path).absolute()
    _require(path.is_file() and not _linked(path) and not any(_linked(parent) for parent in path.parents), 'Regular unlinked plan file required')
    before = _identity(path.stat())
    _require(0 < before[2] <= MAX_PLAN_BYTES, 'Bounded plan JSON file required')
    with path.open('rb') as stream:
        opened = _identity(os.fstat(stream.fileno()))
        _require(opened[:4] == before[:4], 'Plan changed before open')
        raw = stream.read(MAX_PLAN_BYTES + 1)
        _require(_identity(os.fstat(stream.fileno())) == opened, 'Plan stream changed while read')
    _require(path.is_file() and not _linked(path) and not any(_linked(parent) for parent in path.parents)
        and _identity(path.stat()) == before and len(raw) == before[2]
        and hashlib.sha256(raw).hexdigest() == expected_sha256, 'Plan-file identity/size or external SHA differs')
    def pairs(items):
        result = {}
        for key, item in items:
            _require(key not in result, 'Duplicate plan JSON keys refused')
            result[key] = item
        return result
    def invalid(_value):
        raise ValueError('Nonfinite plan JSON refused')
    try:
        value = validate_visual_v0_pipeline_plan(json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid))
    except (UnicodeError, json.JSONDecodeError, OverflowError, RecursionError) as error:
        raise ValueError('Finite bounded UTF-8 pipeline plan required') from error
    _require(raw == canonical_pipeline_json(value) + b'\n', 'Frozen plan file requires canonical JSON and exactly one LF')
    return value


def join_visual_v0_pipeline_metadata(plan, *, parent_spec, parent_file_evidence,
        architecture, rgb_descriptor, control_plan=None):
    """Join already supplied metadata; callers must separately verify file pins.

    This helper never treats a caller's evidence dictionary as independently
    authenticated file data. The root file layer owns every external read.
    """
    plan = validate_visual_v0_pipeline_plan(plan)
    spec = validate_visual_v0_parent_spec(parent_spec)
    rgb = validate_visual_v0_rgb_export_descriptor(rgb_descriptor)
    checked_architecture = validate_clip_vision_architecture(architecture, mode=REAL_MODE)
    sample, context = plan['sample'], rgb['context']
    _same(spec['sample'], {key: sample[key] for key in ('sample_id', 'partition')}, 'Parent spec and frozen sample identity differ')
    _require(context['sample_id'] == sample['sample_id'] and context['partition'] == sample['partition']
        and context['label_index'] == sample['label_index'] and context['classes'] == CLASSES,
        'RGB export and initial sample/class/label declaration differ')
    expected_RGB_origin = 'synthetic_fixture' if plan['evidence_origin'] == 'synthetic_fixture' else 'provided_prepared_unverified'
    expected_model_origin = 'synthetic_fixture' if plan['evidence_origin'] == 'synthetic_fixture' else 'provided_model_unverified'
    _require(context['origin'] == expected_RGB_origin and (rgb['normalization']['lut_kind'] != 'unit_only_fixture'
        or plan['evidence_origin'] == 'synthetic_fixture'), 'Explicit unverified RGB-to-model origin mapping required')
    prepared = spec['artifacts']['prepared_npz']
    _require(rgb['source_prepared']['sha256'] == prepared['sha256'] and rgb['source_prepared']['bytes'] == prepared['bytes'],
        'RGB export does not bind the original parent prepared NPZ bytes')
    evidence = parent_file_evidence
    _require(type(evidence) is dict and evidence.get('work_package') == 'VISUAL-V0-PARENT-FILE-EVIDENCE-001'
        and evidence.get('status') == 'twelve_file_bindings_and_internal_evidence_consistent_checkpoint_not_deserialized'
        and evidence.get('parent_spec_sha256') == parent_spec_sha256(spec)
        and evidence.get('external_spec_sha256') == plan['bindings']['parent_spec']['sha256'],
        'Declared parent-file report/spec semantic and external byte bindings differ')
    _same(evidence.get('parent'), spec['parent'], 'Parent file identity differs')
    _same(evidence.get('sample'), spec['sample'], 'Parent file sample differs')
    observed = evidence.get('observed_file_bindings')
    _require(type(observed) is dict and set(observed) == set(ROLE_ROOTS), 'All twelve original file bindings required')
    for role, fixed in spec['artifacts'].items():
        _same(observed[role], {key: fixed[key] for key in ('bytes', 'sha256')}, 'Original role SHA/size differs: ' + role)
    _require(type(evidence.get('selected_original_label')) is int and evidence['selected_original_label'] == sample['label_index']
        and evidence.get('selected_original_label_name') == CLASSES[sample['label_index']]
        and evidence.get('selected_partition_metadata_membership_verified') is True,
        'Initial target must be the original cohort truth label inside the selected train/val partition')
    provenance = evidence.get('prepared_RGB_header_and_small_provenance')
    _require(type(provenance) is dict and provenance.get('frame_count') == context['frame_count']
        and provenance.get('observed_file_sha256') == prepared['sha256']
        and provenance.get('observed_file_bytes') == prepared['bytes'], 'Parent prepared header/byte identity differs from RGB export')
    _same(provenance.get('frame_mask'), context['frame_mask'], 'Parent and RGB frame masks differ')
    _same(provenance.get('frame_times_s'), context['frame_times_s'], 'Parent and RGB exact frame times differ')
    metadata = provenance.get('metadata')
    _require(type(metadata) is dict and metadata.get('sample_id') == sample['sample_id']
        and metadata.get('crop_duration_s') == context['prepared_duration_s']
        and hashlib.sha256(canonical_pipeline_json(metadata)).hexdigest() == context['preparation_metadata_sha256'],
        'Original preparation metadata/duration differs from RGB export')
    for key in ('trained_parent_bound', 'actual_parent_classes_authenticated', 'real_visual_numeric_admission',
            'resource_admission', 'execution_authorized', 'checkpoint_payload_deserialized', 'strict_model_state_loading_verified'):
        _require(evidence.get(key) is False, 'A metadata join cannot accept promoted parent-file eligibility flags')
    _require(type(evidence.get('model_forwards')) is int and evidence['model_forwards'] == 0
        and type(evidence.get('input_backwards')) is int and evidence['input_backwards'] == 0,
        'Parent-file evidence must remain model-free')
    control_semantic_sha = None
    if plan['mode'] == 'single_reference':
        _require(control_plan is None, 'Single reference has no additional control or reused baseline')
    else:
        control = validate_visual_v0_control_plan(control_plan)
        inputs = control['inputs']
        frame_record = next(row for row in rgb['records'] if row['name'] == 'frames')
        _require(inputs['sample_id'] == sample['sample_id'] and inputs['partition'] == sample['partition']
            and inputs['label_index'] == sample['label_index'] and inputs['origin'] == expected_model_origin
            and inputs['input_frames_sha256'] == frame_record['sha256']
            and inputs['prepared_duration_s'] == context['prepared_duration_s'], 'Control plan sample/origin/fixed-label/original-frame binding differs')
        _same(inputs['frame_mask'], context['frame_mask'], 'Control original mask differs from RGB export')
        _same(inputs['frame_times_s'], context['frame_times_s'], 'Control original F32 times differ from RGB export')
        _same(control['frame_shape'], frame_record['shape'], 'Control shape differs from RGB output')
        control_semantic_sha = canonical_plan_sha256(control)
    return dict(schema_version=1, work_package=WORK_PACKAGE,
        status='pipeline_metadata_declarations_consistent_no_model_or_resource_admission',
        pipeline_plan_semantic_sha256=pipeline_plan_sha256(plan),
        parent_spec_semantic_sha256=parent_spec_sha256(spec),
        external_parent_spec_file_sha256=plan['bindings']['parent_spec']['sha256'],
        control_plan_semantic_sha256=control_semantic_sha, mode=plan['mode'], sample=dict(sample),
        mapped_model_origin=expected_model_origin, architecture_declaration=checked_architecture,
        planned_future_model_forwards=plan['resource']['maximum_model_forwards'],
        planned_future_input_backwards=0, required_future_gates=list(REQUIRED_FUTURE_GATES),
        observed_checkpoint_deserializations=0, observed_model_constructions=0,
        observed_model_forwards=0, observed_input_backwards=0, scope=scope_flags())
