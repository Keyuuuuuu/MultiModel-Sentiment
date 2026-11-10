"""Strict stdlib declarations for a prospective IEMOCAP V001 visual parent.

No file, array, checkpoint payload or model is opened. Passing this contract
establishes declaration consistency only, never parent or media authenticity.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import re

WORK_PACKAGE = 'VISUAL-V0-PARENT-EVIDENCE-001'
CLASSES = ('ang', 'hap', 'neu', 'sad')
MIB = 1024 * 1024
GIB = 1024 * MIB
ROLE_ROOTS = {
    'configuration': 'run', 'training_metadata': 'run', 'fit_summary': 'run',
    'run_status': 'run', 'manifest': 'protocol', 'splits': 'protocol',
    'epochs': 'run', 'checkpoint': 'run', 'model_source': 'sources',
    'dataset_source': 'sources', 'train_source': 'sources', 'prepared_npz': 'prepared',
}
ROLE_LIMITS = {role: 2 * MIB for role in ROLE_ROOTS}
ROLE_LIMITS.update(checkpoint=4 * GIB, prepared_npz=32 * MIB, manifest=32 * MIB,
    model_source=MIB, dataset_source=MIB, train_source=MIB)
SOURCE_BASENAMES = {'model_source': 'models.py', 'dataset_source': 'datasets.py', 'train_source': 'train.py'}
SPEC_FIELDS = {'schema_version', 'work_package', 'parent', 'sample', 'artifacts', 'analysis_view', 'scope'}
PARENT_FIELDS = {'dataset', 'experiment_id', 'run_id', 'fold', 'seed', 'classes', 'protocol_id'}
DESCRIPTOR_FIELDS = {'root', 'path', 'bytes', 'sha256'}
ANALYSIS_VIEW = dict(mode='fixed_analysis_eval_no_flip', precision='fp32',
    historical_training_step_replayed=False, feature_cache_accepted_as_RGB=False)
RESERVED_WINDOWS_NAMES = {'CON', 'PRN', 'AUX', 'NUL'} | {
    prefix + str(index) for prefix in ('COM', 'LPT') for index in range(1, 10)}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_parent_json(value):
    """UTF-8, sorted keys, no nonfinite constants and no trailing newline."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode('utf-8')


def _identifier(value, maximum=128):
    return type(value) is str and len(value) <= maximum and '..' not in value and re.fullmatch(
        r'[A-Za-z0-9][A-Za-z0-9_.-]*', value) is not None and not value.endswith('.')


def _portable_path(value):
    if type(value) is not str or not 1 <= len(value) <= 512 or '..' in value or ':' in value or '\\' in value:
        return False
    segments = value.split('/')
    return all(_identifier(segment) and segment.split('.')[0].upper() not in RESERVED_WINDOWS_NAMES
        for segment in segments)


def _descriptor(role, value, sample_id):
    _require(type(value) is dict and set(value) == DESCRIPTOR_FIELDS, 'Exact artifact descriptor fields required')
    _require(type(value['root']) is str and value['root'] == ROLE_ROOTS[role], 'Artifact role has an incompatible root')
    _require(_portable_path(value['path']), 'Bounded safe portable POSIX artifact path required')
    _require(type(value['bytes']) is int and 0 < value['bytes'] <= ROLE_LIMITS[role],
        'Artifact size must be a positive bounded integer for its role')
    _require(type(value['sha256']) is str and re.fullmatch('[0-9a-f]{64}', value['sha256']) is not None,
        'Explicit lowercase artifact SHA256 required')
    basename = value['path'].rsplit('/', 1)[-1]
    if role == 'checkpoint':
        _require(basename.endswith('.pt'), 'Selection weight artifact requires .pt suffix; filename does not authenticate payload')
    if role == 'prepared_npz':
        _require(basename == sample_id + '.npz', 'Prepared NPZ basename must bind the selected sample ID')
    if role in SOURCE_BASENAMES:
        _require(basename == SOURCE_BASENAMES[role], 'Original training source basename differs')
    return {key: value[key] for key in ('root', 'path', 'bytes', 'sha256')}


def scope_flags():
    """No caller declaration can grant file, checkpoint, scientific or run authority."""
    return dict(declaration_only=True, structural_evidence_consistency_only=True,
        files_opened=False, file_bytes_verified=False, training_completion_authenticated=False,
        checkpoint_payload_metadata_inspected=False, strict_state_loading_verified=False,
        trained_parent_bound=False, actual_parent_classes_authenticated=False,
        original_media_authenticated=False, training_prepared_RGB_authenticated=False,
        source_ROI_identity_verified=False, physical_or_global_AV_verified=False,
        historical_training_step_replayed=False, real_visual_numeric_admission=False,
        resource_admission=False, execution_authorized=False,
        model_forwards=0, input_backwards=0, fit_or_test_performed=False)


def validate_visual_v0_parent_spec(spec):
    """Validate exact prospective evidence bindings without inspecting any file."""
    _require(type(spec) is dict and set(spec) == SPEC_FIELDS, 'Exact visual parent evidence spec fields required')
    _require(type(spec['schema_version']) is int and spec['schema_version'] == 1
        and spec['work_package'] == WORK_PACKAGE, 'Visual parent schema1 and exact work package required')
    parent = spec['parent']
    _require(type(parent) is dict and set(parent) == PARENT_FIELDS, 'Exact prospective parent identity fields required')
    _require(parent['dataset'] == 'iemocap' and parent['experiment_id'] == 'IEMO4-V001',
        'Only IEMOCAP IEMO4-V001 visual parent declarations are supported')
    run_id = parent['run_id']
    _require(type(run_id) is str and re.fullmatch(r'R[0-9]{8}-[0-9a-f]{8}', run_id) is not None,
        'Original frozen run identity RYYYYMMDD-8hex required')
    try:
        datetime.strptime(run_id[1:9], '%Y%m%d')
    except ValueError as error:
        raise ValueError('Frozen run identity must contain a valid calendar date') from error
    _require(type(parent['fold']) is int and 0 <= parent['fold'] <= 4,
        'Original fold must be an integer in0..4')
    _require(type(parent['seed']) is int and parent['seed'] == 2026, 'Frozen seed2026 required')
    _require(type(parent['classes']) is list and parent['classes'] == list(CLASSES)
        and all(type(value) is str for value in parent['classes']), 'Exact original four-class order required')
    _require(_identifier(parent['protocol_id'], 160), 'Explicit safe original visual protocol identity required')
    _require('audio_only' not in parent['protocol_id'].lower()
        and 'crema' not in parent['protocol_id'].lower(), 'Audio-only or CREMA protocol cannot qualify as visual IEMOCAP')
    sample = spec['sample']
    _require(type(sample) is dict and set(sample) == {'sample_id', 'partition'}, 'Exact selected sample identity fields required')
    _require(_identifier(sample['sample_id']) and sample['partition'] in ('train', 'val'),
        'One bounded train/val sample declaration required; test is refused')
    artifacts = spec['artifacts']
    _require(type(artifacts) is dict and set(artifacts) == set(ROLE_ROOTS), 'All twelve exact evidence artifact roles required')
    canonical_artifacts = {role: _descriptor(role, artifacts[role], sample['sample_id']) for role in ROLE_ROOTS}
    locations = [(row['root'], row['path']) for row in canonical_artifacts.values()]
    _require(len(set(locations)) == len(locations), 'Distinct evidence roles cannot alias a root/path')
    # Case-insensitive aliases are unsafe on the Windows workstation too.
    _require(len({(root, path.casefold()) for root, path in locations}) == len(locations),
        'Portable artifact locations must not collide by letter case')
    _require(type(spec['analysis_view']) is dict
        and canonical_parent_json(spec['analysis_view']) == canonical_parent_json(ANALYSIS_VIEW),
        'Only fixed FP32 eval without flip, historical step replay or RGB feature-cache substitution is declared')
    _require(type(spec['scope']) is dict and canonical_parent_json(spec['scope']) == canonical_parent_json(scope_flags()),
        'Visual parent declaration scope cannot be promoted')
    expected = dict(schema_version=1, work_package=WORK_PACKAGE,
        parent=dict(dataset='iemocap', experiment_id='IEMO4-V001', run_id=run_id,
            fold=parent['fold'], seed=2026, classes=list(CLASSES), protocol_id=parent['protocol_id']),
        sample=dict(sample_id=sample['sample_id'], partition=sample['partition']),
        artifacts=canonical_artifacts, analysis_view=dict(ANALYSIS_VIEW), scope=scope_flags())
    _require(canonical_parent_json(spec) == canonical_parent_json(expected), 'Visual parent declaration metadata differs')
    return expected


def parent_spec_sha256(spec):
    return hashlib.sha256(canonical_parent_json(validate_visual_v0_parent_spec(spec))).hexdigest()


def assess_visual_v0_parent_spec(spec):
    """List required file checks; consistent declarations are not authenticated evidence."""
    spec = validate_visual_v0_parent_spec(spec)
    checks = [dict(role=role, **spec['artifacts'][role]) for role in ROLE_ROOTS]
    return dict(schema_version=1, work_package=WORK_PACKAGE,
        status='structural_declaration_consistent_evidence_not_authenticated',
        parent_spec_sha256=parent_spec_sha256(spec), structural_checks_passed=True,
        required_file_byte_checks=checks,
        required_content_checks=[
            'configuration_exact_IEMO4_V001_frozen_CLIP224_B16_768_linear4_head_revision_dropout',
            'run_metadata_fit_summary_epochs_checkpoint_SHA_selected_epoch_original_class_order_consistency',
            'original_manifest_splits_protocol_fold_disjoint_IDs_and_selected_train_or_val_membership',
            'original_frozen_model_dataset_train_source_bytes_and_training_semantics',
            'actual_prepared_NPZ_RGB_uint8_THWC224_mask_times_and_training_frame_provenance',
            'future_checkpoint_payload_metadata_and_strict_full_state_loading_in_separate_admitted_scope',
        ],
        checkpoint_semantics='validation_selection_weights_not_optimizer_RNG_resume_checkpoint',
        architecture_or_completion_is_not_proven_by_filename_or_status_string=True,
        analysis_FP32_eval_does_not_claim_historical_training_probability_reproduction=True,
        source_config_checkpoint_media_and_model_execution_authenticated=False, scope=scope_flags())
