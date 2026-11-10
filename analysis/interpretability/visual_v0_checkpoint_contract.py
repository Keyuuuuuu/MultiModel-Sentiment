"""Stdlib consistency checks for non-Tensor visual selection-weight metadata.

Nothing here deserializes a checkpoint or authenticates training, tensors,
media, a completed parent, numerical quality, or permission to execute.
"""
from __future__ import annotations

import hashlib
import json
import math

from .visual_v0_parent_contract import (
    ROLE_ROOTS, canonical_parent_json, parent_spec_sha256, validate_visual_v0_parent_spec,
)
from .visual_v0_parent_files import REVIEWED_SOURCES

WORK_PACKAGE = 'VISUAL-V0-CHECKPOINT-NONTENSOR-METADATA-001'
MODEL_CONFIG = dict(branch='visual', variant='v0', pretrained_name='openai/clip-vit-base-patch16',
    revision='57c216476eefef5ab752ec549e440a49ae4ae5f3', freeze_backbone=True,
    unfreeze_last_n=0, temporal_dim=512, temporal_layers=2, temporal_heads=8,
    pooling_queries=4, position_scale=10., dropout=.2, sample_rate=16000, classifier_hidden_dim=0)
METRIC_FIELDS = {'n', 'wa', 'uar', 'macro_f1', 'precision', 'recall', 'f1',
    'support', 'confusion_matrix', 'loss'}
FALSE_EVIDENCE_FLAGS = ('trained_parent_bound', 'actual_parent_classes_authenticated',
    'original_media_authenticated', 'training_prepared_RGB_authenticated',
    'normalized_FP32_input_exported', 'source_ROI_identity_verified', 'physical_or_global_AV_verified',
    'real_visual_numeric_admission', 'resource_admission', 'execution_authorized',
    'checkpoint_payload_deserialized', 'checkpoint_tensor_metadata_inspected', 'strict_model_state_loading_verified')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_checkpoint_json(value):
    """Reject Tensor/custom-object metadata before producing a canonical copy."""
    pending = [value]
    visited = 0
    while pending:
        item = pending.pop()
        visited += 1
        _require(visited <= 100000, 'Bounded acyclic primitive metadata required')
        if type(item) is dict:
            _require(all(type(key) is str for key in item), 'Primitive string-key metadata dictionaries required')
            pending.extend(item.values())
        elif type(item) is list:
            pending.extend(item)
        elif type(item) is float:
            _require(math.isfinite(item), 'Finite metadata values required')
        else:
            _require(item is None or type(item) in (str, int, bool), 'Tensor/custom-object/tuple metadata refused')
    try:
        raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
            separators=(',', ':')).encode('utf-8')
    except (ValueError, RecursionError, OverflowError) as error:
        raise ValueError('Bounded acyclic finite primitive metadata required') from error
    _require(len(raw) <= 2 * 1024 * 1024, 'Metadata exceeds2MiB canonical bound')
    return raw


def _copy(value):
    return json.loads(canonical_checkpoint_json(value))


def _same(left, right, message):
    _require(canonical_checkpoint_json(left) == canonical_checkpoint_json(right), message)


def checkpoint_scope_flags():
    return dict(nonTensor_metadata_consistency_only=True, expected_file_values_are_declarations=True,
        checkpoint_bytes_opened=False, checkpoint_tensor_metadata_independently_inspected=False,
        strict_model_state_loading_independently_verified=False, physical_training_authenticated=False,
        trained_parent_bound=False, actual_parent_classes_authenticated=False,
        training_prepared_RGB_authenticated=False, source_ROI_identity_verified=False,
        physical_or_global_AV_verified=False, real_visual_numeric_admission=False,
        resource_admission=False, execution_authorized=False, model_forwards=0, input_backwards=0,
        optimizer_RNG_resume_supported=False)


def _configuration(config):
    _require(type(config) is dict and set(config) == {'schema_version', 'experiment_name', 'dataset', 'seed', 'model', 'training'}
        and type(config['schema_version']) is int and config['schema_version'] == 1
        and config['experiment_name'] == 'IEMO4-V001' and config['dataset'] == 'iemocap'
        and type(config['seed']) is int and config['seed'] == 2026, 'Exact original IEMO4-V001 configuration identity required')
    _same(config['model'], MODEL_CONFIG, 'Only exact frozen CLIP-B16 V0 with768-to4 linear head is supported')
    training = config['training']
    _require(type(training) is dict and training.get('precision') == 'bf16'
        and training.get('cache_visual_features') is True and training.get('selection_metric') == 'uar'
        and type(training.get('epochs')) is int and 1 <= training['epochs'] <= 200
        and type(training.get('patience')) is int and 1 <= training['patience'] <= training['epochs'],
        'Original finite BF16 frozen-cache UAR selection settings required')
    return training


def _metrics(metrics):
    _require(type(metrics) is dict and set(metrics) == METRIC_FIELDS
        and type(metrics['n']) is int and metrics['n'] > 0, 'Exact original selected-validation metric fields required')
    for key in ('wa', 'uar', 'macro_f1'):
        _require(type(metrics[key]) is float and math.isfinite(metrics[key]) and 0 <= metrics[key] <= 1,
            'Original validation scores must be finite float fractions')
    _require(type(metrics['loss']) is float and math.isfinite(metrics['loss']) and metrics['loss'] >= 0,
        'Finite nonnegative plain validation loss required')
    for key in ('precision', 'recall', 'f1'):
        values = metrics[key]
        _require(type(values) is list and len(values) == 4
            and all(type(value) is float and math.isfinite(value) and 0 <= value <= 1 for value in values),
            'Exactly four finite per-class validation fractions required')
    support, matrix = metrics['support'], metrics['confusion_matrix']
    _require(type(support) is list and len(support) == 4 and all(type(value) is int and value > 0 for value in support)
        and type(matrix) is list and len(matrix) == 4 and all(type(row) is list and len(row) == 4
            and all(type(value) is int and value >= 0 for value in row) for row in matrix),
        'Four positive class supports and nonnegative integer4x4 confusion matrix required')
    _require([sum(row) for row in matrix] == support and sum(support) == metrics['n'], 'Validation support/count arithmetic differs')
    true = [matrix[index][index] for index in range(4)]
    recalled = [true[index]/support[index] for index in range(4)]
    predicted = [sum(matrix[row][column] for row in range(4)) for column in range(4)]
    precision = [true[index]/predicted[index] if predicted[index] else 0. for index in range(4)]
    f1 = [2*p*r/(p+r) if p+r else 0. for p, r in zip(precision, recalled)]
    expected = dict(wa=sum(true)/metrics['n'], uar=sum(recalled)/4, macro_f1=sum(f1)/4,
        precision=precision, recall=recalled, f1=f1)
    for key, value in expected.items():
        pairs = zip(metrics[key], value) if type(value) is list else [(metrics[key], value)]
        _require(all(abs(left-right) <= 1e-12 for left, right in pairs), 'Selected-validation metric arithmetic differs')


def validate_visual_v0_checkpoint_payload_metadata(payload_metadata, payload_epoch, payload_val_metrics, *,
        parent_spec, expected_config, expected_training_metadata, expected_fit_summary,
        expected_selected_val_metrics, file_evidence):
    """Compare loaded primitive fields to separately supplied original evidence.

    Callers must bind the expected dictionaries to their original file bytes in
    their own file layer. Matching declarations never grant parent authority.
    """
    spec = validate_visual_v0_parent_spec(parent_spec)
    config, metadata, fit, selected, evidence = [_copy(value) for value in
        (expected_config, expected_training_metadata, expected_fit_summary, expected_selected_val_metrics, file_evidence)]
    actual_metadata, actual_metrics = _copy(payload_metadata), _copy(payload_val_metrics)
    _require(type(actual_metadata) is dict, 'Loaded checkpoint metadata must be a primitive dictionary')
    training = _configuration(config)
    _same(actual_metadata, metadata, 'Checkpoint metadata differs from original training metadata file values')
    _same(metadata.get('config'), config, 'Original metadata config differs from the original configuration file values')
    parent = spec['parent']
    for key, expected in [('classes', parent['classes']), ('fold', parent['fold']),
            ('protocol', parent['protocol_id']), ('manifest_sha256', spec['artifacts']['manifest']['sha256']),
            ('split_sha256', spec['artifacts']['splits']['sha256'])]:
        _same(metadata.get(key), expected, 'Checkpoint original protocol/class/fold binding differs: '+key)
    _require(type(metadata.get('train_samples')) is int and metadata['train_samples'] > 0
        and type(metadata.get('val_samples')) is int and metadata['val_samples'] > 0, 'Original integer train/val counts required')
    _require(type(metadata.get('environment')) is dict
        and type(metadata['environment'].get('source_sha256')) is dict, 'Original source environment mapping required')
    for role, basename in [('model_source', 'models.py'), ('dataset_source', 'datasets.py'), ('train_source', 'train.py')]:
        _require(metadata['environment']['source_sha256'].get(basename) == spec['artifacts'][role]['sha256'] == REVIEWED_SOURCES[basename],
            'Checkpoint environment and reviewed original source binding differ')
    _require(type(evidence) is dict and type(evidence.get('schema_version')) is int and evidence['schema_version'] == 1
        and evidence.get('work_package') == 'VISUAL-V0-PARENT-FILE-EVIDENCE-001'
        and evidence.get('status') == 'twelve_file_bindings_and_internal_evidence_consistent_checkpoint_not_deserialized'
        and evidence.get('parent_spec_sha256') == parent_spec_sha256(spec), 'Original parent-file evidence report binding required')
    _same(evidence.get('parent'), parent, 'Parent-file report parent identity differs')
    _same(evidence.get('sample'), spec['sample'], 'Parent-file report sample identity differs')
    observed = evidence.get('observed_file_bindings')
    _require(type(observed) is dict and set(observed) == set(ROLE_ROOTS), 'All twelve original file bindings required')
    for role, row in observed.items():
        _same(row, {key: spec['artifacts'][role][key] for key in ('bytes', 'sha256')}, 'Observed original artifact binding differs: '+role)
    _require(evidence.get('checkpoint_file_hashed') is True and all(evidence.get(key) is False for key in FALSE_EVIDENCE_FLAGS)
        and type(evidence.get('model_forwards')) is int and evidence['model_forwards'] == 0
        and type(evidence.get('input_backwards')) is int and evidence['input_backwards'] == 0,
        'File consistency report cannot promote payload/model/parent/media/resource authority')
    _require(type(payload_epoch) is int and 1 <= payload_epoch <= training['epochs']
        and type(fit) is dict and type(fit.get('best_epoch')) is int and payload_epoch == fit['best_epoch']
        and type(fit.get('epochs_completed')) is int and payload_epoch <= fit['epochs_completed'] <= training['epochs']
        and fit.get('selection_metric') == 'uar' and fit.get('test_evaluated') is False
        and fit.get('checkpoint_sha256') == spec['artifacts']['checkpoint']['sha256'],
        'Loaded selection epoch/summary/checkpoint binding differs; optimizer resume is not supported')
    consistency = evidence.get('selection_consistency')
    _require(type(consistency) is dict and type(consistency.get('best_epoch')) is int
        and consistency['best_epoch'] == payload_epoch and type(consistency.get('epochs_completed')) is int
        and consistency['epochs_completed'] == fit['epochs_completed'], 'Parent-file selected epoch/count differs')
    _metrics(actual_metrics)
    _metrics(selected)
    _same(actual_metrics, selected, 'Loaded full validation metrics differ from original selected-epoch values')
    _require(actual_metrics['n'] == metadata['val_samples'] and type(fit.get('best_validation_value')) is float
        and fit['best_validation_value'] == actual_metrics['uar']
        and type(consistency.get('reported_best_validation_value')) is float
        and consistency['reported_best_validation_value'] == actual_metrics['uar'], 'Selected UAR or validation count differs')
    return dict(schema_version=1, work_package=WORK_PACKAGE,
        status='loaded_nonTensor_selection_metadata_matches_declared_original_file_evidence',
        parent_spec_sha256=parent_spec_sha256(spec), selected_epoch=payload_epoch,
        selected_val_metrics_canonical_sha256=hashlib.sha256(canonical_checkpoint_json(actual_metrics)).hexdigest(),
        payload_metadata_canonical_sha256=hashlib.sha256(canonical_checkpoint_json(actual_metadata)).hexdigest(),
        expected_configuration_canonical_sha256=hashlib.sha256(canonical_checkpoint_json(config)).hexdigest(),
        checkpoint_sha256=spec['artifacts']['checkpoint']['sha256'], classes=list(parent['classes']),
        fold=parent['fold'], protocol_id=parent['protocol_id'], source_sha256=dict(REVIEWED_SOURCES),
        checkpoint_semantics='validation_selection_weights_not_optimizer_RNG_resume_checkpoint',
        complete_payload_top_level_keys_require_separate_tensor_layer_check=True,
        full_selected_val_metrics_match=True, scope=checkpoint_scope_flags())
