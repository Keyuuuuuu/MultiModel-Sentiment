"""Metadata-only preparation for the planned IEMOCAP V001 visual V0 adapter.

An external config SHA binds configuration bytes, never a trained checkpoint.
This module imports no tensor/image/model library and grants no execution or
scientific eligibility. Optional input metadata is only a caller declaration.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

MAX_CONFIG_BYTES = 128 * 1024
CLIP_REVISION = '57c216476eefef5ab752ec549e440a49ae4ae5f3'
MODEL_FIELDS = {
    'branch', 'variant', 'pretrained_name', 'revision', 'freeze_backbone',
    'unfreeze_last_n', 'temporal_dim', 'temporal_layers', 'temporal_heads',
    'pooling_queries', 'position_scale', 'dropout', 'sample_rate',
    'classifier_hidden_dim',
}
INACTIVE_V0_FIELDS = [
    'temporal_dim', 'temporal_layers', 'temporal_heads', 'pooling_queries',
    'position_scale', 'sample_rate',
]
REQUIRED_EVIDENCE = [
    'completed_trained_visual_parent_run_checkpoint_config_and_source_binding',
    'original_visual_training_cohort_manifest_splits_and_actual_class_order',
    'fixed_train_or_val_sample_original_media_and_training_prepared_RGB_byte_binding',
    'actual_CPU_eval_reference_and_named_layer_records_with_bounded_execution_receipt',
    'fixed_target_local_numerical_quality_and_actual_target_matched_interventions',
    'explicit_target_ROI_and_AV_evidence_scope_without_promoting_preview_observations',
]


def _require(value, message):
    if not value:
        raise ValueError(message)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _pairs(items):
    result = {}
    for key, value in items:
        _require(key not in result, 'Duplicate config JSON keys refused')
        result[key] = value
    return result


def _declared_input(metadata):
    if metadata is None:
        return dict(provided=False, structural_checks_passed=None,
                    metadata_or_media_authenticated=False)
    fields = {
        'schema_version', 'sample_id', 'partition', 'cohort_protocol_id',
        'cohort_input_modalities', 'source_kind', 'prepared_dtype',
        'prepared_shape', 'frame_mask', 'frame_times_s', 'crop_duration_s',
    }
    _require(isinstance(metadata, dict) and set(metadata) == fields,
             'Exact declared visual-input metadata fields required')
    _require(metadata['partition'] in ('train', 'val'),
             'Visual preflight refuses test before opening config or input files')
    _require(type(metadata['schema_version']) is int and metadata['schema_version'] == 1,
             'Declared input metadata schema1 required')
    _require(isinstance(metadata['sample_id'], str) and
             re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', metadata['sample_id']),
             'Explicit bounded sample identifier required')
    protocol = metadata['cohort_protocol_id']
    _require(isinstance(protocol, str) and 0 < len(protocol) <= 256 and
             'audio_only' not in protocol.lower(),
             'Audio-only A000/Full5531 protocol cannot qualify visual inputs')
    _require(metadata['cohort_input_modalities'] in (['visual'], ['audio', 'visual']),
             'Declared cohort must explicitly include visual inputs')
    _require(metadata['source_kind'] == 'training_prepared_rgb_declared',
             'Diagnostic preview and feature-cache-only inputs refused')
    _require(metadata['prepared_dtype'] == 'uint8', 'Prepared RGB uint8 declaration required')
    shape = metadata['prepared_shape']
    _require(isinstance(shape, list) and len(shape) == 4 and
             all(type(n) is int for n in shape) and 1 <= shape[0] <= 64 and
             shape[1:] == [224, 224, 3],
             'One to64 prepared THWC RGB224 frames required; diagnostic crops refused')
    mask, times = metadata['frame_mask'], metadata['frame_times_s']
    _require(isinstance(mask, list) and len(mask) == shape[0] and
             all(type(v) is bool for v in mask) and any(mask),
             'Aligned nonempty boolean frame mask required')
    _require(isinstance(times, list) and len(times) == shape[0] and all(_finite(t) for t in times),
             'Aligned finite relative frame timestamps required')
    duration = metadata['crop_duration_s']
    _require(_finite(duration) and 0 < duration <= 30, 'Finite positive bounded crop duration required')
    valid = [t for t, keep in zip(times, mask) if keep]
    _require(all(0 <= t <= duration for t in valid) and
             all(a <= b for a, b in zip(valid, valid[1:])),
             'Ordered valid relative frame times within crop required')
    canonical = json.dumps(metadata, sort_keys=True, ensure_ascii=False,
                           allow_nan=False, separators=(',', ':')).encode('utf-8')
    return dict(provided=True, structural_checks_passed=True,
                declaration_sha256=hashlib.sha256(canonical).hexdigest(),
                sample_id=metadata['sample_id'], partition=metadata['partition'],
                cohort_protocol_id_is_unverified_caller_declaration=protocol,
                declared_frame_count=shape[0], declared_valid_frame_count=sum(mask),
                duplicate_valid_frame_times_preserved=True,
                metadata_or_media_authenticated=False, prepared_RGB_file_opened=False,
                ROI_or_AV_verified=False, parent_bound=False, execution_authorized=False)


def build_visual_v0_preflight(config_path, *, expected_config_sha256,
                              declared_input_metadata=None):
    """Check pinned planned config and optional declarations without inference.

    Metadata validation occurs first, including refusal of test. No protocol
    identifier or real input record is invented when metadata is absent.
    """
    declared = _declared_input(declared_input_metadata)
    _require(isinstance(expected_config_sha256, str) and
             re.fullmatch(r'[0-9a-f]{64}', expected_config_sha256),
             'Explicit external lowercase config SHA256 required')
    path = Path(config_path)
    _require(path.is_file() and not path.is_symlink(), 'Regular config file required')
    before = path.stat()
    _require(0 < before.st_size <= MAX_CONFIG_BYTES, 'Bounded config file required')
    raw = path.read_bytes(); after = path.stat()
    _require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns) and
             len(raw) == before.st_size and hashlib.sha256(raw).hexdigest() == expected_config_sha256,
             'Config bytes changed or external SHA differs')
    config = json.loads(raw, object_pairs_hook=_pairs,
                        parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON refused')))
    _require(isinstance(config, dict) and type(config.get('schema_version')) is int and
             config['schema_version'] == 1 and config.get('dataset') == 'iemocap' and
             config.get('experiment_name') == 'IEMO4-V001' and
             type(config.get('seed')) is int and config['seed'] == 2026,
             'Explicit planned IEMOCAP V001 schema/seed required; no parent promotion')
    model = config.get('model')
    _require(isinstance(model, dict) and set(model) <= MODEL_FIELDS,
             'Unsupported model settings require a new explicit adapter contract')
    expected = dict(branch='visual', variant='v0', pretrained_name='openai/clip-vit-base-patch16',
                    revision=CLIP_REVISION, freeze_backbone=True, unfreeze_last_n=0,
                    classifier_hidden_dim=0)
    _require(all(model.get(k) == v and type(model.get(k)) is type(v) for k, v in expected.items()),
             'Only frozen CLIP-B16 V0 with no-hidden-MLP head is supported')
    _require(_finite(model.get('dropout')) and 0 <= model['dropout'] < 1, 'Finite head dropout required')
    layers = [
        dict(name='backbone.vision_model.encoder.layers.0', selector=[0],
             declared_shape=['valid_frame_count', 197, 768],
             semantics='per_valid_frame_197_contextual_tokens_CLS_plus14x14_patches'),
        dict(name='backbone.vision_model.post_layernorm', selector=[],
             declared_shape=['valid_frame_count', 768],
             semantics='frame_global_pooled_CLS_not_spatial_attribution'),
        dict(name='classifier', selector=[], declared_shape=[1, 'actual_parent_class_count'],
             semantics='whole_prepared_clip_logits_class_order_requires_completed_parent'),
    ]
    return dict(schema_version=1, work_package='VISUAL-V0-PREFLIGHT-001',
        status='planned_architecture_compatible_execution_not_authorized',
        architecture_compatible=True, parent_bound=False, actual_class_order_authenticated=False,
        execution_authorized=False, numerical_attribution_eligible=False,
        config_binding=dict(path=str(path.resolve()), bytes=len(raw), sha256=expected_config_sha256,
                            external_config_bytes_verified=True, training_completion_verified=False),
        architecture=dict(branch='visual', variant='v0', hidden_size=768, image_size=224,
            patch_size=16, patch_grid=[14,14], CLS_token_index=0,
            pretrained_name=expected['pretrained_name'], pretrained_revision=CLIP_REVISION,
            head=['LayerNorm(768)', 'Dropout('+str(model['dropout'])+')', 'Linear(768,actual_parent_class_count)'],
            head_dropout_disabled_in_required_eval=True, no_temporal_module=True,
            inactive_configuration_fields_present=[k for k in INACTIVE_V0_FIELDS if k in model]),
        named_layer_plan=layers, actual_named_layers_recorded=False,
        preprocessing_plan=dict(prepared_layout='T,H,W,RGB_uint8', normalized_layout='B,T,C,H,W_FP32',
            pixel_divisor=255, CLIP_mean=[.48145466,.4578275,.40821073],
            CLIP_std=[.26862954,.26130258,.27577711], training_augmentation=False,
            zero_in_normalized_input='CLIP_channel_means_not_absence_or_neutral_face'),
        declared_input_preflight=declared, required_missing_evidence=list(REQUIRED_EVIDENCE),
        protocol_id_created=False, audio_only_Full5531_reused_as_visual=False,
        model_or_torch_imported=False, model_forwards=0, input_backwards=0,
        media_array_or_weight_files_opened=False, GPU_remote_download_paid_actions=False,
        ROI_identity_verified=False, physical_or_global_AV_verified=False,
        attribution_or_faithfulness_certificate=False)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--expected-config-sha256',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args(argv)
    report=build_visual_v0_preflight(args.config,expected_config_sha256=args.expected_config_sha256)
    output=Path(args.output)
    with output.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status=report['status'],output=str(output.resolve()),
        architecture_compatible=True,parent_bound=False,execution_authorized=False)))

if __name__=='__main__':main()
