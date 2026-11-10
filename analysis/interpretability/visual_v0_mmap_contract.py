"""Pure declarations for offline CLIP V0 meta/assign materialization.

Symbolic shape and report consistency never authenticates tensor bytes,
checkpoint history, trained parents, model execution or resource authority.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct

WORK_PACKAGE = 'VISUAL-V0-CLIP-MATERIALIZER-MECHANISM-001'
REAL_MODE = 'real_visual_v0_state_only'
TINY_MODE = 'synthetic_tiny_clip_fixture'
MODEL_SOURCE_SHA256 = 'f8a30473570a67039c47f4a70978d2ba93106f02e135e8f38935d942d8cd0952'
TORCH_VERSION = '2.10.0+cpu'
TRANSFORMERS_VERSION = '4.57.6'
INSTALLED_SOURCES = dict(
    torch_serialization_sha256='4ad11bac3add4bfd7bb0fcbde3370999a708e40a78f41c2a1a3c79927148bdda',
    torch_module_source_sha256='c13449c9e0b3644d4be53f2050e3e71d4f2bf2f4b1cd71672e6e8377493bb9a2',
    transformers_CLIP_config_source_sha256='1cd2cc0728697ba2a70c1aceccc51cc85518c0a30865729d31586b9151b9dafb',
    transformers_CLIP_modeling_source_sha256='3e779a99827618d6e6d57583ec4f5c0d765321dfa5054a4ffca6a56bb004d499')
SOURCE_NAMES = (
    'analysis/interpretability/visual_v0_mmap_parent.py',
    'analysis/interpretability/visual_v0_mmap_contract.py',
    'analysis/interpretability/visual_v0_checkpoint_contract.py',
    'analysis/interpretability/visual_v0_parent_contract.py',
    'analysis/interpretability/visual_v0_parent_files.py',
    'src/avemotion/models.py', 'src/avemotion/__init__.py',
    'analysis/interpretability/__init__.py',
)
REAL_ARCHITECTURE = dict(model_type='clip_vision_model', hidden_size=768,
    intermediate_size=3072, num_hidden_layers=12, num_attention_heads=12,
    num_channels=3, image_size=224, patch_size=16, hidden_act='quick_gelu',
    layer_norm_eps=1e-5, attention_dropout=0., initializer_range=.02,
    initializer_factor=1., projection_dim=512)
TINY_ARCHITECTURE = dict(REAL_ARCHITECTURE, hidden_size=8, intermediate_size=16,
    num_hidden_layers=1, num_attention_heads=2, projection_dim=8)
POSITION_NAME = 'backbone.vision_model.embeddings.position_ids'
POSITION_SHA256 = hashlib.sha256(b''.join(struct.pack('<q', value) for value in range(197))).hexdigest()
REPORT_FIELDS = {'schema_version', 'work_package', 'mode', 'architecture', 'checkpoint',
    'model_source_sha256', 'materialization', 'persistent_state', 'nonpersistent_buffers',
    'RNG', 'source_sha256', 'scope', 'model_forwards', 'input_backwards', 'elapsed_seconds', 'max_seconds'}


def _require(value, message):
    if not value:
        raise ValueError(message)


def canonical_mmap_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(',', ':')).encode('utf-8')


def _hex(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def validate_clip_vision_architecture(value, *, mode):
    """Require every semantic field explicitly; no CLIP patch32 default fill."""
    _require(mode in (REAL_MODE, TINY_MODE) and type(value) is dict, 'Explicit real or tiny architecture mode required')
    canonical_mmap_json(value)
    if value.get('model_type') == 'clip':
        _require(type(value.get('vision_config')) is dict, 'Full CLIP JSON needs explicit vision_config')
        vision = value['vision_config']
        form = 'full_CLIP_config_vision_subconfig'
    else:
        vision = value
        form = 'standalone_vision_config'
    expected = REAL_ARCHITECTURE if mode == REAL_MODE else TINY_ARCHITECTURE
    _require(all(key in vision and type(vision[key]) is type(wanted) and vision[key] == wanted
        for key, wanted in expected.items()), 'Every reviewed CLIP architecture field must be explicit and mode-exact')
    return dict(configuration=dict(expected), json_form=form, analysis_attention_backend='eager')


def expected_state_shapes(architecture, *, mode):
    architecture = validate_clip_vision_architecture(architecture, mode=mode)['configuration']
    hidden, intermediate = architecture['hidden_size'], architecture['intermediate_size']
    patches = (architecture['image_size'] // architecture['patch_size']) ** 2 + 1
    prefix = 'backbone.vision_model.'
    shapes = {
        prefix + 'embeddings.class_embedding': [hidden],
        prefix + 'embeddings.patch_embedding.weight': [hidden, 3, 16, 16],
        prefix + 'embeddings.position_embedding.weight': [patches, hidden],
        prefix + 'pre_layrnorm.weight': [hidden], prefix + 'pre_layrnorm.bias': [hidden],
    }
    for index in range(architecture['num_hidden_layers']):
        layer = prefix + f'encoder.layers.{index}.'
        for name in ('k_proj', 'v_proj', 'q_proj', 'out_proj'):
            shapes[layer + 'self_attn.' + name + '.weight'] = [hidden, hidden]
            shapes[layer + 'self_attn.' + name + '.bias'] = [hidden]
        for name in ('layer_norm1', 'layer_norm2'):
            shapes[layer + name + '.weight'] = [hidden]
            shapes[layer + name + '.bias'] = [hidden]
        shapes[layer + 'mlp.fc1.weight'] = [intermediate, hidden]
        shapes[layer + 'mlp.fc1.bias'] = [intermediate]
        shapes[layer + 'mlp.fc2.weight'] = [hidden, intermediate]
        shapes[layer + 'mlp.fc2.bias'] = [hidden]
    shapes[prefix + 'post_layernorm.weight'] = [hidden]
    shapes[prefix + 'post_layernorm.bias'] = [hidden]
    shapes['classifier.0.weight'] = [hidden]
    shapes['classifier.0.bias'] = [hidden]
    shapes['classifier.2.weight'] = [4, hidden]
    shapes['classifier.2.bias'] = [4]
    return dict(sorted(shapes.items()))


def state_shape_summary(architecture, *, mode):
    shapes = expected_state_shapes(architecture, mode=mode)
    numel = sum(math.prod(shape) for shape in shapes.values())
    return dict(state_tensor_count=len(shapes), total_numel=numel, total_bytes=numel * 4)


def private_mmap_declaration():
    return dict(platform='nt', torch_version=TORCH_VERSION, transformers_version=TRANSFORMERS_VERSION,
        **INSTALLED_SOURCES, mmap_mode='reviewed_Windows_shared_false_private_copy_on_write',
        map_location='cpu', weights_only=True, mmap=True)


def validate_private_mmap_declaration(value):
    _require(type(value) is dict and canonical_mmap_json(value) == canonical_mmap_json(private_mmap_declaration()),
        'Exact reviewed Windows CPU private mmap implementation declaration required')
    return private_mmap_declaration()


def materializer_scope(mode):
    _require(mode in (REAL_MODE, TINY_MODE), 'Explicit materializer mode required')
    return dict(mechanism_only=True, synthetic_fixture_only=mode == TINY_MODE,
        real_architecture_profile_exercised=mode == REAL_MODE,
        trained_parent_bound=False, actual_parent_classes_authenticated=False,
        checkpoint_training_history_authenticated=False, optimizer_RNG_resume_state_loaded=False,
        pretrained_weights_loaded=False, network_or_HF_cache_actions=False,
        source_ROI_identity_verified=False, physical_or_global_AV_verified=False,
        real_visual_numeric_admission=False, resource_admission=False, execution_authorized=False,
        historical_BF16_probabilities_reproduced=False, execution_independently_authenticated=False)


def validate_materializer_report(value):
    """Check report arithmetic/declarations without reading weights or tensors."""
    _require(type(value) is dict and set(value) == REPORT_FIELDS, 'Exact mechanism report fields required')
    _require(type(value['schema_version']) is int and value['schema_version'] == 1 and value['work_package'] == WORK_PACKAGE,
        'Mechanism report schema1 work package required')
    mode = value['mode']
    architecture = value['architecture']
    _require(type(architecture) is dict and set(architecture) == {'configuration', 'sha256', 'bytes', 'json_form', 'analysis_attention_backend'},
        'Exact architecture file/config binding required')
    checked = validate_clip_vision_architecture(architecture['configuration'], mode=mode)
    _require(_hex(architecture['sha256']) and type(architecture['bytes']) is int and 0 < architecture['bytes'] <= 65536
        and architecture['json_form'] in ('standalone_vision_config', 'full_CLIP_config_vision_subconfig')
        and architecture['analysis_attention_backend'] == checked['analysis_attention_backend'], 'Pinned explicit architecture and eager analysis backend required')
    checkpoint = value['checkpoint']
    _require(type(checkpoint) is dict and set(checkpoint) == {'sha256', 'bytes', 'private_mmap',
        'payload_top_level_keys', 'payload_metadata_sha256', 'selection_weights_not_resume', 'external_real_payload_metadata_contract_checked'},
        'Exact checkpoint/mmap/metadata declaration required')
    _require(_hex(checkpoint['sha256']) and type(checkpoint['bytes']) is int and 0 < checkpoint['bytes'] <= 4 * 1024**3
        and _hex(checkpoint['payload_metadata_sha256']) and checkpoint['selection_weights_not_resume'] is True
        and checkpoint['payload_top_level_keys'] == ['epoch', 'metadata', 'state_dict', 'val_metrics']
        and checkpoint['external_real_payload_metadata_contract_checked'] is (mode == REAL_MODE), 'Checkpoint mode, selection-weight semantics or metadata binding differs')
    validate_private_mmap_declaration(checkpoint['private_mmap'])
    _require(value['model_source_sha256'] == MODEL_SOURCE_SHA256, 'Original reviewed VisualBranch source pin required')
    shapes = expected_state_shapes(architecture['configuration'], mode=mode)
    rows = value['persistent_state']
    _require(type(rows) is list and len(rows) == len(shapes), 'Complete persistent tensor declarations required')
    for (name, shape), row in zip(shapes.items(), rows):
        expected = dict(name=name, dtype='torch.float32', device='cpu', shape=shape,
            numel=math.prod(shape), bytes=math.prod(shape) * 4, mapped_storage_retained=True, finite=True)
        _require(type(row) is dict and canonical_mmap_json(row) == canonical_mmap_json(expected), 'State name/shape/dtype/byte count/storage declaration differs')
    expected_buffers = [dict(name=POSITION_NAME, dtype='torch.int64', device='cpu', shape=[1, 197], numel=197,
        bytes=1576, sha256=POSITION_SHA256, rebuilt_explicitly=True, persistent=False, contents='arange_0_to_196')]
    _require(canonical_mmap_json(value['nonpersistent_buffers']) == canonical_mmap_json(expected_buffers), 'Only explicit CPU int64 nonpersistent position_ids197 reconstruction is supported')
    materialization = dict(construction='CLIPVisionModel_on_meta_injected_into_original_VisualBranch',
        strict_assign=True, **state_shape_summary(architecture['configuration'], mode=mode),
        all_CPU_FP32_finite=True, all_parameters_requires_grad_false=True, all_modules_eval=True,
        all_parameter_grads_None=True, no_meta_tensors_remaining=True, all_mapped_storages_retained=True,
        fixture_CPU_branch_constructions=1 if mode == TINY_MODE else 0,
        materialized_meta_branch_constructions=1, total_CLIP_backbone_constructions=2 if mode == TINY_MODE else 1,
        torch_load_calls=1)
    _require(type(value['materialization']) is dict and canonical_mmap_json(value['materialization']) == canonical_mmap_json(materialization),
        'Complete strict-assign/frozen/eval/count declarations required')
    rng = value['RNG']
    _require(type(rng) is dict and set(rng) == {'torch_CPU_before_sha256', 'torch_CPU_after_sha256',
        'python_before_sha256', 'python_after_sha256', 'numpy_before_sha256', 'numpy_after_sha256', 'unchanged', 'boundary'}, 'Exact RNG declaration required')
    for family in ('torch_CPU', 'python', 'numpy'):
        _require(_hex(rng[family + '_before_sha256']) and rng[family + '_before_sha256'] == rng[family + '_after_sha256'], 'Every constructor/loading RNG family must be declared unchanged')
    _require(rng['unchanged'] is True and rng['boundary'] == 'after_lazy_dependency_imports_before_construction_through_materialization', 'Explicit RNG guard boundary required')
    _require(type(value['source_sha256']) is dict and set(value['source_sha256']) == set(SOURCE_NAMES)
        and all(_hex(pin) for pin in value['source_sha256'].values()), 'Complete reviewed project source pins required')
    _require(canonical_mmap_json(value['scope']) == canonical_mmap_json(materializer_scope(mode)), 'Mechanism declarations cannot grant scientific or execution authority')
    _require(type(value['model_forwards']) is int and value['model_forwards'] == 0
        and type(value['input_backwards']) is int and value['input_backwards'] == 0,
        'Materialization mechanism permits zero forwards/backwards')
    _require(_finite(value['max_seconds']) and 0 < value['max_seconds'] <= 120
        and _finite(value['elapsed_seconds']) and 0 <= value['elapsed_seconds'] <= value['max_seconds'], 'Finite cooperative mechanism deadline required')
    return json.loads(canonical_mmap_json(value))
