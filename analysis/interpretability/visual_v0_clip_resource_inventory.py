"""Source-derived logical tensor sizes for a conditional FP32/eager CLIP B16 V0.

No file, tensor, checkpoint or model is read by this API.  Geometry is not a
process-memory upper bound, a measured peak or permission to execute a model.
"""
from __future__ import annotations

import json
import math

from .visual_v0_mmap_contract import REAL_ARCHITECTURE, REAL_MODE, expected_state_shapes

WORK_PACKAGE = 'VISUAL-V0-CLIP-LOGICAL-RESOURCE-INVENTORY-001'
_SOURCE_PINS = (
    ('src/avemotion/models.py', 17852, 'f8a30473570a67039c47f4a70978d2ba93106f02e135e8f38935d942d8cd0952'),
    ('.venv/Lib/site-packages/transformers/models/clip/modeling_clip.py', 50315, '3e779a99827618d6e6d57583ec4f5c0d765321dfa5054a4ffca6a56bb004d499'),
    ('.venv/Lib/site-packages/transformers/models/clip/configuration_clip.py', 18888, '1cd2cc0728697ba2a70c1aceccc51cc85518c0a30865729d31586b9151b9dafb'),
    ('.venv/Lib/site-packages/transformers/configuration_utils.py', 65603, '08a3889c1b8a73d340a37c93f72346ee0e385e339b7a72a03b5c026d4943baf7'),
    ('.venv/Lib/site-packages/transformers/activations.py', 13109, '3dd5a81b1e5e0c5371256f00efec19df52255420318737db1e03430a98cf4264'),
    ('analysis/interpretability/visual_v0_mmap_contract.py', 12999, 'aa82b8760fe78d7a404876390b77cd2402b934d2f370591a7acb1dc41018cb1b'),
    ('analysis/interpretability/visual_v0_mmap_parent.py', 29775, 'd24fb1576170abf2558dcbdc0935fb5f2a07f325029be36253717fc9da393bf3'),
    ('analysis/interpretability/visual_v0_reference_capture.py', 14001, '19c0025aa9445c3b7c628fdf4c65d03bf59aa56197c4e2e05f854992bedfc39b'),
    ('analysis/interpretability/visual_v0_token_layout.py', 8656, 'dd1fc40328e5030a9fa38814e096133f246536cc9aa4d39c462e0b62268fa04e'),
)
_WIDTHS = {'float32': 4, 'int64': 8, 'bool': 1}


def canonical_resource_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(',', ':')).encode('utf-8')


def _require(value, message):
    if not value:
        raise ValueError(message)


def _tensor(name, shape, *, dtype='float32', count=1, phase, source,
            storage='independent storage and simultaneous liveness not measured'):
    numel = math.prod(shape)
    size = numel * _WIDTHS[dtype]
    return dict(name=name, dtype=dtype, shape=list(shape),
        tensors_per_occurrence=count, numel_per_tensor=numel,
        bytes_per_tensor=size, logical_bytes_per_occurrence=size * count,
        phase=phase, source=source, storage_relation=storage)


def _scope():
    return dict(real_profile_exercised=False, actual_model_executed=False,
        actual_parent_authenticated=False, actual_RGB_authenticated=False,
        physical_media_alignment_verified=False, ROI_verified=False,
        fixed_class_attribution_verified=False, numeric_error_bound_verified=False,
        actual_storage_aliases_verified=False, process_memory_measured=False,
        total_memory_upper_bound_verified=False, resource_admission_granted=False,
        authorizes_model_execution=False, authorizes_paid_resources=False,
        tiny_peak_transferred=False, model_forwards=0, input_backwards=0,
        Torch_imports=0, checkpoint_reads=0)


def build_visual_v0_clip_resource_inventory(*, frame_count, valid_frame_count,
        retain_hidden_states=False, retain_attentions=False):
    """Return conditional geometry for B=1, T frames, V mask-true frames.

    Both retention switches describe optional HF output collections while a
    backbone result is retained. They do not run or reconfigure VisualBranch,
    request all-layer capture, or characterize its current three-hook adapter.
    """
    _require(type(frame_count) is int and 1 <= frame_count <= 16,
        'frame_count must be an exact integer from1 to16')
    _require(type(valid_frame_count) is int and 1 <= valid_frame_count <= frame_count,
        'valid_frame_count must be an exact integer from1 through frame_count')
    _require(type(retain_hidden_states) is bool and type(retain_attentions) is bool,
        'Retention switches must be exact booleans')
    t, v = frame_count, valid_frame_count
    state = [_tensor(name, shape, phase='persistent FP32 model state',
        source='visual_v0_mmap_contract.expected_state_shapes; original VisualBranch/CLIP',
        storage='checkpoint mapping and assigned model handles can share this storage; do not count twice')
        for name, shape in expected_state_shapes(dict(REAL_ARCHITECTURE), mode=REAL_MODE).items()]
    rows = []
    def add(name, shape, **kwargs):
        rows.append(_tensor(name, shape, **kwargs))
    add('input/frames', [1, t, 3, 224, 224], phase='supplied normalized FP32 input', source='VisualBranch.encode_frames:282-286')
    add('input/frame_mask', [1, t], dtype='bool', phase='supplied sidebuffer', source='VisualBranch.encode_frames:282-286')
    add('input/frame_times_s', [1, t], phase='supplied sidebuffer; V0 has no temporal-time operation', source='VisualBranch.forward:297-314')
    add('input/labels', [1], dtype='int64', phase='capture sidebuffer; not consumed by VisualBranch.forward', source='visual_v0_reference_capture:49-57')
    add('valid_frame_gather', [v, 3, 224, 224], phase='advanced boolean index result before CLIP', source='VisualBranch.encode_frames:286', storage='frames[mask] result; input alias not assumed')
    add('valid_frame_finite_predicate', [v, 3, 224, 224], dtype='bool', phase='finite check logical result; reduction/workspace unspecified', source='VisualBranch.encode_frames:287')
    add('patch_convolution', [v, 768, 14, 14], phase='embedding', source='CLIPVisionEmbeddings:201-203')
    add('patch_flatten_transpose_view', [v, 196, 768], phase='embedding', source='CLIPVisionEmbeddings:203', storage='flatten+transpose can view patch_convolution; layout-dependent copy is not independently bounded')
    add('class_embedding_expand_view', [v, 1, 768], phase='embedding', source='CLIPVisionEmbeddings:205', storage='expanded view of persistent class_embedding[768]; logical shape is not V allocated copies')
    add('position_embedding_lookup', [1, 197, 768], phase='embedding', source='CLIPVisionEmbeddings:210', storage='one lookup broadcasts across V; no V-fold lookup allocation assumed')
    for name, source in [('embedding_cat', 'CLIPVisionEmbeddings:206'),
                         ('embedding_position_add', 'CLIPVisionEmbeddings:210'),
                         ('pre_layernorm', 'CLIPVisionTransformer:742-743')]:
        add(name, [v, 197, 768], phase='embedding stages; not a simultaneous-storage sum', source=source)
    per_layer = 'one occurrence per each of12 sequential encoder layers; not12 simultaneous copies'
    add('layernorm_outputs', [v, 197, 768], count=2, phase=per_layer, source='CLIPEncoderLayer:396,406')
    add('QKV_projections', [v, 197, 768], count=3, phase=per_layer, source='CLIPAttention:312-314')
    add('QKV_head_views', [v, 12, 197, 64], count=3, phase=per_layer, source='CLIPAttention:316-318', storage='view+transpose of corresponding QKV projections; no separate payload added')
    for name, source in [('eager_unscaled_QK_scores', 'eager_attention_forward:265 matmul'),
                         ('eager_scaled_scores', 'eager_attention_forward:265 scale'),
                         ('eager_softmax_weights', 'eager_attention_forward:268')]:
        add(name, [v, 12, 197, 197], phase=per_layer + '; computed even when output_attentions=False', source=source)
    add('eager_attention_context', [v, 12, 197, 64], phase=per_layer, source='eager_attention_forward:271')
    add('attention_context_contiguous', [v, 197, 12, 64], phase=per_layer, source='eager_attention_forward:272', storage='transpose then contiguous; actual copies and allocator liveness not measured')
    add('attention_context_flatten_view', [v, 197, 768], phase=per_layer, source='CLIPAttention:345', storage='reshape of contiguous context can share storage; actual layout/copies not verified')
    add('attention_output_projection', [v, 197, 768], phase=per_layer, source='CLIPAttention:346')
    add('residual_add_outputs', [v, 197, 768], count=2, phase=per_layer, source='CLIPEncoderLayer:403,408')
    add('MLP_fc1', [v, 197, 3072], phase=per_layer, source='CLIPMLP:362')
    add('MLP_QuickGELU_output', [v, 197, 3072], phase=per_layer + '; scalar/sigmoid/multiply temporaries unspecified', source='CLIPMLP:363; QuickGELUActivation:113-119')
    add('MLP_fc2', [v, 197, 768], phase=per_layer, source='CLIPMLP:364')
    add('last_hidden_state', [v, 197, 768], phase='backbone output', source='CLIPEncoder:561-566', storage='same final layer output; also final hidden_states entry when requested; do not add another copy')
    add('CLS_slice_view', [v, 768], phase='backbone pooling', source='CLIPVisionTransformer:751-753', storage='view of last_hidden_state[:,0,:]; no separate payload added')
    add('post_layernorm_pool', [v, 768], phase='backbone pooling', source='CLIPVisionTransformer:753')
    add('scattered_sequence', [1, t, 768], phase='V0 scatter including zero invalid positions', source='VisualBranch.encode_frames:293-295')
    add('masked_mean_values', [1, t, 768], phase='V0 pooling', source='masked_mean:36', storage='float() can alias FP32 sequence; masked_fill output is separate logical tensor')
    add('masked_mean_sum', [1, 768], phase='V0 pooling', source='masked_mean:37')
    add('masked_mean_denominator', [1, 1], dtype='int64', phase='V0 pooling', source='masked_mean:37')
    add('masked_mean_output', [1, 768], phase='V0 pooling', source='masked_mean:37')
    add('classifier_layernorm', [1, 768], phase='linear4 head', source='VisualBranch.classifier; VisualBranch.forward:314')
    add('classifier_logits', [1, 4], phase='linear4 head', source='VisualBranch.forward:314')
    token_bytes = v * 197 * 768 * 4
    attention_bytes = v * 12 * 197 * 197 * 4
    # These are saved-raw element payloads, not Torch allocations or serialization overhead.
    raw_shapes = [
        ('input/frames', [1, t, 3, 224, 224], 'float32'),
        ('input/frame_mask', [1, t], 'bool'), ('input/frame_times_s', [1, t], 'float32'),
        ('input/labels', [1], 'int64'),
        ('module/backbone.vision_model.encoder.layers.0', [v, 197, 768], 'float32'),
        ('module/backbone.vision_model.post_layernorm', [v, 768], 'float32'),
        ('module/classifier', [1, 4], 'float32'), ('output/logits', [1, 4], 'float32'),
        ('output/probabilities', [1, 4], 'float32'), ('output/sequence', [1, t, 768], 'float32'),
        ('output/mask', [1, t], 'bool')]
    raw = [_tensor(name, shape, dtype=dtype, phase='current three-hook capture saved raw payload',
        source='visual_v0_reference_capture:22-24,132-147; visual_v0_token_layout:15-17',
        storage='saved raw records are counted separately even when source tensors alias; runtime copies/lifetimes unknown')
        for name, shape, dtype in raw_shapes]
    return dict(schema_version=1, work_package=WORK_PACKAGE,
        inputs=dict(frame_count=t, valid_frame_count=v,
            retain_hidden_states=retain_hidden_states, retain_attentions=retain_attentions),
        profile=dict(batch_size=1, image_size=224, patch_size=16, patch_grid=[14, 14],
            token_count=197, hidden_size=768, intermediate_size=3072, layer_count=12,
            attention_heads=12, head_dim=64, classes=['ang', 'hap', 'neu', 'sad'],
            dtype='float32', attention_backend='eager', training=False,
            gradients_enabled=False, autocast_enabled=False, raw_frames_path=True,
            feature_cache_path=False, assumptions_only=True,
            original_branch_requests_HF_hidden_or_attention_flags=False),
        source_pins=[dict(path=path, bytes=size, sha256=sha) for path, size, sha in _SOURCE_PINS],
        source_bytes_checked_by_builder=False,
        persistent_state=dict(tensors=state, tensor_count=len(state),
            total_numel=sum(r['numel_per_tensor'] for r in state),
            logical_payload_bytes=sum(r['bytes_per_tensor'] for r in state),
            storage_note='logical FP32 state once; mapped payload handles and assigned module can share storage; actual mapping/residency not verified'),
        nonpersistent_buffers=[_tensor('backbone.vision_model.embeddings.position_ids', [1, 197],
            dtype='int64', phase='explicitly rebuilt nonpersistent buffer; excluded from203state',
            source='CLIPVisionEmbeddings:152; visual_v0_mmap_parent._assign')],
        logical_tensors=rows,
        optional_HF_collections=dict(
            hidden_states=dict(requested=retain_hidden_states, tensor_count=13,
                shape_per_tensor=[v, 197, 768], bytes_per_tensor=token_bytes,
                collection_logical_payload_bytes=13 * token_bytes,
                requested_collection_logical_payload_bytes=13 * token_bytes if retain_hidden_states else 0,
                last_hidden_state_is_final_entry_alias=True,
                scope='conditional13tuple while backbone result is retained; not current three-hook capture'),
            attentions=dict(requested=retain_attentions, tensor_count=12,
                shape_per_tensor=[v, 12, 197, 197], bytes_per_tensor=attention_bytes,
                collection_logical_payload_bytes=12 * attention_bytes,
                requested_collection_logical_payload_bytes=12 * attention_bytes if retain_attentions else 0,
                eager_per_layer_weights_computed_when_not_requested=True,
                scope='conditional12tuple while backbone result is retained; not current three-hook capture')),
        current_reference_capture=dict(records=raw, record_count=11,
            saved_raw_element_payload_bytes=sum(r['bytes_per_tensor'] for r in raw),
            captures_all13_hidden_states=False, captures_all12_attentions=False,
            runtime_raw_copy_and_state_hash_working_memory_bytes=None,
            scope='geometry only; not execution, saved-trace evidence or process-memory bound'),
        logical_payload_lower_bounds=dict(
            largest_listed_single_tensor_bytes=max(r['bytes_per_tensor'] for r in state + rows),
            interpretation='lower bound on the largest listed logical tensor payload under assumptions; not a physical RAM or process-commit lower bound',
            inventory_sum_is_peak=False, inventory_sum_is_total_upper_bound=False),
        unknown_bytes=dict(simultaneously_live_unique_storage=None,
            process_peak_commit=None, process_peak_working_set=None,
            total_process_memory_upper_bound=None, opaque_backend_workspaces=None,
            allocator_reserved_or_fragmented=None, runtime_and_import_baseline=None,
            mmap_residency_private_COW_and_page_cache=None,
            operator_temporary_storage=None, hook_and_serialization_transients=None,
            checkpoint_container_size=None, autograd_or_attribution_working_set=None),
        limits=[
            'All rows are logical element payloads; stage occurrences, aliases and saved records must not be summed as a process peak.',
            'T counts supplied positions; V counts mask-true positions actually gathered for CLIP; mask-false input positions still occupy input storage.',
            'Eager attention, eval, frozen state, FP32 and no gradients are conditional assumptions, not checked runtime properties.',
            'HF13hidden/12attention retention is optional and distinct from the current first-layer/post-layernorm/classifier capture.',
            'Kernel workspaces, allocator behavior, page residency, library/import overhead, hooks, state hashing and serialization liveness remain unknown.',
            'No tiny-fixture peak or operation count is transferred to the real B16 profile.',
            'This inventory cannot admit a Job limit, authenticate a trained parent, or authorize a forward/backward.'],
        scope=_scope())


def _strict_json_value(value, depth=0, active=None):
    _require(depth <= 20, 'Bounded primitive report required')
    if type(value) in (str, int, bool, type(None)):
        return
    _require(type(value) in (dict, list), 'Only primitive report dictionaries/lists permitted')
    active = set() if active is None else active
    _require(id(value) not in active, 'Report cycles refused')
    active.add(id(value))
    if type(value) is dict:
        _require(all(type(k) is str for k in value), 'String report keys required')
        children = value.values()
    else:
        children = value
    for child in children:
        _strict_json_value(child, depth + 1, active)
    active.remove(id(value))


def validate_visual_v0_clip_resource_inventory(value):
    """Rebuild every conditional size/flag; never verify files or grant authority."""
    _require(type(value) is dict and type(value.get('inputs')) is dict,
        'Resource inventory dictionary with inputs required')
    _strict_json_value(value)
    encoded = canonical_resource_json(value)
    _require(len(encoded) <= 512 * 1024, 'Resource report exceeds metadata bound')
    fields = {'frame_count', 'valid_frame_count', 'retain_hidden_states', 'retain_attentions'}
    _require(set(value['inputs']) == fields, 'Exact resource input fields required')
    expected = build_visual_v0_clip_resource_inventory(**value['inputs'])
    _require(encoded == canonical_resource_json(expected), 'Resource inventory is not the exact source-derived declaration')
    return expected


def build_visual_v0_clip_resource_suite():
    """New source-only T1/T3/T16 all-valid declarations; not a capacity test."""
    return [build_visual_v0_clip_resource_inventory(frame_count=t, valid_frame_count=t)
        for t in (1, 3, 16)]
