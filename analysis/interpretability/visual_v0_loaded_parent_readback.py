"""Independent stdlib saved-case joins; never deserialize a loaded-parent weight.

Saved producer guard/object statements are declarations. Their consistency with
new trace bytes cannot authenticate model identity, execution or training history.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import struct
import time

from .visual_v0_clip_resource_inventory import validate_visual_v0_clip_resource_inventory
from .visual_v0_control_comparison_readback import (
    EXPECTED_MEMBERS as CONTROL_MEMBERS, verify_visual_v0_control_comparison,
)
from .visual_v0_control_comparison_contract import SOURCE_NAMES as CONTROL_SOURCE_NAMES
from .visual_v0_control_plan import canonical_plan_sha256
from .visual_v0_loaded_parent_contract import TRACE_GUARD_FIELDS, validate_loaded_parent_receipt
from .visual_v0_mmap_contract import REAL_MODE, validate_materializer_report
from .visual_v0_pipeline_contract import (
    canonical_pipeline_json, pipeline_plan_sha256, validate_visual_v0_pipeline_plan,
)
from .visual_v0_parent_contract import ROLE_ROOTS
from .visual_v0_pipeline_preflight import SOURCE_NAMES as PREFLIGHT_SOURCE_NAMES
from .visual_v0_trace_contract import CLASSES, validate_descriptor
from .visual_v0_trace_readback import EXPECTED_MEMBERS as TRACE_MEMBERS, verify_visual_v0_trace


WORK_PACKAGE = 'VISUAL-V0-LOADED-PARENT-SAVED-READBACK-001'
MAX_MANIFEST_BYTES = 256 * 1024
MAX_METADATA_BYTES = 512 * 1024
MAX_CHECKPOINT_BYTES = 4 * 1024**3
MAX_CASE_BYTES = 258 * 1024**2
PREFLIGHT_MEMBERS = {'plan_snapshot.json', 'parent_file_evidence.json', 'RGB_readback.json',
    'resource_inventory.json', 'preflight_report.json'}
TOP_MEMBERS = {'pipeline_plan.json', 'materializer_report.json', 'pipeline_receipt.json'}


def _require(value, message):
    if not value:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _hex(value):
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def canonical_loaded_readback_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(',', ':')).encode('utf-8')


def _same(left, right, message):
    _require(canonical_loaded_readback_json(left) == canonical_loaded_readback_json(right), message)


def _json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, 'Duplicate saved JSON key refused')
            result[key] = value
        return result
    def invalid(_value):
        raise ValueError('Nonfinite saved JSON refused')
    try:
        value = json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)
        _require(raw == canonical_loaded_readback_json(value) + b'\n',
            'Canonical JSON with exactly one trailing LF required')
        return value
    except (UnicodeError, json.JSONDecodeError, OverflowError, RecursionError) as error:
        raise ValueError('Bounded finite UTF-8 saved JSON required') from error


def _linked(path):
    return path.is_symlink() or bool(getattr(path, 'is_junction', lambda: False)())


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _unlinked(path, *, directory=False):
    _require((path.is_dir() if directory else path.is_file()) and not _linked(path)
        and not any(_linked(parent) for parent in path.parents),
        'Regular unlinked path and ancestor chain required')


def _small(path, maximum, deadline):
    deadline()
    _unlinked(path)
    before = _identity(path.stat())
    _require(0 < before[2] <= maximum, 'Saved metadata size exceeds bound')
    with path.open('rb') as stream:
        opened = _identity(os.fstat(stream.fileno()))
        # Windows path-stat creation ctime can differ from fstat modification ctime.
        _require(opened[:4] == before[:4], 'Saved file changed before open')
        raw = stream.read(maximum + 1)
        _require(_identity(os.fstat(stream.fileno())) == opened, 'Saved stream changed during read')
    _unlinked(path)
    _require(_identity(path.stat()) == before and len(raw) == before[2], 'Saved metadata changed during read')
    deadline()
    return raw, before


def _checkpoint(path, *, sha256, size, deadline):
    _require(_hex(sha256) and type(size) is int and 0 < size <= MAX_CHECKPOINT_BYTES,
        'Explicit bounded checkpoint file SHA and exact bytes required')
    path = Path(path).absolute()
    deadline()
    _unlinked(path)
    before = _identity(path.stat())
    _require(before[2] == size, 'Checkpoint external byte count differs')
    digest = hashlib.sha256()
    observed = 0
    with path.open('rb') as stream:
        opened = _identity(os.fstat(stream.fileno()))
        _require(opened[:4] == before[:4], 'Checkpoint changed before open')
        while True:
            deadline()
            block = stream.read(1024 * 1024)
            if not block:
                break
            observed += len(block)
            _require(observed <= size, 'Checkpoint exceeded external byte count')
            digest.update(block)
        _require(_identity(os.fstat(stream.fileno())) == opened, 'Checkpoint stream changed while hashing')
    _unlinked(path)
    _require(_identity(path.stat()) == before and observed == size and digest.hexdigest() == sha256,
        'Checkpoint external SHA/size or file identity differs')
    deadline()
    return dict(observed_file_sha256=digest.hexdigest(), observed_file_bytes=observed,
        identity_before=list(before), identity_after=list(before),
        checkpoint_deserialized=False, tensor_payload_inspected=False), before


def _manifest(raw):
    value = _json(raw)
    _require(type(value) is dict and set(value) == {'schema_version', 'files'}
        and type(value['schema_version']) is int and value['schema_version'] == 1
        and type(value['files']) is dict and 0 < len(value['files']) <= 128,
        'Bounded schema1 closed-file manifest dictionary required')
    total = 0
    for key, row in value['files'].items():
        _require(type(key) is str and key and '\\' not in key and ':' not in key
            and not key.startswith('/') and all(part not in ('', '.', '..') for part in key.split('/')),
            'Safe relative saved member name required')
        _require(type(row) is dict and set(row) == {'bytes', 'sha256'}
            and type(row['bytes']) is int and 0 < row['bytes'] <= MAX_CASE_BYTES and _hex(row['sha256']),
            'Exact bounded member bytes and SHA required')
        total += row['bytes']
    _require(total <= MAX_CASE_BYTES, 'Saved case exceeds total byte bound')
    _require(len({key.casefold() for key in value['files']}) == len(value['files']), 'Case-alias saved members refused')
    return value['files']


def _inventory(root, expected):
    _unlinked(root, directory=True)
    expected_directories = {''}
    for relative in expected:
        parts = relative.split('/')[:-1]
        for length in range(1, len(parts) + 1):
            expected_directories.add('/'.join(parts[:length]))
    stats = {}
    for relative in sorted(expected_directories):
        path = root / relative
        _unlinked(path, directory=True)
        actual = {child.name for child in path.iterdir()}
        prefix = relative + '/' if relative else ''
        wanted = {name[len(prefix):].split('/')[0] for name in expected
            if name.startswith(prefix)}
        _require(actual == wanted, 'Saved case directory inventory is not closed')
    for relative in sorted(expected):
        path = root / relative
        _unlinked(path)
        stats[relative] = _identity(path.stat())
    return stats


def _join_preflight(plan, plan_raw, metadata, materializer, checkpoint_sha, checkpoint_bytes):
    """Check saved preflight declarations; do not repeat its original file readers."""
    _require(metadata['plan_snapshot.json'] == plan_raw, 'Preflight plan snapshot differs from outer plan bytes')
    report = metadata['preflight_report.json']
    parent = metadata['parent_file_evidence.json']
    rgb = metadata['RGB_readback.json']
    inventory = validate_visual_v0_clip_resource_inventory(metadata['resource_inventory.json'])
    _require(type(report) is dict and report.get('work_package') == 'VISUAL-V0-COMPOSED-FILE-PREFLIGHT-001'
        and report.get('status') == 'pinned_original_parent_RGB_and_fixed_control_files_consistent_not_materialized_or_admitted',
        'Saved successful original file-preflight report required')
    _require(report.get('plan_file_sha256') == _sha(plan_raw)
        and report.get('plan_semantic_sha256') == pipeline_plan_sha256(plan)
        and report.get('evidence_origin') == plan['evidence_origin'],
        'Preflight raw plan-file SHA and semantic SHA differ')
    for key in ('mode', 'sample', 'target', 'named_layers', 'analysis'):
        _same(report.get(key), plan[key], 'Preflight frozen plan declaration differs: ' + key)
    _same(report.get('declared_future_resource'), plan['resource'], 'Preflight resource declaration differs')
    _require(type(report.get('declared_future_forwards')) is int
        and report['declared_future_forwards'] == plan['resource']['maximum_model_forwards'],
        'Preflight forward declaration differs')
    for key in ('actual_checkpoint_payload_loads', 'actual_model_constructions', 'actual_model_forwards', 'actual_input_backwards'):
        _require(type(report.get(key)) is int and report[key] == 0, 'Preflight must remain model-free')
    for key in ('normalized_batch_materialized', 'heavy_executor_implemented', 'trained_parent_bound',
                'actual_parent_class_order_authenticated', 'original_RGB_or_ROI_or_physical_AV_authenticated',
                'numeric_quality_admitted', 'real_model_resource_admitted', 'execution_authorized',
                'historical_BF16_probabilities_reproduced'):
        _require(report.get(key) is False, 'Saved preflight cannot promote execution or scientific authority')
    _require(type(parent) is dict and parent.get('work_package') == 'VISUAL-V0-PARENT-FILE-EVIDENCE-001'
        and parent.get('status') == 'twelve_file_bindings_and_internal_evidence_consistent_checkpoint_not_deserialized'
        and parent.get('external_spec_sha256') == plan['bindings']['parent_spec']['sha256']
        and _hex(parent.get('parent_spec_sha256'))
        and report.get('parent_spec_semantic_sha256') == parent['parent_spec_sha256'],
        'Saved parent raw-file/semantic spec bindings differ')
    _same(parent.get('parent'), report.get('parent'), 'Saved parent identity declarations differ')
    _same(parent.get('sample'), {key: plan['sample'][key] for key in ('sample_id', 'partition')}, 'Saved parent sample differs')
    observed = parent.get('observed_file_bindings')
    _require(type(observed) is dict and set(observed) == set(ROLE_ROOTS)
        and all(type(row) is dict and set(row) == {'bytes', 'sha256'}
            and type(row['bytes']) is int and row['bytes'] > 0 and _hex(row['sha256']) for row in observed.values())
        and observed.get('checkpoint') == dict(bytes=checkpoint_bytes, sha256=checkpoint_sha),
        'Saved original checkpoint file binding differs')
    for key in ('trained_parent_bound', 'actual_parent_classes_authenticated', 'real_visual_numeric_admission',
                'resource_admission', 'execution_authorized', 'checkpoint_payload_deserialized',
                'original_media_authenticated', 'source_ROI_identity_verified', 'physical_or_global_AV_verified'):
        _require(parent.get(key) is False, 'Saved parent-file evidence cannot promote authority')
    _require(type(rgb) is dict and rgb.get('work_package') == 'VISUAL-V0-RGB-EXPORT-READBACK-001'
        and rgb.get('status') == 'verified_saved_RGB_and_all_FP32_bits_against_declared_LUT_not_parent_or_kernel_proof'
        and rgb.get('expected_manifest_sha256') == plan['bindings']['rgb_export']['manifest_sha256']
        and _hex(rgb.get('normalized_frames_sha256'))
        and report.get('fixed_input_frames_sha256') == rgb['normalized_frames_sha256'],
        'Saved RGB manifest or original normalized-frame binding differs')
    for key in ('trained_parent_bound', 'actual_parent_classes_authenticated', 'prepared_RGB_authenticity_verified',
                'source_ROI_identity_verified', 'physical_or_global_AV_verified', 'real_visual_numeric_admission',
                'resource_admission', 'execution_authorized', 'independently_authenticated_dataset_execution',
                'general_Torch_kernel_or_formal_rounding_proof', 'historical_BF16_training_probabilities_reproduced'):
        _require(rgb.get(key) is False, 'Saved RGB readback cannot promote scientific or execution authority')
    for key in ('new_dataset_calls', 'new_model_forwards', 'new_input_backwards', 'new_exporter_calls'):
        _require(type(rgb.get(key)) is int and rgb[key] == 0, 'Saved RGB readback must remain model/export-free')
    sample = plan['sample']
    _require(rgb.get('sample_id') == sample['sample_id'] and rgb.get('partition') == sample['partition']
        and type(rgb.get('fixed_label_index')) is int and rgb['fixed_label_index'] == sample['label_index'],
        'Saved RGB sample or fixed label differs')
    _require(type(parent.get('selected_original_label')) is int
        and parent['selected_original_label'] == sample['label_index']
        and parent.get('selected_original_label_name') == CLASSES[sample['label_index']]
        and parent.get('selected_partition_metadata_membership_verified') is True,
        'Saved parent truth-label or selected train/val membership declaration differs')
    _require(rgb.get('prepared_file_sha256') == observed['prepared_npz']['sha256']
        and rgb.get('prepared_file_bytes') == observed['prepared_npz']['bytes'],
        'Saved RGB/prepared source file binding differs')
    t, mask, times = rgb.get('frame_count'), rgb.get('frame_mask'), rgb.get('frame_times_s')
    _require(type(t) is int and 1 <= t <= 16 and type(mask) is list and len(mask) == t
        and all(type(value) is bool for value in mask) and any(mask)
        and type(times) is list and len(times) == t
        and all(type(value) in (int, float) and math.isfinite(value) for value in times),
        'Saved RGB bounded frame geometry required')
    try:
        for value in times:
            _require(struct.unpack('<f', struct.pack('<f', value))[0] == value, 'Saved exact FP32 times required')
    except (OverflowError, struct.error) as error:
        raise ValueError('Saved exact FP32 times required') from error
    _same(inventory['inputs'], dict(frame_count=t, valid_frame_count=sum(mask),
        retain_hidden_states=False, retain_attentions=False), 'Preflight geometry differs from original RGB mask')
    provenance = parent.get('prepared_RGB_header_and_small_provenance')
    _require(type(provenance) is dict and provenance.get('frame_count') == t
        and provenance.get('observed_file_sha256') == observed['prepared_npz']['sha256']
        and provenance.get('observed_file_bytes') == observed['prepared_npz']['bytes'],
        'Saved parent/RGB prepared-frame declaration differs')
    _same(provenance.get('frame_mask'), mask, 'Saved parent/RGB frame mask differs')
    _same(provenance.get('frame_times_s'), times, 'Saved parent/RGB frame times differ')
    preparation = provenance.get('metadata')
    _require(type(preparation) is dict and preparation.get('sample_id') == sample['sample_id']
        and type(preparation.get('crop_duration_s')) in (int, float)
        and math.isfinite(preparation['crop_duration_s']) and 0 < preparation['crop_duration_s'] <= 30,
        'Saved original prepared duration declaration required')
    _require(materializer['mode'] == REAL_MODE
        and materializer['checkpoint']['sha256'] == checkpoint_sha
        and materializer['checkpoint']['bytes'] == checkpoint_bytes
        and materializer['architecture']['sha256'] == plan['bindings']['architecture']['sha256']
        and materializer['architecture']['bytes'] == plan['bindings']['architecture']['bytes'],
        'Original REAL_MODE materializer file declarations differ')
    return dict(report=report, parent=parent, rgb=dict(rgb, prepared_duration_s=preparation['crop_duration_s']))


def _join_trace(trace, *, plan, rgb, loaded_guard, expected_trace_id, expected_frames_sha256):
    trace = validate_descriptor(trace)
    context = trace['context']
    wanted_origin = 'synthetic_fixture' if plan['evidence_origin'] == 'synthetic_fixture' else 'provided_model_unverified'
    _require(trace['trace_id'] == expected_trace_id and trace['classes'] == CLASSES
        and context['sample_id'] == plan['sample']['sample_id']
        and context['partition'] == plan['sample']['partition'] and context['origin'] == wanted_origin,
        'Fresh trace identity/sample/origin/class declarations differ')
    _same(context['frame_mask'], [rgb['frame_mask']], 'Trace mask differs from original RGB')
    _same(context['frame_times_s'], [rgb['frame_times_s']], 'Trace exact times differ from original RGB')
    _same(context['prepared_duration_s'], rgb['prepared_duration_s'], 'Trace prepared duration differs from original preparation')
    guards = trace['state_guards']
    _require(guards['state_before_sha256'] == guards['state_after_sha256'] == loaded_guard['state_sha256']
        and guards['buffers_before_sha256'] == guards['buffers_after_sha256'] == loaded_guard['buffers_sha256'],
        'Trace state/buffer guard declarations do not join the loaded-parent guard')
    records = {row['name']: row for row in trace['records']}
    _require(records['input/frames']['sha256'] == expected_frames_sha256,
        'Trace input-frame SHA differs from its original/control condition')
    expected_sides = {'input/frame_mask': bytes(rgb['frame_mask']),
        'input/frame_times_s': b''.join(struct.pack('<f', value) for value in rgb['frame_times_s']),
        'input/labels': struct.pack('<q', plan['sample']['label_index'])}
    for name, raw in expected_sides.items():
        _require(records[name]['sha256'] == _sha(raw), 'Trace fixed sidebuffer SHA differs: ' + name)
    return trace


def _join_source_map(declared, orchestration, expected_names, label):
    _require(type(declared) is dict and set(declared) == set(expected_names)
        and all(_hex(pin) for pin in declared.values()), 'Complete saved source declarations required: ' + label)
    _require(all(orchestration.get(name) == pin for name, pin in declared.items()),
        'Saved source declarations differ from orchestration: ' + label)


def verify_visual_v0_loaded_parent_case(directory, *, expected_manifest_sha256,
        checkpoint_path, expected_checkpoint_sha256, expected_checkpoint_bytes, max_seconds=60):
    """Read one new saved case and hash its explicitly pinned external checkpoint.

    Only the selected new child trace/comparison reader is invoked, once. No
    parent/RGB reader, model, execution module or weight deserializer is called.
    A current checkpoint hash does not independently authenticate saved producer
    guard chronology, same-object claims or historical training provenance.
    """
    _require(_hex(expected_manifest_sha256) and _hex(expected_checkpoint_sha256)
        and type(expected_checkpoint_bytes) is int and 0 < expected_checkpoint_bytes <= MAX_CHECKPOINT_BYTES,
        'Explicit outer-manifest and bounded external checkpoint file pins required')
    _require(type(max_seconds) in (int, float) and math.isfinite(max_seconds) and 0 < max_seconds <= 120,
        'Finite cooperative saved-readback deadline at most120 seconds required')
    started = time.monotonic()
    def deadline():
        if time.monotonic() - started > max_seconds:
            raise TimeoutError('Loaded-parent saved-readback cooperative deadline exceeded')
    try:
        root = Path(directory).absolute()
        _unlinked(root, directory=True)
        raw_manifest, manifest_stat = _small(root / 'manifest.json', MAX_MANIFEST_BYTES, deadline)
        _require(_sha(raw_manifest) == expected_manifest_sha256, 'External loaded-parent case manifest SHA differs')
        files = _manifest(raw_manifest)
        consumed = {'manifest.json': manifest_stat}
        def member(key):
            _require(key in files, 'Required saved member missing: ' + key)
            row = files[key]
            raw, observed = _small(root / key, min(MAX_METADATA_BYTES, row['bytes']), deadline)
            _require(len(raw) == row['bytes'] and _sha(raw) == row['sha256'], 'Saved metadata SHA or byte count differs: ' + key)
            consumed[key] = observed
            return raw
        plan_raw = member('pipeline_plan.json')
        plan = validate_visual_v0_pipeline_plan(_json(plan_raw))
        materializer_raw = member('materializer_report.json')
        materializer = validate_materializer_report(_json(materializer_raw))
        _require(materializer['mode'] == REAL_MODE, 'Loaded-parent case requires the original B16 REAL_MODE report declaration')
        receipt_raw = member('pipeline_receipt.json')
        receipt = validate_loaded_parent_receipt(_json(receipt_raw), plan)
        _require(receipt['plan_file_sha256'] == _sha(plan_raw)
            and receipt['plan_semantic_sha256'] == pipeline_plan_sha256(plan)
            and receipt['materializer_report_sha256'] == _sha(materializer_raw),
            'Receipt raw-file or semantic plan/materializer pins differ')
        _require(receipt['checkpoint']['sha256'] == expected_checkpoint_sha256
            and receipt['checkpoint']['bytes'] == expected_checkpoint_bytes,
            'Receipt and explicit external checkpoint pins differ')
        prefix = 'output/' + plan['outputs']['case_id']
        child_members = TRACE_MEMBERS if plan['mode'] == 'single_reference' else CONTROL_MEMBERS
        expected = TOP_MEMBERS | {'preflight/' + key for key in PREFLIGHT_MEMBERS | {'manifest.json'}} | {
            prefix + '/' + key for key in child_members | {'manifest.json'}}
        _require(set(files) == expected, 'Exact mode-specific flattened loaded-parent case membership required')
        initial_stats = _inventory(root, expected | {'manifest.json'})
        _require(all(initial_stats[key] == observed for key, observed in consumed.items()),
            'Saved metadata changed before closed-inventory binding')
        _require(all(initial_stats[key][2] == row['bytes'] for key, row in files.items()), 'Saved outer member sizes differ')
        def bind_inner(inner_prefix, wanted):
            raw = member(inner_prefix + '/manifest.json')
            inner = _manifest(raw)
            _require(set(inner) == wanted, 'Exact child manifest members required')
            for key, row in inner.items():
                _same(row, files[inner_prefix + '/' + key], 'Inner/outer manifest row differs')
            return raw
        preflight_manifest = bind_inner('preflight', PREFLIGHT_MEMBERS)
        child_manifest = bind_inner(prefix, child_members)
        _require(receipt['preflight_manifest_sha256'] == _sha(preflight_manifest)
            and receipt['preflight_report_sha256'] == files['preflight/preflight_report.json']['sha256'],
            'Receipt preflight raw-file pins differ')
        preflight = {}
        for key in PREFLIGHT_MEMBERS:
            raw = member('preflight/' + key)
            preflight[key] = raw if key == 'plan_snapshot.json' else _json(raw)
        joined = _join_preflight(plan, plan_raw, preflight, materializer,
            expected_checkpoint_sha256, expected_checkpoint_bytes)
        _require(receipt['parent_spec_semantic_sha256'] == joined['parent']['parent_spec_sha256'],
            'Receipt and saved original parent semantic SHA differ')
        _join_source_map(joined['report'].get('source_sha256'), receipt['source_sha256'],
            PREFLIGHT_SOURCE_NAMES, 'preflight')
        for name, pin in materializer['source_sha256'].items():
            _require(receipt['source_sha256'].get(name) == pin, 'Materializer/orchestration source declarations differ')
        _require(receipt['source_sha256']['src/avemotion/models.py'] == materializer['model_source_sha256'],
            'Original VisualBranch source declarations differ')
        checkpoint, checkpoint_stat = _checkpoint(checkpoint_path, sha256=expected_checkpoint_sha256,
            size=expected_checkpoint_bytes, deadline=deadline)
        deadline()
        trace_guards = []
        if plan['mode'] == 'single_reference':
            child = verify_visual_v0_trace(root / prefix, expected_manifest_sha256=_sha(child_manifest))
            _require(child['expected_manifest_sha256'] == _sha(child_manifest)
                and child['trace_sha256'] == files[prefix + '/trace.json']['sha256']
                and type(child['label_index']) is int and child['label_index'] == plan['sample']['label_index'],
                'Single saved trace descriptor/manifest/fixed-label binding differs')
            traces = [child['trace']]
            manifests = [_sha(child_manifest)]
            frame_pins = [joined['rgb']['normalized_frames_sha256']]
            child_trace_reads = 1
        else:
            child = verify_visual_v0_control_comparison(root / prefix, _sha(child_manifest))
            comparison_raw = member(prefix + '/comparison.json')
            comparison = _json(comparison_raw)
            _join_source_map(comparison.get('source_sha256'), receipt['source_sha256'],
                CONTROL_SOURCE_NAMES, 'six-control comparison')
            control_raw = member(prefix + '/plan.json')
            control = _json(control_raw)
            fixed = plan['bindings']['control_plan']
            _require(len(control_raw) == fixed['bytes'] and _sha(control_raw) == fixed['sha256']
                and child['comparison_sha256'] == _sha(comparison_raw)
                and child['plan_sha256'] == canonical_plan_sha256(control)
                and joined['report'].get('control_plan_semantic_sha256') == child['plan_sha256'],
                'Control raw-file/semantic plan or comparison bindings differ')
            global_guard = comparison['global_guard']
            projected = dict(state_before_sha256=global_guard['before']['state_sha256'],
                state_after_sha256=global_guard['after']['state_sha256'],
                buffers_before_sha256=global_guard['before']['buffers_sha256'],
                buffers_after_sha256=global_guard['after']['buffers_sha256'])
            _same(projected, receipt['control_global_guard'], 'Saved six-control global guard differs from loaded-parent chain')
            _require(child['sample_id'] == plan['sample']['sample_id']
                and child['partition'] == plan['sample']['partition']
                and type(child['fixed_label_index']) is int and child['fixed_label_index'] == plan['sample']['label_index'],
                'Saved six-control sample or fixed label differs')
            traces, manifests, frame_pins = [], [], []
            for index in range(6):
                trace_prefix = prefix + f'/traces/c{index:02d}'
                traces.append(_json(member(trace_prefix + '/trace.json')))
                manifests.append(files[trace_prefix + '/manifest.json']['sha256'])
                frame_pins.append(comparison['conditions'][index]['input_frames_sha256'])
            _require(frame_pins[0] == frame_pins[1] == joined['rgb']['normalized_frames_sha256'],
                'Original/clone control frames differ from fixed RGB declaration')
            child_trace_reads = 6
        for index, trace in enumerate(traces):
            checked = _join_trace(trace, plan=plan, rgb=joined['rgb'], loaded_guard=receipt['loaded_guard'],
                expected_trace_id=plan['outputs']['reference_trace_ids'][index], expected_frames_sha256=frame_pins[index])
            saved = receipt['records'][index]
            _require(saved['manifest_sha256'] == manifests[index], 'Receipt/new trace manifest SHA differs')
            projection = {key: checked['state_guards'][key] for key in TRACE_GUARD_FIELDS}
            _same(projection, {key: saved[key] for key in TRACE_GUARD_FIELDS}, 'Receipt/new trace state/buffer guard differs')
            _require(checked['source_sha256'] == receipt['source_sha256']['analysis/interpretability/visual_v0_reference_capture.py'],
                'Trace/orchestration capture source declarations differ')
            trace_guards.append(projection)
        deadline()
        _require(_inventory(root, expected | {'manifest.json'}) == initial_stats,
            'Saved loaded-parent case identity or closed inventory changed')
        _require(_small(root / 'manifest.json', MAX_MANIFEST_BYTES, deadline)[0] == raw_manifest,
            'Outer manifest changed after saved child readback')
        checkpoint_path = Path(checkpoint_path).absolute()
        _unlinked(checkpoint_path)
        _require(_identity(checkpoint_path.stat()) == checkpoint_stat, 'External checkpoint identity changed through saved readback')
        deadline()
        return dict(schema_version=1, work_package=WORK_PACKAGE,
            status='saved_loaded_parent_case_bytes_and_declarations_consistent_not_execution_or_training_authenticated',
            expected_manifest_sha256=expected_manifest_sha256,
            pipeline_plan_file_sha256=_sha(plan_raw), pipeline_plan_semantic_sha256=pipeline_plan_sha256(plan),
            mode=plan['mode'], sample=plan['sample'], fixed_target=plan['target'],
            saved_member_count=len(files), total_saved_member_bytes=sum(row['bytes'] for row in files.values()),
            checkpoint_current_file_readback=checkpoint,
            same_model_object_and_guard_chronology_are_producer_declarations=True,
            state_and_all_buffer_guard_declarations_joined=True, trace_guard_projections=trace_guards,
            declared_loaded_guard=receipt['loaded_guard'], reported_producer_counts=receipt['reported_counts'],
            child_reader_invocations=1, new_saved_trace_readbacks=child_trace_reads,
            parent_or_RGB_readers_invoked=0, old_cases_opened=0,
            named_layer_saved_bytes_verified_by_child_reader=True,
            saved_preflight_file_reports_verified_as_bytes_and_declarations=True,
            original_preflight_file_checks_independently_reexecuted=False,
            physical_same_model_object_independently_authenticated=False,
            loaded_tensor_state_or_storage_independently_authenticated=False,
            saved_model_execution_or_source_process_image_authenticated=False,
            checkpoint_training_history_authenticated=False, trained_parent_bound=False,
            actual_parent_classes_authenticated=False, original_media_or_RGB_authenticated=False,
            ROI_or_physical_AV_verified=False, fixed_class_attribution_verified=False,
            real_visual_numeric_admission=False, resource_admission=False, execution_authorized=False,
            checkpoint_deserializations=0, model_constructions=0, model_forwards=0,
            input_backwards=0, reader_imported_Torch_NumPy_model_or_execution_module=False,
            deadline_kind='cooperative_saved_file_readback_not_OS_native_call_supervision',
            elapsed_seconds=time.monotonic() - started, max_seconds=max_seconds)
    except (OSError, UnicodeError, KeyError, IndexError, TypeError, struct.error, OverflowError, RecursionError) as error:
        raise ValueError('Regular stable bounded complete loaded-parent saved case required') from error
