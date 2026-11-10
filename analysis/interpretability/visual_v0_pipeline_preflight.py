"""Model-free composition of externally pinned visual parent/RGB/control files.

This module does not import a tensor runtime or accept caller-produced evidence
reports. It never loads a checkpoint payload, constructs a batch/model, invokes
a forward or grants resource/scientific/execution authority.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time

from .visual_v0_pipeline_contract import (
    canonical_pipeline_json, join_visual_v0_pipeline_metadata,
    validate_visual_v0_pipeline_plan,
)
from .visual_v0_parent_contract import validate_visual_v0_parent_spec
from .visual_v0_parent_files import verify_visual_v0_parent_files
from .visual_v0_rgb_export_contract import MEMBER_KEYS, validate_visual_v0_rgb_export_descriptor
from .visual_v0_rgb_export_readback import verify_visual_v0_rgb_export
from .visual_v0_control_plan import canonical_plan_sha256, validate_visual_v0_control_plan
from .visual_v0_mmap_contract import REAL_MODE, validate_clip_vision_architecture
from .visual_v0_trace_contract import DTYPE_BYTES, expected_tensor_shapes
from .visual_v0_clip_resource_inventory import build_visual_v0_clip_resource_inventory

ROOT = Path(__file__).resolve().parents[2]
WORK_PACKAGE = 'VISUAL-V0-COMPOSED-FILE-PREFLIGHT-001'
SOURCE_NAMES = (
    'analysis/interpretability/visual_v0_pipeline_preflight.py',
    'analysis/interpretability/visual_v0_pipeline_contract.py',
    'analysis/interpretability/visual_v0_clip_resource_inventory.py',
    'analysis/interpretability/visual_v0_parent_contract.py',
    'analysis/interpretability/visual_v0_parent_files.py',
    'analysis/interpretability/visual_v0_prepared_npz.py',
    'analysis/interpretability/visual_v0_rgb_export_contract.py',
    'analysis/interpretability/visual_v0_rgb_export_readback.py',
    'analysis/interpretability/visual_v0_mmap_parent.py',
    'analysis/interpretability/visual_v0_mmap_contract.py',
    'analysis/interpretability/visual_v0_checkpoint_contract.py',
    'analysis/interpretability/visual_v0_control_plan.py',
    'analysis/interpretability/visual_v0_control_execution.py',
    'analysis/interpretability/visual_v0_reference_capture.py',
    'analysis/interpretability/visual_v0_trace_contract.py',
    'analysis/interpretability/visual_v0_token_layout.py',
    'src/avemotion/models.py', 'src/avemotion/datasets.py', 'src/avemotion/train.py',
)


def _require(value, message):
    if not value:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _linked(path):
    return path.is_symlink() or bool(getattr(path, 'is_junction', lambda: False)())


def _identity(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _regular(path, size=None):
    _require(path.is_file() and not _linked(path)
             and not any(_linked(p) for p in path.parents), 'Regular unlinked input file required')
    identity = _identity(path)
    _require(size is None or identity[2] == size, 'Pinned input size changed')
    return identity


def _directory(path):
    path = Path(path).absolute()
    _require(path.is_dir() and not _linked(path) and not any(_linked(p) for p in path.parents),
             'Existing unlinked explicit root required')
    return path


def _under(root, relative):
    path = root / relative
    _require(path.resolve().is_relative_to(root.resolve()) and not _linked(path)
             and not any(_linked(p) for p in path.parents), 'Pinned locator escaped root or crossed a link')
    return path


def _json(raw):
    def pairs(items):
        value = {}
        for key, item in items:
            _require(key not in value, 'Duplicate JSON keys refused')
            value[key] = item
        return value
    value = json.loads(raw, object_pairs_hook=pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite JSON refused')))
    canonical_pipeline_json(value)
    return value


def _pinned(path, *, digest, size, maximum, deadline):
    _require(type(size) is int and 0 < size <= maximum and type(digest) is str
             and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest),
             'External finite SHA and length required')
    before = _regular(path, size)
    parts = []
    with path.open('rb') as stream:
        opened = os.fstat(stream.fileno())
        opened_identity = (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns)
        _require(opened_identity[:4] == before[:4],
                 'Pinned file changed before open')
        count = 0
        while True:
            deadline()
            raw = stream.read(min(65536, size + 1 - count))
            if not raw:
                break
            count += len(raw)
            _require(count <= size, 'Pinned file grew')
            parts.append(raw)
        final = os.fstat(stream.fileno())
        _require((final.st_dev, final.st_ino, final.st_size, final.st_mtime_ns, final.st_ctime_ns) == opened_identity,
                 'Pinned opened file identity changed')
    raw = b''.join(parts)
    _require(_regular(path, size) == before and len(raw) == size and _sha(raw) == digest,
             'Pinned input bytes or identity changed')
    return raw, before


def _source_pins():
    return {name: _sha((ROOT / name).read_bytes()) for name in SOURCE_NAMES}


def _write(path, value):
    raw = canonical_pipeline_json(value) + b'\n'
    with path.open('xb') as stream:
        stream.write(raw)
    return raw


def preflight_visual_v0_pipeline(plan_path, *, expected_plan_sha256, roots,
        bundle_root, new_directory, max_seconds=60):
    """Join one new pinned evidence bundle, zero tensors and zero model calls.

    The original parent binder and RGB reader are invoked internally. Returned
    dictionaries are not accepted from the caller. The time limit is cooperative
    for file IO; a future tensor worker needs its own finite OS resource scope.
    """
    _require(type(max_seconds) in (int, float) and math.isfinite(max_seconds)
             and 0 < max_seconds <= 120, 'Finite cooperative file deadline required')
    started = time.monotonic()

    def deadline():
        if time.monotonic() - started > max_seconds:
            raise TimeoutError('Composed file preflight cooperative deadline exceeded')

    bundle = _directory(bundle_root)
    plan_path = Path(plan_path).absolute()
    _require(plan_path.resolve().is_relative_to(bundle.resolve()), 'Plan must stay in the explicit bundle root')
    plan_raw, plan_identity = _pinned(plan_path, digest=expected_plan_sha256,
        size=_regular(plan_path)[2], maximum=256 * 1024, deadline=deadline)
    plan = validate_visual_v0_pipeline_plan(_json(plan_raw))
    _require(plan_raw == canonical_pipeline_json(plan) + b'\n', 'New plan requires canonical JSON plus LF')
    _require(type(roots) is dict and set(roots) == {'run', 'protocol', 'sources', 'prepared'},
             'Four original parent file roots required')
    roots = {key: _directory(path) for key, path in roots.items()}
    output = Path(new_directory).absolute()
    _require(output.resolve().is_relative_to((ROOT / 'artifacts/interpretability').resolve())
             and not output.exists() and not _linked(output) and output.parent.is_dir()
             and not any(_linked(p) for p in output.parents), 'Exclusive new independent preflight output required')
    # Do not put outputs into any original evidence root or evidence bundle.
    _require(not any(output.resolve().is_relative_to(path.resolve()) or path.resolve().is_relative_to(output.resolve())
                     for path in [bundle, *roots.values()]), 'Output must be disjoint from all original input roots')
    output.mkdir(exist_ok=False)
    with (output / 'plan_snapshot.json').open('xb') as stream:
        stream.write(plan_raw)
    phase = 'read_external_bindings'
    try:
        pins = _source_pins()
        inputs = {}
        raw_bindings = {}
        for key in ('parent_spec', 'architecture', 'control_plan'):
            fixed = plan['bindings'][key]
            if fixed is None:
                continue
            path = _under(bundle, fixed['path'])
            maximum = 65536 if key == 'architecture' else 128 * 1024
            raw, identity = _pinned(path, digest=fixed['sha256'], size=fixed['bytes'], maximum=maximum, deadline=deadline)
            raw_bindings[key] = raw
            inputs[key] = dict(path=path, identity=identity, fixed=fixed)
        spec = validate_visual_v0_parent_spec(_json(raw_bindings['parent_spec']))
        architecture = _json(raw_bindings['architecture'])
        checked_architecture = validate_clip_vision_architecture(architecture, mode=REAL_MODE)
        control = (validate_visual_v0_control_plan(_json(raw_bindings['control_plan']))
                   if 'control_plan' in raw_bindings else None)
        fixed = plan['bindings']['rgb_export']
        rgb_directory = _directory(_under(bundle, fixed['directory']))
        raw, identity = _pinned(rgb_directory / 'manifest.json', digest=fixed['manifest_sha256'],
            size=fixed['manifest_bytes'], maximum=65536, deadline=deadline)
        rgb_manifest = _json(raw)
        _require(type(rgb_manifest) is dict and set(rgb_manifest) == {'schema_version', 'files'}
                 and type(rgb_manifest['schema_version']) is int and rgb_manifest['schema_version'] == 1
                 and type(rgb_manifest['files']) is dict and set(rgb_manifest['files']) == MEMBER_KEYS,
                 'Exact seven-member export manifest required')
        _require(raw == canonical_pipeline_json(rgb_manifest) + b'\n', 'Canonical export manifest required')
        bound_files = [(plan_path, plan_identity), (rgb_directory / 'manifest.json', identity)]
        for name, declared in rgb_manifest['files'].items():
            _require(type(declared) is dict and set(declared) == {'bytes', 'sha256'}
                     and type(declared['bytes']) is int and 0 < declared['bytes'] <= 16 * 1024**2,
                     'Finite exact export member declaration required')
            bound_files.append((rgb_directory / name, _regular(rgb_directory / name, declared['bytes'])))
        for item in inputs.values():
            bound_files.append((item['path'], item['identity']))
        _require(len({(item[1][0], item[1][1]) for item in bound_files}) == len(bound_files),
                 'Pipeline binding files must not alias physically')
        fixed_export = rgb_manifest['files']['export.json']
        raw_descriptor, descriptor_identity = _pinned(rgb_directory / 'export.json',
            digest=fixed_export['sha256'], size=fixed_export['bytes'], maximum=65536, deadline=deadline)
        descriptor = validate_visual_v0_rgb_export_descriptor(_json(raw_descriptor))
        bound_files.append((rgb_directory / 'export.json', descriptor_identity))
        # Cheap context checks precede checkpoint hashing or full RGB walking.
        _require(spec['sample'] == {k: plan['sample'][k] for k in ('sample_id', 'partition')}
                 and all(descriptor['context'][key] == plan['sample'][key]
                         for key in ('sample_id', 'partition', 'label_index')), 'Cheap sample/partition/label join differs')
        expected_rgb_origin = 'synthetic_fixture' if plan['evidence_origin'] == 'synthetic_fixture' else 'provided_prepared_unverified'
        _require(descriptor['context']['origin'] == expected_rgb_origin
                 and (descriptor['normalization']['lut_kind'] != 'unit_only_fixture'
                      or plan['evidence_origin'] == 'synthetic_fixture'), 'Origin/LUT cannot promote a synthetic input')
        context = descriptor['context']
        shapes = expected_tensor_shapes([context['frame_mask']])
        tensor_bytes = sum(math.prod(shape) * DTYPE_BYTES['torch.bool' if name in ('input/frame_mask', 'output/mask')
                          else 'torch.int64' if name == 'input/labels' else 'torch.float32'] for name, shape in shapes.items())
        conditions = 1 if plan['mode'] == 'single_reference' else 6
        _require(conditions * tensor_bytes + 2 * 1024**2 <= plan['resource']['maximum_output_bytes'],
                 'Declared output budget is below known capture payload plus metadata allowance')
        for role, item in spec['artifacts'].items():
            path = _under(roots[item['root']], item['path'])
            bound_files.append((path, _regular(path, item['bytes'])))
        phase = 'original_twelve_role_file_evidence'
        deadline()
        parent_evidence = verify_visual_v0_parent_files(inputs['parent_spec']['path'],
            expected_spec_sha256=plan['bindings']['parent_spec']['sha256'], roots=roots,
            max_seconds=min(30., max_seconds - (time.monotonic() - started)))
        joined = join_visual_v0_pipeline_metadata(plan, parent_spec=spec,
            parent_file_evidence=parent_evidence, architecture=architecture,
            rgb_descriptor=descriptor, control_plan=control)
        phase = 'complete_original_RGB_export_readback'
        deadline()
        original_prepared = spec['artifacts']['prepared_npz']
        rgb_readback = verify_visual_v0_rgb_export(rgb_directory,
            expected_manifest_sha256=plan['bindings']['rgb_export']['manifest_sha256'],
            prepared_npz_path=_under(roots[original_prepared['root']], original_prepared['path']))
        inventory = build_visual_v0_clip_resource_inventory(frame_count=context['frame_count'],
            valid_frame_count=sum(context['frame_mask']))
        verified_inventory_sources = {}
        for source in inventory['source_pins']:
            path = _under(ROOT, source['path'])
            _, identity = _pinned(path, digest=source['sha256'], size=source['bytes'],
                maximum=1024**2, deadline=deadline)
            bound_files.append((path, identity))
            verified_inventory_sources[source['path']] = source['sha256']
        phase = 'final_file_and_source_guards'
        for path, before in bound_files:
            deadline()
            _require(_regular(path, before[2]) == before, 'Bound input identity changed across composed preflight')
        _require({q.name for q in rgb_directory.iterdir()} == MEMBER_KEYS | {'manifest.json'}
                 and _sha((rgb_directory / 'manifest.json').read_bytes()) == plan['bindings']['rgb_export']['manifest_sha256'],
                 'Closed export inventory or external manifest pin changed after readback')
        for key, item in inputs.items():
            fixed = item['fixed']
            _pinned(item['path'], digest=fixed['sha256'], size=fixed['bytes'],
                maximum=65536 if key == 'architecture' else 128 * 1024, deadline=deadline)
        _require(plan_path.read_bytes() == plan_raw and _source_pins() == pins, 'Plan or project source changed')
        deadline()
        report = dict(schema_version=1, work_package=WORK_PACKAGE,
            status='pinned_original_parent_RGB_and_fixed_control_files_consistent_not_materialized_or_admitted',
            evidence_origin=plan['evidence_origin'], plan_file_sha256=expected_plan_sha256,
            plan_semantic_sha256=_sha(canonical_pipeline_json(plan)), parent=spec['parent'], sample=plan['sample'],
            mode=plan['mode'], target=plan['target'], named_layers=plan['named_layers'], analysis=plan['analysis'],
            declared_future_resource=plan['resource'], declared_future_forwards=conditions,
            actual_checkpoint_payload_loads=0, actual_model_constructions=0, actual_model_forwards=0,
            actual_input_backwards=0, normalized_batch_materialized=False, heavy_executor_implemented=False,
            trained_parent_bound=False, actual_parent_class_order_authenticated=False,
            original_RGB_or_ROI_or_physical_AV_authenticated=False, historical_BF16_probabilities_reproduced=False,
            numeric_quality_admitted=False, real_model_resource_admitted=False, execution_authorized=False,
            known_capture_payload_bytes_per_condition=tensor_bytes,
            known_total_capture_payload_bytes=conditions * tensor_bytes,
            unknown_total_peak_or_OS_commit_upper_bound=True, byte_inventory_is_not_resource_admission=True,
            resource_inventory_source_bytes_verified_by_preflight=verified_inventory_sources,
            external_raw_file_hashes_distinct_from_semantic_hashes=True,
            parent_spec_semantic_sha256=parent_evidence['parent_spec_sha256'],
            control_plan_semantic_sha256=None if control is None else canonical_plan_sha256(control),
            fixed_input_frames_sha256=next(r['sha256'] for r in descriptor['records'] if r['name'] == 'frames'),
            internally_read_file_evidence_not_caller_reports=True, metadata_join=joined,
            source_sha256=pins, elapsed_seconds=time.monotonic() - started, max_seconds=max_seconds,
            deadline_kind='cooperative_file_IO_only_not_OS_native_call_supervision',
            required_future_gates=[
                'new_finite_OS_scope_for_exact_profile_before_any_tensor_or_loader_call',
                'rebind_original_inputs_in_the_worker_no_caller_supplied_model_or_batch',
                'load_one_parent_then_direct_same_model_variable_to_capture_or_six_controls',
                'aggregate_state_and_buffer_hash_after_load_and_match_new_trace_or_global_guard',
                'no_extra_reference_forward_before_six_condition_executor',
                'final_original_checkpoint_SHA_and_identity_after_all_model_work',
                'independent_new_trace_control_readback_and_real_numeric_protocol',
            ])
        _write(output / 'parent_file_evidence.json', parent_evidence)
        _write(output / 'RGB_readback.json', rgb_readback)
        _write(output / 'resource_inventory.json', inventory)
        _write(output / 'preflight_report.json', report)
        members = {q.name: dict(bytes=q.stat().st_size, sha256=_sha(q.read_bytes()))
                   for q in output.iterdir() if q.is_file()}
        expected_members = {'plan_snapshot.json', 'parent_file_evidence.json', 'RGB_readback.json',
                            'resource_inventory.json', 'preflight_report.json'}
        _require(set(members) == expected_members and {q.name for q in output.iterdir()} == expected_members,
                 'Closed five-member preflight publication required')
        for name in expected_members:
            _regular(output / name, members[name]['bytes'])
        for path, before in bound_files:
            _require(_regular(path, before[2]) == before, 'Input identity changed while writing reports')
        _require(_source_pins() == pins and {q.name for q in rgb_directory.iterdir()} == MEMBER_KEYS | {'manifest.json'}
                 and _sha((rgb_directory / 'manifest.json').read_bytes()) == plan['bindings']['rgb_export']['manifest_sha256'],
                 'Source or closed RGB binding changed before manifest publication')
        deadline()
        raw = _write(output / 'manifest.json', dict(schema_version=1, files=members))
        deadline()
        return dict(status=report['status'], manifest_sha256=_sha(raw), output=str(output),
            actual_checkpoint_payload_loads=0, actual_model_forwards=0, actual_input_backwards=0,
            trained_parent_bound=False, real_model_resource_admitted=False, execution_authorized=False)
    except Exception as error:
        marker = output / 'manifest.json'
        if marker.exists():
            marker.rename(output / 'incomplete_manifest.json')
        _write(output / 'failure.json', dict(schema_version=1, work_package=WORK_PACKAGE,
            at=datetime.now(timezone.utc).isoformat(), status='failed_file_preflight_no_complete_manifest',
            phase=phase, error_type=type(error).__name__, error=str(error),
            actual_checkpoint_payload_loads=0, actual_model_constructions=0, actual_model_forwards=0,
            actual_input_backwards=0, trained_parent_bound=False, execution_authorized=False,
            same_directory_retry_allowed=False))
        raise
