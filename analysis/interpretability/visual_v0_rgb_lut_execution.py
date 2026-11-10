"""Actual eval Dataset RGB normalization probe after a dedicated CPU handshake.

Importing this module is stdlib-only. Torch/NumPy/Dataset imports occur only
inside the authorized entry point. Tensor normalization is not a neural-model
forward; this scope permits exactly three Dataset and three collate calls.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
PHASE_ID = 'visual_v0_rgb_lut_dataset_engineering'
HANDSHAKE_ID = 'visual_v0_rgb_lut_cpu_v1'
DATASET_SOURCE = 'src/avemotion/datasets.py'
DATASET_SHA256 = '4c904d79de24ff07afe827e14e493b9d37845196cea5a7a947354110a058dc79'
EXECUTION_SOURCE = 'analysis/interpretability/visual_v0_rgb_lut_execution.py'
WORKER_SOURCE = 'analysis/interpretability/visual_v0_rgb_worker.py'
LUT_SOURCE = 'analysis/interpretability/visual_v0_rgb_export_contract.py'
NPZ_SOURCE = 'analysis/interpretability/visual_v0_prepared_npz.py'
REQUIRED_SOURCES = {DATASET_SOURCE, EXECUTION_SOURCE, WORKER_SOURCE, LUT_SOURCE, NPZ_SOURCE,
    'src/avemotion/__init__.py', 'analysis/interpretability/__init__.py'}
CASE_FIELDS = {'case_id', 'sample_id', 'partition', 'label_index', 'frame_count',
    'prepared_file', 'prepared_bytes', 'prepared_sha256', 'preparation'}
COUNTS = (1, 3, 16)
MAX_OUTPUT_BYTES = 32 * 1024 * 1024
PREPARATION_FIELDS = {'sample_id', 'crop_start_s', 'crop_duration_s', 'audio_source_start_s',
    'video_source_start_s', 'audio_source_rate', 'audio_source_channels',
    'audio_original_duration_s', 'video_original_duration_s', 'video_fps', 'timestamp_source',
    'video_offset', 'target_roi_normalized', 'target_identity_source', 'face_model_sha256',
    'normalization', 'temporal_policy', 'crop_policy'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
        separators=(',', ':')).encode('utf-8')


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _hex(value):
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _relative(value, suffix=None):
    _require(type(value) is str and value.startswith('artifacts/interpretability/')
        and '\\' not in value and ':' not in value, 'Explicit research-relative path required')
    path = PurePosixPath(value)
    _require(not path.is_absolute() and '..' not in path.parts and '.' not in value.split('/')
        and '' not in value.split('/'), 'Bounded nontraversing research path required')
    _require(len(value) <= 512 and (suffix is None or path.suffix == suffix), 'Research path suffix/length differs')
    _require(all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', part)
        and not part.endswith('.') for part in path.parts), 'Portable research path segments required')
    return path


def _validate_authorized(authorized, *, worker_pid, supervisor_pid):
    """Pure bootstrap checks; only the external supervisor authenticates a Job."""
    _require(type(authorized) is dict and set(authorized) == {'request', 'handshake', 'import_contract',
        'real_visual_parent_or_numeric_quality_authorized', 'model_calls_authenticated'},
        'Dedicated validated RGB authorization required before heavy imports')
    _require(authorized['real_visual_parent_or_numeric_quality_authorized'] is False
        and authorized['model_calls_authenticated'] is False, 'RGB engineering scope cannot grant scientific authority')
    request, handshake = authorized['request'], authorized['handshake']
    _require(type(request) is dict and request.get('phase_id') == PHASE_ID
        and type(request.get('schema_version')) is int and request['schema_version'] == 1,
        'Exact dedicated RGB request phase required')
    _require(type(handshake) is dict and handshake.get('phase_id') == PHASE_ID
        and handshake.get('handshake_id') == HANDSHAKE_ID
        and type(handshake.get('schema_version')) is int and handshake['schema_version'] == 1
        and handshake.get('worker_pid') == worker_pid and type(handshake.get('worker_pid')) is int
        and handshake.get('supervisor_pid') == supervisor_pid and type(handshake.get('supervisor_pid')) is int
        and _hex(handshake.get('nonce')), 'Assigned RGB worker/PID/parent handshake differs')
    for key, value in [('maximum_model_forwards', 0), ('maximum_input_backward_calls', 0), ('maximum_dataset_evaluations', 3)]:
        _require(type(handshake.get(key)) is int and handshake[key] == value, 'RGB handshake call bound differs')
    _require(handshake.get('request_sha256') == _sha(_canonical(request)+b'\n'), 'Canonical request/handshake SHA differs')
    sources = request.get('source_sha256')
    _require(type(sources) is dict and REQUIRED_SOURCES.issubset(sources)
        and all(type(name) is str and _hex(pin) for name, pin in sources.items())
        and sources[DATASET_SOURCE] == DATASET_SHA256
        and handshake.get('producer_source_sha256') == sources[WORKER_SOURCE], 'Required actual Dataset/probe source pins differ')
    imports = authorized['import_contract']
    _require(type(imports) is dict and imports.get('package_import_performed') is False
        and type(imports.get('torch_spec_origin')) is str and imports['torch_spec_origin'],
        'Pre-import Torch origin contract required')
    cases = request.get('input_cases')
    _require(type(cases) is list and len(cases) == 3, 'Exactly three preregistered RGB input cases required')
    files = []
    for count, case in zip(COUNTS, cases):
        identity = f'synthetic-rgb-lut-010-t{count}'
        _require(type(case) is dict and set(case) == CASE_FIELDS and case['case_id'] == case['sample_id'] == identity
            and case['partition'] == 'train' and type(case['label_index']) is int and case['label_index'] == 1
            and type(case['frame_count']) is int and case['frame_count'] == count,
            'Ordered new T1/T3/T16 case identity, initial label or train scope differs')
        _relative(case['prepared_file'], '.npz')
        _require(type(case['prepared_bytes']) is int and 0 < case['prepared_bytes'] <= 32*1024*1024
            and _hex(case['prepared_sha256']), 'Bounded exact prepared-file pins required')
        _require(type(case['preparation']) is dict and set(case['preparation']) == PREPARATION_FIELDS
            and case['preparation'].get('sample_id') == identity, 'Original sample-bound preparation declaration required')
        files.append(case['prepared_file'])
    _require(len(set(files)) == 3, 'Three distinct preregistered prepared paths required')
    _relative(request.get('case_directory'))
    policy = request.get('resource_policy')
    _require(type(policy) is dict and all(type(policy.get(key)) is int and policy[key] == count for key,count in
        [('maximum_model_forwards',0),('maximum_input_backward_calls',0),('maximum_dataset_evaluations',3)])
        and type(policy.get('cooperative_worker_seconds')) in (int, float)
        and 0 < policy['cooperative_worker_seconds'] <= 60, 'Dedicated finite0NN/3Dataset resource policy required')
    return json.loads(_canonical(request))


def _linked(path):
    return path.is_symlink() or bool(getattr(path, 'is_junction', lambda: False)())


def _identity(path):
    st = path.stat()
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _research_path(relative):
    _relative(relative)
    path = ROOT / relative
    _require(not _linked(path) and not any(_linked(parent) for parent in path.parents)
        and path.resolve().is_relative_to((ROOT/'artifacts/interpretability').resolve()), 'Unlinked contained research path required')
    return path


def _check_sources(pins):
    for name, expected in pins.items():
        part = PurePosixPath(name)
        _require(not part.is_absolute() and '..' not in part.parts and '\\' not in name and ':' not in name
            and part.suffix in ('.py', '.json'), 'Safe finite source path required')
        path = ROOT/name
        _require(path.is_file() and not _linked(path) and not any(_linked(parent) for parent in path.parents)
            and path.resolve().is_relative_to(ROOT.resolve()) and path.stat().st_size <= 1024*1024,
            'Bounded regular source required')
        _require(_sha(path.read_bytes()) == expected, 'Prereggistered RGB dependency source changed')


def _position_parity(rgb, normalized, count, lookup, *, build=False, height=224, width=224):
    """Independent scalar THWC -> TCHW walk; no mathematical normalization."""
    _require(type(rgb) is bytes and len(rgb) == count*height*width*3
        and type(normalized) is bytes and len(normalized) == 4*len(rgb), 'Exact source/output byte sizes required')
    coverage = [set(), set(), set()]
    checked = 0
    for frame in range(count):
        for y in range(height):
            for x in range(width):
                for channel in range(3):
                    value = rgb[((frame*height+y)*width+x)*3+channel]
                    offset = (((frame*3+channel)*height+y)*width+x)*4
                    bits = normalized[offset:offset+4].hex()
                    if build and lookup[channel][value] is None:
                        lookup[channel][value] = bits
                    _require(lookup[channel][value] == bits, 'Same RGB/channel value or runtime-shape output differs from actual LUT bits')
                    coverage[channel].add(value)
                    checked += 1
    return dict(checked_scalar_positions=checked, channel_raw_value_coverage=[len(values) for values in coverage])


def _save_new(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(raw)


def execute_rgb_lut_probe(authorized):
    """Exactly three actual eval Dataset/collate calls after the new Job gate."""
    _require(not any(name == prefix or name.startswith(prefix+'.') for name in sys.modules
        for prefix in ('torch', 'numpy', 'transformers', 'avemotion.datasets', 'avemotion.models')),
        'RGB probe entry must precede heavy/Dataset imports')
    request = _validate_authorized(authorized, worker_pid=os.getpid(), supervisor_pid=os.getppid())
    _require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Dedicated empty CUDA visibility required')
    _check_sources(request['source_sha256'])
    directory = _research_path(request['case_directory'])
    _require(not directory.exists(), 'New immutable RGB probe output directory required')
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    attempted = completed = collate_attempted = collate_completed = 0
    cases = []
    rng_before = rng_after = None
    total_written = 0
    entries = {}

    def deadline():
        _require(time.monotonic()-started <= request['resource_policy']['cooperative_worker_seconds'], 'Cooperative RGB probe deadline exceeded')

    def save(key, raw):
        nonlocal total_written
        deadline(); total_written += len(raw)
        _require(total_written <= MAX_OUTPUT_BYTES, 'RGB probe aggregate output exceeds32MiB')
        _save_new(directory/key, raw)
        entries[key] = dict(bytes=len(raw), sha256=_sha(raw))

    try:
        import torch
        import numpy as np
        import avemotion.datasets as dataset_source
        from .visual_v0_prepared_npz import inspect_visual_prepared_npz
        from .visual_v0_rgb_export_contract import build_normalization_lut, canonical_export_json
        _require(Path(torch.__file__).resolve() == Path(authorized['import_contract']['torch_spec_origin']).resolve()
            and Path(dataset_source.__file__).resolve() == (ROOT/DATASET_SOURCE).resolve(), 'Actual Torch/Dataset import origin differs')
        _require(not any(name == 'transformers' or name.startswith('transformers.')
            or name == 'avemotion.models' or name.startswith('avemotion.models.') for name in sys.modules), 'Model module import forbidden')
        torch.set_num_threads(1)
        _require(torch.get_num_threads() == 1 and not torch.cuda.is_initialized(), 'One-thread CPU-only runtime required')
        _require(list(dataset_source.CLIP_MEAN) == [.48145466, .4578275, .40821073]
            and list(dataset_source.CLIP_STD) == [.26862954, .26130258, .27577711], 'Actual Dataset constants differ')

        def rng():
            numpy_state = np.random.get_state()
            np_raw = (numpy_state[0].encode('ascii') + numpy_state[1].tobytes()
                + struct.pack('<qqd', int(numpy_state[2]), int(numpy_state[3]), float(numpy_state[4])))
            return dict(torch_CPU=_sha(bytes(torch.random.get_rng_state().tolist())),
                numpy=_sha(np_raw), python=_sha(repr(random.getstate()).encode('ascii')))

        def tensor_bytes(value, dtype, shape):
            _require(isinstance(value, torch.Tensor) and value.device.type == 'cpu' and value.dtype == dtype and value.layout == torch.strided
                and list(value.shape) == shape and not value.requires_grad
                and (not value.is_floating_point() or bool(torch.isfinite(value).all())), 'Actual Dataset/collate tensor dtype/device/shape differs')
            return value.detach().contiguous().numpy().tobytes(order='C')

        rng_before = rng()
        lookup = [[None]*256 for _ in range(3)]
        for index, case in enumerate(request['input_cases']):
            deadline(); path = _research_path(case['prepared_file'])
            before = _identity(path)
            inspected = inspect_visual_prepared_npz(path, expected_sha256=case['prepared_sha256'],
                expected_bytes=case['prepared_bytes'], sample_id=case['sample_id'],
                expected_preparation=case['preparation'], expected_num_frames=case['frame_count'],
                max_seconds=min(10, request['resource_policy']['cooperative_worker_seconds']-(time.monotonic()-started)))
            with np.load(path, allow_pickle=False) as prepared:
                source = np.array(prepared['frames'], copy=True)
                source_mask = np.array(prepared['frame_mask'], dtype=bool, copy=True)
                source_times = np.array(prepared['frame_times_s'], dtype=np.float32, copy=True)
            count = case['frame_count']
            _require(source.dtype == np.uint8 and list(source.shape) == [count,224,224,3]
                and source.flags.c_contiguous and list(source_mask.shape) == [count]
                and list(source_times.shape) == [count], 'Actual original RGB/mask/time arrays differ')
            expected_mask = [True] if count == 1 else [True,False,True] if count == 3 else [index%2==0 for index in range(16)]
            _require(source_mask.tolist() == inspected['frame_mask'] == expected_mask, 'New probe must cover the exact preregistered valid/invalid frame pattern')
            source_rgb = source.tobytes(order='C')
            row = dict(sample_id=case['sample_id'], label=case['label_index'], prepared_path=str(path))
            frozen_row = _canonical(row)
            dataset = dataset_source.EmotionDataset([row], 'visual', training=False, image_size=224)
            with torch.inference_mode():
                attempted += 1
                item = dataset[0]
                completed += 1
                _require(type(item) is dict and set(item) == {'sample_id','label','frames','frame_mask','frame_times_s'}
                    and item['sample_id'] == case['sample_id'] and item['label'] == case['label_index']
                    and dataset.training is False and _canonical(row) == frozen_row, 'Actual eval Dataset context changed')
                item_frames = tensor_bytes(item['frames'], torch.float32, [count,3,224,224])
                _require(tensor_bytes(item['frame_mask'],torch.bool,[count]) == source_mask.tobytes()
                    and tensor_bytes(item['frame_times_s'],torch.float32,[count]) == source_times.tobytes(), 'Dataset item side buffers differ from original')
                collate_attempted += 1
                batch = dataset_source.collate_batch([item])
                collate_completed += 1
                _require(type(batch) is dict and set(batch) == {'ids','labels','frames','frame_mask','frame_times_s'}
                    and batch['ids'] == [case['sample_id']], 'Actual collate IDs/keys differ')
                frame_raw = tensor_bytes(batch['frames'], torch.float32, [1,count,3,224,224])
                _require(batch['frames'].is_contiguous(), 'Actual collated output must be contiguous TCHW')
                mask_raw = tensor_bytes(batch['frame_mask'], torch.bool, [1,count])
                times_raw = tensor_bytes(batch['frame_times_s'], torch.float32, [1,count])
                labels_raw = tensor_bytes(batch['labels'], torch.int64, [1])
                _require(frame_raw == item_frames and mask_raw == source_mask.tobytes()
                    and times_raw == source_times.tobytes() and labels_raw == struct.pack('<q',case['label_index']), 'Dataset/collate bytes or original side buffers differ')
            parity = _position_parity(source_rgb, frame_raw, count, lookup, build=index==0)
            _require(parity['channel_raw_value_coverage'] == [256,256,256], 'Each channel must cover every uint8 value in every new shape')
            _require(_identity(path) == before and inspected['observed_file_sha256'] == case['prepared_sha256'], 'Input prepared file changed across Dataset execution')
            _require(rng() == rng_before, 'Actual eval Dataset/collate changed CPU/Python/NumPy RNG state')
            _check_sources(request['source_sha256'])
            prefix = f'cases/c{index:02d}'
            raws = dict(source_RGB=source_rgb, frames=frame_raw, frame_mask=mask_raw, frame_times_s=times_raw, labels=labels_raw)
            records = []
            shapes = dict(source_RGB=[count,224,224,3], frames=[1,count,3,224,224], frame_mask=[1,count], frame_times_s=[1,count], labels=[1])
            dtypes = dict(source_RGB='|u1',frames='<f4',frame_mask='|b1',frame_times_s='<f4',labels='<i8')
            for name, raw in raws.items():
                key = prefix+'/'+name+'.bin'; save(key, raw)
                records.append(dict(name=name,key=key,dtype=dtypes[name],shape=shapes[name],bytes=len(raw),sha256=_sha(raw)))
            cases.append(dict(case_id=case['case_id'], sample_id=case['sample_id'], partition=case['partition'],
                label_index=case['label_index'], frame_count=count, frame_mask=inspected['frame_mask'], frame_times_s=inspected['frame_times_s'],
                prepared_file=case['prepared_file'], prepared_sha256=case['prepared_sha256'], prepared_bytes=case['prepared_bytes'],
                preparation_metadata_sha256=_sha(_canonical(case['preparation'])), records=records, **parity,
                invalid_frame_scalar_positions_checked=sum(not keep for keep in inspected['frame_mask'])*3*224*224,
                original_prepared_file_identity_unchanged=True, eval_item_equals_collated_frames_bytes=True,
                source_RGB_materialized_for_engineering_probe=True, source_header_small_provenance=inspected))
        _require(attempted == completed == collate_attempted == collate_completed == 3
            and all(value is not None for row in lookup for value in row), 'Incomplete actual eval Dataset probe')
        rng_after = rng(); _require(rng_before == rng_after, 'Runtime RNG states changed')
        _check_sources(request['source_sha256'])
        lut = build_normalization_lut(kind='runtime_EmotionDataset_eval', dataset_source_sha256=DATASET_SHA256,
            torch_version=str(torch.__version__), lookup_bits_le=lookup, probe_source_sha256=request['source_sha256'][EXECUTION_SOURCE])
        lut_raw = canonical_export_json(lut)+b'\n'; save('normalization_lut.json', lut_raw)
        report = dict(schema_version=1, work_package='VISUAL-V0-ACTUAL-DATASET-RGB-LUT-PROBE-001',
            status='actual_fixed_eval_Dataset_and_collate_bits_equal_runtime_LUT_for_new_T1_T3_T16',
            cases=cases, normalization_lut_sha256=_sha(lut_raw), normalization_lut_bytes=len(lut_raw),
            source_sha256=request['source_sha256'], request_sha256=authorized['handshake']['request_sha256'],
            runtime=dict(torch_version=str(torch.__version__),numpy_version=str(np.__version__),python_version=sys.version.split()[0]),
            dataset_getitem_attempts=attempted, completed_dataset_getitem_calls=completed,
            collate_attempts=collate_attempted, completed_collate_calls=collate_completed,
            checked_scalar_positions=sum(case['checked_scalar_positions'] for case in cases),
            invalid_frame_scalar_positions_checked=sum(case['invalid_frame_scalar_positions_checked'] for case in cases),
            first_case_channel_raw_value_coverage=[256,256,256], position_parity_frame_counts=list(COUNTS),
            RNG_before_sha256=rng_before,RNG_after_sha256=rng_after,RNG_preserved=True,
            dataset_training=False,horizontal_flip=False,all_frames_including_mask_false_normalized=True,
            source_pins_unchanged=True, neural_model_forwards=0,input_backwards=0,
            tensor_operations_are_not_model_forwards=True, real_visual_numeric_admission=False,
            trained_parent_bound=False,original_media_or_RGB_provenance_authenticated=False,
            actual_parent_classes_authenticated=False,physical_or_global_AV_verified=False,
            historical_training_probability_reproduced=False,general_Torch_kernel_or_formal_rounding_proof=False,
            actual_runtime_execution_independently_authenticated=False,resource_admission=False,execution_authorized=False,
            max_seconds=request['resource_policy']['cooperative_worker_seconds'],
            deadline_kind='cooperative_checks_not_native_operator_interrupt',elapsed_seconds=time.monotonic()-started)
        save('probe_report.json', _canonical(report)+b'\n')
        expected = {'normalization_lut.json','probe_report.json'} | {f'cases/c{index:02d}/{name}.bin'
            for index in range(3) for name in ('source_RGB','frames','frame_mask','frame_times_s','labels')}
        _require(set(entries) == expected, 'Closed seventeen-member RGB probe inventory differs')
        manifest_raw = _canonical(dict(schema_version=1,files=entries))+b'\n'
        deadline(); _save_new(directory/'manifest.json',manifest_raw)
        return dict(status=report['status'], directory=str(directory.resolve()), manifest_sha256=_sha(manifest_raw),
            normalization_lut_sha256=_sha(lut_raw),dataset_getitem_attempts=attempted,completed_dataset_getitem_calls=completed,
            collate_attempts=collate_attempted,completed_collate_calls=collate_completed,
            neural_model_forwards=0,input_backwards=0,trained_parent_bound=False,real_visual_numeric_admission=False,
            execution_authorized=False,elapsed_seconds=time.monotonic()-started)
    except Exception as error:
        if 'rng' in locals():
            try:rng_after = rng()
            except Exception:pass
        if (directory/'manifest.json').exists():
            (directory/'manifest.json').rename(directory/'incomplete_manifest.json')
        failure = dict(schema_version=1,status='failed_incomplete_actual_Dataset_probe_no_complete_manifest',
            error_type=type(error).__name__,error=str(error),dataset_getitem_attempts=attempted,
            completed_dataset_getitem_calls=completed,collate_attempts=collate_attempted,completed_collate_calls=collate_completed,
            completed_case_count=len(cases),RNG_before_sha256=rng_before,RNG_after_sha256=rng_after,
            neural_model_forwards=0,input_backwards=0,trained_parent_bound=False,real_visual_numeric_admission=False,
            same_request_automatic_retry_allowed=False,elapsed_seconds=time.monotonic()-started)
        _save_new(directory/'failure.json',_canonical(failure)+b'\n')
        raise
