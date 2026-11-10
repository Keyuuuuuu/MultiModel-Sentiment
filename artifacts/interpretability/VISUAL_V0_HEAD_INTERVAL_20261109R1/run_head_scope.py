"""Measure only the CPU V0 classification head on three sealed fixture sequences."""

import argparse
import ctypes
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SIX = HERE.parent / 'VISUAL_V0_NATIVE_SIX_20261106R1'
GENERATOR = SIX / 'generator_R1/case'
PARENT = GENERATOR / 'run/R20261106-c57f20b4'
CAPTURE = SIX / 'candidate_R1/case'
TRACES = CAPTURE / 'output/synthetic-B16-T2-six-001/traces'
CHECKPOINT = PARENT / 'synthetic_selection.pt'
CHECKPOINT_PIN = '417adf78eac1bac4951a44054a525fa0b1176540753941e603f0358851820e26'
CHECKPOINT_BYTES = 343298665
ORIGIN_PIN = '37984a9fea5081ac7fc8be47143c50c36eb2da88004f5b02f2c406037c1bbae3'
PIPELINE_PIN = '22a4708e3115d24082a1f862b2978d05576eeca5fa50bf824a3c357735601d01'
CONFIG_PIN = 'cb0fc083957c41663963c46cc8e88138702f757360c9f90ab509eb536a5a57f7'
ARCHIVE_METADATA_PIN = '75d15d181007395a54b2910d8d31819a93c566693de503a9575137d7b71d3dd2'
CORE = ROOT / 'analysis/interpretability/visual_v0_head_interval.py'
TIMEOUT = 45
MIN_FREE_PHYSICAL = 1024**3
EPSILON = 1e-5
CASES = {'original': 'c00', 'target': 'c02', 'joint_control': 'c05'}
PARAMETERS = {
    'gamma': ('classifier.0.weight', (768,), 199, 0x51ced58c, 3072),
    'beta': ('classifier.0.bias', (768,), 200, 0x67e6c984, 3072),
    'weight': ('classifier.2.weight', (4, 768), 201, 0x5c079a57, 12288),
    'bias': ('classifier.2.bias', (4,), 202, 0x27e8f0f7, 16),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def identity(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def pinned(path, digest, size=None):
    raw = path.read_bytes()
    require(sha(raw) == digest and (size is None or len(raw) == size), f'Pinned bytes differ: {path}')
    return raw


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode()


def write_new(name, value):
    with (HERE / name).open('xb') as stream:
        stream.write(encoded(value))


def sources():
    origin = json.loads(pinned(GENERATOR / 'origin_manifest.json', ORIGIN_PIN))
    previous = json.loads(pinned(CAPTURE / 'pipeline_receipt.json', PIPELINE_PIN))
    config = json.loads(pinned(PARENT / 'config.json', CONFIG_PIN))
    require(origin['synthetic_untrained'] is True and origin['trained_parent_bound'] is False
            and origin['artifact_role_bindings']['checkpoint']['sha256'] == CHECKPOINT_PIN
            and previous['checkpoint']['sha256'] == CHECKPOINT_PIN, 'Synthetic checkpoint identity differs')
    require(config['model']['variant'] == 'v0' and config['model']['classifier_hidden_dim'] == 0
            and config['model']['dropout'] == 0.2 and previous['target']['index'] == 1, 'V0 head or fixed target differs')
    manifests = {row['trace_id']: row['manifest_sha256'] for row in previous['records']}
    for condition, trace_id in CASES.items():
        directory = TRACES / trace_id
        pin = manifests[trace_id]
        manifest = json.loads(pinned(directory / 'manifest.json', pin))['files']
        info = manifest['trace.json']
        trace = json.loads(pinned(directory / 'trace.json', info['sha256'], info['bytes']))
        require(trace['trace_id'] == trace_id and trace['context']['origin'] == 'synthetic_fixture'
                and trace['classes'] == ['ang', 'hap', 'neu', 'sad'], 'Fixture trace binding differs')
        records = {row['name']: row for row in trace['records']}
        arrays = {}
        for name, dtype, shape in (('sequence', 'torch.float32', [1, 2, 768]),
                                    ('mask', 'torch.bool', [1, 2]), ('logits', 'torch.float32', [1, 4])):
            row = records['output/' + name]
            item = manifest[row['key']]
            require(row['shape'] == shape and row['dtype'] == dtype
                    and row['sha256'] == item['sha256'] and row['bytes'] == item['bytes'], 'Saved output layout differs')
            path = directory / row['key']
            require(path.resolve().is_relative_to(directory.resolve()), 'Saved output escapes trace directory')
            arrays[name] = pinned(path, row['sha256'], row['bytes'])
        yield condition, pin, arrays


def assess(parameters, pooled, logits):
    sys.path.insert(0, str(ROOT))
    from analysis.interpretability.visual_v0_head_interval import certify_visual_v0_head_interval

    return certify_visual_v0_head_interval(pooled_raw=pooled, logits_raw=logits, eps=EPSILON,
        **{name + '_raw': data for name, data in parameters.items()})


def exact(value):
    return Fraction(int(value['numerator']), int(value['denominator']))


def rational(value):
    return dict(numerator=str(value.numerator), denominator=str(value.denominator))


def contrasts(conditions):
    rows = {name: case['interval']['class_rows'][1] for name, case in conditions.items()}
    result = {}
    for left, right in (('original', 'target'), ('joint_control', 'target')):
        a, b = rows[left], rows[right]
        low = exact(a['ideal_logit_lower']) - exact(b['ideal_logit_upper'])
        high = exact(a['ideal_logit_upper']) - exact(b['ideal_logit_lower'])
        actual = exact(a['actual_logit']) - exact(b['actual_logit'])
        error = max(abs(actual - low), abs(actual - high))
        result[f'{left}_minus_{right}'] = dict(actual=rational(actual), ideal_lower=rational(low), ideal_upper=rational(high),
            absolute_error_upper=rational(error), ideal_sign='positive' if low > 0 else 'negative' if high < 0 else 'unresolved')
    return result


def memory_available():
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in ('total_physical', 'free_physical', 'total_pagefile',
                                                    'free_pagefile', 'total_virtual', 'free_virtual', 'extended')]

    status = Memory()
    status.length = ctypes.sizeof(status)
    require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) != 0, 'Cannot read Windows free memory')
    return status.free_physical


def head_bytes():
    # These four zero-offset contiguous storages were identified in the exact
    # pinned pickle metadata. Never apply this map to another checkpoint.
    with zipfile.ZipFile(CHECKPOINT) as archive:
        require(archive.getinfo('archive/data.pkl').file_size == 43428
                and sha(archive.read('archive/data.pkl')) == ARCHIVE_METADATA_PIN
                and archive.read('archive/byteorder') == b'little', 'Exact checkpoint storage metadata differs')
        result = {}
        for name, (_key, _shape, slot, crc, size) in PARAMETERS.items():
            item = archive.getinfo(f'archive/data/{slot}')
            require(item.file_size == size and item.CRC == crc and item.compress_type == zipfile.ZIP_STORED,
                    f'Unexpected checkpoint storage for {name}')
            result[name] = archive.read(item)
    return result


def capture():
    require(sys.byteorder == 'little' and memory_available() >= MIN_FREE_PHYSICAL, 'Local memory or byte order differs')
    trace_inputs = list(sources())
    before = identity(CHECKPOINT)
    require(not CHECKPOINT.is_symlink() and before[2] == CHECKPOINT_BYTES
            and file_sha(CHECKPOINT) == CHECKPOINT_PIN and identity(CHECKPOINT) == before, 'Checkpoint bytes or identity differ')
    import torch
    from torch.nn import functional as F

    require(torch.__version__ == '2.10.0+cpu' and torch.version.cuda is None, 'Expected local CPU Torch profile')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    parameter_bytes = head_bytes()
    parameter_tensors = {}
    for name, (key, shape, *_storage) in PARAMETERS.items():
        tensor = torch.frombuffer(bytearray(parameter_bytes[name]), dtype=torch.float32).reshape(shape)
        require(torch.isfinite(tensor).all().item(), f'Nonfinite head tensor: {key}')
        parameter_tensors[name] = tensor
    require(identity(CHECKPOINT) == before, 'Checkpoint identity changed during head extraction')
    conditions = {}
    for name, pin, arrays in trace_inputs:
        require(arrays['mask'] == b'\x01\x01', 'Expected exactly two valid synthetic frames')
        sequence = torch.frombuffer(bytearray(arrays['sequence']), dtype=torch.float32).reshape(1, 2, 768)
        mask = torch.frombuffer(bytearray(arrays['mask']), dtype=torch.bool).reshape(1, 2)
        with torch.inference_mode():
            pooled = sequence.float().masked_fill(~mask.unsqueeze(-1), 0).sum(1) / mask.sum(1, keepdim=True)
            norm = F.layer_norm(pooled, (768,), parameter_tensors['gamma'], parameter_tensors['beta'], EPSILON)
            logits = F.linear(F.dropout(norm, 0.2, training=False), parameter_tensors['weight'], parameter_tensors['bias'])
        pooled_raw, logits_raw = pooled.numpy().tobytes(), logits.numpy().tobytes()
        conditions[name] = dict(trace_manifest_sha256=pin, trace_sequence_sha256=sha(arrays['sequence']),
            pooled_hex=pooled_raw.hex(), logits_hex=logits_raw.hex(), saved_trace_logits_hex=arrays['logits'].hex(),
            saved_trace_logits_match=logits_raw == arrays['logits'], interval=assess(parameter_bytes, pooled_raw, logits_raw))
    return dict(schema_version=1, fixture='synthetic-B16-T2-six-001', epsilon=EPSILON, fixed_class='hap', fixed_class_index=1,
        status='CPU_Torch_V0_conditional_head_capture_verified', torch_version=torch.__version__, torch_threads=torch.get_num_threads(),
        head_operations=['layer_norm', 'dropout_eval_identity', 'linear'], head_calls=len(conditions), full_model_forwards=0,
        checkpoint_mmap_loads=0, loaded_head_tensor_bytes=sum(map(len, parameter_bytes.values())),
        checkpoint_parameter_source='four_pinned_zip_storages', checkpoint_metadata_sha256=ARCHIVE_METADATA_PIN,
        checkpoint_sha256=CHECKPOINT_PIN, pipeline_receipt_sha256=PIPELINE_PIN,
        parameter_hex={key: value.hex() for key, value in parameter_bytes.items()}, conditions=conditions,
        contrasts=contrasts(conditions), trained_parent_bound=False, backbone_error_bounded=False,
        pooling_error_bounded=False, visual_numeric_admission=False, Hessian_norm_provider=None, third_derivative_norm_provider=None)


def check(result):
    parameters = {key: bytes.fromhex(value) for key, value in result['parameter_hex'].items()}
    require(result['checkpoint_sha256'] == CHECKPOINT_PIN and result['pipeline_receipt_sha256'] == PIPELINE_PIN
            and result['head_calls'] == 3 and result['full_model_forwards'] == 0
            and result['checkpoint_mmap_loads'] == 0 and parameters == head_bytes()
            and result['loaded_head_tensor_bytes'] == sum(map(len, parameters.values())), 'Head result scope differs')
    for name, pin, arrays in sources():
        case = result['conditions'][name]
        logits = bytes.fromhex(case['logits_hex'])
        require(case['trace_manifest_sha256'] == pin and case['trace_sequence_sha256'] == sha(arrays['sequence'])
                and case['saved_trace_logits_hex'] == arrays['logits'].hex()
                and case['saved_trace_logits_match'] == (logits == arrays['logits'])
                and case['interval'] == assess(parameters, bytes.fromhex(case['pooled_hex']), logits), 'Head arithmetic readback differs')
    require(result['contrasts'] == contrasts(result['conditions']), 'Fixed-class contrast interval differs')


def run():
    free = memory_available()
    require(free >= MIN_FREE_PHYSICAL, 'Insufficient free physical memory for the bounded head-only worker')
    plan = dict(schema_version=1, scope='synthetic_visual_V0_saved_sequences_CPU_head_only',
        cases=CASES, epsilon=EPSILON, max_child_seconds=TIMEOUT, minimum_free_physical_bytes=MIN_FREE_PHYSICAL,
        observed_free_physical_bytes=free, python_sha256=file_sha(Path(sys._base_executable)),
        launcher_sha256=file_sha(Path(sys.executable)), worker_sha256=file_sha(Path(__file__)), core_sha256=file_sha(CORE),
        checkpoint_sha256=CHECKPOINT_PIN, checkpoint_metadata_sha256=ARCHIVE_METADATA_PIN,
        checkpoint_storage={key: list(value) for key, value in PARAMETERS.items()}, pipeline_receipt_sha256=PIPELINE_PIN)
    write_new('dispatch_plan_R2.json', plan)
    try:
        process = subprocess.run([sys.executable, '-B', str(Path(__file__)), '--worker'], cwd=ROOT,
                                 capture_output=True, timeout=TIMEOUT, check=False)
        require(process.returncode == 0, process.stderr.decode(errors='replace')[-3000:])
        require(plan['core_sha256'] == file_sha(CORE) and plan['worker_sha256'] == file_sha(Path(__file__)), 'Scope source changed')
        result = json.loads(process.stdout)
        check(result)
    except (ValueError, OSError, subprocess.TimeoutExpired) as error:
        write_new('failure_R2.json', dict(status='head_capture_failed', error=str(error), dispatched=True))
        raise
    write_new('head_capture_R2.json', result)
    print('Head capture saved and exact readback passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--run', action='store_true')
    action.add_argument('--check', action='store_true')
    action.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.worker:
        sys.stdout.buffer.write(encoded(capture()))
    elif args.check:
        check(json.loads((HERE / 'head_capture_R2.json').read_bytes()))
        print('Exact head intervals and fixed-class contrasts reproduced without Torch')
    else:
        run()
