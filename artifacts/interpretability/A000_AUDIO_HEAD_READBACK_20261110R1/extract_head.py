"""Copy the six registered A000 classifier storages without deserializing a model."""

from hashlib import sha256
from math import prod
from pathlib import Path
import json
import os
import pickletools
import re
import subprocess
import sys
import time
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL_SHA = 'e4a3656501b3f3352b3faefdc977114a1ac9330d2023f17f459934ec4dc00376'
JOB_HELPER_SHA = '7cc5f042558541a08b7312ada6f068831e0b32681c9a963105cc3f29dd9dd815'
PARAMETERS = {'classifier.0.weight': [512, 2048], 'classifier.0.bias': [512],
              'classifier.1.weight': [512], 'classifier.1.bias': [512],
              'classifier.4.weight': [4, 512], 'classifier.4.bias': [4]}
WEIGHTS = HERE / 'head_weights_R1.npz'
RECEIPT = HERE / 'head_extraction_R1.json'
CAP = 384 * 1024**2
COOPERATIVE = 40
HANDSHAKE = 'START A000 AUDIO HEAD READBACK ' + PROTOCOL_SHA
KEY_GLOBAL = ('GLOBAL', 'torch._utils _rebuild_tensor_v2')
INT_OPS = {'BININT', 'BININT1', 'BININT2', 'LONG1', 'LONG4'}
PUT_OPS = {'BINPUT', 'LONG_BINPUT'}
GET_OPS = {'BINGET', 'LONG_BINGET'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_path(relative):
    path = (ROOT / relative).resolve(strict=True)
    require(path.relative_to(ROOT).as_posix() == relative, f'Unexpected path alias: {relative}')
    return path


def pinned_small(relative, expected):
    path = source_path(relative)
    require(0 < path.stat().st_size <= 2 * 1024**2, f'Unexpected file size: {relative}')
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, f'Input pin differs: {relative}')
    return raw, dict(path=relative, sha256=expected, bytes=len(raw))


def identity(stat):
    return dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, device=stat.st_dev, file_id=stat.st_ino)


def protocol():
    raw, pin = pinned_small((HERE / 'protocol_R1.json').relative_to(ROOT).as_posix(), PROTOCOL_SHA)
    data = json.loads(raw)
    limits = data['limits']
    require(data['parameters'] == PARAMETERS and limits['checkpoint_materialized_parameter_tensors'] == len(PARAMETERS)
            and limits['max_private_commit_bytes'] >= CAP and limits['max_worker_seconds'] == 45,
            'Extraction limits or parameters differ from registration')
    return data, pin


class TensorOpcodes:
    """Read literal torch storage records; never run pickle GLOBAL or REDUCE."""

    def __init__(self, data):
        decoded = list(pickletools.genops(data))
        require(decoded[0][0].name == 'PROTO' and decoded[0][1] == 2
                and decoded[-1][0].name == 'STOP' and decoded[-1][2] + 1 == len(data)
                and len(decoded) <= 100000, 'Unexpected checkpoint pickle protocol or length')
        self.ops = [(op.name, arg) for op, arg, _ in decoded]
        self.memo = {}
        for i, (op, arg) in enumerate(self.ops):
            if op in PUT_OPS:
                require(arg not in self.memo and i > 0, 'Unexpected pickle memo assignment')
                self.memo[arg] = self.ops[i - 1] if self.ops[i - 1][0] not in PUT_OPS else None
        state, = self.find('state_dict')
        metadata, = self.find('metadata')
        require(state < metadata and self.ops[metadata - 1][0] == 'SETITEMS',
                'Expected one named checkpoint state dictionary')
        self.state_range = range(state + 1, metadata - 1)

    def find(self, name):
        return [i for i, op in enumerate(self.ops) if op == ('BINUNICODE', name)]

    def read(self):
        op, value = self.ops[self.index]
        self.index += 1
        if op in GET_OPS:
            op, value = self.memo[value]
        while self.ops[self.index][0] in PUT_OPS:
            self.index += 1
        return op, value

    def expect(self, name, value=None):
        observed = self.read()
        require(observed == (name, value), f'Expected {name} {value!r}, observed {observed!r}')

    def integer(self):
        name, value = self.read()
        require(name in INT_OPS and type(value) is int, 'Expected literal storage integer')
        return value

    def tuple_shape(self, expected):
        marked = self.ops[self.index][0] == 'MARK'
        if marked:
            self.expect('MARK')
        shape = [self.integer() for _ in expected]
        self.expect('TUPLE' if marked else f'TUPLE{len(expected)}')
        require(shape == expected, f'Tensor shape/stride differs: {shape!r}')

    def storage_key(self, key, shape):
        index, = self.find(key)
        require(index in self.state_range, 'Classifier key is outside checkpoint state')
        self.index = index
        self.expect('BINUNICODE', key)
        self.expect(*KEY_GLOBAL)
        self.expect('MARK')
        self.expect('MARK')
        self.expect('BINUNICODE', 'storage')
        self.expect('GLOBAL', 'torch FloatStorage')
        kind, storage = self.read()
        require(kind == 'BINUNICODE' and re.fullmatch(r'[0-9]+', storage), 'Unexpected tensor storage name')
        self.expect('BINUNICODE', 'cpu')
        require(self.integer() == prod(shape), 'Unexpected tensor storage extent')
        self.expect('TUPLE')
        self.expect('BINPERSID')
        require(self.integer() == 0, 'Unexpected classifier storage offset')
        self.tuple_shape(shape)
        self.tuple_shape([prod(shape[i + 1:]) for i in range(len(shape))])
        self.expect('NEWFALSE')
        self.expect('GLOBAL', 'collections OrderedDict')
        self.expect('EMPTY_TUPLE')
        self.expect('REDUCE')
        self.expect('TUPLE')
        self.expect('REDUCE')
        require(self.index <= self.state_range.stop, 'Classifier metadata crosses state dictionary boundary')
        return storage


def extract_registered(plan, deadline):
    import numpy as np

    def check_time():
        if time.monotonic() >= deadline:
            raise TimeoutError('Selective extraction exceeded cooperative deadline')

    parent = plan['parent']
    path = source_path(parent['checkpoint_path'])
    fit, fit_pin = pinned_small(parent['fit_config_path'], parent['fit_config_sha256'])
    readiness, readiness_pin = pinned_small(parent['parent_readiness_path'], parent['parent_readiness_sha256'])
    _, model_source_pin = pinned_small('src/avemotion/models.py', parent['model_source_sha256'])
    model = json.loads(fit)['model']
    old = json.loads(readiness)
    require(model['variant'] == 'a0' and model['branch'] == 'audio' and model['sample_rate'] == 16000
            and old['run_id'] == parent['run_id'] and old['checkpoint_sha256'] == parent['checkpoint_sha256']
            and old['checkpoint_bytes'] == parent['checkpoint_bytes'] and old['checkpoint_original_stream_sha_verified'] is True,
            'Pinned A000 fit and staged checkpoint evidence differ')
    before = identity(path.stat())
    require(before['bytes'] == parent['checkpoint_bytes'], 'Unexpected parent checkpoint size')
    checkpoint_hash = sha256()
    bytes_hashed = 0
    weights, tensors = {}, {}
    with path.open('rb') as stream:
        require(identity(os.fstat(stream.fileno())) == before, 'Parent changed before opening')
        while block := stream.read(1024**2):
            check_time()
            checkpoint_hash.update(block)
            bytes_hashed += len(block)
        require(bytes_hashed == before['bytes'] and checkpoint_hash.hexdigest() == parent['checkpoint_sha256'],
                'Checkpoint full-stream SHA-256 differs')
        with zipfile.ZipFile(stream) as archive:
            names = archive.namelist()
            require(0 < len(names) <= 2000 and len(names) == len(set(names)), 'Unexpected checkpoint ZIP member list')
            meta, = (name for name in names if re.fullmatch(r'[^/]+/data\.pkl', name))
            prefix = meta.split('/')[0]
            require(all(name.startswith(prefix + '/') for name in names), 'Unexpected checkpoint ZIP prefixes')
            meta_record = archive.getinfo(meta)
            byteorder = archive.getinfo(prefix + '/byteorder')
            require(0 < meta_record.file_size <= 512 * 1024 and meta_record.compress_type == zipfile.ZIP_STORED
                    and byteorder.file_size == 6 and archive.read(byteorder) == b'little',
                    'Unexpected archive metadata size, compression or byte order')
            meta_raw = archive.read(meta_record)
            scanner = TensorOpcodes(meta_raw)
            members = {key: f'{prefix}/data/{scanner.storage_key(key, shape)}' for key, shape in PARAMETERS.items()}
            require(len(set(members.values())) == len(PARAMETERS), 'Selected classifier storages are not distinct')
            for key, shape in PARAMETERS.items():
                check_time()
                storage = archive.getinfo(members[key])
                require(storage.file_size == storage.compress_size == prod(shape) * 4
                        and storage.compress_type == zipfile.ZIP_STORED, f'Unexpected storage size or compression: {key}')
                raw = archive.read(storage)  # ZipExtFile verifies the member's CRC.
                values = np.frombuffer(raw, dtype='<f4').reshape(shape)
                require(np.isfinite(values).all(), f'Nonfinite classifier storage: {key}')
                weights[key] = values
                tensors[key] = dict(shape=shape, dtype='float32', bytes=len(raw), sha256=sha256(raw).hexdigest(),
                                    source_member=storage.filename, source_member_crc32=f'{storage.CRC:08x}')
        require(identity(os.fstat(stream.fileno())) == before and identity(path.stat()) == before,
                'Checkpoint identity changed during extraction')
    check_time()
    with WEIGHTS.open('xb') as target:
        np.savez(target, **weights)
    with np.load(WEIGHTS, allow_pickle=False) as copied:
        require(set(copied.files) == set(weights) and all(copied[key].dtype == np.dtype('<f4')
                and list(copied[key].shape) == record['shape']
                and sha256(copied[key].tobytes()).hexdigest() == record['sha256'] for key, record in tensors.items()),
                'Emitted classifier weights readback differs')
    check_time()
    return dict(status='selective_head_storages_verified', parent_run_id=parent['run_id'],
                parent_checkpoint_path=parent['checkpoint_path'], parent_checkpoint_sha256=checkpoint_hash.hexdigest(),
                checkpoint_identity_before_after=before, checkpoint_full_stream_hash_bytes=bytes_hashed,
                fit_config=fit_pin, parent_readiness=readiness_pin, model_source=model_source_pin,
                checkpoint_pickle_metadata=dict(member=meta, bytes=len(meta_raw), sha256=sha256(meta_raw).hexdigest(),
                                                opcode_protocol=2, archive_members=len(names)),
                weights_npz_path=WEIGHTS.relative_to(ROOT).as_posix(), weights_npz_bytes=WEIGHTS.stat().st_size,
                weights_npz_sha256=sha256(WEIGHTS.read_bytes()).hexdigest(), tensors=tensors,
                parameter_tensors_materialized=len(tensors), materialized_parameter_bytes=sum(r['bytes'] for r in tensors.values()),
                numpy_version=np.__version__)


def worker():
    require(sys.stdin.readline().strip() == HANDSHAKE, 'Memory job start handshake required')
    start = time.monotonic()
    try:
        plan, _ = protocol()
        receipt = extract_registered(plan, start + COOPERATIVE)
    except Exception as error:
        print(json.dumps(dict(status='extraction_failed', error_type=type(error).__name__, error=str(error))), flush=True)
        return 1
    receipt['worker_elapsed_seconds'] = time.monotonic() - start
    print(json.dumps(receipt, allow_nan=False), flush=True)
    return 0


def dispatch():
    require(not WEIGHTS.exists() and not RECEIPT.exists(), 'The registered extraction attempt has already produced output')
    plan, pin = protocol()
    _, job_pin = pinned_small('analysis/interpretability/windows_memory_job.py', JOB_HELPER_SHA)
    sys.path.insert(0, str(ROOT))
    from analysis.interpretability.windows_memory_job import WindowsMemoryJob

    hard = plan['limits']['max_worker_seconds']
    base = Path(sys._base_executable).resolve(strict=True)
    site = source_path('.venv/Lib/site-packages')
    env = dict(os.environ, PYTHONPATH=str(site), PYTHONNOUSERSITE='1', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    proc, observed, released, result = None, None, False, None
    try:
        with WindowsMemoryJob(CAP) as job:
            proc = subprocess.Popen([str(base), '-B', str(Path(__file__).resolve()), '--worker'], cwd=ROOT, env=env,
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding='utf-8')
            job.assign(proc)
            released = True
            stdout, stderr = proc.communicate(HANDSHAKE + '\n', timeout=hard)
            observed = job.observation()
            require(len(stdout) <= 64 * 1024 and len(stderr) <= 64 * 1024, 'Unexpectedly large extraction log')
            result = json.loads(stdout)
            if proc.returncode == 0:
                require(result['status'] == 'selective_head_storages_verified' and result['parameter_tensors_materialized'] == len(PARAMETERS)
                        and WEIGHTS.is_file(), 'Worker result does not reconcile with the head archive')
            else:
                require(result['status'] == 'extraction_failed', 'Failed worker emitted no structured extraction receipt')
    except Exception as error:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        result = dict(status='extraction_failed', error_type=type(error).__name__, error=str(error))
        stderr = ''
    result.update(schema_version=1, protocol_sha256=pin['sha256'], protocol=pin, windows_job_helper=job_pin,
                  windows_job=observed, job_assigned_before_handshake=released, worker_reaped=proc is None or proc.poll() is not None,
                  worker_returncode=proc.returncode if proc else None, worker_stderr=stderr,
                  method='stream_sha256_then_ZIP_STORED_selected_storages_and_literal_pickletools_opcodes',
                  cooperative_deadline_seconds=COOPERATIVE, hard_deadline_seconds=hard, max_private_commit_bytes=CAP,
                  torch_imported=False, torch_load_calls=0, arbitrary_pickle_deserialization_calls=0,
                  backbone_storage_members_materialized=0, backbone_instantiations=0, backbone_forwards=0,
                  classifier_forwards=0, backward_calls=0, validation_tensor_reads=0, gpu_calls=0)
    encoded = json.dumps(result, indent=2, allow_nan=False).encode('utf-8') + b'\n'
    with RECEIPT.open('xb') as target:
        target.write(encoded)
    print(json.dumps(dict(status=result['status'], receipt_sha256=sha256(encoded).hexdigest(),
                          weights_npz_sha256=result.get('weights_npz_sha256'), error=result.get('error'))), flush=True)
    return int(result['status'] != 'selective_head_storages_verified')


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        raise SystemExit(worker())
    if sys.argv[1:] == ['--run']:
        raise SystemExit(dispatch())
    raise SystemExit('Use --run for the registered extraction')
