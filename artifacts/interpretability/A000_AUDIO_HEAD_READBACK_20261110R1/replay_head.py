"""Run the actual A000 pooling/classifier on the ten saved train-case sequences."""

import ast
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SITE = ROOT / '.venv/Lib/site-packages'
PROTOCOL_SHA = 'e4a3656501b3f3352b3faefdc977114a1ac9330d2023f17f459934ec4dc00376'
EXTRACTION_SHA = 'd622f784e7b0f89186e73c46d0c1816f9aac147dfefd8fe66fe4577ac27afa7f'
HANDSHAKE = 'registered_A000_saved_sequence_head_once_v1'
OUTPUT = HERE / 'head_readback_R1.json'
MAX_CAPTURE = 128 * 1024


def sha(raw):
    return sha256(raw).hexdigest()


def pinned(path, digest, size=None):
    if not path.resolve(strict=True).is_relative_to(ROOT):
        raise ValueError(f'Outside project scope: {path}')
    raw = path.read_bytes()
    if sha(raw) != digest or (size is not None and len(raw) != size):
        raise ValueError(f'Input identity differs: {path}')
    return raw


def raw_pin(path, raw):
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=sha(raw))


def member(pin):
    return pinned(ROOT / pin['path'], pin['sha256'], pin['bytes'])


def read_protocol():
    return json.loads(pinned(HERE / 'protocol_R1.json', PROTOCOL_SHA))


def load_head(protocol, source, weights, torch):
    expected = {'_check_mask', 'masked_mean', 'masked_stats', '_classifier'}
    tree = ast.parse(source)
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in expected]
    assert {node.name for node in definitions} == expected
    scope = dict(torch=torch, nn=torch.nn, Tensor=torch.Tensor)
    exec(compile(ast.Module(body=definitions, type_ignores=[]), '<frozen-A000-head-source>', 'exec'), scope)
    with torch.device('meta'):
        head = scope['_classifier'](2048, 4, .2)
    assert [(type(item).__name__) for item in head] == ['Linear', 'LayerNorm', 'GELU', 'Dropout', 'Linear']
    assert head[1].eps == protocol['classifier']['layer_norm_epsilon'] and head[2].approximate == 'none'
    head.load_state_dict({name.removeprefix('classifier.'): torch.from_numpy(array) for name, array in weights.items()},
                         strict=True, assign=True)
    return scope['masked_stats'], head.eval()


def read_weights(protocol, np):
    receipt_path = HERE / 'head_extraction_R1.json'
    receipt_raw = pinned(receipt_path, EXTRACTION_SHA)
    receipt = json.loads(receipt_raw)
    assert receipt['protocol_sha256'] == PROTOCOL_SHA and receipt['parent_checkpoint_sha256'] == protocol['parent']['checkpoint_sha256']
    assert receipt['parameter_tensors_materialized'] == 6 and receipt['backbone_storage_members_materialized'] == 0
    path = HERE / 'head_weights_R1.npz'
    raw = pinned(path, receipt['weights_npz_sha256'])
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        assert set(archive.files) == set(protocol['parameters']) == set(receipt['tensors'])
        weights = {name: archive[name] for name in archive.files}
    for name, array in weights.items():
        assert list(array.shape) == protocol['parameters'][name] and array.dtype == np.dtype('<f4')
        assert np.isfinite(array).all() and sha(array.tobytes()) == receipt['tensors'][name]['sha256']
    return weights, raw_pin(path, raw), raw_pin(receipt_path, receipt_raw)


def read_saved(condition, target, np):
    obs = json.loads(member(condition['observation']))
    assert obs['condition'] == condition['path'] and obs['npz_sha256'] == condition['npz']['sha256']
    assert obs['fixed_target_index'] == target['target_index'] and obs['fixed_target_class'] == target['target_class']
    keys = ('sequence', 'mask', 'logits', 'module_02')
    with np.load(BytesIO(member(condition['npz'])), allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in keys}
    for key in keys:
        array = arrays[key]
        saved = obs['tensor_records'][key]
        assert list(array.shape) == saved['shape'] and sha(array.tobytes()) == saved['sha256']
    seq, mask, logits, module = (arrays[k] for k in keys)
    assert seq.shape == (1, 149, 1024) and seq.dtype == np.float32 and np.isfinite(seq).all()
    assert mask.shape == seq.shape[:2] and mask.dtype == np.bool_ and mask.all()
    assert logits.shape == (1, 4) and logits.dtype == np.float32 and np.isfinite(logits).all()
    assert logits.tobytes() == module.tobytes() and logits[0].tolist() == obs['logits']
    return seq, mask, logits[0].tolist()


def split_contrast(corners):
    original, mean, std, edited = (corners[name] for name in ('original', 'replaced_mean', 'replaced_std', 'edited'))
    mean_component = .5 * ((original - mean) + (std - edited))
    std_component = .5 * ((original - std) + (mean - edited))
    delta = original - edited
    return mean_component, std_component, delta, delta - (mean_component + std_component)


def replay(protocol, ledger):
    import numpy as np
    import torch

    started = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.set_default_dtype(torch.float32)
    parent = protocol['parent']
    config_path = ROOT / parent['fit_config_path']
    config_raw = pinned(config_path, parent['fit_config_sha256'])
    config = json.loads(config_raw)['model']
    assert config['variant'] == 'a0' and config['dropout'] == .2 and config['sample_rate'] == 16000
    weights, weight_pin, extract_pin = read_weights(protocol, np)
    tolerance = protocol['replay_tolerance']
    output = []
    for target in protocol['cases']:
        path = ROOT / target['layer_time_path']
        raw = pinned(path, target['layer_time_sha256'])
        prior = json.loads(raw)
        assert prior['case_id'] == target['case_id'] and prior['parent_run_id'] == parent['run_id']
        assert prior['checkpoint_sha256'] == parent['checkpoint_sha256']
        source = prior['source_inputs']['frozen_model_source']
        assert source['sha256'] == parent['model_source_sha256']
        assert [c['path'] for c in prior['conditions']] == protocol['conditions']
        if not output:
            pool, head = load_head(protocol, member(source), weights, torch)

        def forward(vector):
            if ledger['primary_head_forwards'] >= protocol['limits']['primary_head_forwards']:
                raise RuntimeError('Primary head call bound reached')
            ledger['primary_head_forwards'] += 1
            result = head(vector)[0]
            assert result.shape == (4,) and result.dtype == torch.float32 and torch.isfinite(result).all()
            return result.tolist()

        observations, pooled, scores = [], {}, {}
        with torch.inference_mode():
            for condition in prior['conditions']:
                seq, mask, saved = read_saved(condition, target, np)
                name = condition['path']
                vector = pool(torch.from_numpy(seq), torch.from_numpy(mask))
                assert vector.shape == (1, 2048) and vector.dtype == torch.float32 and torch.isfinite(vector).all()
                model_logits = forward(vector)
                errors = [abs(actual - expected) for actual, expected in zip(model_logits, saved, strict=True)]
                assert all(error <= tolerance['absolute'] + tolerance['relative'] * abs(expected)
                           for error, expected in zip(errors, saved, strict=True)), (target['case_id'], name, errors)
                values = vector.numpy()
                observations.append(dict(path=name, npz=condition['npz'], observation=condition['observation'],
                    saved_logits=saved, replayed_logits=model_logits, max_abs_error=max(errors),
                    pooled_sha256=sha(values.tobytes()), mean_sha256=sha(values[0, :1024].tobytes()),
                    std_sha256=sha(values[0, 1024:].tobytes())))
                pooled[name], scores[name] = vector, model_logits
            assert torch.equal(pooled['identity'], pooled['original']) and scores['identity'] == scores['original']
            observed = {row['path']: row['saved_logits'][target['target_index']] for row in observations}
            groups = []
            idx = target['target_index']
            mean0, std0 = pooled['original'].split(1024, dim=1)
            for role in protocol['group_comparison']['roles']:
                mean1, std1 = pooled[role].split(1024, dim=1)
                mean_only = forward(torch.cat((mean1, std0), dim=1))[idx]
                std_only = forward(torch.cat((mean0, std1), dim=1))[idx]
                corners = dict(original=scores['original'][idx], replaced_mean=mean_only, replaced_std=std_only, edited=scores[role][idx])
                mean_component, std_component, drop, residual = split_contrast(corners)
                assert abs(residual) <= protocol['group_comparison']['absolute_additivity_tolerance']
                groups.append(dict(path=role, corners=corners, observed_saved_logit_drop=observed['original'] - observed[role],
                    replayed_logit_drop=drop, mean_component=mean_component, std_component=std_component, residual=residual))
        output.append(dict(case_id=target['case_id'], sample_id=prior['sample_id'], target_index=target['target_index'],
            target_class=target['target_class'], conditions=observations, groups=groups, layer_time=raw_pin(path, raw), model_source=source))
    assert ledger['primary_head_forwards'] == protocol['limits']['primary_head_forwards']
    return dict(schema_version=1, work_package=protocol['work_package'], protocol_sha256=PROTOCOL_SHA,
        parent_run_id=parent['run_id'], checkpoint_sha256=parent['checkpoint_sha256'], classes=protocol['classes'],
        cases=output, parameters=weight_pin, extraction_receipt=extract_pin, parent_config=raw_pin(config_path, config_raw),
        summary=dict(ordinary_conditions=10, saved_logit_values_checked=40, hybrid_head_forwards=12,
            comparisons=6, max_saved_logit_absolute_error=max(row['max_abs_error'] for case in output for row in case['conditions']),
            max_additivity_residual=max(abs(row['residual']) for case in output for row in case['groups'])),
        cpu_runtime=dict(torch_version=torch.__version__, numpy_version=np.__version__, threads=torch.get_num_threads(),
            interop_threads=torch.get_num_interop_threads(), mkldnn_enabled=torch.backends.mkldnn.enabled, worker_seconds=time.monotonic()-started),
        **ledger, backbone_forwards=0, backward_calls=0, gpu_calls=0, validation_tensor_reads=0,
        physical_lip_synchrony_verified=False, trained_visual_parent_bound=False, scope=protocol['group_comparison']['scope'])


def write_once(path, value):
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    with path.open('xb') as stream:
        stream.write(raw)
    assert path.read_bytes() == raw
    return sha(raw)


def dispatch(protocol):
    sys.path.insert(0, str(ROOT))
    from analysis.interpretability.windows_memory_job import WindowsMemoryJob
    from analysis.interpretability.endpoint_cohort_cpu_scope import probe

    failure = HERE / 'head_readback_failure_R1.json'
    if OUTPUT.exists() or failure.exists():
        raise FileExistsError('This head replay has already dispatched')
    budget = protocol['limits']
    resources = probe(HERE)
    assert not resources['errors'] and min(resources['physical_available_bytes'], resources['system_commit_headroom_bytes']) >= budget['max_private_commit_bytes']
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT), str(SITE))), PYTHONNOUSERSITE='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    process = None
    try:
        with WindowsMemoryJob(budget['max_private_commit_bytes']) as job:
            process = subprocess.Popen([str(Path(sys._base_executable)), '-B', str(Path(__file__).resolve()), '--child'],
                cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding='utf-8')
            job.assign(process)
            stdout, stderr = process.communicate(HANDSHAKE + '\n', timeout=budget['max_worker_seconds'])
            if len(stdout) > MAX_CAPTURE or len(stderr) > MAX_CAPTURE or process.returncode:
                raise RuntimeError(f'Head worker did not complete: {stderr[:3000]}')
            result = json.loads(stdout)
            result.update(process=dict(worker_reaped=True, job_assigned_before_handshake=True, job=job.observation(),
                                       hard_seconds=budget['max_worker_seconds'], resource_check=resources))
            digest = write_once(OUTPUT, result)
    except Exception as error:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        write_once(failure, dict(protocol_sha256=PROTOCOL_SHA, error_type=type(error).__name__, reason=str(error)))
        raise
    print(json.dumps(dict(sha256=digest, **result['summary'])))


if __name__ == '__main__':
    protocol = read_protocol()
    if sys.argv[1:] == ['--run']:
        dispatch(protocol)
    elif sys.argv[1:] == ['--child']:
        if sys.stdin.readline().strip() != HANDSHAKE:
            raise RuntimeError('Missing registered head worker handshake')
        print(json.dumps(replay(protocol, {'primary_head_forwards': 0}), allow_nan=False), flush=True)
    else:
        raise SystemExit('Use --run to execute the new bounded head replay.')
