"""Extract verified frozen-parent sequences without training or scoring test.

The public caller validates a registered campaign request before opening media.
This module handles exact parent identity, full eval/no-grad extraction, online
versus quantized-cache logits, per-sample receipts, and bounded resumable work.
"""
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .datasets import EmotionDataset, collate_batch
from .fusion_cache import initialize_cache, seal_index, sha, write_sample
from .models import build_model, masked_mean, masked_stats
from .reporting import logged_output
from .train import autocast_context, check_prepared, environment, load_protocol, to_device

CLASSES = ['ang', 'dis', 'fea', 'hap', 'neu', 'sad']


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.staged')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def ids_digest(ids): return hashlib.sha256(('\n'.join(sorted(ids))+'\n').encode()).hexdigest()


def request_records(plan, manifest, splits, fold, partition, selection=None):
    """Reject test/unregistered-fold requests before checking any media files."""
    if partition not in {'train', 'val', 'test'} or type(fold) is not int or fold not in range(5):
        raise ValueError('Unknown campaign partition/fold')
    if digest_file(manifest) != plan['manifest_sha256'] or digest_file(splits) != plan['split_sha256']:
        raise ValueError('Campaign protocol changed')
    screening_folds = {r['fold'] for r in plan['screening_runs']}
    selection_sha = None
    if partition == 'test' or fold not in screening_folds:
        if selection is None: raise ValueError('A locked validation selection is required before test/confirmation extraction')
        locked = read(selection)
        config_hashes = set(plan['candidate_config_sha256'].values())
        if (locked.get('action') != 'promote_fixed_candidate' or locked.get('selection_uses') != 'validation_only'
                or locked.get('campaign_id') != plan['campaign_id'] or locked.get('policy_sha256') != plan['policy_sha256']
                or locked.get('winner') not in {r['experiment_id'] for r in plan['screening_runs']}
                or locked.get('candidate_config_sha256') not in config_hashes):
            raise ValueError('Selection receipt does not lock a registered validation winner')
        wanted = {r['config_sha256'] for r in plan['screening_runs'] if r['experiment_id'] == locked['winner']}
        if wanted != {locked['candidate_config_sha256']}:
            raise ValueError('Selected configuration hash belongs to another candidate')
        plan_body_hash = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if locked.get('campaign_plan_content_sha256') != plan_body_hash:
            raise ValueError('Selection belongs to another campaign plan')
        selection_sha = digest_file(selection)
    by_id, split, parts = load_protocol(manifest, splits, fold)
    if split['classes'] != CLASSES: raise ValueError('Frozen CREMA-D parent class order changed')
    bindings = [p for p in plan['parent_bindings'] if p['fold'] == fold]
    if len(bindings) != 1: raise ValueError('Exact same-fold parents required')
    binding = bindings[0]
    if (ids_digest(parts[partition]) != binding['sample_ids_sha256'][partition]
            or len(parts[partition]) != binding['sample_counts'][partition]):
        raise ValueError('Requested cohort differs from pinned parent registry')
    return [by_id[s] for s in parts[partition]], binding, selection_sha


def load_frozen_parent(binding, plan, fold, branch, device, model_factory=build_model):
    expected = 'C010' if branch == 'audio' else 'V004'
    if branch not in {'audio', 'visual'} or binding['experiment_id'] != expected or binding['fold'] != fold:
        raise ValueError('Wrong frozen parent branch/fold')
    base = Path(binding['output_dir'])/'fit'
    checkpoint = base/'best.pt'
    if digest_file(checkpoint) != binding['checkpoint_sha256'] or digest_file(base/'config.json') != binding['config_sha256']:
        raise ValueError('Frozen parent checkpoint/config SHA256 changed')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    meta = payload['metadata']; cfg = meta['config']
    if (meta['fold'] != fold or cfg['seed'] != plan['seed'] or meta['classes'] != CLASSES
            or meta['manifest_sha256'] != plan['manifest_sha256'] or meta['split_sha256'] != plan['split_sha256']
            or cfg != read(base/'config.json') or cfg['model']['branch'] != branch
            or cfg['model']['variant'] != ('a0' if branch == 'audio' else 'v1')):
        raise ValueError('Frozen parent metadata/config/protocol differs')
    # Building a temporary model must not advance the later head fit's CPU RNG.
    with torch.random.fork_rng(devices=[]):
        model = model_factory(cfg['model'], len(CLASSES))
    model.load_state_dict(payload['state_dict'], strict=True)
    del payload
    model.requires_grad_(False); model.eval(); model.to(device)
    if any(p.requires_grad for p in model.parameters()) or any(m.training for m in model.modules()):
        raise RuntimeError('Complete frozen-parent eval policy was not applied')
    return model


class PairedEvalDataset(Dataset):
    def __init__(self, records):
        self.audio = EmotionDataset(records, 'audio', training=False)
        self.visual = EmotionDataset(records, 'visual', training=False)

    def __len__(self): return len(self.audio)

    def __getitem__(self, index):
        a, v = self.audio[index], self.visual[index]
        if a['sample_id'] != v['sample_id'] or a['label'] != v['label']:
            raise ValueError('Paired feature source identity differs')
        return a, v


def collate_paired(rows):
    a = collate_batch([r[0] for r in rows]); v = collate_batch([r[1] for r in rows])
    if a['ids'] != v['ids'] or not torch.equal(a['labels'], v['labels']):
        raise ValueError('Paired batches differ in ID/label ordering')
    return a, v


def equivalence_policy(precision, dtype):
    if precision not in {'fp32', 'bf16'} or dtype not in {'float16', 'float32'}:
        raise ValueError('Unsupported frozen feature precision')
    return dict(max_abs_logit_error=0.03125 if precision == 'bf16' else (0.002 if dtype == 'float16' else 1e-6),
                max_abs_probability_error=0.01 if precision == 'bf16' else 0.001,
                require_identical_argmax=True, evaluated_samples='every newly extracted sample')


class CacheEquivalenceError(RuntimeError):
    def __init__(self, diagnostic):
        self.diagnostic = diagnostic
        super().__init__('Online/quantized-cache parent equivalence failed; keep evidence, do not relax tolerance')


def _comparison(online, reconstructed):
    online, reconstructed = online.float(), reconstructed.float()
    finite = torch.isfinite(online).all(-1) & torch.isfinite(reconstructed).all(-1)
    absolute = (online - reconstructed).abs().amax(-1)
    probability = (online.softmax(-1) - reconstructed.softmax(-1)).abs().amax(-1)
    def values(tensor):
        return [float(x) if torch.isfinite(x) else None for x in tensor.cpu()]
    return dict(logit_max_abs=values(absolute), probability_max_abs=values(probability),
        finite=finite.cpu().tolist(), online_argmax=online.argmax(-1).cpu().tolist(),
        cache_argmax=reconstructed.argmax(-1).cpu().tolist())


def storage_sequence(sequence,dtype):
    """An explicit FP32 store preserves FP32/BF16/FP16 tokens exactly.

    Keep the historical FP16 conversion for the registered negative control;
    neither conversion changes the independent head/logit/argmax gate.
    """
    if dtype not in {'float16','float32'} or sequence.dtype not in {torch.float16,torch.bfloat16,torch.float32}:
        raise ValueError('Explicit supported sequence/storage precision required')
    result=sequence.to(torch.float16 if dtype=='float16' else torch.float32).float()
    if dtype=='float32' and not torch.equal(result,sequence.float()):
        raise ValueError('Float32 storage conversion did not preserve the original sequence')
    return result


def encode_batch(audio_model, visual_model, raw, device, precision, dtype):
    a, v = [to_device(b, device) for b in raw]
    np_dtype = np.dtype(dtype)
    # HF WavLM draws LayerDrop probabilities even in eval (the skip is then
    # disabled). Preserve CPU and this device's RNG, including on exceptions.
    rng_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=rng_devices), torch.inference_mode(), autocast_context(device, precision):
        ao, vo = audio_model(a), visual_model(v)
        qa = storage_sequence(ao['sequence'],dtype)
        qv = storage_sequence(vo['sequence'],dtype)
        cached_a = audio_model.classifier(masked_stats(qa, ao['mask']))
        cached_v = visual_model.classifier(masked_mean(qv, vo['mask']))
        # Separate original-dtype and float-pooling reconstructions isolate
        # pooling arithmetic from storage conversion without changing the gate.
        reference_a = audio_model.classifier(masked_stats(ao['sequence'], ao['mask']))
        reference_v = visual_model.classifier(masked_mean(vo['sequence'], vo['mask']))
        float_reference_a = audio_model.classifier(masked_stats(ao['sequence'].float(), ao['mask']))
        float_reference_v = visual_model.classifier(masked_mean(vo['sequence'].float(), vo['mask']))
    policy = equivalence_policy(precision, dtype)
    rows = [dict(sample_id=sid, label=int(a['labels'][i]), modalities={}) for i, sid in enumerate(a['ids'])]
    errors = []; failed = False
    for branch, online, reconstructed, reference, float_reference, sequence in (
            ('audio', ao['logits'], cached_a, reference_a, float_reference_a, ao['sequence']),
            ('visual', vo['logits'], cached_v, reference_v, float_reference_v, vo['sequence'])):
        proof = _comparison(online, reconstructed)
        pre_storage = _comparison(online, float_reference)
        storage_only = _comparison(float_reference, reconstructed)
        original_head = _comparison(online, reference)
        errors.append((proof['logit_max_abs'], proof['probability_max_abs']))
        for i, row in enumerate(rows):
            reasons = []
            if not proof['finite'][i]: reasons.append('nonfinite')
            elif proof['logit_max_abs'][i] > policy['max_abs_logit_error']: reasons.append('logit_error')
            if proof['finite'][i] and proof['probability_max_abs'][i] > policy['max_abs_probability_error']: reasons.append('probability_error')
            if proof['online_argmax'][i] != proof['cache_argmax'][i]: reasons.append('argmax_mismatch')
            failed |= bool(reasons)
            row['modalities'][branch] = dict(reasons=reasons, sequence_dtype=str(sequence.dtype),
                **{k: v[i] for k, v in proof.items()},
                before_storage={k: v[i] for k, v in pre_storage.items()},
                original_head_repeat={k: v[i] for k, v in original_head.items()},
                storage_only={k: v[i] for k, v in storage_only.items()})
    if failed:
        raise CacheEquivalenceError(dict(schema_version=1, precision=precision, storage_dtype=dtype,
            policy=policy, samples=rows, thresholds_relaxed=False, media_payload_included=False))
    times = audio_model._times(ao['sequence'].shape[1], device)
    output = []
    for i, sid in enumerate(a['ids']):
        am, vm = ao['mask'][i], vo['mask'][i]
        output.append(dict(sample_id=sid, label=int(a['labels'][i]),
            audio_sequence=qa[i, am].cpu().numpy().astype(np_dtype), audio_times_s=times[am].float().cpu().numpy(),
            visual_sequence=qv[i, vm].cpu().numpy().astype(np_dtype), visual_times_s=v['frame_times_s'][i, vm].float().cpu().numpy(),
            equivalence=dict(audio_logit_max_abs=errors[0][0][i], visual_logit_max_abs=errors[1][0][i],
                audio_probability_max_abs=errors[0][1][i], visual_probability_max_abs=errors[1][1][i], argmax_mismatches=0)))
    return output


def make_contract(plan, binding, partition, dtype, dimensions, selection_sha):
    parent_keys = ('experiment_id', 'run_id', 'checkpoint_sha256', 'archive_manifest_sha256')
    return dict(schema_version=1, fold=binding['fold'], partition=partition, seed=plan['seed'],
        manifest_sha256=plan['manifest_sha256'], split_sha256=plan['split_sha256'],
        audio_parent={k:binding['audio'][k] for k in parent_keys},
        visual_parent={k:binding['visual'][k] for k in parent_keys}, audio_dim=dimensions[0], visual_dim=dimensions[1],
        dtype=dtype, preprocessing='reviewed_v2_eval_no_augmentation_frozen_parents',
        locked_selection_sha256=selection_sha if partition == 'test' else None)


def _resume_records(directory, contract, expected, policy):
    path = directory/'samples.jsonl'; rows = []
    if not path.exists(): return rows
    for line in path.read_text('utf-8').splitlines():
        r = json.loads(line)
        if r['sample_id'] not in expected or r['label'] != expected[r['sample_id']]['label']:
            raise ValueError('Partial cache journal has an unknown sample/label')
        # Reuse the same immutable file/contract acceptance as a complete cache,
        # without publishing its incomplete subset as a complete index.
        if (r['contract_sha256'] != sha(directory/'contract.json')
                or r['file'] != hashlib.sha256(r['sample_id'].encode()).hexdigest()+'.npz'
                or sha(directory/r['file']) != r['sha256'] or (directory/r['file']).stat().st_size != r['bytes']
                or r['equivalence']['argmax_mismatches'] != 0):
            raise ValueError('Partial cache journal evidence changed')
        for prefix in ('audio', 'visual'):
            for suffix, threshold in [('logit_max_abs', policy['max_abs_logit_error']),
                                      ('probability_max_abs', policy['max_abs_probability_error'])]:
                value = r['equivalence'][prefix+'_'+suffix]
                if not np.isfinite(value) or not 0 <= value <= threshold:
                    raise ValueError('Partial cache equivalence proof violates its fixed policy')
        with np.load(directory/r['file'], allow_pickle=False) as data:
            if str(data['sample_id']) != r['sample_id'] or int(data['label']) != r['label']:
                raise ValueError('Partial cache payload identity changed')
        rows.append(r)
    if len({r['sample_id'] for r in rows}) != len(rows): raise ValueError('Duplicate partial cache receipt')
    return rows


def extract(plan, manifest, splits, fold, partition, directory, device='cuda', precision='bf16',
            dtype='float16', batch_size=8, workers=0, selection=None, dimensions=(1024, 256),
            max_seconds=3600, model_factory=build_model):
    if type(batch_size) is not int or batch_size < 1 or type(workers) is not int or workers not in (0, 2):
        raise ValueError('Bounded positive batch / workers 0 or 2 required')
    if not np.isfinite(max_seconds) or max_seconds <= 0: raise ValueError('Finite extraction time allowance required')
    records, binding, selected = request_records(plan, manifest, splits, fold, partition, selection)
    contract = make_contract(plan, binding, partition, dtype, dimensions, selected)
    directory = Path(directory); initialize_cache(directory, contract)
    policy = dict(precision=precision, equivalence=equivalence_policy(precision, dtype),
        extraction_source_sha256=digest_file(__file__), dataset_source_sha256=digest_file(Path(__file__).with_name('datasets.py')))
    policy_path = directory/'extraction_policy.json'
    if policy_path.exists() and read(policy_path) != policy: raise ValueError('Partial cache extraction policy/source changed')
    if not policy_path.exists(): write_json(policy_path, policy)
    expected = {r['sample_id']:r for r in records}
    receipts = _resume_records(directory, contract, expected, policy['equivalence'])
    done = {r['sample_id'] for r in receipts}; remaining = [r for r in records if r['sample_id'] not in done]
    complete = directory/'extraction_receipt.json'
    if complete.exists():
        seal_index(directory, contract, receipts, list(expected))
        saved = read(complete)
        if (saved['index_sha256'] != sha(directory/'index.json') or saved['contract_sha256'] != sha(directory/'contract.json')
                or saved['status'] != 'complete' or saved['samples'] != len(expected)
                or saved['all_samples_online_cache_equivalent'] is not True or saved['test_scores_computed'] is not False):
            raise ValueError('Completed extraction receipt changed')
        return saved
    attempt = directory/'attempts'/('A'+uuid.uuid4().hex[:12]); attempt.mkdir(parents=True)
    started = time.perf_counter(); device = torch.device(device)
    status = dict(status='running', partition=partition, fold=fold, started_at=datetime.now(timezone.utc).isoformat(),
        resumed_samples=len(receipts), requested_samples=len(records), batch_size=batch_size, workers=workers,
        device=str(device), precision=precision, max_seconds=max_seconds, test_scores_computed=False)
    write_json(attempt/'status.json', status)
    with logged_output(attempt/'run.log'):
        print(json.dumps({'event':'frozen_feature_extraction_start', **status}), flush=True)
        try:
            # Media verification is restricted to missing requested records.
            check_prepared(remaining)
            a = load_frozen_parent(binding['audio'], plan, fold, 'audio', device, model_factory)
            v = load_frozen_parent(binding['visual'], plan, fold, 'visual', device, model_factory)
            actual_dims = (a.backbone.config.hidden_size, v.temporal.output_dim)
            if tuple(dimensions) != actual_dims: raise ValueError('Actual frozen parent feature widths differ from contract')
            loader = DataLoader(PairedEvalDataset(remaining), batch_size=batch_size, shuffle=False,
                num_workers=workers, collate_fn=collate_paired, generator=torch.Generator().manual_seed(plan['seed']),
                pin_memory=device.type=='cuda')
            with (directory/'samples.jsonl').open('a', encoding='utf-8', buffering=1) as journal:
                for raw in loader:
                    if time.perf_counter()-started >= max_seconds: raise TimeoutError('Feature extraction allowance reached; completed samples preserved')
                    for item in encode_batch(a, v, raw, device, precision, dtype):
                        proof = item.pop('equivalence')
                        entry = write_sample(directory, contract, **item)
                        entry['equivalence'] = proof
                        journal.write(json.dumps(entry, allow_nan=False)+'\n'); journal.flush()
                        receipts.append(entry)
                    os.fsync(journal.fileno())
                    write_json(attempt/'progress.json', dict(completed=len(receipts), total=len(records), elapsed_seconds=time.perf_counter()-started))
                    print(json.dumps(dict(event='frozen_cache_progress', completed=len(receipts), total=len(records))), flush=True)
            if any(p.grad is not None or p.requires_grad for model in (a,v) for p in model.parameters()):
                raise RuntimeError('Frozen parent unexpectedly participated in optimization')
            del a, v; gc.collect()
            if device.type == 'cuda': torch.cuda.empty_cache()
            seal_index(directory, contract, receipts, list(expected))
            result = dict(status='complete', fold=fold, partition=partition, samples=len(receipts),
                contract_sha256=sha(directory/'contract.json'), index_sha256=sha(directory/'index.json'),
                extraction_policy_sha256=sha(policy_path), cache_payload_bytes=sum(r['bytes'] for r in receipts),
                all_samples_online_cache_equivalent=True, test_scores_computed=False,
                precision=precision, storage_dtype=dtype, environment=environment(),
                finished_at=datetime.now(timezone.utc).isoformat(), attempt_seconds=time.perf_counter()-started)
            write_json(complete, result); status['status']='complete'
            print(json.dumps(dict(event='frozen_feature_extraction_complete', samples=len(receipts))), flush=True)
            return result
        except BaseException as error:
            status.update(status='failed', error=f'{type(error).__name__}: {error}')
            if isinstance(error, CacheEquivalenceError):
                write_json(attempt/'equivalence_failure.json', error.diagnostic)
                print(json.dumps(dict(event='frozen_cache_equivalence_failure', **error.diagnostic), allow_nan=False), flush=True)
            raise
        finally:
            status.update(finished_at=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter()-started)
            write_json(attempt/'status.json', status)


def select_inference_execution(rows):
    safe = [r for r in rows if r['status'] == 'ok' and r['samples_per_second'] > 0
            and (r['total_cuda_bytes'] == 0 or r['peak_reserved_bytes'] <= .8*r['total_cuda_bytes'])]
    if not safe: raise RuntimeError('No bounded train-only frozen extraction shape passed')
    chosen = min(safe, key=lambda r:(r['batch_size'],r['workers']))
    for row in sorted(safe,key=lambda r:(r['batch_size'],r['workers'])):
        if row['samples_per_second'] > 1.05*chosen['samples_per_second']: chosen = row
    return {k:chosen[k] for k in ('batch_size','workers','samples_per_second','peak_reserved_bytes')}


def probe_extraction(plan, manifest, splits, fold, output, device='cuda', precision='bf16',
                     dtype='float16', candidates=((4,0),(8,0),(16,0),(8,2)), sample_limit=96,
                     max_seconds=240, model_factory=build_model):
    """Finite train-only inference probe; no weights, optimizer or cache to reuse."""
    if (type(sample_limit) is not int or not 4 <= sample_limit <= 96 or not np.isfinite(max_seconds)
            or not 0 < max_seconds <= 240 or len(candidates) > 4 or not candidates
            or len(set(candidates)) != len(candidates)
            or any(type(b) is not int or b not in (2,4,8,16) or w not in (0,2) for b,w in candidates)):
        raise ValueError('A finite registered train-only extraction probe is required')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if (output/'probe.json').exists(): raise FileExistsError('Keep the original extraction probe receipt')
    records,binding,_=request_records(plan,manifest,splits,fold,'train')
    records=records[:sample_limit]
    report=dict(kind='train_only_frozen_parent_inference_probe',fold=fold,partition='train',
        campaign_id=plan['campaign_id'],
        campaign_plan_content_sha256=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        manifest_sha256=plan['manifest_sha256'],split_sha256=plan['split_sha256'],
        audio_checkpoint_sha256=binding['audio']['checkpoint_sha256'],
        visual_checkpoint_sha256=binding['visual']['checkpoint_sha256'],
        extraction_source_sha256=digest_file(__file__),device=str(device),
        sample_ids_sha256=ids_digest([r['sample_id'] for r in records]),samples=len(records),
        precision=precision,storage_dtype=dtype,test_media_read=False,test_scores_computed=False,
        max_seconds=max_seconds,candidates=[],status='running',selected=None,
        policy='One warmup batch; remaining examples timed; <=80% CUDA reserved memory; prefer smaller shape unless >5% throughput gain.')
    started=time.perf_counter();device=torch.device(device)
    with logged_output(output/'run.log'):
        try:
            check_prepared(records)
            a=load_frozen_parent(binding['audio'],plan,fold,'audio',device,model_factory)
            v=load_frozen_parent(binding['visual'],plan,fold,'visual',device,model_factory)
            total=torch.cuda.get_device_properties(device).total_memory if device.type=='cuda' else 0
            for size,workers in candidates:
                if time.perf_counter()-started >= max_seconds: break
                row=dict(batch_size=size,workers=workers,status='running',total_cuda_bytes=total,
                         peak_reserved_bytes=0,samples_per_second=0.)
                if len(records)<=size:
                    row.update(status='skipped',reason='Insufficient examples after warmup')
                    report['candidates'].append(row);continue
                if workers:
                    # Avoid multiplying 16-frame float32 queues beyond /dev/shm.
                    if not Path('/dev/shm').is_dir():
                        row.update(status='skipped',reason='Shared-memory capacity unavailable')
                        report['candidates'].append(row);continue
                    stat=os.statvfs('/dev/shm');available=stat.f_bavail*stat.f_frsize
                    if size*16*3*224*224*4*workers*2 > .5*available:
                        row.update(status='skipped',reason='Conservative paired-loader shared-memory budget')
                        report['candidates'].append(row);continue
                loader=iterator=None
                try:
                    loader=DataLoader(PairedEvalDataset(records),batch_size=size,shuffle=False,
                        num_workers=workers,collate_fn=collate_paired,pin_memory=device.type=='cuda',
                        generator=torch.Generator().manual_seed(plan['seed']))
                    iterator=iter(loader)
                    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
                    encode_batch(a,v,next(iterator),device,precision,dtype)
                    if device.type=='cuda':torch.cuda.synchronize(device)
                    measured=time.perf_counter();seen=0
                    for raw in iterator:
                        if time.perf_counter()-started >= max_seconds:raise TimeoutError('Train-only probe deadline')
                        encode_batch(a,v,raw,device,precision,dtype);seen+=len(raw[0]['ids'])
                    if device.type=='cuda':torch.cuda.synchronize(device)
                    elapsed=time.perf_counter()-measured
                    row.update(status='ok',measured_samples=seen,measured_seconds=elapsed,
                        samples_per_second=seen/elapsed,
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else 0)
                except torch.OutOfMemoryError as error:
                    row.update(status='oom',error=str(error))
                except TimeoutError as error:
                    row.update(status='timed_out',error=str(error))
                finally:
                    del iterator,loader;gc.collect()
                    if device.type=='cuda':torch.cuda.empty_cache()
                    report['candidates'].append(row)
                    write_json(output/'probe_progress.json',report)
                    print(json.dumps(dict(event='train_only_feature_probe',**row)),flush=True)
            report['selected']=select_inference_execution(report['candidates'])
            report['status']='complete'
            del a,v;gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
        except BaseException as error:
            report.update(status='failed',error=f'{type(error).__name__}: {error}')
            if isinstance(error, CacheEquivalenceError):
                write_json(output/'equivalence_failure.json',error.diagnostic)
                print(json.dumps(dict(event='frozen_cache_equivalence_failure',**error.diagnostic),allow_nan=False),flush=True)
            raise
        finally:
            report.update(elapsed_seconds=time.perf_counter()-started,
                          finished_at=datetime.now(timezone.utc).isoformat())
            write_json(output/'probe.json',report)
    return report
