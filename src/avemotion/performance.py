"""Train-only bounded throughput probe; no scores or reusable trained weights."""
import copy
import gc
import os
from pathlib import Path
import statistics
import time

import torch


def select_execution(rows):
    valid = [r for r in rows if r.get('status') == 'ok' and r['peak_reserved_bytes'] <= .8*r['total_cuda_bytes']]
    if not valid:
        raise RuntimeError('No safe execution shape passed the train-only probe')
    # Prefer smaller batches unless the larger shape gives at least 5% throughput.
    chosen = min(valid, key=lambda r: (r['batch_size'], r['num_workers']))
    for row in sorted(valid, key=lambda r: (r['batch_size'], r['num_workers'])):
        if row['samples_per_second'] > chosen['samples_per_second']*1.05:
            chosen = row
    return chosen


def probe(config, manifest, splits, fold, out):
    from . import train as runner
    from .models import build_model
    out = Path(out); out.mkdir(parents=True)
    device = torch.device('cuda')
    by_id, split, parts = runner.load_protocol(manifest, splits, fold)
    records = [by_id[s] for s in parts['train'][:96]]
    runner.check_prepared(records)
    rows, started = [], time.perf_counter()
    total = torch.cuda.get_device_properties(device).total_memory
    shm = os.statvfs('/dev/shm')
    available_shm = shm.f_bavail*shm.f_frsize
    candidates = [(8, 0), (8, 4), (16, 4), (32, 4)]
    for batch_size, requested_workers in candidates:
        if time.perf_counter()-started > 240:
            break
        workers = requested_workers
        # DataLoader sends float32 normalized images through shared memory.
        queued_bytes = batch_size*16*3*224*224*4*workers*2
        if queued_bytes > .7*available_shm:
            workers = 0
        if any(r['batch_size'] == batch_size and r['num_workers'] == workers for r in rows):
            continue
        cfg = copy.deepcopy(config)
        t = cfg['training']
        t.update(batch_size=batch_size, accumulation_steps=32//batch_size, num_workers=workers,
                 persistent_workers=bool(workers), prefetch_factor=2)
        row = dict(batch_size=batch_size, num_workers=workers, accumulation_steps=32//batch_size,
                   total_cuda_bytes=total, available_shm_bytes=available_shm)
        model = optimizer = loader = iterator = None
        try:
            runner.seed_everything(cfg['seed'])
            model = build_model(cfg['model'], len(split['classes'])).to(device)
            optimizer = torch.optim.AdamW(model.optimizer_groups(t['backbone_lr'], t['head_lr'],
                                                               t['layer_mix_lr'], t['weight_decay']))
            loader = runner.make_loader(records, 'visual', t, True, cfg['seed'])
            iterator = iter(loader)
            model.train(); torch.cuda.reset_peak_memory_stats(device)
            timings, data_wait, transfers, compute = [], [], [], []
            for update in range(3):  # one warmup, two measured effective batches
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize(); update_start = time.perf_counter()
                wait = transfer = calculation = 0.
                profile = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                          torch.profiler.ProfilerActivity.CUDA], profile_memory=True) if update == 0 and not rows else None
                if profile: profile.__enter__()
                for _ in range(t['accumulation_steps']):
                    start = time.perf_counter(); raw = next(iterator)
                    wait += time.perf_counter()-start
                    start = time.perf_counter(); batch = runner.to_device(raw, device)
                    torch.cuda.synchronize(); transfer += time.perf_counter()-start
                    start = time.perf_counter()
                    with runner.autocast_context(device, t['precision']):
                        logits = model(batch)['logits']
                        loss = torch.nn.functional.cross_entropy(logits.float(), batch['labels'],
                                    reduction='sum', label_smoothing=t['label_smoothing'])/32
                    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite probe loss')
                    loss.backward(); torch.cuda.synchronize()
                    calculation += time.perf_counter()-start
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                if update == 0:
                    from avemotion.models import _clip_encoder_layers

                    layers = _clip_encoder_layers(model.backbone)
                    if any(p.grad is not None for layer in layers[:-2] for p in layer.parameters()):
                        raise RuntimeError('Frozen prefix unexpectedly received gradients')
                    for layer in layers[-2:]:
                        if not any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in layer.parameters()):
                            raise RuntimeError('Trainable CLIP block has no finite nonzero gradient')
                optimizer.step(); torch.cuda.synchronize()
                duration = time.perf_counter()-update_start
                if profile:
                    profile.__exit__(None, None, None)
                    (out/'operator_profile.txt').write_text(profile.key_averages().table(sort_by='self_cuda_time_total', row_limit=40))
                if update:
                    timings.append(duration); data_wait.append(wait); transfers.append(transfer); compute.append(calculation)
            row.update(status='ok', samples_per_second=64/sum(timings), step_median_seconds=statistics.median(timings),
                       step_max_seconds=max(timings), effective_step_seconds=timings,
                       data_wait_seconds=data_wait, h2d_seconds=transfers, forward_backward_seconds=compute,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        except torch.OutOfMemoryError:
            row.update(status='oom')
        finally:
            del iterator, loader, optimizer, model
            gc.collect(); torch.cuda.empty_cache()
        rows.append(row)
        runner.write_json(out/'candidates.json', rows)
        print(__import__('json').dumps({'event': 'throughput_candidate', **row}), flush=True)
    chosen = select_execution(rows)
    selected = copy.deepcopy(config)
    selected['training'].update({k: chosen[k] for k in ('batch_size', 'accumulation_steps', 'num_workers')})
    selected['training'].update(persistent_workers=bool(chosen['num_workers']), prefetch_factor=2)
    estimate = (len(parts['train'])+len(parts['val']))/chosen['samples_per_second']*config['training']['epochs']
    receipt = dict(source_partition='train only; first 96 IDs; no val/test media',
                   source_ids=[r['sample_id'] for r in records], candidates=rows, chosen=chosen,
                   probe_seconds=time.perf_counter()-started, rough_30_epoch_seconds=estimate,
                   optimizer_and_rng_discarded=True, formal_training_reinitializes=True,
                   timing_note='Two measured effective batches per candidate; exploratory throughput, not stable latency quantiles')
    runner.write_json(out/'performance_receipt.json', receipt)
    runner.write_json(out/'selected_config.json', selected)
    if estimate > 7200:
        raise RuntimeError('Train-only throughput projects beyond the planned two-hour fit budget; retained diagnostics')
    return selected
