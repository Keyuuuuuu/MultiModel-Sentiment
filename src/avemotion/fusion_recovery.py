"""Full small-head recovery, distinct from the inference-only best.pt."""
import os
from pathlib import Path
import random
import uuid

import numpy as np
import torch

from .training_recovery import cpu_copy


def atomic_torch_save(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.staged')
    with temporary.open('xb') as stream:
        torch.save(payload, stream)
        stream.flush(); os.fsync(stream.fileno())
    # A failed staged write is retained; the last complete checkpoint survives.
    os.replace(temporary, path)


class FusionRecovery:
    kind = 'cached-fusion-epoch-boundary-v1'

    def __init__(self, model, optimizer, scheduler, scaler, loaders, identity, device):
        if identity['config']['training']['num_workers'] != 0:
            raise ValueError('Exact loader recovery requires zero workers')
        self.model, self.optimizer, self.scheduler, self.scaler = model, optimizer, scheduler, scaler
        self.loaders, self.identity, self.device = loaders, identity, torch.device(device)

    def save(self, path, training_state, run_id):
        ns = np.random.get_state()
        atomic_torch_save(path, dict(kind=self.kind, identity=self.identity, run_id=run_id,
            state_dict=cpu_copy(self.model.state_dict()), optimizer=cpu_copy(self.optimizer.state_dict()),
            scheduler=cpu_copy(self.scheduler.state_dict()), scaler=cpu_copy(self.scaler.state_dict()),
            training_state=cpu_copy(training_state), rng=dict(python=random.getstate(),
                numpy=[ns[0], ns[1].tolist(), int(ns[2]), int(ns[3]), float(ns[4])],
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if self.device.type=='cuda' else [],
                loaders=[loader.generator.get_state() for loader in self.loaders])))

    def restore(self, path, parent_run_id):
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if (payload.get('kind') != self.kind or payload.get('identity') != self.identity
                or payload.get('run_id') != parent_run_id):
            raise ValueError('Resume config/cache/source/runtime/parent identity differs')
        saved = payload['training_state']; history = saved['history']
        if (not history or [r['epoch'] for r in history] != list(range(1, saved['epoch']+1))
                or not 1 <= saved['best_epoch'] <= saved['epoch'] <= self.identity['config']['training']['epochs']
                or saved['stale'] != saved['epoch']-saved['best_epoch']
                or saved['best'] != max(r['val']['uar'] for r in history)
                or saved['best_epoch'] != next(r['epoch'] for r in history if r['val']['uar']==saved['best'])
                or saved['best_val_metrics'] != history[saved['best_epoch']-1]['val']):
            raise ValueError('Resume history/best/early-stop state is inconsistent')
        self.model.load_state_dict(payload['state_dict'], strict=True)
        self.optimizer.load_state_dict(payload['optimizer'])
        self.scheduler.load_state_dict(payload['scheduler'])
        self.scaler.load_state_dict(payload['scaler'])
        rng = payload['rng']; random.setstate(rng['python']); ns = rng['numpy']
        np.random.set_state((ns[0], np.array(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
        torch.set_rng_state(rng['torch'])
        if self.device.type == 'cuda':
            if len(rng['cuda']) != torch.cuda.device_count():
                raise ValueError('CUDA RNG topology changed')
            torch.cuda.set_rng_state_all(rng['cuda'])
        if len(rng['loaders']) != len(self.loaders):
            raise ValueError('Loader RNG topology changed')
        for loader, state in zip(self.loaders, rng['loaders']): loader.generator.set_state(state)
        return saved
