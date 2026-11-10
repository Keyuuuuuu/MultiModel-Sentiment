"""Pinned existing offline cache; no model import, download or power action."""
import hashlib
import json
import os
from pathlib import Path
import re


CACHE_HOME = '/root/autodl-tmp/ser-cache/huggingface'


def configure_cache_environment(environ=None):
    target = os.environ if environ is None else environ
    expected = dict(HF_HOME=CACHE_HOME, HF_HUB_CACHE=CACHE_HOME+'/hub',
                    HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if any(k in target and target[k] != v for k,v in expected.items()):
        raise ValueError('Unexpected frozen-parent cache environment; reconcile before importing models')
    target.update(expected)
    return expected


def pretrained_cache_preflight(plan, cache_home=CACHE_HOME):
    """Check both fixed snapshot configurations and complete local weight files.

    Parent checkpoint/config SHA256 verification remains in the caller. These
    are presence/structure checks on the already downloaded bootstrap cache,
    not a new download or a claim to rehash every pretrained weight blob.
    """
    home=Path(cache_home).resolve();seen=set();rows=[]
    for pair in plan['parent_bindings']:
        for branch in ('audio','visual'):
            cfg=json.loads((Path(pair[branch]['output_dir'])/'fit/config.json').read_text('utf-8'))['model']
            name=cfg['pretrained_name'];revision=cfg['revision'];key=(name,revision)
            expected='microsoft/wavlm-large' if branch=='audio' else 'openai/clip-vit-base-patch16'
            if name!=expected or not re.fullmatch('[0-9a-f]{40}',revision):
                raise ValueError('Unexpected fixed parent pretrained identity')
            if key in seen:continue
            seen.add(key);snapshot=home/'hub'/('models--'+name.replace('/','--'))/'snapshots'/revision
            def check(relative):
                rel=Path(relative)
                if rel.is_absolute() or len(rel.parts)!=1 or '..' in rel.parts:
                    raise ValueError('Invalid cached weight member')
                p=snapshot/rel
                if not p.is_file() or not p.resolve().is_relative_to(home) or p.stat().st_size<=0:
                    raise ValueError('Pinned offline pretrained cache is missing or escapes its cache directory')
                return p
            config=check('config.json');body=json.loads(config.read_text('utf-8'))
            if body.get('model_type')!=('wavlm' if branch=='audio' else 'clip'):
                raise ValueError('Cached pretrained architecture differs from the fixed parent')
            weights=[]
            for name in ('model.safetensors','model.safetensors.index.json','pytorch_model.bin','pytorch_model.bin.index.json'):
                if not (snapshot/name).is_file():continue
                p=check(name)
                if name.endswith('.index.json'):
                    mapping=json.loads(p.read_text('utf-8')).get('weight_map',{})
                    if not mapping:raise ValueError('Cached pretrained weight index is empty')
                    weights=[check(v) for v in sorted(set(mapping.values()))]
                else:weights=[p]
                break
            if not weights:raise ValueError('Pinned offline pretrained weights are missing')
            rows.append(dict(pretrained_name=cfg['pretrained_name'],revision=revision,snapshot=str(snapshot),
                config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                weights=[dict(name=p.name,bytes=p.stat().st_size) for p in weights]))
    return dict(cache_home=str(home),offline_only=True,snapshots=rows,
                check_scope='config SHA256, architecture and complete selected weight-file presence; no download')
