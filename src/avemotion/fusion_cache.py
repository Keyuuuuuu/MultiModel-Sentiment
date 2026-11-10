"""Immutable per-sample sequence cache, shared by registered fusion families.

Feature payloads are rebuildable data caches, never source-code cloud artifacts.
The caller binds records to the reviewed manifest and verifies actual parent
checkpoint files before extraction; this module verifies the resulting cache.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import uuid

import numpy as np
import torch
from torch.utils.data import Dataset


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _hash(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def validate_contract(contract):
    required = {'schema_version','fold','partition','seed','manifest_sha256','split_sha256',
                'audio_parent','visual_parent','audio_dim','visual_dim','dtype','preprocessing',
                'locked_selection_sha256'}
    if set(contract) != required or contract['schema_version'] != 1:
        raise ValueError('Explicit immutable cache contract required')
    if type(contract['fold']) is not int or contract['fold'] not in range(5) or contract['seed'] != 2026:
        raise ValueError('Unknown campaign fold/seed')
    if contract['partition'] not in {'train','val','test'} or contract['dtype'] not in {'float16','float32'}:
        raise ValueError('Unknown partition/cache precision')
    if contract['partition']=='test' and not _hash(contract['locked_selection_sha256']):
        raise ValueError('Test feature extraction requires a locked selection receipt')
    if contract['partition']!='test' and contract['locked_selection_sha256'] is not None:
        raise ValueError('Screening cache must not imply a test decision')
    for key in ('manifest_sha256','split_sha256'):
        if not _hash(contract[key]): raise ValueError('Missing protocol digest')
    for key,eid in [('audio_parent','C010'),('visual_parent','V004')]:
        p=contract[key]
        if set(p)!={'experiment_id','run_id','checkpoint_sha256','archive_manifest_sha256'} or p['experiment_id']!=eid or not re.fullmatch(r'R\d{8}-[0-9a-f]{8}',p['run_id']):
            raise ValueError('Cache parent identity differs from registered branch')
        if not all(_hash(p[k]) for k in ('checkpoint_sha256','archive_manifest_sha256')):
            raise ValueError('Exact parent checkpoint/verified archive hashes required')
    if any(type(contract[k]) is not int or contract[k]<1 for k in ('audio_dim','visual_dim')):
        raise ValueError('Invalid cached feature widths')
    if contract['preprocessing']!='reviewed_v2_eval_no_augmentation_frozen_parents':
        raise ValueError('Cache preprocessing must be fixed before comparison')


def initialize_cache(directory, contract):
    validate_contract(contract)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    target=directory/'contract.json'
    if target.exists():
        if json.loads(target.read_text('utf-8'))!=contract: raise ValueError('Existing cache belongs to a different immutable contract')
    else:
        with target.open('x',encoding='utf-8') as stream:
            stream.write(json.dumps(contract,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    return sha(target)


def write_sample(directory, contract, sample_id, label, audio_sequence, audio_times_s,
                 visual_sequence, visual_times_s):
    contract_sha=initialize_cache(directory,contract)
    if not re.fullmatch('[A-Za-z0-9_-]+',sample_id) or type(label) is not int or label not in range(6):
        raise ValueError('Canonical sample identity/label required')
    arrays={}
    for name,sequence,times in [('audio',audio_sequence,audio_times_s),('visual',visual_sequence,visual_times_s)]:
        values=np.asarray(sequence);seconds=np.asarray(times,dtype=np.float32)
        if values.ndim!=2 or values.shape[1]!=contract[name+'_dim'] or len(values)<1 or seconds.shape!=(len(values),):
            raise ValueError('Only valid unpadded parent tokens may be stored')
        if not np.isfinite(values).all() or not np.isfinite(seconds).all() or (np.diff(seconds)<0).any():
            raise ValueError('Invalid observed features/timestamps')
        values=values.astype(contract['dtype'])
        if not np.isfinite(values).all(): raise ValueError('Cache dtype overflow')
        arrays[name+'_sequence']=values;arrays[name+'_times_s']=seconds
    arrays['label']=np.asarray(label,dtype=np.int64)
    arrays['sample_id']=np.asarray(sample_id)
    name=hashlib.sha256(sample_id.encode()).hexdigest()+'.npz'
    path=Path(directory)/name
    if path.exists():
        with np.load(path,allow_pickle=False) as old:
            if set(old.files)!=set(arrays) or any(not np.array_equal(old[k],v) for k,v in arrays.items()):
                raise ValueError('Existing cached sample changed; never overwrite it')
    else:
        # Unique failed temporary files remain as evidence and cannot block a
        # later attempt. A hard-link publication never replaces an old sample.
        tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.staged')
        with tmp.open('xb') as stream:
            np.savez(stream,**arrays);stream.flush();os.fsync(stream.fileno())
        try:
            os.link(tmp,path)
        except FileExistsError:
            with np.load(path,allow_pickle=False) as old:
                if set(old.files)!=set(arrays) or any(not np.array_equal(old[k],v) for k,v in arrays.items()):
                    raise ValueError('Another writer published different cached data; preserve both attempts')
        tmp.unlink()  # This exact attempt's duplicate, after validated publication.
    return dict(sample_id=sample_id,label=label,file=name,sha256=sha(path),bytes=path.stat().st_size,contract_sha256=contract_sha)


def seal_index(directory, contract, records, expected_ids):
    contract_sha=initialize_cache(directory,contract)
    ids=[r['sample_id'] for r in records]
    if len(ids)!=len(set(ids)) or set(ids)!=set(expected_ids) or len(expected_ids)!=len(set(expected_ids)):
        raise ValueError('Cache cohort must exactly cover the fixed manifest partition')
    for r in records:
        p=Path(directory)/r['file']
        if (r['file']!=hashlib.sha256(r['sample_id'].encode()).hexdigest()+'.npz'
                or r['contract_sha256']!=contract_sha or p.stat().st_size!=r['bytes'] or sha(p)!=r['sha256']):
            raise ValueError('Cache sample receipt/hash differs')
    index=dict(contract_sha256=contract_sha,records=sorted(records,key=lambda r:r['sample_id']))
    path=Path(directory)/'index.json'
    if path.exists() and json.loads(path.read_text('utf-8'))!=index:
        raise ValueError('A sealed cache index cannot change')
    if not path.exists(): path.write_text(json.dumps(index,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    return index


class CachedFusionDataset(Dataset):
    def __init__(self, directory, contract, expected_ids):
        self.directory=Path(directory);self.contract=contract
        wanted=initialize_cache(directory,contract)
        index=json.loads((self.directory/'index.json').read_text('utf-8'))
        if index['contract_sha256']!=wanted: raise ValueError('Cache header drift')
        self.records=index['records']
        seal_index(directory,contract,self.records,expected_ids)

    def __len__(self): return len(self.records)

    def __getitem__(self,index):
        r=self.records[index];path=self.directory/r['file']
        if sha(path)!=r['sha256']: raise ValueError('Cached feature payload changed')
        with np.load(path,allow_pickle=False) as data:
            if int(data['label'])!=r['label'] or str(data['sample_id'])!=r['sample_id']:
                raise ValueError('Cache sample identity/label drift')
            result={'sample_id':r['sample_id'],'label':r['label']}
            for prefix in ('audio','visual'):
                for field in ('sequence','times_s'):
                    key=prefix+'_'+field;result[key]=torch.from_numpy(np.array(data[key],dtype=np.float32,copy=True))
            return result


def collate_fusion(batch):
    if not batch: raise ValueError('Empty feature batch')
    output=dict(ids=[r['sample_id'] for r in batch],labels=torch.tensor([r['label'] for r in batch],dtype=torch.long))
    for prefix in ('audio','visual'):
        key=prefix+'_sequence';lengths=torch.tensor([len(r[key]) for r in batch]);maximum=int(lengths.max())
        values=torch.zeros(len(batch),maximum,batch[0][key].shape[-1]);times=torch.zeros(len(batch),maximum)
        for i,r in enumerate(batch):
            values[i,:lengths[i]]=r[key];times[i,:lengths[i]]=r[prefix+'_times_s']
        output[key]=values;output[prefix+'_mask']=torch.arange(maximum)[None]<lengths[:,None]
        output[prefix+'_times_s']=times
    return output
