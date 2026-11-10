"""Immutable retry ancestry for the fixed screening cohort; no training/I/O APIs."""
import copy
import hashlib
import json
from pathlib import Path
import re


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def resolve_runs(plan,plan_sha256,registry=None,registry_sha256=None):
    original=plan['screening_runs'];rows=copy.deepcopy(original)
    if registry is not None:
        if registry_sha256 is None or digest(registry)!=registry_sha256:
            raise ValueError('Exact immutable retry registry SHA256 required')
        extra=json.loads(Path(registry).read_text('utf-8'))
        if extra['campaign_id']!=plan['campaign_id'] or extra['campaign_plan_sha256']!=plan_sha256:
            raise ValueError('Retry registry belongs to another campaign')
        rows+=extra['runs']
    ids=[r['id'] for r in rows]
    if len(ids)!=len(set(ids)) or len({r['output_dir'] for r in rows})!=len(rows):
        raise ValueError('Every attempt needs a unique ID and output directory')
    by_id={r['id']:r for r in rows};roots={r['id'] for r in original};children={}
    for row in rows:
        if not re.fullmatch(r'R\d{8}-[0-9a-f]{8}',row['id']):raise ValueError('Invalid run ID')
        if row['id'] in roots:continue
        # Confirmation runs are separately registered after selection; they do
        # not replace screening roots or authorize extra screening trials.
        if row['stage']!='screening_train_val_only':continue
        parent=by_id.get(row.get('retry_of'))
        if parent is None or parent['id']==row['id']:
            raise ValueError('Retry needs a distinct registered parent')
        for key in ('experiment_id','config_sha256','fold','seed','stage','test_enabled'):
            if parent[key]!=row[key]:raise ValueError('Retry must preserve recipe/fold/stage')
        if row['test_enabled'] is not False or not re.fullmatch('[0-9a-f]{64}',row.get('resume_sha256','')):
            raise ValueError('Screening retry requires an exact epoch-recovery digest')
        children.setdefault(parent['id'],[]).append(row['id'])
    if any(len(v)>1 for v in children.values()):
        raise ValueError('Multiple retry branches are ambiguous; never select a lucky attempt')
    result={};covered=set()
    for root in original:
        path=[root['id']]
        while path[-1] in children:
            nxt=children[path[-1]][0]
            if nxt in path:raise ValueError('Cyclic recovery ancestry')
            path.append(nxt)
            if len(path)>3:raise ValueError('At most two bounded recovery attempts per root')
        covered.update(path)
        result[root['id']]=dict(spec=by_id[path[-1]],ancestry=path)
    screening={r['id'] for r in rows if r['stage']=='screening_train_val_only'}
    if covered!=screening:raise ValueError('Unrooted/cyclic screening retry cannot be admitted')
    return result


def retry_spec(parent,new_id,resume_sha256,registered_at):
    if not re.fullmatch(r'R\d{8}-[0-9a-f]{8}',new_id) or new_id==parent['id']:
        raise ValueError('New unique recovery identity required')
    if not re.fullmatch('[0-9a-f]{64}',resume_sha256):raise ValueError('Full epoch resume SHA256 required')
    out=Path(parent['output_dir'])
    if out.name!=parent['id']:raise ValueError('Registered output must end in the run ID')
    result=copy.deepcopy(parent)
    result.update(id=new_id,output_dir=str(out.parent/new_id).replace('\\','/'),retry_of=parent['id'],
                  resume_sha256=resume_sha256,recovery_registered_at=registered_at,
                  status='registered_not_submitted')
    return result
