"""Download paired CREMA-D from its pinned official repository, not LFS stubs.

The default is a 30-pair runtime subset. --full downloads all available pairs.
Every media file is verified against its official Git LFS SHA256 and size.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import threading
import time
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parents[1]
KEEPALIVE=False
DIRECT=False
CONNECTIONS=threading.local()

class SessionResponse:
    def __init__(self,response):
        self.response=response;self.status=response.status_code;self.headers=response.headers
    def read(self,size=-1):
        try:return self.response.raw.read(None if size<0 else size,decode_content=True)
        except Exception as error:raise OSError('Download stream read failed') from error
    def __enter__(self):return self
    def __exit__(self,*args):self.response.close()

def request(url,**headers):
    if KEEPALIVE:
        import requests
        if not hasattr(CONNECTIONS,'session'):
            CONNECTIONS.session=requests.Session()
            CONNECTIONS.session.trust_env=not DIRECT
        response=CONNECTIONS.session.get(url,headers={'User-Agent':'avemotion-research/0.1',**headers},stream=True,timeout=(10,30))
        try:response.raise_for_status()
        except Exception:response.close();raise
        return SessionResponse(response)
    return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'avemotion-research/0.1',**headers}),timeout=45)

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def pointer(source,rel):
    if source.get('_pointer_index') is not None:
        return dict(source['_pointer_index'][rel])
    url=f"https://raw.githubusercontent.com/{source['repository']}/{source['revision']}/{rel}"
    for attempt in range(3):
        try:
            with request(url) as r:raw=r.read(2048).decode('ascii')
            break
        except OSError:
            if attempt==2:raise
            time.sleep(attempt+1)
    oid=re.search(r'^oid sha256:([a-f0-9]{64})$',raw,re.M)
    size=re.search(r'^size ([0-9]+)$',raw,re.M)
    if not raw.startswith('version https://git-lfs.github.com/spec/v1') or not oid or not size:
        raise ValueError('Official LFS pointer missing: '+rel)
    return {'path':rel,'sha256':oid[1],'bytes':int(size[1])}

def repository_pointer_index(source, root):
    """Read official ZIP only as LFS metadata; actual media still comes from LFS."""
    path=root/'source_pointer_index.json'
    if path.exists():
        cached=json.loads(path.read_text())
        if cached['revision']!=source['revision']:raise ValueError('Pointer index revision mismatch')
        return cached['files']
    url=f"https://codeload.github.com/{source['repository']}/zip/{source['revision']}"
    with request(url) as response:data=response.read(64*1024**2+1)
    if len(data)>64*1024**2:raise ValueError('Repository metadata ZIP exceeds 64 MiB limit')
    files={}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for entry in archive.infolist():
            rel=entry.filename.partition('/')[2]
            if not re.fullmatch(r'(AudioWAV|VideoFlash)/[0-9]{4}_[A-Z]{3}_[A-Z]{3}_[A-Z]{2}\.(wav|flv)',rel):continue
            if entry.file_size>2048:raise ValueError('Expected LFS pointer metadata: '+rel)
            raw=archive.read(entry).decode('ascii')
            oid=re.search(r'^oid sha256:([a-f0-9]{64})$',raw,re.M)
            size=re.search(r'^size ([0-9]+)$',raw,re.M)
            if not raw.startswith('version https://git-lfs.github.com/spec/v1') or not oid or not size:
                raise ValueError('ZIP entry is not official LFS pointer: '+rel)
            files[rel]={'path':rel,'sha256':oid[1],'bytes':int(size[1])}
    if not files:raise ValueError('No media pointers in official metadata ZIP')
    path.write_text(json.dumps({'revision':source['revision'],'repository':source['repository'],
                               'zip_sha256':hashlib.sha256(data).hexdigest(),'files':files},indent=2))
    return files

def fetch_one(source,root,rel):
    entry=pointer(source,rel);target=root/rel;target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if target.stat().st_size==entry['bytes'] and sha256(target)==entry['sha256']:return entry
        raise ValueError('Existing media differs; use a new directory: '+rel)
    part=target.with_suffix(target.suffix+'.part')
    url=f"https://media.githubusercontent.com/media/{source['repository']}/{source['revision']}/{rel}"
    for attempt in range(3):
        try:
            offset=part.stat().st_size if part.exists() else 0
            with request(url,**({'Range':f'bytes={offset}-'} if offset else {})) as r:
                append=offset>0 and r.status==206 and r.headers.get('Content-Range','').startswith(f'bytes {offset}-')
                with part.open('ab' if append else 'wb') as f:
                    for block in iter(lambda:r.read(256*1024),b''):f.write(block)
            if part.stat().st_size!=entry['bytes'] or sha256(part)!=entry['sha256']:
                part.unlink();raise ValueError('LFS media hash/size mismatch: '+rel)
            part.replace(target);return entry
        except (OSError,ValueError):
            if attempt==2:raise
            time.sleep(attempt+1)

def sample_ids(source,full):
    if not full:
        return [f"{a}_{source['smoke_sentence']}_{c}_{source['smoke_intensity']}" for a in source['smoke_actors'] for c in source['classes']]
    url=f"https://api.github.com/repos/{source['repository']}/git/trees/{source['revision']}?recursive=1"
    with request(url) as r:tree=json.load(r)
    if tree.get('truncated'):raise ValueError('Official repository index is incomplete')
    audio={Path(x['path']).stem for x in tree['tree'] if re.fullmatch(r'AudioWAV/[0-9]{4}_[A-Z]{3}_[A-Z]{3}_[A-Z]{2}\.wav',x['path'])}
    video={Path(x['path']).stem for x in tree['tree'] if re.fullmatch(r'VideoFlash/[0-9]{4}_[A-Z]{3}_[A-Z]{3}_[A-Z]{2}\.flv',x['path'])}
    if not audio or audio!=video:raise ValueError('Audio/video inventory differs; inspect before training')
    return sorted(audio)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True);p.add_argument('--full',action='store_true');p.add_argument('--workers',type=int,default=4)
    p.add_argument('--keepalive',action='store_true');p.add_argument('--direct',action='store_true')
    p.add_argument('--source',default=str(ROOT/'configs/datasets/crema_source.json'))
    args=p.parse_args();source=json.loads(Path(args.source).read_text())
    global KEEPALIVE,DIRECT
    KEEPALIVE,DIRECT=args.keepalive,args.direct
    if DIRECT and not KEEPALIVE:p.error('--direct requires --keepalive')
    if source['repository']!='CheyneyComputerScience/CREMA-D' or not re.fullmatch('[a-f0-9]{40}',source['revision']):raise ValueError('Unexpected dataset source')
    root=Path(args.root).resolve();root.mkdir(parents=True,exist_ok=True)
    if not 1<=args.workers<=32:raise ValueError('workers must be 1..32')
    if shutil.disk_usage(root).free<(10*1024**3 if args.full else 256*1024**2):raise ValueError('Insufficient free space for download')
    if args.full:
        source['_pointer_index']=repository_pointer_index(source,root)
        audio={Path(p).stem for p in source['_pointer_index'] if p.startswith('AudioWAV/')}
        video={Path(p).stem for p in source['_pointer_index'] if p.startswith('VideoFlash/')}
        if not audio or audio!=video:raise ValueError('Cached official audio/video index differs')
        ids=sorted(audio)
    else:ids=sample_ids(source,False)
    receipt_path=root/'download_receipt.json'
    if receipt_path.exists():
        old=json.loads(receipt_path.read_text())
        if old['revision']!=source['revision'] or old['scope']!=('full' if args.full else 'runtime_subset'):
            raise ValueError('Do not mix dataset revisions or subset/full receipts; use a new root')
    files=[f'{folder}/{sid}.{ext}' for sid in ids for folder,ext in [('AudioWAV','wav'),('VideoFlash','flv')]]
    receipt={'repository':source['repository'],'revision':source['revision'],'scope':'full' if args.full else 'runtime_subset',
        'label_source':source['label_source'],'selected_ids':ids,'files':[],'all_verified':False,'created_at':datetime.now(timezone.utc).isoformat()}
    def save_receipt():
        receipt['verified_files']=len(receipt['files'])
        receipt['expected_files']=len(files)
        receipt['updated_at']=datetime.now(timezone.utc).isoformat()
        temporary=receipt_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(receipt,indent=2),encoding='utf8')
        temporary.replace(receipt_path)
    receipt['errors']=[]
    receipt['transport']={'keepalive':KEEPALIVE,'direct':DIRECT,'workers':args.workers}
    save_receipt()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(fetch_one,source,root,rel) for rel in files]
        for future in as_completed(futures):
            try:receipt['files'].append(future.result())
            except Exception as error:
                receipt['errors'].append(str(error))
                print('Download failed:',type(error).__name__,flush=True)
            if len(receipt['files'])%50==0 or len(receipt['files'])==len(files):
                save_receipt()
                print('Verified media',len(receipt['files']),'/',len(files),flush=True)
    receipt['files'].sort(key=lambda r:r['path'])
    save_receipt()
    if receipt['errors']:raise RuntimeError(f"{len(receipt['errors'])} downloads failed; receipt retained, rerun to recover")
    for name in ('README.md','LICENSE.txt'):
        with request(f"https://raw.githubusercontent.com/{source['repository']}/{source['revision']}/{name}") as r:(root/name).write_bytes(r.read(1024*1024))
    receipt['all_verified']=True
    save_receipt()
    print('Verified paired samples:',len(ids),'scope:',receipt['scope'],'bytes:',sum(r['bytes'] for r in receipt['files']),flush=True)

if __name__=='__main__':main()
