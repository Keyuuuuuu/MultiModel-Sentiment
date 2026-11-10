"""Import-after-Job bootstrap for a source-pinned, array-only case reader."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys

ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))

def main(path):
    request_path=Path(path).resolve()
    if request_path.stat().st_size>262144:raise ValueError('Bounded readback request required')
    request_sha256=sha(request_path);r=read(request_path)
    if (r['kind']!='endpoint_cohort_array_readback' or not request_path.is_relative_to(ROOT/'artifacts/interpretability')
            or r['maximum_process_commit_bytes']!=1073741824 or r['maximum_worker_seconds']!=60):
        raise ValueError('Exact finite array-readback request required')
    for rel,pin in r['source_sha256'].items():
        if (not isinstance(rel,str) or PurePosixPath(rel).is_absolute() or '..' in PurePosixPath(rel).parts
                or ':' in rel or '\\' in rel):raise ValueError('Closed relative source path required')
        p=ROOT/rel
        if not p.resolve().is_relative_to(ROOT.resolve()) or p.is_symlink() or sha(p)!=pin:
            raise ValueError('Pinned readback/bootstrap source differs before imports')
    raw=sys.stdin.buffer.readline(8193)
    if len(raw)>8192 or not raw.endswith(b'\n'):raise ValueError('Bounded complete handshake required')
    h=json.loads(raw)
    nonce=os.environ.get('ENDPOINT_ARRAY_READBACK_NONCE')
    if (not isinstance(nonce,str) or len(nonce)!=64 or any(c not in '0123456789abcdef' for c in nonce)
            or h['kind']!='endpoint_cohort_array_readback' or h['request_sha256']!=request_sha256
            or sha(request_path)!=request_sha256
            or h['worker_pid']!=os.getpid() or h['supervisor_pid']!=os.getppid()
            or h['nonce']!=nonce
            or h['maximum_process_commit_bytes']!=1073741824):
        raise ValueError('Exact readback PID/nonce/import-before-work handshake differs')
    target=Path(r['output_verdict']).resolve()
    if (not target.is_relative_to(ROOT/'artifacts/interpretability') or target.exists()
            or target.is_relative_to(Path(r['case_directory']).resolve())):
        raise ValueError('New verdict outside the sealed case required')
    sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    from importlib.machinery import PathFinder
    for name in ['numpy','torch']:
        spec=PathFinder.find_spec(name)
        expected=ROOT/'.venv/Lib/site-packages'/name/'__init__.py'
        if spec is None or Path(spec.origin).resolve()!=expected.resolve():
            raise ValueError('Controlled readback dependency origin differs')
    from analysis.interpretability.endpoint_cohort_case_readback import verify_endpoint_cohort_case
    result=verify_endpoint_cohort_case(r['case_directory'],expected_manifest_sha256=r['case_manifest_sha256'],
        expected_request_sha256=r['case_request_sha256'],queue_path=r['queue_path'],
        registration_directory=r['registration_directory'],cohort_directory=r['cohort_directory'])
    if sha(request_path)!=request_sha256:raise ValueError('Readback request drift during verification')
    with target.open('x',encoding='utf-8') as f:json.dump(result['verdict'],f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(result['verdict'],ensure_ascii=False))

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--worker':main(sys.argv[2])
    else:raise SystemExit('Finite readback worker handshake only')
