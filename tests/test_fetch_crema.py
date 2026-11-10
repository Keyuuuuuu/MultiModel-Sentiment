"""The downloader must reject stubs/corruption and preserve existing media."""
import hashlib
import importlib.util
import io
import zipfile
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('crema_fetch_test',Path(__file__).parents[1]/'scripts/fetch_crema.py')
fetch=importlib.util.module_from_spec(spec);spec.loader.exec_module(fetch)
SOURCE={'repository':'CheyneyComputerScience/CREMA-D','revision':'a'*40}
DATA=b'RIFF verified dataset bytes'
POINTER=('version https://git-lfs.github.com/spec/v1\noid sha256:'+hashlib.sha256(DATA).hexdigest()+'\nsize '+str(len(DATA))+'\n').encode()

class Response(io.BytesIO):
    def __init__(self,data,status=200,headers=None):super().__init__(data);self.status=status;self.headers=headers or {}

def test_corrupt_media_is_not_published(tmp_path,monkeypatch):
    monkeypatch.setattr(fetch,'request',lambda url,**kw:Response(POINTER if 'raw.githubusercontent' in url else b'wrong bytes'))
    monkeypatch.setattr(fetch.time,'sleep',lambda _:None)
    with pytest.raises(ValueError,match='hash/size'):fetch.fetch_one(SOURCE,tmp_path,'AudioWAV/1001_DFA_ANG_XX.wav')
    assert not (tmp_path/'AudioWAV/1001_DFA_ANG_XX.wav').exists()

def test_existing_media_is_never_overwritten(tmp_path,monkeypatch):
    p=tmp_path/'AudioWAV/1001_DFA_ANG_XX.wav';p.parent.mkdir();p.write_bytes(b'existing user file')
    monkeypatch.setattr(fetch,'request',lambda url,**kw:Response(POINTER))
    with pytest.raises(ValueError,match='Existing media differs'):fetch.fetch_one(SOURCE,tmp_path,p.relative_to(tmp_path).as_posix())
    assert p.read_bytes()==b'existing user file'

def test_resumed_media_requires_full_digest(tmp_path,monkeypatch):
    rel='AudioWAV/1001_DFA_ANG_XX.wav';p=tmp_path/rel;p.parent.mkdir();p.with_suffix('.wav.part').write_bytes(DATA[:5])
    def network(url,**headers):
        if 'raw.githubusercontent' in url:return Response(POINTER)
        assert headers=={'Range':'bytes=5-'}
        return Response(DATA[5:],206,{'Content-Range':f'bytes 5-{len(DATA)-1}/{len(DATA)}'})
    monkeypatch.setattr(fetch,'request',network)
    result=fetch.fetch_one(SOURCE,tmp_path,rel)
    assert p.read_bytes()==DATA and result['sha256']==hashlib.sha256(DATA).hexdigest()

def test_zip_stub_is_not_accepted_as_media_pointer(monkeypatch):
    monkeypatch.setattr(fetch,'request',lambda url,**kw:Response(b'RIFF not a Git LFS pointer'))
    with pytest.raises(ValueError,match='pointer missing'):fetch.pointer(SOURCE,'AudioWAV/1001_DFA_ANG_XX.wav')

def test_official_zip_used_only_for_pointer_metadata(tmp_path,monkeypatch):
    stream=io.BytesIO()
    rel='AudioWAV/1001_DFA_ANG_XX.wav'
    with zipfile.ZipFile(stream,'w') as archive:archive.writestr('CREMA-D-revision/'+rel,POINTER)
    monkeypatch.setattr(fetch,'request',lambda url,**kw:Response(stream.getvalue()))
    index=fetch.repository_pointer_index(SOURCE,tmp_path)
    assert index[rel]['sha256']==hashlib.sha256(DATA).hexdigest()
    assert not (tmp_path/rel).exists()
    assert fetch.pointer(dict(SOURCE,_pointer_index=index),rel)['bytes']==len(DATA)

def test_keepalive_reuses_session_with_tls_defaults_and_no_proxy(monkeypatch):
    import requests
    sessions=[]
    class Reply:
        status_code=200;headers={}
        def __init__(self):self.raw=type('Raw',(),{'read':lambda _,size,decode_content:DATA})()
        def raise_for_status(self):pass
        def close(self):pass
    class Session:
        def __init__(self):self.calls=[];self.trust_env=True;sessions.append(self)
        def get(self,url,**kw):self.calls.append(kw);return Reply()
    monkeypatch.setattr(requests,'Session',Session)
    monkeypatch.setattr(fetch,'CONNECTIONS',type('Local',(),{})())
    monkeypatch.setattr(fetch,'KEEPALIVE',True);monkeypatch.setattr(fetch,'DIRECT',True)
    for _ in range(2):
        with fetch.request('https://media.githubusercontent.com/test') as response:assert response.read()==DATA
    assert len(sessions)==1 and len(sessions[0].calls)==2
    assert sessions[0].trust_env is False
    assert all('verify' not in call for call in sessions[0].calls)
