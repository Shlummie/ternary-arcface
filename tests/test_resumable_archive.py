"""Network-free checks for interrupted-source recovery and corrupt cache guards."""
import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location("resumable_archive",Path(__file__).parents[1]/"scripts/resumable_archive.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Response:
    status_code=206
    def __init__(self,payload,start,stop,size):
        self.payload=payload
        self.headers={"Content-Range":f"bytes {start}-{stop-1}/{size}"}
    def raise_for_status(self): pass
    def __enter__(self): return self
    def __exit__(self,*args): pass
    def iter_content(self,chunk_size): yield self.payload


class Session:
    def __init__(self,payload):
        self.payload=payload
        self.cookies={}
        self.calls=[]
    def get(self,url,headers,**kwargs):
        start,last=map(int,headers["Range"][6:].split("-"))
        self.calls.append((start,last))
        return Response(self.payload[start:last+1],start,last+1,len(self.payload))


def reader(tmp_path,monkeypatch,payload):
    session=Session(payload)
    monkeypatch.setattr(module.requests,"Session",lambda:session)
    result=module.ResumableZip(session,"https://example.invalid/archive",len(payload),tmp_path,"fixture")
    result.BLOCK=32
    return result,session


def test_resume_uses_verified_chunks_without_network(tmp_path,monkeypatch):
    payload=bytes(range(127))
    first,session=reader(tmp_path,monkeypatch,payload)
    first.seek(17)
    assert first.read(83)==payload[17:100]
    assert len(session.calls)==4
    second,session=reader(tmp_path,monkeypatch,payload)
    second.seek(17)
    assert second.read(83)==payload[17:100]
    assert session.calls==[]


def test_changed_source_and_corrupt_cache_are_rejected(tmp_path,monkeypatch):
    payload=bytes(range(127))
    source,_=reader(tmp_path,monkeypatch,payload)
    assert source.read(12)==payload[:12]
    (tmp_path/"000000.chunk").write_bytes(b"x"*32)
    fresh,_=reader(tmp_path,monkeypatch,payload)
    with pytest.raises(ValueError,match="integrity"):
        fresh.read(1)
    with pytest.raises(ValueError,match="different identity"):
        module.ResumableZip(Session(payload),"unused",128,tmp_path,"fixture")


def test_partial_range_is_never_committed(tmp_path,monkeypatch):
    source,session=reader(tmp_path,monkeypatch,bytes(range(127)))
    original=session.get
    def truncated(*args,**kwargs):
        response=original(*args,**kwargs)
        response.payload=response.payload[:-1]
        return response
    monkeypatch.setattr(session,"get",truncated)
    monkeypatch.setattr(module.time,"sleep",lambda seconds:None)
    with pytest.raises(RuntimeError,match="Truncated"):
        source.read(1)
    assert not list(tmp_path.glob("*.chunk"))
    assert len(session.calls)==3
