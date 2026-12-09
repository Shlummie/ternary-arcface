"""Bounded HTTP-range ZIP reader with durable, hash-checked chunks."""
import concurrent.futures
import hashlib
import io
import json
import threading
import time
import requests


class ResumableZip(io.RawIOBase):
    BLOCK=8*1024*1024

    def __init__(self,session,url,size,cache_dir,identity):
        self.session,self.url,self.size=session,url,size
        self.cache_dir=cache_dir
        cache_dir.mkdir(parents=True,exist_ok=True)
        self.position,self.bytes_fetched=0,0
        self.cache_start,self.cache=-1,b""
        self.lock=threading.Lock()
        self.local=threading.local()
        self.started=time.monotonic()
        metadata={"identity":identity,"size_bytes":size,"block_size":self.BLOCK}
        path=cache_dir/"source.json"
        if path.exists() and json.loads(path.read_text())!=metadata:
            raise ValueError("Cached archive has a different identity or size")
        path.write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.position

    def seek(self,offset,whence=io.SEEK_SET):
        if whence==io.SEEK_CUR: offset+=self.position
        elif whence==io.SEEK_END: offset+=self.size
        if offset<0: raise ValueError("Negative archive position")
        self.position=offset
        return offset

    def _block(self,number):
        start=number*self.BLOCK
        stop=min(start+self.BLOCK,self.size)
        path=self.cache_dir/f"{number:06d}.chunk"
        digest_path=path.with_suffix(".sha256")
        if path.exists() and digest_path.exists():
            payload=path.read_bytes()
            if len(payload)!=stop-start or hashlib.sha256(payload).hexdigest()!=digest_path.read_text().strip():
                raise ValueError(f"Cached chunk {number} failed integrity validation")
            return payload
        if self.url is None:
            raise FileNotFoundError(f"Offline source cache is missing verified chunk {number}")
        if not hasattr(self.local,"session"):
            self.local.session=requests.Session()
            self.local.session.cookies.update(self.session.cookies)
        for attempt in range(3):
            try:
                begun=time.monotonic()
                with self.local.session.get(self.url,headers={"Range":f"bytes={start}-{stop-1}"},stream=True,timeout=(20,15)) as response:
                    response.raise_for_status()
                    if response.status_code!=206 or response.headers.get("Content-Range")!=f"bytes {start}-{stop-1}/{self.size}":
                        raise RuntimeError("Source did not honor the exact bounded range")
                    blocks=[]
                    count=0
                    for block in response.iter_content(64*1024):
                        count+=len(block)
                        if time.monotonic()-begun>60 or count>stop-start:
                            raise RuntimeError("Range exceeded its time or size bound")
                        blocks.append(block)
                    payload=b"".join(blocks)
                if len(payload)!=stop-start:
                    raise RuntimeError("Truncated archive range")
                temporary=path.with_suffix(".part")
                temporary.write_bytes(payload)
                temporary.replace(path)
                digest_path.write_text(hashlib.sha256(payload).hexdigest()+"\n",encoding="ascii")
                with self.lock:
                    self.bytes_fetched+=len(payload)
                return payload
            except (requests.RequestException,RuntimeError):
                if attempt==2: raise
                time.sleep(1)

    def prefetch(self,start,length,workers=4):
        numbers=list(range(start//self.BLOCK,(start+length-1)//self.BLOCK+1))
        completed=0
        last_log=-1
        def cache_block(number):
            self._block(number)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(cache_block,number):number for number in numbers}
            try:
                for future in concurrent.futures.as_completed(futures):
                    future.result()
                    completed+=1
                    progress={"status":"caching_training_member","completed_chunks":completed,"total_chunks":len(numbers),
                              "network_bytes_this_attempt":self.bytes_fetched,"elapsed_seconds":time.monotonic()-self.started}
                    temporary=self.cache_dir/"progress.json.part"
                    temporary.write_text(json.dumps(progress,indent=2)+"\n",encoding="utf-8")
                    temporary.replace(self.cache_dir/"progress.json")
                    interval=completed//8
                    if interval!=last_log or completed==len(numbers):
                        print(f"Cached training archive chunks: {completed}/{len(numbers)} ({self.bytes_fetched/1024**2:.0f} MiB fetched this attempt)",flush=True)
                        last_log=interval
            except BaseException:
                # Do not spend the rest of a failed attempt fetching queued
                # chunks. Already running requests retain their time bounds.
                for future in futures: future.cancel()
                raise

    def read(self,length=-1):
        length=self.size-self.position if length<0 else min(length,self.size-self.position)
        if length<=0: return b""
        if length>256*1024*1024: raise ValueError("Refusing an oversized range read")
        blocks=[]
        while length:
            number=self.position//self.BLOCK
            start=number*self.BLOCK
            if self.cache_start!=start:
                self.cache_start,self.cache=start,self._block(number)
            offset=self.position-start
            count=min(length,len(self.cache)-offset)
            if count<=0: raise ValueError("Invalid cached archive position")
            blocks.append(self.cache[offset:offset+count])
            self.position+=count
            length-=count
        return b"".join(blocks)
