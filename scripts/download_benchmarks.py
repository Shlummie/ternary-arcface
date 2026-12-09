"""Extract only verification bins from the official MS1MV2 archive using HTTP ranges.

The 13 GB training archive is not downloaded. No training images are extracted.
HTTP 206 and Content-Range are required; no full-download fallback is allowed.
"""
from pathlib import Path
import argparse
import io
import json
import re
import time
import zipfile
import requests
import shutil
from download_model import ROOT, drive_response, sha256

SOURCE_URL = "https://drive.google.com/file/d/1SXS4-Am3bsKSK615qbYdbA_FMVh3sAvR/view"
SOURCES = {"ms1mv2": "1SXS4-Am3bsKSK615qbYdbA_FMVh3sAvR",
           "ms1mv3": "1JgmzL9OLTqDAZE86pBgETtSQL4USKTFy",
           "casia": "1KxNCrXzln0lal3N4JiYl9cFOIhT78y1l"}
REQUIRED = {"lfw.bin": 6000, "cfp_fp.bin": 7000, "agedb_30.bin": 6000}


class RemoteZip(io.RawIOBase):
    def __init__(self, session, url, size):
        self.session, self.url, self.size = session, url, size
        self.position, self.bytes_fetched = 0, 0
        self.cache_start, self.cache = -1, b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_CUR:
            offset += self.position
        elif whence == io.SEEK_END:
            offset += self.size
        if offset < 0:
            raise ValueError("Negative archive position")
        self.position = offset
        return offset

    def read(self, length=-1):
        length = self.size - self.position if length < 0 else min(length, self.size - self.position)
        if length <= 0:
            return b""
        if length > 256 * 1024 * 1024:
            raise ValueError("Refusing an oversized range read")
        start, end = self.position, self.position + length
        if not (self.cache_start <= start and end <= self.cache_start + len(self.cache)):
            read_end = min(self.size, max(end, start + 8 * 1024 * 1024))
            for attempt in range(3):
                try:
                    with self.session.get(self.url, headers={"Range": f"bytes={start}-{read_end-1}"}, timeout=(30,120)) as response:
                        response.raise_for_status()
                        expected = f"bytes {start}-{read_end-1}/{self.size}"
                        if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                            raise RuntimeError("Server did not honor a bounded byte range")
                        content = response.content
                    if len(content) != read_end - start:
                        raise RuntimeError("Truncated archive range")
                    self.cache_start, self.cache = start, content
                    self.bytes_fetched += len(content)
                    break
                except requests.RequestException:
                    if attempt == 2:
                        raise
                    time.sleep(1)
        result = self.cache[start-self.cache_start:end-self.cache_start]
        self.position = end
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",choices=list(SOURCES),default="ms1mv2",help="Official container supplying evaluation files; does not change the recognition model")
    parser.add_argument("--local-dir",type=Path,help="Import lfw.bin, cfp_fp.bin and agedb_30.bin from a local directory")
    parser.add_argument("--source-url",help="Provenance URL for a manually obtained copy")
    parser.add_argument("--output-dir",type=Path,default=None,help="Use a fresh directory to preserve an older benchmark version; default data/benchmarks_ms1mv2")
    args = parser.parse_args()
    source_url = args.source_url or f"https://drive.google.com/file/d/{SOURCES[args.source]}/view"
    target = ROOT / (args.output_dir or f"data/benchmarks_{args.source}")
    target.mkdir(parents=True, exist_ok=True)
    evidence = ROOT / "results/evidence/benchmark_download.json"
    evidence.parent.mkdir(parents=True, exist_ok=True)
    record = {"source_url": source_url, "container_dataset":args.source,"source_page": "https://github.com/deepinsight/insightface/tree/1480e705287bc5d59f923b46c260ec6e3e4150f6/recognition/_datasets_",
              "alignment": f"Official InsightFace {args.source} bundle verification bins; 112x112 size/fold order must pass loader checks",
              "container_sha256": None, "note": "Full training container not fetched; each extracted bin has SHA256 and ZIP CRC verification."}
    try:
        if (target / "manifest.json").exists():
            existing = json.loads((target / "manifest.json").read_text())
            if existing.get("source_url") != source_url:
                raise ValueError("Existing directory contains a different benchmark source; choose a fresh --output-dir")
            if all((target / name).exists() and sha256(target / name) == existing["files"][name]["sha256"] for name in REQUIRED):
                print("Benchmarks already present and hashes verified")
                return
        if args.local_dir:
            files = {}
            for name,pairs in REQUIRED.items():
                source = args.local_dir/name
                if source.resolve() != (target/name).resolve():
                    shutil.copyfile(source,target/name)
                files[name] = {"sha256":sha256(target/name),"size_bytes":(target/name).stat().st_size,"expected_pairs":pairs,"folds":10}
            record.update(status="imported_local",files=files,container_sha256=None,note="Manual local import; original source and protocol must be inspected before baseline gate passes")
            (target / "manifest.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
            return
        session = requests.Session()
        response = drive_response(SOURCES[args.source], session, range_header="bytes=-65557")
        if response.status_code!=206 or not response.headers.get("Content-Range"):
            response.close()
            raise RuntimeError("Official server did not honor a bounded confirmation range; refusing a full training download")
        size, url = int(response.headers["Content-Range"].rsplit("/",1)[1]), response.url
        response.close()
        remote = RemoteZip(session, url, size)
        record.update(container_size_bytes=size,confirmation_request="HTTP Range bytes=-65557")
        files = {}
        with zipfile.ZipFile(remote) as archive:
            print("Official archive entries:", archive.namelist(), flush=True)
            for name, pairs in REQUIRED.items():
                matches = [n for n in archive.namelist() if Path(n).name == name]
                if len(matches) != 1:
                    raise RuntimeError(f"Expected one {name}, found {matches}")
                member = matches[0]
                info = archive.getinfo(member)
                if info.file_size > 512 * 1024 * 1024:
                    raise RuntimeError(f"Unexpectedly large verification file: {name}")
                temp = target / f"{name}.part"
                with archive.open(member) as source, temp.open("wb") as output:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        output.write(chunk)
                temp.replace(target / name)
                files[name] = {"sha256": sha256(target / name), "size_bytes": info.file_size,
                               "zip_crc32": f"{info.CRC:08x}", "archive_member": member,
                               "expected_pairs": pairs, "folds": 10}
                print(name, files[name], flush=True)
        record.update(status="downloaded", network_bytes_fetched=remote.bytes_fetched, files=files)
        (target / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    except Exception as exc:
        record.update(status="blocked", error=f"{type(exc).__name__}: {exc}",
                      missing_files=[str(target / name) for name in REQUIRED if not (target / name).exists()])
        raise
    finally:
        evidence.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        attempt = evidence.parent / f"benchmark_download_{args.source}_{int(time.time())}.json"
        attempt.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
