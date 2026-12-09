"""Fetch only unused CALFW/CPLFW bins from the official CASIA archive."""
import json
import zipfile
from pathlib import Path
import requests
from _bootstrap import ROOT
from download_model import drive_response
from resumable_archive import ResumableZip
from ternary_arcface.utils import new_run,save_json,sha256

FILE_ID="1KxNCrXzln0lal3N4JiYl9cFOIhT78y1l"
SOURCE_URL=f"https://drive.google.com/file/d/{FILE_ID}/view"


def main():
    target=ROOT/"data/benchmarks_casia_fresh"
    if (target/"manifest.json").exists():
        manifest=json.loads((target/"manifest.json").read_text())
        if all(sha256(target/name)==info["sha256"] for name,info in manifest["files"].items()):
            print("Fresh benchmark bins already present; hashes verified")
            return
        raise ValueError("Existing fresh benchmark files changed")
    target.mkdir(parents=True,exist_ok=True)
    run=new_run("fresh_benchmark_download")
    record={"kind":"fresh_benchmark_download","run_id":run.name,"status":"started","results":[],
        "source_url":SOURCE_URL,"source_page":"https://github.com/deepinsight/insightface/blob/1480e705287bc5d59f923b46c260ec6e3e4150f6/recognition/_datasets_/README.md",
        "purpose":"First use of CALFW/CPLFW in this project; evaluation only, never calibration.",
        "protocol_note":"These benchmarks share LFW identities; no identity-disjoint generalization claim.","files":{}}
    save_json(run/"metrics.json",record)
    try:
        session=requests.Session()
        response=drive_response(FILE_ID,session,range_header="bytes=-65557")
        if response.status_code!=206 or not response.headers.get("Content-Range"):
            response.close()
            raise RuntimeError("Official source did not honor bounded range")
        size=int(response.headers["Content-Range"].rsplit("/",1)[1])
        url=response.url
        response.close()
        remote=ResumableZip(session,url,size,ROOT/"data/calibration_source_casia/range_cache",FILE_ID)
        with zipfile.ZipFile(remote) as archive:
            for name in ["calfw.bin","cplfw.bin"]:
                matches=[i for i in archive.infolist() if Path(i.filename).name==name]
                if len(matches)!=1 or not 1<matches[0].file_size<256*1024**2:
                    raise ValueError("Unexpected fresh benchmark archive member")
                info=matches[0]
                destination=target/name
                if destination.exists(): raise FileExistsError("Refusing to overwrite a benchmark bin")
                temporary=target/(name+".part")
                with archive.open(info) as source,temporary.open("wb") as output:
                    for chunk in iter(lambda:source.read(1024*1024),b""): output.write(chunk)
                temporary.replace(destination)
                record["files"][name]={"sha256":sha256(destination),"size_bytes":destination.stat().st_size,
                    "zip_crc32":f"{info.CRC:08x}","archive_member":info.filename,"expected_pairs":6000,"folds":10}
                print(name,record["files"][name],flush=True)
        record.update(status="downloaded",network_bytes_fetched=remote.bytes_fetched,container_size_bytes=size,
            alignment="Official prealigned 112x112 RGB pair bins; shape/fold checks required",container_sha256=None,
            note="Only relevant bounded ranges fetched; publisher checksums unavailable. Observed bin SHA256 and archive CRC lock this exact version.")
        save_json(target/"manifest.json",record)
    except Exception as exc:
        record.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save_json(run/"metrics.json",record)
        save_json(ROOT/"results/evidence"/f"{run.name}.json",record)


if __name__=="__main__": main()
