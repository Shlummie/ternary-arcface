"""Sample separate CASIA training records while streaming one compressed member.

Only a fixed seeded subset is retained. No verification bin is a calibration
source. Streaming the complete member verifies its ZIP CRC and SHA256.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time
import struct
import zipfile
import requests
import numpy as np
from _bootstrap import ROOT
from download_model import drive_response
from resumable_archive import ResumableZip
from ternary_arcface.data.recordio import unpack_image_record
from ternary_arcface.data.verification import decode_rgb
from ternary_arcface.quant.calibration import benchmark_fingerprints,pixel_hash
from ternary_arcface.utils import sha256,save_json,new_run

FILE_ID="1KxNCrXzln0lal3N4JiYl9cFOIhT78y1l"
SOURCE_URL=f"https://drive.google.com/file/d/{FILE_ID}/view"
SOURCE_PAGE="https://github.com/deepinsight/insightface/blob/1480e705287bc5d59f923b46c260ec6e3e4150f6/recognition/_datasets_/README.md"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-faces",type=int,default=128)
    parser.add_argument("--heldout-faces",type=int,default=64)
    parser.add_argument("--seed",type=int,default=20260930)
    parser.add_argument("--output",type=Path,default=ROOT/"data/casia_calibration_128_64")
    parser.add_argument("--offline",action="store_true",help="Use only the existing hash-checked archive ranges")
    parser.add_argument("--exclude-heldout",type=Path,action="append",default=[],help="Prior sample manifest whose heldout labels and content must be excluded")
    args=parser.parse_args()
    if not 2<=args.train_faces<=4096 or not 2<=args.heldout_faces<=512:
        raise ValueError("Use a modest calibration/heldout face count")
    output=ROOT/args.output
    if output.exists() and any(output.iterdir()):
        manifest=output/"manifest.json"
        if manifest.exists():
            existing=json.loads(manifest.read_text())
            if existing["seed"]!=args.seed or existing["train_count"]!=args.train_faces or existing["heldout_count"]!=args.heldout_faces:
                raise ValueError("Existing calibration selection has different settings")
            expected_exclusions={sha256(ROOT/path) for path in args.exclude_heldout}
            saved_exclusions={r["manifest_sha256"] for r in existing["selection"].get("prior_heldout_exclusions",[])}
            if expected_exclusions!=saved_exclusions:
                raise ValueError("Existing calibration selection has different prior heldout exclusions")
            if all(sha256(output/row["file"])==row["encoded_sha256"] for row in existing["images"]):
                print("Calibration faces already present; all hashes verified")
                return
        raise FileExistsError("Refusing to overwrite calibration source data")
    run=new_run("calibration_download")
    record={"kind":"calibration_download","run_id":run.name,"status":"started","results":[],"source_url":SOURCE_URL,"source_page":SOURCE_PAGE,"seed":args.seed}
    save_json(run/"metrics.json",record)
    try:
        dirs=sorted(p for p in (ROOT/"data").glob("benchmarks*") if (p/"manifest.json").exists())
        encoded_guard,pixel_guard,benchmark_info=benchmark_fingerprints(dirs)
        excluded_labels=set()
        heldout_exclusions=[]
        for path in args.exclude_heldout:
            path=ROOT/path
            prior=json.loads(path.read_text())
            heldout=[r for r in prior["images"] if Path(r["file"]).parts[0]=="heldout"]
            if not heldout:
                raise ValueError("Prior manifest has no heldout records")
            excluded_labels.update(r["label"] for r in heldout)
            encoded_guard.update(r["encoded_sha256"] for r in heldout)
            pixel_guard.update(r["rgb_sha256"] for r in heldout)
            heldout_exclusions.append({"manifest_sha256":sha256(path),"heldout_labels_excluded":len({r["label"] for r in heldout})})
        print(f"Benchmark exclusion guards: {len(encoded_guard):,} encoded hashes; {len(pixel_guard):,} decoded-pixel hashes",flush=True)
        session=requests.Session()
        source_dir=ROOT/"data/calibration_source_casia"
        source_dir.mkdir(exist_ok=True)
        if args.offline:
            cached=json.loads((source_dir/"range_cache/source.json").read_text())
            if cached["identity"]!=FILE_ID:
                raise ValueError("Offline cache belongs to a different source")
            size,url=cached["size_bytes"],None
        else:
            response=drive_response(FILE_ID,session,range_header="bytes=-65557")
            if response.status_code!=206 or not response.headers.get("Content-Range"):
                raise RuntimeError("Source did not honor a bounded range")
            size=int(response.headers["Content-Range"].rsplit("/",1)[1])
            url=response.url
            response.close()
        remote=ResumableZip(session,url,size,source_dir/"range_cache",FILE_ID)
        with zipfile.ZipFile(remote) as archive:
            members={Path(info.filename).name:info for info in archive.infolist()}
            idx=archive.read(members["train.idx"])
            (source_dir/"train.idx").write_bytes(idx)
            lines=[tuple(map(int,line.split())) for line in idx.decode("ascii").splitlines()]
            positions=sorted(lines,key=lambda row:row[1])
            info=members["train.rec"]
            remote.seek(info.header_offset)
            header=struct.unpack("<4s5H3I2H",remote.read(30))
            if header[0]!=b"PK\x03\x04":
                raise ValueError("Invalid training member local ZIP header")
            compressed_start=info.header_offset+30+header[-2]+header[-1]
            record.update(status="caching_training_member",container_size_bytes=size,compressed_training_bytes=info.compress_size)
            save_json(run/"metrics.json",record)
            remote.prefetch(compressed_start,info.compress_size)
            record["status"]="scanning_cached_training_member"
            save_json(run/"metrics.json",record)
            candidates=[]
            for number,(key,start) in enumerate(positions):
                stop=positions[number+1][1] if number+1<len(positions) else info.file_size
                if 512<=stop-start<=256*1024:
                    candidates.append((key,start,stop))
            count=(args.train_faces+args.heldout_faces)*3
            selected=np.random.default_rng(args.seed).choice(len(candidates),count,replace=False)
            ranked=[(*candidates[int(index)],rank) for rank,index in enumerate(selected)]
            ordered=sorted(ranked,key=lambda row:row[1])
            extracted=[]
            position=0
            digest=hashlib.sha256()
            next_log=128*1024*1024
            stream_bytes=0
            def consume(stream,length):
                nonlocal position,next_log,stream_bytes
                chunks=[]
                remaining=length
                while remaining:
                    block=stream.read(min(8*1024*1024,remaining))
                    if not block:
                        raise ValueError("Truncated training member")
                    chunks.append(block)
                    digest.update(block)
                    position+=len(block)
                    stream_bytes+=len(block)
                    remaining-=len(block)
                    if position>=next_log:
                        print(f"Scanned {position/1024**2:.0f}/{info.file_size/1024**2:.0f} MiB of training records",flush=True)
                        next_log+=128*1024*1024
                    # Discard skipped data immediately, retaining only a record.
                    if length>256*1024:
                        chunks.clear()
                return b"".join(chunks)
            with archive.open(info) as stream:
                for key,start,stop,rank in ordered:
                    consume(stream,start-position)
                    frame=consume(stream,stop-start)
                    try:
                        header,image=unpack_image_record(frame)
                        rgb=decode_rgb(image)
                    except ValueError as exc:
                        extracted.append({"rank":rank,"record_key":key,"rejected":str(exc)})
                        continue
                    encoded=hashlib.sha256(image).hexdigest()
                    pixel=pixel_hash(rgb)
                    if header["label"] in excluded_labels:
                        extracted.append({"rank":rank,"record_key":key,"rejected":"Prior heldout CASIA identity"})
                        continue
                    if encoded in encoded_guard or pixel in pixel_guard:
                        extracted.append({"rank":rank,"record_key":key,"rejected":"Benchmark content match"})
                        continue
                    extracted.append({"rank":rank,"record_key":key,"record_offset":start,"label":header["label"],"encoded_sha256":encoded,"rgb_sha256":pixel,"image":image,"frame":frame})
                consume(stream,info.file_size-position)
                if stream.read(1):
                    raise ValueError("Unexpected data after complete training member")
            # ZipExtFile validates CRC after the complete member is consumed.
            chosen=[]
            labels,pixels=set(),set()
            rejects=[]
            for item in sorted(extracted,key=lambda row:row["rank"]):
                if "rejected" in item:
                    rejects.append({k:v for k,v in item.items() if k not in ["frame","image"]})
                elif item["label"] in labels or item["rgb_sha256"] in pixels:
                    rejects.append({"record_key":item["record_key"],"rejected":"Repeated training identity or duplicate pixels"})
                elif len(chosen)<args.train_faces+args.heldout_faces:
                    labels.add(item["label"])
                    pixels.add(item["rgb_sha256"])
                    chosen.append(item)
            if len(chosen)!=args.train_faces+args.heldout_faces:
                raise ValueError("Insufficient distinct, benchmark-excluded training samples in fixed candidate pool")
            output.mkdir(parents=True,exist_ok=False)
            images=[]
            for number,item in enumerate(chosen):
                split="train" if number<args.train_faces else "heldout"
                target=output/split/f"record_{item['record_key']:07d}.jpg"
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(item["image"])
                images.append({"file":str(target.relative_to(output)),**{k:v for k,v in item.items() if k not in ["image","frame"]}})
                if number<8:
                    frame_target=output/"validation_frames"/f"record_{item['record_key']:07d}.rec"
                    frame_target.parent.mkdir(exist_ok=True)
                    frame_target.write_bytes(item["frame"])
            selection={"seed":args.seed,"method":"Seeded uniform image-record candidate sample from the complete training index, with deterministic unique-identity/content filtering and fixed rank split",
                "image_record_candidates":len(candidates),"candidate_pool":count,"no_benchmark_accuracy_selection":True,"prior_heldout_exclusions":heldout_exclusions}
            manifest={"dataset_name":"CASIA-WebFace aligned training records, independent calibration sample","source_url":SOURCE_URL,"source_page":SOURCE_PAGE,
                "train_count":args.train_faces,"heldout_count":args.heldout_faces,"seed":args.seed,"selection":selection,"images":images,"rejected_candidates":rejects,
                "train_idx_sha256":sha256(source_dir/"train.idx"),"train_rec_sha256":digest.hexdigest(),"train_rec_size_bytes":info.file_size,"train_rec_zip_crc32":f"{info.CRC:08x}",
                "train_rec_crc_verified":True,"container_size_bytes":size,"network_bytes_fetched":remote.bytes_fetched,"offline_cached_source":args.offline,"benchmark_fingerprints":benchmark_info,
                "benchmark_content_exclusion_passed":True,"identity_disjoint_from_benchmarks":"Not proven; image/pair exclusion and calibration-vs-heldout CASIA label disjointness are enforced."}
            save_json(output/"manifest.json",manifest)
            for split in ["train","heldout"]:
                provenance={"dataset_name":"CASIA-WebFace training-image subset","source_url":SOURCE_URL,"source_page":SOURCE_PAGE,
                    "license":"Non-commercial research use; InsightFace distribution restrictions and original dataset/image rights apply. No commercial permission inferred.",
                    "split":f"CASIA training records reserved for {split}; distinct CASIA labels across calibration and heldout",
                    "alignment":"Original official faces_webface_112x112 prealigned training images, decoded as strict 112x112 RGB with no resize",
                    "aligned_112_rgb":True,"no_benchmark_images":True,"no_benchmark_pairs":True,"selection":selection,"subset_manifest_sha256":sha256(output/"manifest.json"),
                    "benchmark_content_exclusion":"Encoded and decoded-pixel hashes checked against every locally retained benchmark bin version; transformed-image/benchmark-identity disjointness not proven."}
                save_json(output/f"{split}_source.json",provenance)
            record.update(status="downloaded",output=str(output.relative_to(ROOT)),manifest=manifest)
            print(json.dumps({"output":str(output),"train_faces":args.train_faces,"heldout_faces":args.heldout_faces,"unique_source_identities":len(labels),"network_MiB":remote.bytes_fetched/1024**2,"full_train_rec_crc_verified":True},indent=2))
    except Exception as exc:
        record.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save_json(run/"metrics.json",record)
        save_json(ROOT/"results/evidence"/f"{run.name}.json",record)


if __name__=="__main__":
    main()
