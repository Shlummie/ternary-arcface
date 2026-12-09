"""Decode with ORIGINAL MXNet JPEG decoder into small-on-RAM uint8 mmap caches.

Run in .venv-mxnet. The original encoded bins are never modified. This avoids
JPEG-library differences between MXNet's bundled OpenCV and newer OpenCV.
"""
from pathlib import Path
import argparse
import hashlib
import json
import pickle
import cv2
import numpy as np
import mxnet as mx


def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


class DataOnly(pickle.Unpickler):
    def find_class(self,module,name):
        allowed={("numpy.core.multiarray","_reconstruct"):np.core.multiarray._reconstruct,
                 ("numpy","ndarray"):np.ndarray,("numpy","dtype"):np.dtype,
                 ("numpy.core.multiarray","scalar"):np.core.multiarray.scalar}
        if (module,name) in allowed:
            return allowed[(module,name)]
        raise pickle.UnpicklingError(f"Forbidden global {module}.{name}")


if __name__ == "__main__":
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    config=json.loads((root/"configs/baseline.json").read_text())
    parser.add_argument("--benchmarks",type=Path,default=root/config["benchmarks"])
    parser.add_argument("--datasets",nargs="+",choices=["lfw","cfp_fp","agedb_30","calfw","cplfw"],default=["lfw","cfp_fp","agedb_30"])
    args=parser.parse_args()
    directory=root/args.benchmarks
    manifest=json.loads((directory/"manifest.json").read_text())
    records=[]
    for name in args.datasets:
        source=directory/f"{name}.bin"
        if sha(source)!=manifest["files"][source.name]["sha256"]:
            raise ValueError(f"Source benchmark hash changed: {name}")
        with source.open("rb") as stream:
            bins,labels=DataOnly(stream,encoding="bytes").load()
        destination=directory/f"{name}_mxnet_rgb.npy"
        temporary=directory/f"{name}_mxnet_rgb.npy.part"
        decoded=np.lib.format.open_memmap(temporary,mode="w+",dtype=np.uint8,shape=(len(bins),112,112,3))
        check_indices=set(np.linspace(0,len(bins)-1,16,dtype=int))
        max_error,absolute_error_sum,pixel_count=0,0,0
        for index,encoded in enumerate(bins):
            if isinstance(encoded,np.ndarray):
                encoded=encoded.tobytes()
            image=mx.image.imdecode(encoded).asnumpy()
            if image.shape!=(112,112,3) or image.dtype!=np.uint8:
                raise ValueError(f"Unexpected original decoder image shape/dtype at {name}:{index}")
            decoded[index]=image
            if index in check_indices:
                other=cv2.cvtColor(cv2.imdecode(np.frombuffer(encoded,dtype=np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
                difference=np.abs(image.astype(np.int16)-other.astype(np.int16))
                max_error=max(max_error,int(difference.max()))
                absolute_error_sum+=int(difference.sum())
                pixel_count+=difference.size
            if index%2000==0:
                print(f"Original MXNet decode {name}: {index}/{len(bins)}",flush=True)
        decoded.flush()
        del decoded
        temporary.replace(destination)
        info={"filename":destination.name,"sha256":sha(destination),"shape":[len(bins),112,112,3],
              "dtype":"uint8","color":"RGB","decoder":"mxnet.image.imdecode", "mxnet_version":mx.__version__,
              "source_bin_sha256":manifest["files"][source.name]["sha256"],
              "opencv_comparison_sample_count":16,"opencv_max_pixel_error":max_error,
              "opencv_mean_absolute_pixel_error":absolute_error_sum/pixel_count}
        manifest["files"][source.name]["decoded_rgb"]=info
        records.append({"dataset":name,**info})
        print(name,"cached; JPEG decoder difference:",max_error,flush=True)
    manifest["decode_evidence"]={"selected_decoder":"original_mxnet","records":records}
    (directory/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    evidence_name="original_decoder.json" if args.datasets==["lfw","cfp_fp","agedb_30"] else f"original_decoder_{directory.name}.json"
    evidence=root/"results/evidence"/evidence_name
    evidence.write_text(json.dumps(manifest["decode_evidence"],indent=2)+"\n",encoding="utf-8")
