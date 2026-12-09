"""Calibration provenance, benchmark-image exclusion and bounded layer samples."""
from collections.abc import Mapping
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from safetensors import safe_open
from safetensors.torch import save_file
from ..data.verification import BinPairs,decode_rgb
from ..utils import sha256,save_json

FORBIDDEN_NAMES=("lfw","cfp","agedb","calfw","cplfw")


def pixel_hash(rgb):
    return hashlib.sha256(np.ascontiguousarray(rgb,dtype=np.uint8).tobytes()).hexdigest()


def benchmark_fingerprints(directories):
    encoded,pixels,provenance=set(),set(),[]
    for directory in directories:
        directory=Path(directory)
        manifest=json.loads((directory/"manifest.json").read_text())
        for name,info in manifest["files"].items():
            if not name.endswith(".bin"):
                continue
            dataset=BinPairs(directory/name,Path(name).stem,info["sha256"],info.get("decoded_rgb"))
            for index,image in enumerate(dataset.bins):
                encoded.add(hashlib.sha256(image).hexdigest())
                pixels.add(pixel_hash(decode_rgb(image)))
                if dataset.decoded is not None:
                    pixels.add(pixel_hash(dataset.decoded[index]))
            provenance.append({"directory":str(directory.resolve()),"file":name,"sha256":dataset.sha256})
    if not provenance:
        raise ValueError("Benchmark fingerprints are required before calibration")
    return encoded,pixels,provenance


def validate_calibration_source(directory,provenance_path,benchmark_dirs,encoded_guard,pixel_guard,max_images=64,seed=20260930):
    directory=Path(directory).resolve()
    for benchmark in benchmark_dirs:
        benchmark=Path(benchmark).resolve()
        if directory==benchmark or benchmark in directory.parents:
            raise ValueError("Benchmark directories are prohibited calibration sources")
    provenance=json.loads(Path(provenance_path).read_text())
    for name in ["dataset_name","source_url","license","split","alignment"]:
        if not isinstance(provenance.get(name),str) or not provenance[name].strip() or "REPLACE" in provenance[name]:
            raise ValueError(f"Calibration provenance requires {name}")
    description=" ".join(str(provenance[k]).lower() for k in ["dataset_name","source_url","split"])
    if any(name in description for name in FORBIDDEN_NAMES):
        raise ValueError("LFW, CFP-FP, AgeDB, CALFW and CPLFW are prohibited calibration datasets")
    if provenance.get("no_benchmark_images") is not True or provenance.get("no_benchmark_pairs") is not True:
        raise ValueError("Calibration source needs explicit disjoint-image and disjoint-pair declarations")
    if provenance.get("aligned_112_rgb") is not True:
        raise ValueError("Calibration requires already aligned 112x112 RGB faces")
    if not 2<=max_images<=4096:
        raise ValueError("Calibration max-images must be between 2 and 4096")
    paths=sorted(p for p in directory.rglob("*") if p.suffix.lower() in [".jpg",".jpeg",".png",".webp"] and p.is_file())
    if len(paths)<2:
        raise ValueError("At least two separate aligned calibration images are required")
    chosen=np.random.default_rng(seed).choice(len(paths),min(max_images,len(paths)),replace=False)
    images,records=[],[]
    seen=set()
    for index in sorted(chosen):
        path=paths[index]
        resolved=path.resolve()
        if directory not in resolved.parents:
            raise ValueError("Calibration image resolves outside its declared source directory")
        for benchmark in benchmark_dirs:
            base=Path(benchmark).resolve()
            if resolved==base or base in resolved.parents:
                raise ValueError("Calibration image resolves inside benchmark data")
        raw=path.read_bytes()
        encoded=hashlib.sha256(raw).hexdigest()
        rgb=decode_rgb(raw)
        pixel=pixel_hash(rgb)
        if encoded in encoded_guard or pixel in pixel_guard:
            raise ValueError(f"Benchmark image detected in calibration: {path.name}")
        if pixel in seen:
            raise ValueError(f"Duplicate calibration image: {path.name}")
        seen.add(pixel)
        images.append(rgb)
        records.append({"relative_path":str(path.relative_to(directory)),"encoded_sha256":encoded,"rgb_sha256":pixel})
    return np.stack(images),{"provenance":provenance,"provenance_sha256":sha256(provenance_path),"images":records,"seed":seed,
        "selection":"seeded uniform without replacement, sorted source file list; no benchmark performance selection",
        "limits":"Content fingerprints detect identical encoded files and decoded pixels. They cannot prove identity or transformed-image disjointness; source declarations remain required."}


@torch.inference_mode()
def capture_layer_inputs(model,images,eligible,device="cuda",samples_per_layer=256,batch_size=8,seed=20260930):
    if not 2<=samples_per_layer<=4096 or not 1<=batch_size<=16:
        raise ValueError("Calibration supports <=4096 samples/layer and <=16 faces/batch")
    collected={key:[] for key in eligible}
    counts={key:0 for key in eligible}
    generator=torch.Generator(device=device).manual_seed(seed)
    handles=[]
    def hook_for(key):
        def hook(module,inputs):
            remaining=samples_per_layer-counts[key]
            if remaining<=0:
                return
            x=inputs[0].float()
            if isinstance(module,nn.Conv2d):
                if module.groups!=1 or module.padding_mode!="zeros":
                    raise ValueError("Calibration capture currently supports ordinary R100 convolutions")
                # Avoid an entire-batch unfold allocation: sample one face at a
                # time, then release the temporary patch matrix immediately.
                wanted=max(1,(samples_per_layer+len(images)-1)//len(images))
                pieces=[]
                for face in x:
                    patches=F.unfold(face[None],module.kernel_size,dilation=module.dilation,padding=module.padding,stride=module.stride)[0]
                    select=torch.randperm(patches.shape[1],device=device,generator=generator)[:min(wanted,patches.shape[1])]
                    pieces.append(patches[:,select])
                x=torch.cat(pieces,dim=1)[:,:remaining]
            elif isinstance(module,nn.Linear):
                x=x.reshape(-1,x.shape[-1]).T[:,:remaining]
            else:
                raise ValueError("Unsupported calibration layer")
            sampled=x.cpu().half()
            if not torch.isfinite(sampled).all():
                raise ValueError(f"Calibration activations exceed FP16 storage: {key}")
            collected[key].append(sampled)
            counts[key]+=sampled.shape[1]
        return hook
    for name,module in model.named_modules():
        key=f"{name}.weight" if name else "weight"
        if key in eligible:
            handles.append(module.register_forward_pre_hook(hook_for(key)))
    try:
        for start in range(0,len(images),batch_size):
            batch=torch.from_numpy(images[start:start+batch_size].transpose(0,3,1,2).copy()).to(device=device,dtype=torch.float32)
            model(batch)
    finally:
        for handle in handles:
            handle.remove()
    if any(counts[key]<2 for key in eligible):
        raise ValueError("Insufficient captured samples for an eligible layer")
    return {key:torch.cat(values,dim=1).contiguous() for key,values in collected.items()}


def save_calibration(directory,tensors,metadata,weights_sha256):
    directory=Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("Refusing to overwrite a calibration artifact")
    directory.mkdir(parents=True,exist_ok=True)
    target=directory/"activations.safetensors"
    save_file(tensors,str(target))
    manifest={"format_version":1,"fp32_weights_sha256":weights_sha256,"activations_sha256":sha256(target),
        "metadata":metadata,"layers":{key:{"shape":list(value.shape),"dtype":"fp16"} for key,value in tensors.items()}}
    save_json(directory/"manifest.json",manifest)
    return manifest


class CalibrationInputs(Mapping):
    def __init__(self,path,layers):
        self.path,self.layers=Path(path),layers
    def __len__(self):
        return len(self.layers)
    def __iter__(self):
        return iter(self.layers)
    def __contains__(self,key):
        return key in self.layers
    def __getitem__(self,key):
        if key not in self.layers:
            raise KeyError(key)
        with safe_open(str(self.path),framework="pt",device="cpu") as stream:
            tensor=stream.get_tensor(key)
        if tensor.dtype!=torch.float16 or list(tensor.shape)!=self.layers[key]["shape"] or tensor.ndim!=2 or tensor.shape[1]<2 or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid calibration activation tensor: {key}")
        return tensor


def load_calibration(directory,weights_sha256,benchmark_sha256=None):
    directory=Path(directory)
    manifest=json.loads((directory/"manifest.json").read_text())
    if manifest["format_version"]!=1 or manifest["fp32_weights_sha256"]!=weights_sha256:
        raise ValueError("Calibration does not derive from this exact FP32 checkpoint")
    target=directory/"activations.safetensors"
    if sha256(target)!=manifest["activations_sha256"]:
        raise ValueError("Calibration activation hash mismatch")
    metadata=manifest["metadata"]
    if not metadata.get("benchmark_content_exclusion_passed") or not metadata.get("benchmark_fingerprints"):
        raise ValueError("Calibration artifact lacks benchmark disjointness evidence")
    declarations=metadata.get("provenance",{})
    if declarations.get("no_benchmark_images") is not True or declarations.get("no_benchmark_pairs") is not True or declarations.get("aligned_112_rgb") is not True:
        raise ValueError("Calibration artifact lacks explicit disjointness declarations")
    if benchmark_sha256:
        checked={(info["file"],info["sha256"]) for info in metadata["benchmark_fingerprints"]}
        if any((f"{name}.bin",digest) not in checked for name,digest in benchmark_sha256.items()):
            raise ValueError("Calibration exclusion checks do not cover the current benchmark versions")
    inputs=CalibrationInputs(target,manifest["layers"])
    return inputs,{"artifact_manifest_sha256":sha256(directory/"manifest.json"),"activations_sha256":manifest["activations_sha256"],
        "fp32_weights_sha256":weights_sha256,"provenance":metadata["provenance"],"image_count":len(metadata["images"]),
        "benchmark_content_exclusion_passed":True,"benchmark_fingerprints":metadata["benchmark_fingerprints"]}
