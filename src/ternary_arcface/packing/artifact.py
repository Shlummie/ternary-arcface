"""Auditable packed checkpoint: fixed magic, JSON header, contiguous raw payload.

No pickle or opaque compression library. Loaded weights expand into FP32 for
ordinary PyTorch inference; this is storage compression, not a ternary kernel.
"""
from pathlib import Path
import json
import math
import re
import struct
import time
import numpy as np
import torch
from torch import nn
from .codes import pack_base3,unpack_base3,pack_2bit,unpack_2bit
from ..quant.methods import GroupLayout,quantize_weight
from ..model.legacy import LegacyR100
from ..utils import parameter_counts,effective_bits,save_json,sha256

MAGIC=b"TARC0001"


def eligible_weight_names(model,keep_first=False,keep_last=False,keep_stages=(),exclude=(),min_elements=32):
    names=[]
    for name,module in model.named_modules():
        if not isinstance(module,(nn.Conv2d,nn.Linear)):
            continue
        key=f"{name}.weight" if name else "weight"
        if module.weight.numel()<min_elements or any(re.search(pattern,key) for pattern in exclude):
            continue
        if keep_first and name=="conv1":
            continue
        if keep_last and name=="fc":
            continue
        if any(name.startswith(f"layer{stage}.") for stage in keep_stages):
            continue
        names.append(key)
    return names


def write_artifact(model,path,settings,source,device="cpu",activation_inputs=None,prepared_weights=None):
    path=Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Refusing to overwrite an experiment artifact: {path}")
    eligible=set(eligible_weight_names(model,settings.get("keep_first_fp16",False),settings.get("keep_last_fp16",False),
                    settings.get("keep_stages",[]),settings.get("exclude",[]),settings.get("min_elements",32)))
    if not eligible:
        raise ValueError("No eligible convolution/linear weights selected")
    if prepared_weights is not None and set(prepared_weights)!=eligible:
        raise ValueError("Prepared ternary tensors must cover exactly the eligible weights")
    if settings["method"]=="block-aware" and prepared_weights is None:
        raise ValueError("Block-aware export requires independently reconstructed codes and scales")
    if settings["packing"] not in ["base3","2bit"]:
        raise ValueError("Unsupported packing format")
    pack=pack_base3 if settings["packing"]=="base3" else pack_2bit
    unpack=unpack_base3 if settings["packing"]=="base3" else unpack_2bit
    chunks=[]
    offset=0
    descriptors={}
    statistics=[]
    code_bytes=scale_bytes=dense_bytes=ternary_parameters=padding_trits=0
    float_high_precision_elements=integer_buffer_elements=0

    def append(payload):
        nonlocal offset
        descriptor={"offset":offset,"bytes":len(payload)}
        chunks.append(payload)
        offset+=len(payload)
        return descriptor

    for key,value in model.state_dict().items():
        if key in eligible:
            weight=value.to(device=device,dtype=torch.float32)
            method=settings["method"]
            if prepared_weights is not None:
                codes,scales,layout,details=prepared_weights[key]
                codes,scales=codes.to(device),scales.to(device)
                if codes.dtype!=torch.int8 or tuple(codes.shape)!=tuple(weight.shape) or not ((codes>=-1)&(codes<=1)).all():
                    raise ValueError(f"Prepared codes are not exact ternary weights: {key}")
                if scales.dtype!=torch.float16 or not torch.isfinite(scales).all() or (scales<0).any():
                    raise ValueError(f"Prepared scales must be finite nonnegative FP16: {key}")
                if layout.shape!=tuple(weight.shape) or layout.mode!=settings["scale"] or layout.group_size!=settings["group_size"]:
                    raise ValueError(f"Prepared layout disagrees with settings: {key}")
                difference=weight-layout.reconstruct(codes,scales)
                details={**details,"mse_after_scale_rounding":float(difference.square().mean()),
                    "relative_weight_l2_error":float(torch.linalg.vector_norm(difference)/torch.linalg.vector_norm(weight).clamp_min(1e-12)),
                    "zero_codes":int((codes==0).sum()),"positive_codes":int((codes==1).sum()),"negative_codes":int((codes==-1).sum())}
            else:
                codes,scales,layout,details=quantize_weight(weight,settings["scale"],settings["group_size"],method="optimized" if method=="activation-aware" else method)
            if method=="activation-aware" and prepared_weights is None:
                if activation_inputs is None or key not in activation_inputs:
                    raise ValueError(f"Missing separate calibration activations for {key}")
                from ..quant.activation import activation_reconstruct
                codes,scales,details=activation_reconstruct(weight,codes,scales,layout,activation_inputs[key].to(device),settings.get("activation_iterations",4))
            raw_codes=codes.cpu().numpy().reshape(-1)
            packed=pack(raw_codes)
            if not np.array_equal(raw_codes,unpack(packed,len(raw_codes))):
                raise AssertionError(f"Production pack/unpack check failed: {key}")
            scales_raw=scales.cpu().numpy().astype("<f2").tobytes()
            descriptors[key]={"kind":"ternary","shape":list(value.shape),"layout":layout.metadata(),
                              "codes":{**append(packed),"count":len(raw_codes),"packing":settings["packing"]},
                              "scales":{**append(scales_raw),"count":scales.numel(),"dtype":"<f2"}}
            statistics.append({"tensor":key,"parameters":value.numel(),"scale_count":scales.numel(),**details})
            code_bytes+=len(packed)
            scale_bytes+=len(scales_raw)
            ternary_parameters+=value.numel()
            padding_trits+=(-value.numel())%(5 if settings["packing"]=="base3" else 4)
            message=f"Ternary {key}: {value.numel():,} parameters; weight MSE {details['mse_after_scale_rounding']:.6g}"
            if method=="activation-aware" and "activation_mse_initial" in details:
                message+=f"; calibration output MSE {details['activation_mse_initial']:.6g} -> {details['activation_mse_final']:.6g}"
            print(message,flush=True)
        else:
            array=value.detach().cpu().numpy()
            if np.issubdtype(array.dtype,np.floating):
                array=array.astype("<f2")
                float_high_precision_elements+=array.size
                if not np.isfinite(array).all():
                    raise ValueError(f"Untouched tensor cannot be stored in FP16: {key}")
            else:
                array=array.astype("<i8")
                integer_buffer_elements+=array.size
            payload=array.tobytes()
            descriptors[key]={"kind":"dense","shape":list(value.shape),"dtype":array.dtype.str,"data":append(payload)}
            dense_bytes+=len(payload)
    counts=parameter_counts(model)
    header={"format_version":1,"architecture":getattr(model,"architecture_id","test_model"),"source":source,
            "settings":settings,"counts":counts,"tensors":descriptors,
            "inference":"Unpack to FP32; ordinary PyTorch Conv2d/Linear. No native ternary arithmetic or speedup claim."}
    encoded=json.dumps(header,separators=(",",":"),sort_keys=True,allow_nan=False).encode("utf-8")
    path.mkdir(parents=True,exist_ok=True)
    target=path/"model.tarc"
    with target.open("wb") as stream:
        stream.write(MAGIC)
        stream.write(struct.pack("<Q",len(encoded)))
        stream.write(encoded)
        for chunk in chunks:
            stream.write(chunk)
    storage={"codes_bytes":code_bytes,"scales_bytes":scale_bytes,"untouched_tensor_bytes":dense_bytes,
             "metadata_bytes_in_model_file":16+len(encoded),"alignment_bytes":0,"padding_ternary_digits":padding_trits,
             "high_precision_float_elements_including_buffers":float_high_precision_elements,"integer_buffer_elements":integer_buffer_elements}
    if sum(storage[k] for k in ["codes_bytes","scales_bytes","untouched_tensor_bytes","metadata_bytes_in_model_file","alignment_bytes"])!=target.stat().st_size:
        raise AssertionError("Storage components do not sum to actual model file size")
    stats={"parameter_count":counts["parameter_count"],"ternarized_parameter_count":ternary_parameters,
           "ternarized_parameter_percent":100*ternary_parameters/counts["parameter_count"],
           "theoretical_code_bits_per_ternary_weight":1.6 if settings["packing"]=="base3" else 2.0,
           "ideal_entropy_bits_per_ternary_weight":math.log2(3),
           "actual_codes_and_scales_bits_per_ternary_weight":8*(code_bytes+scale_bytes)/ternary_parameters,
           "actual_model_file_size_bytes":target.stat().st_size,
           "actual_model_file_bits_per_parameter":effective_bits(target.stat().st_size,counts["parameter_count"])}
    manifest={"format_version":1,"architecture":header["architecture"],"source":source,"settings":settings,
              "file_sha256":sha256(target),"storage":storage,"statistics":stats,"layers":statistics,
              "inference":header["inference"]}
    save_json(path/"manifest.json",manifest)
    return manifest


def read_artifact(path,quantized=None):
    if quantized is not None and (not isinstance(quantized,dict) or quantized):
        raise ValueError("Quantized output collector must be an empty dictionary")
    path=Path(path)
    manifest=json.loads((path/"manifest.json").read_text())
    target=path/"model.tarc"
    if sha256(target)!=manifest["file_sha256"]:
        raise ValueError("Packed artifact hash mismatch")
    with target.open("rb") as stream:
        if stream.read(8)!=MAGIC:
            raise ValueError("Not a supported packed ternary checkpoint")
        length=struct.unpack("<Q",stream.read(8))[0]
        if length>16*1024*1024:
            raise ValueError("Packed header is unexpectedly large")
        header=json.loads(stream.read(length))
        payload=stream.read()
    if header["format_version"]!=1 or manifest["format_version"]!=1:
        raise ValueError("Unsupported packed format version")
    if header["source"]!=manifest["source"] or header["settings"]!=manifest["settings"] or header["architecture"]!=manifest["architecture"]:
        raise ValueError("Packed header and sidecar provenance/settings disagree")
    state={}
    ranges=[]
    observed={"codes_bytes":0,"scales_bytes":0,"untouched_tensor_bytes":0,"metadata_bytes_in_model_file":16+length,
        "alignment_bytes":0,"padding_ternary_digits":0,"high_precision_float_elements_including_buffers":0,"integer_buffer_elements":0}
    ternary_parameters=0
    layer_counts={}
    def segment(info):
        start,size=info["offset"],info["bytes"]
        if start<0 or size<0 or start+size>len(payload):
            raise ValueError("Packed tensor lies outside the payload")
        ranges.append((start,start+size))
        return payload[start:start+size]
    for key,info in header["tensors"].items():
        if info["kind"]=="ternary":
            codes_info,scale_info=info["codes"],info["scales"]
            if codes_info["packing"] not in ["base3","2bit"] or scale_info["dtype"]!="<f2":
                raise ValueError("Unsupported packed code/scale format")
            if codes_info["packing"]!=header["settings"]["packing"]:
                raise ValueError("Packed tensor disagrees with packing setting")
            unpack=unpack_base3 if codes_info["packing"]=="base3" else unpack_2bit
            codes=unpack(segment(codes_info),codes_info["count"])
            if codes.size!=math.prod(info["shape"]):
                raise ValueError("Packed tensor element count mismatch")
            scales=np.frombuffer(segment(scale_info),dtype="<f2").copy()
            if scales.size!=scale_info["count"] or not np.isfinite(scales).all() or np.any(scales<0):
                raise ValueError("Invalid scale tensor")
            layout=GroupLayout(**info["layout"])
            if layout.shape!=tuple(info["shape"]):
                raise ValueError("Packed tensor shape disagrees with scale layout")
            q,alpha=torch.from_numpy(codes.reshape(info["shape"])),torch.from_numpy(scales)
            state[key]=layout.reconstruct(q,alpha)
            if quantized is not None:
                quantized[key]=(q,alpha,layout)
            observed["codes_bytes"]+=codes_info["bytes"]
            observed["scales_bytes"]+=scale_info["bytes"]
            observed["padding_ternary_digits"]+=(-codes.size)%(5 if codes_info["packing"]=="base3" else 4)
            ternary_parameters+=codes.size
            layer_counts[key]={"parameters":codes.size,"scale_count":scales.size,"zero_codes":int((codes==0).sum()),"positive_codes":int((codes==1).sum()),"negative_codes":int((codes==-1).sum())}
        elif info["kind"]=="dense":
            if info["dtype"] not in ["<f2","<i8"]:
                raise ValueError("Unsupported untouched tensor dtype")
            array=np.frombuffer(segment(info["data"]),dtype=info["dtype"]).copy().reshape(info["shape"])
            if np.issubdtype(array.dtype,np.floating):
                if not np.isfinite(array).all():
                    raise ValueError("Non-finite untouched tensor")
                array=array.astype(np.float32)
            state[key]=torch.from_numpy(array)
            observed["untouched_tensor_bytes"]+=info["data"]["bytes"]
            observed["high_precision_float_elements_including_buffers" if info["dtype"]=="<f2" else "integer_buffer_elements"]+=array.size
        else:
            raise ValueError("Unknown packed tensor kind")
    ranges.sort()
    if not ranges or ranges[0][0]!=0 or ranges[-1][1]!=len(payload) or any(a[1]!=b[0] for a,b in zip(ranges,ranges[1:])):
        raise ValueError("Packed payload has gaps, overlaps or trailing bytes")
    if observed!=manifest["storage"]:
        raise ValueError("Packed storage accounting disagrees with actual payload")
    count=header["counts"]["parameter_count"]
    expected={"parameter_count":count,"ternarized_parameter_count":ternary_parameters,"ternarized_parameter_percent":100*ternary_parameters/count,
        "theoretical_code_bits_per_ternary_weight":1.6 if header["settings"]["packing"]=="base3" else 2.0,"ideal_entropy_bits_per_ternary_weight":math.log2(3),
        "actual_codes_and_scales_bits_per_ternary_weight":8*(observed["codes_bytes"]+observed["scales_bytes"])/ternary_parameters,
        "actual_model_file_size_bytes":target.stat().st_size,"actual_model_file_bits_per_parameter":effective_bits(target.stat().st_size,count)}
    if expected!=manifest["statistics"]:
        raise ValueError("Packed statistics disagree with actual file")
    listed={layer["tensor"]:layer for layer in manifest["layers"]}
    if set(listed)!=set(layer_counts) or any(any(listed[key].get(name)!=value for name,value in values.items()) for key,values in layer_counts.items()):
        raise ValueError("Packed layer/code counts disagree with actual codes")
    return state,manifest


def load_ternary_model(path,device="cpu"):
    start=time.perf_counter()
    state,manifest=read_artifact(path)
    if manifest["architecture"]!=LegacyR100.architecture_id:
        raise ValueError("Packed artifact is not the selected R100 architecture")
    model=LegacyR100()
    if parameter_counts(model)["parameter_count"]!=manifest["statistics"]["parameter_count"]:
        raise ValueError("Packed parameter count disagrees with R100 architecture")
    model.load_state_dict(state,strict=True)
    model.eval().to(device)
    if torch.device(device).type=="cuda":
        torch.cuda.synchronize(device)
    return model,manifest,time.perf_counter()-start
