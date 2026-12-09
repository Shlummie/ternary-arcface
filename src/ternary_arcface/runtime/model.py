"""Load R100 without allocating reconstructed convolution/linear weight matrices."""
import json
import math
from pathlib import Path
import struct
import time

import numpy as np
import torch
from torch import nn

from ..model.legacy import LegacyR100
from ..packing.artifact import MAGIC
from ..utils import sha256
from .cuda import packed_conv, dense_linear, kernels


def read_packed(path):
    """Validate the packed artifact and return raw payload views, not FP32 weights."""
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    file = path / "model.tarc"
    if sha256(file) != manifest["file_sha256"]:
        raise ValueError("Packed artifact hash mismatch")
    with file.open("rb") as stream:
        if stream.read(8) != MAGIC:
            raise ValueError("Unsupported packed checkpoint")
        raw_length = stream.read(8)
        if len(raw_length) != 8:
            raise ValueError("Truncated packed header")
        length = struct.unpack("<Q", raw_length)[0]
        if length > 16 * 1024**2:
            raise ValueError("Unexpected packed header size")
        header = json.loads(stream.read(length))
        payload = stream.read()
    if header["format_version"] != 1 or manifest["format_version"] != 1:
        raise ValueError("Unsupported packed format")
    if any(header[key] != manifest[key] for key in ["architecture", "source", "settings"]):
        raise ValueError("Packed header and sidecar disagree")
    if header["architecture"] != LegacyR100.architecture_id or header["settings"]["packing"] != "base3":
        raise ValueError("Packed CUDA runtime requires the selected base-3 R100")
    views, ranges = {}, []
    observed = {"codes_bytes": 0, "scales_bytes": 0, "untouched_tensor_bytes": 0}
    layers = {row["tensor"]: row for row in manifest["layers"]}

    def segment(desc, dtype, shape):
        start, size = desc["offset"], desc["bytes"]
        if start < 0 or size < 0 or start + size > len(payload):
            raise ValueError("Tensor lies outside packed payload")
        if math.prod(shape) * np.dtype(dtype).itemsize != size:
            raise ValueError("Tensor shape disagrees with packed byte count")
        ranges.append((start, start + size))
        return np.frombuffer(payload, dtype=dtype, count=math.prod(shape), offset=start).reshape(shape)

    for name, desc in header["tensors"].items():
        shape = tuple(desc["shape"])
        if desc["kind"] == "ternary":
            layout = desc["layout"]
            inner = math.prod(shape[1:])
            group = layout["group_size"]
            if layout["mode"] != "grouped" or group <= 0 or tuple(layout["shape"]) != shape:
                raise ValueError("Packed CUDA runtime requires grouped scales")
            code_info, scale_info = desc["codes"], desc["scales"]
            count = math.prod(shape)
            if code_info["packing"] != "base3" or code_info["count"] != count or scale_info["dtype"] != "<f2":
                raise ValueError("Invalid ternary descriptor")
            codes = segment(code_info, "u1", ((count + 4) // 5,))
            scale_count = shape[0] * ((inner + group - 1) // group)
            if scale_info["count"] != scale_count:
                raise ValueError("Invalid grouped scale count")
            scales = segment(scale_info, "<f2", (scale_count,))
            if np.any(codes >= 243) or not np.isfinite(scales).all() or np.any(scales < 0):
                raise ValueError("Invalid base-3 code or scale")
            if count % 5 and any((int(codes[-1]) // 3**digit) % 3 != 1 for digit in range(count % 5, 5)):
                raise ValueError("Noncanonical base-3 padding")
            # Count codes from a 243-entry byte histogram without unpacking weight matrices.
            histogram = np.bincount(codes, minlength=243)
            values = np.arange(243)
            code_counts = sum((np.bincount((values // power) % 3, weights=histogram, minlength=3)
                               for power in [1, 3, 9, 27, 81]), np.zeros(3)).astype(np.int64)
            code_counts[1] -= (-count) % 5
            layer = layers[name]
            if [layer["negative_codes"], layer["zero_codes"], layer["positive_codes"]] != code_counts.tolist():
                raise ValueError("Manifest code counts disagree with packed bytes")
            views[name] = {"codes": codes, "scales": scales, "group_size": group, "shape": shape}
            observed["codes_bytes"] += code_info["bytes"]
            observed["scales_bytes"] += scale_info["bytes"]
        elif desc["kind"] == "dense":
            if desc["dtype"] not in ["<f2", "<i8"]:
                raise ValueError("Unsupported dense tensor type")
            value = segment(desc["data"], desc["dtype"], shape)
            if not np.isfinite(value).all():
                raise ValueError("Nonfinite dense exclusion")
            views[name] = value
            observed["untouched_tensor_bytes"] += desc["data"]["bytes"]
        else:
            raise ValueError("Unknown packed tensor kind")
    ranges.sort()
    if not ranges or ranges[0][0] != 0 or ranges[-1][1] != len(payload) or any(a[1] != b[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError("Packed payload has gaps, overlaps, or trailing bytes")
    if any(observed[key] != manifest["storage"][key] for key in observed) or manifest["storage"]["metadata_bytes_in_model_file"] != 16 + length:
        raise ValueError("Storage accounting disagrees with packed file")
    return views, manifest


def _tensor(array, device, *, fp32=False):
    value = torch.from_numpy(array.copy())
    if fp32 and value.is_floating_point():
        value = value.float()
    return value.to(device)


class PackedConv2d(nn.Module):
    def __init__(self, original, value, device, split):
        super().__init__()
        if original.groups != 1 or original.dilation != (1, 1) or original.bias is not None:
            raise ValueError("Packed convolution supports the bias-free R100 convolutions")
        self.out_channels = original.out_channels
        self.kernel_size, self.stride, self.padding = original.kernel_size, original.stride, original.padding
        self.split = split
        self.group_size = value["group_size"] if isinstance(value, dict) else 64
        shape = value["shape"] if isinstance(value, dict) else value.shape
        if tuple(shape) != tuple(original.weight.shape):
            raise ValueError("Packed weight shape disagrees with architecture")
        self.register_buffer("codes", _tensor(value["codes"], device) if isinstance(value, dict) else None)
        self.register_buffer("scales", _tensor(value["scales"], device) if isinstance(value, dict) else None)
        self.register_buffer("dense_weight", None if isinstance(value, dict) else _tensor(value, device))

    def forward(self, x):
        return packed_conv(x.contiguous(), self.codes, self.scales, self.dense_weight,
                           out_channels=self.out_channels, kernel_size=self.kernel_size,
                           stride=self.stride, padding=self.padding, group_size=self.group_size, split=self.split)


class PackedLinear(nn.Module):
    def __init__(self, original, weight, bias, device):
        super().__init__()
        if isinstance(weight, dict) or tuple(weight.shape) != tuple(original.weight.shape):
            raise ValueError("Selected R100 final FC must remain a dense FP16 exclusion")
        self.register_buffer("dense_weight", _tensor(weight, device))
        self.register_buffer("bias", _tensor(bias, device, fp32=True) if bias is not None else None)

    def forward(self, x):
        return dense_linear(x.contiguous(), self.dense_weight, self.bias)


class PackedR100(LegacyR100):
    def forward(self, pixels):
        if self.training:
            raise ValueError("Packed R100 is inference-only; use model.eval()")
        return super().forward(pixels)


def resident_storage(model):
    """Unique tensor storage bytes; separate weights from process/allocator overhead."""
    seen, by_dtype = set(), {}
    for value in [*model.parameters(), *model.buffers()]:
        storage = value.untyped_storage()
        key = (str(value.device), storage.data_ptr())
        if key not in seen:
            seen.add(key)
            by_dtype[str(value.dtype)] = by_dtype.get(str(value.dtype), 0) + storage.nbytes()
    return {"total_bytes": sum(by_dtype.values()), "by_dtype_bytes": by_dtype}


def load_packed_model(path, device="cuda", *, precision="split", strategy="tiled", cuda_graph=True):
    """Keep codes/scales and dense exclusions packed on CUDA; never build float shadows.

    split uses two FP16 pieces for each FP32 activation with FP32 accumulation.
    half uses one rounded FP16 activation. Normalization and output stay FP32.
    """
    start = time.perf_counter()
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("The packed runtime currently requires a CUDA GPU")
    device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
    if precision not in ["split", "half"]:
        raise ValueError("Use packed activation precision split or half")
    if strategy not in ["tiled", "fast"]:
        raise ValueError("Use packed execution strategy tiled or fast")
    kernels(device.index)  # Compile before allocating the model; warm-up is measured separately.
    values, manifest = read_packed(path)
    model_class, conv_class, linear_class = PackedR100, PackedConv2d, PackedLinear
    if strategy == "fast":
        from .fast import FastR100, FastConv2d, FastLinear
        model_class, conv_class, linear_class = FastR100, FastConv2d, FastLinear
    with torch.device("meta"):
        model = model_class()
    if set(values) != set(model.state_dict()):
        raise ValueError("Packed state does not match the selected R100 architecture")
    remaining = set(values)
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Conv2d):
            model.set_submodule(name, conv_class(module, values[name + ".weight"], device, precision == "split"))
            remaining.remove(name + ".weight")
        elif isinstance(module, nn.Linear):
            bias_key = name + ".bias"
            model.set_submodule(name, linear_class(module, values[name + ".weight"], values.get(bias_key), device))
            remaining.remove(name + ".weight")
            remaining.discard(bias_key)
    state = {name: _tensor(values[name], device, fp32=True) for name in remaining}
    result = model.load_state_dict(state, strict=False, assign=True)
    expected_missing = {name for name in model.state_dict() if name not in state}
    if result.unexpected_keys or set(result.missing_keys) != expected_missing:
        raise ValueError("Normalization state could not be assigned faithfully")
    model.requires_grad_(False).eval()
    if any(value.is_meta for value in [*model.parameters(), *model.buffers()]):
        raise ValueError("Uninitialized tensor remains in packed model")
    torch.cuda.synchronize(device)
    model.packed_runtime = {"backend": "cuda-nvrtc-wmma", "activation_precision": precision,
                            "resident_storage": resident_storage(model),
                            "full_weight_shadows": False, "on_chip_weight_tile_elements": 32 * 32}
    if strategy == "fast":
        model.use_cuda_graph = cuda_graph
        model.packed_runtime.update({"backend": "cuda-nvrtc-cudnn-cublas", "activation_precision": "mixed-fp16",
                                    "cuda_graph": cuda_graph, "graph_cached_shapes_max": 1,
                                    "temporary_fp16_layer_decode": True,
                                    "maximum_temporary_weight_matrix_bytes": 512 * 512 * 3 * 3 * 2})
        model.packed_runtime.pop("on_chip_weight_tile_elements")
    return model, manifest, time.perf_counter() - start
