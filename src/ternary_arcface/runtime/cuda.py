"""Small NVRTC/driver bridge; tensors, allocations, and streams remain in PyTorch.

No C++ extension build, host compiler, or additional Python dependency. CUDA
sources compile with NVIDIA NVRTC; GPU code is loaded through the driver API.
"""
import ctypes as c
import ctypes.util
from functools import lru_cache
import os
from pathlib import Path
import threading

import torch

_LOCK = threading.Lock()


def _r100_signatures():
    # Compile the 17 fixed convolution geometries once. Constants remove integer
    # division from implicit image indexing. Generic kernels cover diagnostic shapes.
    signatures = {(3, 112, 112, 64, 3, 3, 1, 1, 1, 1, 112, 112, 64, 0)}
    for c, h, m in [(64, 112, 64), (64, 56, 128), (128, 28, 256), (256, 14, 512)]:
        signatures.add((c, h, h, m, 3, 3, 1, 1, 1, 1, h, h, 64, 1))
        signatures.add((m, h, h, m, 3, 3, 2, 2, 1, 1, h // 2, h // 2, 64, 1))
        signatures.add((c, h, h, m, 1, 1, 2, 2, 0, 0, h // 2, h // 2, 64, 1))
        signatures.add((m, h // 2, h // 2, m, 3, 3, 1, 1, 1, 1, h // 2, h // 2, 64, 1))
    return tuple(sorted(signatures))


SIGNATURES = _r100_signatures()
SPECIALIZED = {(signature, split): f"r100_{index}_{'split' if split else 'half'}"
               for index, signature in enumerate(SIGNATURES) for split in [True, False]}


def _source():
    source = (Path(__file__).parent / "packed.cu").read_text(encoding="utf-8")
    for (signature, split), name in SPECIALIZED.items():
        constants = ",".join(str(value) for value in signature)
        source += f'\nextern "C" __global__ void {name}(const float* X,const unsigned char* q,const __half* s,const __half* w,float* Y,int N) {{ convolution<{str(split).lower()}>(X,q,s,w,Y,N,{constants}); }}\n'
    return source


def _nvrtc_library():
    libdir = Path(torch.__file__).parent / "lib"
    if os.name == "nt":
        candidates = sorted(libdir.glob("nvrtc64_*_0.dll"))
    else:
        candidates = sorted(libdir.glob("libnvrtc.so*"))
        candidates += sorted(libdir.parent.parent.glob("nvidia/cuda_nvrtc/lib/libnvrtc.so*"))
    for path in candidates:
        if path.is_file():
            return c.CDLL(str(path))
    name = ctypes.util.find_library("nvrtc")
    if name:
        return c.CDLL(name)
    raise RuntimeError("Packed CUDA runtime requires NVIDIA NVRTC (included with the tested CUDA PyTorch wheel)")


def _cuda_include():
    candidates = []
    if os.environ.get("CUDA_PATH"):
        candidates.append(Path(os.environ["CUDA_PATH"]) / "include")
    candidates += sorted(Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA").glob("v*/include"), reverse=True)
    candidates += [Path("/usr/local/cuda/include")]
    for path in candidates:
        if (path / "mma.h").is_file() and (path / "cuda_fp16.h").is_file():
            return path
    raise RuntimeError("Packed tensor-core kernels require CUDA headers mma.h/cuda_fp16.h from a local CUDA Toolkit")


class CudaProgram:
    def __init__(self, source, device):
        self.device = torch.device(device)
        self.nvrtc = _nvrtc_library()
        self.driver = c.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        self.module = c.c_void_p()
        self.functions = {}
        self._bind()
        with torch.cuda.device(self.device):
            torch.empty(0, device=self.device)  # Initialize the PyTorch primary context.
            capability = torch.cuda.get_device_capability(self.device)
            if capability < (7, 0):
                raise ValueError("Packed tensor-core kernels require CUDA compute capability 7.0 or newer")
            options = [f"--gpu-architecture=compute_{capability[0]}{capability[1]}",
                       "--std=c++17", f"--include-path={_cuda_include()}"]
            program = c.c_void_p()
            self._rtc(self.nvrtc.nvrtcCreateProgram(c.byref(program), source.encode(), b"packed_arcface.cu", 0, None, None))
            try:
                encoded = [item.encode() for item in options]
                code = self.nvrtc.nvrtcCompileProgram(program, len(encoded), (c.c_char_p * len(encoded))(*encoded))
                if code:
                    size = c.c_size_t()
                    self._rtc(self.nvrtc.nvrtcGetProgramLogSize(program, c.byref(size)))
                    log = c.create_string_buffer(size.value)
                    self._rtc(self.nvrtc.nvrtcGetProgramLog(program, log))
                    raise RuntimeError("Packed CUDA compilation failed: " + log.value.decode(errors="replace"))
                size = c.c_size_t()
                self._rtc(self.nvrtc.nvrtcGetPTXSize(program, c.byref(size)))
                ptx = c.create_string_buffer(size.value)
                self._rtc(self.nvrtc.nvrtcGetPTX(program, ptx))
                self._driver(self.driver.cuModuleLoadData(c.byref(self.module), ptx))
            finally:
                self.nvrtc.nvrtcDestroyProgram(c.byref(program))

    def _bind(self):
        rtc_signatures = {
            "nvrtcCreateProgram": [c.POINTER(c.c_void_p), c.c_char_p, c.c_char_p, c.c_int, c.c_void_p, c.c_void_p],
            "nvrtcCompileProgram": [c.c_void_p, c.c_int, c.POINTER(c.c_char_p)],
            "nvrtcGetProgramLogSize": [c.c_void_p, c.POINTER(c.c_size_t)],
            "nvrtcGetProgramLog": [c.c_void_p, c.c_char_p],
            "nvrtcGetPTXSize": [c.c_void_p, c.POINTER(c.c_size_t)],
            "nvrtcGetPTX": [c.c_void_p, c.c_char_p],
            "nvrtcDestroyProgram": [c.POINTER(c.c_void_p)],
            "nvrtcGetErrorString": [c.c_int],
        }
        for name, args in rtc_signatures.items():
            getattr(self.nvrtc, name).argtypes = args
        self.nvrtc.nvrtcGetErrorString.restype = c.c_char_p
        self.driver.cuModuleLoadData.argtypes = [c.POINTER(c.c_void_p), c.c_void_p]
        self.driver.cuModuleGetFunction.argtypes = [c.POINTER(c.c_void_p), c.c_void_p, c.c_char_p]
        self.driver.cuLaunchKernel.argtypes = [c.c_void_p, *([c.c_uint] * 7), c.c_void_p, c.POINTER(c.c_void_p), c.c_void_p]
        self.driver.cuGetErrorName.argtypes = [c.c_int, c.POINTER(c.c_char_p)]

    def _rtc(self, code):
        if code:
            raise RuntimeError(self.nvrtc.nvrtcGetErrorString(code).decode())

    def _driver(self, code):
        if code:
            name = c.c_char_p()
            self.driver.cuGetErrorName(code, c.byref(name))
            raise RuntimeError("Packed CUDA driver error: " + (name.value or str(code).encode()).decode())

    def launch(self, name, grid, block, args):
        with torch.cuda.device(self.device):
            if name not in self.functions:
                function = c.c_void_p()
                self._driver(self.driver.cuModuleGetFunction(c.byref(function), self.module, name.encode()))
                self.functions[name] = function
            values = [c.c_void_p(item.data_ptr()) if isinstance(item, torch.Tensor)
                      else c.c_void_p() if item is None else c.c_int(item) for item in args]
            pointers = (c.c_void_p * len(values))(*[c.cast(c.byref(item), c.c_void_p) for item in values])
            stream = c.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
            self._driver(self.driver.cuLaunchKernel(self.functions[name], *grid, *block, 0, stream, pointers, None))


@lru_cache(maxsize=8)
def kernels(device_index):
    with _LOCK:
        return CudaProgram(_source(), torch.device("cuda", device_index))


def packed_conv(x, codes, scales, dense, *, out_channels, kernel_size, stride, padding, group_size=64, split=True):
    if x.device.type != "cuda" or x.dtype != torch.float32 or x.ndim != 4 or not x.is_contiguous():
        raise ValueError("Packed CUDA convolution requires contiguous CUDA float32 NCHW input")
    if x.requires_grad and torch.is_grad_enabled():
        raise ValueError("Packed CUDA operators support inference only")
    n, channels, height, width = x.shape
    kh, kw = kernel_size
    sh, sw = stride
    ph, pw = padding
    if min(channels, height, width, kh, kw, sh, sw) <= 0 or min(ph, pw) < 0:
        raise ValueError("Invalid packed convolution geometry")
    oh, ow = (height + 2 * ph - kh) // sh + 1, (width + 2 * pw - kw) // sw + 1
    if n <= 0 or oh <= 0 or ow <= 0:
        raise ValueError("Invalid packed convolution shape")
    tensors = [tensor for tensor in [codes, scales, dense] if tensor is not None]
    if not tensors or any(tensor.device != x.device or not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("Packed buffers must be contiguous and on the input device")
    inner = channels * kh * kw
    if group_size <= 0 or out_channels <= 0:
        raise ValueError("Invalid packed channel/group size")
    if max(x.numel(), n * out_channels * oh * ow, out_channels * inner) >= 2**31:
        raise ValueError("Packed convolution exceeds 32-bit kernel indexing")
    if codes is not None:
        if dense is not None or scales is None or codes.dtype != torch.uint8 or scales.dtype != torch.float16:
            raise ValueError("Use base-3 uint8 codes and FP16 scales without a dense shadow")
        if codes.numel() != (out_channels * inner + 4) // 5 or scales.numel() != out_channels * ((inner + group_size - 1) // group_size):
            raise ValueError("Packed buffers disagree with convolution dimensions")
    elif scales is not None or dense is None or dense.dtype != torch.float16 or dense.numel() != out_channels * inner:
        raise ValueError("Dense exclusions must be FP16 with the exact convolution shape")
    out = torch.empty((n, out_channels, oh, ow), dtype=torch.float32, device=x.device)
    program = kernels(x.device.index)
    signature = (channels, height, width, out_channels, kh, kw, sh, sw, ph, pw, oh, ow, group_size, int(codes is not None))
    if (signature, split) in SPECIALIZED:
        program.launch(SPECIALIZED[(signature, split)],
                       ((n * oh * ow + 63) // 64, (out_channels + 31) // 32, 1), (256, 1, 1),
                       [x, codes, scales, dense, out, n])
        return out
    name = "packed_conv_split" if split else "packed_conv_half"
    program.launch(name, ((n * oh * ow + 63) // 64, (out_channels + 31) // 32, 1), (256, 1, 1),
                   [x, codes, scales, dense, out,
                    n, channels, height, width, out_channels, kh, kw, sh, sw, ph, pw, oh, ow, group_size,
                    int(codes is not None)])
    return out


def dense_linear(x, weight, bias):
    if x.device.type != "cuda" or x.dtype != torch.float32 or x.ndim != 2 or not x.is_contiguous():
        raise ValueError("Packed dense linear requires contiguous CUDA float32 matrix input")
    if weight.dtype != torch.float16 or weight.device != x.device or weight.ndim != 2 or weight.shape[1] != x.shape[1] or not weight.is_contiguous():
        raise ValueError("Dense exclusion must remain FP16 on the input device")
    if x.requires_grad and torch.is_grad_enabled():
        raise ValueError("Packed CUDA operators support inference only")
    if min(*x.shape, weight.shape[0]) <= 0 or max(x.numel(), weight.numel(), x.shape[0] * weight.shape[0]) >= 2**31:
        raise ValueError("Invalid packed linear dimensions or 32-bit index overflow")
    if bias is not None and (bias.dtype != torch.float32 or bias.device != x.device or tuple(bias.shape) != (weight.shape[0],) or not bias.is_contiguous()):
        raise ValueError("Linear bias must be contiguous float32 on the input device")
    out = torch.empty((x.shape[0], weight.shape[0]), dtype=torch.float32, device=x.device)
    kernels(x.device.index).launch("dense_linear", (weight.shape[0], x.shape[0], 1), (256, 1, 1),
                                  [x, weight, bias, out,
                                   x.shape[0], x.shape[1], weight.shape[0], int(bias is not None)])
    return out
