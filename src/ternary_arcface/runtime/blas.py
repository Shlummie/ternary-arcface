"""FP16 dense FC inputs/weights with FP32 output and accumulation through cuBLAS."""
import ctypes as c
import ctypes.util
import os
from pathlib import Path

import torch


class DenseBlas:
    """One handle and explicit workspace per fast model; no floating weight cache."""

    def __init__(self, device):
        self.device = torch.device(device)
        libdir = Path(torch.__file__).parent / "lib"
        candidates = sorted(libdir.glob("cublas64_*.dll" if os.name == "nt" else "libcublas.so*"))
        if os.name != "nt":
            candidates += sorted(libdir.parent.parent.glob("nvidia/cublas/lib/libcublas.so*"))
        location = next((str(path) for path in candidates if path.is_file()), None)
        location = location or ctypes.util.find_library("cublas")
        if not location:
            raise RuntimeError("The fast packed backend needs cuBLAS from CUDA PyTorch")
        self.lib = c.CDLL(location)
        self.lib.cublasCreate_v2.argtypes = [c.POINTER(c.c_void_p)]
        self.lib.cublasDestroy_v2.argtypes = [c.c_void_p]
        self.lib.cublasSetStream_v2.argtypes = [c.c_void_p, c.c_void_p]
        self.lib.cublasSetWorkspace_v2.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t]
        self.lib.cublasSetMathMode.argtypes = [c.c_void_p, c.c_int]
        self.lib.cublasGemmEx.argtypes = [c.c_void_p, *([c.c_int] * 5), c.c_void_p,
                                        c.c_void_p, c.c_int, c.c_int, c.c_void_p, c.c_int, c.c_int,
                                        c.c_void_p, c.c_void_p, *([c.c_int] * 4)]
        self.handle = c.c_void_p()
        with torch.cuda.device(self.device):
            self._check(self.lib.cublasCreate_v2(c.byref(self.handle)))
            # CUDA 12.x enum: disallow reduced-precision accumulation/reduction.
            self._check(self.lib.cublasSetMathMode(self.handle, 16))
            self.workspace = torch.empty(4 * 1024**2, dtype=torch.uint8, device=self.device)

    @staticmethod
    def _check(status):
        if status:
            raise RuntimeError(f"Packed cuBLAS call failed with status {status}")

    def close(self):
        if self.handle.value:
            with torch.cuda.device(self.device):
                self._check(self.lib.cublasDestroy_v2(self.handle))
            self.handle = c.c_void_p()
            self.workspace = None

    def __del__(self):
        # The CUDA context may already be unavailable at interpreter shutdown.
        try:
            self.close()
        except Exception:
            pass

    def linear(self, x, weight, bias):
        if (x.device != self.device or x.dtype != torch.float16 or x.ndim != 2 or not x.is_contiguous() or
                weight.device != self.device or weight.dtype != torch.float16 or weight.ndim != 2 or
                weight.shape[1] != x.shape[1] or not weight.is_contiguous()):
            raise ValueError("Fast FC requires contiguous CUDA FP16 input and dense exclusion")
        if min(*x.shape, weight.shape[0]) <= 0 or max(x.numel(), weight.numel()) >= 2**31:
            raise ValueError("Invalid fast FC dimensions")
        n, k = x.shape
        m = weight.shape[0]
        with torch.cuda.device(self.device):
            stream = c.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
            self._check(self.lib.cublasSetStream_v2(self.handle, stream))
            self._check(self.lib.cublasSetWorkspace_v2(self.handle, c.c_void_p(self.workspace.data_ptr()), self.workspace.numel()))
            output = torch.empty((n, m), dtype=torch.float32, device=self.device)
            alpha, beta = c.c_float(1), c.c_float(0)
            # CUDA_R_16F=2, CUDA_R_32F=0, CUBLAS_COMPUTE_32F=68.
            # Row-major Y=X W^T becomes column-major Y^T=W X^T.
            self._check(self.lib.cublasGemmEx(
                self.handle, 1, 0, m, n, k, c.byref(alpha), c.c_void_p(weight.data_ptr()), 2, k,
                c.c_void_p(x.data_ptr()), 2, k, c.byref(beta), c.c_void_p(output.data_ptr()), 0, m, 68, -1))
        return output if bias is None else output + bias
