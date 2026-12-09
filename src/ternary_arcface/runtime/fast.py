"""Mixed-precision cuDNN execution with compressed persistent weights and one graph."""
import threading

import torch
from torch.nn import functional as F

from .blas import DenseBlas
from .cuda import kernels
from .model import PackedConv2d, PackedLinear, PackedR100


class FastConv2d(PackedConv2d):
    def __init__(self, original, value, device, split):
        super().__init__(original, value, device, split)
        self.in_channels = original.in_channels

    def forward(self, x):
        if x.device != (self.codes if self.codes is not None else self.dense_weight).device:
            raise ValueError("Fast convolution inputs and packed buffers must share a CUDA device")
        if self.codes is None:
            if self.dense_weight.dtype != torch.float16:
                raise ValueError("Keep dense exclusions in FP16; do not cast the packed model")
            weight = self.dense_weight
        else:
            if self.codes.dtype != torch.uint8 or self.scales.dtype != torch.float16:
                raise ValueError("Keep packed codes uint8 and scales FP16; do not cast the packed model")
            weight = torch.empty((self.out_channels, self.in_channels, *self.kernel_size),
                                 dtype=torch.float16, device=x.device, memory_format=torch.channels_last)
            count = weight.numel()
            kernels(x.device.index).launch("decode_channels_last", ((count + 255) // 256, 1, 1), (256, 1, 1),
                                          [self.codes, self.scales, weight, self.out_channels, self.in_channels,
                                           *self.kernel_size, self.group_size])
        return F.conv2d(x.to(dtype=torch.float16, memory_format=torch.channels_last), weight,
                        stride=self.stride, padding=self.padding)


class FastLinear(PackedLinear):
    def __init__(self, original, weight, bias, device):
        super().__init__(original, weight, bias, device)
        self.blas = None

    def forward(self, x):
        if self.blas is None:
            self.blas = DenseBlas(self.dense_weight.device)
        return self.blas.linear(x.to(dtype=torch.float16).contiguous(), self.dense_weight, self.bias)

    def _apply(self, fn, recurse=True):
        if self.blas is not None:
            self.blas.close()
            self.blas = None
        return super()._apply(fn, recurse=recurse)


class FastR100(PackedR100):
    def __init__(self):
        super().__init__()
        self.use_cuda_graph = True
        self._graph = self._static_input = self._static_output = self._previous_event = None
        self._graph_lock = threading.RLock()
        self.graph_capture_count = 0

    def _eager(self, pixels):
        # BN parameters/statistics remain FP32; cuDNN/pointwise activations use
        # FP16 and the final FC/output use FP32 accumulation/storage.
        with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
            return super().forward(pixels)

    def clear_cuda_graph(self):
        """Release the previous shape before retaining another graph pool."""
        with self._graph_lock:
            if self._previous_event is not None:
                self._previous_event.synchronize()
            self._graph = self._static_input = self._static_output = self._previous_event = None

    def _apply(self, fn, recurse=True):
        self.clear_cuda_graph()
        return super()._apply(fn, recurse=recurse)

    def load_state_dict(self, *args, **kwargs):
        self.clear_cuda_graph()
        return super().load_state_dict(*args, **kwargs)

    def graph_memory(self):
        if self._graph is None:
            return {"cached_shapes": 0, "pool_reserved_bytes": 0, "pool_active_bytes": 0}
        pool = tuple(self._graph.pool())
        segments = [row for row in torch.cuda.memory_snapshot() if tuple(row.get("segment_pool_id", (0, 0))) == pool]
        return {"cached_shapes": 1, "cached_batch_size": self._static_input.shape[0],
                "pool_reserved_bytes": sum(row["total_size"] for row in segments),
                "pool_active_bytes": sum(row["active_size"] for row in segments),
                "auxiliary_blas_workspace_bytes": 0 if self.fc.blas is None else self.fc.blas.workspace.numel()}

    def _capture(self, pixels):
        self.clear_cuda_graph()
        device = pixels.device
        self._static_input = torch.empty(pixels.shape, dtype=torch.float32, device=device)
        self._static_input.copy_(pixels)
        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._eager(self._static_input)
        current.wait_stream(stream)
        # Free unused eager warm-up blocks before retaining the graph's pool.
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = self._eager(self._static_input)
        self._graph, self._static_output = graph, output
        self.graph_capture_count += 1

    @torch.inference_mode()
    def forward(self, pixels):
        if self.training:
            raise ValueError("Fast packed R100 is inference-only; use model.eval()")
        if (pixels.device != next(self.parameters()).device or pixels.device.type != "cuda" or
                pixels.ndim != 4 or tuple(pixels.shape[1:]) != (3, 112, 112) or pixels.shape[0] == 0):
            raise ValueError("Fast R100 requires a nonempty CUDA N x 3 x 112 x 112 batch")
        with self._graph_lock, torch.cuda.device(pixels.device):
            if not self.use_cuda_graph:
                return self._eager(pixels)
            if self._graph is None or self._static_input.shape != pixels.shape:
                self._capture(pixels)
            current = torch.cuda.current_stream(pixels.device)
            if self._previous_event is not None:
                current.wait_event(self._previous_event)
            self._static_input.copy_(pixels)
            self._graph.replay()
            # Preserve normal forward semantics: later replays cannot overwrite
            # features returned by a previous call (including original+flip).
            result = self._static_output.clone()
            event = torch.cuda.Event()
            event.record(current)
            self._previous_event = event
            return result
