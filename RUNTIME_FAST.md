# Faster packed CUDA inference

The optional `backend="packed-cuda-fast"` reduces single-face forward latency
from **19.02 ms to 2.54 ms** and batch-32 latency from **91.52 ms to 13.65 ms**
relative to the first packed CUDA implementation: **7.50x and 6.70x faster**.
It retains the same **38,376,236 bytes of model tensors**. Four verification
means match; CPLFW falls from 92.0833% to 92.0167%, a net four pairs out of
6,000. The original `packed-cuda` backend remains available.

This changes execution, with mixed FP16 activations and temporary decoding of
one convolution layer. It does not change the checkpoint, parameter count,
ternary codes, grouped scales, dense exclusions, or verification protocol.
The clean model SHA256 remains
`0b78825277f92c864564ac738774473a9ab8a49d5a28c75eb504167e85c4668c`.

## Measured speed and GPU memory

The same released ternary artifact and real resident inputs were measured in
fresh processes for each backend on native Windows 10, RTX 5070 Ti,
PyTorch 2.8.0+cu128, bundled NVRTC 12.8, and CUDA 12.1 headers. Decimal MB
are used below. The FP32 column reconstructs this same compressed artifact;
it is not a speed measurement of the original uncompressed checkpoint.

| Quantity | Unpacked FP32 | Original packed CUDA | Fast packed CUDA |
| --- | ---: | ---: | ---: |
| Resident model tensors | 260.90 MB | 38.38 MB | 38.38 MB |
| Mean forward, batch 1 | 12.25 ms | 19.02 ms | 2.54 ms |
| p95 forward, batch 1 | 13.63 ms | 19.70 ms | 2.75 ms |
| Mean forward, batch 32 | 26.92 ms | 91.52 ms | 13.65 ms |
| p95 forward, batch 32 | 27.20 ms | 97.18 ms | 14.13 ms |
| Forward throughput, batch 32 | 1,188.72 images/s | 349.64 images/s | 2,344.23 images/s |
| Peak allocated, including initialization/capture, batch 1 | 324.54 MB | 48.28 MB | 50.06 MB |
| Peak allocated, including initialization/capture, batch 32 | 657.06 MB | 351.60 MB | 209.69 MB |
| Peak reserved after warmup, batch 1 | 383.78 MB | 65.01 MB | 90.18 MB |
| Peak reserved after warmup, batch 32 | 864.03 MB | 371.20 MB | 266.34 MB |

Fast inference is also 4.83x faster at batch 1 and 1.97x faster at batch 32
than the unpacked FP32 backend in this run. These measurements use one network
view, five warmups, and twenty synchronized forwards. Image decoding,
host/device transfers, and horizontal-flip augmentation are excluded. The
full flip-tested verification loop processes approximately 1,075-1,105
faces/s across the five already decoded caches; it is a different timing scope.

CUDA graphs retain private pools: 25.17 MB at batch 1 and 180.36 MB at batch 32.
Logically inactive intermediate blocks remain physically reserved. Replay-only
allocated peaks (43.00 MB and 52.46 MB) therefore understate complete runtime
memory. The table includes capture peaks and reports reserved memory separately.
The cuBLAS workspace adds 4,194,304 bytes outside the model tensor inventory,
and is included in the GPU counters. CUDA context, driver/code memory, and
other processes are outside these PyTorch counters. No smaller GPU was tested.
The fast backend reserves more GPU memory than the original packed backend at
batch 1, and less at batch 32 in this measurement.

First-call warmup/capture takes about 0.261 seconds at batch 1 and 0.117 seconds
at batch 32, separately from loading/NVRTC compilation (2.32 seconds in the
benchmark process). Graph capture is reused for subsequent calls of that shape.

## How execution changed

All 102 ternary convolution tensors remain base-3 byte buffers with group-64
FP16 scales. A CUDA kernel temporarily decodes one layer directly into a
channels-last FP16 tensor, with a maximum decoded weight matrix of 4,718,592
bytes. cuDNN runs the convolution. Scratch allocations can occupy retained
graph-pool blocks, but no full-model floating weight shadow is retained as
model state. The original tiled backend instead decodes 32x32 tiles into
shared memory, and remains documented in [RUNTIME.md](RUNTIME.md).

Convolution and pointwise activations use mixed FP16. BatchNorm parameters and
statistics remain FP32. The original excluded first convolution and final FC
weights remain FP16. The FC calls cuBLAS with FP16 inputs/weights and FP32
accumulation/output, disabling reduced-precision reductions. See the
[cuBLAS GEMM API](https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmex).
This uses ordinary floating arithmetic, not native ternary integer arithmetic.

CUDA graph replay removes repeated Python/kernel-launch overhead. Each model
caches one shape; a batch-size change releases the previous graph and captures
the new one. Returned outputs are cloned, and stream events serialize use of
the shared graph, preserving original/flip and concurrent-stream output values.
Use `cuda_graph=False` for eager execution when shapes change frequently.
The fast path additionally uses the cuDNN/cuBLAS libraries bundled with CUDA
PyTorch. Only the stated Windows/GPU combination has been verified.

## Precision checks and full verification

The precision/layout policy and 0.10-percentage-point maximum accuracy loss
were frozen in [configs/runtime_fast.json](configs/runtime_fast.json) before
benchmark accuracy was measured. Numerical QA on 192 retained CASIA diagnostic
faces passed the predefined minimum cosine of 0.99999: minimum
0.999998836451, mean 0.999999659071. These diagnostics contain no verification
pair labels and were not fitted. Evidence is in
[packed_runtime_fast_numerical_qa.json](results/evidence/packed_runtime_fast_numerical_qa.json).

The five locked datasets use the original MXNet RGB pixels, ten contiguous
folds, threshold selection on the other nine folds, and raw original-plus-flip
features summed and normalized in float64. No weight updates or runtime setting
changes followed benchmark accuracy. A second full run after source cleanup
and state/device guards reproduced the first run's five scores.

| Benchmark | Unpacked / original packed (%) | Fast packed (%) | Loss, percentage points |
| --- | ---: | ---: | ---: |
| LFW | 99.7833 | 99.7833 | 0.0000 |
| CFP-FP | 97.5143 | 97.5143 | 0.0000 |
| AgeDB-30 | 97.6167 | 97.6167 | 0.0000 |
| CALFW | 95.7500 | 95.7500 | 0.0000 |
| CPLFW | 92.0833 | 92.0167 | 0.0667 |

Matching benchmark means do not imply bitwise identical embeddings. Across
62,000 embeddings, the minimum fast/unpacked cosine is 0.999982890145. CPLFW's
0.0667-point loss is within the predeclared 0.10-point tolerance. All five
fast scores are within one percentage point of the original FP32 checkpoint.
These are the existing frozen tests, not a newly acquired independent benchmark.

The final exact timing, memory, folds, model/data hashes, and source fingerprints
are in [packed_runtime_fast_20261001T192433_330a7f63.json](results/evidence/packed_runtime_fast_20261001T192433_330a7f63.json).
The earlier complete run is retained separately. The suite passes 124 tests,
including grouped/byte-boundary decoding, channels-last convolution, FP32 FC
accumulation, and stable R100 graph outputs across streams and batch shapes.

## Install and use

The v0.3.0 package is published at
[shlummi/arcface-r100-ternary](https://huggingface.co/shlummi/arcface-r100-ternary),
Hub commit `0298051866694af95fead4aa779a98fa246c224b`, and retained locally.
The earlier public v0.1.1 wheel predates both packed backends. With compatible
CUDA PyTorch and Toolkit headers installed, install the new wheel into your
chosen environment:

```powershell
python -m pip install "https://huggingface.co/shlummi/arcface-r100-ternary/resolve/0298051866694af95fead4aa779a98fa246c224b/ternary_arcface_inference-0.3.0-py3-none-any.whl"
```

```python
import torch
from ternary_arcface.hub import TernaryArcFace, load_aligned_face

model = TernaryArcFace.from_pretrained(
    "shlummi/arcface-r100-ternary",
    revision="0298051866694af95fead4aa779a98fa246c224b",
    device="cuda", backend="packed-cuda-fast",
)
pixels = torch.stack([load_aligned_face("aligned_face.png")])
embedding = model.embed(pixels)
```

Inputs are already aligned 112x112 RGB crops with raw pixels in [0,255].
`model.embed` returns float64 unit embeddings and uses flip testing by default;
`flip=False` uses one view. Direct `model(pixels)` requires CUDA inputs and
returns FP32 raw features. Keep evaluation mode and original packed buffer
dtypes; training is unsupported. CPU inference uses `backend="unpacked"`.
Use `backend="packed-cuda"` to retain the original higher precision path.
Pass the retained `releases/huggingface/arcface-r100-ternary-v0.3.0` directory
instead of the Hub ID for offline loading. Anonymous download and independent
installation checks passed for all three backends, and the published copy
passed the release's privacy checks.

Independent wheel installation checks and release privacy/inventory validation
are described in [HF_RELEASE.md](HF_RELEASE.md). Reproduce the runtime evidence
with the retained datasets, references, and artifacts using:

```powershell
.venv/Scripts/python.exe scripts/benchmark_packed_runtime.py --config configs/runtime_fast.json
.venv/Scripts/python.exe -m pytest -q
```

The benchmark verifies its numerical-QA prerequisite, immutable weights/pixels,
and source hashes before and after execution. Every attempt is preserved in
its own timestamped directory.
