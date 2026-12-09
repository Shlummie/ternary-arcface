# Packed weights during inference

This document records the original v0.2.0 tiled backend. The newer
`packed-cuda-fast` option is 7.50x faster at batch 1 and 6.70x at batch 32
in a fresh comparison, with the same resident model bytes and a small CPLFW
precision loss. See [RUNTIME_FAST.md](RUNTIME_FAST.md) for the v0.3.0 results,
CUDA graph memory accounting, and installation instructions.

The optional `packed-cuda` backend executes the unchanged released R100 weights
while keeping their compressed representation resident on the GPU. It stores
**38,376,236 bytes of model tensors**, versus **260,904,400 bytes** with the
original FP32 unpacking loader: **85.29% less model tensor memory**.

This is a runtime change. Parameter count, ternary codes, scales, dense
exclusions, input normalization, and benchmark protocol are unchanged. The model
still has 65,156,160 parameters, of which 52,228,096 are ternary.

## Measured memory and execution

The same artifact was measured in separate fresh processes, on native Windows
10, an RTX 5070 Ti, PyTorch 2.8.0+cu128, NVRTC 12.8, and CUDA 12.1 headers.
Decimal MB are used throughout.

| Quantity | Original unpacked backend | Packed CUDA backend |
| --- | ---: | ---: |
| Resident model tensors | 260.90 MB | 38.38 MB |
| Peak GPU allocation, batch 1 | 324.54 MB | 48.28 MB |
| Peak GPU allocation, batch 32 | 657.06 MB | 351.60 MB |
| Mean forward latency, batch 1 | 11.58 ms | 18.44 ms |
| Mean forward latency, batch 32 | 26.49 ms | 88.07 ms |
| Forward throughput, batch 32 | 1,208.05 images/s | 363.36 images/s |

The measured peak allocation reductions are 85.12% for batch 1 and 46.49% for
batch 32. Activations are still FP32 and grow with the batch. These are PyTorch
allocation figures including weights, inputs, activations, and workspaces, not
the minimum total VRAM needed for a CUDA process. CUDA context, compiled GPU
code, driver memory, and other processes are outside these counters. No smaller
GPU was tested.

The current implementation exchanges speed for memory: 1.59 times the original
latency at batch 1 and 3.32 times at batch 32. Timing uses real resident inputs,
one network view, five warmups, and twenty synchronized measurements. Image
decoding, H2D/D2H transfers, and horizontal-flip augmentation are excluded.
Allocator-reserved bytes and host process memory are recorded separately in
the evidence.

## How it keeps weights small

All 102 ternary convolution tensors remain base-3 bytes with group-64 FP16
scales. Each CUDA thread block decodes only a 32x32 weight tile into shared
memory, samples the corresponding activation tile directly from the image
tensor, and computes with Tensor Cores. It never allocates a complete dense
weight matrix or an im2col tensor. The first convolution and final FC remain
dense FP16. The FC reads half weights into registers for FP32 arithmetic,
without an FP32 matrix copy. Small normalization parameters and statistics
remain FP32; integer buffers retain their type.

The loader constructs the architecture on PyTorch's meta device before
assigning packed buffers. It does not temporarily build a full FP32 model on
the CPU or GPU. It checks the artifact hash, packed descriptors, code counts,
grouped scale dimensions, storage accounting, and exact state shapes.

The default `packed_precision="split"` represents each FP32 activation tile as
a rounded FP16 value and an FP16 residual, with separate FP32 accumulation.
Outputs approximate FP32 and are not bitwise identical. This is floating
Tensor Core arithmetic; no multiplication-free or native integer ternary
acceleration is claimed. `packed_precision="half"` is an experimental one-part
option and has not received the complete five-benchmark validation.

## Accuracy validation

The runtime validation uses the five existing locked benchmarks, their original
MXNet decoded pixels, contiguous ten-fold threshold protocol, and raw original
plus flip outputs summed in float64 and normalized. No training, fitting,
weight changes, or benchmark-based runtime setting selection occurred.

The primary run originally omitted embedding file hashes. Its retained
reference files were hashed and locked in `configs/runtime.json` before the
completed runtime validation. CALFW/CPLFW reference hashes also match their
historical evidence. All five retained reference arrays reproduce their
recorded accuracy before the packed comparison.

The exact measured packed scores and embedding comparisons are retained in
`results/evidence/packed_runtime_20261001T180711_27f34a62.json`. The first
attempt is preserved separately with its failed reference-hash lookup, rather
than being reported as a completed run.

| Benchmark | Unpacked ternary accuracy (%) | Packed CUDA accuracy (%) |
| --- | ---: | ---: |
| LFW | 99.7833 | 99.7833 |
| CFP-FP | 97.5143 | 97.5143 |
| AgeDB-30 | 97.6167 | 97.6167 |
| CALFW | 95.7500 | 95.7500 |
| CPLFW | 92.0833 | 92.0833 |

Across 62,000 normalized face embeddings, the smallest cosine similarity
between packed and retained unpacked outputs was 0.999999998283. All five
population fold standard deviations also match. The complete suite passed
121 tests, including code/scale decoding, convolution tile and byte boundaries,
dense exclusions, malformed buffer rejection, and real R100 inference.

## Use the backend

The original local v0.2.0 release wheel includes the CUDA source, loader, and
example. The historical Hugging Face v0.1.1 wheel predates this backend. The
current public v0.3.0 package includes both accurate and fast packed backends;
see [RUNTIME_FAST.md](RUNTIME_FAST.md) for its published installation command.
The retained local v0.2.0 package can still be used below.

With compatible CUDA PyTorch installed, install the local wheel in your chosen
Python environment:

```powershell
python -m pip install releases/huggingface/arcface-r100-ternary-v0.2.0/ternary_arcface_inference-0.2.0-py3-none-any.whl
```

```python
import torch
from ternary_arcface.hub import TernaryArcFace, load_aligned_face

model = TernaryArcFace.from_pretrained(
    "releases/huggingface/arcface-r100-ternary-v0.2.0",
    device="cuda", backend="packed-cuda",
)
pixels = torch.stack([load_aligned_face("aligned_face.png")])
embedding = model.embed(pixels)
```

`model.embed` accepts already aligned 112x112 RGB uint8 or raw floating pixels
in [0,255], moves inputs to the GPU, disables autocast, applies the existing
flip protocol, and returns float64 unit embeddings. Direct `model(pixels)`
returns raw FP32 features and requires CUDA inputs. Keep the model in evaluation
mode and do not cast its packed buffers to other dtypes. Training is unsupported.

The packed backend needs NVIDIA compute capability 7.0 or newer, NVRTC from the
CUDA PyTorch installation or system, and CUDA Toolkit headers `mma.h` and
`cuda_fp16.h` located through `CUDA_PATH` or a standard toolkit location. The
tested path compiles CUDA code on first load, without a host C++ compiler or
additional Python package. Only the stated Windows/GPU combination was tested;
Linux and other GPUs are unverified. CPU inference uses `backend="unpacked"`.

## Reproduce

```powershell
.venv/Scripts/python.exe scripts/benchmark_packed_runtime.py
.venv/Scripts/python.exe -m pytest -q
```

Reproduction requires the retained packed artifact, benchmark bins and decoded
caches, reference embedding files, and validation inputs described elsewhere
in this research repository. Source files and config are hashed at the start
and checked again at completion. Every run gets a fresh directory, with exact
data/model hashes, per-fold accuracy, normalized embedding comparison, separate
process memory/speed measurements, and environment information.
