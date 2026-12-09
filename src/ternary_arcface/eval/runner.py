from contextlib import nullcontext
import time
import numpy as np
import torch
from .verification import normalize_embeddings


def precision_context(device, precision):
    if precision == "fp32":
        return nullcontext()
    if precision != "bf16" or torch.device(device).type != "cuda" or not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 baseline requires a CUDA device that supports BF16")
    return torch.autocast("cuda", dtype=torch.bfloat16)


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def pixels_tensor(images, device):
    return torch.from_numpy(images.transpose(0,3,1,2).copy()).to(device,dtype=torch.float32)


@torch.inference_mode()
def embed_dataset(model, dataset, device, precision, batch_size=32, flip=True):
    original = np.empty((len(dataset),512),dtype=np.float32)
    flipped = np.empty_like(original) if flip else None
    started = time.perf_counter()
    inference_seconds = 0.0
    for start in range(0,len(dataset),batch_size):
        stop = min(start+batch_size,len(dataset))
        batch = pixels_tensor(dataset.batch(start,stop),device)
        synchronize(device)
        timed = time.perf_counter()
        with precision_context(device,precision):
            raw = model(batch)
            raw_flip = model(batch.flip(-1)) if flip else None
        synchronize(device)
        inference_seconds += time.perf_counter() - timed
        original[start:stop] = raw.float().cpu().numpy()
        if flip:
            flipped[start:stop] = raw_flip.float().cpu().numpy()
        if start % (batch_size*32) == 0 or stop == len(dataset):
            print(f"{dataset.name}/{precision}: {stop}/{len(dataset)} images",flush=True)
    # InsightFace sums raw original and mirrored embeddings, THEN normalizes.
    # Normalizing each view before summing would change the protocol.
    embedding = normalize_embeddings((original.astype(np.float64) + flipped.astype(np.float64)) if flip else original.astype(np.float64))
    wall_seconds = time.perf_counter() - started
    return embedding, {"processed_face_images":len(dataset),"network_views":len(dataset)*(2 if flip else 1),
                       "flip_test":flip,"wall_seconds":wall_seconds,"network_seconds":inference_seconds,
                       "end_to_end_face_images_per_second":len(dataset)/wall_seconds,
                       "network_views_per_second":len(dataset)*(2 if flip else 1)/inference_seconds}


@torch.inference_mode()
def measure_performance(model, images, device, precision, batch_size=32, warmup=5, repeats=20):
    if warmup < 1 or repeats < 2 or batch_size < 1:
        raise ValueError("Timing requires positive batch size/warmup and at least two repeats")
    batch = pixels_tensor(np.stack([images[i%len(images)] for i in range(batch_size)]),device)
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)

    def timed_inputs(inputs):
        with precision_context(device,precision):
            for _ in range(warmup):
                model(inputs)
            synchronize(device)
            timings = []
            for _ in range(repeats):
                synchronize(device)
                start = time.perf_counter()
                model(inputs)
                synchronize(device)
                timings.append(time.perf_counter()-start)
        return np.array(timings)

    batch_times = timed_inputs(batch)
    single_times = timed_inputs(batch[:1])
    return {"batch_size":batch_size,"warmup_iterations":warmup,"timing_iterations":repeats,
            "throughput_images_per_second":float(batch_size/batch_times.mean()),
            "batch_latency_ms_mean":float(1000*batch_times.mean()),"batch_latency_ms_p95":float(1000*np.quantile(batch_times,.95)),
            "single_image_latency_ms_mean":float(1000*single_times.mean()),"single_image_latency_ms_p95":float(1000*np.quantile(single_times,.95)),
            "peak_allocated_vram_bytes":torch.cuda.max_memory_allocated(device) if cuda else None,
            "peak_reserved_vram_bytes":torch.cuda.max_memory_reserved(device) if cuda else None,
            "timing_scope":"resident GPU inputs, forward only, no decoding/H2D/D2H/flip, synchronized wall-clock",
            "storage_precision":"FP32 parameters", "compute_precision":"FP32 with TF32 disabled" if precision=="fp32" else "BF16 autocast with FP32 parameter storage"}
