"""Validate packed resident execution, five frozen benchmarks, and isolated memory/speed."""
import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from _bootstrap import ROOT
from ternary_arcface.data.verification import BinPairs
from ternary_arcface.eval.runner import embed_dataset, pixels_tensor
from ternary_arcface.eval.verification import evaluate_pairs, cosine_comparison
from ternary_arcface.packing.artifact import load_ternary_model
from ternary_arcface.runtime.model import load_packed_model, resident_storage
from ternary_arcface.utils import configure, environment, new_run, save_json, sha256


def process_memory():
    if sys.platform != "win32":
        import resource
        return {"peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)}
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise OSError("Cannot read local process memory counters")
    return {"rss_bytes": counters.WorkingSetSize, "peak_rss_bytes": counters.PeakWorkingSetSize}


@torch.inference_mode()
def memory_worker(backend, output, config):
    configure(20261001)
    path = ROOT / config["artifact"]
    start = time.perf_counter()
    if backend in ["packed", "fast"]:
        precision = "split" if config.get("backend") == "packed-cuda-fast" else config["activation_precision"]
        model, manifest, _ = load_packed_model(path, precision=precision, strategy="fast" if backend == "fast" else "tiled")
    else:
        model, manifest, _ = load_ternary_model(path, "cuda")
    if manifest["file_sha256"] != config["artifact_sha256"]:
        raise ValueError("Measured model changed")
    load_seconds = time.perf_counter() - start
    source = np.load(ROOT / "data/validation_ms1mv2/rgb_inputs.npy", mmap_mode="r")
    rows = []
    for batch_size in [1, config["batch_size"]]:
        if backend == "fast":
            model.clear_cuda_graph()
            torch.cuda.empty_cache()
        pixels = pixels_tensor(np.asarray(source[:batch_size]).copy(), "cuda")
        torch.cuda.reset_peak_memory_stats()
        first_start = time.perf_counter()
        model(pixels)
        torch.cuda.synchronize()
        first_forward_seconds = time.perf_counter() - first_start
        for _ in range(config["warmup_iterations"] - 1):
            model(pixels)
        torch.cuda.synchronize()
        initialization_peak = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        latencies = []
        gpu_latencies = []
        for _ in range(config["timing_iterations"]):
            torch.cuda.synchronize()
            event_start, event_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start = time.perf_counter()
            event_start.record()
            result = model(pixels)
            event_end.record()
            torch.cuda.synchronize()
            latencies.append(1000 * (time.perf_counter() - start))
            gpu_latencies.append(event_start.elapsed_time(event_end))
            del result
        graph_memory = model.graph_memory() if backend == "fast" else {"pool_reserved_bytes": 0, "pool_active_bytes": 0}
        steady_peak = torch.cuda.max_memory_allocated()
        rows.append({"batch_size": batch_size, "synchronized_latency_ms_mean": float(np.mean(latencies)),
                     "first_forward_and_capture_seconds": first_forward_seconds,
                     "synchronized_latency_ms_p95": float(np.quantile(latencies, .95)),
                     "cuda_event_latency_ms_mean": float(np.mean(gpu_latencies)),
                     "images_per_second": 1000 * batch_size / float(np.mean(latencies)),
                     "peak_allocated_gpu_bytes": max(steady_peak, initialization_peak) if backend == "fast" else steady_peak,
                     "initialization_peak_allocated_gpu_bytes": initialization_peak,
                     "steady_state_peak_allocated_gpu_bytes": steady_peak,
                     "peak_reserved_gpu_bytes": torch.cuda.max_memory_reserved(),
                     "allocated_after_forward_gpu_bytes": torch.cuda.memory_allocated(),
                     "graph_memory": graph_memory,
                     "retained_tensor_and_graph_pool_bytes": torch.cuda.memory_allocated() + graph_memory["pool_reserved_bytes"] - graph_memory["pool_active_bytes"],
                     "process_memory": process_memory()})
        del pixels
        torch.cuda.empty_cache()
    record = {"backend": backend, "model_sha256": manifest["file_sha256"],
              "load_and_compile_seconds": load_seconds, "resident_model_storage": resident_storage(model),
              "rows": rows, "environment": environment(20261001),
              "timing_scope": "Same model and real resident GPU inputs; single view; excludes image decoding, H2D, D2H, and flip; synchronized wall clock; separate fresh process per backend",
              "memory_scope": "PyTorch GPU allocation including model, inputs, activations, and workspaces; excludes CUDA context/code/driver and unrelated processes. Host working-set memory includes runtime/compiler overhead.",
              "floating_weight_shadows": backend == "unpacked",
              "graph_memory_scope": "Graph capture peaks are included for fast. Inactive blocks in a live graph pool remain physically reserved and are counted separately; replay-only allocated bytes must not be interpreted as complete inference memory."}
    save_json(output, record)
    print(json.dumps({"backend": backend, "resident_model_bytes": record["resident_model_storage"]["total_bytes"], "rows": rows}, indent=2), flush=True)


def reference_embeddings(name, expected_sha256):
    if name in ["lfw", "cfp_fp", "agedb_30"]:
        record = json.loads((ROOT / "results/evidence/ternary_distill_codes_g64_20261001T035343_332e1b1c.json").read_text())
        row = next(row for row in record["results"] if row["dataset"] == name)
        file = ROOT / "results" / record["run_id"] / f"{name}_embeddings.npy"
    else:
        record = json.loads((ROOT / "results/evidence/fresh_benchmark_20261001T035642_2477099a.json").read_text())
        row = next(row for row in record["results"] if row["dataset"] == name and row["model_label"] == "distill_codes_g64")
        file = ROOT / "results" / record["run_id"] / f"{name}_distill_codes_g64_embeddings.npy"
    # The primary run predates recorded embedding hashes. Freeze those retained
    # files in runtime.json; the two fresh runs also have historical hashes.
    if row.get("embeddings_sha256", expected_sha256) != expected_sha256 or sha256(file) != expected_sha256:
        raise ValueError("Frozen unpacked reference embeddings changed")
    return np.load(file, allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-worker", choices=["packed", "unpacked", "fast"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/runtime.json")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text())
    if args.memory_worker:
        if args.output is None:
            raise ValueError("Memory worker requires an output path")
        memory_worker(args.memory_worker, args.output, config)
        return
    configure(20261001)
    path = ROOT / config["artifact"]
    if sha256(path / "model.tarc") != config["artifact_sha256"]:
        raise ValueError("Frozen runtime artifact changed")
    for name in config["datasets"]:
        reference_embeddings(name, config["unpacked_reference_sha256"][name])
    fast = config.get("backend") == "packed-cuda-fast"
    if fast:
        qa = json.loads((ROOT / "results/evidence/packed_runtime_fast_numerical_qa.json").read_text())
        if qa.get("status") != "passed" or qa.get("config_sha256") != sha256(config_path):
            raise ValueError("Complete CASIA numerical QA is required before fast verification benchmarks")
    run = new_run("packed_runtime_fast" if fast else "packed_runtime")
    source_files = ["src/ternary_arcface/hub.py", "src/ternary_arcface/runtime/model.py",
                    "src/ternary_arcface/runtime/cuda.py", "src/ternary_arcface/runtime/packed.cu",
                    "src/ternary_arcface/eval/runner.py", "src/ternary_arcface/eval/verification.py",
                    "src/ternary_arcface/data/verification.py", "scripts/benchmark_packed_runtime.py",
                    "src/ternary_arcface/runtime/fast.py", "src/ternary_arcface/runtime/blas.py",
                    str(config_path.relative_to(ROOT)).replace("\\", "/")]
    if fast:
        source_files.append("results/evidence/packed_runtime_fast_numerical_qa.json")
    record = {"kind": "packed_runtime", "run_id": run.name, "status": "started",
              "settings": config, "config_sha256": sha256(config_path), "results": [],
              "source_file_sha256": {name: sha256(ROOT / name) for name in source_files},
              "benchmarks_used_for_fitting_or_setting_selection": False, "model_weights_changed": False}
    evidence = ROOT / "results/evidence" / f"{run.name}.json"

    def save():
        save_json(run / "metrics.json", record)
        save_json(evidence, record)

    save()
    try:
        for backend in (["unpacked", "packed", "fast"] if fast else ["unpacked", "packed"]):
            file = run / f"{backend}_memory.json"
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--memory-worker", backend,
                            "--output", str(file), "--config", str(config_path)], cwd=ROOT, check=True)
            record[backend + "_performance"] = json.loads(file.read_text())
            save()
        model, manifest, load_seconds = load_packed_model(path, precision="split" if fast else config["activation_precision"], strategy="fast" if fast else "tiled")
        record.update({"runtime": model.packed_runtime, "model_sha256": manifest["file_sha256"],
                       "load_and_compile_seconds": load_seconds, "environment": environment(20261001)})
        published = json.loads((path / "evaluation.json").read_text())
        for name in config["datasets"]:
            directory = ROOT / ("data/benchmarks_ms1mv2" if name in ["lfw", "cfp_fp", "agedb_30"] else "data/benchmarks_casia_fresh")
            data_manifest = json.loads((directory / "manifest.json").read_text())
            info = data_manifest["files"][name + ".bin"]
            dataset = BinPairs(directory / f"{name}.bin", name, info["sha256"], info["decoded_rgb"])
            if dataset.decoded is None:
                raise ValueError("Locked original MXNet pixels are required")
            embeddings, timing = embed_dataset(model, dataset, "cuda", "fp32", config["batch_size"], True)
            metrics = evaluate_pairs(embeddings, dataset.labels)
            reference = reference_embeddings(name, config["unpacked_reference_sha256"][name])
            original = next(row for row in published["results"] if row["dataset"] == name)
            file = run / f"{name}_packed_embeddings.npy"
            np.save(file, embeddings, allow_pickle=False)
            row = {"dataset": name, **metrics, "timing": timing,
                   "dataset_bin_sha256": dataset.sha256, "decoded_rgb_sha256": info["decoded_rgb"]["sha256"],
                   "original_fp32_accuracy_percent": original["fp32"]["accuracy_percent"],
                   "published_unpacked_ternary_accuracy_percent": original["ternary"]["accuracy_percent"],
                   "drop_vs_original_fp32_percentage_points": original["fp32"]["accuracy_percent"] - metrics["accuracy_percent"],
                   "drop_vs_unpacked_ternary_percentage_points": original["ternary"]["accuracy_percent"] - metrics["accuracy_percent"],
                   "embedding_comparison_to_unpacked": cosine_comparison(reference, embeddings),
                   "embeddings_sha256": sha256(file)}
            record["results"].append(row)
            save()
            print(f"PACKED {name}: {metrics['accuracy_percent']:.4f}% vs unpacked {original['ternary']['accuracy_percent']:.4f}%; drop {row['drop_vs_unpacked_ternary_percentage_points']:.4f} pp", flush=True)
            del dataset, embeddings, reference
        if any(sha256(ROOT / name) != digest for name, digest in record["source_file_sha256"].items()):
            raise ValueError("Runtime implementation changed while measuring")
        record["status"] = "evaluated"
        record["accuracy_scores_exactly_match_unpacked"] = all(row["drop_vs_unpacked_ternary_percentage_points"] == 0 for row in record["results"])
        record["maximum_drop_vs_unpacked_percentage_points"] = max(row["drop_vs_unpacked_ternary_percentage_points"] for row in record["results"])
        if fast:
            record["predeclared_accuracy_tolerance_passed"] = record["maximum_drop_vs_unpacked_percentage_points"] <= config["maximum_runtime_accuracy_drop_percentage_points"]
    except Exception as exc:
        record.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        save()
    print("Packed runtime evidence: " + str(evidence), flush=True)


if __name__ == "__main__":
    main()
