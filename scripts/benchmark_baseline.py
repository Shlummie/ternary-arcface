"""Measure the exact checkpoint on all three standard verification datasets."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import torch
from _bootstrap import ROOT
from ternary_arcface.model.checkpoint import load_checkpoint
from ternary_arcface.data.verification import BinPairs, PAIR_COUNTS
from ternary_arcface.eval.verification import evaluate_pairs, cosine_comparison
from ternary_arcface.eval.runner import embed_dataset, measure_performance
from ternary_arcface.utils import configure, environment, new_run, save_json, sha256, effective_bits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/baseline.json")
    parser.add_argument("--device",choices=["cpu","cuda"])
    parser.add_argument("--precision",choices=["fp32","bf16","both"])
    parser.add_argument("--batch-size",type=int)
    parser.add_argument("--check-only",action="store_true",help="Check inputs and gates without benchmarking")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    for key in ["device","batch_size"]:
        if getattr(args,key) is not None:
            config[key] = getattr(args,key)
    if args.precision:
        config["precisions"] = ["fp32","bf16"] if args.precision == "both" else [args.precision]
    if config["batch_size"] < 1:
        raise ValueError("Batch size must be positive")
    configure(config["seed"])
    run = new_run("baseline")
    record = {"kind":"baseline","run_id":run.name,"settings":config,"environment":environment(config["seed"]),
              "status":"started","results":[],"quantization_gate_passed":False}
    try:
        checkpoint = ROOT / config["checkpoint"]
        device = config["device"]
        model, manifest = load_checkpoint(checkpoint,device)
        record["checkpoint"] = manifest
        record["checkpoint_manifest_sha256"] = sha256(checkpoint / "manifest.json")
        record["conversion_validation_sha256"] = sha256(checkpoint / "validation.json")
        data_dir = ROOT / config["benchmarks"]
        datasets_manifest = json.loads((data_dir / "manifest.json").read_text())
        record["datasets"] = datasets_manifest
        locked=json.loads((ROOT/"configs/benchmarks.json").read_text())
        if any(datasets_manifest["files"][name]["sha256"]!=expected for name,expected in locked["observed_file_sha256"].items()):
            raise ValueError("Benchmark version differs from locked MS1MV2 bins; inspect provenance/alignment before proceeding")
        if datasets_manifest.get("decode_evidence",{}).get("selected_decoder")!="original_mxnet":
            raise ValueError("Run decode_benchmarks.py in .venv-mxnet to preserve original JPEG decoding")
        datasets = {name:BinPairs(data_dir/f"{name}.bin",name,datasets_manifest["files"][f"{name}.bin"]["sha256"],datasets_manifest["files"][f"{name}.bin"]["decoded_rgb"]) for name in PAIR_COUNTS}
        for dataset in datasets.values():
            dataset.batch(0,1)  # Check strict 112x112 RGB decoding before any GPU evaluation.
        if args.check_only:
            record["status"] = "inputs_ready_not_benchmarked"
            print(f"Inputs validated: {run}")
            return
        if "fp32" not in config["precisions"]:
            raise ValueError("A full precision FP32 reference is mandatory before BF16 baseline runs")
        sample = datasets["lfw"].batch(0,config["batch_size"])
        for precision in config["precisions"]:
            if device == "cpu" and precision != "fp32":
                raise ValueError("Use --precision fp32 for a CPU-only baseline")
            if torch.device(device).type=="cuda":
                torch.cuda.empty_cache()
            performance = measure_performance(model,sample,device,precision,config["batch_size"],config["warmup_iterations"],config["timing_iterations"])
            for name, dataset in datasets.items():
                if torch.device(device).type=="cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                embedding, timing = embed_dataset(model,dataset,device,precision,config["batch_size"],config["flip_test"])
                metrics = evaluate_pairs(embedding,dataset.labels)
                np.save(run/f"{name}_{precision}_embeddings.npy",embedding,allow_pickle=False)
                np.save(run/f"{name}_labels.npy",dataset.labels,allow_pickle=False)
                measured = {"dataset":name,"precision":precision,"dataset_sha256":dataset.sha256,
                            **metrics,"timing":timing,"performance":performance,
                            "parameter_count":manifest["counts"]["parameter_count"],
                            "embedding_dimension":embedding.shape[1],
                            "weight_file_size_bytes":manifest["files"]["model.safetensors"]["size_bytes"],
                            "actual_weight_file_bits_per_parameter":effective_bits(manifest["files"]["model.safetensors"]["size_bytes"],manifest["counts"]["parameter_count"]),
                            "peak_evaluation_vram_bytes":torch.cuda.max_memory_allocated(device) if torch.device(device).type=="cuda" else None}
                if precision != "fp32":
                    reference = np.load(run/f"{name}_fp32_embeddings.npy",allow_pickle=False)
                    measured["comparison_to_fp32"] = cosine_comparison(reference,embedding)
                record["results"].append(measured)
                save_json(run/"metrics.json",record)
                print(f"{name}/{precision}: {metrics['accuracy_percent']:.4f}% +/- {metrics['std_percent']:.4f}%",flush=True)
                if precision=="fp32" and metrics["accuracy_percent"] < config["minimum_sanity_accuracy_percent"][name]:
                    raise RuntimeError(f"Obviously degraded baseline for {name}; diagnose preprocessing/conversion/evaluation before quantization")
        record["quantization_gate_passed"] = True
        record["status"] = "verified"
        gate = {"passed":True,"baseline_run":str(run.relative_to(ROOT)),"weights_sha256":manifest["files"]["model.safetensors"]["sha256"],
                "dataset_sha256":{name:ds.sha256 for name,ds in datasets.items()},"protocol":{"flip_test":config["flip_test"],"folds":10,"threshold_step":.01},
                "metrics_sha256":None}
        save_json(run/"metrics.json",record)
        gate["metrics_sha256"] = sha256(run/"metrics.json")
        save_json(checkpoint/"baseline_gate.json",gate)
        save_json(ROOT/"results/evidence/baseline_gate.json",gate)
    except Exception as exc:
        record.update(status="blocked",error=f"{type(exc).__name__}: {exc}",quantization_gate_passed=False)
        print(record["error"],flush=True)
        raise
    finally:
        save_json(run/"metrics.json",record)
        save_json(ROOT/"results/evidence/baseline_status.json",record)
        if record["results"]:
            fields = ["dataset","precision","accuracy_percent","std_percent","parameter_count","embedding_dimension","weight_file_size_bytes","actual_weight_file_bits_per_parameter","peak_evaluation_vram_bytes"]
            with (run/"metrics.csv").open("w",newline="",encoding="utf-8") as stream:
                writer = csv.DictWriter(stream,fields,extrasaction="ignore")
                writer.writeheader()
                writer.writerows(record["results"])
        print(f"Saved baseline evidence: {run}",flush=True)


if __name__ == "__main__":
    main()
