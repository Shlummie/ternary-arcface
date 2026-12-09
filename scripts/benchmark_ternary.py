"""Benchmark packed R100 against its exact locally measured FP32 baseline."""
from pathlib import Path
import argparse
import json
import csv
import numpy as np
import torch
from _bootstrap import ROOT
from ternary_arcface.quant.gate import require_baseline
from ternary_arcface.packing.artifact import load_ternary_model
from ternary_arcface.data.verification import BinPairs
from ternary_arcface.eval.runner import embed_dataset,measure_performance
from ternary_arcface.eval.verification import evaluate_pairs,cosine_comparison
from ternary_arcface.utils import configure,new_run,save_json,environment,sha256,effective_bits


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--baseline",type=Path,default=ROOT/"checkpoints/arcface_r100_fp32")
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    parser.add_argument("--precision",choices=["fp32","bf16"],default="fp32")
    parser.add_argument("--batch-size",type=int,default=32)
    parser.add_argument("--label",default="candidate")
    args=parser.parse_args()
    configure()
    gate,baseline,_=require_baseline(ROOT/args.baseline)
    path=ROOT/args.checkpoint
    model,manifest,load_seconds=load_ternary_model(path,args.device)
    if manifest["source"]["fp32_weights_sha256"]!=gate["weights_sha256"] or manifest["source"]["baseline_metrics_sha256"]!=gate["metrics_sha256"]:
        raise ValueError("Packed model does not derive from this exact baseline")
    if manifest["source"]["dataset_sha256"]!=gate["dataset_sha256"]:
        raise ValueError("Packed model's baseline uses different benchmarks")
    baseline_dir=ROOT/gate["baseline_run"]
    data_dir=ROOT/baseline["settings"]["benchmarks"]
    data_manifest=json.loads((data_dir/"manifest.json").read_text())
    datasets={name:BinPairs(data_dir/f"{name}.bin",name,gate["dataset_sha256"][name],data_manifest["files"][f"{name}.bin"]["decoded_rgb"]) for name in ["lfw","cfp_fp","agedb_30"]}
    reference_rows={row["dataset"]:row for row in baseline["results"] if row["precision"]=="fp32"}
    counts=manifest["statistics"]
    artifact_bytes=sum(p.stat().st_size for p in path.iterdir() if p.is_file())
    run=new_run(f"ternary_{args.label}")
    record={"kind":"ternary","run_id":run.name,"label":args.label,"status":"started","results":[],"environment":environment(),
            "settings":manifest["settings"],"inference_precision":args.precision,"reference_precision":"fp32",
            "artifact":manifest,"artifact_directory":str(path.relative_to(ROOT)),"load_unpack_and_transfer_seconds":load_seconds,
            "actual_artifact_directory_bytes":artifact_bytes,"actual_artifact_bits_per_parameter":effective_bits(artifact_bytes,counts["parameter_count"])}
    try:
        performance=measure_performance(model,datasets["lfw"].batch(0,args.batch_size),args.device,args.precision,args.batch_size,5,20)
        for name,dataset in datasets.items():
            if torch.device(args.device).type=="cuda":
                torch.cuda.reset_peak_memory_stats(args.device)
            embedding,timing=embed_dataset(model,dataset,args.device,args.precision,args.batch_size,baseline["settings"]["flip_test"])
            metrics=evaluate_pairs(embedding,dataset.labels)
            reference=np.load(baseline_dir/f"{name}_fp32_embeddings.npy",allow_pickle=False)
            local_accuracy=reference_rows[name]["accuracy_percent"]
            comparison=cosine_comparison(reference,embedding)
            row={"dataset":name,"precision":args.precision,**metrics,"baseline_accuracy_percent":local_accuracy,
                 "absolute_drop_percentage_points":local_accuracy-metrics["accuracy_percent"],
                 "relative_accuracy_retention_percent":100*metrics["accuracy_percent"]/local_accuracy,
                 "embedding_comparison":comparison,**counts,"embedding_dimension":512,
                 "embedding_cosine_mean":comparison["cosine_mean"],"embedding_cosine_min":comparison["cosine_min"],
                 "throughput_images_per_second":performance["throughput_images_per_second"],
                 "batch_latency_ms":performance["batch_latency_ms_mean"],"single_image_latency_ms":performance["single_image_latency_ms_mean"],
                 "weight_file_size_bytes":counts["actual_model_file_size_bytes"],
                 "actual_weight_file_bits_per_parameter":counts["actual_model_file_bits_per_parameter"],
                 "actual_artifact_directory_bytes":artifact_bytes,"actual_artifact_bits_per_parameter":record["actual_artifact_bits_per_parameter"],
                 "timing":timing,"performance":performance,
                 "peak_evaluation_vram_bytes":torch.cuda.max_memory_allocated(args.device) if torch.device(args.device).type=="cuda" else None}
            np.save(run/f"{name}_embeddings.npy",embedding,allow_pickle=False)
            record["results"].append(row)
            save_json(run/"metrics.json",record)
            print(f"{name}: {metrics['accuracy_percent']:.4f}% +/- {metrics['std_percent']:.4f}%, drop {row['absolute_drop_percentage_points']:.4f} pp; cosine {comparison['cosine_mean']:.5f}",flush=True)
        drops={r["dataset"]:r["absolute_drop_percentage_points"] for r in record["results"]}
        record["success_target"]="excellent" if drops["lfw"]<=.25 and drops["cfp_fp"]<=.5 and drops["agedb_30"]<=.5 else (
            "good" if drops["lfw"]<=.5 and drops["cfp_fp"]<=1 and drops["agedb_30"]<=1 else "not_met")
        record["status"]="evaluated"
    except Exception as exc:
        record.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save_json(run/"metrics.json",record)
        save_json(ROOT/"results/evidence"/f"{run.name}.json",record)
        fields=["dataset","precision","accuracy_percent","std_percent","baseline_accuracy_percent","absolute_drop_percentage_points","relative_accuracy_retention_percent","embedding_cosine_mean","embedding_cosine_min","embedding_dimension","parameter_count","ternarized_parameter_count","ternarized_parameter_percent","theoretical_code_bits_per_ternary_weight","actual_codes_and_scales_bits_per_ternary_weight","weight_file_size_bytes","actual_weight_file_bits_per_parameter","actual_artifact_directory_bytes","actual_artifact_bits_per_parameter","throughput_images_per_second","batch_latency_ms","single_image_latency_ms","peak_evaluation_vram_bytes"]
        with (run/"metrics.csv").open("w",newline="",encoding="utf-8") as stream:
            writer=csv.DictWriter(stream,fields,extrasaction="ignore")
            writer.writeheader()
            writer.writerows(record["results"])
        print(f"Saved candidate evidence: {run}",flush=True)


if __name__=="__main__":
    main()
