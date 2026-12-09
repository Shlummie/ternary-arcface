"""Evaluate frozen CALFW/CPLFW protocols without fitting any model parameters."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from _bootstrap import ROOT
from ternary_arcface.model.checkpoint import load_checkpoint
from ternary_arcface.packing.artifact import load_ternary_model
from ternary_arcface.quant.gate import require_baseline
from ternary_arcface.data.verification import BinPairs,decode_rgb
from ternary_arcface.quant.calibration import pixel_hash
from ternary_arcface.eval.runner import embed_dataset
from ternary_arcface.eval.verification import evaluate_pairs,cosine_comparison
from ternary_arcface.utils import configure,new_run,save_json,sha256,environment


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints",type=Path,nargs="+",required=True)
    parser.add_argument("--labels",nargs="+",required=True)
    parser.add_argument("--reference-run",type=Path)
    args=parser.parse_args()
    if len(args.checkpoints)!=len(args.labels) or len(set(args.labels))!=len(args.labels):
        raise ValueError("Checkpoint paths need unique matching labels")
    configure(20261001)
    gate,_,_=require_baseline(ROOT/"checkpoints/arcface_r100_fp32")
    config=json.loads((ROOT/"configs/experiments_distill.json").read_text())
    directory=ROOT/config["fresh_benchmarks"]["directory"]
    manifest=json.loads((directory/"manifest.json").read_text())
    datasets={name:BinPairs(directory/f"{name}.bin",name,manifest["files"][f"{name}.bin"]["sha256"],
        manifest["files"][f"{name}.bin"]["decoded_rgb"]) for name in config["fresh_benchmarks"]["datasets"]}
    lock={"source_url":manifest["source_url"],"files":manifest["files"],"fp32_weights_sha256":gate["weights_sha256"],
        "protocol":config["fresh_benchmarks"],"declared_improvement_config_sha256":sha256(ROOT/"configs/experiments_distill.json")}
    lock_path=ROOT/"results/evidence/fresh_benchmark_lock.json"
    if lock_path.exists() and json.loads(lock_path.read_text())!=lock:
        raise ValueError("Fresh benchmark lock/settings changed")
    if not lock_path.exists(): save_json(lock_path,lock)
    overlap=[]
    fit,diagnostic_rows=[],[]
    for name in ["casia_calibration_1024_128","casia_calibration_128_64"]:
        base=ROOT/"data"/name
        source=json.loads((base/"manifest.json").read_text())
        for row in source["images"]:
            (fit if Path(row["file"]).parts[0]=="train" else diagnostic_rows).append(row)
    encoded_fit={r["encoded_sha256"] for r in fit}
    pixels_fit={r["rgb_sha256"] for r in fit}
    encoded_diagnostic={r["encoded_sha256"] for r in diagnostic_rows}
    pixels_diagnostic={r["rgb_sha256"] for r in diagnostic_rows}
    for name,dataset in datasets.items():
        fit_matches,diagnostic_matches=0,0
        for index,encoded in enumerate(dataset.bins):
            digest=hashlib.sha256(encoded).hexdigest()
            pixels={pixel_hash(decode_rgb(encoded)),pixel_hash(dataset.decoded[index])}
            fit_matches+=int(digest in encoded_fit or bool(pixels&pixels_fit))
            diagnostic_matches+=int(digest in encoded_diagnostic or bool(pixels&pixels_diagnostic))
        overlap.append({"dataset":name,"calibration_content_matches":fit_matches,"diagnostic_content_matches":diagnostic_matches})
    if any(r["calibration_content_matches"] or r["diagnostic_content_matches"] for r in overlap):
        raise ValueError(f"Fresh benchmark contains previously used calibration/diagnostic content: {overlap}")
    run=new_run("fresh_benchmark")
    record={"kind":"fresh_benchmark","run_id":run.name,"status":"started","results":[],"environment":environment(20261001),
        "settings":config["fresh_benchmarks"],"lock":lock,"exact_content_overlap_checks":overlap,
        "model_artifacts":{},"note":"First use of these benchmark protocols in this project; they share LFW identities and are not identity-disjoint datasets."}
    save_json(run/"metrics.json",record)
    try:
        reference_embeddings,reference_rows={},{}
        if args.reference_run:
            reference_path=ROOT/args.reference_run
            reference=json.loads((reference_path/"metrics.json").read_text())
            if reference["status"]!="evaluated" or reference["lock"]!=lock:
                raise ValueError("Fresh FP32 reference uses different locked data/settings")
            reference_rows={r["dataset"]:r for r in reference["results"] if r["model_label"]=="fp32"}
            for name in datasets:
                ref_file=reference_path/f"{name}_fp32_embeddings.npy"
                if sha256(ref_file)!=reference_rows[name]["embeddings_sha256"]:
                    raise ValueError("Saved fresh FP32 embeddings changed")
                reference_embeddings[name]=np.load(ref_file,allow_pickle=False)
            record["reference_run"]=str(reference_path.relative_to(ROOT))
        else:
            model,_=load_checkpoint(ROOT/"checkpoints/arcface_r100_fp32","cuda")
            for name,dataset in datasets.items():
                embeddings,timing=embed_dataset(model,dataset,"cuda","fp32",32,True)
                metrics=evaluate_pairs(embeddings,dataset.labels)
                file=run/f"{name}_fp32_embeddings.npy"
                np.save(file,embeddings,allow_pickle=False)
                row={"dataset":name,"model_label":"fp32","precision":"fp32",**metrics,"timing":timing,
                    "weights_sha256":gate["weights_sha256"],"embeddings_sha256":sha256(file)}
                reference_embeddings[name],reference_rows[name]=embeddings,row
                record["results"].append(row)
                save_json(run/"metrics.json",record)
                print(f"Fresh {name} FP32: {metrics['accuracy_percent']:.4f}%",flush=True)
            del model
            torch.cuda.empty_cache()
        for label,path in zip(args.labels,args.checkpoints):
            model,artifact,load_seconds=load_ternary_model(ROOT/path,"cuda")
            if artifact["source"]["fp32_weights_sha256"]!=gate["weights_sha256"]:
                raise ValueError("Fresh candidate has a different original teacher")
            record["model_artifacts"][label]={"path":str(path),"file_sha256":artifact["file_sha256"],
                "statistics":artifact["statistics"],"load_unpack_and_transfer_seconds":load_seconds}
            for name,dataset in datasets.items():
                embeddings,timing=embed_dataset(model,dataset,"cuda","fp32",32,True)
                metrics=evaluate_pairs(embeddings,dataset.labels)
                file=run/f"{name}_{label}_embeddings.npy"
                np.save(file,embeddings,allow_pickle=False)
                row={"dataset":name,"model_label":label,"precision":"fp32",**metrics,"timing":timing,
                    "fp32_accuracy_percent":reference_rows[name]["accuracy_percent"],
                    "absolute_drop_percentage_points":reference_rows[name]["accuracy_percent"]-metrics["accuracy_percent"],
                    "embedding_comparison":cosine_comparison(reference_embeddings[name],embeddings),
                    "model_sha256":artifact["file_sha256"],"embeddings_sha256":sha256(file)}
                record["results"].append(row)
                save_json(run/"metrics.json",record)
                print(f"Fresh {name} {label}: {metrics['accuracy_percent']:.4f}% +/- {metrics['std_percent']:.4f}%; FP32 drop {row['absolute_drop_percentage_points']:.4f} pp",flush=True)
            del model
            torch.cuda.empty_cache()
        record["status"]="evaluated"
    except Exception as exc:
        record.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save_json(run/"metrics.json",record)
        save_json(ROOT/"results/evidence"/f"{run.name}.json",record)
    print(f"Fresh benchmark run: {run}",flush=True)


if __name__=="__main__": main()
