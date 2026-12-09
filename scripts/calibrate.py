"""Capture separate, provenance-declared aligned face inputs; never benchmark pairs."""
from pathlib import Path
import argparse
import json
import torch
from _bootstrap import ROOT
from ternary_arcface.quant.gate import require_baseline
from ternary_arcface.model.checkpoint import load_checkpoint
from ternary_arcface.packing.artifact import eligible_weight_names
from ternary_arcface.quant.calibration import benchmark_fingerprints,validate_calibration_source,capture_layer_inputs,save_calibration
from ternary_arcface.utils import configure,new_run,save_json,environment


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir",type=Path,help="Separate prealigned 112x112 RGB face folder")
    parser.add_argument("--provenance",type=Path,required=True,help="Completed calibration_source.example.json")
    parser.add_argument("--checkpoint",type=Path,default=ROOT/"checkpoints/arcface_r100_fp32")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--max-images",type=int,default=64)
    parser.add_argument("--samples-per-layer",type=int,default=256)
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    parser.add_argument("--seed",type=int,default=20260930)
    args=parser.parse_args()
    configure(args.seed)
    gate,baseline,_=require_baseline(ROOT/args.checkpoint)
    run=new_run("calibration")
    record={"kind":"calibration","run_id":run.name,"status":"started","results":[],"environment":environment(args.seed)}
    try:
        selected=ROOT/baseline["settings"]["benchmarks"]
        directories=sorted(p for p in (ROOT/"data").glob("benchmarks*") if (p/"manifest.json").exists())
        if selected not in directories:
            directories.append(selected)
        print("Checking content against all locally retained benchmark versions...",flush=True)
        encoded,pixels,benchmark_info=benchmark_fingerprints(directories)
        images,metadata=validate_calibration_source(ROOT/args.input_dir,ROOT/args.provenance,directories,encoded,pixels,args.max_images,args.seed)
        metadata.update(benchmark_content_exclusion_passed=True,benchmark_fingerprints=benchmark_info,
            samples_per_layer=args.samples_per_layer,batch_size=args.batch_size,activation_capture="Exact FP32 teacher layer inputs, sampled uniformly with fixed seed; FP16 storage")
        model,_=load_checkpoint(ROOT/args.checkpoint,args.device)
        tensors=capture_layer_inputs(model,images,eligible_weight_names(model),args.device,args.samples_per_layer,args.batch_size,args.seed)
        output=ROOT/args.output if args.output else ROOT/"data"/run.name
        manifest=save_calibration(output,tensors,metadata,gate["weights_sha256"])
        record.update(status="captured",output=str(output),manifest=manifest,
            peak_allocated_vram_bytes=torch.cuda.max_memory_allocated() if args.device=="cuda" else None)
        print(json.dumps({"output":str(output),"images":len(images),"layers":len(tensors),"peak_allocated_vram_bytes":record["peak_allocated_vram_bytes"]},indent=2))
    except Exception as exc:
        record.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save_json(run/"metrics.json",record)
        # Face paths/content hashes stay in the ignored calibration artifact;
        # retain a small committed provenance and resource-use summary.
        evidence={k:v for k,v in record.items() if k!="manifest"}
        if record.get("manifest"):
            manifest=record["manifest"]
            evidence["calibration_summary"]={"fp32_weights_sha256":manifest["fp32_weights_sha256"],"activations_sha256":manifest["activations_sha256"],
                "image_count":len(manifest["metadata"]["images"]),"layer_count":len(manifest["layers"]),
                "provenance":manifest["metadata"]["provenance"],"benchmark_content_exclusion_passed":manifest["metadata"]["benchmark_content_exclusion_passed"],
                "samples_per_layer":args.samples_per_layer,"batch_size":args.batch_size,"benchmark_fingerprints":manifest["metadata"]["benchmark_fingerprints"]}
        save_json(ROOT/"results/evidence"/f"{run.name}.json",evidence)


if __name__=="__main__":
    main()
