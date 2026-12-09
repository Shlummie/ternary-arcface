"""Export a truly packed ternary R100 only after the committed baseline gate passes."""
from pathlib import Path
import argparse
import json
import time
import torch
from _bootstrap import ROOT
from ternary_arcface.model.checkpoint import load_checkpoint
from ternary_arcface.quant.gate import require_baseline
from ternary_arcface.packing.artifact import write_artifact
from ternary_arcface.utils import configure,new_run,save_json,environment,implementation_snapshot


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,default=ROOT/"checkpoints/arcface_r100_fp32")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--group-size",type=int,choices=[32,64,128,256],default=128)
    parser.add_argument("--scale",choices=["per-tensor","per-channel","grouped"],default="grouped")
    parser.add_argument("--method",choices=["threshold","optimized","alternating","activation-aware"],default="optimized")
    parser.add_argument("--packing",choices=["base3","2bit"],default="base3")
    parser.add_argument("--keep-first-fp16",action="store_true")
    parser.add_argument("--keep-last-fp16",action="store_true")
    parser.add_argument("--keep-stages",type=int,nargs="*",choices=[1,2,3,4],default=[])
    parser.add_argument("--exclude",action="append",default=[],help="Regex against module weight names")
    parser.add_argument("--min-elements",type=int,default=32)
    parser.add_argument("--calibration",type=Path,help="Separate calibration-activation artifact from calibrate.py")
    parser.add_argument("--activation-iterations",type=int,choices=range(1,21),default=4)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    parser.add_argument("--seed",type=int,default=20260930)
    args=parser.parse_args()
    configure(args.seed)
    gate,baseline,head=require_baseline(ROOT/args.checkpoint)
    model,source_manifest=load_checkpoint(ROOT/args.checkpoint,"cpu")
    settings={k:getattr(args,k) for k in ["group_size","scale","method","packing","keep_first_fp16","keep_last_fp16","keep_stages","exclude","min_elements","seed"]}
    settings["scale_storage_precision"]="fp16"
    if args.method=="activation-aware":
        settings["activation_iterations"]=args.activation_iterations
    if args.scale!="grouped":
        settings["group_size_effect"]="Inactive: per-tensor/per-channel use one scale per tensor/output channel respectively"
    run=new_run("quantize")
    output=ROOT/args.output if args.output else ROOT/"checkpoints"/run.name.replace("quantize_","ternary_")
    record={"kind":"quantize","run_id":run.name,"settings":settings,"environment":environment(args.seed),"status":"started","results":[],"output":str(output)}
    try:
        calibration=None
        if args.method=="activation-aware":
            if not args.calibration:
                raise ValueError("Activation-aware reconstruction requires a separate --calibration artifact; benchmark images are prohibited")
            from ternary_arcface.quant.calibration import load_calibration
            calibration,calibration_meta=load_calibration(ROOT/args.calibration,source_manifest["files"]["model.safetensors"]["sha256"],gate["dataset_sha256"])
            settings["calibration"]=calibration_meta
        source={"fp32_weights_sha256":gate["weights_sha256"],"baseline_run":gate["baseline_run"],"baseline_metrics_sha256":gate["metrics_sha256"],
                "baseline_stage_git_commit":head,"dataset_sha256":gate["dataset_sha256"],"implementation":implementation_snapshot()}
        if args.device=="cuda":
            torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        manifest=write_artifact(model,output,settings,source,args.device,calibration)
        record.update(status="packed",artifact=manifest,quantization_seconds=time.perf_counter()-start,
            peak_quantization_allocated_vram_bytes=torch.cuda.max_memory_allocated() if args.device=="cuda" else None)
        save_json(ROOT/"results/evidence"/f"{run.name}.json",record)
        print(json.dumps({"output":str(output),"statistics":manifest["statistics"],"storage":manifest["storage"]},indent=2))
    except Exception as exc:
        record.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save_json(run/"metrics.json",record)


if __name__=="__main__":
    main()
