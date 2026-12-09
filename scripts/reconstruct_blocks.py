"""Refine a packed R100 one residual block at a time on separate training faces.

This adapts block-output reconstruction to symmetric three-level weights.
It is not an implementation or performance claim for the BRECQ paper's INT2.
"""
import argparse
import copy
import json
import time
from pathlib import Path
import torch
from _bootstrap import ROOT
from ternary_arcface.quant.blocks import reconstruct_block,apply_batches
from ternary_arcface.quant.calibration import benchmark_fingerprints,validate_calibration_source
from ternary_arcface.quant.gate import require_baseline
from ternary_arcface.model.checkpoint import load_checkpoint
from ternary_arcface.packing.artifact import read_artifact,write_artifact
from ternary_arcface.utils import configure,new_run,save_json,environment,implementation_snapshot


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialize-from",type=Path,required=True)
    parser.add_argument("--input-dir",type=Path,required=True)
    parser.add_argument("--provenance",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--max-images",type=int,default=1024)
    parser.add_argument("--steps",type=int,default=300)
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--learning-rate",type=float,default=.005)
    parser.add_argument("--audit-every",type=int,default=50)
    parser.add_argument("--selection-faces",type=int,default=64)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    parser.add_argument("--seed",type=int,default=20261001)
    args=parser.parse_args()
    configure(args.seed)
    gate,_,baseline_commit=require_baseline(ROOT/"checkpoints/arcface_r100_fp32")
    output=ROOT/args.output
    if output.exists() and any(output.iterdir()): raise FileExistsError("Refusing to overwrite a block artifact")
    run=new_run("block_reconstruction")
    record={"kind":"block_reconstruction","run_id":run.name,"status":"started","results":[],"blocks":[],
        "output":str(output),"environment":environment(args.seed),"settings":{k:getattr(args,k) for k in
            ["max_images","steps","batch_size","learning_rate","audit_every","selection_faces","seed"]}}
    save_json(run/"metrics.json",record)
    try:
        qmap={}
        state,initial=read_artifact(ROOT/args.initialize_from,qmap)
        if initial["source"]["fp32_weights_sha256"]!=gate["weights_sha256"] or initial["source"]["baseline_metrics_sha256"]!=gate["metrics_sha256"]:
            raise ValueError("Initialization does not derive from the exact committed baseline")
        if initial["source"]["dataset_sha256"]!=gate["dataset_sha256"] or initial["settings"]["method"]!="activation-aware":
            raise ValueError("Block reconstruction requires a validated activation-aware initialization")
        if not initial["settings"]["keep_first_fp16"] or not initial["settings"]["keep_last_fp16"] or initial["settings"]["scale"]!="grouped":
            raise ValueError("This block experiment preserves first/last layers and grouped scales")
        directories=sorted(p for p in (ROOT/"data").glob("benchmarks*") if (p/"manifest.json").exists())
        encoded,pixels,benchmark_info=benchmark_fingerprints(directories)
        images,metadata=validate_calibration_source(ROOT/args.input_dir,ROOT/args.provenance,directories,encoded,pixels,args.max_images,args.seed)
        declared=initial["settings"]["calibration"]
        if declared["provenance"]["subset_manifest_sha256"]!=metadata["provenance"]["subset_manifest_sha256"] or declared["image_count"]!=len(images):
            raise ValueError("Block faces must match the initialization's calibration source")
        record.update(initialization_artifact_sha256=initial["file_sha256"],calibration_images=len(images),
            calibration_provenance=metadata["provenance"],benchmark_content_exclusion_passed=True,benchmark_fingerprints=benchmark_info)
        original,_=load_checkpoint(ROOT/"checkpoints/arcface_r100_fp32","cpu")
        student=copy.deepcopy(original)
        student.load_state_dict(state,strict=True)
        original.requires_grad_(False)
        student.requires_grad_(False)
        del state
        if args.device=="cuda": torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        raw=torch.from_numpy(images.transpose(0,3,1,2).copy())
        def stem(model):
            for name in ["conv1","bn1","prelu"]: getattr(model,name).to(args.device)
            def forward(batch): return model.prelu(model.bn1(model.conv1((batch.float()-127.5)*.0078125)))
            features=apply_batches(forward,raw,args.device,args.batch_size)
            for name in ["conv1","bn1","prelu"]: getattr(model,name).cpu()
            return features
        teacher_features=stem(original)
        student_features=stem(student)
        prepared={}
        for stage in range(1,5):
            for number,(teacher_block,student_block) in enumerate(zip(getattr(original,f"layer{stage}"),getattr(student,f"layer{stage}"))):
                name=f"layer{stage}.{number}"
                teacher_block.eval().to(args.device)
                targets=apply_batches(teacher_block,teacher_features,args.device,args.batch_size)
                feature_bytes=sum(t.numel()*t.element_size() for t in [teacher_features,student_features,targets])
                record["peak_cached_feature_bytes"]=max(record.get("peak_cached_feature_bytes",0),feature_bytes)
                teacher_block.cpu()
                teacher_features=targets
                selected={key[len(name)+1:]:values for key,values in qmap.items() if key.startswith(name+".")}
                student_block.eval().to(args.device)
                if selected:
                    block_start=time.perf_counter()
                    originals={key:teacher_block.state_dict()[key] for key in selected}
                    exports,details=reconstruct_block(student_block,student_features,targets,selected,originals,args.device,
                        args.steps,args.batch_size,args.learning_rate,args.audit_every,args.selection_faces,args.seed+stage*100+number)
                    details.update(block=name,seconds=time.perf_counter()-block_start,calibration_images=len(images))
                    record["blocks"].append(details)
                    for key,(q,alpha,layout) in exports.items():
                        prepared[f"{name}.{key}"]=(q,alpha,layout,{"method":"block-aware","block":name,
                            "initial_block_mse":details["initial_block_mse"],"final_block_mse":details["final_block_mse"],
                            "block_steps":args.steps,"code_assignment":"joint hard ternary forward with straight-through gradients"})
                    print(f"{name}: true block MSE {details['initial_block_mse']:.6g} -> {details['final_block_mse']:.6g}; {details['seconds']:.2f} seconds",flush=True)
                    record.update(status="reconstructing",completed_blocks=len(record["blocks"]),elapsed_seconds=time.perf_counter()-started)
                    save_json(run/"metrics.json",record)
                student_features=apply_batches(student_block,student_features,args.device,args.batch_size)
                student_block.cpu()
        if set(prepared)!=set(qmap): raise ValueError("Not all initial ternary weights were reconstructed")
        settings={**initial["settings"],"method":"block-aware","block_reconstruction":record["settings"],
            "input_features":"Exact FP32 teacher and propagated compressed-model block features, CPU FP32 cache; GPU minibatches only",
            "initialization_artifact_sha256":initial["file_sha256"]}
        source={"fp32_weights_sha256":gate["weights_sha256"],"baseline_run":gate["baseline_run"],"baseline_metrics_sha256":gate["metrics_sha256"],
            "baseline_stage_git_commit":baseline_commit,"dataset_sha256":gate["dataset_sha256"],"implementation":implementation_snapshot()}
        manifest=write_artifact(original,output,settings,source,args.device,prepared_weights=prepared)
        loaded,loaded_manifest=read_artifact(output)
        if loaded_manifest["file_sha256"]!=manifest["file_sha256"]: raise ValueError("Exported block artifact identity changed")
        checks=[]
        for key,(q,alpha,layout,_) in prepared.items():
            expected=layout.reconstruct(q,alpha)
            exact=torch.equal(expected,loaded[key]) and torch.equal(student.state_dict()[key],loaded[key])
            checks.append({"tensor":key,"packed_weight_equals_optimized_hard_weight":exact})
            if not exact: raise ValueError(f"Packed block weights do not match optimized student: {key}")
        record.update(status="packed",artifact=manifest,settings=settings,quantization_seconds=time.perf_counter()-started,
            peak_quantization_allocated_vram_bytes=torch.cuda.max_memory_allocated() if args.device=="cuda" else None,
            all_real_packed_layer_checks=checks,latent_weights_retained_in_artifact=False)
        print(json.dumps({"output":str(output),"blocks":len(record["blocks"]),"statistics":manifest["statistics"],
            "seconds":record["quantization_seconds"],"peak_vram_MiB":record["peak_quantization_allocated_vram_bytes"]/1024**2 if args.device=="cuda" else None},indent=2),flush=True)
    except Exception as exc:
        record.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save_json(run/"metrics.json",record)
        save_json(ROOT/"results/evidence"/f"{run.name}.json",record)


if __name__=="__main__": main()
