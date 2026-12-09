"""Refine the fixed block artifact against teacher embeddings on CASIA only."""
import argparse
import copy
import json
import time
from pathlib import Path
import torch
from _bootstrap import ROOT
from ternary_arcface.quant.blocks import LearnableTernary
from ternary_arcface.quant.distillation import distill_embeddings
from ternary_arcface.quant.calibration import benchmark_fingerprints,validate_calibration_source
from ternary_arcface.quant.gate import require_baseline
from ternary_arcface.model.checkpoint import load_checkpoint
from ternary_arcface.packing.artifact import read_artifact,write_artifact
from ternary_arcface.utils import configure,new_run,save_json,environment,implementation_snapshot,sha256


@torch.no_grad()
def teacher_targets(model,images,batch_size):
    model.to("cuda").eval()
    targets=torch.empty((len(images),2,512),dtype=torch.float32)
    for start in range(0,len(images),batch_size):
        x=images[start:start+batch_size].to("cuda",dtype=torch.float32)
        targets[start:start+len(x),0]=model(x).cpu()
        targets[start:start+len(x),1]=model(x.flip(-1)).cpu()
    model.cpu()
    if not torch.isfinite(targets).all() or (targets.square().sum(dim=-1)<=0).any():
        raise ValueError("Invalid exact FP32 teacher targets")
    return targets


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    config=json.loads((ROOT/"configs/experiments_distill.json").read_text())
    choices={r["label"]:r for r in config["experiments"]}
    if args.label not in choices: raise ValueError("Only a declared fixed candidate can run")
    settings={**{k:config[k] for k in ["steps","batch_size","learning_rate","audit_every","selection_faces","seed","raw_mse_coefficient"]},**choices[args.label]}
    configure(settings["seed"])
    gate,_,baseline_commit=require_baseline(ROOT/"checkpoints/arcface_r100_fp32")
    initial_path=ROOT/config["initialize_from"]
    initial_manifest=json.loads((initial_path/"manifest.json").read_text())
    if sha256(initial_path/"model.tarc")!=config["initialize_sha256"]:
        raise ValueError("Declared initialization artifact changed")
    output=ROOT/args.output
    if output.exists() and any(output.iterdir()): raise FileExistsError("Refusing to overwrite a distillation artifact")
    run=new_run(f"distill_{args.label}")
    record={"kind":"embedding_distillation","run_id":run.name,"status":"started","results":[],"environment":environment(settings["seed"]),
        "settings":settings,"config_sha256":sha256(ROOT/"configs/experiments_distill.json"),"output":str(output),
        "initialization_artifact_sha256":config["initialize_sha256"],"selection_rule":config["checkpoint_selection"]}
    save_json(run/"metrics.json",record)
    try:
        directories=sorted(p for p in (ROOT/"data").glob("benchmarks*") if (p/"manifest.json").exists())
        encoded,pixels,benchmark_info=benchmark_fingerprints(directories)
        images,metadata=validate_calibration_source(ROOT/config["calibration_images"],ROOT/config["calibration_provenance"],directories,encoded,pixels,1024,settings["seed"])
        if initial_manifest["source"]["fp32_weights_sha256"]!=gate["weights_sha256"]:
            raise ValueError("Initialization has a different original teacher")
        if metadata["provenance"]["subset_manifest_sha256"]!=initial_manifest["settings"]["calibration"]["provenance"]["subset_manifest_sha256"]:
            raise ValueError("Distillation must use the original 1024-face calibration selection")
        raw=torch.from_numpy(images.transpose(0,3,1,2).copy())
        teacher,_=load_checkpoint(ROOT/"checkpoints/arcface_r100_fp32","cpu")
        teacher.requires_grad_(False)
        student=copy.deepcopy(teacher)
        state,qmap={},{}
        state,initial=read_artifact(initial_path,qmap)
        student.load_state_dict(state,strict=True)
        del state
        started=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        targets=teacher_targets(teacher,raw,settings["batch_size"])
        entries={key:LearnableTernary(teacher.state_dict()[key].to("cuda"),q.to("cuda"),alpha.to("cuda"),layout).to("cuda")
                 for key,(q,alpha,layout) in qmap.items()}
        record.update(calibration_images=len(images),calibration_provenance=metadata["provenance"],
            benchmark_content_exclusion_passed=True,benchmark_fingerprints=benchmark_info)
        exports,detail=distill_embeddings(student,entries,raw,targets,settings)
        prepared={key:(q,alpha,layout,{"method":"embedding-distilled","train_codes":settings["train_codes"],
            "initial_calibration_cosine":1-detail["initial_cosine_loss"],"final_calibration_cosine":1-detail["final_cosine_loss"]})
            for key,(q,alpha,layout) in exports.items()}
        artifact_settings={**initial["settings"],"method":"embedding-distilled","distillation":settings,
            "checkpoint_selection":config["checkpoint_selection"],"initialization_artifact_sha256":initial["file_sha256"]}
        source={"fp32_weights_sha256":gate["weights_sha256"],"baseline_run":gate["baseline_run"],"baseline_metrics_sha256":gate["metrics_sha256"],
            "baseline_stage_git_commit":baseline_commit,"dataset_sha256":gate["dataset_sha256"],"implementation":implementation_snapshot()}
        artifact=write_artifact(teacher,output,artifact_settings,source,"cpu",prepared_weights=prepared)
        loaded,_=read_artifact(output)
        checks=[]
        with torch.no_grad():
            for key,(q,alpha,layout) in exports.items():
                hard=layout.reconstruct(q,alpha)
                exact=torch.equal(loaded[key],hard) and torch.equal(entries[key]().cpu(),hard)
                if not exact: raise ValueError(f"Packed distillation tensor changed: {key}")
                checks.append({"tensor":key,"packed_equals_selected_hard_weight":exact,
                    "codes_changed":int((q!=qmap[key][0]).sum()),"scales_changed":int((alpha!=qmap[key][1]).sum())})
            original_state,_=read_artifact(initial_path)
            if any(not torch.equal(original_state[k],loaded[k]) for k in loaded if k not in exports):
                raise ValueError("Distillation changed a preserved dense tensor")
        record.update(status="packed",artifact=artifact,optimization=detail,all_real_packed_layer_checks=checks,
            dense_tensors_preserved_bitwise=True,seconds=time.perf_counter()-started,peak_allocated_vram_bytes=torch.cuda.max_memory_allocated(),
            latent_weights_retained_in_artifact=False)
        print(f"Packed {args.label}; calibration cosine {1-detail['initial_cosine_loss']:.6f} -> {1-detail['final_cosine_loss']:.6f}; VRAM peak {record['peak_allocated_vram_bytes']/1024**2:.1f} MiB",flush=True)
    except Exception as exc:
        record.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save_json(run/"metrics.json",record)
        save_json(ROOT/"results/evidence"/f"{run.name}.json",record)


if __name__=="__main__": main()
