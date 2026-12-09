"""Check real output reconstruction and separate heldout faces without tuning."""
from pathlib import Path
import argparse
import json
import re
import numpy as np
import torch
from _bootstrap import ROOT
from ternary_arcface.quant.gate import require_baseline
from ternary_arcface.quant.calibration import load_calibration
from ternary_arcface.quant.methods import quantize_weight
from ternary_arcface.quant.activation import activation_reconstruct
from ternary_arcface.model.checkpoint import load_checkpoint
from ternary_arcface.data.verification import decode_rgb
from ternary_arcface.packing.artifact import read_artifact
from ternary_arcface.eval.verification import cosine_comparison
from ternary_arcface.utils import configure,new_run,save_json,environment,sha256


@torch.inference_mode()
def embed(model,images,device):
    rows=[]
    for start in range(0,len(images),8):
        batch=torch.from_numpy(images[start:start+8].transpose(0,3,1,2).copy()).to(device,dtype=torch.float32)
        raw=(model(batch)+model(batch.flip(-1))).double()
        rows.append((raw/torch.linalg.vector_norm(raw,dim=1,keepdim=True).clamp_min(1e-20)).cpu().numpy())
    return np.concatenate(rows)


@torch.inference_mode()
def output_error(original,reconstructed,inputs,device):
    weight=original.to(device,dtype=torch.float32).reshape(original.shape[0],-1)
    candidate=reconstructed.to(device,dtype=torch.float32).reshape_as(weight)
    x=inputs.to(device,dtype=torch.float32)
    target=weight@x
    mse=float((target-candidate@x).square().mean())
    energy=float(target.square().mean())
    return {"mse":mse,"teacher_output_mean_square":energy,"relative_output_mse":mse/max(energy,1e-20)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix",type=Path,required=True)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args=parser.parse_args()
    configure()
    gate,_,_=require_baseline(ROOT/"checkpoints/arcface_r100_fp32")
    train_path=ROOT/"data/casia_activations_train128_s256"
    heldout_path=ROOT/"data/casia_activations_heldout64_s256"
    train,train_meta=load_calibration(train_path,gate["weights_sha256"],gate["dataset_sha256"])
    heldout,heldout_meta=load_calibration(heldout_path,gate["weights_sha256"],gate["dataset_sha256"])
    source=ROOT/"data/casia_calibration_128_64"
    source_meta=json.loads((source/"manifest.json").read_text())
    train_rows=[r for r in source_meta["images"] if Path(r["file"]).parts[0]=="train"]
    heldout_rows=[r for r in source_meta["images"] if Path(r["file"]).parts[0]=="heldout"]
    if len(train_rows)!=128 or len(heldout_rows)!=64:
        raise ValueError("Diagnostics require the fixed 128/64 source split")
    if set(r["label"] for r in train_rows)&set(r["label"] for r in heldout_rows):
        raise ValueError("Calibration and heldout CASIA labels overlap")
    for row in source_meta["images"]:
        if sha256(source/row["file"])!=row["encoded_sha256"]:
            raise ValueError("Source calibration image hash changed")
    images=np.stack([decode_rgb((source/r["file"]).read_bytes()) for r in heldout_rows])
    original,_=load_checkpoint(ROOT/"checkpoints/arcface_r100_fp32","cpu")
    model,_=load_checkpoint(ROOT/"checkpoints/arcface_r100_fp32",args.device)
    reference_embeddings=embed(model,images,args.device)
    ledger=json.loads((ROOT/args.matrix/"ledger.json").read_text())
    matched={"activation_g128_edges":"optimized_g128_edges","activation_g64_edges":"optimized_g64_edges",
             "activation_only_stage3_g128":"only_stage3_g128"}
    prior=[]
    for path in (ROOT/"results/evidence").glob("*.json"):
        r=json.loads(path.read_text())
        if r.get("kind")=="ternary" and r.get("status")=="evaluated": prior.append(r)
    run=new_run("activation_diagnostics")
    record={"kind":"activation_diagnostics","run_id":run.name,"status":"started","results":[],"environment":environment(),
        "purpose":"Fixed post-run diagnostics only; heldout faces never select codes, scales, iterations or benchmark settings.",
        "calibration_faces":len(train_rows),"heldout_faces":len(heldout_rows),"calibration_vs_heldout_labels_disjoint":True,
        "train_activation_sha256":train_meta["activations_sha256"],"heldout_activation_sha256":heldout_meta["activations_sha256"]}
    try:
        candidates=[]
        for entry in ledger["experiments"]:
            if entry["status"]!="evaluated": raise ValueError("Diagnostics require the complete fixed matrix")
            label=entry["label"]
            previous=[r for r in prior if r.get("label")==matched[label] or re.fullmatch(r"ternary_"+re.escape(matched[label])+r"_\d{8}T\d{6}_[0-9a-f]{8}",r["run_id"])]
            if len(previous)!=1: raise ValueError("Expected one measured matching weight-only reference")
            before=previous[0]
            candidate,c_manifest=read_artifact(ROOT/entry["artifact"])
            b_weights,b_manifest=read_artifact(ROOT/before["artifact_directory"])
            keys=[r["tensor"] for r in c_manifest["layers"]]
            if set(keys)!={r["tensor"] for r in b_manifest["layers"]}:
                raise ValueError("Compared artifacts do not ternarize the same weights")
            declared={r["tensor"]:r for r in c_manifest["layers"]}
            rows=[]
            for key in keys:
                weight=original.state_dict()[key]
                row={"tensor":key,"parameters":weight.numel()}
                for split,inputs in [("calibration",train),("heldout",heldout)]:
                    b_error=output_error(weight,b_weights[key],inputs[key],args.device)
                    c_error=output_error(weight,candidate[key],inputs[key],args.device)
                    row[split]={"weight_only":b_error,"activation_aware":c_error,
                                "output_mse_reduction_percent":100*(1-c_error["mse"]/max(b_error["mse"],1e-20))}
                expected=declared[key]["activation_mse_final"]
                actual=row["calibration"]["activation_aware"]["mse"]
                if abs(actual-expected)>max(1e-6,abs(expected)*1e-4):
                    raise ValueError(f"Loaded reconstruction disagrees with saved true output error: {key}")
                trace=declared[key]["activation_mse_trace"]
                if any(b>a+max(1e-6,a*1e-6) for a,b in zip(trace,trace[1:])):
                    raise ValueError("Actual reconstruction objective increased")
                if row["calibration"]["output_mse_reduction_percent"]<-.01:
                    raise ValueError("Activation reconstruction regressed against its exact weight-only initialization")
                rows.append(row)
            # Independently rerun three real layers and compare the packed
            # reconstructed weights bitwise to the mathematical optimizer.
            checks=[]
            for key in dict.fromkeys([keys[0],keys[len(keys)//2],keys[-1]]):
                w=original.state_dict()[key].to(args.device)
                q,alpha,layout,_=quantize_weight(w,c_manifest["settings"]["scale"],c_manifest["settings"]["group_size"],"optimized")
                q,alpha,_=activation_reconstruct(w,q,alpha,layout,train[key],c_manifest["settings"]["activation_iterations"])
                expected=layout.reconstruct(q,alpha).cpu()
                exact=torch.equal(expected,candidate[key])
                checks.append({"tensor":key,"bitwise_exact_dequantized_weight":exact})
                if not exact: raise ValueError(f"Packed strategy-C reconstruction mismatch: {key}")
            model.load_state_dict(candidate,strict=True)
            c_comparison=cosine_comparison(reference_embeddings,embed(model,images,args.device))
            model.load_state_dict(b_weights,strict=True)
            b_comparison=cosine_comparison(reference_embeddings,embed(model,images,args.device))
            summary={}
            for split in ["calibration","heldout"]:
                # Mean over layers prevents high-energy layers dominating;
                # full per-layer absolute and normalized values are retained.
                b=np.mean([r[split]["weight_only"]["relative_output_mse"] for r in rows])
                c=np.mean([r[split]["activation_aware"]["relative_output_mse"] for r in rows])
                summary[split]={"mean_layer_relative_output_mse_weight_only":float(b),
                    "mean_layer_relative_output_mse_activation_aware":float(c),"mean_relative_output_mse_reduction_percent":float(100*(1-c/max(b,1e-20)))}
            candidates.append({"label":label,"reference_label":matched[label],"artifact_sha256":c_manifest["file_sha256"],
                "summary":summary,"layers":rows,"real_layer_pack_checks":checks,
                "heldout_embedding_vs_fp32":{"weight_only":b_comparison,"activation_aware":c_comparison}})
            record["candidates"]=candidates
            save_json(run/"metrics.json",record)
            print(json.dumps({"label":label,"summary":summary,"heldout_embedding_cosine_weight_only":b_comparison["cosine_mean"],
                              "heldout_embedding_cosine_activation_aware":c_comparison["cosine_mean"]},indent=2),flush=True)
        record["status"]="verified"
    except Exception as exc:
        record.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save_json(run/"metrics.json",record)
        save_json(ROOT/"results/evidence"/f"{run.name}.json",record)


if __name__=="__main__": main()
