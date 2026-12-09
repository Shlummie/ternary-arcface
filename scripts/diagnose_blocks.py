"""Independent packed-block replay and never-fitted face diagnostics."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from _bootstrap import ROOT
from ternary_arcface.quant.blocks import apply_batches
from ternary_arcface.quant.gate import require_baseline
from ternary_arcface.model.checkpoint import load_checkpoint
from ternary_arcface.packing.artifact import read_artifact
from ternary_arcface.data.verification import decode_rgb
from ternary_arcface.eval.verification import cosine_comparison
from ternary_arcface.utils import configure,new_run,save_json,sha256,environment


@torch.no_grad()
def stem_features(model,raw,device,batch_size=8):
    for name in ["conv1","bn1","prelu"]: getattr(model,name).to(device)
    def forward(batch): return model.prelu(model.bn1(model.conv1((batch.float()-127.5)*.0078125)))
    result=apply_batches(forward,raw,device,batch_size)
    for name in ["conv1","bn1","prelu"]: getattr(model,name).cpu()
    return result


def mean_square_error(first,second):
    # Bounded temporary CPU allocation rather than squaring an entire cache.
    total=count=0
    for start in range(0,len(first),8):
        diff=first[start:start+8]-second[start:start+8]
        total+=float(diff.square().sum())
        count+=diff.numel()
    return total/count


@torch.no_grad()
def embeddings(model,raw,device):
    model.to(device).eval()
    rows=[]
    for start in range(0,len(raw),8):
        x=raw[start:start+8].to(device,dtype=torch.float32)
        y=(model(x)+model(x.flip(-1))).double()
        rows.append((y/torch.linalg.vector_norm(y,dim=1,keepdim=True).clamp_min(1e-20)).cpu().numpy())
    model.cpu()
    return np.concatenate(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix",type=Path,required=True)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args=parser.parse_args()
    configure(20261001)
    gate,_,_=require_baseline(ROOT/"checkpoints/arcface_r100_fp32")
    run=new_run("block_diagnostics")
    record={"kind":"block_diagnostics","run_id":run.name,"status":"started","results":[],"environment":environment(20261001),
        "purpose":"Independent read-only replay and reserved-face diagnostics; no parameters or settings are selected here."}
    save_json(run/"metrics.json",record)
    try:
        ledger=json.loads((ROOT/args.matrix/"ledger.json").read_text())
        entries={r["label"]:r for r in ledger["experiments"] if r["status"]=="evaluated"}
        paths={label:ROOT/entries[label]["artifact"] for label in ["activation_g64_train1024","block_g64_train1024"]}
        states,manifests={},{}
        for label,path in paths.items(): states[label],manifests[label]=read_artifact(path)
        b_manifest=manifests["block_g64_train1024"]
        if any(m["source"]["fp32_weights_sha256"]!=gate["weights_sha256"] for m in manifests.values()):
            raise ValueError("Diagnostics require the exact official checkpoint")
        weight_keys={r["tensor"] for r in b_manifest["layers"]}
        for key in states["block_g64_train1024"]:
            if key not in weight_keys and not torch.equal(states["activation_g64_train1024"][key],states["block_g64_train1024"][key]):
                raise ValueError(f"Block refinement changed a preserved dense tensor: {key}")
        block_runs=[]
        for path in (ROOT/"results/evidence").glob("block_reconstruction_*.json"):
            r=json.loads(path.read_text())
            if r["status"]=="packed" and r["artifact"]["file_sha256"]==b_manifest["file_sha256"]: block_runs.append(r)
        if len(block_runs)!=1: raise ValueError("Expected one block-reconstruction record")
        block_run=block_runs[0]
        declared={r["block"]:r for r in block_run["blocks"]}
        source=ROOT/"data/casia_calibration_1024_128"
        source_manifest=json.loads((source/"manifest.json").read_text())
        train=[r for r in source_manifest["images"] if Path(r["file"]).parts[0]=="train"]
        new_heldout=[(source,r) for r in source_manifest["images"] if Path(r["file"]).parts[0]=="heldout"]
        previous=ROOT/"data/casia_calibration_128_64"
        old_manifest=json.loads((previous/"manifest.json").read_text())
        old_heldout=[(previous,r) for r in old_manifest["images"] if Path(r["file"]).parts[0]=="heldout"]
        heldout=old_heldout+new_heldout
        if len(train)!=1024 or len(heldout)!=192 or set(r["label"] for r in train)&set(r["label"] for _,r in heldout):
            raise ValueError("Training/diagnostic label split is not the declared 1024/192 split")
        for base,rows in [(source,source_manifest["images"]),(previous,old_manifest["images"])]:
            for row in rows:
                if sha256(base/row["file"])!=row["encoded_sha256"]: raise ValueError("Source image content changed")
        raw_train=torch.from_numpy(np.stack([decode_rgb((source/r["file"]).read_bytes()) for r in train]).transpose(0,3,1,2).copy())
        # Match calibrate.py's sorted file order exactly, rather than the
        # downloader's random rank order stored in its source manifest.
        indexes=sorted(range(len(train)),key=lambda i:train[i]["file"])
        raw_train=raw_train[indexes]
        teacher,_=load_checkpoint(ROOT/"checkpoints/arcface_r100_fp32","cpu")
        original=copy.deepcopy(teacher)
        improved=copy.deepcopy(teacher)
        original.load_state_dict(states["activation_g64_train1024"],strict=True)
        improved.load_state_dict(states["block_g64_train1024"],strict=True)
        del states
        teacher_features=stem_features(teacher,raw_train,args.device)
        improved_features=stem_features(improved,raw_train,args.device)
        checks=[]
        for stage in range(1,5):
            for number in range(len(getattr(teacher,f"layer{stage}"))):
                name=f"layer{stage}.{number}"
                reference=getattr(teacher,f"layer{stage}")[number].to(args.device)
                target=apply_batches(reference,teacher_features,args.device)
                reference.cpu()
                teacher_features=target
                seed=20261001+stage*100+number
                selected=torch.randperm(len(train),generator=torch.Generator().manual_seed(seed))[:64]
                before_block=getattr(original,f"layer{stage}")[number].to(args.device)
                after_block=getattr(improved,f"layer{stage}")[number].to(args.device)
                before=apply_batches(before_block,improved_features[selected],args.device)
                after=apply_batches(after_block,improved_features[selected],args.device)
                before_mse=mean_square_error(before,target[selected])
                after_mse=mean_square_error(after,target[selected])
                saved=declared[name]
                for actual,expected in [(before_mse,saved["initial_block_mse"]),(after_mse,saved["final_block_mse"])]:
                    if abs(actual-expected)>max(1e-7,abs(expected)*1e-4):
                        raise ValueError(f"Independent packed-block objective replay failed: {name}; actual {actual}, expected {expected}")
                if any(b["accepted_best_mse"]>a["accepted_best_mse"] for a,b in zip(saved["trace"],saved["trace"][1:])):
                    raise ValueError("Selected true block error increased")
                checks.append({"block":name,"initial_mse_replayed":before_mse,"final_mse_replayed":after_mse,
                    "saved_objectives_match_packed_model":True,"true_selected_error_nonincreasing":True})
                improved_features=apply_batches(after_block,improved_features,args.device)
                before_block.cpu()
                after_block.cpu()
        del raw_train,teacher_features,improved_features,target,before,after
        record.update(calibration_faces=1024,reserved_faces=192,previous_reserved_faces=64,new_reserved_faces=128,
            calibration_vs_reserved_labels_disjoint=True,dense_tensors_preserved_bitwise=True,
            independent_packed_block_objective_checks=checks,block_artifact_sha256=b_manifest["file_sha256"])
        save_json(run/"metrics.json",record)
        print(f"Independently replayed all {len(checks)} packed-block objectives",flush=True)
        raw_heldout=torch.from_numpy(np.stack([decode_rgb((base/r["file"]).read_bytes()) for base,r in heldout]).transpose(0,3,1,2).copy())
        teacher_embeddings=embeddings(teacher,raw_heldout,args.device)
        before_embeddings=embeddings(original,raw_heldout,args.device)
        after_embeddings=embeddings(improved,raw_heldout,args.device)
        comparisons={}
        for label,selection in [("previous_64",slice(0,64)),("new_128",slice(64,None)),("all_192",slice(None))]:
            comparisons[label]={"larger_calibration":cosine_comparison(teacher_embeddings[selection],before_embeddings[selection]),
                "block_reconstruction":cosine_comparison(teacher_embeddings[selection],after_embeddings[selection])}
        record.update(status="verified",reserved_embedding_vs_fp32=comparisons,
            note="Reserved embeddings diagnose transfer only, without pair-accuracy thresholds or checkpoint selection.")
        print(json.dumps(comparisons,indent=2),flush=True)
    except Exception as exc:
        record.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save_json(run/"metrics.json",record)
        save_json(ROOT/"results/evidence"/f"{run.name}.json",record)


if __name__=="__main__": main()
