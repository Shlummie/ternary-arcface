"""Replay packed distillation selection scores and test 192 reserved faces."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from _bootstrap import ROOT
from ternary_arcface.data.verification import decode_rgb
from ternary_arcface.model.checkpoint import load_checkpoint
from ternary_arcface.packing.artifact import read_artifact
from ternary_arcface.eval.verification import cosine_comparison
from ternary_arcface.utils import configure,new_run,save_json,sha256,environment


@torch.no_grad()
def embeddings(model,images):
    model.to("cuda").eval()
    rows=[]
    for start in range(0,len(images),8):
        x=images[start:start+8].to("cuda",dtype=torch.float32)
        raw=model(x).double().cpu()+model(x.flip(-1)).double().cpu()
        rows.append(torch.nn.functional.normalize(raw,dim=1).numpy())
    model.cpu()
    return np.concatenate(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints",type=Path,nargs="+",required=True)
    args=parser.parse_args()
    configure(20261001)
    config=json.loads((ROOT/"configs/experiments_distill.json").read_text())
    current=ROOT/"data/casia_calibration_1024_128"
    source=json.loads((current/"manifest.json").read_text())
    train=sorted((r for r in source["images"] if Path(r["file"]).parts[0]=="train"),key=lambda r:r["file"])
    previous=ROOT/"data/casia_calibration_128_64"
    old=json.loads((previous/"manifest.json").read_text())
    held=[(previous,r) for r in old["images"] if Path(r["file"]).parts[0]=="heldout"]
    held+=[(current,r) for r in source["images"] if Path(r["file"]).parts[0]=="heldout"]
    if len(train)!=1024 or len(held)!=192 or {r["label"] for r in train}&{r["label"] for _,r in held}:
        raise ValueError("Distillation and reserved labels are not separate")
    for base,rows in [(current,source["images"]),(previous,old["images"])]:
        if any(sha256(base/r["file"])!=r["encoded_sha256"] for r in rows): raise ValueError("Calibration/reserved pixels changed")
    selected=torch.randperm(1024,generator=torch.Generator().manual_seed(config["seed"]))[:config["selection_faces"]]
    faces=[(current,train[i]) for i in selected.tolist()]+held
    raw=torch.from_numpy(np.stack([decode_rgb((base/r["file"]).read_bytes()) for base,r in faces]).transpose(0,3,1,2).copy())
    teacher,_=load_checkpoint(ROOT/"checkpoints/arcface_r100_fp32","cpu")
    teacher.requires_grad_(False)
    reference=embeddings(teacher,raw)
    initial_state,initial=read_artifact(ROOT/config["initialize_from"])
    model=copy.deepcopy(teacher)
    model.load_state_dict(initial_state,strict=True)
    initial_embeddings=embeddings(model,raw)
    run=new_run("distillation_diagnostics")
    record={"kind":"distillation_diagnostics","run_id":run.name,"status":"started","results":[],
        "environment":environment(config["seed"]),"reserved_faces":192,"calibration_selection_faces":len(selected),
        "calibration_reserved_labels_disjoint":True,"candidates":[]}
    try:
        for path in args.checkpoints:
            state,artifact=read_artifact(ROOT/path)
            evidence=[]
            for file in (ROOT/"results/evidence").glob("distill_*.json"):
                r=json.loads(file.read_text())
                if r["status"]=="packed" and r["artifact"]["file_sha256"]==artifact["file_sha256"]: evidence.append(r)
            if len(evidence)!=1: raise ValueError("Missing unique successful distillation record")
            fit=evidence[0]
            if selected.tolist()!=fit["optimization"]["selection_indexes"]: raise ValueError("Selection ordering changed")
            keys={r["tensor"] for r in artifact["layers"]}
            if any(not torch.equal(state[k],initial_state[k]) for k in state if k not in keys):
                raise ValueError("Preserved dense tensors changed")
            model.load_state_dict(state,strict=True)
            actual=embeddings(model,raw)
            before=cosine_comparison(reference[:len(selected)],initial_embeddings[:len(selected)])["cosine_mean"]
            after=cosine_comparison(reference[:len(selected)],actual[:len(selected)])["cosine_mean"]
            expected=fit["optimization"]
            if abs(before-(1-expected["initial_cosine_loss"]))>1e-6 or abs(after-(1-expected["final_cosine_loss"]))>1e-6:
                raise ValueError("Packed distillation calibration cosine did not reproduce")
            comparisons={}
            for key,selection in [("previous_64",slice(len(selected),len(selected)+64)),("new_128",slice(len(selected)+64,None)),("all_192",slice(len(selected),None))]:
                comparisons[key]={"initial_block_model":cosine_comparison(reference[selection],initial_embeddings[selection]),
                    "distilled_model":cosine_comparison(reference[selection],actual[selection])}
            record["candidates"].append({"label":fit["settings"]["label"],"artifact_sha256":artifact["file_sha256"],
                "packed_selection_cosine_reproduced":True,"initial_calibration_cosine":before,"final_calibration_cosine":after,
                "dense_tensors_preserved_bitwise":True,"reserved_embeddings":comparisons})
        record["status"]="verified"
        print(json.dumps(record["candidates"],indent=2),flush=True)
    except Exception as exc:
        record.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save_json(run/"metrics.json",record)
        save_json(ROOT/"results/evidence"/f"{run.name}.json",record)


if __name__=="__main__": main()
