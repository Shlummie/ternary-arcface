"""Check dense FP16 rounding and real-layer packed reconstruction without tuning."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from _bootstrap import ROOT
from ternary_arcface.quant.gate import require_baseline
from ternary_arcface.model.checkpoint import load_checkpoint
from ternary_arcface.packing.artifact import read_artifact
from ternary_arcface.quant.methods import quantize_weight
from ternary_arcface.eval.verification import cosine_comparison
from ternary_arcface.utils import configure,new_run,save_json,sha256,environment


@torch.inference_mode()
def embed(model,images,device):
    return np.concatenate([model(torch.from_numpy(images[start:start+8].transpose(0,3,1,2).copy()).to(device,dtype=torch.float32)).float().cpu().numpy() for start in range(0,len(images),8)])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packed",type=Path)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args=parser.parse_args()
    configure()
    gate,baseline,_=require_baseline(ROOT/"checkpoints/arcface_r100_fp32")
    run=new_run("reconstruction_diagnostics")
    record={"kind":"reconstruction_diagnostics","run_id":run.name,"status":"started","results":[],"environment":environment(),
        "purpose":"Implementation/precision validation only. These benchmark images never choose quantizer codes, scales or thresholds."}
    try:
        validation=ROOT/baseline["settings"]["validation_directory"]
        inputs=json.loads((validation/"inputs.json").read_text())
        if sha256(validation/"rgb_inputs.npy")!=inputs["input_sha256"]:
            raise ValueError("Validation image hash mismatch")
        images=np.load(validation/"rgb_inputs.npy",allow_pickle=False)
        model,_=load_checkpoint(ROOT/"checkpoints/arcface_r100_fp32",args.device)
        reference=embed(model,images,args.device)
        # Round all floating parameters and buffers to FP16, then compute in
        # FP32, exactly matching untouched-tensor storage in packed artifacts.
        model.half().float()
        comparison=cosine_comparison(reference,embed(model,images,args.device))
        record["dense_fp16_rounding_control"]={**comparison,"real_image_count":len(images),"inputs_sha256":inputs["input_sha256"],
            "passed":comparison["cosine_min"]>=0.9999,"minimum_cosine_threshold":0.9999,"inference_precision":"fp32"}
        del model
        original,_=load_checkpoint(ROOT/"checkpoints/arcface_r100_fp32","cpu")
        packed,manifest=read_artifact(ROOT/args.packed)
        if manifest["source"]["fp32_weights_sha256"]!=gate["weights_sha256"]:
            raise ValueError("Diagnostic artifact uses a different source checkpoint")
        settings=manifest["settings"]
        ternary_keys={layer["tensor"] for layer in manifest["layers"]}
        checks=[]
        for key in ["conv1.weight","layer2.0.downsample.0.weight","fc.weight"]:
            weight=original.state_dict()[key].to(args.device)
            if key in ternary_keys:
                codes,scales,layout,_=quantize_weight(weight,settings["scale"],settings["group_size"],settings["method"])
                expected=layout.reconstruct(codes,scales).cpu()
            else:
                expected=weight.half().float().cpu()
            exact=torch.equal(packed[key],expected)
            checks.append({"tensor":key,"parameters":weight.numel(),"storage":"ternary" if key in ternary_keys else "fp16",
                "bitwise_exact_dequantized_weight":exact,
                "maximum_absolute_error":float((packed[key]-expected).abs().max())})
            if not exact:
                raise ValueError(f"Real packed reconstruction differs from mathematical quantizer: {key}")
        record.update(status="verified",packed_artifact_sha256=manifest["file_sha256"],real_layer_checks=checks)
        if not record["dense_fp16_rounding_control"]["passed"]:
            raise ValueError("Dense FP16 rounding control requires diagnosis")
        print(json.dumps({"dense_fp16_rounding_control":record["dense_fp16_rounding_control"],"real_layer_checks":checks},indent=2))
    except Exception as exc:
        record.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save_json(run/"metrics.json",record)
        save_json(ROOT/"results/evidence/reconstruction_diagnostics.json",record)


if __name__=="__main__":
    main()
