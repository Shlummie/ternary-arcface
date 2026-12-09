"""Hardware/inference check on synthetic pixels; never a verification benchmark."""
import json
import numpy as np
import torch
from _bootstrap import ROOT
from ternary_arcface.model.checkpoint import load_checkpoint
from ternary_arcface.eval.runner import pixels_tensor, precision_context, measure_performance
from ternary_arcface.utils import configure, environment, save_json

if __name__ == "__main__":
    configure()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, manifest = load_checkpoint(ROOT/"checkpoints/arcface_r100_fp32",device,require_validation=False)
    pixels = np.random.default_rng(20260930).integers(0,256,(32,112,112,3),dtype=np.uint8)
    records = []
    for precision in (["fp32","bf16"] if device=="cuda" else ["fp32"]):
        with torch.inference_mode(), precision_context(device,precision):
            outputs = model(pixels_tensor(pixels,device)).float()
        if tuple(outputs.shape)!=(32,512) or not torch.isfinite(outputs).all():
            raise ValueError("Synthetic inference check failed")
        records.append({"precision":precision,"output_shape":list(outputs.shape),
                        "performance":measure_performance(model,pixels,device,precision,32,5,20)})
    record = {"purpose":"Synthetic inference and CUDA smoke test; NOT accuracy evidence or conversion validation",
              "weights_sha256":manifest["files"]["model.safetensors"]["sha256"],"environment":environment(),"results":records}
    save_json(ROOT/"results/evidence/hardware_smoke.json",record)
    print(json.dumps(record,indent=2))
