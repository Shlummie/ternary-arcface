"""Gate conversion using >=16 real aligned images and an independent original runtime."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from _bootstrap import ROOT
from ternary_arcface.model.checkpoint import load_checkpoint
from ternary_arcface.eval.verification import cosine_comparison
from ternary_arcface.utils import configure, environment, save_json, sha256

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=ROOT / "checkpoints/arcface_r100_fp32")
    parser.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    config=json.loads((ROOT/"configs/baseline.json").read_text())
    parser.add_argument("--validation-dir",type=Path,default=ROOT/config["validation_directory"])
    args = parser.parse_args()
    configure()
    directory = ROOT / args.validation_dir
    inputs_meta = json.loads((directory / "inputs.json").read_text())
    reference_meta = json.loads((directory / "mxnet_reference.json").read_text())
    checkpoint_path = ROOT / args.checkpoint
    model, manifest = load_checkpoint(checkpoint_path,args.device,require_validation=False)
    if sha256(directory / "rgb_inputs.npy") != reference_meta["input_sha256"] or reference_meta["input_sha256"]!=inputs_meta["input_sha256"] or sha256(directory/"mxnet_outputs.npy") != reference_meta["output_sha256"]:
        raise ValueError("Original reference hashes do not match comparison files")
    if reference_meta["params_sha256"] != manifest["source"]["sha256"] or reference_meta["symbol_sha256"] != manifest["source"]["symbol_sha256"]:
        raise ValueError("Original reference and converted checkpoint provenance disagree")
    if any(c["selected_input_max_pixel_error"] != 0 for c in reference_meta["decoder_checks"]):
        raise ValueError("Decoder agreement not verified")
    inputs = np.load(directory / "rgb_inputs.npy",allow_pickle=False)
    reference = np.load(directory / "mxnet_outputs.npy",allow_pickle=False)
    outputs = []
    with torch.inference_mode():
        for start in range(0,len(inputs),8):
            pixels = torch.from_numpy(inputs[start:start+8].transpose(0,3,1,2).copy()).to(args.device,dtype=torch.float32)
            outputs.append(model(pixels).float().cpu().numpy())
    candidate = np.concatenate(outputs)
    comparison = cosine_comparison(reference,candidate)
    record = {**comparison,"weights_sha256":manifest["files"]["model.safetensors"]["sha256"],
              "source_params_sha256":reference_meta["params_sha256"],"source_symbol_sha256":reference_meta["symbol_sha256"],
              "inputs":inputs_meta,"real_image_count":len(inputs),"reference_runtime":reference_meta,
              "thresholds":{"minimum_cosine":.99999,"maximum_relative_l2":.001},
              "environment":environment(),"device":args.device}
    record["passed"] = len(inputs)>=16 and comparison["cosine_min"] >= .99999 and comparison["relative_l2_max"] <= .001
    save_json(checkpoint_path / "validation.json",record)
    save_json(ROOT / "results/evidence/conversion_validation.json",record)
    print(json.dumps(record,indent=2))
    if not record["passed"]:
        raise SystemExit("Conversion did not pass; baseline and quantization remain blocked.")
