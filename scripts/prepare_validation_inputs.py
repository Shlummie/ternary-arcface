"""Use real images for conversion/decoder validation, never quantizer calibration."""
import argparse
from pathlib import Path
import json
import numpy as np
from _bootstrap import ROOT
from ternary_arcface.data.verification import BinPairs
from ternary_arcface.utils import save_json, sha256

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    config=json.loads((ROOT/"configs/baseline.json").read_text())
    parser.add_argument("--benchmarks",type=Path,default=ROOT/config["benchmarks"])
    parser.add_argument("--output-dir",type=Path,default=ROOT/config["validation_directory"])
    args=parser.parse_args()
    directory = ROOT / args.benchmarks
    manifest = json.loads((directory / "manifest.json").read_text())
    images, records = [], []
    for name in ["lfw", "cfp_fp", "agedb_30"]:
        info=manifest["files"][f"{name}.bin"]
        dataset = BinPairs(directory / f"{name}.bin", name, info["sha256"], info.get("decoded_rgb"))
        indices = np.linspace(0,len(dataset)-1,16,dtype=int)
        images.extend(dataset.batch(int(i),int(i)+1)[0] for i in indices)
        records.append({"dataset":name,"sha256":dataset.sha256,"indices":indices.tolist(),"decoder":info.get("decoded_rgb",{}).get("decoder","opencv")})
    images = np.stack(images)
    target = ROOT / args.output_dir
    target.mkdir(parents=True, exist_ok=True)
    np.save(target / "rgb_inputs.npy", images, allow_pickle=False)
    record = {"purpose":"Numerical checkpoint conversion and decoder validation ONLY; not calibration",
              "benchmark_directory":str(directory.relative_to(ROOT)),
              "selected_decoder":manifest.get("decode_evidence",{}).get("selected_decoder","opencv"),
              "real_image_count":len(images),"input_sha256":sha256(target / "rgb_inputs.npy"),"sources":records}
    save_json(target / "inputs.json", record)
    print(json.dumps(record,indent=2))
