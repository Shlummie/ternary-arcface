"""Convert every official MXNet R100 tensor into the faithful PyTorch iresnet100.

No BatchNorm folding or normalization changes. Conversion remains unvalidated
until real-image comparison against the original MXNet runtime passes.
"""
from pathlib import Path
import argparse
import json
import shutil
import numpy as np
import torch
from safetensors.torch import save_file
from _bootstrap import ROOT
from ternary_arcface.model.legacy import LegacyR100
from ternary_arcface.utils import save_json, sha256, parameter_counts


def convert_arrays(arrays, model):
    state, used = model.state_dict(), set()
    mapping = {}

    def copy(target, source):
        value = arrays[source]
        if tuple(value.shape) != tuple(state[target].shape) or value.dtype != np.float32:
            raise ValueError(f"Shape/dtype mismatch: {source} {value.shape} {value.dtype} -> {target} {state[target].shape}")
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite source tensor: {source}")
        state[target] = torch.from_numpy(value.copy())
        mapping[target] = source
        used.add(source)

    def bn(target, source, fixed_gamma=False):
        if fixed_gamma and not np.array_equal(arrays[f"arg:{source}_gamma"], np.ones_like(arrays[f"arg:{source}_gamma"])):
            raise ValueError("Expected all-one fixed gamma for the selected fc1 BatchNorm")
        for suffix, prefix, old in [("weight", "arg", "gamma"), ("bias", "arg", "beta"),
                                    ("running_mean", "aux", "moving_mean"), ("running_var", "aux", "moving_var")]:
            copy(f"{target}.{suffix}", f"{prefix}:{source}_{old}")

    copy("conv1.weight", "arg:conv0_weight")
    bn("bn1", "bn0")
    copy("prelu.weight", "arg:relu0_gamma")
    for stage, count in enumerate([3, 13, 30, 3], 1):
        for unit in range(1, count + 1):
            target, source = f"layer{stage}.{unit-1}", f"stage{stage}_unit{unit}"
            for index in [1, 2, 3]:
                bn(f"{target}.bn{index}", f"{source}_bn{index}")
            for index in [1, 2]:
                copy(f"{target}.conv{index}.weight", f"arg:{source}_conv{index}_weight")
            copy(f"{target}.prelu.weight", f"arg:{source}_relu1_gamma")
            if unit == 1:
                copy(f"{target}.downsample.0.weight", f"arg:{source}_conv1sc_weight")
                bn(f"{target}.downsample.1", f"{source}_sc")
    bn("bn2", "bn1")
    copy("fc.weight", "arg:pre_fc1_weight")
    copy("fc.bias", "arg:pre_fc1_bias")
    bn("features", "fc1", fixed_gamma=True)
    if set(arrays.files) != used:
        raise ValueError(f"Unmapped source arrays: {set(arrays.files)-used}; missing: {used-set(arrays.files)}")
    expected = {key for key in state if not key.endswith("num_batches_tracked")}
    if set(mapping) != expected:
        raise ValueError(f"Unmapped PyTorch state entries: {expected-set(mapping)}")
    model.load_state_dict(state, strict=True)
    return state, mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=ROOT / "checkpoints/original/model-r100-ii")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints/arcface_r100_fp32")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/model.json").read_text())
    original, output = args.original, args.output
    if sha256(original / "model-symbol.json") != config["symbol_sha256"]:
        raise ValueError("Symbol is not the selected official R100 graph")
    if sha256(original / "model-0000.params") != config["sha256"]:
        raise ValueError("Parameter file is not the selected official R100 checkpoint")
    exported = json.loads((original / "export.json").read_text())
    if exported["original_params_sha256"] != config["sha256"] or exported["npz_sha256"] != sha256(original / "mxnet_arrays.npz"):
        raise ValueError("MXNet array export is not bound to the original checkpoint")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {output}")
    model = LegacyR100()
    with np.load(original / "mxnet_arrays.npz", allow_pickle=False) as arrays:
        state, mapping = convert_arrays(arrays, model)
    output.mkdir(parents=True, exist_ok=True)
    save_file(state, str(output / "model.safetensors"))
    shutil.copyfile(original / "model-symbol.json", output / "source-symbol.json")
    manifest = {"format_version": 1, "architecture": model.architecture_id,
                "stage_blocks": [3,13,30,3], "embedding_dimension": 512,
                "preprocessing": {"size": [112,112], "color": "RGB", "input": "raw pixel values 0..255", "embedded_normalization": "(x - 127.5) / 128", "batchnorm_eps": 2e-5},
                "precision": "FP32", "source": config, "export": exported,
                "counts": parameter_counts(model), "conversion_status": "requires_numerical_validation",
                "files": {name: {"sha256": sha256(output/name), "size_bytes": (output/name).stat().st_size}
                          for name in ["model.safetensors", "source-symbol.json"]}}
    save_json(output / "manifest.json", manifest)
    save_json(output / "tensor_mapping.json", mapping)
    save_json(ROOT / "results/evidence/checkpoint_manifest.json", manifest)
    print(json.dumps({"output": str(output), "weights_sha256": manifest["files"]["model.safetensors"]["sha256"], "counts": manifest["counts"], "mapped_arrays": len(mapping)}, indent=2))


if __name__ == "__main__":
    main()
