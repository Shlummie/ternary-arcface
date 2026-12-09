"""Integration check: every source tensor is preserved bit-for-bit after mapping."""
from pathlib import Path
import json
import numpy as np
import pytest
from safetensors.numpy import load_file

ROOT=Path(__file__).resolve().parents[1]


def test_all_original_arrays_exactly_preserved_in_pytorch_checkpoint():
    original=ROOT/"checkpoints/original/model-r100-ii/mxnet_arrays.npz"
    converted=ROOT/"checkpoints/arcface_r100_fp32"
    if not original.exists() or not (converted/"tensor_mapping.json").exists():
        pytest.skip("Official checkpoint not downloaded/exported/converted")
    mapping=json.loads((converted/"tensor_mapping.json").read_text())
    tensors=load_file(str(converted/"model.safetensors"))
    with np.load(original,allow_pickle=False) as arrays:
        assert set(arrays.files)==set(mapping.values())
        for target,source in mapping.items():
            np.testing.assert_array_equal(tensors[target],arrays[source],err_msg=f"Changed tensor {source}")
    assert len(mapping)==771
    assert all(tensors[k].item()==0 for k in tensors if k.endswith("num_batches_tracked"))
