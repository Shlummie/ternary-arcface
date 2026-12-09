import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from ternary_arcface.model.legacy import LegacyR100
from ternary_arcface.packing.artifact import read_artifact, write_artifact
from ternary_arcface.packing.codes import pack_base3
from ternary_arcface.quant.methods import GroupLayout
from ternary_arcface.runtime.cuda import packed_conv, dense_linear
from ternary_arcface.runtime.model import read_packed, load_packed_model, resident_storage


class Fixture(nn.Module):
    architecture_id = LegacyR100.architecture_id

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 4, 3, bias=False)
        self.bn = nn.BatchNorm2d(4)
        self.fc = nn.Linear(15, 7)


def fixture(path):
    return write_artifact(Fixture().eval(), path,
                          {"method": "optimized", "packing": "base3", "scale": "grouped", "group_size": 64,
                           "keep_first_fp16": True, "keep_last_fp16": False}, {})


def test_packed_reader_matches_original_codes_scales_and_dense_storage(tmp_path):
    fixture(tmp_path)
    values, manifest = read_packed(tmp_path)
    quantized = {}
    state, original_manifest = read_artifact(tmp_path, quantized)
    assert manifest == original_manifest
    from ternary_arcface.packing.codes import unpack_base3
    for name, value in values.items():
        if isinstance(value, dict):
            q, scales, layout = quantized[name]
            np.testing.assert_array_equal(unpack_base3(value["codes"].tobytes(), q.numel()), q.numpy().reshape(-1))
            np.testing.assert_array_equal(value["scales"], scales.numpy())
            assert value["codes"].dtype == np.uint8
        else:
            target = value.astype(np.float32) if value.dtype == np.float16 else value
            np.testing.assert_array_equal(target, state[name].numpy())


def test_packed_reader_rejects_falsified_storage_and_code_count(tmp_path):
    fixture(tmp_path)
    path = tmp_path / "manifest.json"
    record = json.loads(path.read_text())
    record["storage"]["scales_bytes"] += 2
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Storage accounting"):
        read_packed(tmp_path)
    record["storage"]["scales_bytes"] -= 2
    record["layers"][0]["positive_codes"] += 1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="code counts"):
        read_packed(tmp_path)


def test_packed_reader_rejects_file_tampering_and_cpu_backend(tmp_path):
    fixture(tmp_path)
    with (tmp_path / "model.tarc").open("ab") as stream:
        stream.write(b"extra")
    with pytest.raises(ValueError, match="hash mismatch"):
        read_packed(tmp_path)
    with pytest.raises(ValueError, match="CUDA GPU"):
        load_packed_model(tmp_path, "cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel test")
@pytest.mark.parametrize("shape,stride,padding", [((35, 7, 3, 3), 2, 1), ((19, 5, 1, 1), 1, 0),
                                                    ((64, 64, 3, 3), 1, 1)])
def test_cuda_packed_convolution_crosses_byte_scale_and_output_tile_boundaries(shape, stride, padding):
    torch.manual_seed(47)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    h = 56 if shape[0] == 64 else 11
    q = torch.randint(-1, 2, shape, dtype=torch.int8)
    layout = GroupLayout(shape, "grouped", 64)
    scales = (torch.rand(layout.group(q)[0].shape[0]) * .2).half()
    codes = torch.from_numpy(np.frombuffer(pack_base3(q.numpy()), np.uint8).copy()).cuda()
    x = torch.randn(2, shape[1], h, h, device="cuda")
    with torch.inference_mode():
        actual = packed_conv(x, codes, scales.cuda(), None, out_channels=shape[0], kernel_size=shape[2:],
                             stride=(stride, stride), padding=(padding, padding))
        expected = torch.nn.functional.conv2d(x, layout.reconstruct(q, scales).cuda(), stride=stride, padding=padding)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel test")
def test_cuda_dense_exclusions_remain_fp16_and_linear_handles_nonmultiple_width():
    x = torch.randn(2, 3, 112, 112, device="cuda")
    weight = torch.randn(64, 3, 3, 3, device="cuda").half()
    with torch.inference_mode():
        actual = packed_conv(x, None, None, weight, out_channels=64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        expected = torch.nn.functional.conv2d(x, weight.float(), padding=1)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        a, w, b = torch.randn(3, 129, device="cuda"), torch.randn(37, 129, device="cuda").half(), torch.randn(37, device="cuda")
        torch.testing.assert_close(dense_linear(a, w, b), torch.nn.functional.linear(a, w.float(), b), atol=1e-5, rtol=1e-5)
    assert weight.dtype == torch.float16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel test")
def test_cuda_rejects_dense_shadows_and_mismatched_buffers():
    x = torch.randn(1, 3, 5, 5, device="cuda")
    with pytest.raises(ValueError, match="Dense exclusions must be FP16"):
        packed_conv(x, None, None, torch.randn(4, 3, 3, 3, device="cuda"), out_channels=4,
                    kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    with pytest.raises(ValueError, match="dimensions"):
        packed_conv(x, torch.zeros(1, dtype=torch.uint8, device="cuda"), torch.ones(4, dtype=torch.float16, device="cuda"), None,
                    out_channels=4, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    with pytest.raises(ValueError, match="geometry"):
        packed_conv(x, None, None, torch.ones(4, 3, 3, 3, dtype=torch.float16, device="cuda"),
                    out_channels=4, kernel_size=(3, 3), stride=(0, 1), padding=(1, 1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA R100 integration")
def test_real_r100_has_no_float32_matrix_shadows_and_preserves_embeddings():
    root = Path(__file__).resolve().parents[1]
    path = root / "releases/huggingface/arcface-r100-ternary-v0.1.1"
    inputs = root / "data/validation_ms1mv2/rgb_inputs.npy"
    if not path.is_dir() or not inputs.is_file():
        pytest.skip("Local research artifacts are not distributed with tests")
    from ternary_arcface.packing.artifact import load_ternary_model
    model, _, _ = load_packed_model(path)
    assert resident_storage(model)["total_bytes"] < 39_000_000
    assert not any(value.dtype == torch.float32 and value.ndim >= 2 for value in [*model.parameters(), *model.buffers()])
    assert len([module for module in model.modules() if getattr(module, "codes", None) is not None]) == 102
    ref, _, _ = load_ternary_model(path, "cuda")
    pixels = torch.from_numpy(np.load(inputs, mmap_mode="r")[:4].copy()).permute(0, 3, 1, 2).contiguous().float().cuda()
    with torch.inference_mode():
        actual, expected = model(pixels), ref(pixels)
    cosine = torch.nn.functional.cosine_similarity(actual.double(), expected.double())
    assert float(cosine.min()) > .99999999
    model.train()
    with pytest.raises(ValueError, match="inference-only"):
        model(pixels)
