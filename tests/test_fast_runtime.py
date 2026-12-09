from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from ternary_arcface.packing.codes import pack_base3
from ternary_arcface.quant.methods import GroupLayout
from ternary_arcface.runtime.blas import DenseBlas
from ternary_arcface.runtime.fast import FastConv2d
from ternary_arcface.runtime.model import load_packed_model, resident_storage

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Fast CUDA runtime")


def test_fast_decode_preserves_grouped_weights_in_channels_last_layout():
    torch.manual_seed(71)
    shape = (35, 7, 3, 3)
    q = torch.randint(-1, 2, shape, dtype=torch.int8)
    layout = GroupLayout(shape, "grouped", 64)
    scales = torch.rand(layout.group(q)[0].shape[0]).half()
    value = {"shape": shape, "group_size": 64,
             "codes": np.frombuffer(pack_base3(q.numpy()), np.uint8), "scales": scales.numpy()}
    module = FastConv2d(nn.Conv2d(7, 35, 3, padding=1, stride=2, bias=False), value, "cuda", False)
    x = torch.randn(2, 7, 11, 11, device="cuda")
    with torch.inference_mode():
        actual = module(x)
        expected = torch.nn.functional.conv2d(x.half().to(memory_format=torch.channels_last),
                                              layout.reconstruct(q, scales).half().cuda().to(memory_format=torch.channels_last),
                                              stride=2, padding=1)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual.dtype == torch.float16 and actual.is_contiguous(memory_format=torch.channels_last)
    assert module.codes.dtype == torch.uint8 and module.dense_weight is None


def test_fast_fc_accumulates_to_float32_without_a_float32_weight_matrix():
    torch.manual_seed(72)
    x, w, b = torch.randn(3, 129, device="cuda").half(), torch.randn(37, 129, device="cuda").half(), torch.randn(37, device="cuda")
    blas = DenseBlas(x.device)
    with torch.inference_mode():
        actual = blas.linear(x, w, b)
        expected = torch.nn.functional.linear(x.float(), w.float(), b)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert actual.dtype == torch.float32 and w.dtype == torch.float16
    assert blas.workspace.dtype == torch.uint8 and blas.workspace.numel() == 4 * 1024**2


def test_fast_r100_graph_replay_keeps_outputs_stable_across_streams_and_shapes():
    root = Path(__file__).resolve().parents[1]
    path = root / "releases/huggingface/arcface-r100-ternary-v0.1.1"
    inputs = root / "data/validation_ms1mv2/rgb_inputs.npy"
    if not path.is_dir() or not inputs.is_file():
        pytest.skip("Local research artifacts are not distributed with tests")
    from ternary_arcface.hub import TernaryArcFace
    fast = TernaryArcFace.from_pretrained(path, device="cuda", backend="packed-cuda-fast")
    assert resident_storage(fast)["total_bytes"] == 38376236
    assert not any(t.dtype == torch.float32 and t.ndim >= 2 for t in [*fast.parameters(), *fast.buffers()])
    pixels = torch.from_numpy(np.load(inputs, mmap_mode="r")[:4].copy()).permute(0, 3, 1, 2).contiguous().float().cuda()
    reference, _, _ = load_packed_model(path)
    with torch.inference_mode():
        actual, expected = fast(pixels), reference(pixels)
        assert float(torch.nn.functional.cosine_similarity(actual.double(), expected.double()).min()) > .99999
        original = fast(pixels[:1])
        saved = original.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            other = fast(pixels[1:2])
        torch.cuda.current_stream().wait_stream(stream)
        torch.testing.assert_close(original, saved, atol=0, rtol=0)
        assert not torch.equal(original, other)
        assert fast.backbone.graph_memory()["cached_shapes"] == 1
        assert fast.backbone.graph_memory()["cached_batch_size"] == 1
        captures = fast.backbone.graph_capture_count
        embedding = fast.embed(pixels[:1])
        assert fast.backbone.graph_capture_count == captures
        torch.testing.assert_close(embedding.norm(dim=1), torch.ones(1, device="cuda", dtype=torch.float64))
    fast.train()
    with pytest.raises(ValueError, match="inference-only"):
        fast(pixels[:1])
