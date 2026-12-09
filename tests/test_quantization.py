from itertools import product
import numpy as np
import pytest
import torch
from ternary_arcface.quant.methods import quantize_weight,GroupLayout


def test_optimized_matches_exhaustive_ternary_support_search():
    values=np.array([-.31,.07,.66,-1.2,.8,0.0])
    best=np.inf
    for codes in product([-1,0,1],repeat=len(values)):
        q=np.array(codes)
        alpha=max(0,float(values@q/(q@q))) if q@q else 0
        best=min(best,float(np.sum((values-alpha*q)**2)))
    weight=torch.tensor(values,dtype=torch.float32).reshape(1,-1)
    codes,scales,layout,info=quantize_weight(weight,mode="per-tensor",method="optimized",scale_dtype=torch.float32)
    assert float((weight-layout.reconstruct(codes,scales)).square().sum())==pytest.approx(best,abs=1e-6)
    assert set(codes.flatten().tolist())<=set([-1,0,1])


@pytest.mark.parametrize("mode,size",[("per-tensor",128),("per-channel",128),("grouped",32),("grouped",64),("grouped",128),("grouped",256)])
def test_grouping_padding_scales_and_reconstruction(mode,size):
    weight=torch.linspace(-1,1,3*37).reshape(3,37)
    codes,scales,layout,info=quantize_weight(weight,mode,size,"optimized")
    assert codes.shape==weight.shape
    assert scales.dtype==torch.float16
    restored=layout.reconstruct(codes,scales)
    assert restored.shape==weight.shape
    grouped,mask=layout.group(weight)
    assert mask.sum().item()==weight.numel()
    assert layout.restore(grouped).equal(weight)


def test_exact_optimizer_beats_threshold_grid_before_rounding():
    weight=torch.randn(7,71,generator=torch.Generator().manual_seed(3))
    _,_,_,simple=quantize_weight(weight,method="threshold")
    _,_,_,strong=quantize_weight(weight,method="optimized")
    assert strong["mse_before_scale_rounding"]<=simple["mse_before_scale_rounding"]+1e-7
    _,_,_,iterative=quantize_weight(weight,method="alternating")
    assert all(after<=before+1e-6 for before,after in zip(iterative["sse_trace"],iterative["sse_trace"][1:]))


def test_zero_group_and_nonfinite_weights():
    codes,scales,layout,_=quantize_weight(torch.zeros(2,5),method="optimized")
    assert not codes.any() and not scales.any() and not layout.reconstruct(codes,scales).any()
    with pytest.raises(ValueError):
        quantize_weight(torch.tensor([[float("inf")]]))
