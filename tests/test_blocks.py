"""Synthetic mechanics only; real face quality is measured separately."""
import copy
import pytest
import torch
from torch import nn
from ternary_arcface.quant.methods import quantize_weight
from ternary_arcface.quant.blocks import LearnableTernary,reconstruct_block,apply_batches
from ternary_arcface.packing.artifact import write_artifact,read_artifact,eligible_weight_names


class ResidualToy(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(3,4,3,padding=1,bias=False)
        self.bn=nn.BatchNorm2d(4)
        self.prelu=nn.PReLU(4)
        self.conv2=nn.Conv2d(4,3,3,padding=1,bias=False)
    def forward(self,x): return x+self.conv2(self.prelu(self.bn(self.conv1(x))))


def test_hard_forward_and_gradients_preserve_ternary_fp16_storage():
    torch.manual_seed(18)
    original=torch.randn(4,3,3,3)
    q,alpha,layout,_=quantize_weight(original,group_size=32)
    entry=LearnableTernary(original,q,alpha,layout)
    torch.testing.assert_close(entry(),layout.reconstruct(q,alpha),rtol=0,atol=0)
    entry().square().sum().backward()
    assert torch.isfinite(entry.latent.grad).all() and entry.latent.grad.abs().sum()>0
    assert torch.isfinite(entry.log_scales.grad).all() and entry.log_scales.grad.abs().sum()>0
    codes,scales,export_layout=entry.export()
    assert codes.dtype==torch.int8 and scales.dtype==torch.float16
    torch.testing.assert_close(entry().detach(),export_layout.reconstruct(codes,scales),rtol=0,atol=0)


def test_joint_reconstruction_uses_changed_inputs_and_preserves_dense_buffers(tmp_path):
    torch.manual_seed(81)
    teacher=ResidualToy().eval()
    candidate=copy.deepcopy(teacher)
    original={k:v.detach().clone() for k,v in teacher.state_dict().items()}
    qmap={}
    originals={}
    for key in ["conv1.weight","conv2.weight"]:
        q,alpha,layout,_=quantize_weight(original[key],group_size=32)
        candidate.get_parameter(key).data.copy_(layout.reconstruct(q,alpha))
        qmap[key]=(q,alpha,layout)
        originals[key]=original[key]
    x=torch.randn(16,3,8,8)
    student_x=x+.03*torch.randn_like(x)
    targets=apply_batches(teacher,x,"cpu",4)
    before=float((candidate(student_x)-targets).square().mean().detach())
    exports,detail=reconstruct_block(candidate,student_x,targets,qmap,originals,"cpu",steps=40,batch_size=4,
        learning_rate=.005,audit_every=10,selection_faces=16,seed=11)
    after=float((candidate(student_x)-targets).square().mean())
    assert after<before
    assert detail["final_block_mse"]==pytest.approx(after,rel=1e-5)
    assert all(b["accepted_best_mse"]<=a["accepted_best_mse"] for a,b in zip(detail["trace"],detail["trace"][1:]))
    for key,value in teacher.state_dict().items(): torch.testing.assert_close(value,original[key],rtol=0,atol=0)
    for key in ["bn.running_mean","bn.running_var","prelu.weight"]:
        torch.testing.assert_close(candidate.state_dict()[key],original[key],rtol=0,atol=0)
    prepared={key:(q,alpha,layout,{"method":"block-aware","block":"synthetic_test"}) for key,(q,alpha,layout) in exports.items()}
    settings={"method":"block-aware","scale":"grouped","group_size":32,"packing":"base3"}
    manifest=write_artifact(teacher,tmp_path,settings,{"synthetic_fixture":True},prepared_weights=prepared)
    collected={}
    state,_=read_artifact(tmp_path,collected)
    assert set(collected)==set(eligible_weight_names(teacher))
    for key,(q,alpha,layout) in exports.items():
        torch.testing.assert_close(state[key],layout.reconstruct(q,alpha),rtol=0,atol=0)
        assert torch.equal(collected[key][0],q) and torch.equal(collected[key][1],alpha)
    assert manifest["statistics"]["theoretical_code_bits_per_ternary_weight"]==1.6


def test_prepared_export_rejects_missing_weights_and_nonternary_codes(tmp_path):
    model=ResidualToy().eval()
    settings={"method":"block-aware","scale":"grouped","group_size":32,"packing":"base3"}
    with pytest.raises(ValueError,match="requires independently"):
        write_artifact(model,tmp_path/"missing",settings,{})
    prepared={}
    for key in eligible_weight_names(model):
        q,alpha,layout,_=quantize_weight(model.state_dict()[key],group_size=32)
        prepared[key]=(q,alpha,layout,{})
    broken=copy.deepcopy(prepared)
    broken["conv1.weight"][0][0,0,0,0]=2
    with pytest.raises(ValueError,match="not exact ternary"):
        write_artifact(model,tmp_path/"bad",settings,{},prepared_weights=broken)


def test_valid_zero_scale_is_exact_at_initialization_and_can_recover():
    original=torch.ones(2,3,3,3)*.02
    q,alpha,layout,_=quantize_weight(original,group_size=32)
    alpha=alpha.clone()
    alpha[0]=0
    entry=LearnableTernary(original,q,alpha,layout)
    torch.testing.assert_close(entry(),layout.reconstruct(q,alpha),rtol=0,atol=0)
    loss=(entry()-original).square().sum()
    loss.backward()
    assert entry.log_scales.grad[0]<0
    with torch.no_grad(): entry.log_scales[0]=.1
    entry.project_parameters()
    codes,scales,_=entry.export()
    assert scales[0]>0 and torch.isfinite(entry()).all()
