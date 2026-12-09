"""Synthetic gradient/freeze mechanics; face quality is measured separately."""
import copy
import pytest
import torch
from torch import nn
from ternary_arcface.quant.blocks import LearnableTernary
from ternary_arcface.quant.methods import quantize_weight
from ternary_arcface.quant.distillation import feature_loss,distill_embeddings


def test_feature_loss_preserves_magnitude_information_and_finite_gradients():
    target=torch.tensor([[1.,2.,3.],[3.,-2.,1.]])
    exact=target.clone().requires_grad_()
    assert abs(float(feature_loss(exact,target).detach()))<1e-6
    scaled=(2*target).requires_grad_()
    loss=feature_loss(scaled,target)
    assert float(loss.detach())==pytest.approx(.1,abs=1e-6)
    loss.backward()
    assert torch.isfinite(scaled.grad).all() and scaled.grad.abs().sum()>0


def test_scale_distillation_keeps_codes_and_dense_state_frozen():
    torch.manual_seed(24)
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv=nn.Conv2d(3,4,3,padding=1,bias=False)
            self.bn=nn.BatchNorm2d(4)
            self.prelu=nn.PReLU(4)
            self.fc=nn.Linear(4,5)
        def forward(self,x): return self.fc(self.prelu(self.bn(self.conv(x))).mean(dim=(2,3)))
    teacher=Toy().eval().requires_grad_(False)
    student=copy.deepcopy(teacher)
    images=torch.randn(32,3,8,8)
    targets=torch.stack([teacher(images),teacher(images.flip(-1))],dim=1).detach()
    entries,initial={},{}
    for key in ["conv.weight","fc.weight"]:
        source=teacher.state_dict()[key]
        q,alpha,layout,_=quantize_weight(source,group_size=32)
        initial[key]=(q.clone(),alpha.clone())
        entries[key]=LearnableTernary(source,q,alpha,layout)
        student.get_parameter(key).data.copy_(layout.reconstruct(q,alpha))
    before={key:value.clone() for key,value in student.state_dict().items()}
    settings={"steps":20,"batch_size":4,"learning_rate":.003,"audit_every":5,"selection_faces":8,
        "seed":18,"raw_mse_coefficient":.1,"train_codes":False}
    exports,details=distill_embeddings(student,entries,images,targets,settings,"cpu")
    assert details["training_faces"]==24 and details["selection_faces"]==8
    assert details["final_cosine_loss"]<=details["initial_cosine_loss"]
    assert any(not torch.equal(alpha,initial[key][1]) for key,(_,alpha,_) in exports.items())
    for key,(q,_,_) in exports.items(): assert torch.equal(q,initial[key][0])
    for key,value in student.state_dict().items(): torch.testing.assert_close(value,before[key],rtol=0,atol=0)
