"""Readable symmetric ternary approximations W ~= alpha*Q.

Threshold search is a simple baseline. Sorted support search solves the
unweighted per-group reconstruction objective exactly (before FP16 scale
rounding). Alternating updates are also available for comparison.
"""
from dataclasses import dataclass, asdict
import math
import torch
import torch.nn.functional as F


@dataclass
class GroupLayout:
    shape: tuple
    mode: str
    group_size: int=128

    def __post_init__(self):
        self.shape=tuple(self.shape)
        if len(self.shape)<2 or min(self.shape)<=0:
            raise ValueError("Only nonempty convolution/linear weight tensors are supported")
        if self.mode not in ["per-tensor","per-channel","grouped"] or self.group_size<=0:
            raise ValueError("Invalid grouping mode/size")

    @property
    def inner(self):
        return math.prod(self.shape[1:])

    def group(self,weight):
        if tuple(weight.shape)!=self.shape:
            raise ValueError("Weight shape disagrees with layout")
        if self.mode=="per-tensor":
            return weight.reshape(1,-1),torch.ones((1,weight.numel()),device=weight.device,dtype=torch.bool)
        if self.mode=="per-channel":
            values=weight.reshape(self.shape[0],-1)
            return values,torch.ones_like(values,dtype=torch.bool)
        rows=weight.reshape(self.shape[0],-1)
        padding=(-self.inner)%self.group_size
        values=F.pad(rows,(0,padding)).reshape(-1,self.group_size)
        valid=F.pad(torch.ones_like(rows,dtype=torch.bool),(0,padding),value=False).reshape_as(values)
        return values,valid

    def restore(self,grouped):
        if self.mode=="grouped":
            return grouped.reshape(self.shape[0],-1)[:,:self.inner].reshape(self.shape)
        return grouped.reshape(self.shape)

    def reconstruct(self,codes,scales):
        values,valid=self.group(codes)
        if scales.numel()!=values.shape[0]:
            raise ValueError("Scale count disagrees with grouping layout")
        return self.restore(values.float()*scales.reshape(-1,1).float())

    def metadata(self):
        return asdict(self)


def optimal_scale(values,codes,valid):
    denominator=(codes.square()*valid).sum(dim=1)
    return torch.where(denominator>0,(values*codes*valid).sum(dim=1)/denominator.clamp_min(1),0)


def group_errors(values,codes,scales,valid):
    return ((values-codes*scales[:,None]).square()*valid).sum(dim=1)


def threshold_search(values,valid,steps=48):
    mean=(values.abs()*valid).sum(dim=1)/valid.sum(dim=1).clamp_min(1)
    best_error=torch.full_like(mean,torch.inf)
    best_codes=torch.zeros_like(values)
    best_scales=torch.zeros_like(mean)
    for factor in torch.linspace(0,2.5,steps,device=values.device):
        codes=values.sign()*((values.abs()>factor*mean[:,None])&valid)
        scales=optimal_scale(values,codes,valid)
        error=group_errors(values,codes,scales,valid)
        improved=error<best_error
        best_error=torch.minimum(best_error,error)
        best_codes=torch.where(improved[:,None],codes,best_codes)
        best_scales=torch.where(improved,scales,best_scales)
    return best_codes,best_scales,{"search_steps":steps,"threshold_factors":[0,2.5]}


def exact_support_search(values,valid):
    # For fixed support of k weights, alpha = sum(|w_i|)/k and residual
    # SSE = sum(w_i^2) - sum(|w_i|)^2/k. The best k-element support contains
    # the k largest magnitudes. Enumerating all k therefore gives a global
    # optimum for this unweighted group with one nonnegative symmetric scale.
    magnitudes,indices=(values.abs()*valid).sort(dim=1,descending=True)
    prefix=magnitudes.cumsum(dim=1)
    counts=torch.arange(1,values.shape[1]+1,device=values.device,dtype=values.dtype)
    benefit=prefix.square()/counts
    benefit=benefit.masked_fill(counts[None,:]>valid.sum(dim=1)[:,None],-torch.inf)
    best=benefit.argmax(dim=1)
    scales=prefix.gather(1,best[:,None]).squeeze(1)/(best+1)
    active=(counts[None,:] <= (best+1)[:,None]) & (scales[:,None]>0)
    sorted_codes=values.gather(1,indices).sign()*active
    codes=torch.zeros_like(values).scatter(1,indices,sorted_codes)*valid
    return codes,scales,{"support_search":"all valid k; global unweighted group optimum before scale rounding"}


def alternating(values,valid,iterations=20):
    codes,scales,details=threshold_search(values,valid)
    trace=[float(group_errors(values,codes,scales,valid).sum())]
    for _ in range(iterations):
        proposed=values.sign()*((values.abs()>scales[:,None]/2)&valid)
        next_scales=optimal_scale(values,proposed,valid)
        error=group_errors(values,proposed,next_scales,valid)
        previous=group_errors(values,codes,scales,valid)
        improved=error<previous
        codes=torch.where(improved[:,None],proposed,codes)
        scales=torch.where(improved,next_scales,scales)
        trace.append(float(group_errors(values,codes,scales,valid).sum()))
        if not improved.any():
            break
    return codes,scales,{**details,"iterations":len(trace)-1,"sse_trace":trace}


@torch.inference_mode()
def quantize_weight(weight,mode="grouped",group_size=128,method="optimized",scale_dtype=torch.float16):
    if not torch.isfinite(weight).all():
        raise ValueError("Cannot quantize nonfinite weights")
    layout=GroupLayout(tuple(weight.shape),mode,group_size)
    values,valid=layout.group(weight.float())
    implementations={"threshold":threshold_search,"optimized":exact_support_search,"alternating":alternating}
    if method not in implementations:
        raise ValueError(f"Unknown ternary method: {method}")
    codes,scales,details=implementations[method](values,valid)
    actual_codes=layout.restore(codes.to(torch.int8))
    stored_scales=scales.to(scale_dtype)
    if not torch.isfinite(stored_scales).all():
        raise ValueError("Scale cannot be represented in the chosen storage precision")
    reconstructed=layout.reconstruct(actual_codes,stored_scales)
    return actual_codes,stored_scales,layout,{**details,"method":method,"mse_before_scale_rounding":float(group_errors(values,codes,scales,valid).sum()/weight.numel()),
            "mse_after_scale_rounding":float((weight.float()-reconstructed).square().mean()),
            "relative_weight_l2_error":float(torch.linalg.vector_norm(weight.float()-reconstructed)/torch.linalg.vector_norm(weight.float()).clamp_min(1e-12)),
            "zero_codes":int((actual_codes==0).sum()),"positive_codes":int((actual_codes==1).sum()),"negative_codes":int((actual_codes==-1).sum())}
