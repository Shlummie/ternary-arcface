"""Joint residual-block reconstruction with exact ternary forward weights.

Gradients are surrogate straight-through derivatives for integer assignment
and FP16 scale rounding. Checkpoint selection uses the true hard-code block
output MSE on a fixed subset of calibration faces, never heldout/test faces.
"""
import torch
from torch import nn
from torch.func import functional_call
from .methods import GroupLayout


class LearnableTernary(nn.Module):
    def __init__(self,original,codes,scales,layout):
        super().__init__()
        if layout.mode!="grouped" or tuple(original.shape)!=layout.shape or tuple(codes.shape)!=layout.shape:
            raise ValueError("Block reconstruction requires matching grouped weights")
        if codes.dtype!=torch.int8 or not ((codes>=-1)&(codes<=1)).all():
            raise ValueError("Initial block codes must be exactly ternary")
        if scales.dtype!=torch.float16 or not torch.isfinite(scales).all() or (scales<0).any():
            raise ValueError("Initial block scales must be finite nonnegative FP16")
        self.layout=layout
        source,valid=layout.group(original.float())
        mean=(source.abs()*valid).sum(dim=1)/valid.sum(dim=1)
        # A zero scale is a valid activation-aware result. Preserve its exact
        # zero forward value while allowing a positive scale to be learned.
        self.register_buffer("zero_scale",scales==0)
        self.register_buffer("scale_base",torch.where(scales>0,scales.float(),mean.clamp_min(1e-6)))
        values,_=layout.group(codes)
        expanded=layout.restore(torch.ones_like(values,dtype=torch.float32)*self.scale_base[:,None])
        # Preserve every initial hard code while retaining a bounded hint of
        # its position relative to the source weight's quantization boundary.
        hint=0.49*torch.tanh(original.float()/expanded-codes.float())
        self.latent=nn.Parameter(codes.float()+hint)
        self.log_scales=nn.Parameter(torch.zeros_like(scales,dtype=torch.float32))

    def positive_scales(self):
        return self.scale_base*(self.log_scales.exp()-self.zero_scale.float()).clamp_min(0)

    def forward(self):
        hard=self.latent.round().clamp(-1,1)
        q=self.latent+(hard-self.latent).detach()
        alpha=self.positive_scales()
        stored=alpha.half().float()
        scale=alpha+(stored-alpha).detach()
        values,_=self.layout.group(q)
        return self.layout.restore(values*scale[:,None])

    @torch.no_grad()
    def project_parameters(self):
        self.latent.clamp_(-1.499,1.499)
        self.log_scales.clamp_(min=-4,max=4)
        self.log_scales.copy_(torch.where(self.zero_scale,self.log_scales.clamp_min(0),self.log_scales))

    @torch.no_grad()
    def export(self):
        q=self.latent.round().clamp(-1,1).to(torch.int8).cpu()
        alpha=self.positive_scales().half().cpu()
        if not torch.isfinite(alpha).all() or (alpha<0).any():
            raise ValueError("Invalid exported block scales")
        return q,alpha,self.layout


@torch.no_grad()
def apply_batches(module,inputs,device="cuda",batch_size=8):
    """Exact FP32 feature propagation, with only a minibatch resident on GPU."""
    output=None
    for start in range(0,len(inputs),batch_size):
        result=module(inputs[start:start+batch_size].to(device,dtype=torch.float32)).float()
        if not torch.isfinite(result).all():
            raise ValueError("Non-finite propagated block features")
        if output is None:
            output=torch.empty((len(inputs),*result.shape[1:]),dtype=torch.float32,device="cpu")
        output[start:start+len(result)].copy_(result.cpu())
    return output


def reconstruct_block(block,inputs,targets,quantized,original_weights,device="cuda",steps=300,batch_size=8,
                      learning_rate=.005,audit_every=50,selection_faces=64,seed=20261001):
    if not 1<=steps<=2000 or not 1<=batch_size<=16 or not 2<=selection_faces<=len(inputs):
        raise ValueError("Invalid bounded block reconstruction settings")
    if len(inputs)!=len(targets) or not quantized or set(quantized)!=set(original_weights):
        raise ValueError("Block inputs, targets and grouped weights must match")
    if not 0<learning_rate<=.05 or not 1<=audit_every<=steps:
        raise ValueError("Invalid learning-rate/audit bounds")
    block=block.eval().to(device).requires_grad_(False)
    entries={key:LearnableTernary(original_weights[key].to(device),q.to(device),alpha.to(device),layout).to(device)
             for key,(q,alpha,layout) in quantized.items()}
    parameters=[p for entry in entries.values() for p in entry.parameters()]
    optimizer=torch.optim.Adam(parameters,lr=learning_rate)
    generator=torch.Generator().manual_seed(seed)
    selected=torch.randperm(len(inputs),generator=generator)[:selection_faces]
    target_energy=float(targets[selected].square().mean())

    def replacements(): return {key:entry() for key,entry in entries.items()}

    @torch.no_grad()
    def score():
        squared_error=0.
        count=0
        weights=replacements()
        for start in range(0,len(selected),batch_size):
            indexes=selected[start:start+batch_size]
            y=functional_call(block,weights,(inputs[indexes].to(device),),strict=False)
            target=targets[indexes].to(device)
            squared_error+=float((y-target).square().sum())
            count+=y.numel()
        return squared_error/count

    initial=score()
    best=initial
    best_parameters={key:{name:p.detach().clone() for name,p in entry.named_parameters()} for key,entry in entries.items()}
    trace=[{"step":0,"actual_block_mse":initial,"accepted_best_mse":initial}]
    loss_history=[]
    for step in range(1,steps+1):
        indexes=torch.randint(len(inputs),(batch_size,),generator=generator)
        x=inputs[indexes].to(device)
        target=targets[indexes].to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction=functional_call(block,replacements(),(x,),strict=False)
        # Normalize by each face's teacher-output energy, preserving the
        # complete spatial block target and its residual/projection path.
        dimensions=tuple(range(1,target.ndim))
        loss=((prediction-target).square().mean(dim=dimensions)/target.square().mean(dim=dimensions).clamp_min(1e-12)).mean()
        if not torch.isfinite(loss): raise ValueError("Non-finite block reconstruction loss")
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
            raise ValueError("Non-finite block reconstruction gradient")
        optimizer.step()
        for entry in entries.values(): entry.project_parameters()
        if step==1 or step%audit_every==0 or step==steps:
            actual=score()
            if actual<best:
                best=actual
                best_parameters={key:{name:p.detach().clone() for name,p in entry.named_parameters()} for key,entry in entries.items()}
            trace.append({"step":step,"actual_block_mse":actual,"accepted_best_mse":best})
            loss_history.append({"step":step,"minibatch_relative_output_mse":float(loss.detach())})
    with torch.no_grad():
        for key,entry in entries.items():
            for name,p in entry.named_parameters(): p.copy_(best_parameters[key][name])
            q,alpha,layout=entry.export()
            block.get_parameter(key).copy_(layout.reconstruct(q.to(device),alpha.to(device)))
    final=score()
    if abs(final-best)>max(1e-7,abs(best)*1e-5):
        raise ValueError("Restored hard ternary checkpoint disagrees with its selected block error")
    exports={key:entry.export() for key,entry in entries.items()}
    detail={"objective":"mean((teacher_block(teacher_inputs)-ternary_block(propagated_student_inputs))^2)",
        "gradient_objective":"mean over faces of block MSE / teacher-output mean square",
        "initial_block_mse":initial,"final_block_mse":final,"teacher_output_mean_square":target_energy,
        "relative_mse_initial":initial/max(target_energy,1e-12),"relative_mse_final":final/max(target_energy,1e-12),
        "trace":trace,"training_loss_samples":loss_history,"steps":steps,"batch_size":batch_size,
        "selection_faces":selection_faces,"selection_source":"fixed seeded subset of calibration faces; no heldout/benchmark selection",
        "code_gradient":"straight-through hard round/clamp","scale_gradient":"straight-through FP16 rounding with nonnegative offset-exponential scales",
        "latent_weights_retained_in_artifact":False}
    return exports,detail
