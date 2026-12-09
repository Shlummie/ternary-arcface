"""Small, explicit output-reconstruction optimizer using separate input samples.

Codes and FP16 scales are accepted only when the actual ||WX-W_hat X||^2
decreases. This is a local search, not a claim of globally optimal assignment.
"""
import torch


@torch.inference_mode()
def activation_reconstruct(weight,codes,scales,layout,inputs,iterations=4):
    rows=weight.shape[0]
    original=weight.float().reshape(rows,-1)
    x=inputs.to(device=weight.device,dtype=torch.float32)
    if x.ndim!=2 or x.shape[0]!=original.shape[1] or x.shape[1]<2 or not torch.isfinite(x).all():
        raise ValueError("Calibration X must be finite [flattened input features, >=2 samples]")
    if not 1<=iterations<=20:
        raise ValueError("Activation iterations must be between 1 and 20")
    target=original@x

    def error(q,alpha):
        reconstructed=layout.reconstruct(q,alpha).reshape_as(original)
        residual=target-reconstructed@x
        return float(residual.square().mean()),reconstructed,residual

    def improve_scales(q,alpha):
        # Coordinate least squares includes the contributions of every other
        # group in the same output row. Cross-group terms are not discarded.
        alpha=alpha.clone().half()
        _,_,residual=error(q,alpha)
        flat=q.reshape_as(original).float()
        if layout.mode=="per-tensor":
            z=flat@x
            candidate=((z*target).sum()/z.square().sum().clamp_min(1e-20)).clamp_min(0).half().reshape(1)
            if torch.isfinite(candidate).all() and error(q,candidate)[0]<error(q,alpha)[0]:
                alpha=candidate
            return alpha
        width=original.shape[1] if layout.mode=="per-channel" else layout.group_size
        count=(original.shape[1]+width-1)//width
        grouped=alpha.reshape(rows,count)
        for group in range(count):
            start,stop=group*width,min((group+1)*width,original.shape[1])
            z=flat[:,start:stop]@x[start:stop]
            old=grouped[:,group].float()
            numerator=(z*(residual+old[:,None]*z)).sum(dim=1)
            candidate=(numerator/z.square().sum(dim=1).clamp_min(1e-20)).clamp_min(0).half()
            next_residual=residual-(candidate.float()-old)[:,None]*z
            accepted=torch.isfinite(candidate)&(next_residual.square().sum(dim=1)<residual.square().sum(dim=1))
            grouped[:,group]=torch.where(accepted,candidate,grouped[:,group])
            residual=torch.where(accepted[:,None],next_residual,residual)
        return grouped.reshape(-1)

    codes=codes.clone()
    scales=scales.clone().half()
    initial,_,_=error(codes,scales)
    trace=[initial]
    candidate=improve_scales(codes,scales)
    if error(codes,candidate)[0]<initial:
        scales=candidate
    trace.append(error(codes,scales)[0])
    energy=x.square().sum(dim=1).clamp_min(1e-20)
    for _ in range(iterations):
        current,reconstructed,residual=error(codes,scales)
        # Diagonal curvature supplies a readable preconditioner. Simultaneous
        # code proposals can overshoot with correlated inputs, so damped
        # alternatives must pass the full actual output-error acceptance test.
        displacement=(residual@x.T)/energy[None,:]
        grouped,valid=layout.group(codes)
        expanded=layout.restore(torch.ones_like(grouped)*scales.float()[:,None]).reshape_as(original)
        best_codes,best_scales,best_error=codes,scales,current
        for damping in (1.0,0.5,0.25,0.125):
            proposed=torch.round((reconstructed+damping*displacement)/expanded.clamp_min(1e-12)).clamp(-1,1).to(torch.int8).reshape(weight.shape)
            if torch.equal(proposed,codes):
                continue
            alpha=improve_scales(proposed,scales)
            proposed_error,_,_=error(proposed,alpha)
            if proposed_error<best_error:
                best_codes,best_scales,best_error=proposed,alpha,proposed_error
        codes,scales=best_codes,best_scales
        trace.append(best_error)
        if best_error>=current:
            break
    final,reconstructed,_=error(codes,scales)
    difference=original-reconstructed
    return codes,scales,{"method":"activation-aware","calibration_samples":x.shape[1],
        "activation_objective":"mean((W@X - (FP16_scale*Q)@X)^2), full cross-group terms",
        "activation_mse_initial":initial,"activation_mse_final":final,"activation_mse_trace":trace,
        "iterations":len(trace)-2,"mse_after_scale_rounding":float(difference.square().mean()),
        "relative_weight_l2_error":float(torch.linalg.vector_norm(difference)/torch.linalg.vector_norm(original).clamp_min(1e-12)),
        "zero_codes":int((codes==0).sum()),"positive_codes":int((codes==1).sum()),"negative_codes":int((codes==-1).sum())}
