"""Bounded embedding distillation with exact hard ternary forward weights."""
import torch
from torch.func import functional_call


def feature_loss(prediction,target,raw_mse_coefficient=.1):
    unit=torch.nn.functional.normalize(prediction,dim=1)
    reference=torch.nn.functional.normalize(target,dim=1)
    angular=(1-(unit*reference).sum(dim=1)).mean()
    relative=(prediction-target).square().sum(dim=1)/target.square().sum(dim=1).clamp_min(1e-12)
    return angular+raw_mse_coefficient*relative.mean()


@torch.no_grad()
def paired_cosine_score(model,entries,images,targets,indexes,device="cuda",batch_size=8):
    """Actual hard original+flip output cosine, with float64 normalization."""
    weights={key:entry() for key,entry in entries.items()}
    cosine=[]
    for start in range(0,len(indexes),batch_size):
        ix=indexes[start:start+batch_size]
        x=images[ix].to(device,dtype=torch.float32)
        output= functional_call(model,weights,(x,),strict=False).double().cpu()
        output+=functional_call(model,weights,(x.flip(-1),),strict=False).double().cpu()
        reference=targets[ix].double().sum(dim=1)
        output=torch.nn.functional.normalize(output,dim=1)
        reference=torch.nn.functional.normalize(reference,dim=1)
        cosine.append((output*reference).sum(dim=1))
    values=torch.cat(cosine)
    if not torch.isfinite(values).all(): raise ValueError("Nonfinite true calibration cosine")
    return float(1-values.mean())


def distill_embeddings(model,entries,images,targets,settings,device="cuda"):
    model.eval().to(device).requires_grad_(False)
    if len(images)!=len(targets) or targets.ndim!=3 or targets.shape[1]!=2:
        raise ValueError("Each calibration image needs original/flip teacher targets")
    if not 1<=settings["steps"]<=2000 or not 1<=settings["batch_size"]<=16:
        raise ValueError("Distillation budget is outside declared bounds")
    if not 0<settings["learning_rate"]<=.005 or not 1<=settings["audit_every"]<=settings["steps"]:
        raise ValueError("Invalid distillation learning-rate/audit bounds")
    generator=torch.Generator().manual_seed(settings["seed"])
    order=torch.randperm(len(images),generator=generator)
    selected=order[:settings["selection_faces"]]
    training=order[settings["selection_faces"]:]
    if len(selected)<2 or len(training)<settings["batch_size"]: raise ValueError("Invalid calibration fit/selection split")
    for entry in entries.values(): entry.latent.requires_grad_(settings["train_codes"])
    parameters=[p for entry in entries.values() for p in entry.parameters() if p.requires_grad]
    optimizer=torch.optim.Adam(parameters,lr=settings["learning_rate"])
    def capture():
        return {key:{name:p.detach().cpu().clone() for name,p in entry.named_parameters()} for key,entry in entries.items()}
    initial=paired_cosine_score(model,entries,images,targets,selected,device,settings["batch_size"])
    best,best_state=initial,capture()
    trace=[{"step":0,"actual_cosine_loss":initial,"accepted_best_cosine_loss":initial}]
    for step in range(1,settings["steps"]+1):
        indexes=training[torch.randint(len(training),(settings["batch_size"],),generator=generator)]
        flips=torch.randint(2,(len(indexes),),generator=generator).bool()
        x=images[indexes].to(device,dtype=torch.float32)
        x=torch.where(flips.to(device)[:,None,None,None],x.flip(-1),x)
        target=targets[indexes,flips.long()].to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction=functional_call(model,{key:entry() for key,entry in entries.items()},(x,),strict=False)
        loss=feature_loss(prediction,target,settings["raw_mse_coefficient"])
        if not torch.isfinite(loss): raise ValueError("Nonfinite distillation objective")
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
            raise ValueError("Nonfinite distillation gradient")
        optimizer.step()
        for entry in entries.values(): entry.project_parameters()
        if step==1 or step%settings["audit_every"]==0 or step==settings["steps"]:
            actual=paired_cosine_score(model,entries,images,targets,selected,device,settings["batch_size"])
            if actual<best: best,best_state=actual,capture()
            row={"step":step,"actual_cosine_loss":actual,"accepted_best_cosine_loss":best,"minibatch_loss":float(loss.detach())}
            trace.append(row)
            print(f"distill step {step}: true selected cosine {1-actual:.6f}; best {1-best:.6f}",flush=True)
    with torch.no_grad():
        for key,entry in entries.items():
            for name,p in entry.named_parameters(): p.copy_(best_state[key][name])
    final=paired_cosine_score(model,entries,images,targets,selected,device,settings["batch_size"])
    if abs(final-best)>1e-7: raise ValueError("Restored hard model disagrees with selected cosine")
    exports={key:entry.export() for key,entry in entries.items()}
    return exports,{"initial_cosine_loss":initial,"final_cosine_loss":final,"trace":trace,
        "training_faces":len(training),"selection_faces":len(selected),"selection_indexes":selected.tolist(),
        "selection_disjoint_from_distillation_minibatches":True,"selection_source":"Calibration faces used in earlier block fitting; not independent heldout faces",
        "latent_weights_retained_in_artifact":False}
