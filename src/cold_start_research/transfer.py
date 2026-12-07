"""Group-transfer experiment; frozen reference modules are not modified."""
import torch
from torch.nn import functional as F
from .clustering import cluster_target
from .packed_tanp import _validate, _distribution, _decode


def _pack(trainer, sx, sy, qx):
    _validate(trainer)
    model=trainer.np
    device=next(model.parameters()).device; dtype=next(model.parameters()).dtype
    ns,nq=[len(x) for x in sx],[len(x) for x in qx]
    batch=len(ns)
    if not batch or min(ns+nq)<1 or len(sy)!=batch or len(nq)!=batch:
        raise ValueError('Invalid episode batch')
    sx=torch.cat(sx).to(device);qx=torch.cat(qx).to(device)
    sy=torch.cat(sy).to(device=device,dtype=dtype)
    e=model.embedding(torch.cat((sx,qx)));se,qe=e[:len(sx)],e[len(sx):]
    so=torch.repeat_interleave(torch.arange(batch,device=device),torch.tensor(ns,device=device))
    qo=torch.repeat_interleave(torch.arange(batch,device=device),torch.tensor(nq,device=device))
    sm=F.one_hot(so,batch).T.to(dtype);qm=F.one_hot(qo,batch).T.to(dtype)
    sn=torch.tensor(ns,device=device,dtype=dtype).unsqueeze(1)
    qn=torch.tensor(nq,device=device,dtype=dtype).unsqueeze(1)
    return se,qe,sy,sm,qm,sn,qn,qo


def _group(model, task):
    memory=model.memoryunit
    distance=torch.norm(task[:,None,:]-memory.array[None,:,:],p=2,dim=2)
    kernel_distance=distance.square() if memory.distance_mode=='squared_l2' else distance
    similarity=(1+kernel_distance/memory.temperature).pow(-(memory.temperature+1)/2)
    c=similarity/similarity.sum(dim=1,keepdim=True)
    return c,c@memory.array,distance.min(dim=1).values


def _adapt(model, task, group, alpha):
    adapted=task+alpha*group
    if model.memoryunit.group_projection is not None:
        adapted=torch.sigmoid(model.memoryunit.group_projection(adapted))
    return adapted


def transfer_objective(trainer,sx,sy,qx,qy,noise=None):
    """Same corrected Group objective; Personal removes centroids AND cluster loss."""
    se,qe,sy,sm,qm,sn,qn,qo=_pack(trainer,sx,sy,qx)
    model=trainer.np; dtype=se.dtype;device=se.device
    qy=torch.cat(qy).to(device=device,dtype=dtype)
    encoded=model.xy_to_z(torch.cat((se,qe)),torch.cat((sy,qy)))
    sr,qr=encoded[:len(se)],encoded[len(se):]
    mc,vc=_distribution(model,(sm@sr)/sn)
    mt,vt=_distribution(model,(sm@sr+qm@qr)/(sn+qn))
    if noise is None:noise=torch.randn_like(mt)
    z=mt+noise*torch.exp(.5*vt)
    task=(sm@model.xy_to_task(se,sy))/sn
    mode=trainer.transfer_mode
    if mode=='group':
        c,g,_=_group(model,task)
        adapted=_adapt(model,task,g,1.)
        regularizer=trainer._lambda*F.kl_div(c.log(),cluster_target(c),reduction='batchmean')
    elif mode=='personal':
        if trainer._lambda!=0:raise ValueError('Personal requires lambda=0')
        # No reference to centroid parameters: their gradients remain None.
        c=torch.full((len(sn),model.clusters_k),1/model.clusters_k,device=device,dtype=dtype)
        adapted=_adapt(model,task,torch.zeros_like(task),0.)
        regularizer=task.new_zeros(())
    else:raise ValueError('Unknown transfer mode')
    predictions=_decode(model.xz_to_y,qe,z,adapted,qo)
    if trainer.prediction_loss=='mse':points=(predictions.flatten()-qy).square()
    else:points=F.binary_cross_entropy_with_logits(predictions.flatten(),qy,reduction='none')
    regression=((qm@points.unsqueeze(1))/qn).mean()
    kl=.5*((torch.exp(vt)+(mt-mc).square())/torch.exp(vc)-1+vc-vt).sum(dim=1).mean()
    return regression+kl+regularizer,c.unsqueeze(1),predictions


def transfer_update(self,*parts):
    self.optimizer.zero_grad()
    loss,c,_=transfer_objective(self,*parts)
    loss.backward();self.optimizer.step()
    return loss.item(),c.detach().cpu().numpy()


def predict_variants(trainer,sx,sy,qx,alphas=(1.,),noise=None):
    """One latent draw shared across alpha interventions. No query labels accepted."""
    se,qe,sy,sm,qm,sn,qn,qo=_pack(trainer,sx,sy,qx)
    model=trainer.np
    mu,lv=_distribution(model,(sm@model.xy_to_z(se,sy))/sn)
    if noise is None:noise=torch.randn_like(mu)
    if noise.shape!=mu.shape:raise ValueError('Noise must have shape [batch,z_dim]')
    z=mu+noise*torch.exp(.5*lv)
    task=(sm@model.xy_to_task(se,sy))/sn
    # For a separately trained Personal model, do not even query centroids.
    if getattr(trainer,'transfer_mode','group')=='personal':
        if any(a!=0 for a in alphas):raise ValueError('Personal inference must use alpha=0')
        c=torch.full((len(sn),model.clusters_k),1/model.clusters_k,device=task.device,dtype=task.dtype)
        g=torch.zeros_like(task);dist=torch.zeros(len(sn),device=task.device,dtype=task.dtype)
    else:c,g,dist=_group(model,task)
    predictions={alpha:_decode(model.xz_to_y,qe,z,_adapt(model,task,g,alpha),qo).flatten() for alpha in alphas}
    diagnostics={'assignments':c,'entropy':-(c*c.clamp_min(1e-30).log()).sum(dim=1)/torch.log(task.new_tensor(c.shape[1])),
                 'max_weight':c.max(dim=1).values,'min_distance':dist,
                 'group_to_personal_norm':g.norm(dim=1)/task.norm(dim=1).clamp_min(1e-12)}
    return predictions,diagnostics


def transfer_testing(trainer,opt,dataset):
    from utils.scorer import add_metric,cal_metric
    trainer.eval();values={k:([],[],[]) for k in (5,7,10)}
    alpha=1. if trainer.transfer_mode=='group' else 0.
    with torch.no_grad():
        for start in range(0,len(dataset),opt['batch_size']):
            sx,sy,qx,qy=zip(*dataset[start:start+opt['batch_size']])
            preds,_=predict_variants(trainer,sx,sy,qx,(alpha,))
            for scores,labels in zip(preds[alpha].cpu().split([len(x) for x in qx]),qy):
                ranking=scores.sort(descending=True).indices
                labels=labels.detach().cpu().numpy()
                for k in (5,7,10):add_metric(ranking,labels,*values[k],k)
    result=[]
    for k in (5,7,10):result.extend(cal_metric(*values[k]))
    return tuple(result)


def parameter_digest(model):
    import hashlib
    digest=hashlib.sha256()
    for name,value in model.named_parameters():
        digest.update(name.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
