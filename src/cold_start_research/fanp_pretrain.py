"""Optional train-only pool-set initialization, FANP Appendix C.

The paper does not specify the pretraining objective/optimizer/epochs, nor how
concatenated content fields are made compatible with centroid dimension. We use
an explicit dot-product two-tower warmup (MSE or BCE according to feedback) and
mean the per-field embeddings for content towers. These are reconstruction
choices, not hidden author hyperparameters. No validation/test data is accepted.
"""
from __future__ import annotations
from collections import Counter
import torch
from torch.nn import functional as F


def tower_vectors(model,x):
    """Extract separate user/item towers, dimension embedding_dim each."""
    dim=int(model.config.get('embedding_dim',32))
    if int(model.config.get('task_dim',32))!=dim:
        raise ValueError('Pretrained pool requires task_dim == embedding_dim; paper does not specify a projection')
    embedding=model.embedding
    joint=embedding(x)
    if embedding.mode=='ids':return joint[:,:dim],joint[:,dim:]
    user_fields=len(embedding.user_fields);item_fields=len(embedding.item_fields)
    user=joint[:,:user_fields*dim].reshape(len(x),user_fields,dim).mean(dim=1)
    item=joint[:,user_fields*dim:].reshape(len(x),item_fields,dim).mean(dim=1)
    return user,item


def pretrain_pool(model,train_episodes,config):
    """Warm up the two towers, then initialize the third relevance pool.

    train_episodes is the TRAIN task list [(support_x,support_y,query_x,query_y)].
    Counts include both parts of train tasks. The same full embedding module is
    subsequently optimized by FANP, while the copied centroids become separate
    trainable parameters. Call only for a fresh training run, before full optimizer.
    """
    if len(model.relevance.pools)!=3:
        raise ValueError('Appendix C pretrained initialization requires pool_count=3')
    k=model.relevance.pools[2].shape[0]
    if k%2:raise ValueError('Pool-set pretraining requires an even number of centroids (K/2 users + K/2 items)')
    epochs=int(config.get('pretrain_epochs',5));batch_size=int(config.get('pretrain_batch_size',256))
    lr=float(config.get('pretrain_lr',1e-3))
    seed=int(config.get('pretrain_seed',config.get('seed',2020)))
    if epochs<1 or batch_size<1 or lr<=0:raise ValueError('Invalid two-tower pretraining settings')
    if not train_episodes:raise ValueError('No training tasks for pretraining')
    xs=[];ys=[]
    for episode in train_episodes:
        if len(episode)!=4:raise ValueError('Expected train episode with four support/query tensors')
        sx,sy,qx,qy=episode
        if len(sx)!=len(sy) or len(qx)!=len(qy):raise ValueError('Train episode label mismatch')
        xs.extend((sx.detach().cpu(),qx.detach().cpu()))
        ys.extend((sy.detach().cpu().flatten(),qy.detach().cpu().flatten()))
    x=torch.cat(xs).long();y=torch.cat(ys)
    if x.ndim!=2 or x.shape[1]!=2 or len(x)!=len(y) or len(x)==0:
        raise ValueError('Expected nonempty compact [item_id,user_id] training pairs')
    if not torch.isfinite(y).all():raise ValueError('Nonfinite train labels')
    mode=model.prediction_loss
    if mode=='mse':
        if not ((y>=1)&(y<=5)).all():raise ValueError('MovieLens warmup expects ratings in [1,5]')
    elif mode=='bce_logits':
        if not ((y==0)|(y==1)).all():raise ValueError('Implicit warmup expects binary training labels')
    else:raise ValueError('Unsupported prediction loss')
    user_counts=Counter(x[:,1].tolist());item_counts=Counter(x[:,0].tolist())
    if min(len(user_counts),len(item_counts))<k//2:
        raise ValueError('Too few distinct TRAIN users/items for the requested K/2 pretrained centroids')
    # Stable tie handling makes the procedure reproducible across Python versions.
    user_ids=sorted(user_counts,key=lambda u:(-user_counts[u],u))[:k//2]
    item_ids=sorted(item_counts,key=lambda v:(-item_counts[v],v))[:k//2]
    device=next(model.parameters()).device;dtype=next(model.parameters()).dtype
    generator=torch.Generator(device='cpu').manual_seed(seed)
    optimizer=torch.optim.Adam(model.embedding.parameters(),lr=lr)
    was_training=model.training;model.train();epoch_losses=[]
    for epoch in range(epochs):
        order=torch.randperm(len(x),generator=generator)
        total=0.
        for start in range(0,len(x),batch_size):
            indices=order[start:start+batch_size]
            pairs=x[indices].to(device);labels=y[indices].to(device=device,dtype=dtype)
            user,item=tower_vectors(model,pairs);scores=(user*item).sum(dim=-1)
            loss=F.mse_loss(scores,labels) if mode=='mse' else F.binary_cross_entropy_with_logits(scores,labels)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite two-tower warmup loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
            total+=float(loss.detach())*len(indices)
        mean=total/len(x);epoch_losses.append(mean)
        print(f'Pool pretraining {epoch+1}/{epochs}: examples={len(x)} loss={mean:.6f}',flush=True)
    # Build valid TRAIN pairs to query individual towers without inventing IDs.
    first_item={};first_user={}
    for item,uid in x.tolist():
        first_item.setdefault(uid,item);first_user.setdefault(item,uid)
    user_pairs=torch.tensor([[first_item[u],u] for u in user_ids],device=device,dtype=torch.long)
    item_pairs=torch.tensor([[v,first_user[v]] for v in item_ids],device=device,dtype=torch.long)
    with torch.no_grad():
        selected_users=tower_vectors(model,user_pairs)[0]
        selected_items=tower_vectors(model,item_pairs)[1]
        centroids=torch.cat((selected_users,selected_items),dim=0)
        model.relevance.initialize_pretrained_pool(centroids,index=2)
    model.train(was_training)
    return {'method':'train-only dot-product two-tower; content fields mean-pooled',
            'objective':mode,'epochs':epochs,'batch_size':batch_size,'lr':lr,'seed':seed,
            'examples':len(x),'distinct_train_users':len(user_counts),'distinct_train_items':len(item_counts),
            'selected_user_ids':user_ids,'selected_item_ids':item_ids,
            'selected_user_frequencies':[user_counts[u] for u in user_ids],
            'selected_item_frequencies':[item_counts[v] for v in item_ids],
            'epoch_losses':epoch_losses,
            'reconstruction_note':'Appendix C pretraining settings and content-to-centroid projection are not specified; these choices are explicit.'}
