"""Paper-based FANP / FANP-M, Eq.(4)-(20), without dependencies on TaNP.

Explicit reconstruction choices: MADE hidden widths/conditioning, bounded log
scales, linear output layer, batch-local clustering targets (detached by default),
and the finite-sample RBF-MMD estimator. All are configuration-visible.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

LOG2PI=math.log(2*math.pi)


def _mlp(input_dim, hidden, output_dim, final_relu=False):
    dims=[input_dim,*hidden,output_dim];layers=[]
    for i,(a,b) in enumerate(zip(dims[:-1],dims[1:])):
        layers.append(nn.Linear(a,b))
        if i<len(dims)-2 or final_relu:layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class IDEmbedding(nn.Module):
    """Two sigmoid layers in Eq.(5); lookup is exactly a one-hot linear layer."""
    def __init__(self,count,hidden,dimension):
        super().__init__();self.first=nn.Embedding(count,hidden)
        self.bias=nn.Parameter(torch.zeros(hidden));self.second=nn.Linear(hidden,dimension)
    def forward(self,ids):return torch.sigmoid(self.second(torch.sigmoid(self.first(ids.long())+self.bias)))


class FeatureEmbedding(nn.Module):
    def __init__(self,config,num_users,num_items,content=None):
        super().__init__();self.mode=config.get('embedding_mode','ids')
        dim=config.get('embedding_dim',32)
        if self.mode=='ids':
            self.user=IDEmbedding(num_users,config.get('id_hidden_dim',32),dim)
            self.item=IDEmbedding(num_items,config.get('id_hidden_dim',32),dim)
            self.output_dim=2*dim
        elif self.mode in ('content','melu_content'):
            if content is None:raise ValueError('Content embeddings require content feature tables')
            if isinstance(content,(str,Path)):content=json.loads(Path(content).read_text())
            sizes=content['vocab_sizes'];self.user_fields=('gender','age','occupation','zipcode')
            self.item_fields=['rate','genre','director','actor']
            if config.get('content_include_year',False):
                if 'year' not in sizes:raise ValueError('Year feature requested but missing')
                self.item_fields.append('year')
            self.tables=nn.ModuleDict({name:nn.Embedding(sizes[name],dim) for name in (*self.user_fields,*self.item_fields)})
            self.register_buffer('user_ids',torch.tensor(content['users'],dtype=torch.long),persistent=False)
            for name in self.item_fields:
                vals=[row[name] if isinstance(row[name],list) else [row[name]] for row in content['items']]
                if any(not row for row in vals):raise ValueError('Empty multi-valued content feature')
                maximum=max(map(len,vals));ids=torch.zeros(len(vals),maximum,dtype=torch.long);mask=torch.zeros_like(ids,dtype=torch.float32)
                for i,row in enumerate(vals):ids[i,:len(row)]=torch.tensor(row);mask[i,:len(row)]=1
                self.register_buffer(name+'_ids',ids,persistent=False);self.register_buffer(name+'_mask',mask,persistent=False)
            self.output_dim=(len(self.user_fields)+len(self.item_fields))*dim
        else:raise ValueError('embedding_mode must be ids or content')
    def forward(self,x):
        if x.ndim!=2 or x.shape[1]!=2:raise ValueError('Expected compact [item_id,user_id] tensor')
        item,user=x[:,0].long(),x[:,1].long()
        if self.mode=='ids':return torch.cat((self.user(user),self.item(item)),dim=-1)
        pieces=[self.tables[name](self.user_ids[user,j]) for j,name in enumerate(self.user_fields)]
        for name in self.item_fields:
            ids=getattr(self,name+'_ids')[item];mask=getattr(self,name+'_mask')[item]
            pieces.append((self.tables[name](ids)*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True))
        return torch.cat(pieces,dim=-1)


class MaskedLinear(nn.Linear):
    def __init__(self,a,b,mask):
        super().__init__(a,b);self.register_buffer('mask',mask.to(torch.float32))
    def forward(self,x):return F.linear(x,self.weight*self.mask,self.bias)


class ConditionalMADE(nn.Module):
    """Shift/log-scale of dimension j depend ONLY on input dimensions <j.

    Conditioning enters unmasked at all hidden layers and at the output. Hidden
    degrees are deterministic: constructing a model never draws random masks.
    """
    def __init__(self,dimension,condition_dim,hidden,max_log_scale=2.):
        super().__init__();self.dimension=dimension;self.max_log_scale=max_log_scale
        hidden=[hidden] if isinstance(hidden,int) else list(hidden)
        if not hidden:raise ValueError('MADE needs at least one hidden layer')
        degrees=[torch.arange(1,dimension+1)]
        for width in hidden:
            degrees.append(torch.arange(width) % max(1,dimension-1)+(1 if dimension>1 else 0))
        degrees.append(torch.arange(1,dimension+1).repeat(2))
        dims=[dimension,*hidden,2*dimension]
        self.layers=nn.ModuleList();self.conditions=nn.ModuleList()
        for i,(a,b) in enumerate(zip(dims[:-1],dims[1:])):
            mask=degrees[i+1][:,None]>degrees[i][None,:] if i==len(dims)-2 else degrees[i+1][:,None]>=degrees[i][None,:]
            self.layers.append(MaskedLinear(a,b,mask));self.conditions.append(nn.Linear(condition_dim,b,bias=False))
    def forward(self,x,condition):
        for i,(layer,conditioning) in enumerate(zip(self.layers,self.conditions)):
            x=layer(x)+conditioning(condition)
            if i<len(self.layers)-1:x=F.relu(x)
        shift,raw=x.chunk(2,dim=-1)
        return shift,torch.tanh(raw)*self.max_log_scale


class AffineAutoregressiveFlow(nn.Module):
    """Eq.(9): parallel forward sampling, sequential inverse density evaluation."""
    def __init__(self,dimension,condition_dim,hidden,max_log_scale=2.):
        super().__init__();self.net=ConditionalMADE(dimension,condition_dim,hidden,max_log_scale);self.dimension=dimension
    def forward(self,x,condition):
        shift,log_scale=self.net(x,condition)
        return shift+x*log_scale.exp(),log_scale.sum(-1)
    def inverse(self,y,condition):
        x=torch.zeros_like(y);logdet=torch.zeros_like(y[...,0])
        for j in range(self.dimension):
            shift,log_scale=self.net(x,condition)
            value=(y[...,j]-shift[...,j])*torch.exp(-log_scale[...,j])
            x=torch.cat((x[...,:j],value.unsqueeze(-1),x[...,j+1:]),dim=-1)
            logdet=logdet-log_scale[...,j]
        return x,logdet


class ConditionalFlow(nn.Module):
    def __init__(self,dimension,condition_dim,layers,hidden,max_log_scale=2.,permute=True):
        super().__init__();self.permute=permute
        self.layers=nn.ModuleList([AffineAutoregressiveFlow(dimension,condition_dim,hidden,max_log_scale) for _ in range(layers)])
    def forward(self,x,condition):
        logdet=torch.zeros_like(x[...,0])
        for i,layer in enumerate(self.layers):
            x,ld=layer(x,condition);logdet=logdet+ld
            if self.permute and i<len(self.layers)-1:x=x.flip(-1)
        return x,logdet
    def inverse(self,y,condition):
        logdet=torch.zeros_like(y[...,0])
        for i in reversed(range(len(self.layers))):
            if self.permute and i<len(self.layers)-1:y=y.flip(-1)
            y,ld=self.layers[i].inverse(y,condition);logdet=logdet+ld
        return y,logdet


def normal_log_prob(z,mean,log_std):
    return -.5*(((z-mean)*torch.exp(-log_std)).square()+2*log_std+LOG2PI).sum(-1)


def rbf_mmd(x,y,bandwidth=1.,squared=False):
    """Biased V-statistic PER TASK; x,y have shape [tasks,samples,latent]."""
    if x.ndim!=3 or y.ndim!=3 or x.shape[0]!=y.shape[0]:raise ValueError('MMD expects per-task samples [B,M,D]')
    if bandwidth<=0:raise ValueError('MMD bandwidth must be positive')
    def kernel(a,b):return torch.exp(-(a[:,:,None,:]-b[:,None,:,:]).square().sum(-1)/(2*bandwidth**2))
    value=(kernel(x,x).mean((1,2))+kernel(y,y).mean((1,2))-2*kernel(x,y).mean((1,2))).clamp_min(0)
    return value if squared else torch.sqrt(value+1e-12)-1e-6


class RelevancePool(nn.Module):
    """Eq.(13)-(16), independently initialized pools summed as in Sec.IV-D1."""
    def __init__(self,task_dim,centroids,pool_count,temperature=1.,detach_target=True):
        super().__init__()
        if temperature<=0 or centroids<1 or not 1<=pool_count<=3:raise ValueError('Invalid relevance pool dimensions; Appendix C describes up to three pools')
        self.temperature=temperature;self.detach_target=detach_target
        self.pools=nn.ParameterList([nn.Parameter(torch.empty(centroids,task_dim)) for _ in range(pool_count)])
        self.register_buffer('pretrained_ready',torch.tensor(pool_count<3),persistent=True)
    def reset_pools(self):
        for index,pool in enumerate(self.pools):
            if index==0:nn.init.xavier_uniform_(pool)
            elif index==1:
                # Appendix C leaves variances unspecified: explicit log-spaced row stds.
                std=torch.logspace(-2,-.3,pool.shape[0],device=pool.device,dtype=pool.dtype)
                with torch.no_grad():pool.copy_(torch.randn_like(pool)*std[:,None])
            else:nn.init.xavier_uniform_(pool)
    def initialize_pretrained_pool(self,vectors,index=2):
        if index!=2 or index>=len(self.pools):raise ValueError('Appendix C pretrained initialization applies to the third pool')
        values=torch.as_tensor(vectors,device=self.pools[index].device,dtype=self.pools[index].dtype)
        if values.shape!=self.pools[index].shape:raise ValueError('Pretrained vectors need exact [centroids,task_dim] shape')
        with torch.no_grad():self.pools[index].copy_(values);self.pretrained_ready.fill_(True)
    def forward(self,task):
        if not bool(self.pretrained_ready):raise RuntimeError('Pool set with >=3 pools requires explicitly pretrained centroid vectors (Appendix C); do not silently replace them with random values')
        groups=[];assignments=[];losses=[]
        for pool in self.pools:
            distance=(task[:,None,:]-pool[None,:,:]).square().sum(-1)
            raw=(1+distance/self.temperature).pow(-(self.temperature+1)/2)
            c=raw/raw.sum(-1,keepdim=True)
            target=c.square()/c.sum(0,keepdim=True).clamp_min(1e-12)
            target=target/target.sum(-1,keepdim=True).clamp_min(1e-12)
            if self.detach_target:target=target.detach()
            loss=F.kl_div(c.clamp_min(1e-30).log(),target,reduction='batchmean')
            groups.append(c@pool);assignments.append(c);losses.append(loss)
        return torch.stack(groups).sum(0),torch.stack(assignments,dim=1),torch.stack(losses).mean()


class ModulatedHyperDecoder(nn.Module):
    """Eq.(17)-(19): full per-task weights from t, modulation from o only."""
    def __init__(self,input_dim,task_dim,hidden,hyper_hidden):
        super().__init__();self.dims=[input_dim,*hidden,1]
        hyper_hidden=list(hyper_hidden)
        hdim=hyper_hidden[-1] if hyper_hidden else task_dim
        self.hyper=_mlp(task_dim,hyper_hidden[:-1],hdim,True) if hyper_hidden else nn.Identity()
        self.weight_heads=nn.ModuleList();self.bias_heads=nn.ModuleList();self.modulation=nn.ModuleList()
        for index,(a,b) in enumerate(zip(self.dims[:-1],self.dims[1:])):
            self.weight_heads.append(nn.Linear(hdim,a*b));self.bias_heads.append(nn.Linear(hdim,b))
            if index<len(self.dims)-2:self.modulation.append(nn.Linear(task_dim,4*b,bias=False))
    def forward(self,x,z,task,group,owners):
        h=torch.cat((x,z[owners]),dim=-1);generated=self.hyper(task)
        for i,(a,b) in enumerate(zip(self.dims[:-1],self.dims[1:])):
            weights=self.weight_heads[i](generated).view(len(task),b,a)
            bias=self.bias_heads[i](generated)
            h=torch.bmm(weights[owners],h.unsqueeze(-1)).squeeze(-1)+bias[owners]
            if i<len(self.dims)-2:
                gamma,beta,eta,delta=self.modulation[i](group).chunk(4,dim=-1)
                gamma,beta,eta,delta=gamma.tanh(),beta.tanh(),eta.tanh(),delta.sigmoid()
                scale=gamma*delta+eta*(1-delta);shift=beta*delta+eta*(1-delta)
                h=F.relu(scale[owners]*h+shift[owners])
        return h.squeeze(-1)


class FANP(nn.Module):
    def __init__(self,config,num_users,num_items,content=None):
        super().__init__();self.config=dict(config)
        self.regularizer=config.get('regularizer','kl')
        if self.regularizer not in ('kl','mmd'):raise ValueError('regularizer must be kl (FANP) or mmd (FANP-M)')
        self.prediction_loss=config.get('prediction_loss','mse')
        if self.prediction_loss not in ('mse','bce_logits'):raise ValueError('prediction_loss must be mse or bce_logits')
        self.latent_dim=int(config.get('latent_dim',32));task_dim=int(config.get('task_dim',32))
        condition_dim=int(config.get('flow_condition_dim',64))
        self.embedding=FeatureEmbedding(config,num_users,num_items,content)
        raw_dim=self.embedding.output_dim+1
        # Eq.(6) raw concatenation is averaged BEFORE the shared Eq.(7) network.
        self.base_hidden=nn.Linear(raw_dim,condition_dim)
        self.mean=nn.Linear(condition_dim,self.latent_dim,bias=False)
        self.log_std=nn.Linear(condition_dim,self.latent_dim,bias=False)
        self.flow=ConditionalFlow(self.latent_dim,condition_dim,config.get('flow_layers',2),
             config.get('flow_hidden',[64,64]),config.get('flow_max_log_scale',2.),config.get('flow_permute',True))
        self.task_network=_mlp(raw_dim,config.get('hidden_dims',[64,32]),task_dim,True)
        self.relevance=RelevancePool(task_dim,config.get('centroids',10),config.get('pool_count',1),
             config.get('temperature',1.),config.get('detach_cluster_target',True))
        self.decoder=ModulatedHyperDecoder(self.embedding.output_dim+self.latent_dim,task_dim,
             config.get('decoder_dims',[64,32]),config.get('hyper_hidden',[64]))
        self.reset_parameters()
        if config.get('pretrained_pool_path'):
            vectors=torch.load(config['pretrained_pool_path'],map_location='cpu',weights_only=True)
            self.relevance.initialize_pretrained_pool(vectors)
    def reset_parameters(self):
        # Appendix E: Xavier for model weights. Pool-specific Appendix C follows it.
        for module in self.modules():
            if isinstance(module,(nn.Linear,nn.Embedding)):
                nn.init.xavier_uniform_(module.weight)
                if isinstance(module,nn.Linear) and module.bias is not None:nn.init.zeros_(module.bias)
        self.relevance.reset_pools()
    def _pack(self,sx,sy,qx):
        if not sx or len(sx)!=len(sy) or len(sx)!=len(qx):raise ValueError('Mismatched or empty episode batch')
        ns=[len(x) for x in sx];nq=[len(x) for x in qx]
        if min(ns+nq)<1 or any(len(x)!=len(y) for x,y in zip(sx,sy)):raise ValueError('Empty/mismatched observations')
        device=next(self.parameters()).device;dtype=next(self.parameters()).dtype
        support=torch.cat(sx).to(device);query=torch.cat(qx).to(device)
        labels=torch.cat(sy).to(device=device,dtype=dtype).view(-1,1)
        embedded=self.embedding(torch.cat((support,query)));se,qe=embedded[:len(support)],embedded[len(support):]
        owners_s=torch.repeat_interleave(torch.arange(len(sx),device=device),torch.tensor(ns,device=device))
        owners_q=torch.repeat_interleave(torch.arange(len(sx),device=device),torch.tensor(nq,device=device))
        sm=F.one_hot(owners_s,len(sx)).T.to(dtype);qm=F.one_hot(owners_q,len(sx)).T.to(dtype)
        return se,qe,labels,sm,qm,torch.tensor(ns,device=device,dtype=dtype)[:,None],torch.tensor(nq,device=device,dtype=dtype)[:,None],owners_q
    def _distribution(self,raw):
        hidden=F.relu(self.base_hidden(raw));mu=self.mean(hidden)
        # Eq.(7) log sigma, NOT log variance. Clamp is a numerical safeguard.
        log_std=self.log_std(hidden).clamp(-10,5)
        return hidden,mu,log_std
    def _latent_samples(self,mu,log_std,count,noise=None):
        if noise is None:noise=torch.randn(len(mu),count,self.latent_dim,device=mu.device,dtype=mu.dtype)
        return mu[:,None,:]+noise*log_std[:,None,:].exp()
    def _flow_log_prob(self,z,hidden,mu,log_std):
        base,inverse_logdet=self.flow.inverse(z,hidden)
        return normal_log_prob(base,mu,log_std)+inverse_logdet
    def loss_batch(self,sx,sy,qx,qy):
        se,qe,labels,sm,qm,sn,qn,owners=self._pack(sx,sy,qx)
        if len(qy)!=len(qx) or any(len(a)!=len(b) for a,b in zip(qx,qy)):raise ValueError('Query label mismatch')
        targets=torch.cat(qy).to(device=se.device,dtype=se.dtype).view(-1,1)
        sr=torch.cat((se,labels),dim=-1);qr=torch.cat((qe,targets),dim=-1)
        hc,mc,lc=self._distribution((sm@sr)/sn)
        ht,mt,lt=self._distribution((sm@sr+qm@qr)/(sn+qn))
        task=(sm@self.task_network(sr))/sn
        group,assignments,clustering=self.relevance(task)
        if self.regularizer=='kl':
            count=int(self.config.get('kl_samples',16));zt=self._latent_samples(mt,lt,count)
            # FANP: Gaussian full-task posterior; only support distribution flows.
            context_log_prob=self._flow_log_prob(zt,hc[:,None,:],mc[:,None,:],lc[:,None,:])
            negative_entropy=-.5*(1+LOG2PI+2*lt).sum(-1)
            regularization=(negative_entropy-context_log_prob.mean(1)).mean()
        else:
            count=int(self.config.get('mmd_samples',16))
            if count<2:raise ValueError('MMD needs at least two samples per task')
            zt,_=self.flow(self._latent_samples(mt,lt,count),ht[:,None,:])
            zc,_=self.flow(self._latent_samples(mc,lc,count),hc[:,None,:])
            regularization=rbf_mmd(zt,zc,self.config.get('mmd_bandwidth') or math.sqrt(self.latent_dim),self.config.get('mmd_squared',False)).mean()
        predictions=self.decoder(qe,zt[:,0,:],task,group,owners)
        if self.prediction_loss=='mse':pointwise=(predictions-targets.flatten()).square()
        else:
            if not ((targets>=0)&(targets<=1)).all():raise ValueError('BCE labels must be in [0,1]')
            pointwise=F.binary_cross_entropy_with_logits(predictions,targets.flatten(),reduction='none')
        prediction=((qm@pointwise[:,None])/qn).mean()
        total=prediction+self.config.get('regularizer_weight',1.)*regularization+self.config.get('cluster_lambda',.1)*clustering
        return total,{'prediction':prediction,'regularization':regularization,'clustering':clustering}
    def predict_batch(self,sx,sy,qx,noise=None):
        se,qe,labels,sm,qm,sn,qn,owners=self._pack(sx,sy,qx)
        raw=torch.cat((se,labels),dim=-1);hidden,mu,log_std=self._distribution((sm@raw)/sn)
        if noise is not None:
            if noise.shape!=mu.shape:raise ValueError('Noise must have shape [tasks,latent_dim]')
            noise=noise.to(device=mu.device,dtype=mu.dtype)
        else:noise=torch.randn_like(mu)
        z0=mu+noise*log_std.exp();z,_=self.flow(z0,hidden)
        task=(sm@self.task_network(raw))/sn;group,_,_=self.relevance(task)
        return self.decoder(qe,z,task,group,owners)
    def assignment_diagnostics(self,sx,sy,qx):
        se,qe,labels,sm,qm,sn,qn,owners=self._pack(sx,sy,qx)
        task=(sm@self.task_network(torch.cat((se,labels),-1)))/sn
        group,c,_=self.relevance(task)
        return {'assignments':c,'task':task,'group':group}
