"""Independent FANP training/evaluation on immutable project episodes."""
from pathlib import Path
import csv,gzip,hashlib,json,math,os,random,time
import numpy as np
import torch
from .fanp_data import read,sha,write_once,load_episodes,audit
from .fanp import FANP

METRICS=[f'{p}{k}' for k in (5,7,10) for p in ('precision','ndcg','map','standard_precision','standard_ap')]
ROOT=Path(__file__).resolve().parents[2]

def seed_all(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

def atomic_json(path,value):
 path=Path(path);tmp=path.with_name(path.name+'.writing')
 tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)
def atomic_torch(path,value):
 path=Path(path);tmp=path.with_name(path.name+'.writing');torch.save(value,tmp);tmp.replace(path)
def codes():
 names=['src/cold_start_research/fanp.py','src/cold_start_research/fanp_experiment.py',
        'src/cold_start_research/fanp_data.py','src/cold_start_research/fanp_pretrain.py','third_party/TaNP/utils/scorer.py','scripts/run_fanp.py']
 return {n:sha(ROOT/n) for n in names}
def dataset(data):
 contract=read(data/'fanp_data.json')
 audit(data,contract['dataset']) # fingerprints, IDs, heldout separation
 return contract,{s:load_episodes(data,s,contract['episode_dir']) for s in ('training','validation','testing')}
def model_for(cfg,contract,data,device):
 content=read(data/'content_features.json') if cfg['embedding_mode'] in ('content','melu_content') else None
 return FANP(cfg,contract['num_users'],contract['num_items'],content=content).to(device)
def metric_values(labels,scores,threshold):
 import sys
 sys.path.insert(0,str(ROOT/'third_party/TaNP'))
 from utils.scorer import precision,nDCG,AP
 labels=np.asarray(labels);rank=np.argsort(-np.asarray(scores));result={}
 for k in (5,7,10):
  result.update({f'precision{k}':precision(rank,labels,k),f'ndcg{k}':nDCG(rank,labels,k),f'map{k}':AP(rank,labels,k)})
  hits=(labels[rank[:k]]>=threshold).astype(float);total=int((labels>=threshold).sum())
  result[f'standard_precision{k}']=float(hits.mean())
  result[f'standard_ap{k}']=float((np.cumsum(hits)/np.arange(1,k+1)*hits).sum()/min(total,k)) if total else 0.
 # Ranking retains logits to avoid saturation ties; binary RMSE uses probabilities.
 calibration=np.asarray(scores,dtype=np.float64)
 if threshold==.5:calibration=1/(1+np.exp(-np.clip(calibration,-700,700)))
 result['mse']=float(np.mean((calibration-labels)**2))
 return result

def prediction_rows(model,episodes,dataset_name,repeat=0,batch_size=32):
 model.eval();device=next(model.parameters()).device
 gen=torch.Generator(device='cpu').manual_seed(7000+repeat)
 threshold=.5 if dataset_name=='lastfm' else 4
 with torch.no_grad():
  for start in range(0,len(episodes),batch_size):
   sx,sy,qx,qy=zip(*episodes[start:start+batch_size])
   noise=torch.randn(len(sx),model.latent_dim,generator=gen).to(device)
   predictions=model.predict_batch(sx,sy,qx,noise=noise).detach().cpu()
   for i,scores in enumerate(predictions.split([len(q) for q in qx])):
    values=metric_values(qy[i].tolist(),scores.tolist(),threshold)
    yield {'user_id':int(sx[i][0,1]),'repeat':repeat,'query_size':len(qy[i]),**values}, {
     'user_id':int(sx[i][0,1]),'repeat':repeat,'item_ids':qx[i][:,0].tolist(),
     'labels':qy[i].tolist(),'predictions':scores.tolist()}

def validation_score(model,episodes,dataset_name,samples=1,batch=32):
 values=[]
 for rep in range(samples):
  rows=[r for r,_ in prediction_rows(model,episodes,dataset_name,rep,batch)]
  values.append(np.mean([r['ndcg10'] for r in rows]))
 return float(np.mean(values))

def initial_digest(model):
 h=hashlib.sha256()
 for name,t in model.named_parameters():h.update(name.encode());h.update(t.detach().cpu().numpy().tobytes())
 return h.hexdigest()

def restore_rng(cp):
 random.setstate(cp['python_rng']);np.random.set_state(cp['numpy_rng']);torch.set_rng_state(cp['torch_rng'])
 if torch.cuda.is_available() and cp['cuda_rng'] is not None:torch.cuda.set_rng_state_all(cp['cuda_rng'])
def checkpoint(model,optimizer,epoch,history,best,best_model):
 return {'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'history':history,'best':best,'best_model':best_model,
  'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
  'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}

def train_one(root,data,suite,dataset_name,variant,seed,device='cuda'):
 root,data=Path(root),Path(data);contract,parts=dataset(data)
 variant_cfg=suite['variants'][variant]
 cfg={**suite['model'],**suite['datasets'][dataset_name],**{k:v for k,v in variant_cfg.items() if k!='dataset_overrides'},
      **variant_cfg.get('dataset_overrides',{}).get(dataset_name,{})}
 training=suite['training'];name=f'{variant}_{dataset_name}_seed{seed}'
 if training['selection_metric']!='ndcg10':raise ValueError('This fixed protocol selects by validation ndcg10')
 if training['epochs']<1 or training['batch_size']<1:raise ValueError('Positive epochs and batch size required')
 if training.get('checkpoint_every',1)!=1:raise ValueError('This runner saves a resumable checkpoint after every epoch')
 run=root/'artifacts/runs'/name;run.mkdir(parents=True,exist_ok=True)
 protocol={'name':name,'dataset':dataset_name,'variant':variant,'seed':seed,'model':cfg,'training':training,
           'data':contract,'code_sha256':codes(),'scope':suite['protocol']}
 write_once(run/'protocol.json',protocol)
 if (run/'complete.json').exists():
  completed=read(run/'complete.json')
  for key in ('best','final','checkpoint'):assert sha(run/(key+'.pt'))==completed[key+'_sha256']
  for file in ('selection.json','history.json'):assert sha(run/file)==completed['metadata_sha256'][file]
  print('Готовая модель пропущена:',name,flush=True);return run
 seed_all(seed);model=model_for(cfg,contract,data,device);optimizer=torch.optim.Adam(model.parameters(),lr=training['learning_rate'])
 (run/'runtime.json').write_text(json.dumps({'python':os.sys.version,'torch':torch.__version__,
   'cuda':torch.version.cuda,'device':device,'gpu':torch.cuda.get_device_name() if device=='cuda' else None},indent=2))
 history=[];best={'epoch':None,'validation_ndcg10':-float('inf')};best_state=None;start=0
 if (run/'checkpoint.pt').exists():
  cp=torch.load(run/'checkpoint.pt',map_location='cpu',weights_only=False)
  model.load_state_dict(cp['model']);optimizer.load_state_dict(cp['optimizer'])
  for state in optimizer.state.values():
   for k,v in state.items():
    if torch.is_tensor(v):state[k]=v.to(device)
  history=cp['history'];best=cp['best'];best_state=cp['best_model'];start=cp['epoch']+1;restore_rng(cp)
  atomic_torch(run/'best.pt',best_state);atomic_json(run/'selection.json',best);atomic_json(run/'history.json',history)
  print(name,'возобновление с эпохи',start+1,flush=True)
 else:
  if (run/'best.pt').exists() or (run/'history.json').exists():raise RuntimeError('Partial weights without optimizer checkpoint: preserve run and use another output root')
  atomic_json(run/'initialisation.json',{'parameter_sha256':initial_digest(model)})
  if cfg.get('pool_count',1)==3:
   from .fanp_pretrain import pretrain_pool
   warmup=pretrain_pool(model,parts['training'],{**cfg,'pretrain_seed':cfg.get('pretrain_seed',seed)})
   atomic_json(run/'pretraining.json',warmup)
 batch=training['batch_size'];tasks=parts['training'];n=len(tasks)
 limit=(n//batch)*batch if training['drop_last'] else n
 if not limit:raise ValueError('Training set smaller than batch with drop_last=true')
 for epoch in range(start,training['epochs']):
  model.train();order=list(range(n));random.shuffle(order);sums={};tick=time.perf_counter();batches=math.ceil(limit/batch)
  for bi,offset in enumerate(range(0,limit,batch)):
   records=[tasks[i] for i in order[offset:min(offset+batch,limit)]]
   sx,sy,qx,qy=zip(*records)
   optimizer.zero_grad(set_to_none=True);loss,components=model.loss_batch(sx,sy,qx,qy)
   if not torch.isfinite(loss):raise FloatingPointError(f'{name}: non-finite loss at epoch {epoch}, batch {bi}')
   loss.backward()
   norm=torch.nn.utils.clip_grad_norm_(model.parameters(),training['gradient_clip'] or float('inf'),error_if_nonfinite=True)
   optimizer.step()
   for k,v in {'loss':loss,**components}.items():sums[k]=sums.get(k,0.)+float(v.detach())*len(records)
   if (bi+1)%10==0 or bi+1==batches:print(f'{name}: epoch {epoch+1}/{training["epochs"]}, batch {bi+1}/{batches}, loss {float(loss):.5f}',flush=True)
  train_seconds=time.perf_counter()-tick;tick=time.perf_counter()
  score=validation_score(model,parts['validation'],dataset_name,training['validation_samples'],batch)
  if not math.isfinite(score):raise FloatingPointError('Non-finite validation')
  row={'epoch':epoch,**{k:v/limit for k,v in sums.items()},'validation_ndcg10':score,'training_seconds':train_seconds,'validation_seconds':time.perf_counter()-tick}
  history.append(row)
  if score>best['validation_ndcg10']:
   best={'epoch':epoch,'validation_ndcg10':score};best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
   atomic_torch(run/'best.pt',best_state);atomic_json(run/'selection.json',best)
  cp=checkpoint(model,optimizer,epoch,history,best,best_state);atomic_torch(run/'checkpoint.pt',cp)
  atomic_json(run/'history.json',history)
  print(f'{name}: train {train_seconds:.1f}s | val {row["validation_seconds"]:.1f}s | NDCG@10 {score:.6f} | best epoch {best["epoch"]+1}',flush=True)
 atomic_torch(run/'final.pt',model.state_dict())
 completed={key+'_sha256':sha(run/(key+'.pt')) for key in ('best','final','checkpoint')}
 completed['metadata_sha256']={file:sha(run/file) for file in ('selection.json','history.json')}
 atomic_json(run/'complete.json',completed)
 return run

def evaluate_one(root,data,name,device='cuda',repeats=10):
 root,data=Path(root),Path(data);run=root/'artifacts/runs'/name;p=read(run/'protocol.json')
 if not (run/'complete.json').exists():raise RuntimeError('Training not complete: '+name)
 completed=read(run/'complete.json')
 assert sha(run/'best.pt')==completed['best_sha256'],'Selected checkpoint changed after training'
 assert sha(run/'selection.json')==completed['metadata_sha256']['selection.json'],'Selection metadata changed'
 contract,parts=dataset(data);assert contract==p['data']
 out=root/'results'/name;out.mkdir(parents=True,exist_ok=True)
 marker=out/'complete.json';contract={'data':contract,'checkpoint':sha(run/'best.pt'),'code':codes(),'repeats':repeats}
 if marker.exists():
  saved=read(marker);assert saved['contract']==contract
  for f in ('metrics.csv.gz','predictions.jsonl.gz','summary.json'):assert sha(out/f)==saved['outputs'][f]
  print('Сохранённая test-оценка:',name,flush=True);return
 seed_all(p['seed']);model=model_for(p['model'],p['data'],data,device)
 model.load_state_dict(torch.load(run/'best.pt',map_location=device,weights_only=True))
 rows=[]
 # Local writes keep Drive latency out of per-user evaluation. Upload marker last.
 import tempfile
 with tempfile.TemporaryDirectory() as tmp:
  tmp=Path(tmp)
  with gzip.open(tmp/'metrics.csv.gz','wt',newline='') as f,gzip.open(tmp/'predictions.jsonl.gz','wt') as g:
   writer=csv.DictWriter(f,fieldnames=['user_id','repeat','query_size',*METRICS,'mse']);writer.writeheader()
   for rep in range(repeats):
    current=[]
    for r,pred in prediction_rows(model,parts['testing'],p['dataset'],rep,p['training']['batch_size']):
     writer.writerow(r);g.write(json.dumps(pred)+'\n');current.append(r)
    rows.append({k:float(np.mean([r[k] for r in current])) for k in METRICS})
    mse=sum(r['mse']*r['query_size'] for r in current)/sum(r['query_size'] for r in current)
    rows[-1]['rmse']=math.sqrt(mse)
    print(f'{name}: test {rep+1}/{repeats}, users {len(current)}',flush=True)
  import shutil
  for f in ('metrics.csv.gz','predictions.jsonl.gz'):
   upload=out/(f+'.uploading');shutil.copyfile(tmp/f,upload);assert sha(tmp/f)==sha(upload);upload.replace(out/f)
 summary={'name':name,'dataset':p['dataset'],'variant':p['variant'],'training_seed':p['seed'],
          'selection':read(run/'selection.json'),'mean':{k:float(np.mean([r[k] for r in rows])) for k in rows[0]},
          'inference_std':{k:float(np.std([r[k] for r in rows])) for k in rows[0]},
          'std_meaning':'Latent inference variation of ONE trained checkpoint, not independent trainings.'}
 atomic_json(out/'summary.json',summary)
 atomic_json(marker,{'contract':contract,'outputs':{f:sha(out/f) for f in ('metrics.csv.gz','predictions.jsonl.gz','summary.json')}})
