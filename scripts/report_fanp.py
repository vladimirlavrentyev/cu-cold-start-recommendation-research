#!/usr/bin/env python3
"""Report saved FANP metrics and train-only simple controls without training."""
from pathlib import Path
import argparse,csv,json,sys,collections
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from cold_start_research.fanp_data import read,load_episodes
from cold_start_research.fanp_experiment import metric_values

def controls(data,ds):
 c=read(data/'fanp_data.json');training=load_episodes(data,'training',c['episode_dir']);testing=load_episodes(data,'testing',c['episode_dir'])
 counts=collections.Counter();sums=collections.Counter();number=collections.Counter()
 for sx,sy,qx,qy in training:
  for x,y in [(sx,sy),(qx,qy)]:
   for item,label in zip(x[:,0].tolist(),y.tolist()):
    if ds=='movielens' or label>0:counts[item]+=1
    sums[item]+=label;number[item]+=1
 global_mean=sum(sums.values())/sum(number.values())
 result=[]
 for method in ['popularity']+(['mean_rating'] if ds=='movielens' else []):
  rows=[]
  for sx,sy,qx,qy in testing:
   ids=qx[:,0].tolist();values=[counts[i] if method=='popularity' else sums[i]/number[i] if number[i] else global_mean for i in ids]
   # Tie-breaking fixed by item ID, no test labels consulted.
   ranking=sorted(range(len(ids)),key=lambda i:(-values[i],ids[i]))
   # Convert deterministic ordering to strictly ordered pseudo scores for the scorer.
   scores=np.empty(len(ids));scores[ranking]=-np.arange(len(ids))
   row=metric_values(qy.tolist(),scores,.5 if ds=='lastfm' else 4);row.pop('mse');rows.append(row)
  result.append({'dataset':ds,'variant':method,'seed_count':0,**{k:np.mean([r[k] for r in rows]) for k in rows[0]},'ndcg10_training_std':None})
 return result

def report(root,data_root):
 plan=read(root/'plan.json');records=[]
 for ds in plan['datasets']:
  for variant in plan['variants']:
   rows=[]
   for seed in plan['training_seeds']:
    name=f'{variant}_{ds}_seed{seed}';summary=read(root/'results'/name/'summary.json')
    records.append({'dataset':ds,'variant':variant,'seed':seed,'selected_epoch':summary['selection']['epoch'],**summary['mean']})
   # actual cross-training-seed SD; not latent inference variation
 frame=pd.DataFrame(records);frame.to_csv(root/'results/per_training_seed.csv',index=False)
 aggregate=[]
 metrics=[k for k in frame if k not in ('dataset','variant','seed','selected_epoch')]
 for (ds,variant),part in frame.groupby(['dataset','variant']):
  aggregate.append({'dataset':ds,'variant':variant,'seed_count':len(part),**{k:part[k].mean() for k in metrics},
                    'ndcg10_training_std':part.ndcg10.std(ddof=1) if len(part)>1 else None})
 for ds in plan['datasets']:aggregate.extend(controls(data_root/ds,ds))
 table=pd.DataFrame(aggregate);table.to_csv(root/'results/summary.csv',index=False)
 view=table[['dataset','variant','seed_count','precision5','ndcg10','map10','standard_precision10','standard_ap10','rmse','ndcg10_training_std']].copy()
 for k in ('precision5','ndcg10','map10','standard_precision10','standard_ap10','ndcg10_training_std'):view[k]=100*view[k]
 print('Ranking metrics in %; RMSE: rating units (MovieLens), probabilities (LastFM). std = independent training seeds.\n'+view.round(5).to_string(index=False),flush=True)
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 figures=root/'figures';figures.mkdir(exist_ok=True)
 for ds in plan['datasets']:
  fig,axes=plt.subplots(1,2,figsize=(10,3.5))
  for variant in plan['variants']:
   for seed in plan['training_seeds']:
    name=f'{variant}_{ds}_seed{seed}';history=pd.DataFrame(read(root/'artifacts/runs'/name/'history.json'))
    label=f'{variant}, seed {seed}'
    axes[0].plot(history.epoch+1,history.loss,label=label)
    axes[1].plot(history.epoch+1,history.validation_ndcg10*100,label=label)
  axes[0].set(xlabel='Epoch',ylabel='Training objective',title=ds)
  axes[1].set(xlabel='Epoch',ylabel='Validation NDCG@10, %',title='Validation only during training')
  for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
  fig.tight_layout()
  for ext in ('png','pdf'):fig.savefig(figures/(ds+'_learning.'+ext),dpi=170)
  plt.close(fig)
 print('Сводка:',root/'results/summary.csv',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True)
 a=p.parse_args();report(a.output_root,a.data_root)
