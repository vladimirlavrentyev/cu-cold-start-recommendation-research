#!/usr/bin/env python3
"""One entry point for frozen FANP project experiments (training separate from plots)."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from cold_start_research.fanp_data import prepare_movie,prepare_lastfm,read,write_once

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--phase',choices=('prepare','train','evaluate'),required=True)
 p.add_argument('--config',type=Path,default=ROOT/'configs/fanp_baseline.json')
 p.add_argument('--output-root',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True)
 p.add_argument('--movie-source',type=Path);p.add_argument('--datasets',nargs='+',choices=('movielens','lastfm'),default=['movielens','lastfm'])
 p.add_argument('--variants',nargs='+',choices=('fanp','fanp_m'),default=['fanp','fanp_m'])
 p.add_argument('--seeds',nargs='+',type=int);p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
 a=p.parse_args();suite=read(a.config);seeds=a.seeds if a.seeds is not None else suite['training']['training_seeds']
 assert seeds and len(set(seeds))==len(seeds)
 if a.phase=='prepare':
  for dataset in a.datasets:
   if dataset=='movielens':
    if a.movie_source is None:raise ValueError('--movie-source required')
    result=prepare_movie(a.movie_source,a.data_root/dataset)
   else:result=prepare_lastfm(ROOT/'third_party/TaNP/data.zip',a.data_root/dataset)
   print(dataset,json.dumps(result['splits'],indent=2),flush=True)
  return
 from cold_start_research.fanp_experiment import train_one,evaluate_one
 import torch
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; choose GPU runtime or --device cpu')
 plan={'suite':suite,'datasets':a.datasets,'variants':a.variants,'training_seeds':seeds}
 write_once(a.output_root/'plan.json',plan)
 for dataset in a.datasets:
  for variant in a.variants:
   for seed in seeds:
    name=f'{variant}_{dataset}_seed{seed}'
    if a.phase=='train':train_one(a.output_root,a.data_root/dataset,suite,dataset,variant,seed,a.device)
    else:evaluate_one(a.output_root,a.data_root/dataset,name,a.device,suite['training']['inference_repeats'])
 print('Готово:',a.phase,flush=True)
if __name__=='__main__':main()
