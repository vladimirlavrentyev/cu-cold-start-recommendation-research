#!/usr/bin/env python3
"""Measure serial vs packed training on saved episodes without modifying a run."""
import argparse
from types import MethodType
import gc
import json
import math
from pathlib import Path
import pickle
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'third_party/TaNP')]
import torch
from TaNP import Trainer
from evaluate_checkpoint import load_state_dict, seed_everything
from cold_start_research.packed_tanp import enable_packed_training, packed_corrected_global_update, packed_testing
from cold_start_research.clustering import corrected_global_update
from eval import testing


def benchmark(run_dir,data,device,batch_size,steps,warmup,corrected=False):
    configs=list(run_dir.glob('*.config'))
    if len(configs)!=1: raise ValueError('Expected one .config in run-dir')
    opt=json.loads(configs[0].read_text())
    opt.update(data_dir=str(data),content_features_path=str(data/'content_features.json'),
               uf_dim=len(json.loads((data/'user_list.json').read_text())),
               if_dim=len(json.loads((data/'item_list.json').read_text())),
               use_cuda=device=='cuda')
    audit=json.loads((data/'episode_audit.json').read_text())
    folder=data/'training'/audit['episode_dir']
    count=len(list(folder.glob('supp_x_*.pkl')))
    if count<batch_size: raise ValueError('Too few episodes for requested batch')
    # Several real batches; their IDs are identical for both backends.
    generator=torch.Generator().manual_seed(2020)
    indices=torch.randperm(count,generator=generator)[:min(count//batch_size,3)*batch_size].tolist()
    dataset=[]
    for index in indices:
        parts=[]
        for part in ('supp_x','supp_y','query_x','query_y'):
            with (folder/f'{part}_{index}.pkl').open('rb') as stream: parts.append(pickle.load(stream))
        dataset.append(parts)
    batches=[tuple(zip(*dataset[i:i+batch_size])) for i in range(0,len(dataset),batch_size)]
    state=load_state_dict(run_dir/f"{opt['id']}.best.pt",torch.device('cpu'))
    results=[]
    def sync():
        if device=='cuda': torch.cuda.synchronize()
    for backend in ('serial','packed'):
        seed_everything(2020)
        trainer=Trainer(opt).to(device);trainer.load_state_dict(state);trainer.train()
        if corrected:
            update=packed_corrected_global_update if backend=='packed' else corrected_global_update
            trainer.global_update=MethodType(update,trainer)
        elif backend=='packed': enable_packed_training(trainer)
        for i in range(warmup):
            trainer.global_update(*(list(part) for part in batches[i%len(batches)]))
        sync()
        if device=='cuda': torch.cuda.reset_peak_memory_stats()
        durations=[]
        for i in range(steps):
            batch=batches[i%len(batches)]
            sync();start=time.perf_counter()
            loss,_=trainer.global_update(*(list(part) for part in batch))
            sync();durations.append(time.perf_counter()-start)
            if not math.isfinite(loss): raise RuntimeError(f'Non-finite loss: {backend}')
        row={'backend':backend,'median_step_seconds':statistics.median(durations),
             'mean_step_seconds':statistics.mean(durations),
             'peak_gpu_memory_mb':torch.cuda.max_memory_allocated()/1024**2 if device=='cuda' else None}
        evaluator=packed_testing if backend=='packed' else testing
        evaluator(trainer,opt,dataset)  # inference warm-up
        sync();start=time.perf_counter()
        evaluator(trainer,opt,dataset)
        sync();row['validation_seconds']=time.perf_counter()-start
        print(json.dumps(row,indent=2),flush=True);results.append(row)
        del trainer;gc.collect()
        if device=='cuda': torch.cuda.empty_cache()
    report={'gpu':torch.cuda.get_device_name(0) if device=='cuda' else 'CPU','torch':torch.__version__,
            'batch_size':batch_size,'steps':steps,'warmup':warmup,'corrected_clustering':corrected,
            'episode_indices':indices,'results':results,
            'step_speedup':results[0]['median_step_seconds']/results[1]['median_step_seconds'],
            'validation_speedup':results[0]['validation_seconds']/results[1]['validation_seconds'],
            'scope':'Training step including CPU-to-device transfers; excludes validation, loading, checkpoints. No model files modified.'}
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--steps',type=int,default=20)
    p.add_argument('--warmup',type=int,default=3)
    p.add_argument('--output',type=Path)
    p.add_argument('--corrected',action='store_true',help='Compare corrected serial and packed backends')
    a=p.parse_args()
    if min(a.batch_size,a.steps)<1 or a.warmup<0: p.error('Invalid benchmark counts')
    report=benchmark(a.run_dir,a.data_dir,a.device,a.batch_size,a.steps,a.warmup,a.corrected)
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
