#!/usr/bin/env python3
import os,sys,json,argparse
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(k,'2')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from cold_start_research.algorithmic_final_checks import run_phase
def main():
    p=argparse.ArgumentParser(description='Final fixed-plan group/kNN ablations')
    p.add_argument('--phase',required=True,choices=['existing','search','evaluate','robustness'])
    for name in ['source-root','data-root','output-root','config']:p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--datasets',nargs='+',choices=['lastfm','movielens'])
    a=p.parse_args();c=json.loads(a.config.read_text());ds=a.datasets or c['datasets']
    if sorted(c['support_sizes'])!=[1,3,5,10,20]:p.error('Fixed supports required')
    print('Phase:',a.phase,'| CPU |',ds,flush=True)
    run_phase(a.source_root,a.data_root,a.output_root,c,ds,a.phase)
if __name__=='__main__':main()
