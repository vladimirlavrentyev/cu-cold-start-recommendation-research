#!/usr/bin/env python3
"""Run refinement, group-kNN fusion and fixed-pool robustness checks."""
import argparse,json,os,sys
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(key,'2')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from cold_start_research.algorithmic_improvements import run_phase
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['search','evaluate','robustness'],required=True)
    for name in ('source-root','data-root','output-root','config'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--datasets',nargs='+',choices=['lastfm','movielens'])
    a=p.parse_args();c=json.loads(a.config.read_text());ds=a.datasets or c['datasets']
    if sorted(c['support_sizes'])!=[1,3,5,10,20]:p.error('Expected fixed supports 1/3/5/10/20')
    print('Phase',a.phase,'| CPU |',ds,flush=True)
    run_phase(a.source_root,a.data_root,a.output_root,c,ds,a.phase)
if __name__=='__main__':main()
