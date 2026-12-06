#!/usr/bin/env python3
"""Corrected clustering with batched training AND validation; original CLI."""
from pathlib import Path
import runpy
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'third_party/TaNP')]
from TaNP import Trainer
from cold_start_research.packed_tanp import packed_corrected_global_update, packed_testing
import eval as evaluation
def timed_update(self, *args):
    start=time.perf_counter()
    result=packed_corrected_global_update(self,*args)
    self._packed_train_seconds=getattr(self,'_packed_train_seconds',0.)+time.perf_counter()-start
    return result

def timed_testing(trainer,opt,dataset):
    start=time.perf_counter()
    result=packed_testing(trainer,opt,dataset)
    elapsed=time.perf_counter()-start
    print('Timing: training steps {:.2f}s | validation {:.2f}s'.format(
        getattr(trainer,'_packed_train_seconds',0.),elapsed),flush=True)
    trainer._packed_train_seconds=0.
    return result

Trainer.global_update=timed_update
evaluation.testing=timed_testing
runpy.run_path(str(ROOT/'third_party/TaNP/train_TaNP.py'),run_name='__main__')
