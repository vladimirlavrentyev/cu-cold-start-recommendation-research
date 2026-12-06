#!/usr/bin/env python3
"""Internal training entry point: same TaNP CLI, corrected clustering layout only."""
from pathlib import Path
import runpy
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'third_party/TaNP')]
from TaNP import Trainer
from cold_start_research.clustering import corrected_global_update
Trainer.global_update=corrected_global_update
runpy.run_path(str(ROOT/'third_party/TaNP/train_TaNP.py'),run_name='__main__')
