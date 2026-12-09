#!/usr/bin/env python3
"""Run the algorithmic recommendation study without neural-network training."""
from pathlib import Path
import argparse
import json
import os
import sys

# Bound BLAS/OpenMP threads before importing numerical libraries. Parallelism can
# otherwise make the small deterministic clustering jobs slower and less stable.
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cold_start_research.algorithmic_experiment import audit_report, search_all, evaluate_all


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=('audit', 'search', 'evaluate'), required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--config', type=Path, default=ROOT / 'configs/algorithmic_groups_v1.json')
    p.add_argument('--datasets', nargs='+', choices=('lastfm', 'movielens'), default=None)
    args = p.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    datasets = args.datasets if args.datasets else config['datasets']
    if not datasets or len(set(datasets)) != len(datasets) or not set(datasets) <= {'lastfm', 'movielens'}:
        p.error('Datasets must be unique lastfm and/or movielens')
    if sorted(config['support_sizes']) != [1, 3, 5, 10, 20]:
        p.error('This protocol expects support sizes 1,3,5,10,20')
    if config['selection_metric'] != 'mean_validation_ndcg10_across_support_sizes':
        p.error('Unsupported selection metric')
    print('Phase:', args.phase, '| datasets:', ', '.join(datasets), '| CPU algorithms; GPU is unnecessary.', flush=True)
    fn = {'audit': audit_report, 'search': search_all, 'evaluate': evaluate_all}[args.phase]
    fn(args.data_root, args.output_root, config, datasets)


if __name__ == '__main__':
    main()
