#!/usr/bin/env python3
"""Validation-only checks 1-2 and isolated tiny-train check 3 for saved FANP."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cold_start_research.fanp_data import read, write_once
from cold_start_research.fanp_diagnostics import run_one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/fanp_diagnostics.json')
    parser.add_argument('--datasets', nargs='+', default=['movielens', 'lastfm'], choices=['movielens', 'lastfm'])
    parser.add_argument('--variants', nargs='+', default=['fanp', 'fanp_m'], choices=['fanp', 'fanp_m'])
    parser.add_argument('--training-seed', type=int, default=2020)
    parser.add_argument('--phase', choices=['inspect', 'tiny', 'all'], default='all')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    import torch
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; select GPU or --device cpu')
    source = args.source_root.resolve(); output = args.output_root.resolve()
    if source == output or source in output.parents:
        raise ValueError('Diagnostics must be saved outside the baseline folder')
    config = read(args.config)
    if any(config[key] < 1 for key in ['repeats', 'loss_repeats', 'batch_size', 'tiny_users', 'tiny_steps', 'tiny_every']):
        raise ValueError('Counts and intervals must be positive')
    if config['tiny_lr'] <= 0:
        raise ValueError('Positive tiny_lr required')
    plan = {'source_root': str(source), 'datasets': args.datasets, 'variants': args.variants,
            'training_seed': args.training_seed, 'config': config}
    write_once(output / 'plan.json', plan)
    for dataset in args.datasets:
        for variant in args.variants:
            name = f'{variant}_{dataset}_seed{args.training_seed}'
            run_one(source, args.data_root / dataset, output, name, config, args.device, args.phase)
    print('Diagnostics saved:', output, flush=True)


if __name__ == '__main__':
    main()
