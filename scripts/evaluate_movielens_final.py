#!/usr/bin/env python3
"""Freeze per-user predictions and both metric conventions for selected ML-1M TaNP."""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'third_party/TaNP'))
import numpy as np
import torch
from evaluate_checkpoint import load_episode_dataset, load_state_dict, seed_everything, summarize_metrics
from TaNP import Trainer
from utils.scorer import precision, nDCG, AP

PAPER = dict(precision5=.6012, ndcg5=.7500, map5=.4912,
             precision7=.6029, ndcg7=.7534, map7=.5079,
             precision10=.6266, ndcg10=.7553, map10=.5156)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def binary_metrics(ranking, labels, k, threshold=4):
    relevant = np.asarray(labels) >= threshold
    hits = relevant[ranking[:k]].astype(float)
    total = int(relevant.sum())
    ap = float((np.cumsum(hits) / np.arange(1, k + 1) * hits).sum())
    return float(hits.mean()), ap / min(total, k) if total else 0.0


def evaluate(data_dir, run_dir, output, repeats=10, device='cuda'):
    output.mkdir(parents=True, exist_ok=True)
    configs = list(run_dir.glob('*.config'))
    if len(configs) != 1:
        raise ValueError('Expected exactly one saved model config')
    config_path = configs[0]
    opt = json.loads(config_path.read_text())
    name = opt['id']
    checkpoint = run_dir / f'{name}.best.pt'
    selection = json.loads((run_dir / f'{name}.selection.json').read_text())
    assert selection['selection_metric'] == 'ndcg10'
    audit_path = data_dir / 'episode_audit.json'
    audit = json.loads(audit_path.read_text())
    contract = {'checkpoint_sha256': sha256(checkpoint), 'config_sha256': sha256(config_path),
                'audit_sha256': sha256(audit_path), 'features_sha256': sha256(data_dir / 'content_features.json'),
                'evaluator_sha256': sha256(Path(__file__)), 'scorer_sha256': sha256(ROOT / 'third_party/TaNP/utils/scorer.py'),
                'repeats': repeats, 'evaluation_seeds': [2020 + i for i in range(repeats)],
                'relevance_threshold': 4, 'zero_relevant_policy': 'AP=0, include user in macro average'}
    result_path = output / f'{name}_summary.json'
    prediction_path = output / f'{name}_predictions.jsonl.gz'
    table_path = output / f'{name}_comparison.csv'
    if result_path.is_file():
        existing = json.loads(result_path.read_text())
        if existing['contract'] != contract or not prediction_path.is_file() or not table_path.is_file():
            raise RuntimeError('Frozen evaluation changed or has missing outputs; use a new run directory')
        print('Используется сохранённая оценка:', result_path, flush=True)
        return existing
    opt.update(data_dir=str(data_dir), content_features_path=str(data_dir / 'content_features.json'),
               uf_dim=len(json.loads((data_dir / 'user_list.json').read_text())),
               if_dim=len(json.loads((data_dir / 'item_list.json').read_text())),
               use_cuda=device == 'cuda', device=device)
    seed_everything(2020)
    trainer = Trainer(opt).to(device)
    trainer.load_state_dict(load_state_dict(checkpoint, torch.device(device)))
    trainer.eval()
    dataset = load_episode_dataset(data_dir, 'testing', audit['episode_dir'])
    content = json.loads((data_dir / 'content_features.json').read_text())
    author_rows, conventional_rows, rmses = [], [], []
    with gzip.open(prediction_path, 'wt', encoding='utf-8') as stream, torch.no_grad():
        for repeat, seed in enumerate(contract['evaluation_seeds']):
            seed_everything(seed)
            author, conventional = [], []
            squared_error, observations = 0.0, 0
            for sx, sy, qx, qy in dataset:
                # eval mode uses only support labels; query labels never enter prediction.
                scores = trainer.np(sx.to(device), sy.to(device), qx.to(device), None).flatten().cpu().tolist()
                labels = qy.tolist()
                ranking = np.argsort(-np.asarray(scores)).tolist()
                a, b = [], []
                for k in (5, 7, 10):
                    a.extend((precision(ranking, labels, k), nDCG(ranking, labels, k), AP(ranking, labels, k)))
                    p, ap = binary_metrics(ranking, labels, k)
                    b.extend((p, nDCG(ranking, labels, k), ap))
                author.append(a); conventional.append(b)
                squared_error += sum((p-y)**2 for p, y in zip(scores, labels))
                observations += len(labels)
                record = {'repeat': repeat, 'evaluation_seed': seed,
                          'user_id': content['source_user_ids'][int(qx[0, 1])],
                          'movie_ids': [content['source_item_ids'][int(mid)] for mid in qx[:, 0]],
                          'ratings': labels, 'scores': scores}
                stream.write(json.dumps(record) + '\n')
            author_rows.append(np.mean(author, axis=0))
            conventional_rows.append(np.mean(conventional, axis=0))
            rmses.append((squared_error / observations)**0.5)
            print(f'Итоговая оценка {repeat+1}/{repeats}, пользователей: {len(dataset)}', flush=True)
    author_summary = summarize_metrics(author_rows)
    conventional_summary = summarize_metrics(conventional_rows)
    table = [{'metric': key, 'paper_pct_reference_only': value*100,
              'paper_compatible_pct': author_summary['mean'][key]*100,
              'gap_pp': (author_summary['mean'][key]-value)*100,
              'conventional_pct': conventional_summary['mean'][key]*100} for key, value in PAPER.items()]
    with table_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    result = {'run_name': name, 'selection': selection, 'contract': contract,
              'paper_compatible': author_summary, 'conventional_rating_ge4': conventional_summary,
              'rating_rmse': {'mean': float(np.mean(rmses)), 'std': float(np.std(rmses))},
              'std_meaning': 'Monte Carlo variation of latent inference for one checkpoint; not independent training seeds',
              'episodes': audit, 'table': table,
              'data_manifest': json.loads((data_dir / 'manifest.json').read_text()),
              'limitation': 'Reconstruction. Exact author split, hidden widths and checkpoint rule are unavailable. P/AP in the reference scorer are rating-multiset metrics, not conventional binary relevance metrics.'}
    # Completion marker written last; interrupted evaluation can be safely repeated.
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Итоговые данные:', result_path, '\nПредсказания:', prediction_path, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError('repeats must be positive')
    evaluate(args.data_dir, args.run_dir, args.output_dir, args.repeats, args.device)


if __name__ == '__main__':
    main()
