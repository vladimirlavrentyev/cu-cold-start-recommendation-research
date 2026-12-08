#!/usr/bin/env python3
"""Plot saved FANP diagnostics; never load model weights or train a model."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS = {'baseline': 'Original', 'support_reordered': 'Reorder support pairs',
          'support_labels_shuffled': 'Shuffle support ratings',
          'group_shuffled': 'Swap group vectors', 'group_neutral': 'Identity modulation'}


def save(fig, root, name):
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(root / (name + '.' + ext), dpi=170)
    plt.close(fig)


def report(root):
    plan = json.loads((root / 'plan.json').read_text())
    figures = root / 'figures'; figures.mkdir(exist_ok=True)
    distributions, sensitivities, tiny = [], [], []
    for dataset in plan['datasets']:
        for variant in plan['variants']:
            name = f'{variant}_{dataset}_seed{plan["training_seed"]}'
            run = root / 'runs' / name
            if (run / 'inspection_complete.json').exists():
                folder = run / 'inspection'
                stats = json.loads((folder / 'distribution.json').read_text())
                distributions.append({'name': name, 'dataset': dataset,
                    **{'prediction_quantile_' + str(q): v for q, v in stats['quantiles'].items()},
                    **{k: v for k, v in stats.items() if not isinstance(v, (dict, list)) and k not in ['interpretation', 'dataset']}})
                sensitivity = pd.read_csv(folder / 'sensitivity.csv')
                effects = pd.read_csv(folder / 'paired_effects.csv')
                sensitivity = sensitivity.merge(effects, on='mode'); sensitivity.insert(0, 'name', name)
                sensitivities.append(sensitivity)
                pred = pd.read_csv(folder / 'validation_predictions.csv.gz')
                spread = pd.read_csv(folder / 'prediction_spread.csv')
                history = pd.read_csv(run / 'baseline_history.csv')
                contract = json.loads((run / 'contract.json').read_text())
                cfg = contract['baseline_protocol']['model']
                fig, axes = plt.subplots(2, 2, figsize=(12, 7))
                ax = axes[0, 0]
                if dataset == 'lastfm':
                    for label in (0, 1):
                        values = pred.loc[pred.label == label, 'prediction']
                        if len(values): ax.hist(values, bins=40, alpha=.5, density=True, label=f'True label {label}')
                    ax.axvline(.5, color='black', ls='--', lw=1)
                    ax.set_xlabel('Predicted probability')
                else:
                    ax.hist(pred.prediction, bins=40, alpha=.6, density=True, label='Predictions')
                    ax.hist(pred.label, bins=np.arange(.5, 6), alpha=.35, density=True, label='True ratings')
                    ax.set_xlabel('Predicted / true rating')
                ax.set_title('Validation prediction distribution'); ax.legend(fontsize=8)
                axes[0, 1].hist(spread.prediction_std, bins=35, color='#7c3aed', alpha=.75)
                axes[0, 1].set(xlabel='Within-user candidate prediction SD', ylabel='User / inference repeats', title='Variation between candidates')
                axes[1, 0].plot(history.epoch + 1, history.prediction, label='Prediction')
                axes[1, 0].plot(history.epoch + 1, history.regularization * cfg.get('regularizer_weight', 1), label='Weighted regularization')
                axes[1, 0].plot(history.epoch + 1, history.clustering * cfg.get('cluster_lambda', .1), label='Weighted clustering')
                axes[1, 0].set(xlabel='Original training epoch', ylabel='Loss component', title='Original baseline history'); axes[1, 0].legend(fontsize=8)
                components = pd.read_csv(run / 'loss_components.csv')
                for split in ['training', 'validation']:
                    part = components[components.split == split]
                    means = [(part[k] * part.tasks).sum() / part.tasks.sum() for k in ['prediction', 'weighted_regularization', 'weighted_clustering']]
                    x = np.arange(3) + (-.18 if split == 'training' else .18)
                    axes[1, 1].bar(x, means, width=.35, label=split)
                axes[1, 1].set_xticks(range(3)); axes[1, 1].set_xticklabels(['Prediction', 'Regularization', 'Clustering'])
                axes[1, 1].set_title('Selected checkpoint: MC loss components'); axes[1, 1].legend(fontsize=8)
                fig.suptitle(name)
                save(fig, figures, name + '_checkpoint')
                fig, axes = plt.subplots(1, 2, figsize=(12, 4))
                x = np.arange(len(sensitivity)); labels = [LABELS[m] for m in sensitivity['mode']]
                axes[0].barh(x, sensitivity.ndcg10_delta_pp, color='#7c3aed', alpha=.75)
                axes[0].errorbar(sensitivity.ndcg10_delta_pp, x,
                    xerr=np.vstack((np.maximum(0, sensitivity.ndcg10_delta_pp - sensitivity.conditional_ci95_low_pp),
                                    np.maximum(0, sensitivity.conditional_ci95_high_pp - sensitivity.ndcg10_delta_pp))),
                    fmt='none', color='black', capsize=3)
                axes[0].set_yticks(x); axes[0].set_yticklabels(labels, fontsize=8)
                axes[0].axvline(0, color='black', lw=1)
                axes[0].set(xlabel='NDCG@10 change, pp', title='Conditional user-bootstrap 95% CI')
                axes[1].barh(x, sensitivity.top10_overlap * 100, color='#0d9488', alpha=.75)
                axes[1].set_yticks(x); axes[1].set_yticklabels(labels, fontsize=8)
                axes[1].set(xlabel='Top-10 overlap with original, %', xlim=(0, 101), title='Paired candidates and latent draws')
                fig.suptitle(name + ': frozen-model sensitivity, not retrained effects')
                save(fig, figures, name + '_sensitivity')
            fig, axes = plt.subplots(1, 2, figsize=(11, 3.5)); found = False
            for mode in ('prediction_only', 'full_objective'):
                folder = run / 'tiny' / mode
                if not (folder / 'complete.json').exists(): continue
                found = True
                result = json.loads((folder / 'complete.json').read_text()); h = pd.read_csv(folder / 'history.csv')
                tiny.append({'name': name, 'mode': mode, **{k: v for k, v in result.items() if k != 'note'}})
                axes[0].plot(h.step, h.support_rmse, label=mode)
                axes[1].plot(h.step, h.support_ndcg10 * 100, label=mode)
            if found:
                axes[0].set(xlabel='Tiny-train optimizer steps', ylabel='Support-inference RMSE')
                axes[1].set(xlabel='Tiny-train optimizer steps', ylabel='Support-inference NDCG@10, %')
                for ax in axes: ax.grid(alpha=.2); ax.legend(fontsize=8)
                fig.suptitle(name + ': same tiny TRAIN users; no validation/test selection')
                save(fig, figures, name + '_tiny')
            else: plt.close(fig)
    results = root / 'results'; results.mkdir(exist_ok=True)
    if distributions: pd.DataFrame(distributions).to_csv(results / 'prediction_distributions.csv', index=False)
    if sensitivities: pd.concat(sensitivities).to_csv(results / 'sensitivity.csv', index=False)
    if tiny: pd.DataFrame(tiny).to_csv(results / 'tiny_summary.csv', index=False)
    print('Tables:', results, '\nFigures:', figures, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    report(parser.parse_args().output_root)
