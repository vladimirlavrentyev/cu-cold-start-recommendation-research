#!/usr/bin/env python3
"""Render saved non-neural experiment results; never fit or select on test."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LABELS = {'popularity': 'Popularity', 'mean_rating': 'Mean rating',
          'shrunk_mean': 'Smoothed mean', 'bias': 'Bias baseline',
          'item_knn': 'Item-kNN', 'group_hard': 'Hard groups',
          'group_soft': 'Soft groups', 'group_support_fit': 'Support-fit groups',
          'group_adaptive': 'Adaptive groups', 'random_groups': 'Random groups',
          'one_group': 'One group'}
METRICS = [p + str(k) for k in (5, 7, 10) for p in ('precision', 'ndcg', 'map')]

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def save(fig, root, name):
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(root / (name + '.' + suffix), dpi=160, bbox_inches='tight')
    plt.close(fig)

def export(root):
    included = []
    for name in ('config.json', 'plan.json', 'protocol.json', 'runtime.json', 'selected_specs.json', 'report_notes.json', 'prepared_data_sources.json'):
        if (root / name).is_file():
            included.append(root / name)
    for name in ('results', 'selection', 'references', 'figures', 'search', 'evaluation'):
        folder = root / name
        if folder.exists():
            included.extend(p for p in folder.rglob('*') if p.is_file() and '.writing' not in p.name)
    # Preserve the exact implementation referenced by protocol, not raw data or neural weights.
    protocol = read(root / 'protocol.json') if (root / 'protocol.json').exists() else {}
    code_files = sorted(set(protocol.get('code_sha256', {})) | {
        'scripts/report_algorithmic_groups.py', 'configs/algorithmic_groups_v1.json',
        'requirements-algorithmic.txt', 'docs/algorithmic_groups_experiment.md',
        'notebooks/algorithmic_groups_colab.ipynb'})
    dest = root / 'algorithmic_results_bundle.zip'
    tmp = dest.with_suffix('.zip.writing')
    manifest = {}
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(included)):
            name = str(p.relative_to(root))
            z.write(p, name)
            manifest[name] = hashlib.sha256(p.read_bytes()).hexdigest()
        for name in code_files:
            p = ROOT / name
            if p.is_file():
                actual = hashlib.sha256(p.read_bytes()).hexdigest()
                expected = protocol.get('code_sha256', {}).get(name)
                if expected and actual != expected:
                    raise ValueError('Code changed since experiment; do not export a mismatched source snapshot: ' + name)
                z.write(p, 'source/' + name)
                manifest['source/' + name] = actual
        z.writestr('bundle_manifest.json', json.dumps(manifest, indent=2))
        z.writestr('README.txt', 'Results from fixed explored user split. Historical neural results are references, not new training. Source snapshots are included. No raw data or old neural weights. Files may contain internal user/item IDs.\n')
    tmp.replace(dest)
    print('Export:', dest, '| %.2f MB' % (dest.stat().st_size / 1024**2), flush=True)

def report(root):
    root = Path(root)
    summary_path = root / 'results/test_summary.csv'
    if not summary_path.exists():
        print('Test summary is not available yet; partial results can still be exported.', flush=True)
        return
    summary = pd.read_csv(summary_path)
    effects = pd.read_csv(root / 'results/paired_effects.csv')
    search = pd.read_csv(root / 'results/validation_search.csv')
    selections = read(root / 'selected_specs.json')
    figdir = root / 'figures'
    figdir.mkdir(parents=True, exist_ok=True)
    paper_path = root / 'references/paper_reference_percent.csv'
    comparisons = []
    paper = pd.read_csv(paper_path) if paper_path.exists() else pd.DataFrame()
    for ds, selection in selections.items():
        base = 'popularity' if ds == 'lastfm' else 'mean_rating'
        primary = summary[(summary.dataset == ds) & (summary.support_size == 20)].copy()
        if primary.empty:
            continue
        # Keep a fixed method order; do not declare a winner by ordering test scores.
        primary['order'] = primary.method.map({m: i for i, m in enumerate(LABELS)})
        primary = primary.sort_values('order')
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(np.arange(len(primary)), 100 * primary.ndcg10_mean,
                xerr=100 * primary.ndcg10_std.fillna(0), color='#7360b7', alpha=.85, capsize=3)
        ax.set_yticks(np.arange(len(primary)))
        ax.set_yticklabels([LABELS.get(m, m) for m in primary.method])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel('NDCG@10, %; error bars = SD across clustering seeds')
        ax.set_title(ds + ': support 20, fixed query candidates')
        ax.grid(axis='x', alpha=.2)
        save(fig, figdir, ds + '_test_methods')

        selected_methods = list(dict.fromkeys([base, selection['best_non_group'], selection['best_group'], 'group_adaptive']))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for method in selected_methods:
            rows = summary[(summary.dataset == ds) & (summary.method == method)].sort_values('support_size')
            if rows.empty:
                continue
            x = rows.support_size.to_numpy()
            y = rows.ndcg10_mean.to_numpy() * 100
            sd = rows.ndcg10_std.fillna(0).to_numpy() * 100
            line, = ax.plot(x, y, label=LABELS.get(method, method))
            ax.fill_between(x, y - sd, y + sd, color=line.get_color(), alpha=.12)
        ax.set_xticks([1, 3, 5, 10, 20])
        ax.set_xlabel('Known support interactions')
        ax.set_ylabel('NDCG@10, %')
        ax.set_title(ds + ': validation-selected configurations; shading = SD')
        ax.legend(fontsize=9)
        ax.grid(alpha=.2)
        save(fig, figdir, ds + '_support')

        paired = effects[(effects.dataset == ds) & (effects.support_size == 20)
                         & (effects.reference == selection['best_non_group'])].copy()
        paired = paired[paired.method.str.startswith('group') | paired.method.isin(['random_groups', 'one_group'])]
        if not paired.empty:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
            y = np.arange(len(paired))
            center = paired.mean_delta_ndcg10.to_numpy() * 100
            lo = paired.ci95_low.to_numpy() * 100
            hi = paired.ci95_high.to_numpy() * 100
            # Draw intervals directly: percentile interval need not contain its point estimate.
            axes[0].hlines(y, lo, hi, color='#7549b7')
            axes[0].scatter(center, y, color='#7549b7', zorder=3)
            axes[0].axvline(0, color='black', lw=1)
            axes[0].set_yticks(y)
            axes[0].set_yticklabels([LABELS.get(m, m) for m in paired.method])
            axes[0].invert_yaxis()
            axes[0].set_xlabel('NDCG@10 difference, pp; conditional user CI95%')
            axes[0].set_title('Against ' + LABELS.get(selection['best_non_group'], selection['best_non_group']))
            axes[1].barh(y - .18, paired.fraction_helped_over_1pp * 100, height=.35, label='Helped >1 pp', color='#129c91')
            axes[1].barh(y + .18, paired.fraction_harmed_over_1pp * 100, height=.35, label='Harmed >1 pp', color='#ef873a')
            axes[1].set_yticks(y)
            axes[1].set_yticklabels([])
            axes[1].invert_yaxis()
            axes[1].set_xlabel('Users, %; individual effects averaged across seeds')
            axes[1].legend(fontsize=9, loc='upper center', bbox_to_anchor=(.5, 1.16), ncol=2)
            axes[1].set_title(ds + ': support 20')
            save(fig, figdir, ds + '_paired_effects')

        structural = search[(search.dataset == ds) & (search.stage == 'profile_groups_distance')].copy()
        if not structural.empty:
            parsed = structural.spec_json.map(json.loads)
            structural['profile'] = parsed.map(lambda s: s['profile'])
            structural['distance'] = parsed.map(lambda s: s['distance'])
            structural['n_groups'] = parsed.map(lambda s: s['n_groups'])
            fig, ax = plt.subplots(figsize=(8, 4.5))
            for (profile, distance), rows in structural.groupby(['profile', 'distance']):
                rows = rows.sort_values('n_groups')
                ax.plot(rows.n_groups, rows.validation_score * 100,
                        label=profile + ' / ' + distance)
            ax.set_xlabel('Number of groups')
            ax.set_ylabel('Validation NDCG@10 averaged across support sizes, %')
            ax.set_title(ds + ': structural sweep, fixed soft assignment')
            ax.legend(fontsize=8, ncol=2)
            ax.grid(alpha=.2)
            save(fig, figdir, ds + '_validation_groups')

        for ref in paper[paper.dataset == ds].to_dict('records') if not paper.empty else []:
            baseline = primary[primary.method == base].iloc[0]
            for metric in METRICS:
                comparisons.append({'dataset': ds, 'current_baseline': base,
                    'paper_model': ref['model'], 'metric': metric,
                    'paper_pct_reference_only': ref[metric],
                    'baseline_pct': float(baseline[metric + '_mean']) * 100,
                    'gap_pp': float(baseline[metric + '_mean']) * 100 - ref[metric],
                    'scope': 'Published aggregate vs current fixed-query simple control; not paired author predictions.'})
    pd.DataFrame(comparisons).to_csv(root / 'results/paper_comparison.csv', index=False)
    # Explicitly preserve percentages separately; source tables remain fractions.
    view = summary[summary.support_size == 20][['dataset', 'method', 'precision5_mean', 'ndcg10_mean', 'map10_mean', 'ndcg10_std']].copy()
    for name in view.columns[2:]:
        view[name] *= 100
    view.to_csv(root / 'results/test_support20_percent.csv', index=False)
    notes = {'scope': 'Staged validation search; same previously explored user split. No globally optimal K or new-method novelty claimed.',
             'comparison': 'Use raw popularity on LastFM and mean rating on MovieLens; also compare against best validation-selected nongroup control.',
             'uncertainty': 'Shading/error bars = SD across cluster initializations. Paired CIs = user bootstrap conditional on fitted models, fixed split and selected settings. Pointwise intervals.',
             'selection': 'Figures use locked validation selections, never a test-selected winner.',
             'references': 'Historical neural results and paper aggregates are not newly trained/evaluated author models.',
             'rmse': 'Only MovieLens rating-score methods have interpretable rating RMSE; LastFM frequency has no probability RMSE.'}
    (root / 'report_notes.json').write_text(json.dumps(notes, indent=2), encoding='utf-8')
    print(view.round(4).to_string(index=False), flush=True)
    print('Figures:', figdir, flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()
    report(args.output_root)
    if args.export:
        export(args.output_root)

if __name__ == '__main__':
    main()
