"""Render the article figures from aggregate algorithmic experiment results."""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results/reported/additional_algorithmic_results.json'
FIGURES = ROOT / 'paper/figures/current_results/prefinal'
DATASETS = {'movielens': 'MovieLens', 'lastfm': 'LastFM'}
SUPPORT = (1, 3, 5, 10, 20)
BLUE = '#355e88'
ORANGE = '#b45429'
TEAL = '#08796f'


def decimal(value, digits=2):
    return f'{value:.{digits}f}'.replace('.', ',')


def save(fig, filename):
    fig.savefig(FIGURES / filename, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def effect_series(ax, rows, color, label=None, offset=0):
    rows = sorted(rows, key=lambda row: row['support_size'])
    means = np.array([row['mean_pp'] for row in rows])
    low = np.array([row['ci_low_pp'] for row in rows])
    high = np.array([row['ci_high_pp'] for row in rows])
    ax.errorbar(np.arange(len(rows)) + offset, means, [means - low, high - means],
                color=color, fmt='o-', lw=1, ms=4, capsize=2.5, label=label)


def format_effect_axis(ax):
    ax.axhline(0, color='#626b76', lw=.8, zorder=0)
    ax.set_xticks(range(len(SUPPORT)), SUPPORT)
    ax.set_xlabel('Число известных взаимодействий')
    ax.grid(axis='y', color='#e5e9ef', zorder=0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'.replace('-', '−').replace('.', ',')))


def baseline_gain(rows):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.33), sharey=True, layout='constrained')
    for ax, (dataset, title), color in zip(axes, DATASETS.items(), (BLUE, TEAL)):
        effect_series(ax, [r for r in rows if r['dataset'] == dataset], color)
        format_effect_axis(ax)
        ax.set_title(title, loc='left')
    axes[0].set_ylabel('Прирост NDCG@10, п.п.')
    save(fig, 'baseline_uplift.pdf')


def validation_grid(data):
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.40), layout='constrained')
    modes = ('short_group', 'long_group', 'constant')
    params = ((1, 3, 5, 10, 20), (1, 3, 5, 10, 20), (0, .25, .5, .75, 1))
    for ax, (dataset, title) in zip(axes, DATASETS.items()):
        cells = {(r['mode'], r['parameter']): r['ndcg10_pct'] for r in data[dataset]}
        values = np.array([[cells[mode, p] for p in row] for mode, row in zip(modes, params)])
        image = ax.imshow(values, cmap='Blues', aspect='auto')
        ax.set_title(title, loc='left')
        ax.set_yticks(range(3), ('Убывающий', 'Растущий', 'Постоянный'))
        ax.set_xticks(range(5), ('0', '0,25', '0,50', '0,75', '1'))
        ax.set_xlabel('Постоянный вес')
        top = ax.secondary_xaxis('top')
        top.set_xticks(range(5), ('1', '3', '5', '10', '20'))
        top.set_xlabel('Параметр $q$ для переменного веса', labelpad=3)
        ax.tick_params(length=0)
        top.tick_params(length=0)
        for (i, j), value in np.ndenumerate(values):
            color = 'white' if image.norm(value) >= .61 else '#172839'
            ax.text(j, i, decimal(value), ha='center', va='center', color=color)
        i, j = np.unravel_index(values.argmax(), values.shape)
        ax.add_patch(Rectangle((j - .49, i - .49), .98, .98, fill=False, ec='#dc8a27', lw=2))
    save(fig, 'validation_weight_grid.pdf')


def wilson(count, total):
    p = count / total
    z = 1.959963984540054
    scale = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / scale
    radius = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / scale
    return 100 * np.array([p - (center - radius), (center + radius) - p])


def user_effects(rows, contributions):
    fig = plt.figure(figsize=(6.7, 2.46), layout='constrained')
    grid = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.2])
    share, top10 = (fig.add_subplot(grid[0, index]) for index in range(2))
    for key, color, label, offset in (
        ('helped', TEAL, 'Выигрыш', -.09), ('harmed', ORANGE, 'Ухудшение', .09)
    ):
        estimates = [100 * row[key] / row['users'] for row in rows]
        intervals = np.array([wilson(row[key], row['users']) for row in rows]).T
        share.errorbar(np.arange(len(rows)) + offset, estimates, intervals,
                       color=color, fmt='o', capsize=2.5, ms=4, label=label)
    share.set_xticks(range(len(rows)), [decimal(row['threshold_pp'], 1) for row in rows])
    share.set(title='Частота изменений', ylabel='Доля пользователей, %',
              xlabel='Порог изменения, п.п.', ylim=(0, 39))
    share.grid(axis='y', color='#e5e9ef', zorder=0)
    share.legend(loc='lower left', frameon=False)
    values = np.array([contributions[key] for key in ('helped', 'neutral', 'harmed')])
    image = top10.imshow(values, cmap='RdBu', vmin=-5, vmax=5, aspect='auto')
    top10.set_title('Изменения в первых десяти позициях')
    top10.set_xticks(range(3), ('Появились', 'Выбыли', 'Переместились'))
    top10.set_yticks(range(3), ('Выигрыш', 'Малое\nизменение', 'Ухудшение'))
    top10.tick_params(axis='both', length=0)
    for (i, j), value in np.ndenumerate(values):
        color = 'white' if abs(value) >= 2.8 else '#172839'
        label = ('+' if value > 0 else '') + decimal(value).replace('-', '−')
        top10.text(j, i, label, ha='center', va='center', color=color)
    fig.colorbar(image, ax=top10, fraction=.04, pad=.03, label='Вклад в NDCG@10, п.п.')
    save(fig, 'movie_group_user_effects.pdf')


def rarity_effects(rows):
    variants = (
        ('uniform', 'Без поправки', BLUE, -.14),
        ('all_observed_idf', 'По всем записям', ORANGE, 0),
        ('sqrt_positive_idf', 'Ослабленная', TEAL, .14),
    )
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.50), sharey=True, layout='constrained')
    for ax, (dataset, title) in zip(axes, DATASETS.items()):
        for variant, label, color, offset in variants:
            selected = [r for r in rows if r['dataset'] == dataset and r['variant'] == variant]
            effect_series(ax, selected, color, label, offset)
        format_effect_axis(ax)
        ax.set_title(title, loc='left')
    axes[0].set_ylabel('Разность NDCG@10, п.п.')
    axes[0].legend(frameon=False, loc='lower left', fontsize=8)
    save(fig, 'rarity_weight_sensitivity.pdf')


def main():
    data = json.loads(DATA.read_text(encoding='utf-8'))
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.formatter.use_mathtext': False,
    })
    baseline_gain(data['baseline_gain'])
    validation_grid(data['weight_grid'])
    user_effects(data['user_effects'], data['top10_contributions'])
    rarity_effects(data['rarity_effects'])


if __name__ == '__main__':
    main()
