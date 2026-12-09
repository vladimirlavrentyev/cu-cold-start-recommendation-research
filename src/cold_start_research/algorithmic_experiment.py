"""Frozen-data protocol for non-neural group recommendation experiments.

Selection uses validation only. Every support size uses nested subsets of the
same saved support; query candidates and labels are never moved into support.
"""
from pathlib import Path
import copy
import gzip
import hashlib
import json
import math
import os
import platform
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CODE_FILES = [
    'src/cold_start_research/algorithmic_groups.py',
    'src/cold_start_research/algorithmic_experiment.py',
    'scripts/run_algorithmic_groups.py',
    'src/cold_start_research/fanp_data.py',
]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.writing')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def write_once(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError('Frozen protocol differs; use a new output folder: ' + str(path))
    else:
        atomic_json(path, value)


def atomic_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.writing')
    frame.to_csv(tmp, index=False, compression='gzip' if path.suffix == '.gz' else None)
    tmp.replace(path)


def nested_support(sx, sy, size, support_seed=2020):
    sx, sy = np.asarray(sx), np.asarray(sy)
    if not 1 <= size <= len(sy):
        raise ValueError('Invalid support size')
    uid = int(sx[0, 1])
    # Per-user RNG is independent of model/config iteration order.
    order = np.random.default_rng(np.random.SeedSequence([support_seed, uid])).permutation(len(sy))
    chosen = order[:size]
    return sx[chosen, 0].astype(np.int64), sy[chosen].astype(np.float64)


def metric_values(labels, scores, item_ids, dataset):
    """Original TaNP multiset P/AP + graded NDCG, with deterministic ID ties."""
    labels = np.asarray(labels, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if labels.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError('Invalid prediction shape or non-finite scores')
    ranking = np.lexsort((np.asarray(item_ids, dtype=np.int64), -scores))
    ideal = np.sort(labels)[::-1]
    result = {}
    for k in (5, 7, 10):
        limit = min(k, len(labels))
        expected = list(ideal[:limit])
        hits = 0
        ap = 0.
        for pos, idx in enumerate(ranking[:limit]):
            if labels[idx] in expected:
                hits += 1
                ap += hits / (pos + 1.)
                expected.remove(labels[idx])
        denom = np.log2(np.arange(2, limit + 2))
        idcg = float(((2. ** ideal[:limit] - 1.) / denom).sum())
        dcg = float(((2. ** labels[ranking[:limit]] - 1.) / denom).sum())
        result['precision' + str(k)] = hits / float(limit)
        result['map' + str(k)] = ap / float(limit)
        result['ndcg' + str(k)] = dcg / idcg if idcg > 0 else 0.
        relevant = labels >= (4. if dataset == 'movielens' else .5)
        observed = relevant[ranking[:limit]].astype(float)
        total = min(int(relevant.sum()), limit)
        result['standard_precision' + str(k)] = float(observed.mean())
        result['standard_ap' + str(k)] = float((np.cumsum(observed) / np.arange(1, limit + 1) * observed).sum() / total) if total else 0.
    if dataset == 'movielens':
        result['mse'] = float(np.square(scores - labels).mean())
    return result


def evaluate_model(model, episodes, dataset, support_sizes, support_seed=2020,
                   full_metrics=True, predictions=None):
    rows = []
    for sx, sy, qx, qy in episodes:
        uid = int(sx[0, 1])
        candidates = np.asarray(qx)[:, 0].astype(np.int64)
        for size in support_sizes:
            items, labels = nested_support(sx, sy, int(size), support_seed)
            scores, diagnostics = model.predict(items, labels, candidates)
            scores = np.asarray(scores, dtype=float)
            if scores.shape != candidates.shape or not np.isfinite(scores).all():
                raise ValueError('Invalid predictions for user ' + str(uid))
            if full_metrics:
                metrics = metric_values(qy, scores, candidates, dataset)
                if getattr(model, 'method', None) == 'popularity':
                    metrics.pop('mse', None)  # Counts are ranking scores, not ratings.
            else:
                rank = np.lexsort((candidates, -scores))[:10]
                ideal = np.sort(np.asarray(qy, dtype=float))[::-1][:10]
                discount = np.log2(np.arange(2, len(rank) + 2))
                idcg = float(((2. ** ideal - 1.) / discount).sum())
                dcg = float(((2. ** np.asarray(qy)[rank] - 1.) / discount).sum())
                metrics = {'ndcg10': dcg / idcg if idcg > 0 else 0.}
            clean = {}
            for key, value in diagnostics.items():
                if isinstance(value, (int, float, np.number)) and np.isfinite(value):
                    clean['diagnostic_' + key] = float(value)
            rows.append({'user_id': uid, 'support_size': int(size), 'query_size': len(candidates), **metrics, **clean})
            if predictions is not None and int(size) == 20:
                predictions.append({'user_id': uid, 'item_ids': candidates.tolist(),
                                    'labels': np.asarray(qy).tolist(), 'scores': scores.tolist()})
    return pd.DataFrame(rows)


def bootstrap_ci(values, repeats=2000, seed=2020):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Finite non-empty paired effects required')
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, repeats, 100):
        count = min(100, repeats - start)
        indices = rng.integers(0, len(values), size=(count, len(values)))
        means.extend(values[indices].mean(axis=1))
    return [float(v) for v in np.quantile(means, [.025, .975])]


def load_data(data, dataset):
    from .fanp_data import audit, load_episodes
    data = Path(data)
    contract = audit(data, dataset, record_contract=False)
    frozen = read(data / 'fanp_data.json')
    if contract != frozen:
        raise ValueError('Prepared data contract changed')
    parts = {}
    for split in ('training', 'validation', 'testing'):
        raw = load_episodes(data, split, contract['episode_dir'])
        parts[split] = [tuple(t.detach().cpu().numpy() if hasattr(t, 'detach') else np.asarray(t)
                              for t in episode) for episode in raw]
    content = read(data / 'content_features.json') if dataset == 'movielens' else None
    return contract, parts, content


def prepare_protocol(data_root, output_root, config, datasets):
    import scipy
    import sklearn
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    code = {name: sha(ROOT / name) for name in CODE_FILES}
    contracts = {}
    for ds in datasets:
        contracts[ds] = load_data(Path(data_root) / ds, ds)[0]
    lock = {'config': config, 'datasets': list(datasets), 'data': contracts, 'code_sha256': code, 'numeric_versions': {'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__},
            'metric_note': 'TaNP multiset P/AP are nonstandard. LastFM frequency scores have no probability RMSE.',
            'selection_note': 'Validation only; historical test previously explored; no exact author-code replication claim.'}
    write_once(output / 'protocol.json', lock)
    write_once(output / 'plan.json', config)
    runtime = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
               'scipy': scipy.__version__, 'sklearn': sklearn.__version__, 'cpu_only': True}
    atomic_json(output / 'runtime.json', runtime)
    return lock


def audit_report(data_root, output_root, config, datasets):
    output = Path(output_root)
    lock = prepare_protocol(data_root, output, config, datasets)
    records = []
    for ds in datasets:
        _, parts, _ = load_data(Path(data_root) / ds, ds)
        for split, episodes in parts.items():
            supp_labels = np.concatenate([x[1] for x in episodes])
            query_labels = np.concatenate([x[3] for x in episodes])
            records.append({'dataset': ds, 'split': split, 'users': len(episodes),
                            'support_min': min(len(x[1]) for x in episodes),
                            'support_max': max(len(x[1]) for x in episodes),
                            'query_min': min(len(x[3]) for x in episodes),
                            'query_max': max(len(x[3]) for x in episodes),
                            'support_positive': int((supp_labels >= (4. if ds == 'movielens' else .5)).sum()),
                            'support_zero': int((supp_labels == 0).sum()),
                            'query_positive': int((query_labels >= (4. if ds == 'movielens' else .5)).sum()),
                            'query_zero': int((query_labels == 0).sum())})
    atomic_csv(pd.DataFrame(records), output / 'results/data_audit.csv')
    # Historical aggregates are explicitly separate from the newly evaluated methods.
    source = ROOT / 'results/reported'
    for name in ('paper_reference_percent.csv', 'fanp_and_controls.csv',
                 'lastfm_protocol_variants.csv', 'accepted_tanp_movielens.csv'):
        if (source / name).is_file():
            target = output / 'references' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((source / name).read_bytes())
    atomic_json(output / 'references/provenance.json', {
        'meaning': 'Historical user-reported aggregates and paper references copied from repository. Not new neural training.',
        'files': {p.name: sha(p) for p in (output / 'references').glob('*.csv')},
        'data_sha256': {ds: lock['data'][ds]['splits'] for ds in datasets}})
    print(pd.DataFrame(records).to_string(index=False), flush=True)
    return records


def group_family(spec):
    if spec.get('random_groups'):
        return 'random_groups'
    if spec.get('adaptive'):
        return 'group_adaptive'
    if spec['assignment'] == 'hard':
        return 'group_hard'
    if spec['assignment'] == 'support_fit':
        return 'group_support_fit'
    return 'group_soft'


def search_one(data, output, config, ds):
    from .algorithmic_groups import TrainingContext
    output = Path(output)
    contract, parts, content = load_data(data, ds)
    ctx = TrainingContext(ds, parts['training'], contract['num_items'], content=content,
                          seed=config['search_seed'], svd_dim=config['svd_dim'])
    support_sizes = config['support_sizes']
    cache = output / 'search' / ds
    cache.mkdir(parents=True, exist_ok=True)
    records = {}
    tested_specs = {}

    def trial(spec, stage):
        spec = copy.deepcopy(spec)
        key = digest(spec)[:20]
        tested_specs[key] = spec
        if key in records:
            return records[key]
        result_path = cache / (key + '.json')
        if result_path.exists():
            row = read(result_path)
            if row['spec'] != spec:
                raise ValueError('Search cache collision')
            print(ds, stage, key, 'cached', flush=True)
        else:
            print(ds, stage, key, canonical(spec), flush=True)
            start = time.perf_counter()
            model = ctx.fit(spec, seed=config['search_seed'])
            per_user = evaluate_model(model, parts['validation'], ds, support_sizes,
                                      config['support_seed'], full_metrics=False)
            means = per_user.groupby('support_size').ndcg10.mean()
            row = {'id': key, 'stage': stage, 'spec': spec, 'validation_score': float(means.mean()),
                   'validation_ndcg10_support20': float(means.loc[20]),
                   'validation_by_support': {str(k): float(v) for k, v in means.items()},
                   'seconds': time.perf_counter() - start,
                   'family': group_family(spec) if spec['method'] == 'group' else spec['method']}
            atomic_json(result_path, row)
            print('  validation mean NDCG@10 %.6f | support20 %.6f | %.1fs' %
                  (row['validation_score'], row['validation_ndcg10_support20'], row['seconds']), flush=True)
        records[key] = row
        return row

    def best(rows):
        # Stable tie rule is independent of test and grid iteration order.
        return sorted(rows, key=lambda r: (-r['validation_score'], canonical(r['spec'])))[0]

    trial({'method': 'popularity'}, 'controls')
    if ds == 'movielens':
        trial({'method': 'mean_rating'}, 'controls')
        for value in config['base_smoothing']:
            trial({'method': 'shrunk_mean', 'base_smoothing': value}, 'controls')
        trial({'method': 'bias', 'base_smoothing': 10.}, 'controls')
    for value in config['knn_neighbors']:
        trial({'method': 'item_knn', 'neighbors': value, 'base_smoothing': 10.}, 'controls')

    profiles = ['svd', 'svd_residual'] if ds == 'lastfm' else ['genre', 'genre_residual', 'svd_residual']
    structure_rows = []
    for profile in profiles:
        for groups in config['n_groups']:
            if groups > len(parts['training']):
                raise ValueError('n_groups exceeds train users; change config and output root')
            for distance in config['distances']:
                spec = {'method': 'group', 'profile': profile, 'n_groups': int(groups),
                        'distance': distance, 'assignment': 'soft', 'temperature': 1.,
                        'smoothing': 10., 'alpha': 1., 'adaptive': False,
                        'base_smoothing': 10., 'random_groups': False}
                structure_rows.append(trial(spec, 'profile_groups_distance'))
    structural = best(structure_rows)['spec']
    for assignment in ('hard', 'soft', 'top2', 'support_fit'):
        for temperature in ([1.] if assignment == 'hard' else config['temperatures']):
            trial({**structural, 'assignment': assignment, 'temperature': float(temperature)}, 'assignment')
    # Coordinate refinement per family preserves hard/soft/support-fit alternatives.
    for family in ('group_hard', 'group_soft', 'group_support_fit'):
        chosen = best([r for r in records.values() if r['family'] == family])['spec']
        for smooth in config['group_smoothing']:
            for alpha in config['alphas']:
                trial({**chosen, 'smoothing': float(smooth), 'alpha': float(alpha)}, 'smoothing_alpha')
    soft = best([r for r in records.values() if r['family'] == 'group_soft'])['spec']
    for smooth in config['group_smoothing']:
        trial({**soft, 'smoothing': float(smooth), 'adaptive': True}, 'adaptive')

    selected = {}
    for family in ('popularity', 'mean_rating', 'shrunk_mean', 'bias', 'item_knn',
                   'group_hard', 'group_soft', 'group_support_fit', 'group_adaptive'):
        eligible = [r for r in records.values() if r['family'] == family]
        if eligible:
            selected[family] = best(eligible)['spec']
    # Same geometry, smoothing and alpha as selected soft method; no separate random-control tuning.
    selected['random_groups'] = {**selected['group_soft'], 'random_groups': True}
    selected['one_group'] = {**selected['group_soft'], 'n_groups': 1, 'random_groups': False,
                             'assignment': 'hard', 'adaptive': False}
    non_group = [r for r in records.values() if r['spec']['method'] != 'group']
    grouped = [r for r in records.values() if r['spec']['method'] == 'group']
    chosen = {'dataset': ds, 'selection_metric': config['selection_metric'],
              'primary_support': 20, 'support_sizes_used_for_selection': support_sizes,
              'best_non_group': best(non_group)['family'],
              'best_group': best(grouped)['family'],
              'selected_specs': selected,
              'tested_specs': tested_specs,
              'search_seed': config['search_seed'],
              'n_tested_configurations': len(records),
              'scope': 'Staged coordinate search on validation; not an exhaustive optimum or independent test.'}
    write_once(output / 'selection' / (ds + '.json'), chosen)
    frame = pd.DataFrame([{k: v for k, v in r.items() if k not in ('spec', 'validation_by_support')}
                          | {'spec_json': canonical(r['spec']), 'validation_by_support_json': canonical(r['validation_by_support'])}
                          for r in records.values()])
    atomic_csv(frame, output / 'results' / (ds + '_validation_search.csv'))
    atomic_json(output / 'search' / ds / 'tested_grid.json', tested_specs)
    print(ds, 'selected:', chosen['best_group'], 'vs', chosen['best_non_group'], flush=True)
    return chosen


def search_all(data_root, output_root, config, datasets):
    prepare_protocol(data_root, output_root, config, datasets)
    selections = {ds: search_one(Path(data_root) / ds, output_root, config, ds) for ds in datasets}
    write_once(Path(output_root) / 'selected_specs.json', selections)
    frames = []
    for ds in datasets:
        frame = pd.read_csv(Path(output_root) / 'results' / (ds + '_validation_search.csv'))
        frame.insert(0, 'dataset', ds)
        frames.append(frame)
    atomic_csv(pd.concat(frames, ignore_index=True), Path(output_root) / 'results/validation_search.csv')
    return selections


def paired_effects(rows, selections, config):
    results = []
    for ds, part in rows.groupby('dataset'):
        selection = selections[ds]
        raw_base = 'popularity' if ds == 'lastfm' else 'mean_rating'
        for reference in sorted(set([raw_base, selection['best_non_group']])):
            for size, support in part.groupby('support_size'):
                pivot = support.pivot_table(index=['seed', 'user_id'], columns='method', values='ndcg10')
                if reference not in pivot:
                    raise ValueError('Missing reference method ' + reference)
                for method in pivot.columns:
                    if method == reference:
                        continue
                    delta = (pivot[method] - pivot[reference])
                    if delta.isna().any():
                        raise ValueError('Unpaired test rows')
                    users = delta.groupby('user_id').mean()
                    seed_means = delta.groupby('seed').mean()
                    interval = bootstrap_ci(users.values, config['bootstrap_repeats'])
                    threshold = config['practical_delta']
                    all_seeds = delta.unstack('seed')
                    results.append({'dataset': ds, 'support_size': int(size), 'method': method,
                                    'reference': reference, 'users': len(users), 'seeds': len(seed_means),
                                    'mean_delta_ndcg10': float(users.mean()),
                                    'ci95_low': interval[0], 'ci95_high': interval[1],
                                    'seed_std_delta': float(seed_means.std(ddof=1)) if len(seed_means) > 1 else 0.,
                                    'fraction_helped_over_1pp': float((users > threshold).mean()),
                                    'fraction_harmed_over_1pp': float((users < -threshold).mean()),
                                    'fraction_harmed_over_1pp_all_seeds': float((all_seeds < -threshold).all(axis=1).mean()),
                                    'ci_scope': 'Conditional paired user bootstrap after averaging clustering seeds; fixed explored split.'})
    return pd.DataFrame(results)


def evaluate_all(data_root, output_root, config, datasets):
    from .algorithmic_groups import TrainingContext
    output = Path(output_root)
    prepare_protocol(data_root, output, config, datasets)
    selections = {ds: read(output / 'selection' / (ds + '.json')) for ds in datasets}
    all_rows = []
    for ds in datasets:
        contract, parts, content = load_data(Path(data_root) / ds, ds)
        selection = selections[ds]
        for seed in config['clustering_seeds']:
            ctx = TrainingContext(ds, parts['training'], contract['num_items'], content=content,
                                  seed=config['search_seed'], svd_dim=config['svd_dim'])
            for method, spec in selection['selected_specs'].items():
                cache = output / 'evaluation' / ds / ('seed' + str(seed)) / method
                metrics_path = cache / 'metrics.csv.gz'
                complete_path = cache / 'complete.json'
                request = {'dataset': ds, 'seed': seed, 'method': method, 'spec': spec,
                           'selection_sha256': sha(output / 'selection' / (ds + '.json'))}
                cache.mkdir(parents=True, exist_ok=True)
                write_once(cache / 'request.json', request)
                if complete_path.exists():
                    saved = read(complete_path)
                    if sha(metrics_path) != saved['metrics_sha256']:
                        raise ValueError('Cached evaluation metrics changed')
                    frame = pd.read_csv(metrics_path)
                    print(ds, seed, method, 'cached', flush=True)
                else:
                    start = time.perf_counter()
                    print(ds, seed, method, 'fit + test', flush=True)
                    model = ctx.fit(spec, seed=seed)
                    predictions = [] if config.get('save_support20_predictions', True) and method in (
                        selection['best_group'], 'popularity' if ds == 'lastfm' else 'mean_rating') else None
                    frame = evaluate_model(model, parts['testing'], ds, config['support_sizes'],
                                           config['support_seed'], full_metrics=True, predictions=predictions)
                    frame['dataset'] = ds
                    frame['method'] = method
                    frame['seed'] = seed
                    atomic_csv(frame, metrics_path)
                    if predictions is not None:
                        ppath = cache / 'predictions_support20.jsonl.gz'
                        with gzip.open(ppath.with_name(ppath.name + '.writing'), 'wt', encoding='utf-8') as f:
                            for p in predictions:
                                f.write(canonical(p) + '\n')
                        ppath.with_name(ppath.name + '.writing').replace(ppath)
                    atomic_json(complete_path, {'metrics_sha256': sha(metrics_path),
                                               'seconds': time.perf_counter() - start,
                                               'users': int(frame.user_id.nunique()), 'request': request})
                    print('  finished %.1fs' % (time.perf_counter() - start), flush=True)
                all_rows.append(frame)
    rows = pd.concat(all_rows, ignore_index=True)
    atomic_csv(rows, output / 'results/test_per_user.csv.gz')
    numeric = [c for c in rows if c not in ('dataset', 'method', 'seed', 'user_id', 'support_size')]
    by_seed = rows.groupby(['dataset', 'method', 'seed', 'support_size'], as_index=False)[numeric].mean()
    if 'mse' in by_seed:
        by_seed['rmse'] = np.sqrt(by_seed['mse'])
    atomic_csv(by_seed, output / 'results/test_by_seed.csv')
    metrics = [c for c in by_seed if c not in ('dataset', 'method', 'seed', 'support_size')]
    means = by_seed.groupby(['dataset', 'method', 'support_size'])[metrics].agg(['mean', 'std'])
    means.columns = ['_'.join(c) for c in means.columns]
    means = means.reset_index()
    atomic_csv(means, output / 'results/test_summary.csv')
    effects = paired_effects(rows, selections, config)
    atomic_csv(effects, output / 'results/paired_effects.csv')
    atomic_json(output / 'results/interpretation.json', {
        'neural_models_retrained': False,
        'test_candidates': 'Exact saved query only; not full-catalog recommendation.',
        'paper_metrics': 'Original TaNP rating-multiset precision/AP; graded NDCG. Standard relevance metrics separately.',
        'lastfm_scores': 'Positive-user-frequency or heuristic scores, not calibrated sampled-query probabilities. No LastFM probability RMSE.',
        'randomness': 'Configured clustering initialisations, not independent datasets. Same SVD basis and split across seeds.',
        'intervals': str(config['bootstrap_repeats']) + ' paired user bootstraps after averaging seeds; conditional on fixed explored split. Pointwise, not simultaneous.',
        'inference_repeats': 'No repeated inference: algorithms deterministic for fitted model and support.',
        'support': 'Nested fixed support subsets; query unchanged; configurations selected by mean validation NDCG10 across support sizes.'})
    print(means.loc[means.support_size == 20,
                    ['dataset', 'method', 'ndcg10_mean', 'ndcg10_std']].to_string(index=False), flush=True)
    return rows, means, effects
