"""Validation diagnostics and isolated tiny-train sanity checks for frozen FANP.

No baseline files are modified. No test ranking metrics are evaluated. Identity
modulation is scale=1, shift=0; it is NOT replacement of the group vector by zero.
"""
from contextlib import contextmanager
from pathlib import Path
import gzip
import json
import math
import types

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .fanp_data import read, sha, write_once, audit, load_episodes
from .fanp_experiment import (ROOT, codes, model_for, metric_values, seed_all,
                              atomic_json, atomic_torch, restore_rng, initial_digest)

MODES = ('baseline', 'support_reordered', 'support_labels_shuffled',
         'group_shuffled', 'group_neutral')


def diagnostics_codes():
    paths = ['src/cold_start_research/fanp_diagnostics.py', 'scripts/run_fanp_diagnostics.py']
    return {**codes(), **{p: sha(ROOT / p) for p in paths}}


def load_frozen(base, data, name, device):
    run = Path(base) / 'artifacts/runs' / name
    protocol = read(run / 'protocol.json')
    complete = read(run / 'complete.json')
    assert protocol['code_sha256'] == codes(), 'Baseline implementation changed'
    assert sha(run / 'best.pt') == complete['best_sha256']
    for filename in ('history.json', 'selection.json'):
        assert sha(run / filename) == complete['metadata_sha256'][filename]
    contract = audit(data, protocol['dataset'])
    assert contract == protocol['data'], 'Different episode/feature contract'
    parts = {s: load_episodes(data, s, contract['episode_dir'])
             for s in ('training', 'validation')}
    model = model_for(protocol['model'], contract, data, device)
    model.load_state_dict(torch.load(run / 'best.pt', map_location=device, weights_only=True))
    model.eval()
    return model, protocol, parts, run


def numeric_predictions(scores, dataset):
    scores = np.asarray(scores, dtype=np.float64)
    return 1 / (1 + np.exp(-np.clip(scores, -700, 700))) if dataset == 'lastfm' else scores


def noise_for(count, dimension, repeat, seed=9700):
    return torch.randn(count, dimension, generator=torch.Generator().manual_seed(seed + repeat))


def permuted_support(sx, sy, mode, seed=8200):
    """Use only support labels, never query labels; preserve user/item ID pairs."""
    if mode not in ('support_reordered', 'support_labels_shuffled'):
        return list(sx), list(sy)
    result_x, result_y = [], []
    for x, y in zip(sx, sy):
        generator = torch.Generator().manual_seed(seed + int(x[0, 1]))
        order = torch.randperm(len(y), generator=generator)
        if mode == 'support_reordered':
            result_x.append(x[order]); result_y.append(y[order])
        else:
            # Avoid a vacuous shuffle when labels differ but a permutation preserves them.
            shuffled = y[order]
            if torch.equal(shuffled, y) and torch.unique(y).numel() > 1:
                shuffled = y.roll(1)
            result_x.append(x); result_y.append(shuffled)
    return result_x, result_y


def identity_decoder(self, x, z, task, group, owners):
    """Same generated weights and ReLUs, with exact identity hidden modulation."""
    h = torch.cat((x, z[owners]), dim=-1)
    generated = self.hyper(task)
    for i, (a, b) in enumerate(zip(self.dims[:-1], self.dims[1:])):
        weights = self.weight_heads[i](generated).view(len(task), b, a)
        bias = self.bias_heads[i](generated)
        h = torch.bmm(weights[owners], h.unsqueeze(-1)).squeeze(-1) + bias[owners]
        if i < len(self.dims) - 2:
            h = F.relu(h)  # scale=1, shift=0; NOT the network evaluated at group=0.
    return h.squeeze(-1)


@contextmanager
def intervention(model, mode, replacement_groups=None):
    hook = None
    decoder = model.decoder
    had_forward = 'forward' in decoder.__dict__
    previous = decoder.__dict__.get('forward')
    try:
        if mode == 'group_neutral':
            decoder.forward = types.MethodType(identity_decoder, decoder)
        elif mode == 'group_shuffled':
            if replacement_groups is None:
                raise ValueError('Precomputed groups required')
            def replace(_module, _inputs, output):
                group, assignments, loss = output
                return replacement_groups.to(group), assignments, loss
            hook = model.relevance.register_forward_hook(replace)
        yield
    finally:
        if hook is not None:
            hook.remove()
        if mode == 'group_neutral':
            if had_forward:
                decoder.forward = previous
            else:
                del decoder.forward


def state_digest(model):
    import hashlib
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode()); digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def paired_summary(frame, seed=8200):
    baseline = frame[frame['mode'] == 'baseline'].groupby('user_id').ndcg10.mean()
    rows = []
    for mode in MODES:
        current = frame[frame['mode'] == mode].groupby('user_id').ndcg10.mean()
        delta = (current.reindex(baseline.index) - baseline).to_numpy() * 100
        rng = np.random.default_rng(seed)
        boot = rng.choice(delta, (2000, len(delta)), replace=True).mean(axis=1)
        rows.append({'mode': mode, 'users': len(delta), 'ndcg10_delta_pp': delta.mean(),
                     'conditional_ci95_low_pp': np.quantile(boot, .025),
                     'conditional_ci95_high_pp': np.quantile(boot, .975),
                     'helped_over_1pp': np.mean(delta > 1), 'harmed_over_1pp': np.mean(delta < -1)})
    return pd.DataFrame(rows)


def inspect_checkpoint(model, episodes, dataset, output, repeats=5, batch_size=32):
    """Paired latent draws and the SAME candidates in all five arms."""
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    if len(episodes) < 2:
        raise ValueError('Need at least two validation users to swap groups')
    model.eval(); device = next(model.parameters()).device
    before = state_digest(model)
    groups, assignments = [], []
    with torch.no_grad():
        for start in range(0, len(episodes), batch_size):
            sx, sy, qx, _ = zip(*episodes[start:start + batch_size])
            diag = model.assignment_diagnostics(sx, sy, qx)
            groups.append(diag['group'].cpu()); assignments.append(diag['assignments'].cpu())
    groups = torch.cat(groups)
    assignments = torch.cat(assignments).numpy()
    # One global derangement: independent of batching, no self-donors even in the last batch.
    generator = torch.Generator().manual_seed(8200)
    ring = torch.randperm(len(episodes), generator=generator)
    donors = torch.empty_like(ring); donors[ring] = ring.roll(1)
    records, distributions, baseline_rows, prediction_agreement = [], [], [], []
    all_noise = [noise_for(len(episodes), model.latent_dim, rep) for rep in range(repeats)]
    threshold = .5 if dataset == 'lastfm' else 4
    for rep in range(repeats):
        for start in range(0, len(episodes), batch_size):
            batch = episodes[start:start + batch_size]
            sx, sy, qx, qy = zip(*batch)
            noise = all_noise[rep][start:start + len(batch)].to(device)
            baseline = None
            for mode in MODES:
                changed_x, changed_y = permuted_support(sx, sy, mode)
                replacement = groups[donors[start:start + len(batch)]] if mode == 'group_shuffled' else None
                with torch.no_grad(), intervention(model, mode, replacement):
                    predictions = model.predict_batch(changed_x, changed_y, qx, noise=noise).cpu()
                if mode == 'baseline':
                    baseline = predictions.clone()
                for i, scores in enumerate(predictions.split([len(x) for x in qx])):
                    uid = int(sx[i][0, 1]); labels = qy[i].numpy()
                    raw = scores.numpy(); numeric = numeric_predictions(raw, dataset)
                    metrics = metric_values(labels, raw, threshold)
                    records.append({'mode': mode, 'repeat': rep, 'user_id': uid,
                                    'query_size': len(labels), **metrics})
                    offset = sum(len(x) for x in qx[:i]); ref = baseline[offset:offset + len(scores)].numpy()
                    ref_rank = np.argsort(-ref, kind='stable')[:10]
                    now_rank = np.argsort(-raw, kind='stable')[:10]
                    prediction_agreement.append({'mode': mode, 'repeat': rep, 'user_id': uid,
                        'mean_abs_score_delta': float(np.abs(raw - ref).mean()),
                        'max_abs_score_delta': float(np.abs(raw - ref).max()),
                        'top10_overlap': len(set(ref_rank) & set(now_rank)) / 10})
                    if mode == 'baseline':
                        distributions.append({'repeat': rep, 'user_id': uid,
                            'raw_std': raw.std(), 'prediction_std': numeric.std(),
                            'prediction_mean': numeric.mean(), 'prediction_min': numeric.min(),
                            'prediction_max': numeric.max(),
                            'near_half_fraction': np.mean(np.abs(numeric - .5) < .01) if dataset == 'lastfm' else np.nan})
                        baseline_rows.extend({'repeat': rep, 'user_id': uid, 'item_id': int(item),
                            'label': float(y), 'raw_score': float(s), 'prediction': float(p)}
                            for item, y, s, p in zip(qx[i][:, 0], labels, raw, numeric))
        print(f'Validation diagnostics {rep + 1}/{repeats}: {len(episodes)} users', flush=True)
    assert before == state_digest(model), 'Intervention changed weights/buffers'
    metrics = pd.DataFrame(records); predictions = pd.DataFrame(baseline_rows)
    metrics.to_csv(output / 'per_user_metrics.csv.gz', index=False, compression='gzip')
    predictions.to_csv(output / 'validation_predictions.csv.gz', index=False, compression='gzip')
    pd.DataFrame(distributions).to_csv(output / 'prediction_spread.csv', index=False)
    agreement = pd.DataFrame(prediction_agreement)
    agreement.to_csv(output / 'prediction_agreement.csv', index=False)
    paired_summary(metrics).to_csv(output / 'paired_effects.csv', index=False)
    c = assignments.clip(1e-30, 1)
    entropy = -(c * np.log(c)).sum(-1) / math.log(c.shape[-1]) if c.shape[-1] > 1 else np.zeros(c.shape[:2])
    pd.DataFrame({'user_id': [int(t[0][0, 1]) for t in episodes],
                  'mean_assignment_entropy': entropy.mean(1),
                  'max_assignment': assignments.max(-1).mean(1),
                  'group_donor_user_id': [int(episodes[i][0][0, 1]) for i in donors.tolist()]}) .to_csv(output / 'assignments.csv', index=False)
    summary = []
    for mode, part in metrics.groupby('mode', sort=False):
        mse = (part.mse * part.query_size).sum() / part.query_size.sum()
        agree = agreement[agreement['mode'] == mode]
        summary.append({'mode': mode, 'ndcg10': part.ndcg10.mean(),
                        'standard_ap10': part.standard_ap10.mean(), 'rmse': math.sqrt(mse),
                        'mean_abs_score_delta': agree.mean_abs_score_delta.mean(),
                        'max_abs_score_delta': agree.max_abs_score_delta.max(),
                        'top10_overlap': agree.top10_overlap.mean()})
    pd.DataFrame(summary).to_csv(output / 'sensitivity.csv', index=False)
    values = predictions.prediction.to_numpy()
    changed_labels = sum(not torch.equal(y, new_y) for y, new_y in zip(
        [t[1] for t in episodes],
        permuted_support([t[0] for t in episodes], [t[1] for t in episodes], 'support_labels_shuffled')[1]))
    summary = {'dataset': dataset, 'users': len(episodes), 'repeats': repeats,
               'quantiles': {str(q): float(np.quantile(values, q)) for q in (0, .01, .05, .5, .95, .99, 1)},
               'prediction_std': float(values.std()),
               'median_within_user_std': float(pd.DataFrame(distributions).prediction_std.median()),
               'std_of_user_mean_predictions': float(predictions.groupby('user_id').prediction.mean().std()),
               'near_half_fraction': float(np.mean(np.abs(values - .5) < .01)) if dataset == 'lastfm' else None,
               'group_mean_dimension_std': float(groups.std(dim=0, unbiased=False).mean()),
               'mean_assignment_entropy': float(entropy.mean()),
               'support_labels_changed_user_fraction': changed_labels / len(episodes),
               'rmse_constant_half': .5 if dataset == 'lastfm' else None,
               'interpretation': 'Validation sensitivity of a frozen model; identity/group swaps are out-of-distribution interventions, not retrained controls. Bootstrap CI conditions on this checkpoint and split.'}
    atomic_json(output / 'distribution.json', summary)
    return summary


def objective_components(model, episodes, config, batch_size=32, repeats=3):
    rows = []; model.eval(); device = next(model.parameters()).device
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    for rep in range(repeats):
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(18000 + rep)
            if device.type == 'cuda': torch.cuda.manual_seed_all(18000 + rep)
            for start in range(0, len(episodes), batch_size):
                batch = episodes[start:start + batch_size]
                with torch.no_grad():
                    total, components = model.loss_batch(*zip(*batch))
                row = {k: float(v) for k, v in components.items()}
                row.update(repeat=rep, tasks=len(batch), total=float(total),
                           weighted_regularization=row['regularization'] * config.get('regularizer_weight', 1),
                           weighted_clustering=row['clustering'] * config.get('cluster_lambda', .1))
                rows.append(row)
    return pd.DataFrame(rows)


def prediction_only_loss(model, tasks):
    """Deterministic support->query path, no teacher query posterior or regularizers."""
    sx, sy, qx, qy = zip(*tasks)
    device = next(model.parameters()).device
    scores = model.predict_batch(sx, sy, qx,
        noise=torch.zeros(len(tasks), model.latent_dim, device=device))
    targets = torch.cat(qy).to(scores)
    losses = (scores - targets).square() if model.prediction_loss == 'mse' else F.binary_cross_entropy_with_logits(scores, targets, reduction='none')
    return torch.stack([x.mean() for x in losses.split([len(y) for y in qy])]).mean()


def tiny_metrics(model, tasks, dataset):
    model.eval()
    with torch.no_grad():
        sx, sy, qx, qy = zip(*tasks)
        scores = model.predict_batch(sx, sy, qx, noise=torch.zeros(len(tasks), model.latent_dim,
                                     device=next(model.parameters()).device)).cpu()
        rows = [metric_values(y.numpy(), s.numpy(), .5 if dataset == 'lastfm' else 4)
                for y, s in zip(qy, scores.split([len(y) for y in qy]))]
        mse = sum(r['mse'] * len(y) for r, y in zip(rows, qy)) / sum(map(len, qy))
        prediction = float(prediction_only_loss(model, tasks))
    return {'support_rmse': math.sqrt(mse), 'support_ndcg10': float(np.mean([r['ndcg10'] for r in rows])),
            'support_prediction_loss': prediction}


def tiny_fit(model, tasks, dataset, folder, mode, steps=200, lr=.001, every=20, seed=2020):
    """Continue only a disposable clone. Periodic checkpoint includes optimizer + RNG."""
    if mode not in ('prediction_only', 'full_objective'):
        raise ValueError(mode)
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'complete.json').exists():
        print('Готовый tiny-check пропущен:', mode, flush=True)
        return read(folder / 'complete.json')
    seed_all(seed); model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []; start = 0
    if (folder / 'checkpoint.pt').exists():
        cp = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(cp['model']); optimizer.load_state_dict(cp['optimizer'])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value): state[key] = value.to(next(model.parameters()).device)
        history = cp['history']; start = cp['step']; restore_rng(cp)
        print('Resume tiny:', mode, 'step', start, flush=True)
    else:
        initial = tiny_metrics(model, tasks, dataset)
        history.append({'step': 0, 'objective': None, **initial})
    status = 'complete'
    for step in range(start + 1, steps + 1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        if mode == 'prediction_only':
            loss = prediction_only_loss(model, tasks); components = {'prediction': loss}
        else:
            loss, components = model.loss_batch(*zip(*tasks))
        if not torch.isfinite(loss):
            status = 'nonfinite_loss'; break
        loss.backward()
        try:
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        except RuntimeError:
            status = 'nonfinite_gradient'; break
        optimizer.step()
        if step % every == 0 or step == steps:
            metrics = tiny_metrics(model, tasks, dataset)
            row = {'step': step, 'objective': float(loss), 'grad_norm': float(norm),
                   **{k: float(v) for k, v in components.items()}, **metrics}
            history.append(row)
            atomic_torch(folder / 'checkpoint.pt', {'step': step, 'model': model.state_dict(),
                'optimizer': optimizer.state_dict(), 'history': history,
                'python_rng': __import__('random').getstate(), 'numpy_rng': np.random.get_state(),
                'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None})
            pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)
            print(f'Tiny {mode}: {step}/{steps}, support RMSE {metrics["support_rmse"]:.5f}, '
                  f'NDCG@10 {100 * metrics["support_ndcg10"]:.2f}%', flush=True)
    pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)
    atomic_torch(folder / 'diagnostic_weights.pt', model.state_dict())
    result = {'status': status, 'steps_completed': history[-1]['step'], 'requested_steps': steps,
              'initial_support_rmse': history[0]['support_rmse'], 'final_support_rmse': history[-1]['support_rmse'],
              'note': 'Tiny TRAIN tasks only, initialized from frozen best checkpoint. prediction_only uses deterministic support inference without regularizers; full_objective uses original stochastic training objective. Not a new baseline and not a clean regularizer ablation.'}
    atomic_json(folder / 'complete.json', result)
    return result


def run_one(base, data, output, name, config, device='cuda', phase='all'):
    model, protocol, parts, source_run = load_frozen(base, data, name, device)
    target = Path(output) / 'runs' / name; target.mkdir(parents=True, exist_ok=True)
    contract = {'baseline_protocol': protocol, 'best_sha256': sha(source_run / 'best.pt'),
                'config': config, 'diagnostics_code': diagnostics_codes()}
    write_once(target / 'contract.json', contract)
    spec = dict(config); ds = protocol['dataset']; batch = spec['batch_size']
    if phase in ('all', 'inspect'):
        marker = target / 'inspection_complete.json'
        if not marker.exists():
            print('Inspect:', name, flush=True)
            inspect_checkpoint(model, parts['validation'], ds, target / 'inspection', spec['repeats'], batch)
            rows = []
            for split in ('training', 'validation'):
                frame = objective_components(model, parts[split], protocol['model'], batch, spec['loss_repeats'])
                frame['split'] = split; rows.append(frame)
            pd.concat(rows).to_csv(target / 'loss_components.csv', index=False)
            pd.DataFrame(read(source_run / 'history.json')).to_csv(target / 'baseline_history.csv', index=False)
            atomic_json(marker, {'validation_users': len(parts['validation']), 'source_best_sha256': contract['best_sha256']})
        else: print('Готовая диагностика пропущена:', name, flush=True)
    if phase in ('all', 'tiny'):
        count = min(spec['tiny_users'], len(parts['training']))
        generator = torch.Generator().manual_seed(spec['tiny_seed'])
        indices = torch.randperm(len(parts['training']), generator=generator)[:count].tolist()
        tasks = [parts['training'][i] for i in indices]
        write_once(target / 'tiny_users.json', [int(t[0][0, 1]) for t in tasks])
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        for mode in ('prediction_only', 'full_objective'):
            model.load_state_dict(state)
            tiny_fit(model, tasks, ds, target / 'tiny' / mode, mode,
                     spec['tiny_steps'], spec['tiny_lr'], spec['tiny_every'], spec['tiny_seed'])
    assert sha(source_run / 'best.pt') == contract['best_sha256'], 'Baseline weights changed'
