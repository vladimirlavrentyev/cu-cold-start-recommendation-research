"""Opt-in vectorized TaNP training for fixed support/query episodes, dropout=0.

Supports both the historical reference loss and explicitly corrected clustering.
The corrected fast entry point always enables corrected_clustering=True.
Weights have the same state_dict keys; floating-point and RNG order can differ.
"""
from __future__ import annotations

from types import MethodType
from .clustering import cluster_target
import torch
from torch.nn import functional as F


def _validate(trainer):
    if trainer.training_split != 'episode':
        raise ValueError('Packed training currently requires training_split=episode')
    if trainer.np.dropout_rate != 0:
        raise ValueError('Packed equivalence is only verified for dropout_rate=0')


def _distribution(model, pooled):
    encoder = model.z_to_mu_sigma
    hidden = torch.relu(encoder.z_to_hidden(pooled))
    return encoder.hidden_to_mu(hidden), encoder.hidden_to_logsigma(hidden)


def _decode(decoder, x, z, task, owners):
    hidden = torch.cat((x, z[owners]), dim=1)
    for layer in (1, 2, 3):
        hidden = getattr(decoder, f'hidden_layer_{layer}')(hidden)
        beta = torch.tanh(getattr(decoder, f'film_layer_{layer}_beta')(task))
        gamma = torch.tanh(getattr(decoder, f'film_layer_{layer}_gamma')(task))
        if hasattr(decoder, f'film_layer_{layer}_eta'):
            eta = torch.tanh(getattr(decoder, f'film_layer_{layer}_eta')(task))
            delta = torch.sigmoid(getattr(decoder, f'film_layer_{layer}_delta')(task))
            gamma = gamma * delta + eta * (1 - delta)
            beta = beta * delta + eta * (1 - delta)
        hidden = F.relu(decoder.dropout(hidden * gamma[owners] + beta[owners]))
    return decoder.final_projection(hidden)


def packed_objective(trainer, support_x, support_y, query_x, query_y, noise=None, corrected_clustering=False):
    """Compute one loss for variable-length episodes without per-task network calls.

    Optional explicit noise is used in equivalence checks, not in normal training.
    Every task keeps its own means and MSE/BCE reduction; long queries do not
    receive additional weight. Query labels enter only the training posterior/loss.
    """
    _validate(trainer)
    model = trainer.np
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    batch = len(support_x)
    if not batch or any(len(part) != batch for part in (support_y, query_x, query_y)):
        raise ValueError('Expected non-empty aligned episode lists')
    ns, nq = [len(x) for x in support_x], [len(x) for x in query_x]
    if min(ns + nq) < 1:
        raise ValueError('Each support and query must be non-empty')
    # Only lightweight collation uses Python. Neural computations run once/batch.
    sx = torch.cat(support_x).to(device)
    qx = torch.cat(query_x).to(device)
    sy = torch.cat(support_y).to(device=device, dtype=dtype)
    qy = torch.cat(query_y).to(device=device, dtype=dtype)
    embedded = model.embedding(torch.cat((sx, qx)))
    total_support = len(sx)
    se, qe = embedded[:total_support], embedded[total_support:]
    sowners = torch.repeat_interleave(torch.arange(batch, device=device), torch.tensor(ns, device=device))
    qowners = torch.repeat_interleave(torch.arange(batch, device=device), torch.tensor(nq, device=device))
    # Matrix reductions avoid host-side per-task launches and atomic scatter sums.
    sm = F.one_hot(sowners, batch).T.to(dtype)
    qm = F.one_hot(qowners, batch).T.to(dtype)
    sn = torch.tensor(ns, device=device, dtype=dtype).unsqueeze(1)
    qn = torch.tensor(nq, device=device, dtype=dtype).unsqueeze(1)
    encoded = model.xy_to_z(embedded, torch.cat((sy, qy)))
    sr, qr = encoded[:total_support], encoded[total_support:]
    mu_context, lv_context = _distribution(model, (sm @ sr) / sn)
    mu_target, lv_target = _distribution(model, (sm @ sr + qm @ qr) / (sn + qn))
    if noise is None:
        noise = torch.randn_like(mu_target)
    elif noise.shape != mu_target.shape:
        raise ValueError('Explicit noise shape must be [batch, z_dim]')
    z = mu_target + noise * torch.exp(.5 * lv_target)
    task = (sm @ model.xy_to_task(se, sy)) / sn
    memory = model.memoryunit
    distance = torch.norm(task[:, None, :] - memory.array[None, :, :], p=2, dim=2)
    if memory.distance_mode == 'squared_l2':
        distance = distance.square()
    similarity = (1 + distance / memory.temperature).pow(-(memory.temperature + 1) / 2)
    c = similarity / similarity.sum(dim=1, keepdim=True)
    adapted = task + c @ memory.array
    if memory.group_projection is not None:
        adapted = torch.sigmoid(memory.group_projection(adapted))
    predictions = _decode(model.xz_to_y, qe, z, adapted, qowners)
    if trainer.prediction_loss == 'mse':
        point_losses = (predictions.flatten() - qy).square()
    else:
        point_losses = F.binary_cross_entropy_with_logits(predictions.flatten(), qy, reduction='none')
    prediction_loss = ((qm @ point_losses.unsqueeze(1)) / qn).mean()
    kl = .5 * ((torch.exp(lv_target) + (mu_target - mu_context).square()) / torch.exp(lv_context)
               - 1 + lv_context - lv_target).sum(dim=1).mean()
    c_reference = c.unsqueeze(1)
    if corrected_clustering:
        target = cluster_target(c)
        clustering = trainer._lambda * F.kl_div(c.log(), target, reduction='batchmean')
    else:
        # Explicit compatibility mode for reproducing the historical implementation.
        temp = c_reference.square() / c_reference.sum(dim=0, keepdim=True)
        target = temp / temp.sum(dim=1, keepdim=True)
        clustering = trainer._lambda * F.kl_div(c_reference.log(), target, reduction='batchmean')
    return prediction_loss + kl + clustering, c_reference, predictions


def packed_global_update(self, support_x, support_y, query_x, query_y):
    self.optimizer.zero_grad()
    loss, c, _ = packed_objective(self, support_x, support_y, query_x, query_y)
    loss.backward()
    self.optimizer.step()
    return loss.item(), c.detach().cpu().numpy()


def enable_packed_training(trainer):
    """Enable on one trainer instance; does not change model parameters/checkpoints."""
    _validate(trainer)
    trainer.global_update = MethodType(packed_global_update, trainer)
    return trainer


def packed_corrected_global_update(self, support_x, support_y, query_x, query_y):
    self.optimizer.zero_grad()
    loss, c, _ = packed_objective(self, support_x, support_y, query_x, query_y, corrected_clustering=True)
    loss.backward()
    self.optimizer.step()
    return loss.item(), c.detach().cpu().numpy()


def packed_predictions(trainer, support_x, support_y, query_x, noise=None):
    """Batch inference uses support labels only; query labels are not accepted."""
    _validate(trainer)
    model = trainer.np
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    batch = len(support_x)
    if not batch or len(support_y) != batch or len(query_x) != batch:
        raise ValueError('Expected aligned non-empty inference batches')
    ns, nq = [len(x) for x in support_x], [len(x) for x in query_x]
    if min(ns + nq) < 1:
        raise ValueError('Empty support/query')
    sx, qx = torch.cat(support_x).to(device), torch.cat(query_x).to(device)
    sy = torch.cat(support_y).to(device=device, dtype=dtype)
    embedded = model.embedding(torch.cat((sx, qx)))
    se, qe = embedded[:len(sx)], embedded[len(sx):]
    so = torch.repeat_interleave(torch.arange(batch, device=device), torch.tensor(ns, device=device))
    qo = torch.repeat_interleave(torch.arange(batch, device=device), torch.tensor(nq, device=device))
    sm = F.one_hot(so, batch).T.to(dtype)
    sn = torch.tensor(ns, device=device, dtype=dtype).unsqueeze(1)
    mu, lv = _distribution(model, (sm @ model.xy_to_z(se, sy)) / sn)
    if noise is None:
        noise = torch.randn_like(mu)
    elif noise.shape != mu.shape:
        raise ValueError('Explicit noise shape must be [batch,z_dim]')
    z = mu + noise * torch.exp(.5 * lv)
    task = (sm @ model.xy_to_task(se, sy)) / sn
    memory = model.memoryunit
    distance = torch.norm(task[:, None, :] - memory.array[None, :, :], p=2, dim=2)
    if memory.distance_mode == 'squared_l2': distance = distance.square()
    similarity = (1 + distance / memory.temperature).pow(-(memory.temperature + 1) / 2)
    c = similarity / similarity.sum(dim=1, keepdim=True)
    adapted = task + c @ memory.array
    if memory.group_projection is not None:
        adapted = torch.sigmoid(memory.group_projection(adapted))
    return _decode(model.xz_to_y, qe, z, adapted, qo).flatten()


def packed_testing(trainer, opt, dataset):
    """Same per-user reference metrics, batched model inference, all users retained."""
    from utils.scorer import add_metric, cal_metric
    if not dataset: raise ValueError('Empty evaluation set')
    trainer.eval()
    values = {k: ([], [], []) for k in (5, 7, 10)}
    batch_size = int(opt.get('batch_size', 32))
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            sx, sy, qx, qy = zip(*dataset[start:start + batch_size])
            scores = packed_predictions(trainer, sx, sy, qx).cpu()
            for pred, labels in zip(scores.split([len(x) for x in qx]), qy):
                ranking = pred.sort(descending=True).indices
                labels = labels.detach().cpu().numpy()
                for k in (5, 7, 10):
                    p, ap, ndcg = values[k]
                    add_metric(ranking, labels, p, ap, ndcg, k)
    result = []
    for k in (5, 7, 10):
        result.extend(cal_metric(*values[k]))
    return tuple(result)
