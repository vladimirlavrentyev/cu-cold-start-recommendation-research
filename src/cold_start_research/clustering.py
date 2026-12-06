"""Separate correction of the clustering tensor layout; reference model unchanged."""
import torch
from torch.nn import functional as F


def cluster_target(assignments):
    if assignments.ndim != 2:
        raise ValueError('Expected [batch, clusters], not [batch, 1, clusters]')
    temp = assignments.square() / assignments.sum(dim=0, keepdim=True)
    return temp / temp.sum(dim=1, keepdim=True)


def corrected_global_update(self, support_x, support_y, query_x, query_y):
    losses, assignments = [], []
    if self.use_cuda:
        for i in range(len(support_x)):
            support_x[i] = support_x[i].cuda()
            support_y[i] = support_y[i].cuda()
            query_x[i] = query_x[i].cuda()
            query_y[i] = query_y[i].cuda()
    for i in range(len(support_x)):
        cx, cy, tx, ty = self.training_task_split(support_x[i], support_y[i], query_x[i], query_y[i])
        pred, mt, vt, mc, vc, c = self.np(cx, cy, tx, ty)
        assignments.append(c)
        losses.append(self.loss(pred, ty, mt, vt, mc, vc))
    # Reference returns [1,K] per user. Concatenation gives the intended [B,K].
    c = torch.cat(assignments, dim=0)
    target = cluster_target(c)
    # No detach, coefficient, batch size or precision changes: isolate the axis fix.
    clustering = self._lambda * F.kl_div(c.log(), target, reduction='batchmean')
    total_loss = torch.stack(losses).mean() + clustering
    self.optimizer.zero_grad()
    total_loss.backward()
    self.optimizer.step()
    # Preserve the legacy shape expected by saved attention diagnostics.
    return total_loss.item(), c.unsqueeze(1).detach().cpu().numpy()
