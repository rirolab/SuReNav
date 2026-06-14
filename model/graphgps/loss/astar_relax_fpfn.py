"""Relaxed FP/FN loss.

Computes asymmetric FP/FN rates restricted to the `constraint_mask`, weighted
by a focal-style modulator that upweights difficult samples.
"""

import torch
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import register_loss


@register_loss('astar_relax_fpfn')
def astar_relax_fpfn(pred, true):
    if cfg.model.loss_fun != 'astar_relax_fpfn':
        return None

    alpha = 0.3
    beta = 0.7
    gamma = 1.5

    losses = []
    for h, y, m in zip(pred['histories'], pred['truths'], pred['constraint_masks']):
        h = h.float()
        y = y.float()
        m = (m > 0.5).float()

        r_gt = m * y
        r_pred = m * h
        denom = r_gt.sum().clamp_min(1.0)

        FP = (r_pred * (1 - y)).sum()
        FN = ((1 - h) * r_gt).sum()

        FP_rate = FP / denom
        FN_rate = FN / denom

        base = alpha * FP_rate + beta * FN_rate

        if gamma > 0:
            with torch.no_grad():
                w = ((FP_rate + FN_rate) * 0.5).clamp(0, 1) ** gamma
            base = w * base

        losses.append(base)

    loss = torch.stack(losses).mean()
    pred_tensor = torch.cat(pred['pred_paths'], dim=0)
    return loss, pred_tensor
