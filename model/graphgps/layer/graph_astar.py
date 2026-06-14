"""Differentiable A* search over a single graph.

Inspired by Neural A* (Yonetani et al., 2021), adapted to operate on graph
adjacencies rather than image grids. The search is fully differentiable w.r.t.
the per-node `cost` tensor produced upstream by the GNN.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def st_softmax_noexp(val: torch.Tensor) -> torch.Tensor:
    """Straight-through softargmax used to pick the next OPEN node.

    Forward: hard one-hot of the argmax. Backward: gradient of the normalised
    probabilities (Straight-Through Estimator).
    """
    y = val / (val.sum(dim=-1, keepdim=True) + 1e-12)
    _, ind = y.max(dim=-1)
    y_hard = torch.zeros_like(y)
    y_hard.scatter_(1, ind.unsqueeze(-1), 1)
    return (y_hard - y).detach() + y


class DAstarGraph(nn.Module):
    """Differentiable A* on a single weighted graph."""

    def __init__(self, g_ratio: float = 0.5, Tmax: float = 1.0):
        super().__init__()
        if not 0.0 < Tmax <= 1.0:
            raise ValueError("Tmax must lie in (0, 1].")
        if g_ratio != 0.5:
            raise ValueError("This implementation assumes g_ratio == 0.5.")
        self.g_ratio = g_ratio
        self.Tmax = Tmax

    def _graph_heuristic(self, adj: torch.Tensor, weighted_adj: torch.Tensor,
                        goal_idx: int, device: torch.device) -> torch.Tensor:
        """Dijkstra distance to goal under `weighted_adj`, restricted to edges in `adj`."""
        W = weighted_adj.detach().cpu().numpy()
        A = adj.detach().cpu().numpy().astype(bool)
        np.fill_diagonal(A, True)
        M = np.where(A, W, np.inf)
        np.fill_diagonal(M, 0.0)
        dist = dijkstra(csr_matrix(M), indices=goal_idx,
                        directed=False).astype(np.float32)
        return torch.from_numpy(dist).to(device)

    def forward(
        self,
        cost: torch.Tensor,
        adj: torch.Tensor,
        start_idx: int,
        goal_idx: int,
        pos: Optional[torch.Tensor] = None,
        weighted_adj: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = cost.device
        n = cost.size(0)
        if weighted_adj is None:
            raise ValueError("weighted_adj is required.")
        if adj.shape != (n, n) or weighted_adj.shape != (n, n):
            raise ValueError(
                f"Expected (N, N) adjacency, got adj={adj.shape}, "
                f"weighted_adj={weighted_adj.shape}, cost={cost.shape}")

        tau = max(n, 1) ** 0.25
        Tmax = int(self.Tmax * n)

        open_mask = torch.zeros(n, device=device)
        open_mask[start_idx] = 1
        closed_mask = torch.zeros(n, device=device)

        g = torch.zeros((n,), device=device)
        h = self._graph_heuristic(adj, weighted_adj, goal_idx, device)

        parents = torch.full((n,), goal_idx, dtype=torch.long, device=device)
        histories = torch.zeros(n, device=device)

        for _ in range(Tmax):
            f = g + h + cost
            f_exp = torch.exp(-f / tau) * open_mask
            if f_exp.sum() == 0:
                break

            selected = st_softmax_noexp(f_exp.unsqueeze(0)).squeeze(0)
            histories = torch.clamp(histories + selected, 0, 1)

            if selected[goal_idx] > 0.5:
                break

            open_mask = torch.clamp(open_mask - selected, 0, 1)
            closed_mask = torch.clamp(closed_mask + selected, 0, 1)

            neighbour_mask = (selected.unsqueeze(0) @ adj).squeeze(0)
            neighbour_mask = neighbour_mask * (1 - closed_mask)

            g_sel = ((g + cost) * selected).sum()
            w_row = (selected.unsqueeze(0) @ weighted_adj).squeeze(0)
            g2 = g_sel + torch.zeros_like(g) + w_row

            cond_new = (open_mask == 0) & (neighbour_mask > 0)
            cond_better = (open_mask == 1) & (g2 < g) & (neighbour_mask > 0)
            idx = (cond_new | cond_better).float() * neighbour_mask
            idx = idx.detach()

            g = (g2 * idx + g * (1 - idx)).detach()
            open_mask = torch.clamp(open_mask + idx, 0, 1).detach()

            sel_idx = torch.argmax(selected).item()
            parents[idx.bool()] = sel_idx

        # Backtrack to recover the predicted path (no gradient through this).
        path_mask = torch.zeros(n, device=device, dtype=torch.float)
        cur = goal_idx
        for _ in range(n):
            path_mask[cur] = 1.0
            if cur == start_idx:
                break
            cur = parents[cur].item()

        return histories, path_mask
