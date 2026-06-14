"""Shared low-level utilities."""

from typing import List, Tuple

import numpy as np
import pyastar2d

Node = Tuple[int, int]


def astar(grid: np.ndarray, s: Node, g: Node, allowed: set[int]) -> List[Node]:
    """A* shortest path over a semantic label grid.

    Pixels whose label is in ``allowed`` cost 1; all others are impassable.

    Args:
        grid: 2D semantic label array.
        s, g: start / goal as (x, y) coordinates.
        allowed: set of label IDs the path may traverse.

    Returns:
        List of (x, y) waypoints (empty list if no path).
    """
    cost = np.where(np.isin(grid, list(allowed)), 1.0, np.inf).astype(np.float32)
    path_rc = pyastar2d.astar_path(cost, (s[1], s[0]), (g[1], g[0]), allow_diagonal=False)
    if path_rc is None:
        return []
    return [(int(c), int(r)) for r, c in path_rc]
