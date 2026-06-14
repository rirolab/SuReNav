"""Semi-static scenario perturbation utilities (paper §VI).

Two augmentation strategies are exposed and dispatched by :func:`augment_by_path`:

- :func:`block_sidewalk_full_width_v2` — sample sidewalk superpixels along the
  expert trajectory, cast normal rays from each, and **block** the entire
  cross-section by relabeling those sidewalk regions as a harder constraint
  (building / water / grass / road, depending on what the rays touched).
- :func:`relabel_constraints_along_traj_v2` — pick one **constraint** region
  (non-sidewalk) the trajectory traverses and **upgrade** it to a stricter
  constraint label (crossing → road, grass → rough_terrain or hard, etc.).

The same ``augment_by_path`` is consumed by
:mod:`data_gathering.gather_traj_data` (interactive perturbation during demo
collection) and by :mod:`eval.metrics.humanlikeness` (reconstructing
semi-static states from job metadata).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

ROAD, ROAD_WEAK, CROSSING, SIDEWALK, PARK = 0, 1, 2, 3, 4
BUILDING, WATER, TERRAIN_GRASS, TERRAIN_ROUGH, PARKING, TRAIN = 5, 6, 7, 8, 9, 10


def _boundary4(mask: np.ndarray) -> np.ndarray:
    """4-connected outer boundary of a binary mask."""
    up = np.zeros_like(mask);    up[1:] = mask[:-1]
    down = np.zeros_like(mask);  down[:-1] = mask[1:]
    left = np.zeros_like(mask);  left[:, 1:] = mask[:, :-1]
    right = np.zeros_like(mask); right[:, :-1] = mask[:, 1:]
    return (up | down | left | right) & (~mask)


def _neighbor_labels_of_region(grid: np.ndarray, region_map: np.ndarray, rid: int) -> np.ndarray:
    m = (region_map == rid)
    b = _boundary4(m)
    if not b.any():
        return np.array([], dtype=grid.dtype)
    return np.unique(grid[b])


def _unit_normal_from_traj(traj: List[Tuple[int, int]], idx: int) -> Tuple[float, float]:
    """Unit normal to the trajectory tangent at ``idx`` (image coords)."""
    x, y = traj[idx]
    if idx == 0:
        dx, dy = traj[1][0] - x, traj[1][1] - y
    elif idx == len(traj) - 1:
        dx, dy = x - traj[-2][0], y - traj[-2][1]
    else:
        dx = (traj[idx + 1][0] - traj[idx - 1][0]) / 2
        dy = (traj[idx + 1][1] - traj[idx - 1][1]) / 2
    if dx == 0 and dy == 0:
        return (0.0, 0.0)
    nx, ny = -dy, dx
    norm = float(np.hypot(nx, ny))
    return (nx / norm, ny / norm)


def block_sidewalk_full_width_v2(
    grid: np.ndarray,
    region_map: np.ndarray,
    traj: List[Tuple[int, int]],
    *,
    sample_mode: str = "random",
    n_samples: Optional[int] = None,
    max_search: int = 300,
    rng: Optional[np.random.Generator] = None,
    protect_regs: Optional[Set[int]] = None,
    offset: int = 0,
    p_hard: float = 0.2,
    p_terrain: float = 0.5,
    p_roadify: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Block the full cross-section of a sidewalk segment the trajectory traversed."""
    if rng is None:
        rng = np.random.default_rng()
    if protect_regs is None:
        protect_regs = set()
        start_rid = int(region_map[traj[0][1], traj[0][0]])
        protect_regs.add(start_rid)
        goal_rid = int(region_map[traj[-1][1], traj[-1][0]])
        protect_regs.add(goal_rid)

    H, W = grid.shape
    new_grid = grid.copy()
    log: Dict[str, Any] = {"aug_type": "sidewalk_block", "changed": []}

    end = len(traj) - offset if offset > 0 else len(traj)
    if end <= offset:
        return new_grid, {"aug_type": "none"}

    rid_to_indices: Dict[int, List[int]] = defaultdict(list)
    rids: List[int] = []
    for i in range(offset, end):
        x, y = traj[i]
        if 0 <= x < W and 0 <= y < H and grid[y, x] == SIDEWALK:
            rid = int(region_map[y, x])
            if rid not in protect_regs:
                rid_to_indices[rid].append(i)
                if not rids or rid != rids[-1]:
                    rids.append(rid)

    if not rid_to_indices:
        return new_grid, {"aug_type": "none"}

    candidate_rids = list(rid_to_indices.keys())

    if n_samples is None:
        n_samples = int(rng.integers(1, len(candidate_rids) + 1))
    n_samples = max(1, min(n_samples, len(candidate_rids)))

    if sample_mode == "uniform":
        rids_sorted = sorted(candidate_rids, key=lambda r: rid_to_indices[r][0])
        pick_pos = np.linspace(0, len(rids_sorted) - 1, num=n_samples, dtype=int)
        sampled_rids = [rids_sorted[p] for p in pick_pos]
    else:
        num_consecutive = min(int(rng.integers(1, 4)), len(rids))
        start_idx = int(rng.integers(0, len(rids) - num_consecutive + 1))
        sampled_rids = rids[start_idx:start_idx + num_consecutive]

    sidewalk_rids: Set[int] = set()
    touched_roads: Set[int] = set()
    sidewalk_rids_to_each: Dict[int, List[int]] = {}
    touched_roads_rid: Set[int] = set()

    for rid in sampled_rids:
        sidewalk_rids_to_each[rid] = []
        arr = rid_to_indices[rid]
        if not arr:
            continue

        entry_i = arr[0]
        exit_i = arr[-1]

        def _vec(i0: int, i1: int) -> Tuple[float, float]:
            x0, y0 = traj[i0]; x1, y1 = traj[i1]
            return float(x1 - x0), float(y1 - y0)

        if entry_i > 0:
            t_in = _vec(entry_i - 1, entry_i)
        elif entry_i + 1 < len(traj):
            t_in = _vec(entry_i, entry_i + 1)
        else:
            t_in = (0.0, 0.0)

        if exit_i + 1 < len(traj):
            t_out = _vec(exit_i, exit_i + 1)
        elif exit_i > 0:
            t_out = _vec(exit_i - 1, exit_i)
        else:
            t_out = (0.0, 0.0)

        tx, ty = (t_in[0] + t_out[0], t_in[1] + t_out[1])

        if tx == 0.0 and ty == 0.0:
            tx, ty = _vec(entry_i, exit_i)
        if tx == 0.0 and ty == 0.0:
            mid_i = arr[len(arr) // 2]
            nx, ny = _unit_normal_from_traj(traj, mid_i)
        else:
            nrm = float(np.hypot(tx, ty))
            tx, ty = (tx / nrm, ty / nrm)
            nx, ny = (-ty, tx)
            nrmn = float(np.hypot(nx, ny))
            nx, ny = (nx / nrmn, ny / nrmn)

        mid_i = arr[len(arr) // 2]
        x0, y0 = traj[mid_i]
        if not (0 <= x0 < W and 0 <= y0 < H) or grid[y0, x0] != SIDEWALK:
            continue

        for sign in (+1, -1):
            for r in range(1, max_search + 1):
                xx = int(round(x0 + sign * nx * r))
                yy = int(round(y0 + sign * ny * r))
                if not (0 <= xx < W and 0 <= yy < H):
                    break
                if grid[yy, xx] != SIDEWALK:
                    if grid[yy, xx] in (ROAD, ROAD_WEAK, PARKING):
                        touched_roads.add(int(grid[yy, xx]))
                        touched_roads_rid.add(rid)
                    break
                rr = int(region_map[yy, xx])
                if rr not in protect_regs:
                    sidewalk_rids.add(rr)
                    sidewalk_rids_to_each[rid].append(rr)

    if not sidewalk_rids:
        return new_grid, {"aug_type": "none"}

    choices = ["hard", "terrain"]
    probs = [p_hard, p_terrain]
    if len(touched_roads) > 0:
        choices.append("roadify")
        probs.append(p_roadify)

    probs_arr = np.array(probs, dtype=float)
    probs_arr = (np.ones_like(probs_arr) / len(probs_arr)) if probs_arr.sum() <= 0 else (probs_arr / probs_arr.sum())
    cat = str(rng.choice(choices, p=probs_arr))

    if cat == "hard":
        new_lab = BUILDING
    elif cat == "terrain":
        new_lab = int(rng.choice([TERRAIN_GRASS, TERRAIN_ROUGH]))
    else:
        touched = list(sorted(touched_roads))
        center = rng.choice(list(touched_roads_rid))
        sidewalk_rids = set(sidewalk_rids_to_each[center])
        new_lab = int(rng.choice(touched)) if touched else ROAD

    mask = np.isin(region_map, list(sidewalk_rids))
    new_grid[mask] = new_lab
    for rr in sidewalk_rids:
        log["changed"].append((int(rr), int(new_lab)))
    return new_grid, log


def relabel_constraints_along_traj_v2(
    grid: np.ndarray,
    region_map: np.ndarray,
    traj: List[Tuple[int, int]],
    *,
    rng: Optional[np.random.Generator] = None,
    protect_regs: Optional[Set[int]] = None,
    offset: int = 0,
    p_grass_to_hard: float = 0.2,
    p_parking_to_road: float = 0.8,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Upgrade one constraint region (non-sidewalk) the trajectory traversed to a stricter label.

    Rules:
        - CROSSING → one of {ROAD, ROAD_WEAK, PARKING} adjacent to the region
          (or ROAD if no such neighbour exists).
        - TERRAIN_GRASS → {BUILDING, WATER} with probability ``p_grass_to_hard``,
          else TERRAIN_ROUGH.
        - TERRAIN_ROUGH → {BUILDING, WATER}.
        - PARKING → one of {ROAD, ROAD_WEAK} with probability ``p_parking_to_road``,
          else {BUILDING, WATER}.
    """
    if rng is None:
        rng = np.random.default_rng()
    if protect_regs is None:
        protect_regs = set()
        start_rid = int(region_map[traj[0][1], traj[0][0]])
        protect_regs.add(start_rid)
        goal_rid = int(region_map[traj[-1][1], traj[-1][0]])
        protect_regs.add(goal_rid)

    H, W = grid.shape
    new_grid = grid.copy()
    log: Dict[str, Any] = {"aug_type": "constraint_relabel", "changed": []}

    end = len(traj) - offset if offset > 0 else len(traj)
    seen: Set[int] = set()
    rids: List[int] = []
    for i in range(offset, end):
        x, y = traj[i]
        if not (0 <= x < W and 0 <= y < H):
            continue
        lab = int(grid[y, x])
        if lab == SIDEWALK:
            continue
        rid = int(region_map[y, x])
        if rid in protect_regs or rid in seen:
            continue
        seen.add(rid)
        rids.append(rid)

    if not rids:
        return new_grid, {"aug_type": "none"}

    rid = int(rng.choice(rids))
    cur_labels = _neighbor_labels_of_region(grid, region_map, rid)
    cur_labels_set = set(int(v) for v in cur_labels)
    cur_mask = (region_map == rid)
    cur_lab = int(np.bincount(grid[cur_mask].ravel()).argmax())

    new_lab: Optional[int] = None
    if cur_lab == CROSSING:
        candidates = [v for v in (ROAD, ROAD_WEAK, PARKING) if v in cur_labels_set]
        if not candidates:
            candidates = [ROAD]
        new_lab = int(rng.choice(candidates))
    elif cur_lab == TERRAIN_GRASS:
        if rng.random() < p_grass_to_hard:
            new_lab = int(rng.choice([BUILDING, WATER]))
        else:
            new_lab = TERRAIN_ROUGH
    elif cur_lab == TERRAIN_ROUGH:
        new_lab = int(rng.choice([BUILDING, WATER]))
    elif cur_lab == PARKING:
        road_neighbors = [v for v in (ROAD, ROAD_WEAK) if v in cur_labels_set]
        if rng.random() < p_parking_to_road and road_neighbors:
            new_lab = int(rng.choice(road_neighbors))
        else:
            new_lab = int(rng.choice([WATER, BUILDING]))

    if new_lab is not None and new_lab != cur_lab:
        new_grid[cur_mask] = new_lab
        log["changed"].append((int(rid), int(cur_lab), int(new_lab)))

    if not log["changed"]:
        return new_grid, {"aug_type": "none"}
    return new_grid, log


def augment_by_path(
    grid: np.ndarray,
    region_map: np.ndarray,
    traj: List[Tuple[int, int]],
    *,
    rng: Optional[np.random.Generator] = None,
    p_sidewalk_block: float = 0.5,
    p_constraint_relabel: float = 0.5,
    sidewalk_kwargs: Optional[Dict[str, Any]] = None,
    constraint_kwargs: Optional[Dict[str, Any]] = None,
    protect_start_goal: bool = True,
    offset: int = 0,
    protect_prior_regs: Optional[Set[int]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Pick one augmentation strategy and apply it. Falls back to the other if the first yields no change."""
    if rng is None:
        rng = np.random.default_rng()
    if sidewalk_kwargs is None:
        sidewalk_kwargs = {}
    if constraint_kwargs is None:
        constraint_kwargs = {}

    H, W = grid.shape
    protect_regs: Set[int] = set()
    if protect_start_goal and len(traj) >= 1:
        sx, sy = traj[0]
        gx, gy = traj[-1]
        if 0 <= sx < W and 0 <= sy < H:
            protect_regs.add(int(region_map[sy, sx]))
        if 0 <= gx < W and 0 <= gy < H:
            protect_regs.add(int(region_map[gy, gx]))
    if protect_prior_regs is not None:
        protect_regs.update(protect_prior_regs)

    probs = np.array([p_sidewalk_block, p_constraint_relabel], dtype=float)
    if probs.sum() <= 0:
        probs[:] = 0.5
    else:
        probs /= probs.sum()
    choice = rng.choice(["sidewalk_block", "constraint_relabel"], p=probs)

    if choice == "sidewalk_block":
        new_grid, log = block_sidewalk_full_width_v2(
            grid, region_map, traj,
            rng=rng, protect_regs=protect_regs, offset=offset,
            **sidewalk_kwargs,
        )
        if log["aug_type"] == "none":
            new_grid, log = relabel_constraints_along_traj_v2(
                grid, region_map, traj,
                rng=rng, protect_regs=protect_regs, offset=offset,
                **constraint_kwargs,
            )
        return new_grid, log

    new_grid, log = relabel_constraints_along_traj_v2(
        grid, region_map, traj,
        rng=rng, protect_regs=protect_regs, offset=offset,
        **constraint_kwargs,
    )
    if log["aug_type"] == "none":
        new_grid, log = block_sidewalk_full_width_v2(
            grid, region_map, traj,
            rng=rng, protect_regs=protect_regs, offset=offset,
            **sidewalk_kwargs,
        )
    return new_grid, log
