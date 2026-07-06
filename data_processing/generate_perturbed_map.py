"""Generate a perturbed semantic map (paper §VI-A quantitative scenarios).

Given an original semantic map and N reference trajectories (e.g. expert
demonstrations or routing-engine paths), this driver applies
``scenario_perturbation.augment_by_path`` along each trajectory in sequence,
accumulating sidewalk-block perturbations into a single output map. After the
N-step pass the result is validated by running A* between every (start, goal)
pair in ``--start_goal_file`` — if any pair becomes infeasible, the whole
process restarts from scratch with a fresh RNG draw, up to ``--max_retries``.

Outputs:
    <out_sem>   — perturbed semantic map (.npy, same shape as input).
    <out_mask>  — per-pixel augmentation mask: ``-1`` for unchanged cells,
                  otherwise the new label written there (.npy).

Usage:
    python -m data_processing.generate_perturbed_map \\
        --sem               processed_maps/<map>.npy \\
        --sp_map            processed_maps/map/<map>.npy \\
        --trajectories_dir  processed_maps/metadata/trajectories/ \\
        --start_goal_file   processed_maps/metadata/start_goals.txt \\
        --out_sem           processed_maps/<map>_aug.npy \\
        --out_mask          processed_maps/<map>_aug_mask.npy

Trajectory file format: one ``x,y`` pair per line. Tab/space-separated
``x y`` lines are also accepted. Files are read in numeric order — ``1.txt``,
``2.txt``, ... — up to ``--n_trajectories``.

start_goal file format: one ``sx,sy,gx,gy`` per line.
"""

import argparse
import os
from typing import List, Optional, Set, Tuple

import numpy as np
import pyastar2d

from _common.labels import (
    BUILDING, CROSSING, PARK, PARKING, ROAD, ROAD_WEAK, SIDEWALK,
    TERRAIN_GRASS, TERRAIN_ROUGH, TRAIN, WATER,
)
from data_processing.scenario_perturbation import augment_by_path

TRAVERSABLE_LABELS = frozenset({
    ROAD, ROAD_WEAK, CROSSING, SIDEWALK,
    TERRAIN_GRASS, TERRAIN_ROUGH, PARKING,
})


def _load_trajectory(path: str) -> np.ndarray:
    """Load ``x,y`` or whitespace-separated ``x y`` lines into an (N, 2) array."""
    out = []
    with open(path, "r") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            if "," in line:
                parts = [p.strip() for p in line.split(",")]
            else:
                parts = line.split()
            if len(parts) != 2:
                raise ValueError(
                    f"Invalid trajectory line in {path}:{lineno}: expected `x,y` or `x y`, got {line!r}"
                )
            x, y = parts
            out.append((int(x), int(y)))
    return np.asarray(out, dtype=np.int32)


def _start_goals_feasible(
    sem_map: np.ndarray,
    start_goal_file: str,
    allowed: Set[int] = TRAVERSABLE_LABELS,
) -> Tuple[bool, Optional[Tuple[int, int, int, int]]]:
    """Return ``(True, None)`` iff A* finds a path for every (sx, sy, gx, gy) entry."""
    cost = np.where(np.isin(sem_map, list(allowed)), 1.0, np.inf).astype(np.float32)
    with open(start_goal_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sx, sy, gx, gy = map(int, line.split(","))
            path = pyastar2d.astar_path(cost, (sy, sx), (gy, gx), allow_diagonal=False)
            if path is None:
                return False, (sx, sy, gx, gy)
    return True, None


def _augment_one_pass(
    sem_map: np.ndarray,
    sp_map: np.ndarray,
    trajectories: List[np.ndarray],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply one full N-trajectory pass and return ``(aug_sem, aug_mask)``."""
    aug_sem = sem_map.copy()
    aug_mask = np.full_like(sp_map, -1, dtype=np.int32)

    for traj in trajectories:
        if traj.size == 0:
            continue

        # Skip trajectories that already cross a previously perturbed region.
        ys = traj[:, 1]
        xs = traj[:, 0]
        in_bounds = (ys >= 0) & (ys < aug_mask.shape[0]) & (xs >= 0) & (xs < aug_mask.shape[1])
        if not in_bounds.all():
            continue
        if (aug_mask[ys, xs] != -1).any():
            continue

        tuple_path = [(int(p[0]), int(p[1])) for p in traj]
        aug_sem, aug_log = augment_by_path(
            grid=aug_sem,
            region_map=sp_map,
            traj=tuple_path,
            rng=rng,
            p_sidewalk_block=1.0,
            p_constraint_relabel=0.0,
            sidewalk_kwargs={"n_samples": 3, "max_search": 300},
            offset=50,
        )
        if aug_log.get("aug_type") == "none":
            continue
        for detail in aug_log.get("changed", []):
            rid = int(detail[0])
            new_label = int(detail[-1])
            aug_mask[sp_map == rid] = new_label

    return aug_sem, aug_mask


def generate(
    sem_map: np.ndarray,
    sp_map: np.ndarray,
    trajectories: List[np.ndarray],
    start_goal_file: str,
    *,
    seed: Optional[int] = None,
    max_retries: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run augmentation passes until every (start, goal) remains feasible.

    Raises ``RuntimeError`` if the feasibility check still fails after ``max_retries``.
    """
    rng_master = np.random.default_rng(seed)
    last_fail: Optional[Tuple[int, int, int, int]] = None
    for attempt in range(1, max_retries + 1):
        rng = np.random.default_rng(rng_master.integers(0, 2**31 - 1))
        aug_sem, aug_mask = _augment_one_pass(sem_map, sp_map, trajectories, rng)
        ok, fail = _start_goals_feasible(aug_sem, start_goal_file)
        if ok:
            print(f"[INFO] feasible after attempt {attempt}/{max_retries}")
            return aug_sem, aug_mask
        last_fail = fail
        print(f"[INFO] attempt {attempt}: infeasible start/goal {fail}; retrying")
    raise RuntimeError(
        f"Failed to produce a feasible perturbation in {max_retries} attempts "
        f"(last infeasible pair: {last_fail})."
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sem", required=True, help="Input semantic .npy")
    ap.add_argument("--sp_map", required=True, help="Superpixel .npy (region IDs)")
    ap.add_argument("--trajectories_dir", required=True,
                    help="Directory containing trajectory text files (`x,y` or whitespace-separated `x y`).")
    ap.add_argument("--trajectory_pattern", default="{i}.txt",
                    help="Filename pattern; ``{i}`` is the 1-based index (default: `{i}.txt`).")
    ap.add_argument("--n_trajectories", type=int, default=100,
                    help="Number of trajectories to apply (default: 100).")
    ap.add_argument("--start_goal_file", required=True,
                    help="CSV with `sx,sy,gx,gy` per line; A* feasibility is checked for each.")
    ap.add_argument("--out_sem", required=True, help="Output perturbed semantic .npy")
    ap.add_argument("--out_mask", required=True,
                    help="Output augmentation mask .npy (-1 = unchanged, otherwise new label).")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max_retries", type=int, default=50)
    args = ap.parse_args()

    sem_map = np.load(args.sem)
    sp_map = np.load(args.sp_map)
    if sem_map.shape != sp_map.shape:
        raise ValueError(f"sem/sp shape mismatch: {sem_map.shape} vs {sp_map.shape}")

    trajectories: List[np.ndarray] = []
    for i in range(1, args.n_trajectories + 1):
        path = os.path.join(args.trajectories_dir, args.trajectory_pattern.format(i=i))
        if not os.path.isfile(path):
            print(f"[INFO] {path} not found; stopping at {len(trajectories)} trajectories.")
            break
        trajectories.append(_load_trajectory(path))
    if not trajectories:
        raise FileNotFoundError(f"No trajectory files found under {args.trajectories_dir}")
    print(f"[INFO] loaded {len(trajectories)} trajectories")

    aug_sem, aug_mask = generate(
        sem_map, sp_map, trajectories, args.start_goal_file,
        seed=args.seed, max_retries=args.max_retries,
    )
    np.save(args.out_sem, aug_sem)
    np.save(args.out_mask, aug_mask)
    n_changed = int((aug_sem != sem_map).sum())
    print(f"[INFO] wrote {args.out_sem} ({n_changed} pixels changed) and {args.out_mask}")


if __name__ == "__main__":
    main()
