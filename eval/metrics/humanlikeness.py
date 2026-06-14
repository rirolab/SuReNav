"""Human-likeness metrics (paper §VI-A Table I).

- :func:`frechet_distance` — Fréchet distance between planned and demonstration
  paths, normalized by the start-to-goal Euclidean distance.
- :func:`relaxation_iou` — IoU between predicted relaxed-region set and the
  ground-truth set induced by the expert demonstration, restricted to soft
  (R_soft) constraint regions.

Supporting metric: ``dtw_distance`` (length-normalized DTW), kept for analysis.
"""

import argparse
import glob
import json
import os
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import similaritymeasures as sm
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from tqdm import tqdm

from _common.aug_schema import iter_aug_changes
from eval.metrics.quantitative import INDICES


def recover_demonstration_path(
    json_file: str,
    *,
    tol: int = 0,
    use_last: bool = True,
    on_miss: str = "error",
) -> np.ndarray:
    """Reconstruct the full expert demonstration (prefix + reaction segment) from a job JSON.

    The semi-static collection records ``prev_trajectory`` (drawn on the
    original map), ``start`` (the perturbation reaction point), and
    ``trajectory`` (drawn after the perturbation). This helper splices the
    prefix of ``prev_trajectory`` up to the reaction point with the reaction
    segment, then prepends ``prev_start`` and appends ``goal``.

    Args:
        on_miss: behavior when ``start`` is not found in ``prev_trajectory``
            within ``tol`` pixels — one of ``"error"``, ``"nearest"``, ``"append"``.

    Returns:
        Recovered (N, 2) waypoint array in (x, y) order.
    """
    with open(json_file, "r") as f:
        data = json.load(f)
    start = data["prev_start"]
    react_point = data["start"]
    goal = data["goal"]
    trajectory = data["prev_trajectory"]
    react_trajectory = data["trajectory"]

    traj = [tuple(p) for p in trajectory]
    rtraj = [tuple(p) for p in react_trajectory]

    def dist2(a, b):
        return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2

    matches = [i for i, p in enumerate(traj) if dist2(p, react_point) <= tol * tol]

    if not matches:
        if on_miss == "nearest" and len(traj) > 0:
            cut_idx = min(range(len(traj)), key=lambda i: dist2(traj[i], react_point))
        elif on_miss == "append":
            combined = traj + (rtraj if rtraj else [])
            return np.array([list(p) for p in combined])[:, ::-1]
        else:
            raise ValueError(f"react_point {react_point} not in prev_trajectory (tol={tol}).")
    else:
        cut_idx = matches[-1] if use_last else matches[0]

    prefix = traj[:cut_idx]
    keep_pivot = traj[cut_idx]

    if rtraj:
        if dist2(rtraj[0], keep_pivot) <= tol * tol:
            combined = prefix + rtraj
        else:
            combined = prefix + [keep_pivot] + rtraj
    else:
        combined = prefix + [keep_pivot]

    total_traj = np.array([list(p) for p in combined])
    total_traj = np.vstack((np.array(start), total_traj, np.array(goal)))
    return total_traj[:, ::-1]


def text_to_traj(file_path: str) -> np.ndarray:
    """Load ``*_traj.txt`` (y, x per line) → (N, 2) array as (x, y)."""
    with open(file_path, "r") as f:
        lines = f.readlines()
    traj = [(int(a), int(b)) for ln in lines for a, b in [ln.strip().split()]]
    return np.array(traj)[:, ::-1]


def _pix2sp(traj: np.ndarray, sp_map: np.ndarray) -> List[int]:
    """Convert a pixel trajectory into a deduplicated superpixel-ID sequence."""
    ids = sp_map[traj[:, 0].astype(int), traj[:, 1].astype(int)]
    uniq = [int(ids[0])]
    for v in ids[1:]:
        if v != uniq[-1]:
            uniq.append(int(v))
    return uniq


def _polyline_length(P: np.ndarray) -> float:
    if P.shape[0] < 2:
        return 0.0
    diffs = P[1:] - P[:-1]
    return float(np.linalg.norm(diffs, axis=1).sum())


def _normalize_distance(distance: float, P: np.ndarray, mode: str = "start_goal") -> float:
    """Normalize a path-distance by the start-goal Euclidean distance or half the polyline length."""
    if mode == "start_goal":
        denom = float(np.linalg.norm(P[0] - P[-1])) if P.shape[0] > 1 else 0.0
    elif mode == "avglen":
        denom = 0.5 * _polyline_length(P)
    else:
        raise ValueError("mode must be 'start_goal' or 'avglen'")
    return (distance / denom) if denom > 0 else 0.0


def frechet_distance(robot_path: np.ndarray, demo_path: np.ndarray) -> float:
    """Paper §VI-A Fréchet distance, normalized by the demo's start-goal Euclidean distance."""
    demo = np.asarray(demo_path, dtype=np.float64)
    robot = np.asarray(robot_path, dtype=np.float64)
    d = sm.frechet_dist(demo, robot)
    start_goal_dist = float(np.linalg.norm(demo[0] - demo[-1]))
    return float(d / start_goal_dist) if start_goal_dist > 0 else float("inf")


def dtw_distance(robot_path: np.ndarray, demo_path: np.ndarray, mode: str = "start_goal") -> float:
    """Length-normalized DTW between robot and demo paths."""
    demo = np.asarray(demo_path, dtype=np.float64)
    robot = np.asarray(robot_path, dtype=np.float64)
    d, _ = fastdtw(demo.tolist(), robot.tolist(), radius=2, dist=euclidean)
    return _normalize_distance(d, demo, mode=mode)


def relaxation_iou(
    demo_path: np.ndarray,
    robot_path: np.ndarray,
    sp_map: np.ndarray,
    region_lbl: Dict[str, int],
) -> float:
    """Paper §VI-A Relaxation IoU.

    The relaxed-region set for a trajectory is the set of superpixels it
    traverses whose label is neither sidewalk (R_free) nor a hard constraint
    (building, water). IoU is computed on the two sets (demo vs robot).
    """
    demo_sppx = _pix2sp(np.asarray(demo_path, dtype=np.int64), sp_map)
    robot_sppx = _pix2sp(np.asarray(robot_path, dtype=np.int64), sp_map)

    def relaxed_set(path_sppx: List[int]) -> Set[int]:
        out: Set[int] = set()
        for rid in path_sppx:
            key = str(rid)
            if key not in region_lbl:
                continue
            lab = region_lbl[key]
            if lab == INDICES["sidewalk"]:
                continue
            if lab in (INDICES["building"], INDICES["water"]):
                continue
            out.add(rid)
        return out

    demo_set = relaxed_set(demo_sppx)
    robot_set = relaxed_set(robot_sppx)

    intersection = len(demo_set & robot_set)
    union = len(demo_set | robot_set)
    return intersection / union if union > 0 else 1.0


def _list_traj_files(log_dir: str) -> List[str]:
    if not os.path.isdir(log_dir):
        return []
    return sorted(glob.glob(os.path.join(log_dir, "*_traj.txt")))


def _apply_augmentation(
    sem_map: np.ndarray,
    sp_map: np.ndarray,
    region_lbl: Dict[str, int],
    aug_type: Optional[str],
    aug_detail,
) -> None:
    """Apply an augmentation (in place) to ``sem_map`` and ``region_lbl``.

    Schema dispatch is shared with the training loader and ``run_humanlike.py``
    via ``_common.aug_schema.iter_aug_changes`` — sampling-stage (list) and
    redraw-stage (dict) records are handled uniformly.
    """
    for rid, new_label in iter_aug_changes(aug_type, aug_detail):
        sem_map[sp_map == rid] = new_label
        region_lbl[str(rid)] = new_label


def run_all_metrics(
    job_base_dir: str,
    semantic_root: str,
    split_final_file: str,
    log_dirs: List[str],
    visualize: bool = False,
) -> None:
    """Compute and print mean Fréchet, IoU, DTW per log directory.

    Args:
        job_base_dir: directory containing the per-job ``{idx:03d}.json`` files.
        semantic_root: root containing ``segmented_1000_processed/`` artifacts
            referenced by each job (semantic .npy, superpixel .npy, region_lbl JSON).
        split_final_file: dataset split definition JSON (with ``"test"`` key).
        log_dirs: planner log directories to evaluate.
    """
    with open(split_final_file, "r") as f:
        split_final = json.load(f)
    test_set = split_final["test"]

    for log_dir in log_dirs:
        normalized_frechet_distances: List[float] = []
        relaxation_ious: List[float] = []
        normalized_dtws: List[float] = []
        traj_files = _list_traj_files(log_dir)

        for traj_file in tqdm(traj_files, desc=os.path.basename(log_dir)):
            idx = int(os.path.basename(traj_file).split("_")[0])
            json_file = os.path.join(job_base_dir, f"{idx:03d}.json")

            if not os.path.isfile(json_file):
                print(f"Warning: JSON file {json_file} not found for {traj_file}.")
                continue
            with open(json_file, "r") as f:
                json_data = json.load(f)
            if json_data["map_name"][:-4] not in test_set:
                continue

            demo_path = recover_demonstration_path(
                json_file, tol=3, use_last=True, on_miss="error"
            ).astype(np.float64)
            robot_path = text_to_traj(traj_file).astype(np.float64)

            normalized_frechet_distances.append(frechet_distance(robot_path, demo_path))
            normalized_dtws.append(dtw_distance(robot_path, demo_path))

            map_name = json_data["map_name"][:-4]
            sem_map = np.load(os.path.join(semantic_root, f"{map_name}.npy"))
            sp_map = np.load(os.path.join(semantic_root, "map", f"{map_name}.npy"))
            with open(os.path.join(semantic_root, "region_lbl", f"{map_name}.json"), "r") as f:
                region_lbl = json.load(f)

            _apply_augmentation(
                sem_map, sp_map, region_lbl,
                json_data.get("prev_aug_type"), json_data.get("prev_aug_detail"),
            )
            _apply_augmentation(
                sem_map, sp_map, region_lbl,
                json_data.get("aug_type"), json_data.get("aug_detail"),
            )

            relaxation_ious.append(relaxation_iou(demo_path, robot_path, sp_map, region_lbl))

        mean_fd = float(np.mean(normalized_frechet_distances)) if normalized_frechet_distances else 0.0
        mean_iou = float(np.mean(relaxation_ious)) if relaxation_ious else 0.0
        mean_dtw = float(np.mean(normalized_dtws)) if normalized_dtws else 0.0
        print(f"Log dir: {log_dir}")
        print(f"  Mean Normalized Frechet Distance: {mean_fd:.4f}")
        print(f"  Mean Relaxation IoU:              {mean_iou:.4f}")
        print(f"  Mean Normalized DTW:              {mean_dtw:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute human-likeness metrics for planner logs.")
    parser.add_argument("--job_base_dir", required=True,
                        help="Directory containing {idx:03d}.json job metadata files.")
    parser.add_argument("--semantic_root", required=True,
                        help="Root directory of segmented_1000_processed artifacts.")
    parser.add_argument("--split_final_file", required=True,
                        help="JSON with dataset split (must define 'test').")
    parser.add_argument("--log_dirs", nargs="+", required=True,
                        help="One or more planner log directories.")
    args = parser.parse_args()
    run_all_metrics(args.job_base_dir, args.semantic_root, args.split_final_file, args.log_dirs)
