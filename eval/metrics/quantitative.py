"""Quantitative trajectory metrics (paper §VI-A).

Implements the metrics reported in Figure 4 and Table I:

- :func:`success_rate` — fraction of episodes whose trajectory reaches the goal
  (within ``tol_px``) without entering any hard-constrained region.
- :func:`spl` — Success weighted by Path Length (efficiency).
- :func:`total_risk` — cumulative per-pixel risk along the trajectory, with each
  label's unit risk taken from :data:`AVERAGE_SEMANTIC_RISK` (mean of three LLM
  scorings: GPT, Gemini, Claude).

Auxiliary metrics (kept for analysis): :func:`risk_per_meter`,
:func:`cvar_of_risk_per_meter`, :func:`violation_length`,
:func:`label_distance_per_episode`.
"""

import argparse
import glob
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from _common.labels import HARD_LABELS, INDICES, LABEL_NAMES as INVERSE_INDICES

SEMANTIC_RISK_GPT = {
    INDICES["sidewalk"]:      0.00,
    INDICES["crossing"]:      0.37,
    INDICES["terrain_grass"]: 0.47,
    INDICES["parking"]:       0.61,
    INDICES["road_weak"]:     0.70,
    INDICES["terrain_rough"]: 0.72,
    INDICES["road"]:          1.00,
}

SEMANTIC_RISK_GEMINI = {
    INDICES["sidewalk"]:      0.00,
    INDICES["crossing"]:      0.10,
    INDICES["terrain_grass"]: 0.20,
    INDICES["road_weak"]:     0.40,
    INDICES["parking"]:       0.60,
    INDICES["terrain_rough"]: 0.70,
    INDICES["road"]:          0.90,
}

SEMANTIC_RISK_CLAUDE = {
    INDICES["sidewalk"]:      0.00,
    INDICES["crossing"]:      0.10,
    INDICES["terrain_grass"]: 0.60,
    INDICES["parking"]:       0.30,
    INDICES["road_weak"]:     0.40,
    INDICES["terrain_rough"]: 0.80,
    INDICES["road"]:          1.00,
}

AVERAGE_SEMANTIC_RISK = {
    label: (SEMANTIC_RISK_GPT[label] + SEMANTIC_RISK_GEMINI[label] + SEMANTIC_RISK_CLAUDE[label]) / 3
    for label in SEMANTIC_RISK_GPT
}


def get_start_goal(start_goal_file: str) -> Dict[int, Tuple[int, int, int, int]]:
    """Load (sy, sx, gy, gx) tuples keyed by 1-based iteration index from a CSV-like text file."""
    s_g: Dict[int, Tuple[int, int, int, int]] = {}
    with open(start_goal_file, "r") as f:
        for it, line in enumerate(f, start=1):
            sy, sx, gy, gx = map(int, line.strip().split(","))
            s_g[it] = (sy, sx, gy, gx)
    return s_g


def _list_traj_files(log_dir: str) -> List[str]:
    if not os.path.isdir(log_dir):
        return []
    return sorted(glob.glob(os.path.join(log_dir, "*_traj.txt")))


def validate_path(log_dir: str, *, margin: int = 155, side: int = 5000) -> None:
    """Sanity-check trajectories: every waypoint must lie within ``[margin, side-margin)``."""
    logs = _list_traj_files(log_dir)
    if not logs:
        print(f"[VAL] {log_dir}: no trajectories")
        return
    for log in logs:
        with open(log, "r") as f:
            pts = [tuple(map(int, ln.strip().split())) for ln in f.readlines()]
        for (y, x) in pts:
            if y < margin or y >= side - margin or x < margin or x >= side - margin:
                print(f"[VAL] {log}: invalid point ({y}, {x})")
                break


def success_rate(
    start_goal: Dict[int, Tuple[int, int, int, int]],
    log_dir: str,
    tol_px: float = 3 / 0.2,
    semantic_map: Optional[np.ndarray] = None,
    hard_labels: Optional[set] = None,
) -> Optional[Tuple[float, List[int]]]:
    """Paper §VI-A SR.

    An episode is counted as a success iff:
    1. The trajectory ends within ``tol_px`` of the goal, **and**
    2. No waypoint along the trajectory falls inside a hard-constrained label
       (when ``semantic_map`` is supplied).

    If ``semantic_map`` is ``None`` the hard-region check is skipped and the
    function reduces to a goal-proximity test (legacy behavior — a warning is
    printed).

    Args:
        start_goal: ``{idx: (sy, sx, gy, gx)}`` from :func:`get_start_goal`.
        log_dir: directory containing ``*_traj.txt`` files.
        tol_px: goal tolerance in pixels (default ``3 / 0.2 == 15`` ≈ 3 m at
            0.2 m/px).
        semantic_map: (H, W) int array. When provided, every waypoint is
            checked against ``hard_labels``.
        hard_labels: set of label IDs to treat as hard. Defaults to
            ``{building, water}`` — matches the planner-side enforcement in
            :class:`SureNavPlanner`.

    Returns:
        ``(rate_percent, per_episode_success_flags)``.
    """
    logs = _list_traj_files(log_dir)
    if not logs:
        print(f"[SR] {log_dir}: no trajectories")
        return None
    if semantic_map is None:
        print(f"[SR] {log_dir}: WARNING — no semantic_map; skipping hard-region check.")
    if hard_labels is None:
        hard_labels = HARD_LABELS
    hard_labels_set = set(int(v) for v in hard_labels)

    success: List[int] = []
    succ, total = 0, 0
    for log in logs:
        idx = int(os.path.basename(log).split("_")[0])
        sy, sx, gy, gx = start_goal[idx]
        with open(log, "r") as f:
            lines = f.readlines()
        start_y, start_x = map(int, lines[0].split())
        goal_y, goal_x = map(int, lines[-1].split())
        if math.hypot(start_x - sx, start_y - sy) >= tol_px:
            print(
                f"[SR] {log}: WARNING — start mismatch "
                f"(log: ({start_x},{start_y}), expected: ({sx},{sy}), "
                f"tol: {tol_px:.1f}). Marking episode {idx} as failure."
            )
            success.append(0)
            total += 1
            continue
        dist = math.hypot(goal_x - gx, goal_y - gy)
        reached_goal = dist < tol_px

        entered_hard = False
        if reached_goal and semantic_map is not None:
            for line in lines:
                real_x, real_y = map(int, line.split())
                if not (0 <= real_y < semantic_map.shape[0]
                        and 0 <= real_x < semantic_map.shape[1]):
                    continue
                if int(semantic_map[real_y, real_x]) in hard_labels_set:
                    entered_hard = True
                    break

        if reached_goal and not entered_hard:
            succ += 1
            success.append(1)
        else:
            success.append(0)
        total += 1
    rate = 100.0 * succ / total
    return rate, success


def spl(
    start_goal: Dict[int, Tuple[int, int, int, int]],
    log_dir: str,
    tol_px: float = 3 / 0.2,
) -> Optional[float]:
    """Paper §VI-A SPL: Success weighted by Path Length (efficiency).

    Per-episode success is determined internally by goal proximity — the
    function does not consult an external ``success`` array.
    """
    logs = _list_traj_files(log_dir)
    if not logs:
        print(f"[SPL] {log_dir}: no trajectories")
        return None
    total_SPL, total_cases = 0.0, 0
    for log in logs:
        idx = int(os.path.basename(log).split("_")[0])
        sy, sx, gy, gx = start_goal[idx]
        with open(log, "r") as f:
            lines = f.readlines()
        goal_y, goal_x = map(int, lines[-1].split())
        dist_to_goal = math.hypot(goal_x - gx, goal_y - gy)
        optimal = math.hypot(sx - gx, sy - gy)
        path_len = 0.0
        for i in range(1, len(lines)):
            y1, x1 = map(int, lines[i - 1].split())
            y2, x2 = map(int, lines[i].split())
            path_len += math.hypot(x2 - x1, y2 - y1)
        if dist_to_goal < tol_px:
            total_SPL += optimal / max(path_len, optimal)
        total_cases += 1
    return (total_SPL / total_cases) if total_cases > 0 else 0.0


def total_risk(
    semantic_map: np.ndarray,
    log_dir: str,
    success: Optional[List[int]] = None,
    pixel_size: float = 1.0,
) -> Optional[Dict[str, object]]:
    """Paper §VI-A Total Risk.

    Cumulative per-pixel risk along each trajectory:
    :math:`\\mathrm{TR} = \\sum_t \\mathrm{risk}(\\mathrm{label}(p_t)) \\cdot \\|\\Delta p_t\\|`,
    using :data:`AVERAGE_SEMANTIC_RISK` as the unit risk table. Sidewalk is
    risk 0; unmapped labels are treated as risk 1.

    Returns dict with ``total``, ``mean``, ``per_traj``, ``per_label_sum``.
    """
    logs = _list_traj_files(log_dir)
    if not logs:
        print(f"[TR] {log_dir}: no trajectories")
        return None

    per_traj: List[float] = []
    label_breakdown = {k: 0.0 for k in INDICES.values()}

    for i, log in enumerate(logs):
        if success is not None and i < len(success) and success[i] == 0:
            continue
        with open(log, "r") as f:
            pts = [tuple(map(int, ln.strip().split())) for ln in f]
        if len(pts) < 2:
            continue
        traj_total = 0.0
        for (y1, x1), (y2, x2) in zip(pts[:-1], pts[1:]):
            step = math.hypot(x2 - x1, y2 - y1) * pixel_size
            if step == 0:
                continue
            lab = int(semantic_map[x2, y2])
            r = 0.0 if lab == INDICES["sidewalk"] else AVERAGE_SEMANTIC_RISK.get(lab, 1.0)
            traj_total += r * step
            if lab != INDICES["sidewalk"]:
                label_breakdown[lab] = label_breakdown.get(lab, 0.0) + (r * step)
        per_traj.append(traj_total)

    total = float(np.sum(per_traj)) if per_traj else 0.0
    mean = float(np.mean(per_traj)) if per_traj else 0.0
    return {"total": total, "mean": mean, "per_traj": per_traj, "per_label_sum": label_breakdown}


def risk_per_meter(
    semantic_map: np.ndarray,
    log_dir: str,
    success: Optional[List[int]] = None,
) -> Optional[float]:
    """Length-weighted mean per-pixel risk per trajectory, averaged across episodes."""
    logs = _list_traj_files(log_dir)
    if not logs:
        print(f"[RPM] {log_dir}: no trajectories")
        return None
    rpms: List[float] = []
    for i, log in enumerate(logs):
        if success is not None and i < len(success) and success[i] == 0:
            continue
        with open(log, "r") as f:
            pts = [tuple(map(int, ln.strip().split())) for ln in f]
        if len(pts) < 2:
            continue
        total_len = 0.0
        risk_len = 0.0
        for (y1, x1), (y2, x2) in zip(pts[:-1], pts[1:]):
            step = math.hypot(x2 - x1, y2 - y1)
            if step == 0:
                continue
            lab = int(semantic_map[x2, y2])
            r = 0.0 if lab == INDICES["sidewalk"] else AVERAGE_SEMANTIC_RISK.get(lab, 1.0)
            total_len += step
            risk_len += r * step
        if total_len > 0:
            rpms.append(risk_len / total_len)
    return float(np.mean(rpms)) if rpms else 0.0


def cvar_of_risk_per_meter(
    semantic_map: np.ndarray,
    log_dir: str,
    success: Optional[List[int]] = None,
    alpha: float = 0.95,
) -> Optional[float]:
    """CVaR_α (tail mean) of per-trajectory risk_per_meter values."""
    logs = _list_traj_files(log_dir)
    if not logs:
        print(f"[CVaR] {log_dir}: no trajectories")
        return None
    rpms: List[float] = []
    for i, log in enumerate(logs):
        if success is not None and i < len(success) and success[i] == 0:
            continue
        with open(log, "r") as f:
            pts = [tuple(map(int, ln.strip().split())) for ln in f]
        if len(pts) < 2:
            continue
        total_len = 0.0
        risk_len = 0.0
        for (y1, x1), (y2, x2) in zip(pts[:-1], pts[1:]):
            step = math.hypot(x2 - x1, y2 - y1)
            if step == 0:
                continue
            lab = int(semantic_map[x2, y2])
            r = 0.0 if lab == INDICES["sidewalk"] else AVERAGE_SEMANTIC_RISK.get(lab, 1.0)
            total_len += step
            risk_len += r * step
        if total_len > 0:
            rpms.append(risk_len / total_len)
    if not rpms:
        return 0.0
    rpms_arr = np.array(rpms)
    var_th = np.percentile(rpms_arr, alpha * 100.0)
    return float(np.mean(rpms_arr[rpms_arr >= var_th])) if np.any(rpms_arr >= var_th) else float(var_th)


def violation_length(
    semantic_map: np.ndarray,
    log_dir: str,
    success: Optional[List[int]] = None,
    pixel_size: float = 1.0,
) -> Optional[Dict[str, object]]:
    """Unweighted cumulative non-sidewalk distance per trajectory."""
    logs = _list_traj_files(log_dir)
    if not logs:
        print(f"[V-LEN] {log_dir}: no trajectories")
        return None

    per_traj: List[float] = []
    label_breakdown = {k: 0.0 for k in INDICES.values()}

    for i, log in enumerate(logs):
        if success is not None and i < len(success) and success[i] == 0:
            continue
        with open(log, "r") as f:
            pts = [tuple(map(int, ln.strip().split())) for ln in f]
        if len(pts) < 2:
            continue
        viol_len = 0.0
        for (y1, x1), (y2, x2) in zip(pts[:-1], pts[1:]):
            step = math.hypot(x2 - x1, y2 - y1) * pixel_size
            if step == 0:
                continue
            lab = int(semantic_map[x2, y2])
            if lab != INDICES["sidewalk"]:
                viol_len += step
                label_breakdown[lab] = label_breakdown.get(lab, 0.0) + step
        per_traj.append(viol_len)

    total = float(np.sum(per_traj)) if per_traj else 0.0
    mean = float(np.mean(per_traj)) if per_traj else 0.0
    return {"total": total, "mean": mean, "per_traj": per_traj, "per_label_sum": label_breakdown}


def label_distance_per_episode(
    semantic_map: np.ndarray,
    log_dir: str,
    success: Optional[List[int]] = None,
    pixel_size: float = 1.0,
    include_sidewalk: bool = True,
) -> Optional[Dict[str, object]]:
    """Mean per-label traversed distance per episode."""
    logs = _list_traj_files(log_dir)
    if not logs:
        print(f"[LBL-DIST] {log_dir}: no trajectories")
        return None

    label_total = {idx: 0.0 for idx in INDICES.values()}
    per_traj_list: List[Dict[int, float]] = []
    counted_episodes = 0

    for i, log in enumerate(logs):
        if success is not None and i < len(success) and success[i] == 0:
            continue
        with open(log, "r") as f:
            pts = [tuple(map(int, ln.strip().split())) for ln in f]
        if len(pts) < 2:
            continue

        counted_episodes += 1
        label_this = {idx: 0.0 for idx in INDICES.values()}

        for (y1, x1), (y2, x2) in zip(pts[:-1], pts[1:]):
            step = math.hypot(x2 - x1, y2 - y1) * pixel_size
            if step == 0:
                continue
            lab = int(semantic_map[x2, y2])
            if include_sidewalk or lab != INDICES["sidewalk"]:
                label_this[lab] += step
                label_total[lab] += step
            if lab == INDICES["building"]:
                print(f"Warning: 'building' label encountered at ({x2}, {y2}) in {log}.")

        per_traj_list.append(label_this)

    if counted_episodes == 0:
        return {
            "episodes": 0,
            "mean_per_label": {idx: 0.0 for idx in INDICES.values()},
            "per_traj": per_traj_list,
        }

    mean_per_label = {idx: label_total[idx] / counted_episodes for idx in INDICES.values()}
    return {
        "episodes": counted_episodes,
        "mean_per_label": mean_per_label,
        "per_traj": per_traj_list,
    }


def visualize_trajectory(semantic_map: np.ndarray, log_dir: str) -> None:
    """Render each ``*_traj.txt`` overlaid on the semantic map as ``*_traj_vis.png``."""
    import cv2

    from _common.visualize import color_grid_fast

    rgb = color_grid_fast(semantic_map)
    traj_files = sorted(glob.glob(os.path.join(log_dir, "*_traj.txt")))
    for traj_path in traj_files:
        rgb_map = rgb.copy()
        out_path = traj_path.replace("_traj.txt", "_traj_vis.png")
        with open(traj_path, "r") as f:
            traj = [tuple(map(int, ln.strip().split())) for ln in f]
        for (y, x) in traj:
            if 0 <= y < rgb_map.shape[0] and 0 <= x < rgb_map.shape[1]:
                if semantic_map[x, y] == INDICES["sidewalk"]:
                    rgb_map[x, y] = [0, 255, 255]
                else:
                    rgb_map[x, y] = [255, 0, 0]
        traj_arr = np.array(traj)
        x0 = max(0, traj_arr[:, 0].min() - 50)
        x1 = min(rgb_map.shape[1] - 1, traj_arr[:, 0].max() + 50)
        y0 = max(0, traj_arr[:, 1].min() - 50)
        y1 = min(rgb_map.shape[0] - 1, traj_arr[:, 1].max() + 50)
        rgb_map = rgb_map[y0:y1, x0:x1]
        bgr = cv2.cvtColor(rgb_map, cv2.COLOR_RGB2BGR)
        cv2.imwrite(out_path, bgr)


def run_all_metrics(
    map_name: str,
    semantic_map_path: str,
    start_goal_file: str,
    log_dirs: List[str],
    alpha: float = 0.95,
    pixel_size: float = 0.2,
) -> None:
    """Iterate over a list of log directories and print every metric for each."""
    start_goal = get_start_goal(start_goal_file)
    if not os.path.isfile(semantic_map_path):
        print(f"[SKIP] map not found: {semantic_map_path}")
        return
    sem = np.load(semantic_map_path)
    for log_dir in log_dirs:
        if not os.path.isdir(log_dir):
            print(f"[SKIP] log dir not found: {log_dir}")
            continue
        print(f"\n=== {log_dir} ===")
        sr_result = success_rate(start_goal, log_dir, semantic_map=sem)
        if sr_result is None:
            continue
        SR, success = sr_result
        SPL = spl(start_goal, log_dir)
        TR = total_risk(sem, log_dir, success=success, pixel_size=pixel_size)
        RPM = risk_per_meter(sem, log_dir, success=success)
        CVaR = cvar_of_risk_per_meter(sem, log_dir, success=success, alpha=alpha)
        VLen = violation_length(sem, log_dir, success=success, pixel_size=pixel_size)
        visualize_trajectory(sem, log_dir)
        print(
            f"SR: {SR:.2f}%, SPL: {SPL:.4f}, "
            f"TR(mean): {TR['mean']:.4f}, RPM: {RPM:.4f}, "
            f"CVaR@{alpha:.2f}: {CVaR:.4f}, VLen(mean): {VLen['mean']:.4f}"
        )
        LblDist = label_distance_per_episode(
            sem, log_dir, success=success, pixel_size=pixel_size, include_sidewalk=True
        )
        if LblDist is not None:
            label_str = ", ".join(
                f"{INVERSE_INDICES[idx]}:{LblDist['mean_per_label'][idx]:.2f}"
                for idx in sorted(INDICES.values())
            )
            print(f"LabelDist(m/ep): {label_str}  (N={LblDist['episodes']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate quantitative navigation metrics (SR, SPL, Total Risk, etc.)."
    )
    parser.add_argument("--map", required=True, help="Map name (used only for labeling output).")
    parser.add_argument("--sem_map", required=True, help="Path to the semantic .npy file.")
    parser.add_argument("--start_goal_file", required=True, help="Start/goal coordinate file.")
    parser.add_argument("--log_dirs", nargs="+", required=True, help="One or more log directories to evaluate.")
    parser.add_argument("--alpha", type=float, default=0.95, help="CVaR alpha (default: 0.95)")
    parser.add_argument("--pixel_size", type=float, default=0.2, help="Meters per pixel (default: 0.2)")
    args = parser.parse_args()
    run_all_metrics(
        args.map, args.sem_map, args.start_goal_file, args.log_dirs,
        alpha=args.alpha, pixel_size=args.pixel_size,
    )
