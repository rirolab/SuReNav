"""Human-likeness evaluation driver.

Replays each ``{idx:03d}.json`` job under a fresh SuReNav planner + environment
instance (``MapManagerFromFile`` mode — per-job isolation, no reset). The
trajectories are written to ``{output_dir}/{idx}_traj.txt`` and then evaluated
by :mod:`eval.metrics.humanlikeness` (Fréchet, IoU, DTW).

Each job JSON encodes:
    map_name, prev_start, start, goal,
    prev_aug_type, prev_aug_detail, aug_type, aug_detail

The augmentations encoded in the job are applied to reconstruct the
semi-static environment:
    sem_map  ← prior + prev-augmentation  (the map the planner is given)
    true_sem ← sem_map  + current-augmentation  (env observations)

Usage:
    python -m eval.run_humanlike \\
        --checkpoint_dir <CKPT_DIR> \\
        --jobs_dir <JOBS_DIR> --semantic_root <SEM_ROOT> \\
        --output_dir <LOG_DIR>

``--cfg_path`` and ``--graphgps_path`` default to the in-repo
``model/configs/constrelax.yaml`` and ``model/``.
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

from _common.aug_schema import iter_aug_changes
from _common.labels import INDICES
from eval.runtime import (
    PlannerWorkerNavMap,
    SimpleGridWorld,
    astar_on_navmap,
)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_GRAPHGPS_PATH = os.path.join(_REPO_ROOT, "model")
_DEFAULT_CFG_PATH = os.path.join(_REPO_ROOT, "model", "configs", "constrelax.yaml")


def _apply_prev_augmentation(
    sem_map: np.ndarray,
    sp_map: np.ndarray,
    region_lbl: Dict[str, int],
    prev_aug_type,
    prev_aug_detail,
) -> None:
    """Mutate the planner's prior ``sem_map`` and ``region_lbl`` in place.

    Schema dispatch shared via ``_common.aug_schema.iter_aug_changes``.
    """
    for rid, new_label in iter_aug_changes(prev_aug_type, prev_aug_detail):
        sem_map[sp_map == rid] = new_label
        region_lbl[str(rid)] = new_label


def _apply_current_augmentation(
    true_sem_map: np.ndarray,
    sp_map: np.ndarray,
    aug_type,
    aug_detail,
) -> None:
    """Mutate the env's observation map with the current augmentation only.

    Deliberately leaves ``region_lbl`` untouched — the planner's graph features
    reflect the prior state, while the robot encounters the new perturbation
    only via the env observations.
    """
    for rid, new_label in iter_aug_changes(aug_type, aug_detail):
        true_sem_map[sp_map == rid] = new_label


def _build_planner(
    args,
    sem_map: np.ndarray,
    sp_map: np.ndarray,
    region_lbl: dict,
    adjacency: dict,
):
    """Build a per-job SuReNav planner using ``MapManagerFromFile``."""
    from eval.planners.surenav_planner import SureNavPlanner
    return SureNavPlanner(
        cfg_path=args.cfg_path,
        sem_map_path="memory",
        sp_map_path="memory",
        region_lbl_json=None,
        adjacency_json=None,
        mpp=args.mpp, z_fixed=0.6,
        crop_margin=args.crop_margin,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_epoch=args.checkpoint_epoch,
        load_from_file=True,
        sem_map=sem_map,
        sp_map=sp_map,
        region_lbl=region_lbl,
        adjacency=adjacency,
    )


def _run_job(
    env: SimpleGridWorld, planner, out_file: str,
    start_yx: Tuple[int, int], goal_yx: Tuple[int, int],
    replan_s: float, seed: int, fps: int,
) -> None:
    worker = PlannerWorkerNavMap(planner)
    trajectory: List[Tuple[int, int]] = []
    try:
        obs, _ = env.reset(seed=seed, agent_yx=start_yx, goal_yx=goal_yx)
        planner.init_sg(start=start_yx, goal=goal_yx)
        worker.clear_cache()

        nav_map, _ = planner.navmap_plan(
            observation=obs,
            center_pos=(int(env.agent_yx[0]), int(env.agent_yx[1])),
        )
        curr_path = astar_on_navmap(nav_map, tuple(env.agent_yx), tuple(env.goal_yx))
        next_replan_t = time.perf_counter() + replan_s

        try:
            while True:
                now = time.perf_counter()
                if now >= next_replan_t:
                    observation = env._get_observation()
                    center_pos = (int(env.agent_yx[0]), int(env.agent_yx[1]))
                    goal_pos = (int(env.goal_yx[0]), int(env.goal_yx[1]))
                    worker.submit(observation, center_pos, goal_pos)
                    next_replan_t = now + replan_s

                new_nav, _ = worker.get_latest_navmap_or()
                if new_nav is not None:
                    nav_map = new_nav

                nav_for_astar = nav_map.copy() if nav_map is not None else None
                if nav_for_astar is not None:
                    cur_region = planner.map_manager.region_map[
                        int(env.agent_yx[0]), int(env.agent_yx[1])
                    ]
                    nav_for_astar[planner.map_manager.region_map == cur_region] = 1.0

                curr_path = (
                    astar_on_navmap(nav_for_astar, tuple(env.agent_yx), tuple(env.goal_yx))
                    if nav_for_astar is not None
                    else np.empty((0, 2), np.int32)
                )

                if len(curr_path) >= 2:
                    next_y, next_x = curr_path[1]
                    ay, ax = int(env.agent_yx[0]), int(env.agent_yx[1])
                    dy = int(np.sign(next_y - ay))
                    dx = int(np.sign(next_x - ax))
                    if abs(dy) >= abs(dx):
                        action = 1 if dy < 0 else 3
                    else:
                        action = 2 if dx > 0 else 4
                else:
                    action = 0

                obs, _, terminated, _, _ = env.step(action)
                trajectory.append((int(env.agent_yx[1]), int(env.agent_yx[0])))
                env.render(path_yx=curr_path, fps=fps)
                if terminated:
                    with open(out_file, "w") as f:
                        for (px, py) in trajectory:
                            f.write(f"{px}\t{py}\n")
                    return
        finally:
            worker.wait_idle()
            env.close()
    finally:
        worker.stop()


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cfg_path", type=str, default=_DEFAULT_CFG_PATH,
                    help=f"GraphGPS YAML (default: {_DEFAULT_CFG_PATH}).")
    ap.add_argument("--checkpoint_dir", type=str, default=None,
                    help="Pretrained GraphGPS checkpoint dir (overrides cfg.pretrained.dir).")
    ap.add_argument("--checkpoint_epoch", type=int, default=449)
    ap.add_argument("--graphgps_path", type=str, default=_DEFAULT_GRAPHGPS_PATH,
                    help=f"Directory containing the `graphgps` package (default: {_DEFAULT_GRAPHGPS_PATH}).")

    ap.add_argument("--jobs_dir", required=True,
                    help="Directory containing {idx:03d}.json job metadata files.")
    ap.add_argument("--semantic_root", required=True,
                    help="Root containing the per-map .npy / .json artifacts.")
    ap.add_argument("--output_dir", required=True,
                    help="Where to write {idx}_traj.txt files.")

    ap.add_argument("--mpp", type=float, default=0.20)
    ap.add_argument("--obs_range", type=int, default=301)
    ap.add_argument("--replan_s", type=float, default=1.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--win_w", type=int, default=900)
    ap.add_argument("--win_h", type=int, default=900)
    ap.add_argument("--crop_margin", type=int, default=800)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--start_iter", type=int, default=1)
    ap.add_argument("--end_iter", type=int, default=200)
    return ap.parse_args()


def main():
    args = parse_args()
    if args.graphgps_path and args.graphgps_path not in sys.path:
        sys.path.insert(0, args.graphgps_path)

    os.makedirs(args.output_dir, exist_ok=True)

    for it in range(args.start_iter, args.end_iter + 1):
        out_file = os.path.join(args.output_dir, f"{it}_traj.txt")
        if os.path.exists(out_file):
            print(f"[INFO] iter {it}: already done.")
            continue

        job_path = os.path.join(args.jobs_dir, f"{it:03d}.json")
        if not os.path.isfile(job_path):
            continue
        with open(job_path, "r") as f:
            data = json.load(f)

        start_yx = data["prev_start"][::-1]
        goal_yx = data["goal"][::-1]
        mapname = data["map_name"][:-4]

        sem_map = np.load(os.path.join(args.semantic_root, f"{mapname}.npy"))
        sp_map = np.load(os.path.join(args.semantic_root, "map", f"{mapname}.npy"))
        with open(os.path.join(args.semantic_root, "region_lbl", f"{mapname}.json"), "r") as f:
            region_lbl = json.load(f)
        with open(os.path.join(args.semantic_root, "adjacency", f"{mapname}.json"), "r") as f:
            adjacency = json.load(f)

        _apply_prev_augmentation(
            sem_map, sp_map, region_lbl,
            data.get("prev_aug_type"), data.get("prev_aug_detail"),
        )

        true_sem_map = sem_map.copy()
        _apply_current_augmentation(
            true_sem_map, sp_map,
            data.get("aug_type"), data.get("aug_detail"),
        )

        render_mode = None if args.headless else "human"
        try:
            env = SimpleGridWorld(
                semantic_map=true_sem_map, sp_map=sp_map, obs_range=args.obs_range,
                render_mode=render_mode, win_w=args.win_w, win_h=args.win_h,
            )
        except Exception as e:
            print(f"[ERROR] env build failed for map '{mapname}': {e}")
            continue

        try:
            planner = _build_planner(args, sem_map, sp_map, region_lbl, adjacency)
        except Exception as e:
            print(f"[ERROR] planner init failed for map '{mapname}': {e}")
            try:
                env.close()
            except Exception:
                pass
            continue

        print(f"[INFO] iter={it}, map={mapname}")
        try:
            _run_job(env, planner, out_file, tuple(start_yx), tuple(goal_yx),
                     replan_s=args.replan_s, seed=args.seed, fps=args.fps)
        finally:
            try:
                env.close()
            except Exception:
                pass
            del planner

    print("[DONE] All jobs processed.")


if __name__ == "__main__":
    main()
