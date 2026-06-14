"""Quantitative evaluation driver.

Replays each start-goal pair from a metadata file against the SuReNav planner
inside a minimal grid-world environment. Trajectories are saved as
``{idx}_traj.txt`` (one ``y\\tx`` waypoint per line) under the chosen output
directory; metrics are computed afterwards by
:mod:`eval.metrics.quantitative`.

Usage:
    python -m eval.run_quantitative \\
        --checkpoint_dir <CKPT_DIR> \\
        --prior_sem ... --true_sem ... --sp_map ... \\
        --region_lbl_json ... --adjacency_json ... \\
        --start_goal_file ... --output_dir <LOG_DIR>

``--cfg_path`` and ``--graphgps_path`` default to the in-repo
``model/configs/constrelax.yaml`` and ``model/``.
"""

import argparse
import os
import sys
import time

import numpy as np

from eval.runtime import (
    PlannerWorkerNavMap,
    SimpleGridWorld,
    astar_on_navmap,
)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_GRAPHGPS_PATH = os.path.join(_REPO_ROOT, "model")
_DEFAULT_CFG_PATH = os.path.join(_REPO_ROOT, "model", "configs", "constrelax.yaml")


def _build_planner(args):
    from eval.planners.surenav_planner import SureNavPlanner
    return SureNavPlanner(
        cfg_path=args.cfg_path,
        sem_map_path=args.prior_sem,
        sp_map_path=args.sp_map,
        region_lbl_json=args.region_lbl_json,
        adjacency_json=args.adjacency_json,
        mpp=args.mpp, z_fixed=0.6,
        crop_margin=args.crop_margin,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_epoch=args.checkpoint_epoch,
    )


def _run(args, env: SimpleGridWorld, planner, start_goal_lines, output_dir: str):
    worker = PlannerWorkerNavMap(planner)
    try:
        for it, line in enumerate(start_goal_lines, start=1):
            if args.start_iter > 0 and it < args.start_iter:
                continue
            if args.end_iter > 0 and it > args.end_iter:
                continue
            out_file = os.path.join(output_dir, f"{it}_traj.txt")
            if os.path.exists(out_file):
                print(f"[INFO] iter {it} already done.")
                continue

            sx, sy, gx, gy = map(int, line.strip().split(","))
            print(f"[INFO] iter {it}: start=({sy},{sx}), goal=({gy},{gx})")

            obs, _ = env.reset(seed=args.seed, agent_yx=(sy, sx), goal_yx=(gy, gx))
            planner.init_sg(start=(sy, sx), goal=(gy, gx))
            worker.clear_cache()

            nav_map, _ = planner.navmap_plan(
                observation=obs,
                center_pos=(int(env.agent_yx[0]), int(env.agent_yx[1])),
            )
            curr_path = astar_on_navmap(nav_map, tuple(env.agent_yx), tuple(env.goal_yx))

            next_replan_t = time.perf_counter() + args.replan_s
            trajectory = []
            try:
                while True:
                    now = time.perf_counter()
                    if now >= next_replan_t:
                        observation = env._get_observation()
                        center_pos = (int(env.agent_yx[0]), int(env.agent_yx[1]))
                        goal_pos = (int(env.goal_yx[0]), int(env.goal_yx[1]))
                        worker.submit(observation, center_pos, goal_pos)
                        next_replan_t = now + args.replan_s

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
                    env.render(path_yx=curr_path, fps=args.fps)

                    if terminated:
                        print(f"[INFO] iter {it}: reached goal.")
                        with open(out_file, "w") as f:
                            for (px, py) in trajectory:
                                f.write(f"{px}\t{py}\n")
                        break
            finally:
                worker.wait_idle()
                env.close()
                planner.reset()
    finally:
        worker.stop()


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cfg_path", type=str, default=_DEFAULT_CFG_PATH,
                    help=f"GraphGPS YAML (default: {_DEFAULT_CFG_PATH}).")
    ap.add_argument("--checkpoint_dir", type=str, default=None,
                    help="Pretrained GraphGPS checkpoint dir (overrides cfg.pretrained.dir).")
    ap.add_argument("--checkpoint_epoch", type=int, default=449,
                    help="Epoch suffix to load from the checkpoint dir.")
    ap.add_argument("--graphgps_path", type=str, default=_DEFAULT_GRAPHGPS_PATH,
                    help=f"Directory containing the `graphgps` package (default: {_DEFAULT_GRAPHGPS_PATH}).")

    ap.add_argument("--prior_sem", required=True, help="Prior semantic .npy")
    ap.add_argument("--true_sem", required=True, help="Ground-truth semantic .npy (env observations)")
    ap.add_argument("--sp_map", required=True, help="Initial superpixel .npy")
    ap.add_argument("--region_lbl_json", required=True)
    ap.add_argument("--adjacency_json", required=True)
    ap.add_argument("--start_goal_file", required=True,
                    help="Comma-separated sx,sy,gx,gy per line.")
    ap.add_argument("--output_dir", required=True, help="Where to write {idx}_traj.txt files.")

    ap.add_argument("--mpp", type=float, default=0.20)
    ap.add_argument("--obs_range", type=int, default=301)
    ap.add_argument("--replan_s", type=float, default=1.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--win_w", type=int, default=1100)
    ap.add_argument("--win_h", type=int, default=1100)
    ap.add_argument("--crop_margin", type=int, default=800,
                    help="Region-map crop margin around start/goal (px).")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--start_iter", type=int, default=0)
    ap.add_argument("--end_iter", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()

    if args.graphgps_path and args.graphgps_path not in sys.path:
        sys.path.insert(0, args.graphgps_path)

    sem = np.load(args.true_sem)
    sp_map = np.load(args.sp_map) if args.sp_map else None

    render_mode = None if args.headless else "human"
    env = SimpleGridWorld(
        semantic_map=sem, sp_map=sp_map, obs_range=args.obs_range,
        render_mode=render_mode, win_w=args.win_w, win_h=args.win_h,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"[INFO] Log dir: {args.output_dir}")

    planner = _build_planner(args)

    with open(args.start_goal_file, "r") as f:
        start_goal_lines = f.readlines()

    _run(args, env, planner, start_goal_lines, args.output_dir)


if __name__ == "__main__":
    main()
