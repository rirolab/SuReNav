"""Interactive expert demonstration collection (paper §VI-A, 1,240 demos).

Given a 2D semantic map, the tool:

1. Samples a sidewalk-anchored start/goal pair under ``--sampling_mode``:
       - ``random``      — random sidewalk pair (10% restricted to sidewalk-only).
       - ``infeasible``  — sidewalk-only A* infeasible, traversable path exists.
       - ``inefficient`` — sidewalk-only path >1.5× traversable path
                           (optionally induced by a sidewalk-block aug).
       - ``mixed``       — uniformly cycles between the three above per sample.
   ``infeasible``/``inefficient``/``mixed`` require ``--region_map_dir``.
2. Opens a matplotlib canvas showing the RGB-colored map with the start
   (blue circle) and goal (red star) marked.
3. Lets the user draw a free-form trajectory with the mouse:
       - **Left-click + drag**: draw (Bresenham-interpolated between samples).
       - **Shift + LMB drag**: pan.
       - **Scroll**: zoom around the cursor.
       - **U / Backspace**: undo the last waypoint.
       - **R / Esc**: reject the sample.
       - **Enter / Return**: save the sample.
4. If ``--enable_augmentation`` (default), perturbs the map via
   :func:`data_processing.scenario_perturbation.augment_by_path` along the
   first trajectory, finds the reaction anchor (~20 m before the first
   perturbed cell) via :func:`find_anchor_simple`, and asks the user to redraw
   from that anchor to the goal — this produces the semi-static (``aug/``)
   variant.

Static demonstrations are saved under ``<out>/<map_stem>/orig/meta_*.json``;
semi-static ones under ``<out>/<map_stem>/aug/meta_*.json``. Both schemas
include ``prev_*`` fields populated when a sampling-stage perturbation was
applied, matching the human-likeness evaluation loader.

Usage:
    python -m data_gathering.gather_traj_data \\
        --base_path /path/to/semantic_masks/ \\
        --region_map_dir /path/to/superpixel_maps/ \\
        --out /path/to/collected/ \\
        --sampling_mode mixed \\
        --samples 10
"""

from __future__ import annotations

import argparse
import json
import pathlib
from datetime import datetime
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from _common.utils import astar
from _common.labels import HARD_LABELS
from _common.visualize import color_grid
from data_processing.scenario_perturbation import augment_by_path

ROAD, ROAD_WEAK, CROSSING, SIDEWALK, PARK = 0, 1, 2, 3, 4
BUILDING, WATER, TERRAIN_GRASS, TERRAIN_ROUGH, PARKING, TRAIN = 5, 6, 7, 8, 9, 10

LABEL_NAMES = {
    ROAD: "road", ROAD_WEAK: "road_weak", CROSSING: "crossing",
    SIDEWALK: "sidewalk", PARK: "park", BUILDING: "building",
    WATER: "water", TERRAIN_GRASS: "terrain_grass", TERRAIN_ROUGH: "terrain_rough",
    PARKING: "parking", TRAIN: "train",
}


TRAVERSABLE = {ROAD, ROAD_WEAK, CROSSING, SIDEWALK, PARK,
               TERRAIN_GRASS, TERRAIN_ROUGH, PARKING, TRAIN}


def _sidewalk_pixel_pool(grid: np.ndarray, padding: int = 500) -> Tuple[np.ndarray, np.ndarray]:
    edge_mask = np.zeros_like(grid, dtype=bool)
    edge_mask[padding:-padding, padding:-padding] = True
    y_coords, x_coords = np.where((grid == SIDEWALK) & edge_mask)
    if len(x_coords) < 2:
        raise ValueError("Semantic map contains fewer than 2 sidewalk pixels.")
    return x_coords, y_coords


def sample_start_goal(
    grid: np.ndarray,
    region_map: Optional[np.ndarray] = None,
    *,
    min_dist: int = 50,
    max_dist: int = 200,
    resolution: float = 0.2,
    seed: Optional[int] = None,
) -> Tuple[Tuple[int, int], Tuple[int, int], Optional[dict]]:
    """Random sidewalk pair (10% chance restricted to sidewalk-only)."""
    rng = np.random.default_rng(seed)
    xs, ys = _sidewalk_pixel_pool(grid)
    min_d, max_d = min_dist / resolution, max_dist / resolution

    start_idx = rng.integers(len(xs))
    start = (int(xs[start_idx]), int(ys[start_idx]))
    while True:
        goal_idx = rng.integers(len(xs))
        goal = (int(xs[goal_idx]), int(ys[goal_idx]))
        d = np.hypot(goal[0] - start[0], goal[1] - start[1])
        if not (min_d <= d <= max_d):
            continue
        if not astar(grid, start, goal, TRAVERSABLE):
            continue
        sidewalk_only = bool(astar(grid, start, goal, {SIDEWALK}))
        if sidewalk_only and rng.random() >= 0.1:
            continue
        return start, goal, None


def sample_start_goal_infeasible(
    grid: np.ndarray,
    region_map: Optional[np.ndarray] = None,
    *,
    min_dist: int = 50,
    max_dist: int = 200,
    resolution: float = 0.2,
    seed: Optional[int] = None,
    max_retries: int = 200,
) -> Tuple[Tuple[int, int], Tuple[int, int], Optional[dict]]:
    """Pair where sidewalk-only A* fails but a traversable path exists."""
    rng = np.random.default_rng(seed)
    xs, ys = _sidewalk_pixel_pool(grid)
    min_d, max_d = min_dist / resolution, max_dist / resolution

    for _ in range(max_retries):
        s_idx = rng.integers(len(xs))
        start = (int(xs[s_idx]), int(ys[s_idx]))
        for _ in range(100):
            g_idx = rng.integers(len(xs))
            goal = (int(xs[g_idx]), int(ys[g_idx]))
            d = np.hypot(goal[0] - start[0], goal[1] - start[1])
            if not (min_d <= d <= max_d):
                continue
            if not astar(grid, start, goal, TRAVERSABLE):
                continue
            if astar(grid, start, goal, {SIDEWALK}):
                continue
            return start, goal, None
    raise RuntimeError("Could not sample infeasible pair within budget.")


def sample_start_goal_inefficient(
    grid: np.ndarray,
    region_map: np.ndarray,
    *,
    min_dist: int = 50,
    max_dist: int = 200,
    resolution: float = 0.2,
    seed: Optional[int] = None,
    n_ratio: float = 1.5,
    max_retries: int = 200,
) -> Tuple[Tuple[int, int], Tuple[int, int], Optional[dict]]:
    """Pair whose sidewalk-only path is at least ``n_ratio``× the traversable path.

    Naturally inefficient pairs are returned as-is (``aug=None``). Otherwise the
    function tries to apply ``augment_by_path`` along the sidewalk path to
    induce inefficiency, returning the aug log if it succeeds.
    """
    rng = np.random.default_rng(seed)
    xs, ys = _sidewalk_pixel_pool(grid)
    min_d, max_d = min_dist / resolution, max_dist / resolution

    for _ in range(max_retries):
        s_idx = rng.integers(len(xs))
        start = (int(xs[s_idx]), int(ys[s_idx]))
        for _ in range(100):
            g_idx = rng.integers(len(xs))
            goal = (int(xs[g_idx]), int(ys[g_idx]))
            d = np.hypot(goal[0] - start[0], goal[1] - start[1])
            if not (min_d <= d <= max_d):
                continue
            all_path = astar(grid, start, goal, TRAVERSABLE)
            if not all_path:
                continue
            sidewalk_path = astar(grid, start, goal, {SIDEWALK})
            if not sidewalk_path:
                continue
            if len(sidewalk_path) > n_ratio * len(all_path):
                return start, goal, None
            aug_grid, aug_log = augment_by_path(
                grid, region_map, sidewalk_path,
                rng=rng,
                p_sidewalk_block=1.0,
                p_constraint_relabel=0.0,
                offset=20,
                sidewalk_kwargs={"sample_mode": "random", "max_search": 600, "n_samples": 1},
            )
            new_sidewalk = astar(aug_grid, start, goal, {SIDEWALK})
            if new_sidewalk and len(new_sidewalk) > n_ratio * len(all_path):
                return start, goal, aug_log
    raise RuntimeError("Could not sample inefficient pair within budget.")


SAMPLERS = {
    "random": sample_start_goal,
    "infeasible": sample_start_goal_infeasible,
    "inefficient": sample_start_goal_inefficient,
}


def find_anchor_simple(
    path: List[Tuple[int, int]],
    grid_before: np.ndarray,
    grid_after: np.ndarray,
    backtrack_steps: int = 10,
) -> Tuple[Optional[int], Tuple[int, int]]:
    """Return ``(encounter_idx, anchor)``: first index along ``path`` where
    ``grid_after`` differs from ``grid_before``, and the waypoint
    ``backtrack_steps`` before that as the reaction anchor."""
    H, W = grid_after.shape
    enc_idx: Optional[int] = None
    for i, (x, y) in enumerate(path):
        if 0 <= x < W and 0 <= y < H and grid_before[y, x] != grid_after[y, x]:
            enc_idx = i
            break
    if enc_idx is None:
        return None, path[0]
    return enc_idx, path[max(0, enc_idx - backtrack_steps)]


def bresenham_pixels(x0: int, y0: int, x1: int, y1: int):
    """Yield every integer pixel between (x0, y0) and (x1, y1) inclusive."""
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    while True:
        yield x, y
        if (x, y) == (x1, y1):
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy


class TrajectoryDrawer:
    """Matplotlib canvas for dense-pixel free-hand path collection."""

    def __init__(
        self,
        rgb: np.ndarray,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        overlay_paths: Optional[List[List[Tuple[int, int]]]] = None,
        init_bbox_margin: int = 128,
    ):
        self.rgb = rgb
        self.start, self.goal = start, goal
        self.path: List[Tuple[int, int]] = []
        self._drawing = False
        self._panning = False
        self.rejected = False
        self._length_px = 0.0

        self.fig, self.ax = plt.subplots()
        self.ax.imshow(self.rgb, origin="upper", interpolation="nearest")
        if overlay_paths:
            for pts in overlay_paths:
                if len(pts) >= 2:
                    xs, ys = zip(*pts)
                    self.ax.plot(xs, ys, linestyle="--", color="deepskyblue",
                                 alpha=0.5, lw=1.2, zorder=1)

        self.ax.scatter(*start, c="blue", marker="o", s=60, label="start", zorder=3)
        self.ax.scatter(*goal, c="red", marker="*", s=100, label="goal", zorder=3)
        (self.line,) = self.ax.plot([], [], "y-", lw=1.6, zorder=2)

        self.length_text = self.ax.text(
            0.02, 0.98, "Len: 0 px", transform=self.ax.transAxes,
            color="white", fontsize=9, ha="left", va="top",
            bbox={"facecolor": "black", "alpha": 0.55, "pad": 2},
        )
        self.ax.set_title("Drag LMB draw · ENTER save · U/backspace undo · R-click clear")
        self.ax.set_axis_off()

        cid = self.fig.canvas.mpl_connect
        cid("button_press_event", self._on_press)
        cid("motion_notify_event", self._on_move)
        cid("button_release_event", self._on_release)
        cid("scroll_event", self._on_scroll)
        cid("key_press_event", self._on_key)

    def _on_press(self, e):
        if e.inaxes != self.ax:
            return
        if e.button == 1 and e.key and "shift" in e.key:
            self._panning = True
            self._drawing = False
            self._pan_start = (e.x, e.y)
            self._xlim0 = self.ax.get_xlim()
            self._ylim0 = self.ax.get_ylim()
            return
        if e.button == 3:
            self._reset()
            return
        if e.button == 1:
            self._drawing = True
            if e.xdata is None or e.ydata is None:
                return
            x, y = int(e.xdata), int(e.ydata)
            if self.path:
                self._interpolate_to(x, y)
            else:
                self._push_pixel(x, y)
            self._refresh()

    def _on_move(self, e):
        if e.inaxes != self.ax:
            return
        if self._panning and e.x is not None and e.y is not None:
            dx_px = e.x - self._pan_start[0]
            dy_px = e.y - self._pan_start[1]
            x_span = self._xlim0[1] - self._xlim0[0]
            y_span = self._ylim0[1] - self._ylim0[0]
            w_pix, h_pix = self.ax.bbox.width, self.ax.bbox.height
            self.ax.set_xlim(
                self._xlim0[0] - dx_px * x_span / w_pix,
                self._xlim0[1] - dx_px * x_span / w_pix,
            )
            self.ax.set_ylim(
                self._ylim0[0] - dy_px * y_span / h_pix,
                self._ylim0[1] - dy_px * y_span / h_pix,
            )
            self.fig.canvas.draw_idle()
            return
        if self._drawing and e.xdata is not None and e.ydata is not None:
            self._interpolate_to(int(e.xdata), int(e.ydata))

    def _on_release(self, e):
        if e.button == 1:
            self._drawing = False
            self._panning = False

    def _on_scroll(self, e):
        if e.inaxes != self.ax or e.xdata is None or e.ydata is None:
            return
        if self._drawing:
            return
        scale = 1 / 1.2 if e.button == "up" else 1.2
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        self.ax.set_xlim(e.xdata - (e.xdata - x0) * scale, e.xdata + (x1 - e.xdata) * scale)
        self.ax.set_ylim(e.ydata + (y0 - e.ydata) * scale, e.ydata + (y1 - e.ydata) * scale)
        self.fig.canvas.draw_idle()

    def _on_key(self, e):
        if e.key in {"u", "backspace"}:
            self._undo()
        elif e.key in {"enter", "return"}:
            plt.close(self.fig)
        elif e.key in {"r", "escape"}:
            self.rejected = True
            plt.close(self.fig)

    def _push_pixel(self, x: int, y: int):
        if self.path and (x, y) == self.path[-1]:
            return
        if self.path:
            self._length_px += np.hypot(x - self.path[-1][0], y - self.path[-1][1])
        self.path.append((x, y))

    def _interpolate_to(self, x: int, y: int):
        if not self.path:
            self._push_pixel(x, y)
            self._refresh()
            return
        x0, y0 = self.path[-1]
        it = bresenham_pixels(x0, y0, x, y)
        next(it)
        for px, py in it:
            self._push_pixel(px, py)
        self._refresh()

    def _undo(self):
        if len(self.path) < 2:
            self._reset()
            return
        self.path.pop()
        self._length_px = sum(
            np.hypot(x2 - x1, y2 - y1)
            for (x1, y1), (x2, y2) in zip(self.path[:-1], self.path[1:])
        )
        self._refresh()

    def _reset(self):
        self.path.clear()
        self._length_px = 0.0
        self._refresh()

    def _refresh(self):
        if self.path:
            xs, ys = zip(*self.path)
            self.line.set_data(xs, ys)
        else:
            self.line.set_data([], [])
        self.length_text.set_text(f"Len: {int(self._length_px)} px")
        self.fig.canvas.draw_idle()


def save_sample(
    out_dir: pathlib.Path,
    map_name,
    start_g: Tuple[int, int],
    goal_g: Tuple[int, int],
    traj: List[Tuple[int, int]],
    aug_type: Optional[str] = None,
    aug_detail=None,
    prev_start_g: Optional[Tuple[int, int]] = None,
    prev_traj: Optional[List[Tuple[int, int]]] = None,
    prev_aug_type: Optional[str] = None,
    prev_aug_detail=None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%dT%H%M%S")
    meta = {
        "map_name": str(map_name),
        "start": start_g,
        "goal": goal_g,
        "trajectory": traj,
        "aug_type": aug_type,
        "aug_detail": aug_detail,
        "prev_start": prev_start_g,
        "prev_trajectory": prev_traj,
        "prev_aug_type": prev_aug_type,
        "prev_aug_detail": prev_aug_detail,
        "label_set": LABEL_NAMES,
    }
    with open(out_dir / f"meta_{ts}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def validity_check(
    grid: np.ndarray,
    region_map: Optional[np.ndarray],
    start: Tuple[int, int],
    goal: Tuple[int, int],
    traj: List[Tuple[int, int]],
    superpixel_check: bool = False,
    dist_check: bool = True,
    dist_thresh: int = 20,
) -> Tuple[bool, Optional[str]]:
    """Return ``(ok, reason)``: ok=True if the path is acceptable."""
    H, W = grid.shape
    if not traj:
        return False, "trajectory empty"

    for (x, y) in (start, goal, traj[0], traj[-1]):
        if not (0 <= x < W and 0 <= y < H):
            return False, "point outside map"

    if superpixel_check and region_map is not None:
        s_rid = int(region_map[start[1], start[0]])
        g_rid = int(region_map[goal[1], goal[0]])
        if int(region_map[traj[0][1], traj[0][0]]) != s_rid:
            return False, "start superpixel mismatch"
        if int(region_map[traj[-1][1], traj[-1][0]]) != g_rid:
            return False, "goal superpixel mismatch"

    if dist_check:
        if np.hypot(start[1] - traj[0][1], start[0] - traj[0][0]) > dist_thresh:
            return False, "start distance mismatch"
        if np.hypot(goal[1] - traj[-1][1], goal[0] - traj[-1][0]) > dist_thresh:
            return False, "goal distance mismatch"

    for x, y in traj:
        if 0 <= x < W and 0 <= y < H and int(grid[y, x]) in HARD_LABELS:
            return False, "path crosses forbidden label"
    return True, None


def _apply_sampling_aug(
    grid: np.ndarray,
    region_map: np.ndarray,
    sampling_aug: Optional[dict],
) -> np.ndarray:
    """Bake a sampling-stage perturbation log into a fresh grid copy."""
    if sampling_aug is None:
        return grid
    out = grid.copy()
    for rid, new_lab in sampling_aug["changed"]:
        out[region_map == rid] = new_lab
    return out


def collect_samples(
    grid: np.ndarray,
    region_map: Optional[np.ndarray],
    map_name,
    out_dir: pathlib.Path,
    n: int,
    *,
    min_dist: int,
    max_dist: int,
    margin: int,
    resolution: float = 0.2,
    seed: Optional[int] = None,
    validate_path: bool = True,
    enable_augmentation: bool = True,
    sampling_mode: str = "random",
) -> None:
    """Collect ``n`` static (and optionally semi-static) demonstrations for one map.

    ``sampling_mode`` selects how start/goal pairs are picked:
        * ``random``      — random sidewalk pair (10% restricted to sidewalk-only).
        * ``infeasible``  — sidewalk-only A* infeasible, traversable path exists.
        * ``inefficient`` — sidewalk-only path >1.5× the traversable path
                            (optionally induced by a sidewalk-block aug).
        * ``mixed``       — uniformly cycles between the three above per sample.

    When ``enable_augmentation`` is on, the recorded flow is:
        1. Optional sampling-stage perturbation ``sampling_aug``     (→ ``prev_aug_*``)
        2. User draws first trajectory                                (→ ``prev_trajectory``)
        3. ``augment_by_path`` along that trajectory ``aug_log``      (→ ``aug_*``)
        4. ``find_anchor_simple`` picks a backtracked reaction point  (→ ``start``)
        5. User redraws from reaction point to goal                   (→ ``trajectory``)
    """
    if sampling_mode not in {"random", "infeasible", "inefficient", "mixed"}:
        raise ValueError(f"Unknown sampling_mode: {sampling_mode}")
    if sampling_mode in {"infeasible", "inefficient", "mixed"} and region_map is None:
        raise ValueError(f"sampling_mode={sampling_mode} requires region_map")

    rng = np.random.default_rng(seed)
    backtrack_steps = max(1, int(20 / resolution))
    mixed_modes = ("random", "infeasible", "inefficient")

    for i in range(n):
        while True:
            mode = rng.choice(mixed_modes) if sampling_mode == "mixed" else sampling_mode
            print(f"[Sample {i + 1}/{n}] sampling start/goal (mode={mode}) …")
            sampler = SAMPLERS[mode]
            sample_seed = int(rng.integers(0, 2**31 - 1))
            try:
                s, g, sampling_aug = sampler(
                    grid, region_map,
                    min_dist=min_dist, max_dist=max_dist,
                    resolution=resolution, seed=sample_seed,
                )
            except (RuntimeError, ValueError) as e:
                print(f"  ↳ sampler failed: {e}; retrying")
                continue

            initial_grid = _apply_sampling_aug(grid, region_map, sampling_aug)
            if sampling_aug is not None:
                print(f"   sampling aug: {sampling_aug['aug_type']}"
                      f" ({len(sampling_aug['changed'])} regions)")

            while True:
                drawer = TrajectoryDrawer(color_grid(initial_grid), s, g, init_bbox_margin=margin)
                plt.show()
                if drawer.rejected:
                    print("  ↳ sample rejected by user.")
                    break
                if len(drawer.path) < 2:
                    print("  ↳ skipped (no path).")
                    continue
                if validate_path:
                    valid, msg = validity_check(initial_grid, region_map, s, g, drawer.path)
                    if not valid:
                        print(f"  ↳ skipped (invalid path): {msg}.")
                        continue
                save_sample(
                    out_dir / "orig", map_name, s, g, drawer.path,
                    aug_type=sampling_aug["aug_type"] if sampling_aug else None,
                    aug_detail=sampling_aug["changed"] if sampling_aug else None,
                )
                print(f"  ↳ saved, length ≈ {drawer._length_px:.1f}px ✔\n")
                break
            if not drawer.rejected:
                break

        if not enable_augmentation:
            continue

        aug_grid, aug_log = augment_by_path(
            initial_grid, region_map, drawer.path,
            rng=rng,
            p_sidewalk_block=1.0,
            p_constraint_relabel=0.0,
            sidewalk_kwargs=dict(sample_mode="random", max_search=300, n_samples=1),
            offset=20,
        )
        if aug_log["aug_type"] == "none":
            print("   (no augmentation chosen)")
            continue

        enc_idx, new_start = find_anchor_simple(
            drawer.path, initial_grid, aug_grid, backtrack_steps=backtrack_steps,
        )
        if enc_idx is None:
            print("   (perturbation did not intersect trajectory; skipping)")
            continue
        print(f"   → Augmentation: {aug_log['aug_type']}, reaction anchor @ {new_start}")

        while True:
            drawer2 = TrajectoryDrawer(
                color_grid(aug_grid), new_start, g,
                init_bbox_margin=margin, overlay_paths=[drawer.path],
            )
            plt.show()
            if drawer2.rejected:
                print(" ↳ sample rejected by user.")
                break
            if len(drawer2.path) < 2:
                print(" ↳ skipped (no path).")
                continue
            if validate_path:
                valid, msg = validity_check(aug_grid, region_map, new_start, g, drawer2.path)
                if not valid:
                    print(f" ↳ skipped (invalid path): {msg}.")
                    continue
            save_sample(
                out_dir / "aug", map_name, new_start, g, drawer2.path,
                aug_type=aug_log["aug_type"],
                aug_detail={k: v for k, v in aug_log.items() if k != "aug_type"},
                prev_start_g=s,
                prev_traj=drawer.path,
                prev_aug_type=sampling_aug["aug_type"] if sampling_aug else None,
                prev_aug_detail=sampling_aug["changed"] if sampling_aug else None,
            )
            break


def check_progress(directory: pathlib.Path, n_samples: int) -> int:
    if not directory.exists():
        return n_samples
    collected = len(list(directory.glob("*.json")))
    print(f"Collected {collected} samples in {directory}.")
    return max(0, n_samples - collected)


def check_map_first(map_file: pathlib.Path, skip_maps_path: pathlib.Path) -> bool:
    """Show a quick map preview; return True if the user accepts collecting on it."""
    name = map_file.name

    def write_skip(name: str) -> None:
        with open(skip_maps_path, "a", encoding="utf-8") as f:
            f.write(f"{name}\n")

    try:
        grid = np.load(map_file)
    except Exception as e:
        print(f"[check] failed to load {name}: {e} → skip & remember")
        write_skip(name)
        return False

    rgb = color_grid(grid)
    fig, ax = plt.subplots()
    ax.imshow(rgb, origin="upper", interpolation="nearest")
    ax.set_title(f"{name}\n[Y] collect · [N] skip & remember · [Q/Esc/Enter] skip once")
    ax.set_axis_off()
    decision = {"val": None}

    def on_key(ev):
        k = (ev.key or "").lower()
        if k == "y":
            decision["val"] = True
            plt.close(fig)
        elif k == "n":
            decision["val"] = False
            write_skip(name)
            plt.close(fig)
        elif k in ("q", "escape", "enter", "return", " "):
            decision["val"] = False
            plt.close(fig)

    cid = fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()
    fig.canvas.mpl_disconnect(cid)

    if decision["val"] is None:
        try:
            ans = input(f"Use {name}? [y/n]: ").strip().lower()
            if ans.startswith("y"):
                return True
            write_skip(name)
            return False
        except EOFError:
            write_skip(name)
            return False
    return bool(decision["val"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_path", type=pathlib.Path, required=True,
                        help="Directory containing semantic .npy maps (or a single map file).")
    parser.add_argument("--map_all", dest="map_all", action="store_true",
                        help="Process every .npy in --base_path (default).")
    parser.add_argument("--single_map", dest="map_all", action="store_false",
                        help="Process the single file at --base_path/--map_name.")
    parser.set_defaults(map_all=True)
    parser.add_argument("--map_name", type=str, default=None,
                        help="Map stem (without .npy) when --single_map is set.")
    parser.add_argument("--region_map_dir", type=pathlib.Path, default=None,
                        help="Optional directory holding pre-computed superpixel maps "
                             "(matching .npy basenames). Required when augmentation is on.")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("./collected"))
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--min_dist", type=int, default=30, help="Minimum start-goal distance (m).")
    parser.add_argument("--max_dist", type=int, default=200, help="Maximum start-goal distance (m).")
    parser.add_argument("--margin", type=int, default=128)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resolution", type=float, default=0.2, help="Map resolution (m/pixel).")
    parser.add_argument("--skip_maps_file", type=pathlib.Path, default=pathlib.Path("skip_maps.txt"))

    parser.add_argument("--validate_path", dest="validate_path", action="store_true")
    parser.add_argument("--no_validate_path", dest="validate_path", action="store_false")
    parser.set_defaults(validate_path=True)

    parser.add_argument("--enable_augmentation", dest="enable_augmentation", action="store_true")
    parser.add_argument("--disable_augmentation", dest="enable_augmentation", action="store_false")
    parser.set_defaults(enable_augmentation=True)
    parser.add_argument("--sampling_mode", choices=("random", "infeasible", "inefficient", "mixed"),
                        default="random",
                        help="Start/goal sampling strategy. 'mixed' uniformly cycles between the three "
                             "(infeasible/inefficient require --region_map_dir).")

    args = parser.parse_args()
    print(f"min_dist, max_dist, margin: {args.min_dist}, {args.max_dist}, {args.margin}")

    def _load_region_map(map_basename: str) -> Optional[np.ndarray]:
        if args.region_map_dir is None:
            return None
        rp = args.region_map_dir / map_basename
        return np.load(rp) if rp.exists() else None

    if args.map_all:
        map_files = sorted(args.base_path.glob("*.npy"), key=lambda x: x.name)
        skip_maps = set()
        if args.skip_maps_file.exists():
            with open(args.skip_maps_file, "r") as f:
                skip_maps = {line.strip() for line in f if line.strip()}
        map_files = [f for f in map_files if f.name not in skip_maps]
        if not map_files:
            raise FileNotFoundError(f"No valid map files in {args.base_path}.")

        for map_file in map_files:
            required = check_progress(args.out / map_file.stem / "orig", args.samples)
            if required <= 0:
                continue
            print(f"Checking map {map_file.name} ...")
            if not check_map_first(map_file, args.skip_maps_file):
                print(f"Skipping {map_file.name} as per user decision.")
                continue
            print(f"Collecting samples from {map_file.name} ...")
            grid = np.load(map_file)
            region_map = _load_region_map(map_file.name)
            collect_samples(
                grid, region_map, map_file.name, args.out / map_file.stem, required,
                min_dist=args.min_dist, max_dist=args.max_dist, margin=args.margin,
                resolution=args.resolution, seed=args.seed,
                validate_path=args.validate_path,
                enable_augmentation=args.enable_augmentation,
                sampling_mode=args.sampling_mode,
            )
    else:
        if args.map_name is None:
            raise ValueError("--map_name is required with --single_map.")
        map_npy = args.base_path / f"{args.map_name}.npy"
        grid = np.load(map_npy)
        if grid.ndim != 2:
            raise ValueError("Semantic map must be a 2D array.")
        region_map = _load_region_map(map_npy.name)
        collect_samples(
            grid, region_map, args.map_name, args.out, args.samples,
            min_dist=args.min_dist, max_dist=args.max_dist, margin=args.margin,
            resolution=args.resolution, seed=args.seed,
            validate_path=args.validate_path,
            enable_augmentation=args.enable_augmentation,
            sampling_mode=args.sampling_mode,
        )


if __name__ == "__main__":
    main()
