"""Shared runtime building blocks for the evaluation drivers.

These three components — :class:`SimpleGridWorld`, :class:`PlannerWorkerNavMap`,
and :func:`astar_on_navmap` — are identical between the quantitative and
human-likeness drivers, so they live here to avoid duplication.
"""

import queue
import threading
import time
from typing import Optional, Tuple

import gymnasium as gym
import numpy as np
import pyastar2d
import pygame
from gymnasium import spaces


class PlannerWorkerNavMap:
    """Async worker that computes nav_maps off the render thread.

    Submitting an item replaces any pending request (latest-only policy). The
    most recent successful result is published via :meth:`get_latest_navmap_or`.
    Stopping is graceful: a ``None`` sentinel wakes the loop and ``join``
    blocks until the thread exits.
    """

    def __init__(self, planner, queue_size: int = 1):
        self.planner = planner
        self.req_q: "queue.Queue[Optional[tuple]]" = queue.Queue(maxsize=queue_size)
        self._lock = threading.Lock()
        self._latest_navmap: Optional[np.ndarray] = None
        self._latest_rpos: Optional[Tuple[int, int]] = None
        self._running = True
        self._stopping = False
        self._t = threading.Thread(target=self._loop, name="PlannerWorkerNavMap", daemon=False)
        self._t.start()

    def clear_cache(self):
        with self._lock:
            self._latest_navmap = None
            self._latest_rpos = None

    def _loop(self):
        while self._running:
            try:
                item = self.req_q.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                if item is None:
                    return
                observation, center_pos, _goal_pos = item
                try:
                    nav_map, r_pos = self.planner.navmap_plan(
                        observation=observation, center_pos=center_pos,
                    )
                except Exception as e:
                    print(f"[PlannerWorker] planning error: {type(e).__name__}: {e}")
                    nav_map, r_pos = None, None
                with self._lock:
                    self._latest_navmap = nav_map
                    self._latest_rpos = r_pos
            finally:
                try:
                    self.req_q.task_done()
                except ValueError:
                    pass
        self._running = False

    def submit(self, observation: np.ndarray, center_pos: tuple, goal_pos: tuple) -> bool:
        if self._stopping:
            return False
        if self.req_q.full():
            try:
                self.req_q.get_nowait()
                self.req_q.task_done()
            except queue.Empty:
                pass
        self.req_q.put_nowait((observation.copy(), tuple(center_pos), tuple(goal_pos)))
        return True

    def get_latest_navmap_or(self, fallback=(None, None)):
        with self._lock:
            if self._latest_navmap is None:
                return fallback
            return self._latest_navmap, self._latest_rpos

    def wait_idle(self):
        self.req_q.join()

    def stop(self):
        self._stopping = True
        self._running = False
        try:
            while True:
                self.req_q.get_nowait()
                self.req_q.task_done()
        except queue.Empty:
            pass
        try:
            self.req_q.put_nowait(None)
        except queue.Full:
            pass
        self._t.join()
        with self._lock:
            self._latest_navmap = None
            self._latest_rpos = None


class SimpleGridWorld(gym.Env):
    """Minimal grid-world for replaying a single start–goal pair.

    The full ground-truth semantic map is held internally; observations
    return a square patch of radius ``obs_range // 2`` around the agent.
    """

    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(
        self,
        semantic_map: np.ndarray,
        sp_map: Optional[np.ndarray] = None,
        obs_range: int = 151,
        render_mode: Optional[str] = "human",
        win_w: int = 1600,
        win_h: int = 900,
    ):
        super().__init__()
        assert obs_range % 2 == 1
        self.semantic_map = semantic_map.astype(np.int32)
        self.H, self.W = self.semantic_map.shape
        self.obs_range = obs_range
        self.r = obs_range // 2
        self.render_mode = render_mode
        self.win_w, self.win_h = int(win_w), int(win_h)

        self.observation_space = spaces.Box(low=0, high=255, shape=(self.H, self.W), dtype=np.int32)
        self.action_space = spaces.Discrete(5)

        self.agent_yx = np.array([0, 0], np.int32)
        self.goal_yx = np.array([0, 0], np.int32)

        self._screen = None
        self._clock = None
        self._bg_surface_scaled = None

        self.label_color = {
            0: (68, 68, 68), 1: (136, 136, 136), 2: (237, 151, 80), 3: (250, 240, 215),
            4: (0, 0, 0), 5: (231, 111, 81), 6: (0, 60, 255), 7: (42, 157, 143),
            8: (139, 69, 19), 9: (204, 204, 204), 10: (0, 252, 214),
        }

        if self.render_mode == "human":
            self._build_bg_surface()

    def _build_bg_surface(self):
        pal = np.zeros((256, 3), np.uint8)
        pal[:] = (255, 0, 255)
        for k, rgb in self.label_color.items():
            pal[int(k)] = np.array(rgb[:3], np.uint8)
        img = pal[self.semantic_map]
        surf = pygame.surfarray.make_surface(np.swapaxes(img, 0, 1))
        self._bg_surface_scaled = pygame.transform.smoothscale(surf, (self.win_w, self.win_h))

    def _get_observation(self) -> np.ndarray:
        y, x = int(self.agent_yx[0]), int(self.agent_yx[1])
        y0, y1 = max(0, y - self.r), min(self.H, y + self.r + 1)
        x0, x1 = max(0, x - self.r), min(self.W, x + self.r + 1)
        return self.semantic_map[y0:y1, x0:x1]

    def reset(
        self,
        seed: Optional[int] = None,
        agent_yx: Optional[Tuple[int, int]] = None,
        goal_yx: Optional[Tuple[int, int]] = None,
        options=None,
    ):
        super().reset(seed=seed)
        if agent_yx is None or goal_yx is None:
            raise ValueError("agent_yx and goal_yx are required")
        self.agent_yx[:] = agent_yx
        self.goal_yx[:] = goal_yx
        return self._get_observation(), {}

    def step(self, action: int):
        y, x = int(self.agent_yx[0]), int(self.agent_yx[1])
        if action == 1 and y > 0:
            y -= 1
        elif action == 2 and x < self.W - 1:
            x += 1
        elif action == 3 and y < self.H - 1:
            y += 1
        elif action == 4 and x > 0:
            x -= 1
        self.agent_yx[:] = (y, x)
        terminated = (y == self.goal_yx[0] and x == self.goal_yx[1])
        return self._get_observation(), 0.0, terminated, False, {}

    def render(self, path_yx: Optional[np.ndarray] = None, fps: int = 30):
        if self.render_mode != "human":
            if fps and fps > 0:
                time.sleep(1.0 / fps)
            return
        if self._screen is None:
            pygame.init()
            self._clock = pygame.time.Clock()
            self._screen = pygame.display.set_mode((self.win_w, self.win_h))
            pygame.display.set_caption("Grid-world Planner (navmap + A*)")

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                raise SystemExit

        self._screen.blit(self._bg_surface_scaled, (0, 0))
        sx, sy = self.win_w / self.W, self.win_h / self.H

        if path_yx is not None and len(path_yx) > 0:
            for (py, px) in path_yx:
                if 0 <= py < self.H and 0 <= px < self.W:
                    pygame.draw.rect(
                        self._screen, (30, 144, 255),
                        pygame.Rect(int(px * sx), int(py * sy), max(1, int(sx)), max(1, int(sy))),
                    )

        ay, ax = int(self.agent_yx[0]), int(self.agent_yx[1])
        gy, gx = int(self.goal_yx[0]), int(self.goal_yx[1])
        pygame.draw.rect(self._screen, (255, 64, 64),
                         pygame.Rect(int(ax * sx), int(ay * sy), max(2, int(sx)), max(2, int(sy))))
        pygame.draw.rect(self._screen, (0, 255, 255),
                         pygame.Rect(int(gx * sx), int(gy * sy), max(2, int(sx)), max(2, int(sy))))
        pygame.display.flip()
        self._clock.tick(fps)

    def close(self):
        if self._screen is not None:
            pygame.quit()
            self._screen = self._clock = None


def astar_on_navmap(
    nav_map: Optional[np.ndarray],
    start_yx: Tuple[int, int],
    goal_yx: Tuple[int, int],
    allow_diagonal: bool = False,
) -> np.ndarray:
    """A* over a navmap (1.0 traversable, inf blocked)."""
    if nav_map is None:
        return np.empty((0, 2), np.int32)
    cm = np.ascontiguousarray(nav_map.astype(np.float32))
    path = pyastar2d.astar_path(cm, tuple(start_yx), tuple(goal_yx), allow_diagonal=allow_diagonal)
    return np.asarray(path, np.int32) if path is not None else np.empty((0, 2), np.int32)
