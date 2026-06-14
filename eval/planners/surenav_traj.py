"""Trajectory conversion utilities for :class:`SureNavPlanner`.

Converts a 2D pixel-space planned path into a fixed-length world-frame action
vector that downstream consumers expect.

Pipeline:
    pixel path (M, 2) → world XY (+ fixed Z) → truncate to ``cap_meters`` →
    resample to ``path_length`` equally-spaced points → flat (1, N*3) tensor.
"""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class MapMeta:
    """Image-to-world coordinate metadata.

    Attributes:
        H: image height in pixels.
        W: image width in pixels.
        meters_per_px: world distance corresponding to one pixel.
        z_fixed: fixed Z coordinate applied to every waypoint.
    """

    H: int
    W: int
    meters_per_px: float
    z_fixed: float = 0.0


def _rc_to_uv(path_rc: np.ndarray) -> np.ndarray:
    """(row, col) → (u, v) = (col, row)."""
    p = np.asarray(path_rc)
    assert p.ndim == 2 and p.shape[1] == 2, "path_rc must be (M, 2)"
    return p[:, ::-1].copy()


def _remove_consecutive_duplicates(path_uv: np.ndarray) -> np.ndarray:
    if len(path_uv) <= 1:
        return path_uv
    keep = [0]
    for i in range(1, len(path_uv)):
        if not np.allclose(path_uv[i], path_uv[i - 1]):
            keep.append(i)
    return path_uv[keep]


def pixels_to_world_xy(path_uv: np.ndarray, meta: MapMeta) -> np.ndarray:
    uv = np.asarray(path_uv, dtype=np.float32)
    assert uv.ndim == 2 and uv.shape[1] == 2
    xw = uv[:, 0] * meta.meters_per_px
    yw = uv[:, 1] * meta.meters_per_px
    return np.stack([xw, yw], axis=-1).astype(np.float32)


def build_world_path_fixed_z(path_uv: np.ndarray, meta: MapMeta) -> np.ndarray:
    xy = pixels_to_world_xy(path_uv, meta)
    z = np.full((xy.shape[0],), meta.z_fixed, np.float32)
    return np.column_stack([xy, z])


def _arc_length_xy(path_xyz: np.ndarray) -> np.ndarray:
    p = np.asarray(path_xyz, dtype=np.float32)
    if p.shape[0] == 0:
        return np.zeros((0,), np.float32)
    if p.shape[0] == 1:
        return np.array([0.0], np.float32)
    seg = np.linalg.norm(p[1:, :2] - p[:-1, :2], axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def _truncate_by_length(path_xyz: np.ndarray, cap_m: float) -> np.ndarray:
    """Truncate to ``cap_m`` of arc length, interpolating the exact endpoint."""
    p = np.asarray(path_xyz, dtype=np.float32)
    if p.shape[0] <= 1:
        return p.copy()
    s = _arc_length_xy(p)
    if s[-1] <= cap_m + 1e-6:
        return p.copy()

    idx = np.searchsorted(s, cap_m, side="right") - 1
    idx = np.clip(idx, 0, len(s) - 2)
    s0, s1 = s[idx], s[idx + 1]
    w = (cap_m - s0) / max(s1 - s0, 1e-6)
    p_cap = p[idx] + w * (p[idx + 1] - p[idx])
    return np.vstack([p[: idx + 1], p_cap])


def _resample_equidistant(path_xyz: np.ndarray, N: int) -> np.ndarray:
    """Arc-length equally-spaced resampling (XY-based, Z interpolated linearly)."""
    p = np.asarray(path_xyz, dtype=np.float32)
    if N <= 1:
        return p[:1].copy() if len(p) else np.zeros((1, 3), np.float32)
    if len(p) == 0:
        return np.zeros((N, 3), np.float32)
    if len(p) == 1:
        return np.repeat(p, N, axis=0)

    s = _arc_length_xy(p)
    total = max(s[-1], 1e-6)
    t = np.linspace(0.0, total, N, dtype=np.float32)

    idx = np.searchsorted(s, t, side="left")
    idx = np.clip(idx, 1, len(s) - 1)
    s0, s1 = s[idx - 1], s[idx]
    w = (t - s0) / np.maximum(s1 - s0, 1e-6)

    p0 = p[idx - 1]
    p1 = p[idx]
    out = p0 + (p1 - p0) * w[:, None]
    return out.astype(np.float32)


def pixels_path_to_env_action(
    path_px: np.ndarray,
    meta: MapMeta,
    path_length: int = 51,
    cap_meters: float = 15.0,
    input_is_rc: bool = False,
) -> torch.Tensor:
    """Convert a 2D pixel path into a flat fixed-length world-frame action.

    Args:
        path_px: (M, 2) pixel path (rc or uv per ``input_is_rc``).
        meta: image-to-world conversion metadata.
        path_length: number of equally-spaced output waypoints.
        cap_meters: front-truncation arc length.
        input_is_rc: True if ``path_px`` uses (row, col); False for (u, v).

    Returns:
        (1, path_length, 3) torch.float32 tensor of world-frame waypoints.
    """
    path_uv = _rc_to_uv(path_px) if input_is_rc else np.asarray(path_px, dtype=np.float32)
    path_uv = _remove_consecutive_duplicates(path_uv)
    world_path = build_world_path_fixed_z(path_uv, meta)
    world_path = _truncate_by_length(world_path, float(cap_meters))
    world_path = _resample_equidistant(world_path, int(path_length))
    return torch.from_numpy(world_path.reshape(1, world_path.shape[0], -1)).to(dtype=torch.float32)
