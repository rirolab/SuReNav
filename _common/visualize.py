"""Semantic-label color rendering."""

from typing import Optional

import numpy as np
from tqdm import tqdm

from _common.labels import (
    BUILDING, CROSSING, PARK, PARKING, ROAD, ROAD_WEAK, SIDEWALK,
    TERRAIN_GRASS, TERRAIN_ROUGH, TRAIN, WATER,
)

_LABEL_COLORS = {
    ROAD:          (68, 68, 68),
    ROAD_WEAK:     (136, 136, 136),
    CROSSING:      (237, 151, 80),
    SIDEWALK:      (250, 240, 215),
    PARK:          (34, 139, 34),
    BUILDING:      (231, 111, 81),
    WATER:         (0, 60, 255),
    TERRAIN_GRASS: (42, 157, 143),
    TERRAIN_ROUGH: (139, 69, 19),
    PARKING:       (204, 204, 204),
    TRAIN:         (0, 252, 214),
}


def color_grid(grid: np.ndarray, tqdm_enabled: bool = False) -> np.ndarray:
    """Render a semantic label grid as an RGB image."""
    rgb_grid = np.zeros((*grid.shape, 3), dtype=np.uint8)
    for label, color in tqdm(_LABEL_COLORS.items(), disable=not tqdm_enabled):
        rgb_grid[grid == label] = color
    return rgb_grid


def color_grid_fast(grid: np.ndarray) -> np.ndarray:
    """Vectorized RGB rendering via a 256-entry LUT (~10× faster than ``color_grid``)."""
    lut = np.zeros((256, 3), dtype=np.uint8)
    for label, color in _LABEL_COLORS.items():
        lut[label] = color
    g = np.ascontiguousarray(grid)
    if g.min() < 0 or g.max() >= len(lut):
        raise ValueError(f"grid labels ({g.min()}..{g.max()}) out of LUT range ({len(lut)})")
    return lut[g]


def random_color_grid(
    grid: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    tqdm_enabled: bool = False,
) -> np.ndarray:
    """Assign a random RGB color to each unique label. Used to inspect superpixel maps."""
    if rng is None:
        rng = np.random.default_rng()
    unique_labels = np.unique(grid)
    colors = {label: rng.integers(0, 256, size=3) for label in unique_labels}
    rgb_grid = np.zeros((*grid.shape, 3), dtype=np.uint8)
    for label, color in tqdm(colors.items(), disable=not tqdm_enabled):
        rgb_grid[grid == label] = color
    return rgb_grid


def random_color_grid_fast(
    grid: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Vectorized random-color rendering via ``np.unique(return_inverse=True)``."""
    if rng is None:
        rng = np.random.default_rng()
    unique_labels, inv = np.unique(grid, return_inverse=True)
    colors = rng.integers(0, 256, size=(unique_labels.size, 3), dtype=np.uint8)
    rgb_flat = colors[inv]
    return rgb_flat.reshape((*grid.shape, 3))
