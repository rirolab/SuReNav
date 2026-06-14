"""Matplotlib visualizers for semantic maps, region graphs, and planner outputs.

All ``save_*`` helpers write directly to disk via a non-interactive backend
so they're safe to call from worker threads in the eval drivers.
"""

from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
plt.ioff()
import numpy as np
from matplotlib.colors import ListedColormap
from skimage.segmentation import find_boundaries


def _compute_centroids(region_map: np.ndarray) -> Dict[int, Tuple[float, float]]:
    """(cy, cx) pixel centroid for each region ID > 0."""
    H, W = region_map.shape
    ys, xs = np.mgrid[:H, :W]
    ids = np.unique(region_map)
    ids = ids[ids > 0]
    cents = {}
    for rid in ids:
        m = (region_map == rid)
        if m.sum() == 0:
            continue
        cents[int(rid)] = (float(ys[m].mean()), float(xs[m].mean()))
    return cents


def _listed_colormap(num_classes: int) -> ListedColormap:
    """Per-class color palette (tab20 + Set3)."""
    base = plt.get_cmap("tab20").colors + plt.get_cmap("Set3").colors
    colors = [base[i % len(base)] for i in range(num_classes)]
    return ListedColormap(colors)


def _ids_in_bbox(region_map: np.ndarray, bbox: Tuple[int, int, int, int]) -> Set[int]:
    y0, y1, x0, x1 = bbox
    roi = region_map[y0:y1, x0:x1]
    return set(int(i) for i in np.unique(roi) if i > 0)


def _compute_centroids_in_bbox(
    region_map: np.ndarray, bbox: Tuple[int, int, int, int]
) -> Dict[int, Tuple[float, float]]:
    """Compute centroids inside ``bbox`` on the cropped ROI, then offset to global coords."""
    y0, y1, x0, x1 = bbox
    roi = region_map[y0:y1, x0:x1]
    H, W = roi.shape
    ys, xs = np.mgrid[:H, :W]
    ids = np.unique(roi)
    ids = ids[ids > 0]
    cents = {}
    for rid in ids:
        m = (roi == rid)
        if m.sum() == 0:
            continue
        cents[int(rid)] = (float(ys[m].mean()) + y0, float(xs[m].mean()) + x0)
    return cents


def draw_sem_with_regions(
    ax: plt.Axes,
    sem_map: np.ndarray,
    region_map: np.ndarray,
    *,
    num_classes: int,
    title: str = "",
    boundary_color: str = "k",
    boundary_alpha: float = 0.8,
    bbox: Optional[Tuple[int, int, int, int]] = None,
):
    ax.imshow(
        sem_map, cmap=_listed_colormap(num_classes),
        vmin=0, vmax=num_classes - 1, interpolation="nearest",
    )
    bd = find_boundaries(region_map, mode="outer")
    ax.imshow(
        np.where(bd, 1.0, np.nan),
        cmap=ListedColormap([boundary_color]),
        alpha=boundary_alpha, interpolation="nearest",
    )
    if bbox is not None:
        y0, y1, x0, x1 = bbox
        ax.add_patch(plt.Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            fill=False, ec="y", lw=1.5, ls="--", alpha=0.9,
        ))
        ax.add_patch(plt.Rectangle(
            (50, 50), 300, 300,
            fill=False, ec="w", lw=0.5, ls="-", alpha=0.9,
        ))
    ax.set_title(title)
    ax.set_axis_off()


def draw_region_ids(
    ax: plt.Axes,
    region_map: np.ndarray,
    *,
    text_color: str = "w",
    edge_color: str = "k",
    fontsize: int = 6,
    max_labels: int = 1500,
):
    cents = _compute_centroids(region_map)
    keys = list(cents.keys())
    if len(keys) > max_labels:
        keys = keys[:max_labels]
    for rid in keys:
        cy, cx = cents[rid]
        ax.text(cx, cy, str(rid), color=edge_color, fontsize=fontsize,
                ha="center", va="center", weight="bold")
        ax.text(cx, cy, str(rid), color=text_color, fontsize=fontsize,
                ha="center", va="center")


def draw_adjacency(
    ax: plt.Axes,
    region_map: np.ndarray,
    adjacency: Dict[int, Set[int]],
    *,
    edge_sample: Optional[int] = 4000,
    edge_alpha: float = 1.0,
    edge_lw: float = 1.0,
    node_size: int = 10,
    node_color: str = "black",
    bbox: Optional[Tuple[int, int, int, int]] = None,
):
    if bbox is not None:
        visible_ids = _ids_in_bbox(region_map, bbox)
        cents = _compute_centroids_in_bbox(region_map, bbox)
        y0, y1, x0, x1 = bbox
    else:
        cents = _compute_centroids(region_map)
        visible_ids = set(cents.keys())

    if visible_ids:
        ys = [cents[r][0] for r in visible_ids if r in cents]
        xs = [cents[r][1] for r in visible_ids if r in cents]
        ax.scatter(xs, ys, s=node_size, c=node_color, alpha=0.8)

    lines = []
    for u, nbrs in adjacency.items():
        if u not in visible_ids or u not in cents:
            continue
        y0u, x0u = cents[u]
        for v in nbrs:
            if v not in visible_ids or v not in cents or u == v:
                continue
            y1v, x1v = cents[v]
            lines.append(((x0u, y0u), (x1v, y1v)))

    if edge_sample is not None and len(lines) > edge_sample:
        idx = np.random.choice(len(lines), edge_sample, replace=False)
        lines = [lines[i] for i in idx]

    for (x0l, y0l), (x1l, y1l) in lines:
        ax.plot([x0l, x1l], [y0l, y1l], c="cyan", alpha=edge_alpha, lw=edge_lw)

    if bbox is not None:
        ax.add_patch(plt.Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            fill=False, ec="y", lw=1.5, ls="--", alpha=0.9,
        ))
    ax.set_title("Region graph (centroids & adjacency)")
    ax.set_axis_off()


def triptych_debug_plot(
    sem_before: np.ndarray,
    reg_before: np.ndarray,
    sem_after: np.ndarray,
    reg_after: np.ndarray,
    adjacency_after: Dict[int, Set[int]],
    *,
    num_classes: int,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    show_ids: bool = True,
    edge_sample: Optional[int] = 4000,
    figsize=(18, 6),
):
    fig, axs = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)

    draw_sem_with_regions(
        axs[0], sem_before, reg_before,
        num_classes=num_classes, title="(1) Original semantic + superpixels", bbox=bbox,
    )
    draw_sem_with_regions(
        axs[1], sem_after, reg_after,
        num_classes=num_classes, title="(2) Updated semantic + superpixels", bbox=bbox,
    )
    if show_ids:
        draw_region_ids(axs[1], reg_after, fontsize=9)
        draw_region_ids(axs[0], reg_before, fontsize=9)

    axs[2].imshow(
        sem_after, cmap=_listed_colormap(num_classes),
        vmin=0, vmax=num_classes - 1, interpolation="nearest",
    )
    draw_adjacency(axs[2], reg_after, adjacency_after, edge_sample=10000, bbox=bbox)

    return fig, axs


def _save_figure(
    fig: plt.Figure,
    out_path: str,
    *,
    dpi: int = 200,
    transparent: bool = False,
    facecolor: str = "white",
    pad_inches: float = 0.02,
) -> str:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_path, dpi=dpi, bbox_inches="tight", pad_inches=pad_inches,
        facecolor=facecolor, edgecolor="none", transparent=transparent,
    )
    plt.close(fig)
    return str(out_path)


def save_sem_with_regions(
    out_path: str,
    sem_map: np.ndarray,
    region_map: np.ndarray,
    *,
    num_classes: int,
    title: str = "",
    boundary_color: str = "k",
    boundary_alpha: float = 0.8,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    show_ids: bool = False,
    id_fontsize: int = 9,
    figsize=(8, 8),
    dpi: int = 200,
    transparent: bool = False,
) -> str:
    fig, ax = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
    draw_sem_with_regions(
        ax, sem_map, region_map,
        num_classes=num_classes, title=title,
        boundary_color=boundary_color, boundary_alpha=boundary_alpha, bbox=bbox,
    )
    if show_ids:
        draw_region_ids(ax, region_map, fontsize=id_fontsize)
    return _save_figure(fig, out_path, dpi=dpi, transparent=transparent)


def save_region_graph(
    out_path: str,
    sem_map: np.ndarray,
    region_map: np.ndarray,
    adjacency: Dict[int, Set[int]],
    *,
    num_classes: int,
    edge_sample: Optional[int] = 4000,
    edge_alpha: float = 1.0,
    edge_lw: float = 1.0,
    node_size: int = 10,
    node_color: str = "black",
    bbox: Optional[Tuple[int, int, int, int]] = None,
    figsize=(8, 8),
    dpi: int = 200,
    transparent: bool = False,
) -> str:
    fig, ax = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
    ax.imshow(
        sem_map, cmap=_listed_colormap(num_classes),
        vmin=0, vmax=num_classes - 1, interpolation="nearest",
    )
    draw_adjacency(
        ax, region_map, adjacency,
        edge_sample=edge_sample, edge_alpha=edge_alpha, edge_lw=edge_lw,
        node_size=node_size, node_color=node_color, bbox=bbox,
    )
    return _save_figure(fig, out_path, dpi=dpi, transparent=transparent)


def save_triptych_debug_plot(
    out_path: str,
    sem_before: np.ndarray,
    reg_before: np.ndarray,
    sem_after: np.ndarray,
    reg_after: np.ndarray,
    adjacency_after: Dict[int, Set[int]],
    *,
    num_classes: int,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    show_ids: bool = True,
    edge_sample: Optional[int] = None,
    figsize=(18, 6),
    dpi: int = 200,
    transparent: bool = False,
) -> str:
    fig, axs = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)
    draw_sem_with_regions(
        axs[0], sem_before, reg_before,
        num_classes=num_classes, title="(1) Original semantic + superpixels", bbox=bbox,
    )
    draw_sem_with_regions(
        axs[1], sem_after, reg_after,
        num_classes=num_classes, title="(2) Updated semantic + superpixels", bbox=bbox,
    )
    axs[2].imshow(
        sem_after, cmap=_listed_colormap(num_classes),
        vmin=0, vmax=num_classes - 1, interpolation="nearest",
    )
    draw_adjacency(axs[2], reg_after, adjacency_after, edge_sample=edge_sample, bbox=bbox)
    axs[2].set_title("Region graph (centroids & adjacency)")
    return _save_figure(fig, out_path, dpi=dpi, transparent=transparent)


def save_node_score_plot(
    out_path: str,
    pred: Dict[str, np.ndarray],
    id2local: Dict[int, int],
    local2id: Dict[int, int],
    sem_map: np.ndarray,
    region_map: np.ndarray,
) -> str:
    """Save a per-region score heatmap by painting ``pred['scores']`` onto ``region_map``."""
    node_scores = pred["scores"][0].to("cpu").numpy()
    gids = pred["gids"][0].to("cpu").numpy()
    cmap = plt.get_cmap("viridis")
    colors = (cmap(node_scores)[:, :3] * 255).astype(np.uint8)
    max_rm = int(region_map.max()) if region_map.size else 0
    max_gid = int(gids.max()) if gids.size else 0
    lut_size = max(max_rm, max_gid) + 1
    lut = np.zeros((lut_size, 3), dtype=np.uint8)
    lut[gids] = colors
    rgb = lut[region_map]
    return plt.imsave(out_path, rgb)


def save_path_plot(
    out_path: str,
    nav_path: List[Tuple[int, int]],
    sem_map: np.ndarray,
    bbox: Optional[Tuple[int, int, int, int]] = None,
) -> str:
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(
        sem_map, cmap=_listed_colormap(256),
        vmin=0, vmax=255, interpolation="nearest",
    )
    if nav_path is not None:
        ys, xs = zip(*nav_path)
        ax.plot(xs, ys, color="cyan", linewidth=0.1, alpha=1.0)
    ax.set_title("Path on Semantic Map")
    ax.set_axis_off()
    return _save_figure(fig, out_path)


def save_costmap_plot(out_path: str, nav_cost: np.ndarray) -> str:
    fig, ax = plt.subplots(figsize=(8, 8))
    cost_vis = np.clip(nav_cost, 0.0, 20.0)
    cost_vis[np.isinf(nav_cost)] = np.nan
    im = ax.imshow(cost_vis, cmap="plasma", vmin=0.0, vmax=20.0, interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Cost")
    ax.set_title("Navigation Cost Map")
    ax.set_axis_off()
    return _save_figure(fig, out_path)


def save_navmap_plot(
    out_path: str,
    nav_map: np.ndarray,
    agent_pos: Optional[Tuple[int, int]] = None,
    goal_pos: Optional[Tuple[int, int]] = None,
) -> str:
    fig, ax = plt.subplots(figsize=(8, 8))
    nav_vis = np.clip(nav_map, 0.0, 10.0)
    nav_vis[np.isinf(nav_map)] = np.nan
    im = ax.imshow(nav_vis, cmap="viridis", vmin=0.0, vmax=10.0, interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Navigability Score")
    if agent_pos is not None:
        ax.plot(agent_pos[1], agent_pos[0], marker="o", color="red", markersize=5,
                label="Agent Position")
    if goal_pos is not None:
        ax.plot(goal_pos[1], goal_pos[0], marker="*", color="gold", markersize=8,
                label="Goal Position")
    ax.set_title("Navigation Map")
    ax.set_axis_off()
    return _save_figure(fig, out_path)
