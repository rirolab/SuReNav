"""Disk-backed map manager.

Loads the semantic map, initial superpixel map, region labels, and region
adjacency from files; supports incremental updates from partial observations
and graph construction for the planners. ``reset()`` re-reads the source
files, restoring the manager to its initial state — used when running many
trials against the same map.
"""

import json
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from fast_slic import Slic
from scipy.ndimage import label as cc_label
from scipy.sparse.csgraph import connected_components
from torch_geometric.data import Data
from torch_geometric.utils import subgraph, to_scipy_sparse_matrix

from _common.labels import HARD_LABELS, INDICES


class IdAllocator:
    """Region-ID allocator that reuses freed IDs (LIFO) before issuing new ones."""

    def __init__(self, start_from: int):
        self.next_id = int(start_from)
        self.free: list[int] = []

    def release(self, ids):
        for rid in ids:
            if rid > 0:
                self.free.append(int(rid))

    def acquire(self, k: int) -> List[int]:
        out: List[int] = []
        for _ in range(k):
            if self.free:
                out.append(self.free.pop())
            else:
                out.append(self.next_id)
                self.next_id += 1
        return out


def _bbox_from_mask(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Exclusive bbox (y0, y1, x0, x1) of True pixels, or None if mask is empty."""
    rows = mask.any(axis=1)
    cols = mask.any(axis=0)
    if not rows.any() or not cols.any():
        return None
    y0 = rows.argmax()
    y1 = len(rows) - rows[::-1].argmax()
    x0 = cols.argmax()
    x1 = len(cols) - cols[::-1].argmax()
    return int(y0), int(y1), int(x0), int(x1)


def _crop_ids_around_traj(traj_yx: np.ndarray, id_map: np.ndarray, margin_px: int) -> np.ndarray:
    """Unique region IDs inside the bbox of ``traj_yx`` expanded by ``margin_px``."""
    y0, x0 = traj_yx.min(0) - margin_px
    y1, x1 = traj_yx.max(0) + margin_px
    y0, x0, y1, x1 = map(int, [
        max(0, y0), max(0, x0),
        min(id_map.shape[0] - 1, y1), min(id_map.shape[1] - 1, x1),
    ])
    return np.unique(id_map[y0:y1 + 1, x0:x1 + 1])


def _adjacency_local_from_patch(
    bbox_in_global: Tuple[int, int, int, int],
    region_map_global: np.ndarray,
    *,
    border: int = 1,
    min_shared_px: int = 3,
) -> List[Tuple[int, int]]:
    """Recompute adjacency within a window, counting shared 4-connected boundary pixels.

    Region pairs with fewer than ``min_shared_px`` shared boundary pixels are
    dropped — this filters out spurious 1-pixel touches.
    """
    H, W = region_map_global.shape
    y0, y1, x0, x1 = bbox_in_global
    y0e = max(0, y0 - border); y1e = min(H, y1 + border)
    x0e = max(0, x0 - border); x1e = min(W, x1 + border)
    r = region_map_global[y0e:y1e, x0e:x1e]

    pairs = []

    a = r[:, :-1]; b = r[:, 1:]
    m = (a != b) & (a > 0) & (b > 0)
    if m.any():
        u = a[m]; v = b[m]
        pairs.append(np.stack([np.minimum(u, v), np.maximum(u, v)], axis=1))

    a = r[:-1, :]; b = r[1:, :]
    m = (a != b) & (a > 0) & (b > 0)
    if m.any():
        u = a[m]; v = b[m]
        pairs.append(np.stack([np.minimum(u, v), np.maximum(u, v)], axis=1))

    if len(pairs) == 0:
        return []

    P = np.concatenate(pairs, axis=0)
    uniq, counts = np.unique(P, axis=0, return_counts=True)
    kept = uniq[counts >= int(min_shared_px)]
    if kept.size == 0:
        return []

    edges = []
    for u, v in kept.tolist():
        edges.append((int(u), int(v)))
        edges.append((int(v), int(u)))
    return sorted(edges)


def region_segmentation_semantic_fast_slic_masked(
    grid: np.ndarray,
    prev_region_patch: np.ndarray,
    update_mask: np.ndarray,
    *,
    target_area: int = 1000,
    compactness: float = 10.0,
    id_alloc: Optional[IdAllocator] = None,
    fallback_next_rid_start: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[int, int]]:
    """Re-segment masked pixels into fresh region IDs (full replacement).

    For each semantic label inside ``update_mask``, find 8-connected components.
    Components below ``target_area`` pixels become a single region; larger ones
    are split further by fast_slic. Pixels outside ``update_mask`` keep their
    previous region ID.
    """
    assert grid.shape == prev_region_patch.shape == update_mask.shape
    out_region = prev_region_patch.copy()
    new_region_lbl: Dict[int, int] = {}

    if not update_mask.any():
        return out_region, new_region_lbl

    labels = np.unique(grid[update_mask])
    for lbl in labels:
        if lbl < 0:
            continue
        mask_lbl = (grid == lbl) & update_mask
        if not mask_lbl.any():
            continue
        cc_map, n_cc = cc_label(mask_lbl, structure=np.ones((3, 3), dtype=np.uint8))
        for cc_id in range(1, n_cc + 1):
            cc = (cc_map == cc_id)
            pix_cnt = int(cc.sum())
            ys, xs = np.where(cc)
            y0, y1 = ys.min(), ys.max()
            x0, x1 = xs.min(), xs.max()
            bbox_area = (y1 - y0 + 1) * (x1 - x0 + 1)

            if pix_cnt < target_area:
                new_ids = id_alloc.acquire(1) if id_alloc is not None else [int(fallback_next_rid_start)]
                if id_alloc is None:
                    fallback_next_rid_start += 1
                out_region[cc] = new_ids[0]
                new_region_lbl[new_ids[0]] = int(lbl)
                continue

            inner = cc[y0:y1 + 1, x0:x1 + 1]
            dummy_rgb = (inner.astype(np.uint8) * 255)
            dummy_rgb = np.repeat(dummy_rgb[..., None], 3, axis=-1)

            num_components = max(1, int(np.ceil(bbox_area / float(target_area))))
            slic = Slic(num_components=num_components, compactness=compactness)
            seg = slic.iterate(dummy_rgb).astype(np.int32)

            roi_ids = seg[inner]
            uniq_local = np.unique(roi_ids)
            if id_alloc is not None:
                new_ids = id_alloc.acquire(len(uniq_local))
            else:
                base = int(fallback_next_rid_start)
                new_ids = [base + i for i in range(len(uniq_local))]
                fallback_next_rid_start = base + len(uniq_local)

            lut = {int(u): int(new_ids[i]) for i, u in enumerate(uniq_local.tolist())}
            for i, u in enumerate(uniq_local.tolist()):
                new_region_lbl[int(new_ids[i])] = int(lbl)

            mapped = np.full_like(seg, -1, dtype=np.int32)
            for u in uniq_local.tolist():
                mapped[seg == u] = lut[int(u)]
            out_region[y0:y1 + 1, x0:x1 + 1][inner] = mapped[inner]

    return out_region, new_region_lbl


def incremental_update_with_new_map(
    sem_map: np.ndarray,
    region_map: np.ndarray,
    region_lbl: Dict[int, int],
    adjacency: Dict[int, Set[int]],
    used_ids: Set[int],
    id_alloc: IdAllocator,
    new_map: np.ndarray,
    center_pos: Tuple[int, int],
    *,
    crop_size: int = 301,
    target_area: int = 1000,
    compactness: float = 10.0,
    margin_guard: int = 3,
) -> Tuple[np.ndarray, Dict[int, int], Dict[int, Set[int]], Set[int], Tuple[int, int, int, int]]:
    """Apply a partial-observation update to the full map state.

    Steps:
      1. Locate region IDs touched by the new observation.
      2. Compute the ROI bbox and per-pixel update mask.
      3. Release affected IDs back into the allocator; clean up labels/adjacency.
      4. Accumulate new semantic values into ``sem_map`` (in-place, overlapping only).
      5. Re-segment the masked ROI via fast_slic; new IDs prefer reused IDs from the allocator.
      6. Rebuild adjacency within the affected window.
    """
    H, W = sem_map.shape
    cy, cx = map(int, center_pos)
    h, w = crop_size, crop_size

    y0n = cy - h // 2; x0n = cx - w // 2
    y1n = y0n + h; x1n = x0n + w
    y0g, x0g = max(0, y0n), max(0, x0n)
    y1g, x1g = min(H, y1n), min(W, x1n)

    if (y1g <= y0g) or (x1g <= x0g):
        return region_map, region_lbl, adjacency, used_ids, (0, 0, 0, 0)

    old_roi = sem_map[y0g:y1g, x0g:x1g].copy()
    new_roi = new_map.copy()
    assert new_roi.shape == old_roi.shape, f"shape mismatch: {new_roi.shape} vs {old_roi.shape}"
    valid_roi = (new_roi >= 0)

    if not valid_roi.any():
        return region_map, region_lbl, adjacency, used_ids, (0, 0, 0, 0)

    diff_mask = valid_roi & (new_roi != old_roi)
    if not diff_mask.any():
        return region_map, region_lbl, adjacency, used_ids, (0, 0, 0, 0)

    sem_map[y0g:y1g, x0g:x1g][diff_mask] = new_roi[diff_mask]
    reg_roi = region_map[y0g:y1g, x0g:x1g]
    changed_ids = np.unique(reg_roi[diff_mask])
    changed_ids = changed_ids[changed_ids > 0]
    if changed_ids.size == 0:
        return region_map, region_lbl, adjacency, used_ids, (0, 0, 0, 0)

    update_mask_full = np.isin(region_map, changed_ids)
    bb = _bbox_from_mask(update_mask_full)
    if bb is None:
        return region_map, region_lbl, adjacency, used_ids, (y0n, y1n, x0n, x1n)

    y0, y1, x0, x1 = bb

    freed = set(int(i) for i in changed_ids.tolist()) & used_ids
    if freed:
        used_ids.difference_update(freed)
        id_alloc.release(freed)
        for rid in freed:
            region_lbl.pop(int(rid), None)
            adjacency.pop(int(rid), None)
        for u, nbrs in list(adjacency.items()):
            if nbrs & freed:
                nbrs.difference_update(freed)
                adjacency[u] = nbrs

    sem_roi = sem_map[y0:y1, x0:x1].copy()
    prev_region_patch = region_map[y0:y1, x0:x1].copy()
    update_mask_roi = update_mask_full[y0:y1, x0:x1]
    fallback_next = int(region_map.max()) + 1

    new_region_patch, new_lbl_map = region_segmentation_semantic_fast_slic_masked(
        grid=sem_roi,
        prev_region_patch=prev_region_patch,
        update_mask=update_mask_roi,
        target_area=target_area,
        compactness=compactness,
        id_alloc=id_alloc,
        fallback_next_rid_start=fallback_next,
    )

    region_map[y0:y1, x0:x1] = new_region_patch
    for rid, lbl in new_lbl_map.items():
        region_lbl[int(rid)] = int(lbl)
    new_ids = np.unique(new_region_patch)
    new_ids = new_ids[new_ids > 0]
    used_ids.update(int(i) for i in new_ids.tolist())

    y0e = max(0, y0 - margin_guard); y1e = min(H, y1 + margin_guard)
    x0e = max(0, x0 - margin_guard); x1e = min(W, x1 + margin_guard)

    win_ids = np.unique(region_map[y0e:y1e, x0e:x1e])
    win_ids = win_ids[win_ids > 0]
    win_ids_set = set(int(i) for i in win_ids.tolist())

    for u in win_ids_set:
        old_nbrs = adjacency.get(u, set())
        adjacency[u] = {v for v in old_nbrs if v not in win_ids_set}

    new_edges = _adjacency_local_from_patch((y0, y1, x0, x1), region_map, border=margin_guard)
    for u, v in new_edges:
        adjacency.setdefault(u, set()).add(v)

    return region_map, region_lbl, adjacency, used_ids, (y0, y1, x0, x1)


def build_single_graph(
    sem_map: np.ndarray,
    sp_map: np.ndarray,
    label_dict: Dict[int, int],
    adj_pairs: List[Tuple[int, int]],
    center_pix: Tuple[int, int],
    start_pix: Tuple[int, int],
    goal_pix: Tuple[int, int],
    *,
    num_classes: int = 6,
    labels_are_one_based: bool = False,
    exclude_labels: Optional[List[int]] = None,
    crop_margin_px: Optional[int] = None,
    prune_connected_to_start: bool = True,
) -> Tuple[Data, Dict[int, int], Dict[int, int]]:
    """Build a PyG ``Data`` for the current region-adjacency graph.

    Notes:
        - Undirected edges are deduplicated via an unordered set, then expanded
          bidirectionally — guarantees a clean edge_index.
        - When ``prune_connected_to_start`` is set, only nodes reachable from
          the start node are kept; the id-to-local mapping is rebuilt to reflect
          the pruned node order.
    """
    if exclude_labels is None:
        exclude_labels = list(HARD_LABELS)

    H, W = sp_map.shape
    cy, cx = map(int, center_pix); sy, sx = map(int, start_pix); gy, gx = map(int, goal_pix)
    robot_gid = int(sp_map[cy, cx])
    goal_gid = int(sp_map[gy, gx])

    if crop_margin_px is not None and robot_gid > 0 and goal_gid > 0:
        traj_yx = np.array([start_pix, goal_pix], dtype=np.int32)
        keep_ids = _crop_ids_around_traj(traj_yx, sp_map, margin_px=crop_margin_px)
    else:
        keep_ids = np.unique(sp_map)
    keep_ids = keep_ids[keep_ids > 0]

    def _cls_of(gid: int) -> int:
        c = int(label_dict[int(gid)])
        return (c - 1) if labels_are_one_based else c

    keep_ids = np.array(
        [int(g) for g in keep_ids.tolist() if _cls_of(int(g)) not in exclude_labels],
        dtype=np.int64,
    )
    assert keep_ids.size > 0, "keep_ids is empty after filtering; check exclude_labels or inputs."

    id2local: Dict[int, int] = {int(gid): i for i, gid in enumerate(keep_ids.tolist())}
    local2id: Dict[int, int] = {v: k for k, v in id2local.items()}
    N = keep_ids.size

    ys, xs = np.mgrid[:H, :W]
    flat_ids = sp_map.reshape(-1)
    mask = np.isin(flat_ids, keep_ids)
    ids_keep = flat_ids[mask]
    ys_keep = ys.reshape(-1)[mask].astype(np.float32)
    xs_keep = xs.reshape(-1)[mask].astype(np.float32)

    local_idx = np.vectorize(id2local.__getitem__, otypes=[np.int64])(ids_keep)
    counts = np.bincount(local_idx, minlength=N).astype(np.float32)
    assert np.all(counts > 0), "each keep id must have at least 1 pixel"
    sumy = np.bincount(local_idx, weights=ys_keep, minlength=N)
    sumx = np.bincount(local_idx, weights=xs_keep, minlength=N)
    centroids = np.stack([sumy / counts, sumx / counts], axis=1)

    x = np.zeros((N, num_classes + 2), dtype=np.float32)
    cls_idx = np.array([_cls_of(int(g)) for g in keep_ids], dtype=np.int64)
    assert np.all((0 <= cls_idx) & (cls_idx < num_classes)), \
        f"class indices out of range 0..{num_classes-1}, got {cls_idx.min()}..{cls_idx.max()}"
    x[np.arange(N), cls_idx] = 1.0
    if robot_gid in id2local:
        x[id2local[robot_gid], num_classes + 0] = 1.0
    if goal_gid in id2local:
        x[id2local[goal_gid], num_classes + 1] = 1.0

    id_set = set(int(g) for g in keep_ids.tolist())
    base_pairs = set()
    for u, v in adj_pairs:
        u = int(u); v = int(v)
        if u == v or (u not in id_set) or (v not in id_set):
            continue
        a, b = (u, v) if u < v else (v, u)
        base_pairs.add((a, b))

    if len(base_pairs) == 0:
        raise ValueError("No edges remain within keep_ids; check adj_pairs or crop settings.")

    undirected = []
    for a, b in base_pairs:
        undirected.append((id2local[a], id2local[b]))
        undirected.append((id2local[b], id2local[a]))
    edge_index = torch.tensor(undirected, dtype=torch.long).t().contiguous()

    ci = centroids[edge_index[0].cpu().numpy()]
    cj = centroids[edge_index[1].cpu().numpy()]
    euclid = np.linalg.norm(ci - cj, axis=1, keepdims=True) * 0.2
    edge_attr = torch.from_numpy(np.hstack([euclid])).float()

    data = Data(
        x=torch.from_numpy(x),
        edge_index=edge_index,
        edge_attr=edge_attr,
        pos=torch.from_numpy(centroids.astype(np.float32)),
    )

    assert robot_gid in id2local or goal_gid in id2local, \
        f"robot_gid {robot_gid} or goal_gid {goal_gid} not in keep_ids {keep_ids.tolist()}"

    if robot_gid in id2local:
        data.start_idx = torch.tensor([id2local[robot_gid]], dtype=torch.long)
    if goal_gid in id2local:
        data.goal_idx = torch.tensor([id2local[goal_gid]], dtype=torch.long)

    data.gid = torch.tensor([int(g) for g in keep_ids.tolist()], dtype=torch.long)
    data.lid = torch.arange(N, dtype=torch.long)
    data.node_labels = torch.tensor([int(c) for c in cls_idx.tolist()], dtype=torch.long)
    data.constraint_mask = torch.tensor(
        [0 if int(c) == INDICES["sidewalk"] else 1 for c in cls_idx.tolist()],
        dtype=torch.long,
    )

    if prune_connected_to_start and hasattr(data, "start_idx") and hasattr(data, "goal_idx"):
        Nn = data.num_nodes
        mat = to_scipy_sparse_matrix(data.edge_index, num_nodes=Nn)
        _, comp = connected_components(mat, directed=False)
        s = int(data.start_idx.item()); g = int(data.goal_idx.item())

        if comp[s] != comp[g]:
            print("[WARN] Skip pruning: start and goal are in different components.")
        else:
            node_mask = torch.from_numpy(comp == comp[s])
            new_ei, new_ea = subgraph(
                node_mask, data.edge_index, data.edge_attr,
                relabel_nodes=True, num_nodes=Nn,
            )
            for key in ["x", "pos", "gid", "lid", "node_labels", "constraint_mask"]:
                data[key] = data[key][node_mask]
            old2new = -torch.ones(Nn, dtype=torch.long)
            old2new[node_mask] = torch.arange(int(node_mask.sum()))
            data.start_idx = old2new[data.start_idx]
            data.goal_idx = old2new[data.goal_idx]
            data.edge_index = new_ei
            data.edge_attr = new_ea

    final_keep_gids = data.gid.tolist()
    id2local = {int(gid): i for i, gid in enumerate(final_keep_gids)}
    local2id = {v: k for k, v in id2local.items()}
    data.lid = torch.arange(data.num_nodes, dtype=torch.long)

    N = data.num_nodes
    data.y = torch.zeros(N, dtype=torch.float)
    data.relax_mask = torch.zeros(N, dtype=torch.float32)
    data.constraint_mask = data.constraint_mask.to(torch.float32)
    data.aug_region = torch.tensor([], dtype=torch.long)
    data.aug_label = torch.tensor([], dtype=torch.long)
    data.map_id = 0
    data.traj_id = ""

    return data, id2local, local2id


class MapManager:
    """Disk-backed map manager (multi-trial reuse via ``reset()``).

    Loads ``sem_map``, ``sp_map``, ``region_lbl``, and ``adjacency`` from
    files. Supports incremental updates from partial observations and graph
    construction. Call ``reset()`` to restore the original on-disk state.
    """

    def __init__(
        self,
        sem_map_path: str,
        sp_map_path: str,
        region_lbl_json: str,
        adjacency_json: str,
        *,
        num_classes: int = 6,
        labels_are_one_based: bool = False,
    ):
        self.sem_map_path = str(sem_map_path)
        self.sp_map_path = str(sp_map_path)
        self.region_lbl_json = str(region_lbl_json)
        self.adjacency_json = str(adjacency_json)

        self.sem_map: np.ndarray = np.load(self.sem_map_path)
        self.sp_map: np.ndarray = np.load(self.sp_map_path)
        assert self.sem_map.shape == self.sp_map.shape, "sem_map/sp_map shape mismatch"

        self.region_map: np.ndarray = self.sp_map.copy()

        with open(self.region_lbl_json, "r") as f:
            _lbl = json.load(f)
        self.region_lbl: Dict[int, int] = {int(k): int(v) for k, v in _lbl.items()}

        with open(self.adjacency_json, "r") as f:
            _adj = json.load(f)
        self.adjacency: Dict[int, Set[int]] = {
            int(k): set(int(x) for x in v) for k, v in _adj.items()
        }

        initial_used = np.unique(self.region_map)
        self.used_ids: Set[int] = set(int(i) for i in initial_used.tolist() if int(i) > 0)
        self.id_alloc = IdAllocator(start_from=int(self.region_map.max()) + 1)

        self.num_classes = int(num_classes)
        self.labels_are_one_based = bool(labels_are_one_based)
        self.bbox = None

    @staticmethod
    def _adj_pairs_from_adjacency(adjacency: Dict[int, Set[int]]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for u, nbrs in adjacency.items():
            for v in nbrs:
                if u != v:
                    pairs.append((int(u), int(v)))
                    pairs.append((int(v), int(u)))
        return pairs

    def reset(self) -> None:
        self.sem_map = np.load(self.sem_map_path)
        self.region_map = np.load(self.sp_map_path)
        with open(self.region_lbl_json, "r") as f:
            _lbl = json.load(f)
        self.region_lbl = {int(k): int(v) for k, v in _lbl.items()}
        with open(self.adjacency_json, "r") as f:
            _adj = json.load(f)
        self.adjacency = {int(k): set(int(x) for x in v) for k, v in _adj.items()}
        initial_used = np.unique(self.region_map)
        self.used_ids = set(int(i) for i in initial_used.tolist() if int(i) > 0)
        self.id_alloc = IdAllocator(start_from=int(self.region_map.max()) + 1)
        self.bbox = None

    def update_with_observation(
        self,
        new_map: np.ndarray,
        center_pos: Tuple[int, int],
        *,
        target_area: int = 1000,
        compactness: float = 10.0,
        margin_guard: int = 3,
    ) -> None:
        """Apply a partial-observation update in place (full-replace, no change mask)."""
        (
            self.region_map, self.region_lbl, self.adjacency,
            self.used_ids, self.bbox,
        ) = incremental_update_with_new_map(
            sem_map=self.sem_map,
            region_map=self.region_map,
            region_lbl=self.region_lbl,
            adjacency=self.adjacency,
            used_ids=self.used_ids,
            id_alloc=self.id_alloc,
            new_map=new_map,
            center_pos=center_pos,
            target_area=target_area,
            compactness=compactness,
            margin_guard=margin_guard,
        )

    def build_graph(
        self,
        center_pix: Tuple[int, int],
        start_pix: Tuple[int, int],
        goal_pix: Tuple[int, int],
        *,
        crop_margin_px: Optional[int] = None,
        exclude_labels: Optional[List[int]] = None,
        prune_connected_to_start: bool = True,
    ) -> Tuple[Data, Dict[int, int], Dict[int, int]]:
        adj_pairs = self._adj_pairs_from_adjacency(self.adjacency)
        return build_single_graph(
            sem_map=self.sem_map,
            sp_map=self.region_map,
            label_dict=self.region_lbl,
            adj_pairs=adj_pairs,
            center_pix=center_pix,
            start_pix=start_pix,
            goal_pix=goal_pix,
            num_classes=self.num_classes,
            labels_are_one_based=self.labels_are_one_based,
            exclude_labels=exclude_labels,
            crop_margin_px=crop_margin_px,
            prune_connected_to_start=prune_connected_to_start,
        )

    def update_and_build(
        self,
        new_map: np.ndarray,
        center_pos: Tuple[int, int],
        start_pix: Tuple[int, int],
        goal_pix: Tuple[int, int],
        *,
        target_area: int = 1000,
        compactness: float = 10.0,
        margin_guard: int = 3,
        crop_margin_px: Optional[int] = None,
        exclude_labels: Optional[List[int]] = None,
        prune_connected_to_start: bool = True,
    ) -> Tuple[Data, Dict[int, int], Dict[int, int]]:
        self.update_with_observation(
            new_map=new_map,
            center_pos=center_pos,
            target_area=target_area,
            compactness=compactness,
            margin_guard=margin_guard,
        )
        return self.build_graph(
            center_pix=center_pos,
            start_pix=start_pix,
            goal_pix=goal_pix,
            crop_margin_px=crop_margin_px,
            exclude_labels=exclude_labels,
            prune_connected_to_start=prune_connected_to_start,
        )
