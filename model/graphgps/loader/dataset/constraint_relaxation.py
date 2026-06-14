"""ConstRelax dataset.

Builds PyG `Data` objects from collected human trajectories overlaid on
superpixel-segmented urban maps. Each graph carries:

- `x` (N, 13): one-hot semantic class + start/goal flags.
- `edge_attr` (E, 1): Euclidean centroid distance in meters.
- `pos` (N, 2): pixel-space centroids.
- `y` (N,): mask of nodes on the ground-truth path.
- `relax_mask` (N,): mask of nodes whose semantic class is *not* sidewalk along
  the ground-truth path (i.e., constraint-relaxing nodes).
- `constraint_mask` (N,): mask of every non-sidewalk node in the cropped graph.
- `path_seq_lid` (L,): ordered local node ids along the GT path; used by
  `DynamicStartFromPathSeq` to resample the partial trajectory.
- `start_idx`, `goal_idx`, `node_labels`, `traj_id`, `map_id`,
  `aug_region`, `aug_label`, `gid`, `lid`.

The dataset crops each map to a tight bounding box around the recorded path
(plus `margin_px`), prunes building/water nodes, and keeps only the connected
component that contains the start node.
"""

import json
import os.path as osp
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.utils import subgraph, to_scipy_sparse_matrix
from tqdm import tqdm

from _common.aug_schema import iter_aug_changes
from _common.labels import INDICES

NUM_SEMANTIC_CLASSES = 11


def _connected_components(edge_index: torch.Tensor, num_nodes: int) -> np.ndarray:
    adj = to_scipy_sparse_matrix(edge_index, num_nodes=num_nodes)
    _, labels = sp.csgraph.connected_components(adj, directed=False,
                                                return_labels=True)
    return labels


def _prune_to_start_component(data: Data) -> Tuple[Data, torch.Tensor]:
    """Keep only the connected component containing the start node.

    Returns the pruned `data` and `old2new`, a long tensor where index `i`
    gives the new local id of the old node `i` (or -1 if dropped).
    """
    comp = torch.from_numpy(_connected_components(data.edge_index,
                                                  data.num_nodes)).long()
    sg_comp = comp[data.start_idx.item()]
    node_mask = (comp == sg_comp)

    new_edge_index, new_edge_attr = subgraph(
        node_mask, data.edge_index, data.edge_attr,
        relabel_nodes=True, num_nodes=data.num_nodes)

    for key in ('x', 'pos', 'y', 'relax_mask', 'constraint_mask'):
        if hasattr(data, key):
            setattr(data, key, getattr(data, key)[node_mask])

    old2new = torch.full_like(comp, -1, dtype=torch.long)
    old2new[node_mask] = torch.arange(node_mask.sum())
    data.start_idx = old2new[data.start_idx]
    data.goal_idx = old2new[data.goal_idx]
    data.edge_index = new_edge_index
    data.edge_attr = new_edge_attr
    return data, old2new


def _superpixel_to_graph(
    sp_map: np.ndarray,
    label_dict: Dict[str, int],
    adj_pairs: List[Tuple[int, int]],
    start_gid: int,
    goal_gid: int,
    num_classes: int,
    keep_ids: np.ndarray,
) -> Tuple[Data, Dict[int, int]]:
    keep_ids = np.asarray(keep_ids, dtype=np.int64)
    id2local = {gid: i for i, gid in enumerate(keep_ids)}
    N = keep_ids.size

    H, W = sp_map.shape
    ys, xs = np.mgrid[:H, :W].reshape(2, -1)
    flat_ids = sp_map.reshape(-1)
    mask_keep = np.isin(flat_ids, keep_ids)
    ids_keep = flat_ids[mask_keep]
    ys_keep = ys[mask_keep]
    xs_keep = xs[mask_keep]

    local_idx = np.vectorize(id2local.__getitem__, otypes=[np.int64])(ids_keep)
    counts = np.bincount(local_idx, minlength=N)
    if not np.all(counts > 0):
        raise ValueError("Every kept superpixel must contain at least one pixel.")
    sumy = np.bincount(local_idx, weights=ys_keep, minlength=N)
    sumx = np.bincount(local_idx, weights=xs_keep, minlength=N)
    centroids = np.stack([sumy / counts, sumx / counts], axis=1)

    # Node features: one-hot class + start + goal.
    x = np.zeros((N, num_classes + 2), np.float32)
    cls_idx = np.fromiter((label_dict[str(gid)] for gid in keep_ids),
                          dtype=np.int64, count=N)
    if not (np.all(cls_idx >= 0) and np.all(cls_idx < num_classes)):
        raise ValueError("Invalid semantic class indices in label_dict.")
    x[np.arange(N), cls_idx] = 1.0
    x[id2local[start_gid], num_classes] = 1.0
    x[id2local[goal_gid], num_classes + 1] = 1.0

    undirected = set()
    for u, v in adj_pairs:
        if u in id2local and v in id2local and u != v:
            undirected.add((u, v))
            undirected.add((v, u))
    edge_index = torch.tensor(
        [(id2local[u], id2local[v]) for u, v in undirected],
        dtype=torch.long).t().contiguous()

    ci = centroids[edge_index[0].numpy()]
    cj = centroids[edge_index[1].numpy()]
    # 0.2 m/pixel scaling matches the data-collection setup.
    euclid = np.linalg.norm(ci - cj, axis=1, keepdims=True) * 0.2
    edge_attr = torch.from_numpy(euclid).float()

    data = Data(
        x=torch.from_numpy(x),
        edge_index=edge_index,
        edge_attr=edge_attr,
        pos=torch.from_numpy(centroids.astype(np.float32)),
        start_idx=torch.tensor([id2local[start_gid]], dtype=torch.long),
        goal_idx=torch.tensor([id2local[goal_gid]], dtype=torch.long),
    )
    return data, id2local


def _pix2sp(traj: np.ndarray, sp_map: np.ndarray) -> List[int]:
    ids = sp_map[traj[:, 0].astype(int), traj[:, 1].astype(int)]
    uniq = [int(ids[0])]
    for v in ids[1:]:
        if v != uniq[-1]:
            uniq.append(int(v))
    return uniq


def _crop_ids(traj: np.ndarray, sp_map: np.ndarray, margin_px: int) -> np.ndarray:
    y0, x0 = traj.min(0) - margin_px
    y1, x1 = traj.max(0) + margin_px
    y0, x0, y1, x1 = map(int, [
        max(0, y0), max(0, x0),
        min(sp_map.shape[0] - 1, y1),
        min(sp_map.shape[1] - 1, x1),
    ])
    return np.unique(sp_map[y0:y1 + 1, x0:x1 + 1])


def _apply_aug(aug_type, aug_detail, region_lbl: Dict[str, int],
               aug_region: List[int], aug_label: List[int]) -> None:
    """Apply a recorded augmentation to `region_lbl` in place.

    Schema dispatch is shared with
    ``eval/metrics/humanlikeness.py::_apply_augmentation`` and
    ``eval/run_humanlike.py`` via ``_common.aug_schema.iter_aug_changes``.
    Rids are assumed to reference the current post-processed superpixel map
    (no split/merge translation).
    """
    for rid, new_label in iter_aug_changes(aug_type, aug_detail):
        region_lbl[str(rid)] = new_label
        aug_region.append(rid)
        aug_label.append(new_label)


class ConstRelax(InMemoryDataset):
    """Constraint-relaxation pathfinding dataset."""

    def __init__(self, root: str, split: str = 'train', margin_px: int = 300,
                 transform=None, pre_transform=None,
                 processed_dir_override: Optional[str] = None):
        self.split = split
        self.margin_px = margin_px
        self._processed_dir_override = processed_dir_override
        print(f"Loading ConstRelax dataset from {root}, split: {split}, "
              f"margin_px: {margin_px}")
        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def processed_file_names(self):
        return [f'{self.split}.pt']

    @property
    def processed_dir(self) -> str:
        if self._processed_dir_override:
            return self._processed_dir_override
        return osp.join(self.root, 'processed')

    def process(self):
        split_file = Path(self.root) / 'split.json'
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")
        with open(split_file) as f:
            map_ids = json.load(f)[self.split]

        data_list: List[Data] = []
        for idx in tqdm(map_ids, desc=f"Processing {self.split} dataset"):
            maps_dir = Path(self.root) / 'processed_maps'

            sp_map = np.load(maps_dir / f'map/{idx}.npy')
            with open(maps_dir / f'region_lbl/{idx}.json') as f:
                label_dict = json.load(f)
            with open(maps_dir / f'adjacency/{idx}.json') as f:
                adj_dict = json.load(f)

            adj_pairs: Set[Tuple[int, int]] = set()
            for u, vs in adj_dict.items():
                u = int(u)
                for v in vs:
                    v = int(v)
                    if u != v:
                        adj_pairs.add((u, v))
                        adj_pairs.add((v, u))
            adj_pairs_list = list(adj_pairs)

            for traj_dir in [
                Path(self.root) / 'collected' / idx / 'orig',
                Path(self.root) / 'collected' / idx / 'aug',
            ]:
                for tfile in sorted(traj_dir.glob('*.json')):
                    with open(tfile) as f:
                        traj_data = json.load(f)

                    start = np.array(traj_data['start'], dtype=np.int32)
                    goal = np.array(traj_data['goal'], dtype=np.int32)
                    traj = np.array(traj_data['trajectory'], dtype=np.int32)
                    full_traj = np.vstack((start, traj, goal))[:, ::-1]

                    region_lbl = label_dict.copy()
                    aug_region: List[int] = []
                    aug_label: List[int] = []

                    _apply_aug(traj_data.get("prev_aug_type"),
                               traj_data.get("prev_aug_detail"),
                               region_lbl, aug_region, aug_label)
                    _apply_aug(traj_data.get("aug_type"),
                               traj_data.get("aug_detail"),
                               region_lbl, aug_region, aug_label)

                    sp_path_global = _pix2sp(full_traj, sp_map)
                    keep = _crop_ids(full_traj, sp_map, self.margin_px)
                    keep = [gid for gid in keep
                            if region_lbl[str(gid)] != INDICES["building"]
                            and region_lbl[str(gid)] != INDICES["water"]]
                    for g in sp_path_global:
                        if g not in keep:
                            raise ValueError(
                                f"Superpixel {g} not in keep_ids; widen the "
                                f"crop margin or check the trajectory.")

                    data, id2local = _superpixel_to_graph(
                        sp_map, region_lbl, adj_pairs_list,
                        start_gid=sp_path_global[0],
                        goal_gid=sp_path_global[-1],
                        num_classes=NUM_SEMANTIC_CLASSES,
                        keep_ids=np.asarray(keep, dtype=np.int64),
                    )

                    sp_path = [g for g in sp_path_global if g in id2local]
                    pre_path_lids = torch.tensor(
                        [id2local[g] for g in sp_path], dtype=torch.long)

                    path_mask = np.zeros(data.num_nodes, np.float32)
                    path_mask[[id2local[g] for g in sp_path]] = 1.0
                    data.y = torch.tensor(path_mask, dtype=torch.float)

                    relax_mask = torch.zeros(data.num_nodes, dtype=torch.float32)
                    for g in sp_path:
                        if region_lbl[str(g)] != INDICES["sidewalk"]:
                            relax_mask[id2local[g]] = 1.0
                    data.relax_mask = relax_mask

                    constraint_mask = torch.zeros(data.num_nodes, dtype=torch.float32)
                    for g in keep:
                        if region_lbl[str(g)] != INDICES["sidewalk"]:
                            constraint_mask[id2local[g]] = 1.0
                    data.constraint_mask = constraint_mask

                    data.start_idx = torch.tensor([id2local[sp_path[0]]], dtype=torch.long)
                    data.goal_idx = torch.tensor([id2local[sp_path[-1]]], dtype=torch.long)

                    data, old2new = _prune_to_start_component(data)
                    if data is None or data.num_nodes < 10:
                        print(f"Skipping {tfile.stem}: insufficient nodes "
                              f"({data.num_nodes if data is not None else 'None'})")
                        continue

                    data.traj_id = tfile.stem
                    data.map_id = idx

                    gid_arr = torch.tensor(list(id2local.keys()), dtype=torch.long)
                    lid_arr = torch.tensor(list(id2local.values()), dtype=torch.long)
                    new_lids = old2new[lid_arr]
                    mapped = old2new[pre_path_lids]
                    data.path_seq_lid = mapped[mapped >= 0]
                    keep_mask = new_lids >= 0
                    data.gid = gid_arr[keep_mask]
                    data.lid = new_lids[keep_mask]

                    node_labels = torch.zeros(data.num_nodes, dtype=torch.long)
                    for g, l in zip(data.gid, data.lid):
                        node_labels[l] = region_lbl[str(int(g))]
                    data.node_labels = node_labels

                    data.aug_region = torch.tensor(aug_region, dtype=torch.long)
                    data.aug_label = torch.tensor(aug_label, dtype=torch.long)
                    data_list.append(data)

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])
