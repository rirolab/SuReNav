"""In-memory map manager.

Accepts pre-loaded numpy arrays / dicts at construction time and makes
internal copies. Its ``reset()`` deliberately raises ``NotImplementedError``
— intended for per-job use where the same arrays may have been hand-modified
upstream and reusing them across trials would silently leak state.

The underlying segmentation / graph-building helpers are shared with
:mod:`mapmanager_disk`.
"""

from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from torch_geometric.data import Data

from eval.maps.mapmanager_disk import (
    IdAllocator,
    build_single_graph,
    incremental_update_with_new_map,
)


class MapManagerFromFile:
    """In-memory map manager (per-job isolation; ``reset()`` disabled)."""

    def __init__(
        self,
        sem_map: np.ndarray,
        sp_map: np.ndarray,
        region_lbl: Dict,
        adjacency: Dict,
        *,
        num_classes: int = 6,
        labels_are_one_based: bool = False,
    ):
        self.sem_map = sem_map.copy()
        self.sp_map = sp_map.copy()
        assert self.sem_map.shape == self.sp_map.shape, "sem_map/sp_map shape mismatch"

        self.region_map: np.ndarray = self.sp_map.copy()
        self.region_lbl: Dict[int, int] = {int(k): int(v) for k, v in region_lbl.items()}
        self.adjacency: Dict[int, Set[int]] = {
            int(k): set(int(x) for x in v) for k, v in adjacency.items()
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
        raise NotImplementedError(
            "reset() is intentionally disabled on MapManagerFromFile to avoid "
            "silently leaking state across per-job trials. Construct a fresh "
            "instance instead."
        )

    def update_with_observation(
        self,
        new_map: np.ndarray,
        center_pos: Tuple[int, int],
        *,
        target_area: int = 1000,
        compactness: float = 10.0,
        margin_guard: int = 3,
    ) -> None:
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
