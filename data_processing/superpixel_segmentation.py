"""Per-semantic-class fast-SLIC superpixel segmentation (paper §IV-B).

For each semantic label, the connected components of that label are isolated
and partitioned by fast-SLIC so that no superpixel ever spans multiple
labels. Output is a dense 1-based ``region_map`` plus a ``region_lbl`` dict
(region ID → label ID) and a 4-neighbour ``adjacency`` graph.

Usage:
    python -m data_processing.superpixel_segmentation \\
        --input  /path/to/Map.npy \\
        --out_region_map /path/to/Map_region.npy \\
        --out_region_lbl /path/to/Map_region_lbl.json \\
        --out_adjacency  /path/to/Map_adjacency.json
"""

import argparse
import json
import time
from collections import defaultdict
from typing import Dict, Tuple

import numpy as np
from fast_slic import Slic
from scipy.ndimage import label as cc_label


def region_segmentation_semantic_fast_slic(
    grid: np.ndarray,
    target_area: int = 1000,
    compactness: float = 10.0,
) -> Tuple[np.ndarray, Dict[int, int], Dict[int, set]]:
    """Run per-class fast-SLIC over a semantic label map.

    Args:
        grid: (H, W) int label map.
        target_area: target pixel count per superpixel. Components smaller
            than this become a single region (no SLIC).
        compactness: fast-SLIC compactness parameter (higher = boxier).

    Returns:
        region_map: (H, W) int32, 1-based region IDs (``-1`` for unlabeled).
        region_lbl: {region_id: label_id}.
        adjacency: {region_id: set(neighbour_id)} (4-neighbour, undirected).
    """
    H, W = grid.shape
    region_map = np.full((H, W), fill_value=-1, dtype=np.int32)
    region_lbl: Dict[int, int] = {}
    next_rid = 1

    for lbl in np.unique(grid):
        if lbl < 0:
            continue
        mask_lbl = (grid == lbl)
        if not mask_lbl.any():
            continue

        cc_map, n_cc = cc_label(mask_lbl)
        for cc_id in range(1, n_cc + 1):
            cc = (cc_map == cc_id)
            pix_cnt = int(cc.sum())
            ys, xs = np.where(cc)
            y0, y1 = ys.min(), ys.max()
            x0, x1 = xs.min(), xs.max()
            bbox_area = (y1 - y0 + 1) * (x1 - x0 + 1)

            if pix_cnt < target_area:
                region_map[cc] = next_rid
                region_lbl[next_rid] = int(lbl)
                next_rid += 1
                continue

            crop_mask = cc[y0:y1 + 1, x0:x1 + 1]
            dummy_rgb = np.stack([crop_mask] * 3, axis=-1).astype(np.uint8) * 255

            num_components = max(1, int(np.ceil(bbox_area / target_area)))
            slic = Slic(num_components=num_components, compactness=compactness)
            seg = slic.iterate(dummy_rgb).astype(np.int32)

            inner = crop_mask.astype(bool)
            roi_ids = seg[inner]
            uniq_local = np.unique(roi_ids)
            lut_size = int(uniq_local.max()) + 1
            lut = np.full(lut_size, -1, dtype=np.int32)
            lut[uniq_local] = np.arange(next_rid, next_rid + uniq_local.size, dtype=np.int32)

            mapped = np.full_like(seg, -1, dtype=np.int32)
            mapped[inner] = lut[roi_ids]
            region_map[y0:y1 + 1, x0:x1 + 1][inner] = mapped[inner]

            for gid in range(next_rid, next_rid + uniq_local.size):
                region_lbl[int(gid)] = int(lbl)
            next_rid += int(uniq_local.size)

    adjacency: Dict[int, set] = defaultdict(set)
    r = region_map
    pairs = np.vstack([
        np.stack((r[:, :-1].ravel(), r[:, 1:].ravel()), axis=1),
        np.stack((r[:-1, :].ravel(), r[1:, :].ravel()), axis=1),
    ])
    valid = (pairs[:, 0] != pairs[:, 1]) & (pairs.min(axis=1) > 0)
    edges = np.unique(np.sort(pairs[valid], axis=1), axis=0)
    for a, b in edges:
        adjacency[int(a)].add(int(b))
        adjacency[int(b)].add(int(a))

    return region_map, region_lbl, dict(adjacency)


def adjacency_from_region_map(
    region_map: np.ndarray,
    *,
    min_shared_px: int = 1,
) -> Dict[int, set]:
    """Recompute adjacency from a region map, keeping only pairs with ≥ ``min_shared_px`` shared boundary pixels."""
    r = region_map.astype(np.int32, copy=False)
    H, W = r.shape
    if H == 0 or W == 0:
        return {}

    max_id_val = int(r.max())
    if max_id_val <= 0:
        return {}
    max_id = max_id_val + 1

    keys_list = []

    a = r[:, :-1]; b = r[:, 1:]
    m = (a != b) & (a > 0) & (b > 0)
    if m.any():
        u = np.minimum(a[m], b[m]).astype(np.int64)
        v = np.maximum(a[m], b[m]).astype(np.int64)
        keys_list.append(u * max_id + v)

    a = r[:-1, :]; b = r[1:, :]
    m = (a != b) & (a > 0) & (b > 0)
    if m.any():
        u = np.minimum(a[m], b[m]).astype(np.int64)
        v = np.maximum(a[m], b[m]).astype(np.int64)
        keys_list.append(u * max_id + v)

    if not keys_list:
        return {}

    keys = np.concatenate(keys_list, axis=0)
    uniq_keys, counts = np.unique(keys, return_counts=True)
    keep = counts >= int(min_shared_px)

    adj: Dict[int, set] = {}
    u = (uniq_keys // max_id).astype(np.int32)
    v = (uniq_keys % max_id).astype(np.int32)
    for ui, vi in zip(u[keep].tolist(), v[keep].tolist()):
        adj.setdefault(int(ui), set()).add(int(vi))
        adj.setdefault(int(vi), set()).add(int(ui))
    return adj


def detect_mixed_regions(
    region_map: np.ndarray,
    grid: np.ndarray,
    n_labels: int = 7,
) -> Tuple[list, int, Dict[int, list]]:
    """Find region IDs whose pixels carry more than one semantic label.

    Useful as a sanity check after segmentation — by construction the
    fast-SLIC pipeline should produce zero mixed regions.
    """
    rm_flat = region_map.ravel()
    g_flat = grid.ravel()
    valid = rm_flat > 0
    rm_flat = rm_flat[valid]
    g_flat = g_flat[valid]

    keys = rm_flat * n_labels + g_flat
    uniq_keys = np.unique(keys)
    uniq_reg = uniq_keys // n_labels
    counts = np.bincount(uniq_reg)
    mixed_ids = np.where(counts > 1)[0]

    if mixed_ids.size:
        labels = uniq_keys % n_labels
        detail = {int(r): list(labels[uniq_reg == r]) for r in mixed_ids}
    else:
        detail = {}

    return mixed_ids.tolist(), int(mixed_ids.size), detail


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="Input semantic .npy")
    ap.add_argument("--out_region_map", required=True, help="Output region-map .npy")
    ap.add_argument("--out_region_lbl", required=True, help="Output region-label JSON")
    ap.add_argument("--out_adjacency", required=True, help="Output adjacency JSON")
    ap.add_argument("--target_area", type=int, default=1000)
    ap.add_argument("--compactness", type=float, default=30.0)
    args = ap.parse_args()

    grid = np.load(args.input)
    t0 = time.time()
    region_map, region_lbl, adjacency = region_segmentation_semantic_fast_slic(
        grid, target_area=args.target_area, compactness=args.compactness,
    )
    print(f"[INFO] Segmentation done in {time.time() - t0:.2f}s; {len(region_lbl)} regions.")

    np.save(args.out_region_map, region_map)
    with open(args.out_region_lbl, "w", encoding="utf-8") as f:
        json.dump({str(k): int(v) for k, v in region_lbl.items()}, f,
                  ensure_ascii=False, separators=(",", ":"))
    adj_dict = {str(k): sorted(map(int, nbrs)) for k, nbrs in adjacency.items()}
    with open(args.out_adjacency, "w", encoding="utf-8") as f:
        json.dump(adj_dict, f, ensure_ascii=False, separators=(",", ":"))
    print(f"[INFO] Wrote {args.out_region_map}, {args.out_region_lbl}, {args.out_adjacency}.")


if __name__ == "__main__":
    main()
