"""Post-segmentation cleanup: split disconnected components and merge tiny superpixels.

After per-class fast-SLIC produces the initial region map, a few invariants
still need to be enforced before the data are usable downstream:

1. **Label purity** — no region may carry more than one semantic label.
2. **Spatial connectivity** — every region must be a single 4-connected
   component (a re-segmentation can produce sibling fragments sharing an
   ID; this step gives each fragment a fresh ID).
3. **Minimum area** — regions below ``min_region_area`` pixels are merged
   into their largest neighbour and the underlying semantic pixels are
   overwritten with the neighbour's majority label.

Usage:
    python -m data_processing.merge_superpixels \\
        --sem      Map.npy --sp       Map_region.npy \\
        --out_sem  Map_clean.npy --out_sp Map_region_clean.npy \\
        --out_region_lbl ... --out_adjacency ...
"""

import argparse
import json
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.ndimage import label as cc_label
from tqdm import tqdm


def save_region_lbl_json(region_lbl: Dict[int, int], out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({str(k): int(v) for k, v in region_lbl.items()},
                  f, ensure_ascii=False, separators=(",", ":"))


def save_adjacency_json(adjacency: Dict[int, Set[int]], out_path: str) -> None:
    adj_dict = {str(k): sorted(map(int, v)) for k, v in adjacency.items()}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(adj_dict, f, ensure_ascii=False, separators=(",", ":"))


def verify_label_purity_or_raise(
    region_map: np.ndarray,
    sem_grid: np.ndarray,
    n_labels: Optional[int] = None,
) -> None:
    """Raise ``ValueError`` if any region ID carries more than one semantic label."""
    rm = region_map.ravel()
    gm = sem_grid.ravel()
    valid = rm > 0
    rm = rm[valid].astype(np.int64, copy=False)
    gm = gm[valid].astype(np.int64, copy=False)
    if rm.size == 0:
        return
    if n_labels is None:
        n_labels = int(gm.max()) + 1
    keys = rm * n_labels + gm
    uniq = np.unique(keys)
    regs = (uniq // n_labels).astype(np.int64)
    regs_unique, label_counts_per_reg = np.unique(regs, return_counts=True)
    mixed_ids = regs_unique[label_counts_per_reg > 1].astype(int).tolist()
    if mixed_ids:
        head = mixed_ids[:20]
        tail = "..." if len(mixed_ids) > 20 else ""
        raise ValueError(f"[LabelPurityError] regions with multiple labels: {head}{tail}")


def split_disconnected_superpixels(region_map: np.ndarray) -> np.ndarray:
    """Assign a fresh ID to every 4-connected component of an ID-sharing region."""
    r = region_map.copy()
    next_id = int(r.max()) + 1
    for rid in tqdm(np.unique(r), desc="split"):
        if rid <= 0:
            continue
        mask = (r == rid)
        if not mask.any():
            continue
        cc, n_cc = cc_label(mask)
        if n_cc <= 1:
            continue
        for k in range(2, n_cc + 1):
            r[(cc == k)] = next_id
            next_id += 1
    return r


def compute_region_lbl_dict(
    region_map: np.ndarray,
    sem_grid: np.ndarray,
    n_labels: Optional[int] = None,
) -> Dict[int, int]:
    """For each region, pick the majority semantic label (ties broken by smallest label)."""
    rm = region_map.ravel()
    gm = sem_grid.ravel()
    valid = rm > 0
    rm = rm[valid].astype(np.int64, copy=False)
    gm = gm[valid].astype(np.int64, copy=False)
    if rm.size == 0:
        return {}
    if n_labels is None:
        n_labels = int(gm.max()) + 1
    keys = rm * n_labels + gm
    uniq, counts = np.unique(keys, return_counts=True)
    regs = (uniq // n_labels).astype(np.int64)
    labs = (uniq % n_labels).astype(np.int64)
    order = np.lexsort((labs, -counts, regs))
    regs_sorted = regs[order]
    labs_sorted = labs[order]
    _, first_idx = np.unique(regs_sorted, return_index=True)
    chosen_regs = regs_sorted[first_idx]
    chosen_labs = labs_sorted[first_idx]
    return {int(r): int(l) for r, l in zip(chosen_regs.tolist(), chosen_labs.tolist())}


def build_adjacency_with_threshold(
    region_map: np.ndarray,
    min_shared_px: int = 3,
) -> Dict[int, Set[int]]:
    """4-connected adjacency, keeping only pairs whose shared boundary ≥ ``min_shared_px`` pixels."""
    r = region_map.astype(np.int32, copy=False)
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
    u_all = (uniq_keys // max_id).astype(np.int32)
    v_all = (uniq_keys % max_id).astype(np.int32)

    adj: Dict[int, Set[int]] = {}
    for ui, vi in zip(u_all[keep].tolist(), v_all[keep].tolist()):
        adj.setdefault(int(ui), set()).add(int(vi))
        adj.setdefault(int(vi), set()).add(int(ui))
    return adj


def _neighbor_shared_counts_for_rid(
    region_map: np.ndarray, rid: int, border: int = 2,
) -> Dict[int, int]:
    """Per-neighbour shared boundary pixel count for one region."""
    ys, xs = np.where(region_map == rid)
    if ys.size == 0:
        return {}
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    y0b = max(0, y0 - border); y1b = min(region_map.shape[0] - 1, y1 + border)
    x0b = max(0, x0 - border); x1b = min(region_map.shape[1] - 1, x1 + border)
    crop = region_map[y0b:y1b + 1, x0b:x1b + 1]
    cnt: Dict[int, int] = defaultdict(int)

    for a_arr, b_arr in [(crop[:, :-1], crop[:, 1:]), (crop[:-1, :], crop[1:, :])]:
        m = (a_arr == rid) & (b_arr != rid) & (b_arr > 0)
        if m.any():
            nb = b_arr[m]
            u, c = np.unique(nb, return_counts=True)
            for ui, ci in zip(u.tolist(), c.tolist()):
                cnt[int(ui)] += int(ci)
        m = (b_arr == rid) & (a_arr != rid) & (a_arr > 0)
        if m.any():
            nb = a_arr[m]
            u, c = np.unique(nb, return_counts=True)
            for ui, ci in zip(u.tolist(), c.tolist()):
                cnt[int(ui)] += int(ci)
    return cnt


def _majority_label_of_region(region_map: np.ndarray, sem_grid: np.ndarray, rid: int) -> int:
    mask = (region_map == rid)
    if not np.any(mask):
        return 0
    vals = sem_grid[mask].astype(np.int64, copy=False)
    counts = np.bincount(vals, minlength=int(vals.max()) + 1)
    return int(np.argmax(counts))


def merge_small_regions_and_update_semantics(
    region_map: np.ndarray,
    sem_grid: np.ndarray,
    *,
    min_region_area: int = 200,
    prefer_same_label: bool = True,
    tie_break_by_area: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """Merge sub-``min_region_area`` regions into their largest neighbour.

    Pixel-level semantics are overwritten with the destination region's
    majority label to keep purity intact.

    Returns the updated ``region_map``, the updated ``sem_grid``, and a
    log of ``(merged_id, kept_id)`` pairs.
    """
    rmap = region_map.copy()
    sem = sem_grid.copy()

    max_id = int(rmap.max())
    counts = np.bincount(rmap.ravel(), minlength=max_id + 1)
    maj = np.zeros(max_id + 1, dtype=np.int32)
    reg_lbl = compute_region_lbl_dict(rmap, sem)
    for k, v in reg_lbl.items():
        if k <= max_id:
            maj[k] = int(v)

    tiny = [rid for rid in range(1, max_id + 1) if 0 < counts[rid] < min_region_area]
    tiny.sort(key=lambda rid: counts[rid])

    log: List[Tuple[int, int]] = []
    for rid in tqdm(tiny, desc="merge"):
        if counts[rid] == 0 or counts[rid] >= min_region_area:
            continue
        neigh = _neighbor_shared_counts_for_rid(rmap, rid)
        if not neigh:
            continue

        cand = list(neigh.items())
        if prefer_same_label:
            mylab = _majority_label_of_region(rmap, sem, rid)
            same = [(n, c) for (n, c) in cand if n > 0 and maj[n] == mylab]
            if same:
                cand = same

        dst = max(
            cand,
            key=lambda kv: (kv[1], counts[kv[0]]) if tie_break_by_area else kv[1],
        )[0]
        if dst <= 0 or dst == rid:
            continue

        m = (rmap == rid)
        rmap[m] = dst
        sem[m] = maj[dst]
        counts[dst] += counts[rid]
        counts[rid] = 0
        log.append((int(rid), int(dst)))
    return rmap, sem, log


def postprocess_pipeline_strict(
    sem_grid: np.ndarray,
    sp_map: np.ndarray,
    *,
    preprocessed: bool = False,
    n_labels: Optional[int] = None,
    min_region_area: int = 200,
    prefer_same_label: bool = True,
    tie_break_by_area: bool = True,
    adj_min_shared_px: int = 1,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, Set[int]], Dict[int, int], List[Tuple[int, int]]]:
    """End-to-end cleanup: verify purity → split → merge → finalize labels/adjacency."""
    if not preprocessed:
        print("[merge] Step 1: verify label purity...")
        verify_label_purity_or_raise(sp_map, sem_grid, n_labels=n_labels)
        print("[merge] Step 2: split disconnected superpixels...")
        sp_split = split_disconnected_superpixels(sp_map)
    else:
        sp_split = sp_map.copy()
        print("[merge] preprocessed input: skipping steps 1 & 2.")

    print("[merge] Step 3: merge small superpixels and update semantics...")
    sp_merged, sem_merged, merge_log = merge_small_regions_and_update_semantics(
        sp_split, sem_grid,
        min_region_area=min_region_area,
        prefer_same_label=prefer_same_label,
        tie_break_by_area=tie_break_by_area,
    )
    print(f"[merge] Done. Merged {len(merge_log)} regions.")

    region_lbl_final = compute_region_lbl_dict(sp_merged, sem_merged, n_labels=n_labels)
    adjacency_final = build_adjacency_with_threshold(sp_merged, min_shared_px=adj_min_shared_px)
    return sem_merged, sp_merged, adjacency_final, region_lbl_final, merge_log


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sem", required=True, help="Input semantic .npy")
    ap.add_argument("--sp", required=True, help="Input region-map .npy")
    ap.add_argument("--out_sem", required=True)
    ap.add_argument("--out_sp", required=True)
    ap.add_argument("--out_region_lbl", required=True)
    ap.add_argument("--out_adjacency", required=True)
    ap.add_argument("--preprocessed", action="store_true",
                    help="Skip purity-check + split steps (input already preprocessed).")
    ap.add_argument("--min_region_area", type=int, default=200)
    ap.add_argument("--adj_min_shared_px", type=int, default=5)
    ap.add_argument("--n_labels", type=int, default=None)
    args = ap.parse_args()

    sem_grid = np.load(args.sem).astype(np.int32)
    sp_map = np.load(args.sp).astype(np.int32)
    sem_out, sp_out, adj, reg_lbl, merges = postprocess_pipeline_strict(
        sem_grid, sp_map,
        preprocessed=args.preprocessed,
        n_labels=args.n_labels,
        min_region_area=args.min_region_area,
        adj_min_shared_px=args.adj_min_shared_px,
    )
    np.save(args.out_sem, sem_out)
    np.save(args.out_sp, sp_out)
    save_region_lbl_json(reg_lbl, args.out_region_lbl)
    save_adjacency_json(adj, args.out_adjacency)
    print(f"[merge] {len(merges)} merges; wrote {args.out_sem}, {args.out_sp}, "
          f"{args.out_region_lbl}, {args.out_adjacency}.")


if __name__ == "__main__":
    main()
