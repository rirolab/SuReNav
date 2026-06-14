# Data processing

Turns a labeled semantic `.npy` into the inputs the rest of the pipeline
consumes: a superpixel map, a region-label dictionary, and a 4-neighbour
adjacency graph. Also exposes the scenario-perturbation utilities used by
data gathering and evaluation.

## Modules

| Module | Purpose |
|---|---|
| `superpixel_segmentation` | Per-class fast-SLIC. Outputs `region_map`, `region_lbl`, `adjacency`. |
| `merge_superpixels`       | Verify label purity, split disconnected components, merge below-threshold regions, finalize artifacts. |
| `scenario_perturbation`   | `augment_by_path` runtime utility — semi-static perturbation along a trajectory. |
| `generate_perturbed_map`  | Driver that bakes multiple `augment_by_path` passes into a single perturbed map for quantitative evaluation. |

## Map preprocessing

```bash
# 1) Initial fast-SLIC segmentation.
python -m data_processing.superpixel_segmentation \
    --input            <SEM_DIR>/<MAP_NAME>.npy \
    --out_region_map   segmented/map/<MAP_NAME>.npy \
    --out_region_lbl   segmented/region_lbl/<MAP_NAME>.json \
    --out_adjacency    segmented/adjacency/<MAP_NAME>.json \
    --target_area 1000 --compactness 30.0

# 2) Cleanup: split disconnected components, merge tiny regions, rebuild adjacency.
python -m data_processing.merge_superpixels \
    --sem              <SEM_DIR>/<MAP_NAME>.npy \
    --sp               segmented/map/<MAP_NAME>.npy \
    --out_sem          processed/<MAP_NAME>.npy \
    --out_sp           processed/map/<MAP_NAME>.npy \
    --out_region_lbl   processed/region_lbl/<MAP_NAME>.json \
    --out_adjacency    processed/adjacency/<MAP_NAME>.json \
    --min_region_area 200 --adj_min_shared_px 5
```

The `processed/` artifacts are what data gathering and evaluation consume.

## Perturbed-map generation

Generates a perturbed semantic map for quantitative evaluation by replaying
`augment_by_path` along a set of reference trajectories. The driver retries
with fresh RNG draws until every (start, goal) pair in `start_goal_file`
remains A\*-feasible against the result.

```bash
python -m data_processing.generate_perturbed_map \
    --sem               processed/<MAP_NAME>.npy \
    --sp_map            processed/map/<MAP_NAME>.npy \
    --trajectories_dir  <TRAJ_DIR> \
    --start_goal_file   processed/metadata/start_goals.txt \
    --out_sem           processed/<MAP_NAME>_aug.npy \
    --out_mask          processed/<MAP_NAME>_aug_mask.npy
```

Trajectory files: one `x,y` pair per line, read in numeric order (`1.txt`,
`2.txt`, ...). `out_mask` records the new label per perturbed pixel and
`-1` everywhere else.

## Scenario perturbation utility

`scenario_perturbation.augment_by_path` takes a map and an expert trajectory
and returns a perturbed map plus an `aug_log` describing what changed:

- **sidewalk_block** — sample sidewalk superpixels along the trajectory and
  block their full cross-section by relabeling.
- **constraint_relabel** (optional) — upgrade a non-sidewalk region the
  trajectory traversed to a stricter label.

Consumed by `data_gathering.gather_traj_data` (to produce `aug/` demos), by
this module's `generate_perturbed_map` driver, and by
`eval.metrics.humanlikeness` (to reconstruct the semi-static state from job
metadata).
