# Data gathering

Interactive collection of human expert demonstrations on 2D semantic maps. A
single entry point produces both the static (`orig/`) and the semi-static
(`aug/`) variants.

## Entry point

```bash
python -m data_gathering.gather_traj_data \
    --base_path      <SEM_DIR> \
    --region_map_dir <SP_DIR> \
    --out            <OUT_DIR> \
    --sampling_mode  mixed \
    --samples 10
```

## Sampling modes

| Mode | Sampling-stage aug | Selects pairs where ... |
|---|---|---|
| `random`      | never | sidewalk pair is feasible across any traversable label (10% restricted to sidewalk-only) |
| `infeasible`  | never | sidewalk-only A\* is infeasible but a traversable path exists |
| `inefficient` | optional `sidewalk_block` | sidewalk-only path is >1.5× the traversable path, naturally or after a single sidewalk-block aug |
| `mixed`       | inherits from sub-mode | uniformly cycles between the three above |

## Drawing controls

- **LMB drag / click** — draw
- **Shift + LMB drag** — pan
- **Scroll** — zoom around the cursor
- **U / Backspace** — undo the last waypoint
- **R / Esc** — reject the current sample
- **Enter / Return** — save the current sample

## Output layout

```
<OUT_DIR>/<MAP_NAME>/
├── orig/meta_<TIMESTAMP>.json    # static demo
└── aug/meta_<TIMESTAMP>.json     # semi-static demo (post-perturbation)
```

Each `meta_*.json` records:

- `map_name`, `start`, `goal`, `trajectory` — the demonstration itself.
- `aug_type`, `aug_detail` — the perturbation in effect when the recorded
  trajectory was drawn (sampling-stage for `orig/`, redraw-stage for `aug/`).
- `prev_start`, `prev_trajectory`, `prev_aug_type`, `prev_aug_detail` — for
  `aug/` records, the prior demonstration plus any sampling-stage
  perturbation.
