# Evaluation

Inference-only evaluation drivers and metrics for the SuReNav planner
(`eval.planners.surenav_planner`).

`--cfg_path` defaults to `model/configs/constrelax.yaml` and `--graphgps_path`
to `model/` — both bundled with the repo. Only `--checkpoint_dir` needs to be
supplied.

## Quantitative

Replays each start–goal pair from `start_goals.txt` on a single map.

```bash
python -m eval.run_quantitative \
    --checkpoint_dir  <CKPT_DIR> \
    --prior_sem       processed/<MAP_NAME>.npy \
    --true_sem        processed/<MAP_NAME>_aug.npy \
    --sp_map          processed/map/<MAP_NAME>.npy \
    --region_lbl_json processed/region_lbl/<MAP_NAME>.json \
    --adjacency_json  processed/adjacency/<MAP_NAME>.json \
    --start_goal_file processed/metadata/start_goals.txt \
    --output_dir      <LOG_DIR> \
    --crop_margin 800 --headless
```

After the run, compute the metrics:

```bash
python -m eval.metrics.quantitative \
    --map             <MAP_NAME> \
    --sem_map         processed/<MAP_NAME>_aug.npy \
    --start_goal_file processed/metadata/start_goals.txt \
    --log_dirs        <LOG_DIR>
```

## Human-likeness

Per-job replay against semi-static scenarios encoded in `{idx:03d}.json`:

```bash
python -m eval.run_humanlike \
    --checkpoint_dir <CKPT_DIR> \
    --jobs_dir       <JOBS_DIR> \
    --semantic_root  <SEM_ROOT> \
    --output_dir     <LOG_DIR> \
    --headless
```

Then compute Fréchet, IoU, DTW:

```bash
python -m eval.metrics.humanlikeness \
    --job_base_dir     <JOBS_DIR> \
    --semantic_root    <SEM_ROOT> \
    --split_final_file <SPLIT_JSON> \
    --log_dirs         <LOG_DIR>
```
