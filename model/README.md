# Training

[GraphGPS](https://arxiv.org/abs/2205.12454) backbone (GatedGCN +
Transformer) whose per-node output drives a differentiable A\* planner
inspired by [Neural A\*](https://github.com/omron-sinicx/neural-astar).
Trained on human-collected trajectories over superpixel-segmented urban maps.

## Environment

Uses the unified `constrelax` env — see the top-level `README.md` for install
commands.

```bash
conda activate constrelax
```

## Data layout

The dataset code expects raw assets at `<DATA_ROOT>/`:

```
<DATA_ROOT>/
├── processed_maps/
│   ├── map/<MAP_NAME>.npy           # superpixel id map
│   ├── region_lbl/<MAP_NAME>.json   # superpixel -> semantic class
│   └── adjacency/<MAP_NAME>.json    # superpixel adjacency
├── collected/<MAP_NAME>/
│   ├── orig/*.json                  # static demos
│   └── aug/*.json                   # semi-static demos
└── split.json                       # {train, val, test} -> [<MAP_NAME>, ...]
```

Set `dataset.dir` in `configs/constrelax.yaml` to `<DATA_ROOT>`. The processed
`.pt` cache is written to `dataset.processed_dir` (default
`./data/ConstRelax/processed/`).

## Train

Run from inside `model/` so the relative `processed_dir` resolves correctly:

```bash
cd model
CUDA_VISIBLE_DEVICES=0 python main.py --cfg configs/constrelax.yaml
```

First launch rebuilds the `train.pt` / `val.pt` / `test.pt` cache. Delete
`dataset.processed_dir` to force a re-process.

Enable Weights & Biases by overriding on the CLI:

```bash
python main.py --cfg configs/constrelax.yaml \
    wandb.use True wandb.entity <ENTITY> wandb.project <PROJECT>
```

## Adapting the semantic taxonomy

Semantic classes are centralized in `_common/labels.py`. To adapt to a
different label set, edit that file and update the following downstream
constants:

- `graphgps/loader/dataset/constraint_relaxation.py` — `NUM_SEMANTIC_CLASSES`
- `graphgps/logger.py` — `CONSTRAINED_LABELS`
- `graphgps/encoder/voc_superpixels_encoder.py` — `VOC_NODE_INPUT_DIM = num_classes + 2`
  (the trailing `+2` are the start/goal flags)

## Project layout

```
model/
├── main.py
├── configs/constrelax.yaml
└── graphgps/
    ├── network/gps_astar_model.py
    ├── layer/{gps_layer,gatedgcn_layer,graph_astar}.py
    ├── loader/dataset/{constraint_relaxation,transforms}.py
    ├── encoder/voc_superpixels_encoder.py
    ├── loss/astar_relax_fpfn.py
    ├── train/custom_train.py
    ├── optimizer/extra_optimizers.py
    ├── head/inductive_node.py
    ├── logger.py, utils.py
    └── config/*.py
```
