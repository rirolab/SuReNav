"""Master dataset loader for the SuReNav's training pipeline.

Only the `PyG-ConstRelax` format is supported. The function is registered with
GraphGym under `custom_master_loader` so `create_loader()` finds it.
"""

import logging
import os.path as osp

from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import register_loader

from graphgps.loader.dataset.constraint_relaxation import ConstRelax
from graphgps.loader.split_generator import (prepare_splits,
                                             set_dataset_splits)


def _log_loaded_dataset(dataset, fmt, name):
    logging.info(f"[*] Loaded dataset '{name}' from '{fmt}':")
    logging.info(f"  {dataset.data}")
    logging.info(f"  num graphs: {len(dataset)}")
    logging.info(f"  num node features: {dataset.num_node_features}")
    logging.info(f"  num edge features: {dataset.num_edge_features}")


def _join_dataset_splits(datasets):
    """Concatenate train/val/test PyG datasets into one with `.split_idxs`."""
    if len(datasets) != 3:
        raise ValueError("Expecting train, val, test datasets")

    n1, n2, n3 = len(datasets[0]), len(datasets[1]), len(datasets[2])
    data_list = [datasets[0].get(i) for i in range(n1)] + \
                [datasets[1].get(i) for i in range(n2)] + \
                [datasets[2].get(i) for i in range(n3)]

    datasets[0]._indices = None
    datasets[0]._data_list = data_list
    datasets[0].data, datasets[0].slices = datasets[0].collate(data_list)
    datasets[0].split_idxs = [
        list(range(n1)),
        list(range(n1, n1 + n2)),
        list(range(n1 + n2, n1 + n2 + n3)),
    ]
    return datasets[0]


def _preformat_constrelax(dataset_dir):
    margin = getattr(cfg.dataset, 'constrelax_margin_px', 300)
    processed_dir = getattr(cfg.dataset, 'processed_dir', '') or None
    return _join_dataset_splits([
        ConstRelax(root=dataset_dir,
                   split=split,
                   margin_px=margin,
                   processed_dir_override=processed_dir)
        for split in ['train', 'val', 'test']
    ])


@register_loader('custom_master_loader')
def load_dataset_master(fmt, name, dataset_dir):
    """Entry point invoked by GraphGym's `create_loader`."""
    if fmt != 'PyG-ConstRelax':
        raise ValueError(
            f"Unsupported dataset format '{fmt}'. Refactor only ships with "
            f"'PyG-ConstRelax'.")

    pyg_dataset_id = fmt.split('-', 1)[1]
    dataset_dir = osp.join(dataset_dir, pyg_dataset_id)
    dataset = _preformat_constrelax(dataset_dir)

    _log_loaded_dataset(dataset, fmt, name)

    if hasattr(dataset, 'split_idxs'):
        set_dataset_splits(dataset, dataset.split_idxs)
        delattr(dataset, 'split_idxs')

    prepare_splits(dataset)
    return dataset
