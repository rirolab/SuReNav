"""Train/val/test split selection.

Only the `standard` graph-level split mode (with pre-computed
`{train,val,test}_graph_index`) is exposed — other modes were used by datasets
removed from this refactor.
"""

from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.loader import set_dataset_attr


def prepare_splits(dataset):
    split_mode = cfg.dataset.split_mode
    if split_mode != 'standard':
        raise ValueError(
            f"Unsupported split_mode '{split_mode}'. Refactor supports only "
            f"'standard'.")
    _verify_standard_split(dataset)


def _verify_standard_split(dataset):
    task_level = cfg.dataset.task
    if task_level != 'graph':
        raise ValueError(f"Refactor only supports task='graph', got '{task_level}'.")
    for split_name in ('train_graph_index', 'val_graph_index',
                       'test_graph_index'):
        if not hasattr(dataset.data, split_name):
            raise ValueError(f"Missing '{split_name}' on dataset for standard split")
    if cfg.dataset.split_index != 0:
        raise NotImplementedError("Multiple standard splits not supported")


def set_dataset_splits(dataset, splits):
    if cfg.dataset.task != 'graph':
        raise ValueError(f"Refactor only supports task='graph'.")

    for i in range(len(splits) - 1):
        for j in range(i + 1, len(splits)):
            n_intersect = len(set(splits[i]) & set(splits[j]))
            if n_intersect != 0:
                raise ValueError(
                    f"Splits must not intersect: split #{i} (n={len(splits[i])}) "
                    f"and split #{j} (n={len(splits[j])}) share "
                    f"{n_intersect} indices")

    for split_name, split_index in zip(
            ['train_graph_index', 'val_graph_index', 'test_graph_index'], splits):
        set_dataset_attr(dataset, split_name, split_index, len(split_index))
