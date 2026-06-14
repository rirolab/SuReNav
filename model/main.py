"""Entrypoint for SuReNav (GraphGPS + differentiable A*) training.

Usage:
    python main.py --cfg configs/constrelax-GPS4.yaml

The script wires together the GraphGym registries (dataset, model, optimizer,
scheduler, train mode, logger) populated when `import graphgps` runs.
"""

import datetime
import logging
import os

import torch
from torch.utils.data import Subset
from torch_geometric import seed_everything
from torch_geometric.graphgym.cmd_args import parse_args
from torch_geometric.graphgym.config import (cfg, dump_cfg, load_cfg,
                                             set_cfg, makedirs_rm_exist)
from torch_geometric.graphgym.loader import create_loader
from torch_geometric.graphgym.logger import set_printing
from torch_geometric.graphgym.model_builder import create_model
from torch_geometric.graphgym.optim import (create_optimizer, create_scheduler,
                                            OptimizerConfig)
from torch_geometric.graphgym.register import train_dict
from torch_geometric.graphgym.utils.comp_budget import params_count
from torch_geometric.graphgym.utils.device import auto_select_device
from torch_geometric.transforms import Compose

import graphgps  # noqa: F401  (registers all the custom modules)
from graphgps.loader.dataset.transforms import DynamicStartFromPathSeq
from graphgps.logger import create_logger
from graphgps.optimizer.extra_optimizers import ExtendedSchedulerConfig


torch.backends.cuda.matmul.allow_tf32 = True


def new_optimizer_config(cfg):
    return OptimizerConfig(optimizer=cfg.optim.optimizer,
                           base_lr=cfg.optim.base_lr,
                           weight_decay=cfg.optim.weight_decay,
                           momentum=cfg.optim.momentum)


def new_scheduler_config(cfg):
    return ExtendedSchedulerConfig(
        scheduler=cfg.optim.scheduler,
        steps=cfg.optim.steps,
        lr_decay=cfg.optim.lr_decay,
        max_epoch=cfg.optim.max_epoch,
        reduce_factor=cfg.optim.reduce_factor,
        schedule_patience=cfg.optim.schedule_patience,
        min_lr=cfg.optim.min_lr,
        num_warmup_epochs=cfg.optim.num_warmup_epochs,
        train_mode=cfg.train.mode,
        eval_period=cfg.train.eval_period,
    )


def _set_out_dir(cfg, cfg_fname, name_tag):
    run_name = os.path.splitext(os.path.basename(cfg_fname))[0]
    if name_tag:
        run_name += f"-{name_tag}"
    cfg.out_dir = os.path.join(cfg.out_dir, run_name)


def _set_run_dir(cfg, run_id):
    cfg.run_dir = os.path.join(cfg.out_dir, str(run_id))
    if cfg.train.auto_resume:
        os.makedirs(cfg.run_dir, exist_ok=True)
    else:
        makedirs_rm_exist(cfg.run_dir)


def _run_loop_settings():
    """Single-seed or repeated-seed configuration (no multi-split support)."""
    num_iterations = args.repeat
    seeds = [cfg.seed + x for x in range(num_iterations)]
    split_indices = [cfg.dataset.split_index] * num_iterations
    return seeds, seeds, split_indices


def _unwrap_dataset(dataset):
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset


if __name__ == '__main__':
    args = parse_args()
    set_cfg(cfg)
    load_cfg(cfg, args)
    _set_out_dir(cfg, args.cfg_file, cfg.name_tag)
    dump_cfg(cfg)
    torch.set_num_threads(cfg.num_threads)

    for run_id, seed, split_index in zip(*_run_loop_settings()):
        _set_run_dir(cfg, run_id)
        set_printing()
        cfg.dataset.split_index = split_index
        cfg.seed = seed
        cfg.run_id = run_id
        seed_everything(cfg.seed)
        auto_select_device()
        logging.info(f"[*] Run ID {run_id}: seed={cfg.seed}, "
                     f"split_index={cfg.dataset.split_index}")
        logging.info(f"    Starting now: {datetime.datetime.now()}")

        loaders = create_loader()

        # Apply the partial-trajectory augmentation to the training split only.
        train_loader, val_loader, test_loader = loaders
        train_ds = _unwrap_dataset(train_loader.dataset)
        train_ds.transform = Compose([
            DynamicStartFromPathSeq(bias_to_constraint=3.0,
                                    keep_goal_only_prob=0.0),
        ])

        loggers = create_logger()
        model = create_model()
        optimizer = create_optimizer(model.parameters(),
                                     new_optimizer_config(cfg))
        scheduler = create_scheduler(optimizer, new_scheduler_config(cfg))

        logging.info(model)
        logging.info(cfg)
        cfg.params = params_count(model)
        logging.info('Num parameters: %s', cfg.params)

        if cfg.train.mode != 'custom':
            raise ValueError(
                f"Refactor only supports train.mode='custom', got "
                f"'{cfg.train.mode}'.")
        train_dict[cfg.train.mode](loggers, loaders, model, optimizer, scheduler)

    logging.info(f"[*] All done: {datetime.datetime.now()}")
