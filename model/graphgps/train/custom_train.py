"""Custom training loop registered under `cfg.train.mode = 'custom'`.

Drop-in replacement for GraphGym's `standard` mode that supports the
`constrelax` dataset whose batches are dict-shaped predictions rather than
tensor pairs.
"""

import logging
import time

import numpy as np
import torch
from torch_geometric.graphgym.checkpoint import (load_ckpt, save_ckpt,
                                                 clean_ckpt)
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.loss import compute_loss
from torch_geometric.graphgym.register import register_train
from torch_geometric.graphgym.utils.epoch import is_eval_epoch, is_ckpt_epoch

import os
import os.path as osp


def _wandb_init():
    import wandb
    if cfg.wandb.name:
        wandb_name = cfg.wandb.name
    else:
        from datetime import datetime
        wandb_name = f"{cfg.dataset.format}-{cfg.model.type}-" + \
                     datetime.now().strftime("%Y%m%d-%H%M%S")
    return wandb.init(entity=cfg.wandb.entity or None,
                      project=cfg.wandb.project or None,
                      name=wandb_name)


def _save_best_ckpt(model, optimizer, scheduler, epoch, fname='best.ckpt'):
    ckpt = {'model_state': model.state_dict(), 'epoch': epoch}
    if optimizer is not None:
        ckpt['optimizer_state'] = optimizer.state_dict()
    if scheduler is not None:
        ckpt['scheduler_state'] = scheduler.state_dict()
    d = osp.join(cfg.run_dir, 'ckpt')
    os.makedirs(d, exist_ok=True)
    fpath = osp.join(d, fname)
    if osp.exists(fpath):
        os.remove(fpath)
    torch.save(ckpt, fpath)
    return fpath


def train_epoch(logger, loader, model, optimizer, scheduler, batch_accumulation):
    model.train()
    optimizer.zero_grad()
    t0 = time.time()
    for iter_idx, batch in enumerate(loader):
        batch.split = 'train'
        batch.to(torch.device(cfg.accelerator))
        pred, true = model(batch)
        loss, pred_score = compute_loss(pred, true)
        if cfg.dataset.name == 'constrelax':
            _true = pred
            _pred = pred
        else:
            _true = true.detach().to('cpu', non_blocking=True)
            _pred = pred_score.detach().to('cpu', non_blocking=True)

        loss.backward()
        if ((iter_idx + 1) % batch_accumulation == 0) or (iter_idx + 1 == len(loader)):
            if cfg.optim.clip_grad_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               cfg.optim.clip_grad_norm_value)
            optimizer.step()
            optimizer.zero_grad()
        logger.update_stats(true=_true, pred=_pred,
                            loss=loss.detach().cpu().item(),
                            lr=scheduler.get_last_lr()[0],
                            time_used=time.time() - t0,
                            params=cfg.params,
                            dataset_name=cfg.dataset.name)
        t0 = time.time()


@torch.no_grad()
def eval_epoch(logger, loader, model, split='val'):
    model.eval()
    t0 = time.time()
    for batch in loader:
        batch.split = split
        batch.to(torch.device(cfg.accelerator))
        pred, true = model(batch)
        loss, pred_score = compute_loss(pred, true)
        if cfg.dataset.name == 'constrelax':
            _true = pred
            _pred = pred
        else:
            _true = true.detach().to('cpu', non_blocking=True)
            _pred = pred_score.detach().to('cpu', non_blocking=True)
        logger.update_stats(true=_true, pred=_pred,
                            loss=loss.detach().cpu().item(),
                            lr=0, time_used=time.time() - t0,
                            params=cfg.params,
                            dataset_name=cfg.dataset.name)
        t0 = time.time()


@register_train('custom')
def custom_train(loggers, loaders, model, optimizer, scheduler):
    """Train-loop entrypoint used by `cfg.train.mode = 'custom'`."""
    start_epoch = 0
    if cfg.train.auto_resume:
        start_epoch = load_ckpt(model, optimizer, scheduler, cfg.train.epoch_resume)
    if start_epoch == cfg.optim.max_epoch:
        logging.info('Checkpoint found, Task already done')
    else:
        logging.info('Start from epoch %s', start_epoch)

    run = None
    if cfg.wandb.use:
        try:
            run = _wandb_init()
        except ImportError:
            raise ImportError('WandB is not installed; pip install wandb or set wandb.use False.')
        from graphgps.utils import cfg_to_dict
        run.config.update(cfg_to_dict(cfg))

    num_splits = len(loggers)
    split_names = ['val', 'test']
    full_epoch_times = []
    perf = [[] for _ in range(num_splits)]

    for cur_epoch in range(start_epoch, cfg.optim.max_epoch):
        cfg.cur_epoch = cur_epoch
        t_epoch = time.perf_counter()

        train_epoch(loggers[0], loaders[0], model, optimizer, scheduler,
                    cfg.optim.batch_accumulation)
        perf[0].append(loggers[0].write_epoch(cur_epoch))

        if is_eval_epoch(cur_epoch):
            for i in range(1, num_splits):
                eval_epoch(loggers[i], loaders[i], model, split=split_names[i - 1])
                perf[i].append(loggers[i].write_epoch(cur_epoch))
        else:
            for i in range(1, num_splits):
                perf[i].append(perf[i][-1])

        val_perf = perf[1]
        if cfg.optim.scheduler == 'reduce_on_plateau':
            scheduler.step(val_perf[-1]['loss'])
        else:
            scheduler.step()
        full_epoch_times.append(time.perf_counter() - t_epoch)

        if cfg.train.enable_ckpt and is_ckpt_epoch(cur_epoch):
            save_ckpt(model, optimizer, scheduler, cur_epoch)

        if run is not None:
            to_log = {}
            for split_name, stats_list in zip(['train', 'val', 'test'], perf):
                epoch_stats = stats_list[-1]
                for k, v in epoch_stats.items():
                    to_log[f"{split_name}/{k}"] = v
            run.log(to_log, step=cur_epoch)

        if is_eval_epoch(cur_epoch):
            best_epoch = np.array([vp['loss'] for vp in val_perf]).argmin()
            best_train = best_val = best_test = ""
            if cfg.metric_best != 'auto':
                m = cfg.metric_best
                best_epoch = getattr(np.array([vp[m] for vp in val_perf]),
                                     cfg.metric_agg)()
                if m in perf[0][best_epoch]:
                    best_train = f"train_{m}: {perf[0][best_epoch][m]:.4f}"
                else:
                    best_train = f"train_{m}: 0.0000"
                best_val = f"val_{m}: {perf[1][best_epoch][m]:.4f}"
                best_test = f"test_{m}: {perf[2][best_epoch][m]:.4f}"

                if run is not None:
                    bstats = {"best/epoch": best_epoch}
                    for i, s in enumerate(['train', 'val', 'test']):
                        bstats[f"best/{s}_loss"] = perf[i][best_epoch]['loss']
                        if m in perf[i][best_epoch]:
                            bstats[f"best/{s}_{m}"] = perf[i][best_epoch][m]
                            run.summary[f"best_{s}_perf"] = perf[i][best_epoch][m]
                    run.log(bstats, step=cur_epoch)
                    run.summary["full_epoch_time_avg"] = float(np.mean(full_epoch_times))
                    run.summary["full_epoch_time_sum"] = float(np.sum(full_epoch_times))

            if cfg.train.enable_ckpt and cfg.train.ckpt_best and best_epoch == cur_epoch:
                _save_best_ckpt(model, optimizer, scheduler, cur_epoch)
                if cfg.train.ckpt_clean:
                    clean_ckpt()
            logging.info(
                f"> Epoch {cur_epoch}: took {full_epoch_times[-1]:.1f}s "
                f"(avg {np.mean(full_epoch_times):.1f}s) | "
                f"Best so far: epoch {best_epoch}\t"
                f"train_loss: {perf[0][best_epoch]['loss']:.4f} {best_train}\t"
                f"val_loss: {perf[1][best_epoch]['loss']:.4f} {best_val}\t"
                f"test_loss: {perf[2][best_epoch]['loss']:.4f} {best_test}"
            )

    logging.info(f"Avg time per epoch: {np.mean(full_epoch_times):.2f}s")
    logging.info(f"Total train loop time: {np.sum(full_epoch_times) / 3600:.2f}h")
    for logger in loggers:
        logger.close()
    if cfg.train.ckpt_clean:
        clean_ckpt()
    if run is not None:
        run.finish()
    logging.info('Task done, results saved in %s', cfg.run_dir)
