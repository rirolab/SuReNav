"""Custom logger for the `constrelax` task.

Computes path-IoU, constraint-IoU, precision/recall/F1 on the relax mask,
search-effort, length ratio, and an "optimistic" region-level F1 that merges
connected components of the same constrained label into a single region before
computing the score.
"""

import logging
import time

import networkx as nx
import numpy as np
import torch
from torch_geometric.graphgym import get_current_gpu_usage
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.logger import infer_task, Logger
from torch_geometric.graphgym.utils.io import dict_to_json, dict_to_tb

from _common.labels import INDICES

# Every non-sidewalk, non-building, non-water label is a "constraint" region.
CONSTRAINED_LABELS = [
    INDICES["road"], INDICES["road_weak"], INDICES["crossing"],
    INDICES["park"], INDICES["terrain_grass"], INDICES["terrain_rough"],
    INDICES["parking"], INDICES["train"],
]


def _merge_constraint_region(pred, pred_index):
    """Cluster constrained-label nodes into connected regions for region-level F1."""
    sem = pred['labels'][pred_index].detach().cpu().numpy()
    edge_index = pred['edge_index'][pred_index].detach().cpu()

    G = nx.Graph()
    G.add_nodes_from(range(sem.shape[0]))
    G.add_edges_from(edge_index.t().tolist())

    region_id = np.full(sem.shape[0], -1, dtype=np.int32)
    regions = []
    region_counter = 0
    for c_lbl in CONSTRAINED_LABELS:
        nodes_with_label = np.where(sem == c_lbl)[0]
        if len(nodes_with_label) == 0:
            continue
        subgraph = G.subgraph(nodes_with_label)
        for component in nx.connected_components(subgraph):
            regions.append(set(component))
            for v in component:
                region_id[v] = region_counter
            region_counter += 1
    return region_id, regions


class CustomLogger(Logger):
    """GraphGym-compatible logger emitting SuReNav-specific path metrics."""

    def basic(self):
        stats = {
            'loss': round(self._loss / self._size_current, max(8, cfg.round)),
            'lr': round(self._lr, max(8, cfg.round)),
            'params': self._params,
            'time_iter': round(self.time_iter(), cfg.round),
        }
        gpu_memory = get_current_gpu_usage()
        if gpu_memory > 0:
            stats['gpu_memory'] = gpu_memory
        return stats

    def classification_path(self):
        ious, neg_ious = [], []
        constraint_ious = []
        precision_cs, recall_cs, f1_cs = [], [], []
        over_vs, miss_vs, violation_ratios = [], [], []
        length_rs, length_devs = [], []
        search_efforts = []
        opt_f1s, opt_precisions = [], []

        for pred in self._pred:
            histories = pred['histories']
            pred_paths = pred['pred_paths']
            truths = pred['truths']
            constraints = pred['constraint_masks']
            relaxes = pred['relax_masks']

            if not (len(histories) == len(pred_paths) == len(truths)
                    == len(constraints) == len(relaxes)):
                raise RuntimeError("Per-graph batch fields disagree in length.")

            for pred_index, (h, p, t, c, r) in enumerate(zip(
                    histories, pred_paths, truths, constraints, relaxes)):
                h = h.detach().cpu().bool()
                p = p.detach().cpu().bool()
                t = t.detach().cpu().bool()
                c = c.detach().cpu().bool()
                r = r.detach().cpu().bool()

                inter = (p & t).sum().item()
                union = (p | t).sum().item()
                ious.append(inter / union if union > 0 else 0.0)

                if r.sum() == 0:
                    neg_ious.append(1.0 if (p & c).sum() == 0 else 0.0)

                pred_viol = p & c
                gt_viol = r
                inter_c = (pred_viol & gt_viol).sum().item()
                union_c = (pred_viol | gt_viol).sum().item()
                if union_c > 0:
                    constraint_ious.append(inter_c / union_c)

                pv_cnt = pred_viol.sum().item()
                gv_cnt = gt_viol.sum().item()
                if gv_cnt > 0:
                    precision = inter_c / pv_cnt if pv_cnt > 0 else 0.0
                    recall = inter_c / gv_cnt
                    f1 = (0.0 if (precision + recall) == 0
                          else 2 * precision * recall / (precision + recall))
                    precision_cs.append(precision)
                    recall_cs.append(recall)
                    f1_cs.append(f1)
                    over_vs.append(max(pv_cnt - gv_cnt, 0) / gv_cnt)
                    miss_vs.append(max(gv_cnt - pv_cnt, 0) / gv_cnt)
                    violation_ratios.append(pv_cnt / gv_cnt)

                len_p = p.sum().item()
                len_t = t.sum().item()
                if len_t > 0:
                    ratio = len_p / len_t
                    length_rs.append(ratio)
                    length_devs.append(abs(ratio - 1))
                    search_efforts.append(h.sum().item() / len_t)
                else:
                    search_efforts.append(1.0)

                region_id, _ = _merge_constraint_region(pred, pred_index)
                pred_regions = {region_id[i] for i in
                                torch.nonzero(pred_viol, as_tuple=True)[0].tolist()
                                if region_id[i] != -1}
                gt_regions = {region_id[i] for i in
                              torch.nonzero(gt_viol, as_tuple=True)[0].tolist()
                              if region_id[i] != -1}
                if pred_regions or gt_regions:
                    inter_r = len(pred_regions & gt_regions)
                    prec_r = inter_r / len(pred_regions) if pred_regions else 0.0
                    rec_r = inter_r / len(gt_regions) if gt_regions else 0.0
                    f1_r = (0.0 if (prec_r + rec_r) == 0
                            else 2 * prec_r * rec_r / (prec_r + rec_r))
                    opt_f1s.append(f1_r)
                    opt_precisions.append(prec_r)
                else:
                    opt_f1s.append(1.0)
                    opt_precisions.append(1.0)

        def mean(x):
            return 0.0 if len(x) == 0 else float(np.mean(x))

        rnd = getattr(cfg, 'round', 6)
        return {
            'iou': round(mean(ious), rnd),
            'neg_iou': round(mean(neg_ious), rnd),
            'constraint_iou': round(mean(constraint_ious), rnd),
            'violation_ratio': round(mean(violation_ratios), rnd),
            'precision_c': round(mean(precision_cs), rnd),
            'recall_c': round(mean(recall_cs), rnd),
            'f1_c': round(mean(f1_cs), rnd),
            'over_violate_ratio': round(mean(over_vs), rnd),
            'miss_violate_ratio': round(mean(miss_vs), rnd),
            'length_ratio': round(mean(length_rs), rnd),
            'length_deviation': round(mean(length_devs), rnd),
            'search_effort': round(mean(search_efforts), rnd),
            'optimistic_f1': round(mean(opt_f1s), rnd),
            'optimistic_precision': round(mean(opt_precisions), rnd),
        }

    def update_stats(self, true, pred, loss, lr, time_used, params,
                     dataset_name=None, **kwargs):
        if dataset_name == 'constrelax':
            if not (isinstance(true, dict) and isinstance(pred, dict)):
                raise TypeError("constrelax expects dict-shaped true/pred.")
            batch_size = len(pred['histories'])
        else:
            batch_size = true.shape[0]

        self._iter += 1
        self._true.append(true)
        self._pred.append(pred)
        self._size_current += batch_size
        self._loss += loss * batch_size
        self._lr = lr
        self._params = params
        self._time_used += time_used
        self._time_total += time_used
        for key, val in kwargs.items():
            self._custom_stats[key] = self._custom_stats.get(key, 0) + val * batch_size

    def write_epoch(self, cur_epoch):
        t0 = time.perf_counter()
        basic_stats = self.basic()
        if self.task_type != 'classification_path':
            raise ValueError(
                f"Refactor only supports task_type='classification_path', "
                f"got '{self.task_type}'.")
        task_stats = self.classification_path()

        epoch_stats = {'epoch': cur_epoch,
                       'time_epoch': round(self._time_used, cfg.round)}
        eta_stats = {'eta': round(self.eta(cur_epoch), cfg.round),
                     'eta_hours': round(self.eta(cur_epoch) / 3600, cfg.round)}
        custom_stats = self.custom()

        if self.name == 'train':
            stats = {**epoch_stats, **eta_stats, **basic_stats, **task_stats,
                     **custom_stats}
        else:
            stats = {**epoch_stats, **basic_stats, **task_stats, **custom_stats}

        logging.info('{}: {}'.format(self.name, stats))
        dict_to_json(stats, '{}/stats.json'.format(self.out_dir))
        if cfg.tensorboard_each_run:
            dict_to_tb(stats, self.tb_writer, cur_epoch)
        self.reset()
        if cur_epoch < 3:
            logging.info(f"...computing epoch stats took: {time.perf_counter() - t0:.2f}s")
        return stats


def create_logger():
    loggers = []
    names = ['train', 'val', 'test']
    for i in range(cfg.share.num_splits):
        loggers.append(CustomLogger(name=names[i], task_type=infer_task()))
    return loggers
