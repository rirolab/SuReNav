"""SuReNav `GPSAstarModel`.

Pipeline: feature encoder -> stacked GPS layers (GatedGCN + Transformer) ->
heuristic head -> differentiable A* per graph. The model returns a dict of
per-graph tensors that downstream loss/logger code consumes.
"""

import torch
import torch.nn as nn
import torch_geometric.graphgym.register as register
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.models.gnn import GNNPreMP
from torch_geometric.graphgym.models.layer import (new_layer_config,
                                                   BatchNorm1dNode)
from torch_geometric.graphgym.register import register_network
from torch_geometric.utils import to_dense_adj

from graphgps.layer.gps_layer import GPSLayer
from graphgps.layer.graph_astar import DAstarGraph


class FeatureEncoder(nn.Module):
    """Apply the registered node/edge encoders configured in `cfg.dataset`."""

    def __init__(self, dim_in):
        super().__init__()
        self.dim_in = dim_in

        if cfg.dataset.node_encoder:
            NodeEncoder = register.node_encoder_dict[cfg.dataset.node_encoder_name]
            self.node_encoder = NodeEncoder(cfg.gnn.dim_inner)
            if cfg.dataset.node_encoder_bn:
                self.node_encoder_bn = BatchNorm1dNode(
                    new_layer_config(cfg.gnn.dim_inner, -1, -1,
                                     has_act=False, has_bias=False, cfg=cfg))
            self.dim_in = cfg.gnn.dim_inner
        else:
            self.node_encoder = nn.Linear(dim_in, cfg.gnn.dim_inner)
            self.dim_in = cfg.gnn.dim_inner

        if cfg.dataset.edge_encoder:
            cfg.gnn.dim_edge = cfg.gnn.dim_inner
            EdgeEncoder = register.edge_encoder_dict[cfg.dataset.edge_encoder_name]
            self.edge_encoder = EdgeEncoder(cfg.gnn.dim_edge)
            if cfg.dataset.edge_encoder_bn:
                self.edge_encoder_bn = BatchNorm1dNode(
                    new_layer_config(cfg.gnn.dim_edge, -1, -1,
                                     has_act=False, has_bias=False, cfg=cfg))

    def forward(self, batch):
        if cfg.dataset.node_encoder:
            for module in self.children():
                batch = module(batch)
        else:
            batch.x = self.node_encoder(batch.x)
        return batch


@register_network('GPSAstarModel')
class GPSAstarModel(nn.Module):
    """GraphGPS backbone + per-node heuristic head + differentiable A* planner."""

    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.encoder = FeatureEncoder(dim_in)
        dim_in = self.encoder.dim_in

        if cfg.gnn.layers_pre_mp > 0:
            self.pre_mp = GNNPreMP(dim_in, cfg.gnn.dim_inner, cfg.gnn.layers_pre_mp)
            dim_in = cfg.gnn.dim_inner

        if not cfg.gt.dim_hidden == cfg.gnn.dim_inner == dim_in:
            raise ValueError(
                f"Hidden dims must match: gt.dim_hidden={cfg.gt.dim_hidden}, "
                f"gnn.dim_inner={cfg.gnn.dim_inner}, dim_in={dim_in}")

        try:
            local_gnn_type, global_model_type = cfg.gt.layer_type.split('+')
        except Exception:
            raise ValueError(f"Unexpected gt.layer_type: {cfg.gt.layer_type}")

        layers = []
        for _ in range(cfg.gt.layers):
            layers.append(GPSLayer(
                dim_h=cfg.gt.dim_hidden,
                local_gnn_type=local_gnn_type,
                global_model_type=global_model_type,
                num_heads=cfg.gt.n_heads,
                act=cfg.gnn.act,
                dropout=cfg.gt.dropout,
                attn_dropout=cfg.gt.attn_dropout,
                layer_norm=cfg.gt.layer_norm,
                batch_norm=cfg.gt.batch_norm,
            ))
        self.layers = nn.Sequential(*layers)

        self.heuristic_head = nn.Sequential(
            nn.Linear(cfg.gnn.dim_inner, cfg.gnn.dim_inner // 2),
            nn.ReLU(),
            nn.Linear(cfg.gnn.dim_inner // 2, 1),
        )

        self.planner = DAstarGraph()
        self.act = nn.Softplus()
        # Scaling constant on the predicted heuristic. Leave at 1.0 unless generating fresh data.
        self.const = 1.0

    def forward(self, batch):
        batch = self.encoder(batch)
        if hasattr(self, 'pre_mp'):
            batch = self.pre_mp(batch)
        for layer in self.layers:
            batch = layer(batch)

        heuristics = self.const * self.act(self.heuristic_head(batch.x)).squeeze(-1)

        data_list = batch.to_data_list()
        node_counts = [data.num_nodes for data in data_list]
        truth_list = batch.y.split(node_counts)
        heuristic_list = heuristics.split(node_counts)

        histories, pred_paths, truths = [], [], []
        constraint_masks, relax_masks = [], []
        lids = [data.lid for data in data_list]
        gids = [data.gid for data in data_list]
        aug_regions = [data.aug_region for data in data_list]
        aug_labels = [data.aug_label for data in data_list]

        for data, heuristic, true_i in zip(data_list, heuristic_list, truth_list):
            adj = to_dense_adj(data.edge_index)[0].to(batch.x.device)

            weighted_adj = adj.clone()
            ci = data.pos[data.edge_index[0]]
            cj = data.pos[data.edge_index[1]]
            # 0.2 m/pixel scaling matches the data-collection setup.
            euclid = torch.norm(ci - cj, dim=1) * 0.2
            weighted_adj[data.edge_index[0], data.edge_index[1]] = euclid
            weighted_adj[data.edge_index[1], data.edge_index[0]] = euclid

            heuristic = heuristic * data.constraint_mask
            if data.pos is None:
                raise ValueError("data.pos is required for heuristic computation.")

            history, path = self.planner(
                heuristic,
                adj,
                int(data.start_idx),
                int(data.goal_idx),
                data.pos,
                weighted_adj,
            )

            histories.append(history)
            pred_paths.append(path)
            truths.append(true_i)
            constraint_masks.append(data.constraint_mask)
            relax_masks.append(data.relax_mask)

        prediction = {
            "scores": heuristic_list,
            "histories": histories,
            "pred_paths": pred_paths,
            "truths": truths,
            "constraint_masks": constraint_masks,
            "relax_masks": relax_masks,
            "lid": lids,
            "gid": gids,
            "aug_regions": aug_regions,
            "aug_labels": aug_labels,
            "map_ids": [data.map_id for data in data_list],
            "traj_ids": [data.traj_id for data in data_list],
            "labels": [data.node_labels for data in data_list],
            "edge_index": [data.edge_index for data in data_list],
            "start_idx": [data.start_idx for data in data_list],
            "goal_idx": [data.goal_idx for data in data_list],
        }
        return prediction, batch.y
