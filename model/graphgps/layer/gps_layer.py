import torch
import torch.nn as nn
import torch_geometric.graphgym.register as register
import torch_geometric.nn as pygnn
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch

from graphgps.layer.gatedgcn_layer import GatedGCNLayer


class GPSLayer(nn.Module):
    """
    Local MPNN (CustomGatedGCN) + full-graph self-attention (Transformer).
    """

    def __init__(self, dim_h, local_gnn_type, global_model_type, num_heads,
                 act='relu', dropout=0.0, attn_dropout=0.0,
                 layer_norm=False, batch_norm=True):
        super().__init__()

        if local_gnn_type != 'CustomGatedGCN':
            raise ValueError(
                f"Refactor only supports local_gnn_type='CustomGatedGCN', "
                f"got '{local_gnn_type}'")
        if global_model_type != 'Transformer':
            raise ValueError(
                f"Refactor only supports global_model_type='Transformer', "
                f"got '{global_model_type}'")
        if layer_norm and batch_norm:
            raise ValueError("Cannot apply two types of normalization together")

        self.dim_h = dim_h
        self.num_heads = num_heads
        self.layer_norm = layer_norm
        self.batch_norm = batch_norm
        self.activation = register.act_dict[act]
        self.local_gnn_type = local_gnn_type
        self.global_model_type = global_model_type

        self.local_model = GatedGCNLayer(dim_h, dim_h,
                                         dropout=dropout,
                                         residual=True,
                                         act=act)

        self.self_attn = nn.MultiheadAttention(
            dim_h, num_heads, dropout=attn_dropout, batch_first=True)

        if layer_norm:
            self.norm1_local = pygnn.norm.LayerNorm(dim_h)
            self.norm1_attn = pygnn.norm.LayerNorm(dim_h)
            self.norm2 = pygnn.norm.LayerNorm(dim_h)
        else:
            self.norm1_local = nn.BatchNorm1d(dim_h)
            self.norm1_attn = nn.BatchNorm1d(dim_h)
            self.norm2 = nn.BatchNorm1d(dim_h)

        self.dropout_local = nn.Dropout(dropout)
        self.dropout_attn = nn.Dropout(dropout)

        self.ff_linear1 = nn.Linear(dim_h, dim_h * 2)
        self.ff_linear2 = nn.Linear(dim_h * 2, dim_h)
        self.act_fn_ff = self.activation()
        self.ff_dropout1 = nn.Dropout(dropout)
        self.ff_dropout2 = nn.Dropout(dropout)

    def forward(self, batch):
        h = batch.x
        h_in1 = h

        # Local MPNN (CustomGatedGCN does its own residual + dropout).
        local_out = self.local_model(Batch(batch=batch,
                                           x=h,
                                           edge_index=batch.edge_index,
                                           edge_attr=batch.edge_attr))
        h_local = local_out.x
        batch.edge_attr = local_out.edge_attr

        if self.layer_norm:
            h_local = self.norm1_local(h_local, batch.batch)
        else:
            h_local = self.norm1_local(h_local)

        h_dense, mask = to_dense_batch(h, batch.batch)
        h_attn = self.self_attn(h_dense, h_dense, h_dense,
                                key_padding_mask=~mask,
                                need_weights=False)[0][mask]
        h_attn = self.dropout_attn(h_attn)
        h_attn = h_in1 + h_attn

        if self.layer_norm:
            h_attn = self.norm1_attn(h_attn, batch.batch)
        else:
            h_attn = self.norm1_attn(h_attn)

        h = h_local + h_attn

        h = h + self._ff_block(h)
        if self.layer_norm:
            h = self.norm2(h, batch.batch)
        else:
            h = self.norm2(h)

        batch.x = h
        return batch

    def _ff_block(self, x):
        x = self.ff_dropout1(self.act_fn_ff(self.ff_linear1(x)))
        return self.ff_dropout2(self.ff_linear2(x))

    def extra_repr(self):
        return (f'summary: dim_h={self.dim_h}, '
                f'local_gnn_type={self.local_gnn_type}, '
                f'global_model_type={self.global_model_type}, '
                f'heads={self.num_heads}')
