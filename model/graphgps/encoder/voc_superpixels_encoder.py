import torch
from torch_geometric.graphgym.register import (register_node_encoder,
                                               register_edge_encoder)

VOC_NODE_INPUT_DIM = 13
VOC_EDGE_INPUT_DIM = 1


@register_node_encoder('VOCNode')
class VOCNodeEncoder(torch.nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.encoder = torch.nn.Linear(VOC_NODE_INPUT_DIM, emb_dim)

    def forward(self, batch):
        batch.x = self.encoder(batch.x)
        return batch


@register_edge_encoder('VOCEdge')
class VOCEdgeEncoder(torch.nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.encoder = torch.nn.Linear(VOC_EDGE_INPUT_DIM, emb_dim)

    def forward(self, batch):
        batch.edge_attr = self.encoder(batch.edge_attr)
        return batch
