"""Runtime data augmentation transforms.

`DynamicStartFromPathSeq` resamples a partial-trajectory start point each time
a sample is fetched. It is applied to the *training* split only (see
`main.py`); val/test see the original `data.y` saved at processing time.
"""

import torch
from torch_geometric.transforms import BaseTransform

from _common.labels import INDICES


class DynamicStartFromPathSeq(BaseTransform):
    """Pick a new start node along the recorded GT path and rewrite the label.

    Sampling biases toward constraint-violating nodes (where `relax_mask==1`)
    so the model sees more challenging partial trajectories during training.
    """

    def __init__(self, bias_to_constraint: float = 2.0,
                 keep_goal_only_prob: float = 0.0):
        self.bias = float(bias_to_constraint)
        self.keep_goal_only_prob = float(keep_goal_only_prob)

    def __call__(self, data):
        if not hasattr(data, "path_seq_lid"):
            raise AttributeError(
                "DynamicStartFromPathSeq requires `path_seq_lid` on each Data "
                "object; rebuild the dataset.")
        path = data.path_seq_lid
        L = int(path.numel())
        if L < 2:
            return data

        cand = torch.arange(L - 1)
        if self.keep_goal_only_prob > 0 and torch.rand(1).item() < self.keep_goal_only_prob:
            cand = torch.arange(L)

        w = torch.ones_like(cand, dtype=torch.float)
        if hasattr(data, "relax_mask"):
            relax = (data.relax_mask[path[cand]] > 0.5).float()
            w = 1.0 + (self.bias - 1.0) * relax

        prob = (w / w.sum()).cpu()
        s = int(cand[torch.multinomial(prob, 1).item()])

        keep_nodes = path[s:]
        y = torch.zeros(data.num_nodes, dtype=torch.float)
        y[keep_nodes] = 1.0
        data.y = y

        new_start = int(keep_nodes[0])
        goal = int(path[-1])
        data.start_idx = torch.tensor([new_start], dtype=torch.long)
        data.goal_idx = torch.tensor([goal], dtype=torch.long)

        if hasattr(data, "x"):
            # x[:, -2] = start flag, x[:, -1] = goal flag.
            data.x[:, -2] = 0.0
            data.x[new_start, -2] = 1.0
            data.x[:, -1] = 0.0
            data.x[goal, -1] = 1.0

        if hasattr(data, "node_labels"):
            sidewalk_id = INDICES["sidewalk"]
            new_relax = torch.zeros(data.num_nodes, dtype=torch.float)
            not_sidewalk = (data.node_labels[keep_nodes] != sidewalk_id)
            if not_sidewalk.any():
                new_relax[keep_nodes[not_sidewalk]] = 1
            data.relax_mask = new_relax

        return data
