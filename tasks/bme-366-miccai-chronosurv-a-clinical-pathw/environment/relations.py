"""Masked dense backend. A row is one disjoint patient graph."""
import torch
from torch import nn


class Relation(nn.Linear):
    temperature = 0.65
    negative_slope = 0.2
    att = torch.tensor([.6, .3, .4, .2, -.5, -.1, -.3, -.25])

    def edge_update(self, x_j, x_i):
        x = x_i + x_j
        x = torch.nn.functional.leaky_relu(x, self.negative_slope)
        alpha = (x * self.att).sum(dim=-1)

        # Temperature scaling before softmax
        alpha = alpha / self.temperature
        return torch.softmax(alpha, dim=1)

    def forward(self, src, dst):
        values = super().forward(src)
        if src.ndim == 2:
            return values
        weights = self.edge_update(values, dst[:, None])
        return (weights[..., None] * values).sum(1)


class HeteroConv(nn.Module):
    def __init__(self, convs, aggr):
        super().__init__()
        assert aggr == "mean"
        self.edges = list(convs)
        self.convs = nn.ModuleList(convs.values())

    def forward(self, nodes, masks):
        sums, counts = {}, {}
        for (src, _, dst), layer in zip(self.edges, self.convs):
            if src not in nodes:
                continue
            valid = masks.get(src, 1)
            # Only image relations have multiple incoming edges of one type.
            msg = layer(nodes[src], nodes.get(dst))
            sums[dst] = sums.get(dst, 0) + valid * msg
            counts[dst] = counts.get(dst, 0) + valid
        return {k: v / counts[k] for k, v in sums.items()}


def scatter(features, indices, dim, reduce, dim_size=None):
    assert dim == 0 and reduce == 'mean'
    size = dim_size if dim_size is not None else int(indices.max()) + 1
    out = features.new_zeros(size, features.shape[-1])
    return out.index_add_(0, indices, features) / torch.bincount(
        indices, minlength=size).clamp_min(1)[:, None]
