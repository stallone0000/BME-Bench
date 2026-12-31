# Modified under Apache-2.0 for fixed projections and one unpadded tree.
import networkx as nx
import numpy as np
import torch
from torch import Tensor, masked, nn

def networkx_line_graph(graph: nx.Graph) -> nx.Graph:
    """Convert NetworkX `Graph` to its line graph.

    Only transpose original edge features to line graph nodes, as edge features are not used in most GNNs.

    Args:
        graph: Original graph.

    Returns:
        Line graph.
    """
    line_graph = nx.line_graph(graph)
    line_graph.graph.update(graph.graph)
    for source, target, feats in graph.edges(data=True):
        line_graph.nodes[(source, target)].update(feats)
    return line_graph


def to_dense_batch(x, batch):
    return x[None], torch.ones((1, len(x)), dtype=torch.bool)


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.local_linear = nn.Identity()
        self.global_linear = nn.Identity()
        self.agg = masked.sum
        self.act = nn.ReLU()
        self.dropout = nn.Identity()
        self.global_local_agg = torch.sum
    def forward(self, x_local: Tensor, x_global: Tensor, batch: Tensor) -> tuple[Tensor, Tensor]:
        """Perform global message passing through the virtual node to compute updated node/global representations.

        Args:
            x_local: (num_nodes, node_channels), Local node representations, after the local message passing update.
            x_global: (num_graphs, node_channels), Global node representations from the previous layer.
            batch: (num_nodes,), The batch vector which assigns each element to a specific graph.

        Returns:
            (num_nodes, node_channels), Updated node representations.
            (num_graphs, node_channels), Updated virtual node representation for each graph.
        """
        # GLOBAL MESSAGE PASSING AND AGGREGATION OF LOCAL NODE REPRESENTATIONS #

        # Linear transformation of updated local representations and previous global representations
        x_local = self.local_linear(x_local)  # (num_nodes, node_channels)
        x_global = self.global_linear(x_global)  # (num_graphs, node_channels)

        # Use dense batch format to concatenate global representations to their respective graphs
        x_dense, nodes_mask = to_dense_batch(x_local, batch=batch)  # (num_graphs, num_nodes_max, node_channels)
        x_dense = torch.cat([x_global.unsqueeze(1), x_dense], dim=1)  # (num_graphs, num_nodes_max+1, node_channels)
        # Account for concatenated global representations in mask
        x_global_mask = nodes_mask.new_ones((len(x_global), 1))  # (num_graphs, 1)
        nodes_mask = torch.cat([x_global_mask, nodes_mask], dim=1)  # (num_graphs, num_nodes_max+1)
        # Expand mask to include all data dims (required by torch's masked ops)
        # (num_graphs, num_nodes_max+1, 0 -> node_channels)
        nodes_mask = nodes_mask.unsqueeze(-1).expand(-1, -1, x_dense.shape[-1])

        # Aggregate updated local representations and previous global representations to compute global update,
        # equivalent to message passing through the virtual node
        x_global = self.agg(x_dense, dim=1, mask=nodes_mask)  # (num_graphs, num_nodes_max+1 -> 0, node_channels)

        # Apply non-linearities to the updated global representations
        x_global = self.act(x_global)
        x_global = self.dropout(x_global)

        # AGGREGATE LOCAL AND GLOBAL UPDATES FOR FINAL NODE REPRESENTATION #

        # Index by batch vector to broadcast global update per graph to all the nodes in their respective graphs
        x_global_broadcast = x_global[batch]  # (num_graphs -> num_nodes, node_channels)
        x = torch.stack([x_local, x_global_broadcast])  # (2, num_nodes, node_channels)
        x = self.global_local_agg(x, dim=0)  # (2 -> 0, num_nodes, node_channels)

        return x, x_global


# EXTEND BELOW
from scipy.ndimage import gaussian_filter1d

from _profiles import fill_missing, matched_attenuation


def register(case):
    """Combine radius and attenuation evidence over each rigid motion block."""
    level = case["level"]
    parent = case["parent"]
    block = np.full(len(level), -1)
    lobar = np.flatnonzero(level == 3)
    block[lobar] = lobar
    block[level == 4] = parent[level == 4]

    # Log radii turn the delayed calibration factor into an intercept.
    log_radius = np.log(np.maximum(case["radius"], 1e-6))
    fine = gaussian_filter1d(log_radius, 0.65, axis=-1, mode="nearest")
    broad = gaussian_filter1d(log_radius, 2.65, axis=-1, mode="nearest")
    radius_features = fine - broad

    blood = case["blood"][..., None]
    deficit = (45 + blood - case["hu"]) / blood
    sigma = np.maximum(case["noise"][None, :, None] / blood, 0.002)
    filled = fill_missing(deficit)
    smooth = gaussian_filter1d(filled, 1.15, axis=-1, mode="nearest")
    filled = np.clip(filled, smooth - 3.6 * sigma, smooth + 3.6 * sigma)
    attenuation, _ = matched_attenuation(filled, case["psf"])
    attenuation -= gaussian_filter1d(attenuation, 6.0, axis=-1, mode="nearest")
    coverage = gaussian_filter1d(np.isfinite(deficit).astype(float), 1.3, axis=-1)
    stations = np.arange(6, 34)
    scores = np.empty((len(level), 7))
    for index, offset in enumerate(range(-3, 4)):
        first = radius_features[:, 0, stations]
        second = radius_features[:, 1, stations + offset]
        r = _correlation(first, second, 1.0, floor=0.000004)

        first = attenuation[:, 0, stations]
        second = attenuation[:, 1, stations + offset]
        weight = coverage[:, 0, stations] * coverage[:, 1, stations + offset]
        # The noise floor makes flat or poorly enhanced rows carry little HU evidence.
        floor = (0.42 * sigma[:, 0, 0]) * (0.42 * sigma[:, 1, 0])
        a = _correlation(first, second, weight, floor)
        scores[:, index] = 8.0 * r + 18.0 * np.maximum(a - 0.18, 0.0) ** 2

    shifts = np.empty(len(level), dtype=np.int64)
    for label in np.r_[-1, lobar]:
        rows = block == label
        evidence = scores[rows].sum(axis=0)
        shifts[rows] = np.argmax(evidence - 1e-7 * np.abs(np.arange(-3, 4))) - 3
    return shifts


def _correlation(first, second, weight, floor):
    # Using a common window for the two channels avoids counting guards or
    # clamped samples as extra evidence for any candidate shift.
    cross = np.mean(weight * first * second, axis=-1)
    variance = np.mean(weight * first**2, axis=-1) * np.mean(weight * second**2, axis=-1)
    return cross / np.sqrt(variance + floor**2)

from _bands import clean
_register = register

def register(case):
    return _register(clean(case))
