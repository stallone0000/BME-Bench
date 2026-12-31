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

def _get_blocks(parent, level):
    n = len(level)
    blk = np.zeros(n, dtype=np.int64)
    # Group lobar + children into permutation-invariant groups
    groups = [np.where(level <= 2)[0]]
    lobars = np.where(level == 3)[0]
    for lob in lobars:
        children = np.where((level == 4) & (parent == lob))[0]
        groups.append(np.concatenate(([lob], children)))
    return groups

def _estimate_ray_shadow(ray_p, resid_p):
    # Global nonparametric ray-binned median profile (assumes g ~ 1)
    valid = np.isfinite(resid_p) & np.isfinite(ray_p)
    r_all = ray_p[valid]
    y_all = resid_p[valid]
    if len(r_all) < 20:
        return np.zeros_like(ray_p)
    r_min, r_max = float(np.min(r_all)), float(np.max(r_all))
    n_bins = max(32, int(np.ceil((r_max - r_min) / 0.6)))
    edges = np.linspace(r_min - 1e-6, r_max + 1e-6, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    prof = np.zeros(n_bins, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int64)
    idx = np.clip(np.searchsorted(edges, r_all, side="right") - 1, 0, n_bins - 1)
    for b in range(n_bins):
        vals = y_all[idx == b]
        counts[b] = len(vals)
        if len(vals) >= 3:
            # Upper-trimmed / median estimate
            prof[b] = float(np.median(vals))
    # Interpolate empty bins
    good = counts >= 3
    if np.sum(good) >= 2:
        prof = np.interp(centers, centers[good], prof[good])
        prof = gaussian_filter1d(prof, sigma=1.2, mode="nearest")
    return np.interp(ray_p, centers, prof)

def register(case):
    parent = case["parent"]
    level = case["level"]
    hu = case["hu"]
    ray = case["ray"]
    rad = case["radius"]
    blood = case["blood"]
    noise = case["noise"]
    n = len(level)

    # Step 1: Estimate & subtract coarse scanner shadow per pass
    hu_clean = hu.copy()
    for p in range(2):
        # Preliminary upper-quantile per-vessel baseline
        base = np.empty(n, dtype=np.float64)
        for i in range(n):
            v = hu[i, p]
            m = np.isfinite(v)
            base[i] = float(np.quantile(v[m], 0.78)) if np.sum(m) >= 5 else float(45.0 + blood[i, p])
        resid = hu[:, p, :] - base[:, None]
        art = _estimate_ray_shadow(ray[:, p, :], resid)
        hu_clean[:, p, :] = hu[:, p, :] - art

    # Compute normalized apparent deficit per pass
    def0 = np.clip(1.0 - (hu_clean[:, 0, :] - 45.0) / np.maximum(blood[:, 0:1], 1.0), -0.3, 1.3)
    def1 = np.clip(1.0 - (hu_clean[:, 1, :] - 45.0) / np.maximum(blood[:, 1:2], 1.0), -0.3, 1.3)

    # Log-radius detrended (remove mean and linear slope so calibration + coarse drift drop out)
    t_idx = np.linspace(-1.0, 1.0, 40)
    r_feat = np.log(np.maximum(rad, 1e-3))
    r_feat = r_feat - np.mean(r_feat, axis=2, keepdims=True)
    # Remove linear trend along 40 stations
    slope = np.sum(r_feat * t_idx[None, None, :], axis=2, keepdims=True) / np.sum(t_idx ** 2)
    r_feat = r_feat - slope * t_idx[None, None, :]

    groups = _get_blocks(parent, level)
    out = np.zeros(n, dtype=np.int64)
    w_hu = 1.0 / np.maximum(np.mean(noise) / np.maximum(np.mean(blood), 50.0), 0.04)

    for rows in groups:
        best_d = 0
        best_loss = float("inf")
        for d in range(-3, 4):
            # Robust Huber loss on HU deficit agreement + radius fluctuation agreement
            a0 = def0[rows, 4:36]
            a1 = def1[rows, 4 + d : 36 + d]
            m = np.isfinite(a0) & np.isfinite(a1)
            if np.any(m):
                diff = np.abs(a0[m] - a1[m])
                # Huber with delta=0.18 to ignore single-pass mixing and streaks
                delta = 0.18
                huber = np.where(diff <= delta, 0.5 * diff * diff / delta, diff - 0.5 * delta)
                hu_loss = float(np.mean(huber))
            else:
                hu_loss = 0.0

            r0 = r_feat[rows, 0, 4:36]
            r1 = r_feat[rows, 1, 4 + d : 36 + d]
            rdiff = r0 - r1
            r_loss = float(np.mean(rdiff * rdiff))

            loss = hu_loss + 12.0 * r_loss
            if loss < best_loss - 1e-12:
                best_loss = loss
                best_d = d
        out[rows] = best_d
    return out
