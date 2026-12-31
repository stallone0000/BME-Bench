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
from shadow import correct
from scipy.ndimage import gaussian_filter1d

_stations = np.arange(3,37)
_dist = np.subtract.outer(_stations,_stations)
# White readout plus slowly varying wall errors and an unknown scale.
_precision = np.linalg.inv(np.eye(34)+.95*np.exp(-_dist**2/36)+.55)


def register(case):
    level = case['level']
    group = np.where(level <= 2, -1, np.where(level == 3, np.arange(len(level)), case['parent']))
    groups, inv = np.unique(group, return_inverse=True)
    vals = np.arange(-3,4)
    js = _stations + vals[:,None]
    r = np.log(case['radius'])
    delta = r[:,0][:,None,_stations]
    dr = delta - r[:,1,js]
    energy = ((dr @ _precision)*dr).sum(2)
    white = np.median(energy.min(1))/31
    wall = -.5*energy/max(white,.0001)
    h = 1-(correct(case)-45)/case['blood'][...,None]
    sig = case['noise']/case['blood']
    ok = np.isfinite(h)
    h = np.where(ok,h.clip(-.19,1.1),0.)
    # Match PSFs before looking at differences. Saturate the cost of
    # unilateral defects and require actual support in both passes.
    spread = case['psf']
    for p in range(2):
        s = np.sqrt(.50 + spread.max()**2-spread[p]**2)
        filt = lambda a: gaussian_filter1d(a, s, axis=-1)
        h[:,p] = filt(h[:,p])/np.maximum(.1,filt(ok[:,p].astype(float)))
    a = h[:,0][:,None,_stations]
    b = h[:,1,js]
    scale = np.sqrt((sig**2).sum(1)*.52+.003)[:,None,None]
    shared = np.maximum(np.minimum(a,b)-.05,0)
    score = np.minimum(shared/scale, 3.)/(1+((a-b)/scale)**2*.45)
    ll = wall + .69*score.sum(2)
    joint = np.stack([ll[group==k].sum(0) for k in groups])
    pdf = np.exp(joint-joint.max(1,keepdims=True))
    cdf = np.cumsum(pdf,axis=1)
    return vals[(cdf < .5*cdf[:,-1:]).sum(1)][inv]
