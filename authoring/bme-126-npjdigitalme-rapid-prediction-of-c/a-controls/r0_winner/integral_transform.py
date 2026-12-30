"""Sparse projection of irregular calibration data. CPU, static linear features."""
import numpy as np
import torch


class CRSNeighborFormat(torch.nn.Module):
    """
    Neighborhood search between two arbitrary coordinate meshes.
    For each point `x` in `queries`, returns a set of the indices of all points `y` in `data`
    within the ball of radius r `B_r(x)`
    """
    def __init__(self):
        super().__init__()
        self.search_fn = self.CRS_neighbor_format

    def CRS_neighbor_format(self, edge_index: torch.Tensor, length: int):
        sources = edge_index[0]
        targets = edge_index[1]
        sort_indices = torch.argsort(sources)
        nbr_indices = targets[sort_indices]
        nbrhd_sizes = torch.cumsum(
            torch.bincount(sources, minlength=length),
            dim=0,
            dtype=edge_index.dtype) # num points in each neighborhood, summed cumulatively
        splits = torch.cat(
            (torch.zeros(1, dtype=edge_index.dtype, device=edge_index.device),
             nbrhd_sizes)
             )
        nbr_dict = {}
        nbr_dict['neighbors_index'] = nbr_indices.long()
        nbr_dict['neighbors_row_splits'] = splits.long()
        return nbr_dict

    def forward(self, edge_index, length):
        return self.search_fn(edge_index, length)


class IntegralTransform(torch.nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp

    def forward(self, y, neighbors, x, f_y):
        if x is None:
            x = y

        rep_features = y[neighbors["neighbors_index"]]


        if f_y is None:
            raise ValueError("missing features")
        else:
            in_features = f_y[neighbors["neighbors_index"]]

        num_reps = (
            neighbors["neighbors_row_splits"][1:]
            - neighbors["neighbors_row_splits"][:-1]
        )

        self_features = torch.repeat_interleave(x, num_reps, dim=0)

        agg_features = torch.cat([rep_features, self_features], dim=-1)
        rep_features = self.mlp(agg_features)

        rep_features = rep_features * in_features
        return torch.segment_reduce(rep_features, "sum", lengths=num_reps)


def project(points, cloud, fibers, fractions, pairs, width):
    """Interpolate unoriented fiber moments and six material fractions."""
    neighbors = CRSNeighborFormat()(pairs, len(points))
    dyads = fibers[:, :, None] * fibers[:, None, :]
    features = torch.cat([dyads.flatten(1), fractions], dim=1)

    def response(coords):
        delta = coords[:, :3] - coords[:, 3:]
        return torch.exp(-delta.square().sum(1, keepdim=True) / (2 * width**2))

    wall = IntegralTransform(response)(cloud, neighbors, points, features)
    wall /= wall[:, 9:].sum(1, keepdim=True)
    return wall[:, :9].reshape(-1, 3, 3).numpy(), wall[:, 9:].numpy()


# EDIT BELOW
def edge_features(xyz, edges, moment, fractions):
    """Return the (E,6) regional transit coefficients."""
    first, second = edges.T
    displacement = xyz[second] - xyz[first]
    squared_length = np.einsum("ei,ei->e", displacement, displacement)

    def endpoint_coefficients(nodes):
        directional_moment = np.einsum(
            "ei,eij,ej->e", displacement, moment[nodes], displacement
        )
        length = np.sqrt(squared_length - 0.8 * directional_moment)
        return length[:, None] * fractions[nodes]

    return (endpoint_coefficients(first) + endpoint_coefficients(second)) / 1.5
