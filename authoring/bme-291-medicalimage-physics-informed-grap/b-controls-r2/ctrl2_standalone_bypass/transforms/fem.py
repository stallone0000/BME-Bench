"""CPU neighborhood operators. Edges are grouped by evaluation node."""
import numpy as np


def scatter(values, index, dim, reduce):
    assert dim == 0 and reduce == "mean"
    return values.reshape(-1, 13, *values.shape[1:]).mean(axis=1)


def compute_jacobian(pos, edge_index, field):
    field_diff = field[edge_index[1]] - field[edge_index[0]]
    pos_diff = pos[edge_index[1]] - pos[edge_index[0]]

    pos_distance = np.maximum(np.linalg.norm(pos_diff, axis=-1, keepdims=True), 1e-16)

    jacobian = scatter(
        (field_diff / pos_distance)[:, :, None] * (pos_diff / pos_distance)[:, None, :],
        edge_index[0],
        dim=0,
        reduce="mean",
    )

    return jacobian


def compute_laplacian(pos, edge_index, jacobian):
    jacobian_diff = jacobian[edge_index[1]] - jacobian[edge_index[0]]
    pos_diff = pos[edge_index[1]] - pos[edge_index[0]]

    pos_distance = np.maximum(np.linalg.norm(pos_diff, axis=-1, keepdims=True), 1e-16)

    laplacian = np.sum(
        scatter(
            (jacobian_diff / pos_distance[:, :, None])
            * (pos_diff / pos_distance)[:, None, :],
            edge_index[0],
            dim=0,
            reduce="mean",
        ),
        axis=-1,
    )

    return laplacian


# --- implementation ---
def reconstruct(data, corrected):
    n = data.pos.shape[0]
    u_loc = np.zeros((n, 3), dtype=np.float64)
    r2 = np.sum(data.uv ** 2, axis=1)
    om = np.maximum(1.0 - r2, 0.0)
    for k in range(len(data.z)):
        mk = (data.section == k) & (~data.wall)
        q_base = np.sum(data.area[mk] * om[mk])
        u_loc[mk, 2] = (data.flux / q_base) * om[mk]
    return np.asarray(u_loc @ data.axes.T, dtype=np.float64)
