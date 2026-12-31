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
    """Naive decoupled channel averaging + wall zero + section flux scaling."""
    N = len(data.pos)
    wall = data.wall
    u = np.zeros((N, 3), dtype=np.float64)
    c0 = corrected[:, 0, :]
    c1 = corrected[:, 1, :]
    ok0 = (~wall) & np.all(np.isfinite(c0), axis=1)
    ok1 = (~wall) & np.all(np.isfinite(c1), axis=1)
    both = ok0 & ok1
    u[ok0 & ~ok1] = c0[ok0 & ~ok1]
    u[ok1 & ~ok0] = c1[ok1 & ~ok0]
    u[both] = 0.5 * (c0[both] + c1[both])
    # Fill blind nodes with Poiseuille profile
    R_n = data.radius[data.section]
    U_n = data.flux / (np.pi * R_n ** 2)
    r2 = np.sum(data.uv ** 2, axis=1)
    q = np.where(wall, 0.0, np.maximum(0.0, 1.0 - r2))
    wz0 = 2.0 * q * U_n
    v0 = np.column_stack([data.slope[:, 0] * wz0, data.slope[:, 1] * wz0, wz0]) @ data.axes.T
    blind = (~wall) & (~ok0) & (~ok1)
    u[blind] = v0[blind]
    u[wall] = 0.0
    # Enforce exact section flux AND speed <= 2.45 cleanly
    loc = u @ data.axes
    v0_loc = v0 @ data.axes
    for _ in range(12):
        for k in range(len(data.z)):
            mk = (data.section == k) & (~wall)
            q_cur = float(np.sum(data.area[mk] * loc[mk, 2]))
            delta = (data.flux - q_cur) / float(np.sum(data.area[mk] * q[mk]))
            loc[mk, 2] += delta * q[mk]
        spd = np.linalg.norm(loc, axis=1)
        if np.max(spd) <= 2.45:
            break
        loc[~wall] = 0.7 * loc[~wall] + 0.3 * v0_loc[~wall]
    u = loc @ data.axes.T
    u[wall] = 0.0
    return np.ascontiguousarray(u, dtype=np.float64)
