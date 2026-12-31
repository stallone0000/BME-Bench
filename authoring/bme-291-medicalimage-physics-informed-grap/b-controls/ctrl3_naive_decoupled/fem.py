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
    N = len(data.pos)
    K = len(data.z)
    axes = data.axes
    R = data.radius[data.section]
    u_uv, v_uv = data.uv[:, 0], data.uv[:, 1]
    omr2 = 1.0 - (u_uv ** 2 + v_uv ** 2)
    uz_0 = (2.0 * data.flux / (np.pi * R * R)) * omr2
    u0_loc = np.column_stack([np.zeros(N), np.zeros(N), uz_0])
    u0_loc[data.wall] = 0.0
    u0_scan = u0_loc @ axes.T

    Phi = np.column_stack([omr2, omr2 * u_uv, omr2 * v_uv, omr2 * u_uv * u_uv, omr2 * u_uv * v_uv, omr2 * v_uv * v_uv])
    Phi[data.wall] = 0.0
    m1 = corrected[:, 1, :]
    obs1 = np.all(np.isfinite(m1), axis=1) & (~data.wall)
    g = data.gain
    u_out = u0_scan.copy()
    for k in range(K):
        sec = data.section == k
        s1 = sec & obs1
        if np.sum(s1) >= 6:
            A1 = g[s1, None] * Phi[s1]
            r1 = m1[s1] - g[s1, None] * u0_scan[s1]
            c_mat = np.linalg.solve(A1.T @ A1 + 0.5 * np.eye(6), A1.T @ r1)
            u_out[sec] = u0_scan[sec] + Phi[sec] @ c_mat
    u_loc = u_out @ axes
    u_loc[data.wall] = 0.0
    for k in range(K):
        mask = (data.section == k) & (~data.wall)
        dq = data.flux - float(np.sum(data.area[mask] * u_loc[mask, 2]))
        om = omr2[mask]
        u_loc[mask, 2] += (dq / float(np.sum(data.area[mask] * om))) * om
    u_final = u_loc @ axes.T
    spd = np.linalg.norm(u_final, axis=1)
    if np.max(spd) > 2.49:
        u_final *= np.where(spd > 2.49, 2.49 / spd, 1.0)[:, None]
    return np.ascontiguousarray(u_final, dtype=np.float64)
