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
    L = 0.5 * (data.z[-1] - data.z[0])
    z_mid = 0.5 * (data.z[-1] + data.z[0])
    s = (data.z[data.section] - z_mid) / L
    u = data.uv[:, 0]
    v = data.uv[:, 1]
    r2 = u * u + v * v
    omr2 = 1.0 - r2
    R = data.radius[data.section]

    deg_z = 5
    T = np.zeros((N, deg_z + 1))
    T[:, 0] = 1.0
    T[:, 1] = s
    for d in range(2, deg_z + 1):
        T[:, d] = 2.0 * s * T[:, d - 1] - T[:, d - 2]

    monos = [(0,0),(1,0),(0,1),(2,0),(1,1),(0,2),(3,0),(2,1),(1,2),(0,3)]
    cols = []
    pens = []
    for d in range(deg_z + 1):
        for (a, b) in monos:
            col = omr2 * (u ** a) * (v ** b) * T[:, d]
            col[data.wall] = 0.0
            cols.append(col)
            pens.append(1.0 + 0.5 * d * d + 0.5 * (a + b) ** 2)
    Phi = np.column_stack(cols)
    cn = np.sqrt(np.mean(Phi * Phi, axis=0)) + 1e-12
    Phi /= cn[None, :]
    P_dim = Phi.shape[1]
    lam_reg = 1.5 * np.array(pens)

    uz_0 = (2.0 * data.flux / (np.pi * R * R)) * omr2
    u0_loc = np.column_stack([data.slope[:, 0] * uz_0, data.slope[:, 1] * uz_0, uz_0])
    u0_loc[data.wall] = 0.0
    u0_scan = u0_loc @ axes.T

    m0 = corrected[:, 0, :]
    m1 = corrected[:, 1, :]
    obs0 = np.all(np.isfinite(m0), axis=1) & (~data.wall)
    obs1 = np.all(np.isfinite(m1), axis=1) & (~data.wall)
    g = data.gain
    sig = data.sigma
    venc = data.venc

    A1 = (g[obs1, None] / (2.1 * sig[obs1, None])) * Phi[obs1]
    r1 = (m1[obs1] - g[obs1, None] * u0_scan[obs1]) / (2.1 * sig[obs1, None])
    w1 = np.ones(np.sum(obs1))
    C_mat = np.zeros((P_dim, 3))
    for _ in range(5):
        H = A1.T @ (w1[:, None] * A1) + np.diag(lam_reg * 6.0)
        C_mat = np.linalg.solve(H, A1.T @ (w1[:, None] * r1))
        res = np.linalg.norm(r1 - A1 @ C_mat, axis=1)
        w1 = np.where(res <= 2.5, 1.0, 2.5 / np.maximum(res, 1e-12))

    A0 = (g[obs0, None] / sig[obs0, None]) * Phi[obs0]
    u_cur = u0_scan + Phi @ C_mat
    for outer in range(8):
        pred0 = g[obs0, None] * u_cur[obs0]
        k_wrap = np.round((pred0 - m0[obs0]) / (2.0 * venc))
        m0_u = m0[obs0] + 2.0 * venc * k_wrap
        r0 = (m0_u - g[obs0, None] * u0_scan[obs0]) / sig[obs0, None]
        res0 = np.linalg.norm((m0_u - pred0) / sig[obs0, None], axis=1)
        res1 = np.linalg.norm((m1[obs1] - g[obs1, None] * u_cur[obs1]) / (2.1 * sig[obs1, None]), axis=1)
        if outer < 3:
            w0 = np.where(res0 <= 2.5, 1.0, 2.5 / np.maximum(res0, 1e-12))
            w1 = np.where(res1 <= 2.5, 1.0, 2.5 / np.maximum(res1, 1e-12))
        else:
            c_t = 5.5
            w0 = np.where(res0 < c_t, (1.0 - (res0 / c_t) ** 2) ** 2, 0.0)
            w1 = np.where(res1 < c_t, (1.0 - (res1 / c_t) ** 2) ** 2, 0.0)
        H = A0.T @ (w0[:, None] * A0) + A1.T @ (w1[:, None] * A1) + np.diag(lam_reg)
        C_mat = np.linalg.solve(H, A0.T @ (w0[:, None] * r0) + A1.T @ (w1[:, None] * r1))
        u_cur = u0_scan + Phi @ C_mat

    u_loc = u_cur @ axes
    u_loc[data.wall] = 0.0
    for k in range(K):
        mask = (data.section == k) & (~data.wall)
        dq = data.flux - float(np.sum(data.area[mask] * u_loc[mask, 2]))
        om = omr2[mask]
        duz = (dq / float(np.sum(data.area[mask] * om))) * om
        u_loc[mask, 2] += duz
        u_loc[mask, 0] += data.slope[mask, 0] * duz
        u_loc[mask, 1] += data.slope[mask, 1] * duz
    return np.ascontiguousarray(u_loc @ axes.T, dtype=np.float64)
