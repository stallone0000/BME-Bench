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
    omr2_2 = omr2 * omr2
    R = data.radius[data.section]

    deg_z = 5
    T = np.zeros((N, deg_z + 1))
    dT = np.zeros((N, deg_z + 1))
    T[:, 0] = 1.0
    T[:, 1] = s
    dT[:, 1] = 1.0 / L
    for d in range(2, deg_z + 1):
        T[:, d] = 2.0 * s * T[:, d - 1] - T[:, d - 2]
        dT[:, d] = (2.0 * T[:, d - 1] + 2.0 * s * (dT[:, d - 1] * L) - (dT[:, d - 2] * L)) / L

    monos = [(0,0),(1,0),(0,1),(2,0),(1,1),(0,2),(3,0),(2,1),(1,2),(0,3)]
    n_m = len(monos)
    P = np.zeros((N, n_m))
    Pu = np.zeros((N, n_m))
    Pv = np.zeros((N, n_m))
    for j, (a, b) in enumerate(monos):
        P[:, j] = (u ** a) * (v ** b)
        Pu[:, j] = a * (u ** max(a - 1, 0)) * (v ** b) if a > 0 else 0.0
        Pv[:, j] = b * (u ** a) * (v ** max(b - 1, 0)) if b > 0 else 0.0

    basis_cols = []
    deg_pen = []
    for d in range(deg_z + 1):
        for j, (a, b) in enumerate(monos):
            div_w = omr2_2 * Pu[:, j] - 4.0 * omr2 * u * P[:, j]
            uz = -T[:, d] * div_w / (R * R)
            qx = dT[:, d] * omr2_2 * P[:, j] / R
            col = np.column_stack([data.slope[:, 0] * uz + qx, data.slope[:, 1] * uz, uz])
            col[data.wall] = 0.0
            basis_cols.append(col)
            deg_pen.append(1.0 + 0.5 * d * d + 0.5 * (a + b) ** 2)
    for d in range(deg_z + 1):
        for j, (a, b) in enumerate(monos):
            div_w = omr2_2 * Pv[:, j] - 4.0 * omr2 * v * P[:, j]
            uz = -T[:, d] * div_w / (R * R)
            qy = dT[:, d] * omr2_2 * P[:, j] / R
            col = np.column_stack([data.slope[:, 0] * uz, data.slope[:, 1] * uz + qy, uz])
            col[data.wall] = 0.0
            basis_cols.append(col)
            deg_pen.append(1.0 + 0.5 * d * d + 0.5 * (a + b) ** 2)
    for d in range(deg_z + 1):
        for j, (a, b) in enumerate(monos):
            dpsi_du = -4.0 * omr2 * u * P[:, j] + omr2_2 * Pu[:, j]
            dpsi_dv = -4.0 * omr2 * v * P[:, j] + omr2_2 * Pv[:, j]
            col = np.column_stack([T[:, d] * dpsi_dv / R, -T[:, d] * dpsi_du / R, np.zeros(N)])
            col[data.wall] = 0.0
            basis_cols.append(col)
            deg_pen.append(1.0 + 0.5 * d * d + 0.5 * (a + b) ** 2)

    B_local = np.stack(basis_cols, axis=-1)
    B_scan = np.einsum("nip,ji->njp", B_local, axes)
    col_norm = np.sqrt(np.mean(B_scan * B_scan, axis=(0, 1))) + 1e-12
    B_scan = B_scan / col_norm[None, None, :]

    uz_0 = (2.0 * data.flux / (np.pi * R * R)) * omr2
    u0_local = np.column_stack([data.slope[:, 0] * uz_0, data.slope[:, 1] * uz_0, uz_0])
    u0_local[data.wall] = 0.0
    u0_scan = u0_local @ axes.T

    m0 = corrected[:, 0, :]
    m1 = corrected[:, 1, :]
    obs0 = np.all(np.isfinite(m0), axis=1) & (~data.wall)
    obs1 = np.all(np.isfinite(m1), axis=1) & (~data.wall)
    g = data.gain
    sig = data.sigma
    venc = data.venc
    P_tot = B_scan.shape[2]
    lam_reg = 1.5 * np.array(deg_pen, dtype=np.float64)

    A1 = (g[obs1, None, None] / (2.1 * sig[obs1, None, None])) * B_scan[obs1]
    r1_0 = (m1[obs1] - g[obs1, None] * u0_scan[obs1]) / (2.1 * sig[obs1, None])
    A1_flat = A1.reshape(-1, P_tot)
    w1 = np.ones(np.sum(obs1), dtype=np.float64)
    theta = np.zeros(P_tot, dtype=np.float64)
    for _ in range(6):
        ww = np.repeat(w1, 3)
        H = A1_flat.T @ (ww[:, None] * A1_flat) + np.diag(lam_reg * 6.0)
        theta = np.linalg.solve(H, A1_flat.T @ (ww * r1_0.ravel()))
        res = np.linalg.norm(r1_0 - (A1_flat @ theta).reshape(-1, 3), axis=1)
        w1 = np.where(res <= 2.5, 1.0, 2.5 / np.maximum(res, 1e-12))

    A0 = (g[obs0, None, None] / sig[obs0, None, None]) * B_scan[obs0]
    A0_flat = A0.reshape(-1, P_tot)
    u_cur = u0_scan + np.einsum("njp,p->nj", B_scan, theta)

    for outer in range(8):
        pred_m0 = g[obs0, None] * u_cur[obs0]
        k_wrap = np.round((pred_m0 - m0[obs0]) / (2.0 * venc))
        m0_unw = m0[obs0] + 2.0 * venc * k_wrap
        r0 = (m0_unw - g[obs0, None] * u0_scan[obs0]) / sig[obs0, None]
        res0 = np.linalg.norm((m0_unw - pred_m0) / sig[obs0, None], axis=1)
        res1 = np.linalg.norm((m1[obs1] - g[obs1, None] * u_cur[obs1]) / (2.1 * sig[obs1, None]), axis=1)
        if outer < 3:
            w0 = np.where(res0 <= 2.5, 1.0, 2.5 / np.maximum(res0, 1e-12))
            w1 = np.where(res1 <= 2.5, 1.0, 2.5 / np.maximum(res1, 1e-12))
        else:
            c_tuk = 5.5
            w0 = np.where(res0 < c_tuk, (1.0 - (res0 / c_tuk) ** 2) ** 2, 0.0)
            w1 = np.where(res1 < c_tuk, (1.0 - (res1 / c_tuk) ** 2) ** 2, 0.0)
        ww0 = np.repeat(w0, 3)
        ww1 = np.repeat(w1, 3)
        H = A0_flat.T @ (ww0[:, None] * A0_flat) + A1_flat.T @ (ww1[:, None] * A1_flat) + np.diag(lam_reg)
        rhs = A0_flat.T @ (ww0 * r0.ravel()) + A1_flat.T @ (ww1 * r1_0.ravel())
        theta = np.linalg.solve(H, rhs)
        u_cur = u0_scan + np.einsum("njp,p->nj", B_scan, theta)

    u_loc = u_cur @ axes
    u_loc[data.wall] = 0.0
    for k in range(K):
        mask = (data.section == k) & (~data.wall)
        dq = data.flux - float(np.sum(data.area[mask] * u_loc[mask, 2]))
        om = 1.0 - (data.uv[mask, 0] ** 2 + data.uv[mask, 1] ** 2)
        duz = (dq / float(np.sum(data.area[mask] * om))) * om
        u_loc[mask, 2] += duz
        u_loc[mask, 0] += data.slope[mask, 0] * duz
        u_loc[mask, 1] += data.slope[mask, 1] * duz
    return np.ascontiguousarray(u_loc @ axes.T, dtype=np.float64)
