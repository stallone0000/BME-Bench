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
def _build_incompressible_basis(data):
    N = len(data.pos)
    K = len(data.z)
    wall = data.wall
    sec = data.section
    xi, eta = data.uv[:, 0], data.uv[:, 1]
    r2 = xi * xi + eta * eta
    q = np.where(wall, 0.0, np.maximum(0.0, 1.0 - r2))
    q2 = q * q
    R_n = data.radius[sec]
    U_n = data.flux / (np.pi * R_n ** 2)
    L_half = max(float(np.max(np.abs(data.z))), 1e-6)
    zeta = data.z[sec] / L_half

    P_ax = np.column_stack([
        np.ones(N), zeta, 0.5 * (3 * zeta ** 2 - 1),
        0.5 * (5 * zeta ** 3 - 3 * zeta), 0.125 * (35 * zeta ** 4 - 30 * zeta ** 2 + 3),
    ])
    dP_ax = np.column_stack([
        np.zeros(N), np.ones(N), 3 * zeta,
        0.5 * (15 * zeta ** 2 - 3), 0.125 * (140 * zeta ** 3 - 60 * zeta),
    ]) / L_half

    base_wz = q * (1.0 + 0.5 * r2) * U_n
    for k in range(K):
        mk = (sec == k) & (~wall)
        base_wz[mk] *= data.flux / float(np.sum(data.area[mk] * base_wz[mk]))

    g1_raw = np.where(wall, 0.0, 1.0 - r2 * r2)
    g1_norm = g1_raw.copy()
    for k in range(K):
        mk = (sec == k) & (~wall)
        g1_norm[mk] /= float(np.sum(data.area[mk] * g1_raw[mk])) / (np.pi * data.radius[k] ** 2)

    coupled = [
        (g1_norm - 2.0 * q, 0.25 * q2 * xi, 0.25 * q2 * eta),
        (q * xi, 0.25 * q2, np.zeros(N)),
        (q * eta, np.zeros(N), 0.25 * q2),
        (q * (xi * xi - eta * eta), 0.25 * q2 * xi, -0.25 * q2 * eta),
        (q * (2.0 * xi * eta), 0.25 * q2 * eta, 0.25 * q2 * xi),
    ]
    Phi_list = []
    for mz, rx, ry in coupled:
        mo = mz.copy()
        for k in range(K):
            mk = (sec == k) & (~wall)
            num = float(np.sum(data.area[mk] * mo[mk] * U_n[mk]))
            den = float(np.sum(data.area[mk] * base_wz[mk]))
            mo[mk] -= (num / den) * (base_wz[mk] / U_n[mk])
        mo[wall] = 0.0
        for p in range(5):
            wz_p = U_n * mo * P_ax[:, p]
            wx_p = data.slope[:, 0] * wz_p + (U_n * R_n * dP_ax[:, p]) * rx
            wy_p = data.slope[:, 1] * wz_p + (U_n * R_n * dP_ax[:, p]) * ry
            Phi_list.append(np.column_stack([wx_p, wy_p, wz_p]))

    psi_polys = [
        (np.ones(N), np.zeros(N), np.zeros(N)),
        (xi, np.ones(N), np.zeros(N)),
        (eta, np.zeros(N), np.ones(N)),
        (xi * xi - eta * eta, 2 * xi, -2 * eta),
        (2 * xi * eta, 2 * eta, 2 * xi),
    ]
    for P, dPx, dPy in psi_polys:
        sx = -4.0 * eta * q * P + q2 * dPy
        sy = 4.0 * xi * q * P - q2 * dPx
        for p in range(4):
            Phi_list.append(np.column_stack([U_n * sx * P_ax[:, p], U_n * sy * P_ax[:, p], np.zeros(N)]))

    Phi_loc = np.stack(Phi_list, axis=1)
    v0_loc = np.column_stack([data.slope[:, 0] * base_wz, data.slope[:, 1] * base_wz, base_wz])
    v0_scan = v0_loc @ data.axes.T
    Phi_scan = np.einsum("nmk,ck->nmc", Phi_loc, data.axes)
    return v0_scan, Phi_scan

def reconstruct(data, corrected):
    """Round-0 winning strategy: treat high-VENC as unwrapped anchor to unwrap low-VENC,
    then fit exact incompressible spectral pipe basis with IRLS outlier rejection.
    Ignores partial-volume mixing (f < 1) and slab beat-to-beat scaling t[h,a].
    """
    v0_scan, Phi_scan = _build_incompressible_basis(data)
    wall = data.wall
    n_th = Phi_scan.shape[1]

    # Step 1: Fit high-VENC directly (Round-0 assumption: high-VENC is unwrapped)
    ok1 = (~wall) & np.all(np.isfinite(corrected[:, 1, :]), axis=1)
    idx1 = np.where(ok1)[0]
    A1 = np.transpose(Phi_scan[idx1], (0, 2, 1)).reshape(-1, n_th)
    y1 = (corrected[idx1, 1, :] - v0_scan[idx1]).ravel()
    w1 = np.ones(len(y1), dtype=np.float64)
    reg = 0.05 * np.eye(n_th)
    for _ in range(6):
        Aw = A1 * w1[:, None]
        th = np.linalg.solve(Aw.T @ A1 + reg, Aw.T @ y1)
        res = np.abs(A1 @ th - y1)
        mad = max(float(np.median(res)) * 1.4826, 0.02)
        w1 = 1.0 / (1.0 + (res / (2.5 * mad)) ** 2)

    # Step 2: Unwrap low-VENC using high-VENC anchor and refit both channels jointly
    v_anc = v0_scan + np.einsum("nmc,m->nc", Phi_scan, th)
    ok0 = (~wall) & np.all(np.isfinite(corrected[:, 0, :]), axis=1)
    idx0 = np.where(ok0)[0]
    V0 = float(data.venc)
    k0 = np.round((v_anc[idx0] - corrected[idx0, 0, :]) / (2.0 * V0))
    u0_unwrap = corrected[idx0, 0, :] + 2.0 * V0 * k0

    A_all = np.vstack([
        np.transpose(Phi_scan[idx0], (0, 2, 1)).reshape(-1, n_th),
        np.transpose(Phi_scan[idx1], (0, 2, 1)).reshape(-1, n_th),
    ])
    y_all = np.concatenate([
        (u0_unwrap - v0_scan[idx0]).ravel(),
        (corrected[idx1, 1, :] - v0_scan[idx1]).ravel(),
    ])
    w = np.ones(len(y_all), dtype=np.float64)
    reg2 = 0.01 * np.eye(n_th)
    for _ in range(8):
        Aw = A_all * w[:, None]
        th = np.linalg.solve(Aw.T @ A_all + reg2, Aw.T @ y_all)
        res = np.abs(A_all @ th - y_all)
        mad = max(float(np.median(res)) * 1.4826, 0.015)
        w = 1.0 / (1.0 + (res / (2.5 * mad)) ** 2)

    dv = np.einsum("nmc,m->nc", Phi_scan, th)
    # Keep flux exact (since Phi_scan has zero section flux) while guaranteeing speed <= 2.45
    alpha = 1.0
    v = v0_scan + dv
    for _ in range(30):
        v = v0_scan + alpha * dv
        if float(np.max(np.linalg.norm(v, axis=1))) <= 2.45:
            break
        alpha *= 0.75
    if float(np.max(np.linalg.norm(v, axis=1))) > 2.45:
        v = v0_scan.copy()
    v[wall] = 0.0
    return np.ascontiguousarray(v, dtype=np.float64)
