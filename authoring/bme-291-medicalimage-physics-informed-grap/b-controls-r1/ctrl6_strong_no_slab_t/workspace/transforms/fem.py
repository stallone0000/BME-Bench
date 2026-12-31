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
    """Strong competent baseline #2:
    - Exact incompressible spectral pipe basis (zero wall, exact section flux)
    - Estimates unknown slab moving-fraction bias b[h, a] via complex circle-center demixing
    - BUT ignores beat-to-beat slab scaling t[h, a] (assumes t[h, a] = 1 across all slabs)!
    """
    v0_scan, Phi_scan = _build_incompressible_basis(data)
    wall = data.wall
    n_th = Phi_scan.shape[1]
    periods = np.array([float(data.venc), float(data.high)])[None, :]
    valid = (~wall)[:, None] & np.isfinite(corrected[:, :, 0]) & np.isfinite(data.magnitude[:, :, 0])
    signal = np.nan_to_num(data.magnitude) * np.exp(1j * np.nan_to_num(corrected) * np.pi / periods[:, :, None])
    group = 2 * data.slab[:, None] + np.arange(2)
    bias = np.zeros(int(group.max()) + 1, dtype=np.float64)
    for _ in range(6):
        f = np.clip(data.gain[:, None] + bias[group], 0.18, 0.98)
        diff = signal - 1.0 + f[:, :, None]
        length = np.maximum(np.abs(diff), 1e-8)
        residual = length - f[:, :, None]
        grad = 1.0 - diff.real / length
        wt = valid[:, :, None] / (1.0 + (residual / (2.5 * data.sigma[:, None, None])) ** 4)
        num = np.bincount(group.ravel(), (wt * grad * residual).sum(2).ravel(), minlength=len(bias))
        den = np.bincount(group.ravel(), (wt * grad * grad).sum(2).ravel(), minlength=len(bias)) + 1.0
        bias += num / den
    f = np.clip(data.gain[:, None] + bias[group], 0.18, 0.98)
    fluid = signal - 1.0 + f[:, :, None]
    radial = (np.abs(fluid) - f[:, :, None]) / data.sigma[:, None, None]
    conf = valid / (1.0 + (np.sum(radial ** 2, axis=2) / 15.0) ** 3)
    y_wrap = np.angle(fluid) * periods[:, :, None] / np.pi
    noise = data.sigma[:, None] * periods / (np.pi * f)

    th = np.zeros(n_th, dtype=np.float64)
    for step, extra in enumerate([0.22, 0.12, 0.05, 0.01, 0.0, 0.0]):
        v_cur = v0_scan + np.einsum("nmc,m->nc", Phi_scan, th)
        A_parts, y_parts, w_parts = [], [], []
        for a in range(2):
            idx = np.where(valid[:, a])[0]
            V = float(periods[0, a])
            delta = y_wrap[idx, a, :] - v_cur[idx]
            delta -= (2.0 * V) * np.rint(delta / (2.0 * V))
            var = noise[idx, a] ** 2 + extra ** 2
            dist = np.sum(delta ** 2, axis=1) / var
            wt = conf[idx, a] / (1.0 + (dist / 16.0) ** 3) / var
            if step < 2 and a == 1:
                wt = wt * 3.0
            target = (v_cur[idx] + delta - v0_scan[idx]).ravel()
            A_parts.append(np.transpose(Phi_scan[idx], (0, 2, 1)).reshape(-1, n_th))
            y_parts.append(target)
            w_parts.append(np.repeat(wt, 3))
        A = np.vstack(A_parts)
        y = np.concatenate(y_parts)
        w = np.concatenate(w_parts)
        Aw = A * w[:, None]
        th = np.linalg.solve(Aw.T @ A + 0.05 * np.eye(n_th), Aw.T @ y)

    dv = np.einsum("nmc,m->nc", Phi_scan, th)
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
