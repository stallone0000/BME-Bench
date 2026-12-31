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
    """Strong competent classical Round-1 baseline:
    - Exact incompressible 45-mode spectral pipe basis (zero wall, exact section flux)
    - Uses nominal moving fraction gain[i] to invert complex signal (Z - (1-g)) / g
      and unwrap both channels using Poiseuille + iterative model guidance
    - Estimates per-slab beat factors t[h, a] via IRLS alternating with velocity fit
    - BUT ignores unknown slab moving-fraction bias b[h, a] in [-0.18, 0.18] (assumes b=0)!
    """
    v0_scan, Phi_scan = _build_incompressible_basis(data)
    wall = data.wall
    n_th = Phi_scan.shape[1]
    V_arr = (float(data.venc), float(data.high))

    # Pre-invert nominal partial volume Z_corr - (1 - gain) -> phase angle
    # Note: uses BOTH phase and magnitude via Z = mag * exp(j*pi*corr/V),
    # then moving component estimate Z_mov = Z - (1 - gain) -> theta_nom = Arg(Z_mov)
    obs = []
    for a in range(2):
        ok = (~wall) & np.all(np.isfinite(corrected[:, a, :]), axis=1) & np.all(np.isfinite(data.magnitude[:, a, :]), axis=1)
        idx = np.where(ok)[0]
        V = V_arr[a]
        ang = np.pi * corrected[idx, a, :] / V
        mag = data.magnitude[idx, a, :]
        g = np.clip(data.gain[idx], 0.18, 0.98)[:, None]
        Zr = mag * np.cos(ang) - (1.0 - g)
        Zi = mag * np.sin(ang)
        v_wrap = (V / np.pi) * np.arctan2(Zi, Zr)
        wt_base = (g / np.maximum(data.sigma[idx][:, None], 0.05)) * (np.pi / V)
        obs.append((idx, V, v_wrap, wt_base, data.slab[idx]))

    # Alternating estimation of slab beat factors t[h, a] and incompressible velocity modes th
    th = np.zeros(n_th, dtype=np.float64)
    t_mat = np.ones((5, 2), dtype=np.float64)
    t_grid = np.linspace(0.75, 1.25, 21)

    for outer in range(4):
        v_cur = v0_scan + np.einsum("nmc,m->nc", Phi_scan, th)
        # Update t[h, a] per slab & channel by wrapped robust fit to current v_cur
        for a in range(2):
            idx, V, v_wrap, wt_base, sl = obs[a]
            vc = v_cur[idx]
            for h in range(5):
                mh = (sl == h)
                if not np.any(mh):
                    continue
                best_cost, best_t = np.inf, t_mat[h, a]
                for tg in t_grid:
                    diff = (tg * vc[mh] - v_wrap[mh] + V) % (2.0 * V) - V
                    r2 = (diff * wt_base[mh]) ** 2
                    cost = float(np.sum(np.log1p(r2 / 3.0)))
                    if cost < best_cost:
                        best_cost, best_t = cost, tg
                # Fine refine around best_t
                t_fine = np.linspace(max(0.75, best_t - 0.03), min(1.25, best_t + 0.03), 13)
                for tg in t_fine:
                    diff = (tg * vc[mh] - v_wrap[mh] + V) % (2.0 * V) - V
                    r2 = (diff * wt_base[mh]) ** 2
                    cost = float(np.sum(np.log1p(r2 / 3.0)))
                    if cost < best_cost:
                        best_cost, best_t = cost, tg
                t_mat[h, a] = best_t

        # Unwrap both channels against t_mat * v_cur and solve weighted IRLS for th
        A_parts, y_parts, w0_parts = [], [], []
        for a in range(2):
            idx, V, v_wrap, wt_base, sl = obs[a]
            th_s = t_mat[sl, a][:, None]
            pred = th_s * v_cur[idx]
            k_wrap = np.round((pred - v_wrap) / (2.0 * V))
            v_unw = (v_wrap + 2.0 * V * k_wrap) / th_s
            A_parts.append(np.transpose(Phi_scan[idx], (0, 2, 1)).reshape(-1, n_th))
            y_parts.append((v_unw - v0_scan[idx]).ravel())
            w0_parts.append(np.broadcast_to(wt_base * th_s, (len(idx), 3)).ravel())
        A = np.vstack(A_parts)
        y = np.concatenate(y_parts)
        w_base = np.concatenate(w0_parts)
        w_rob = np.ones(len(y), dtype=np.float64)
        reg = 0.08 * np.eye(n_th)
        for _ in range(5):
            wt = (w_base ** 2) * w_rob
            Aw = A * wt[:, None]
            th = np.linalg.solve(Aw.T @ A + reg, Aw.T @ y)
            res = np.abs((A @ th - y) * w_base)
            w_rob = 1.0 / (1.0 + (res / 2.2) ** 2)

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
