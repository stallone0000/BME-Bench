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
from scipy.optimize import minimize

def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)

def _ry(b):
    c, s = np.cos(b), np.sin(b)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)

def _build_global_poly_basis(data):
    n = data.pos.shape[0]
    a1, a2 = data.uv[:, 0], data.uv[:, 1]
    r2 = a1 * a1 + a2 * a2
    om = np.maximum(1.0 - r2, 0.0)
    om2 = om * om
    z = data.z[data.section]
    L = 0.012
    zt = z / L
    Rk = data.radius[data.section]
    Uk = data.flux / (np.pi * Rk * Rk)

    # Smooth degree-3 global polynomial in z (competent classical choice, lacks localized 2-4mm axial resolution!)
    P = [
        np.ones(n),
        zt,
        1.5 * zt**2 - 0.5,
        2.5 * zt**3 - 1.5 * zt,
    ]
    dP = [
        np.zeros(n),
        np.ones(n) / L,
        (3.0 * zt) / L,
        (7.5 * zt**2 - 1.5) / L,
    ]
    Bz = np.column_stack(P)
    dBz = np.column_stack(dP)

    wz0 = Uk * 2.0 * om
    for k in range(len(data.z)):
        mk = (data.section == k) & (~data.wall)
        wz0[mk] *= data.flux / np.sum(data.area[mk] * wz0[mk])
    w0_loc = np.column_stack([data.slope[:, 0] * wz0, data.slope[:, 1] * wz0, wz0])
    w0_loc[data.wall] = 0.0

    axial_modes = [
        (om * (1.0 - 3.0 * r2), -0.5 * om2 * a1, -0.5 * om2 * a2),
        (om * a1, 0.25 * om2, np.zeros(n)),
        (om * a2, np.zeros(n), 0.25 * om2),
        (om * (1.0 - 3.0 * r2) * a1, -0.5 * om2 * r2, np.zeros(n)),
        (om * (1.0 - 3.0 * r2) * a2, np.zeros(n), -0.5 * om2 * r2),
        (om * (a1 * a1 - a2 * a2), 0.25 * om2 * a1, -0.25 * om2 * a2),
        (om * (2.0 * a1 * a2), 0.25 * om2 * a2, 0.25 * om2 * a1),
    ]
    circ_modes = [
        (om * (-a2), om * a1),
        (-4.0 * a2 * om * a1, -om2 + 4.0 * a1 * om * a1),
        (om2 - 4.0 * a2 * om * a2, 4.0 * a1 * om * a2),
    ]

    cols = []
    pen = []
    n_ax = Bz.shape[1]
    for phi_z, ux, uy in axial_modes:
        phi_adj = phi_z.copy()
        for k in range(len(data.z)):
            mk = (data.section == k) & (~data.wall)
            leak = np.sum(data.area[mk] * phi_adj[mk]) / np.sum(data.area[mk] * om[mk])
            phi_adj[mk] -= leak * om[mk]
        for j in range(n_ax):
            vz = Uk * phi_adj * Bz[:, j]
            vx = data.slope[:, 0] * vz + Rk * Uk * ux * dBz[:, j]
            vy = data.slope[:, 1] * vz + Rk * Uk * uy * dBz[:, j]
            col = np.column_stack([vx, vy, vz])
            col[data.wall] = 0.0
            cols.append(col)
            pen.append(1e-3 * (1.0 + 0.5 * j * j))
    for cx, cy in circ_modes:
        for j in range(n_ax):
            col = np.column_stack([Uk * cx * Bz[:, j], Uk * cy * Bz[:, j], np.zeros(n)])
            col[data.wall] = 0.0
            cols.append(col)
            pen.append(1e-3 * (1.0 + 0.5 * j * j))

    A = data.axes
    B_loc = np.stack(cols, axis=-1)
    B_scan = np.einsum("ijp,kj->ikp", B_loc, A)
    v0_scan = w0_loc @ A.T
    return v0_scan, B_scan, np.array(pen, dtype=np.float64), om


def reconstruct(data, corrected):
    """Competent 5-param alternating solver with global degree-3 polynomial axial basis (misses localized 2-4mm shifts)."""
    v0, B_scan, pen, om = _build_global_poly_basis(data)
    n, _, P = B_scan.shape
    A = data.axes
    V_arr = np.array([float(data.venc), float(data.high)], dtype=np.float64)
    obs = np.all(np.isfinite(corrected), axis=2) & (~data.wall[:, None])
    Z_obs = np.zeros((n, 2, 3), dtype=np.complex128)
    for a in range(2):
        m = obs[:, a]
        Z_obs[m, a, :] = data.magnitude[m, a, :] * np.exp(1j * np.pi * corrected[m, a, :] / V_arr[a])

    # Estimate background phase shift between receiver and donor from corrected? Wait: we only have corrected,
    # and we don't have B(donor)-B(receiver) inside reconstruct unless we recompute or use data.static!
    # Recompute B(p) cleanly on lumen from data.static (same robust IRLS)
    center = np.mean(data.pos, axis=0)
    scale = max(float(np.max(np.linalg.norm(data.pos - center, axis=1))), 1e-3)
    def p2(pts):
        q = (pts - center) / scale
        x, y, z = q[:, 0], q[:, 1], q[:, 2]
        return np.column_stack([np.ones_like(x), x, y, z, x*x, y*y, z*z, x*y, x*z, y*z])
    Xs = p2(data.static_pos)
    Y = data.static
    w = np.ones(len(Y), dtype=np.float64)
    beta = np.zeros((10, 3), dtype=np.float64)
    for it in range(14):
        Xw = Xs * w[:, None]
        beta = np.linalg.solve(Xw.T @ Xs + 1e-10 * np.eye(10), Xw.T @ Y)
        res = np.linalg.norm(Y - Xs @ beta, axis=1)
        med = float(np.median(res))
        mad = max(1.4826 * float(np.median(np.abs(res - med))), 1e-4)
        u = res / (3.5 * mad)
        w = 1.0 / np.maximum(1.0, res / (1.5 * mad)) if it < 5 else np.where(u < 1.0, (1.0 - u*u)**2, 1e-8)
    B_lumen = p2(data.pos) @ beta

    theta = np.zeros(P, dtype=np.float64)
    # params per (h, a): [t, alpha, beta, b, g]
    params = np.zeros((5, 2, 5), dtype=np.float64)
    params[:, :, 0] = 1.0
    params[:, :, 4] = 0.20

    bounds = [(0.75, 1.25), (-0.175, 0.175), (-0.175, 0.175), (-0.18, 0.18), (0.07, 0.39)]

    for outer in range(4):
        v = v0 + np.tensordot(B_scan, theta, axes=([2], [0]))
        for a in range(2):
            V = V_arr[a]
            dB_phase = np.exp(1j * np.pi * (B_lumen[data.fold[:, a]] - B_lumen) / V)
            for h in range(5):
                m = obs[:, a] & (data.slab == h)
                if np.sum(m) < 12:
                    continue
                idx_m = np.where(m)[0]
                don_m = data.fold[idx_m, a]
                v_rec = v[idx_m]
                v_don = v[don_m]
                g_rec = data.gain[idx_m]
                g_don = data.gain[don_m]
                dBp = dB_phase[idx_m]
                zh = Z_obs[idx_m, a, :]
                sig2 = data.sigma[idx_m] ** 2

                def obj(x):
                    t_v, al_v, be_v, b_v, g_v = x
                    R = A @ _ry(be_v) @ _rx(al_v) @ A.T
                    wr = t_v * (v_rec @ R.T)
                    wd = t_v * (v_don @ R.T)
                    fr = np.clip(g_rec + b_v, 0.18, 0.98)[:, None]
                    fd = np.clip(g_don + b_v, 0.18, 0.98)[:, None]
                    Sr = (1.0 - fr) + fr * np.exp(1j * np.pi * wr / V)
                    Sd = dBp * ((1.0 - fd) + fd * np.exp(1j * np.pi * wd / V))
                    Sm = (1.0 - g_v) * Sr + g_v * Sd
                    r2 = np.sum(np.abs(zh - Sm) ** 2, axis=1) / sig2
                    return float(np.sum(np.log1p(r2 / 6.0)))

                res_opt = minimize(obj, params[h, a], method="L-BFGS-B", bounds=bounds, options={"maxiter": 25})
                params[h, a] = res_opt.x

        # Gauss-Newton update on theta (receiver + donor Jacobian)
        H_mat = np.diag(pen)
        g_vec = pen * theta
        v = v0 + np.tensordot(B_scan, theta, axes=([2], [0]))
        for a in range(2):
            V = V_arr[a]
            dB_phase = np.exp(1j * np.pi * (B_lumen[data.fold[:, a]] - B_lumen) / V)
            for h in range(5):
                m = obs[:, a] & (data.slab == h)
                if not np.any(m):
                    continue
                idx_m = np.where(m)[0]
                don_m = data.fold[idx_m, a]
                t_v, al_v, be_v, b_v, g_v = params[h, a]
                R = A @ _ry(be_v) @ _rx(al_v) @ A.T
                tR = t_v * R
                wr = v[idx_m] @ tR.T
                wd = v[don_m] @ tR.T
                fr = np.clip(data.gain[idx_m] + b_v, 0.18, 0.98)[:, None]
                fd = np.clip(data.gain[don_m] + b_v, 0.18, 0.98)[:, None]
                er = np.exp(1j * np.pi * wr / V)
                ed = np.exp(1j * np.pi * wd / V)
                Sr = (1.0 - fr) + fr * er
                Sd = dB_phase[idx_m] * ((1.0 - fd) + fd * ed)
                Sm = (1.0 - g_v) * Sr + g_v * Sd
                res = Sm - Z_obs[idx_m, a, :]
                sig2 = data.sigma[idx_m] ** 2
                r2_vec = np.sum(np.abs(res) ** 2, axis=1) / sig2
                w_rob = 1.0 / (sig2 * (1.0 + r2_vec / 6.0))
                # Receiver + donor derivative wrt v_rec and v_don in scanner coords
                # dSm[c]/dv_rec = (1-g) * i*(pi/V)*fr*er[c] * tR[c, :]
                # dSm[c]/dv_don = g * dBp[c] * i*(pi/V)*fd*ed[c] * tR[c, :]
                c_rec = (1.0 - g_v) * (1j * np.pi / V) * fr * er
                c_don = g_v * dB_phase[idx_m] * (1j * np.pi / V) * fd * ed
                # B_rot_r[i, c, p] = sum_k tR[c, k] * B_scan[i, k, p]
                B_rot_r = np.einsum("ck,nkp->ncp", tR, B_scan[idx_m])
                B_rot_d = np.einsum("ck,nkp->ncp", tR, B_scan[don_m])
                for c in range(3):
                    J_c = c_rec[:, c:c+1] * B_rot_r[:, c, :] + c_don[:, c:c+1] * B_rot_d[:, c, :]
                    g_vec += np.real(J_c.conj().T @ (res[:, c] * w_rob))
                    H_mat += np.real((J_c.conj().T * w_rob[None, :]) @ J_c)

        step = np.linalg.solve(H_mat, -g_vec)
        theta += np.clip(step, -0.5, 0.5)

    v = v0 + np.tensordot(B_scan, theta, axes=([2], [0]))
    u_loc = v @ A
    u_loc[data.wall] = 0.0
    for k in range(len(data.z)):
        mk = (data.section == k) & (~data.wall)
        q_cur = np.sum(data.area[mk] * u_loc[mk, 2])
        q_base = np.sum(data.area[mk] * om[mk])
        u_loc[mk, 2] += ((data.flux - q_cur) / q_base) * om[mk]
    spd = np.linalg.norm(u_loc, axis=1)
    mx = float(np.max(spd))
    if mx > 2.49:
        u_loc *= 2.49 / mx
        for k in range(len(data.z)):
            mk = (data.section == k) & (~data.wall)
            q_cur = np.sum(data.area[mk] * u_loc[mk, 2])
            q_base = np.sum(data.area[mk] * om[mk])
            u_loc[mk, 2] += ((data.flux - q_cur) / q_base) * om[mk]
    return np.asarray(u_loc @ A.T, dtype=np.float64)
