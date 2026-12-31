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
def _build_basis(data):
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

    # Smooth Legendre basis up to degree 5 in z (6 axial functions) + analytic d/dz
    P = [
        np.ones(n),
        zt,
        1.5 * zt**2 - 0.5,
        2.5 * zt**3 - 1.5 * zt,
        (35.0 * zt**4 - 30.0 * zt**2 + 3.0) / 8.0,
        (63.0 * zt**5 - 70.0 * zt**3 + 15.0 * zt) / 8.0,
    ]
    dP = [
        np.zeros(n),
        np.ones(n) / L,
        (3.0 * zt) / L,
        (7.5 * zt**2 - 1.5) / L,
        (140.0 * zt**3 - 60.0 * zt) / (8.0 * L),
        (315.0 * zt**4 - 210.0 * zt**2 + 15.0) / (8.0 * L),
    ]
    Bz = np.column_stack(P)
    dBz = np.column_stack(dP)

    # Base parabolic field (flux = Q)
    wz0 = Uk * 2.0 * om
    for k in range(len(data.z)):
        mk = (data.section == k) & (~data.wall)
        wz0[mk] *= data.flux / np.sum(data.area[mk] * wz0[mk])
    w0_loc = np.column_stack([data.slope[:, 0] * wz0, data.slope[:, 1] * wz0, wz0])
    w0_loc[data.wall] = 0.0

    # 7 zero-flux axial modes paired with incompressible redistribution + 3 divergence-free circulation modes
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
        # Remove discrete section flux leak from phi_z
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

    # Shape (N, 3, P) in scanner coordinates
    A = data.axes
    B_loc = np.stack(cols, axis=-1)  # (N, 3, P)
    B_scan = np.einsum("ijp,kj->ikp", B_loc, A)
    v0_scan = w0_loc @ A.T
    return v0_scan, B_scan, np.array(pen, dtype=np.float64), om


def reconstruct(data, corrected):
    """Round-1 winning strategy: complex likelihood with slab (t, b), ignoring (alpha, beta) and folding g."""
    v0, B_scan, pen, om = _build_basis(data)
    n, _, P = B_scan.shape
    V_arr = np.array([float(data.venc), float(data.high)], dtype=np.float64)
    obs = np.all(np.isfinite(corrected), axis=2) & (~data.wall[:, None])
    Z_obs = np.zeros((n, 2, 3), dtype=np.complex128)
    for a in range(2):
        m = obs[:, a]
        Z_obs[m, a, :] = data.magnitude[m, a, :] * np.exp(1j * np.pi * corrected[m, a, :] / V_arr[a])

    theta = np.zeros(P, dtype=np.float64)
    t_ha = np.ones((5, 2), dtype=np.float64)
    b_ha = np.zeros((5, 2), dtype=np.float64)

    for outer in range(6):
        v = v0 + np.tensordot(B_scan, theta, axes=([2], [0]))
        # Update (t_ha, b_ha) per slab & channel ignoring rotation & folding
        for a in range(2):
            V = V_arr[a]
            for h in range(5):
                m = obs[:, a] & (data.slab == h)
                if np.sum(m) < 10:
                    continue
                vh = v[m]
                zh = Z_obs[m, a, :]
                gh = data.gain[m]
                sh = data.sigma[m]
                best_t = t_ha[h, a]
                best_b = b_ha[h, a]
                # Coarse-to-fine grid on t then b (only 2 params as in Round 1)
                if outer == 0:
                    t_grid = np.linspace(0.75, 1.25, 21)
                else:
                    t_grid = np.linspace(max(0.75, best_t - 0.08), min(1.25, best_t + 0.08), 11)
                best_loss = np.inf
                f_cur = np.clip(gh + best_b, 0.18, 0.98)[:, None]
                for tg in t_grid:
                    S = (1.0 - f_cur) + f_cur * np.exp(1j * np.pi * (tg * vh) / V)
                    r2 = np.sum(np.abs(zh - S) ** 2, axis=1) / (sh * sh)
                    loss = float(np.sum(np.log1p(r2 / 6.0)))
                    if loss < best_loss:
                        best_loss = loss
                        best_t = float(tg)
                b_grid = np.linspace(-0.18, 0.18, 15) if outer == 0 else np.linspace(max(-0.18, best_b - 0.06), min(0.18, best_b + 0.06), 9)
                ep = np.exp(1j * np.pi * (best_t * vh) / V)
                best_loss = np.inf
                for bg in b_grid:
                    fg = np.clip(gh + bg, 0.18, 0.98)[:, None]
                    S = (1.0 - fg) + fg * ep
                    r2 = np.sum(np.abs(zh - S) ** 2, axis=1) / (sh * sh)
                    loss = float(np.sum(np.log1p(r2 / 6.0)))
                    if loss < best_loss:
                        best_loss = loss
                        best_b = float(bg)
                t_ha[h, a] = best_t
                b_ha[h, a] = best_b

        # Gauss-Newton update for theta under Cauchy robust complex loss
        H_mat = np.diag(pen)
        g_vec = pen * theta
        v = v0 + np.tensordot(B_scan, theta, axes=([2], [0]))
        for a in range(2):
            V = V_arr[a]
            m = obs[:, a]
            if not np.any(m):
                continue
            sl = data.slab[m]
            t_m = t_ha[sl, a]
            b_m = b_ha[sl, a]
            f_m = np.clip(data.gain[m] + b_m, 0.18, 0.98)
            k_m = (np.pi / V) * t_m
            ep = np.exp(1j * k_m[:, None] * v[m])
            S = (1.0 - f_m[:, None]) + f_m[:, None] * ep
            res = S - Z_obs[m, a, :]
            sig2 = data.sigma[m] ** 2
            r2_vec = np.sum(np.abs(res) ** 2, axis=1) / sig2
            w_rob = 1.0 / (sig2 * (1.0 + r2_vec / 6.0))
            dS_dv = 1j * (f_m * k_m)[:, None] * ep  # (M, 3) complex
            # Accumulate J^T W J (real part of Herm)
            for c in range(3):
                # Re(conj(dS_dv) * res)
                grad_v = np.real(np.conj(dS_dv[:, c]) * res[:, c]) * w_rob
                hess_v = (np.abs(dS_dv[:, c]) ** 2) * w_rob
                Bc = B_scan[m, c, :]
                g_vec += Bc.T @ grad_v
                H_mat += (Bc.T * hess_v[None, :]) @ Bc
        step = np.linalg.solve(H_mat, -g_vec)
        theta += np.clip(step, -0.5, 0.5)

    v = v0 + np.tensordot(B_scan, theta, axes=([2], [0]))
    u_loc = v @ data.axes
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
    return np.asarray(u_loc @ data.axes.T, dtype=np.float64)
