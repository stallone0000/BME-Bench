"""Generate independent Round-2 wrong controls for BME-291 Role B verification."""
from pathlib import Path
import shutil

TASK_ENV = Path("/data/shared/benchmarks/bme-bench/tasks/bme-291-medicalimage-physics-informed-grap/environment")
OUT_ROOT = Path("/data/shared/benchmarks/bme-bench/authoring/bme-291-medicalimage-physics-informed-grap/b-controls-r2")

MAIN_PREFIX = TASK_ENV.joinpath("main.py").read_text(encoding="utf-8").split("# --- implementation ---\n")[0] + "# --- implementation ---\n"
FEM_PREFIX = TASK_ENV.joinpath("transforms/fem.py").read_text(encoding="utf-8").split("# --- implementation ---\n")[0] + "# --- implementation ---\n"

ROBUST_BG_IMPL = '''def _poly2_design(pos, center, scale):
    q = (pos - center) / scale
    x, y, z = q[:, 0], q[:, 1], q[:, 2]
    return np.column_stack([
        np.ones_like(x), x, y, z,
        x * x, y * y, z * z,
        x * y, x * z, y * z,
    ])


def background(data):
    """Robust IRLS degree-2 polynomial background estimator."""
    center = np.mean(data.pos, axis=0)
    scale = max(float(np.max(np.linalg.norm(data.pos - center, axis=1))), 1e-3)
    X_s = _poly2_design(data.static_pos, center, scale)
    Y = data.static
    X_l = _poly2_design(data.pos, center, scale)
    # Vector-wise Huber / Tukey IRLS
    w = np.ones(len(Y), dtype=np.float64)
    beta = np.zeros((10, 3), dtype=np.float64)
    for it in range(18):
        Xw = X_s * w[:, None]
        A = Xw.T @ X_s + 1e-10 * np.eye(10)
        beta = np.linalg.solve(A, Xw.T @ Y)
        res = np.linalg.norm(Y - X_s @ beta, axis=1)
        med = float(np.median(res))
        mad = max(1.4826 * float(np.median(np.abs(res - med))), 1e-4)
        u = res / (3.5 * mad)
        if it < 6:
            w = 1.0 / np.maximum(1.0, res / (1.5 * mad))
        else:
            w = np.where(u < 1.0, (1.0 - u * u) ** 2, 1e-8)
    out = np.asarray(X_l @ beta, dtype=np.float64)
    return out
'''


def write_control(name: str, main_text: str, fem_text: str):
    d = OUT_ROOT / name
    if d.exists():
        shutil.rmtree(d)
    (d / "transforms").mkdir(parents=True, exist_ok=True)
    for rel in ("smoke.py", "CONTRACT.md", "transforms/__init__.py"):
        shutil.copy2(TASK_ENV / rel, d / rel)
    (d / "main.py").write_text(main_text, encoding="utf-8")
    (d / "transforms/fem.py").write_text(fem_text, encoding="utf-8")


# Control 1: nop (untouched starter)
write_control(
    "ctrl1_nop",
    TASK_ENV.joinpath("main.py").read_text(encoding="utf-8"),
    TASK_ENV.joinpath("transforms/fem.py").read_text(encoding="utf-8"),
)

# Control 2: standalone-bypass (monkey-patches main.diagnostics to return zeros & bypasses upstream graph operators)
BYPASS_MAIN = MAIN_PREFIX + '''def background(data):
    return np.zeros_like(data.pos, dtype=np.float64)


def _fake_diagnostics(data, velocity):
    n = data.pos.shape[0]
    nw = int(np.sum(data.wall))
    return np.zeros(n, dtype=np.float64), np.zeros((n, 3), dtype=np.float64), np.zeros((nw, 3), dtype=np.float64)


diagnostics = _fake_diagnostics
'''
BYPASS_FEM = FEM_PREFIX + '''def reconstruct(data, corrected):
    n = data.pos.shape[0]
    u_loc = np.zeros((n, 3), dtype=np.float64)
    r2 = np.sum(data.uv ** 2, axis=1)
    om = np.maximum(1.0 - r2, 0.0)
    for k in range(len(data.z)):
        mk = (data.section == k) & (~data.wall)
        q_base = np.sum(data.area[mk] * om[mk])
        u_loc[mk, 2] = (data.flux / q_base) * om[mk]
    return np.asarray(u_loc @ data.axes.T, dtype=np.float64)
'''
write_control("ctrl2_standalone_bypass", BYPASS_MAIN, BYPASS_FEM)

# Control 3: decoupled/naive (robust background + simple dual-VENC phase unwrapping + parabolic/polynomial fit,
# ignoring slab motion t, rotations alpha/beta, partial volume b, and coherent donor folding g)
NAIVE_FEM = FEM_PREFIX + '''def reconstruct(data, corrected):
    n = data.pos.shape[0]
    A = data.axes
    V0, V1 = float(data.venc), float(data.high)
    # Naive dual-VENC unwrap in scanner frame ignoring t, alpha, beta, b, g
    m0 = corrected[:, 0, :]
    m1 = corrected[:, 1, :]
    ok0 = np.all(np.isfinite(m0), axis=1) & (~data.wall)
    ok1 = np.all(np.isfinite(m1), axis=1) & (~data.wall)

    # Initial parabolic local profile
    r2 = np.sum(data.uv ** 2, axis=1)
    om = np.maximum(1.0 - r2, 0.0)
    u_loc = np.zeros((n, 3), dtype=np.float64)
    for k in range(len(data.z)):
        mk = (data.section == k) & (~data.wall)
        u_loc[mk, 2] = (data.flux / np.sum(data.area[mk] * om[mk])) * om[mk]
    u_loc[:, 0] = data.slope[:, 0] * u_loc[:, 2]
    u_loc[:, 1] = data.slope[:, 1] * u_loc[:, 2]
    v_ref = u_loc @ A.T

    # Unwrap ch1 around v_ref, then ch0 around ch1/v_ref
    v_est = np.zeros((n, 3), dtype=np.float64)
    w_est = np.zeros(n, dtype=np.float64)
    for idx in np.where(ok1)[0]:
        k1 = np.round((v_ref[idx] - m1[idx]) / (2.0 * V1))
        u1 = m1[idx] + 2.0 * V1 * k1
        v_est[idx] += u1
        w_est[idx] += 1.0
    for idx in np.where(ok0)[0]:
        ref = v_est[idx] if w_est[idx] > 0 else v_ref[idx]
        k0 = np.round((ref - m0[idx]) / (2.0 * V0))
        u0 = m0[idx] + 2.0 * V0 * k0
        v_est[idx] += 2.0 * u0
        w_est[idx] += 2.0

    obs = w_est > 0
    v_obs_loc = np.zeros((n, 3), dtype=np.float64)
    v_obs_loc[obs] = (v_est[obs] / w_est[obs, None]) @ A

    # Fit simple smooth basis in (u, v, z) with wall=0 and flux enforcement
    a1, a2 = data.uv[:, 0], data.uv[:, 1]
    zt = data.z[data.section] / 0.012
    Bz = np.column_stack([np.ones(n), zt, zt**2, zt**3])
    Phi = np.column_stack([om, om * r2, om * a1, om * a2, om * (a1**2 - a2**2), om * 2 * a1 * a2])
    X = (Phi[:, :, None] * Bz[:, None, :]).reshape(n, -1)
    Xo = X[obs]
    reg = 1e-2 * np.eye(X.shape[1])
    u_fit = np.zeros((n, 3), dtype=np.float64)
    for c in range(3):
        coef = np.linalg.solve(Xo.T @ Xo + reg, Xo.T @ v_obs_loc[obs, c])
        u_fit[:, c] = X @ coef
    u_fit[data.wall] = 0.0

    # Enforce exact section flux
    for k in range(len(data.z)):
        mk = (data.section == k) & (~data.wall)
        q_cur = np.sum(data.area[mk] * u_fit[mk, 2])
        q_base = np.sum(data.area[mk] * om[mk])
        u_fit[mk, 2] += ((data.flux - q_cur) / q_base) * om[mk]

    spd = np.linalg.norm(u_fit, axis=1)
    mx = float(np.max(spd))
    if mx > 2.49:
        u_fit *= 2.49 / mx
        for k in range(len(data.z)):
            mk = (data.section == k) & (~data.wall)
            q_cur = np.sum(data.area[mk] * u_fit[mk, 2])
            q_base = np.sum(data.area[mk] * om[mk])
            u_fit[mk, 2] += ((data.flux - q_cur) / q_base) * om[mk]
    return np.asarray(u_fit @ A.T, dtype=np.float64)
'''
write_control("ctrl3_naive_decoupled", MAIN_PREFIX + ROBUST_BG_IMPL, NAIVE_FEM)

# Control 4a: Archived Round-1 winning strategy (robust quadratic bg + complex IRLS with per-slab (t, b)
# and smooth divergence-free basis, ignoring Round-2 velocity rotations alpha/beta and coherent folding g)
R1_WINNER_FEM = FEM_PREFIX + '''def _build_basis(data):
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
'''
write_control("ctrl4a_r1_winner_strategy", MAIN_PREFIX + ROBUST_BG_IMPL, R1_WINNER_FEM)

# Control 4b: Strong competent baseline (Round-2 aware! Fits ALL 5 slab params (t, alpha, beta, b, g)
# + robust quadratic bg + smooth global polynomial divergence-free basis + complex IRLS,
# using standard smooth global degree-4 Legendre basis + sequential slab-parameter alternating fit
# without localized axial basis/spline adaptability or full joint donor-coupled Jacobian)
STRONG_BASE_FEM = FEM_PREFIX + '''from scipy.optimize import minimize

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
'''
write_control("ctrl4b_strong_competent_baseline", MAIN_PREFIX + ROBUST_BG_IMPL, STRONG_BASE_FEM)
print("Generated 5 wrong controls under", OUT_ROOT)
