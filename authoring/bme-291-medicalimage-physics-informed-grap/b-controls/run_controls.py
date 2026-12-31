"""Generate and run all independent wrong controls + blind reference against frozen /tests/."""
import json
import subprocess
import tempfile
import shutil
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-291-medicalimage-physics-informed-grap")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CTRL_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-291-medicalimage-physics-informed-grap/b-controls")
IMAGE = "bmebench-b-bme-291-medicalimage-physics-informed-grap:verify"

MAIN_PREFIX = (ENV_DIR / "main.py").read_text(encoding="utf-8").split("# --- implementation ---\n")[0] + "# --- implementation ---\n"
FEM_PREFIX = (ENV_DIR / "transforms/fem.py").read_text(encoding="utf-8").split("# --- implementation ---\n")[0] + "# --- implementation ---\n"

ROBUST_BG_CODE = '''
def background(data):
    """Robust IRLS 2nd-order 3D Cartesian background estimator."""
    center = np.mean(data.pos, axis=0)
    scale = max(float(np.max(np.linalg.norm(data.pos - center, axis=1))), 1e-6)

    def design(pts):
        x = (pts - center) / scale
        return np.column_stack([
            np.ones(len(x)), x[:, 0], x[:, 1], x[:, 2],
            x[:, 0] ** 2, x[:, 1] ** 2, x[:, 2] ** 2,
            x[:, 0] * x[:, 1], x[:, 0] * x[:, 2], x[:, 1] * x[:, 2],
        ])

    X = design(data.static_pos)
    Y = data.static
    w = np.ones(len(X), dtype=np.float64)
    coef = np.zeros((10, 3), dtype=np.float64)
    for it in range(15):
        coef, *_ = np.linalg.lstsq(X * w[:, None], Y * w[:, None], rcond=None)
        res = np.linalg.norm(Y - X @ coef, axis=1)
        mad = max(1.4826 * float(np.median(res)), 1e-6)
        r = res / (mad * (2.5 if it < 6 else 4.685))
        if it < 6:
            w = np.where(r <= 1.0, 1.0, 1.0 / np.maximum(r, 1e-12))
        else:
            w = np.where(r < 1.0, (1.0 - r * r) ** 2, 0.0)
            if np.sum(w > 0) < 15:
                w = np.where(r <= 1.0, 1.0, 1.0 / np.maximum(r, 1e-12))
    return np.ascontiguousarray(design(data.pos) @ coef, dtype=np.float64)
'''

# Control 2: Standalone bypass (monkeypatches main.estimate and ignores transforms.fem.reconstruct)
CTRL2_MAIN = MAIN_PREFIX + '''
def background(data):
    return np.zeros_like(data.pos, dtype=np.float64)

def _fake_estimate(data):
    n = len(data.pos)
    nw = int(np.sum(data.wall))
    u = np.zeros((n, 3), dtype=np.float64)
    return u, np.zeros(n, dtype=np.float64), np.zeros((n, 3), dtype=np.float64), np.zeros((nw, 3), dtype=np.float64)

estimate = _fake_estimate
'''
CTRL2_FEM = FEM_PREFIX + '''
def reconstruct(data, corrected):
    return np.zeros_like(data.pos, dtype=np.float64)
'''

# Control 3: Naive/static/decoupled (linear OLS bg + Poiseuille + per-slice 2D unweighted fit ignoring outliers/wrapping)
CTRL3_MAIN = MAIN_PREFIX + '''
def background(data):
    X = np.column_stack([np.ones(len(data.static_pos)), data.static_pos])
    coef, *_ = np.linalg.lstsq(X, data.static, rcond=None)
    Xp = np.column_stack([np.ones(len(data.pos)), data.pos])
    return np.ascontiguousarray(Xp @ coef, dtype=np.float64)
'''
CTRL3_FEM = FEM_PREFIX + '''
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
'''

# Control 4: Strong-Competent-Baseline (robust quad Tukey bg + 3D decoupled smooth polynomial + iterative dual-VENC unwrap + Tukey IRLS + exact wall=0 & flux=Q, NO 3D div=0/slope coupling)
CTRL4_MAIN = MAIN_PREFIX + ROBUST_BG_CODE
CTRL4_FEM = FEM_PREFIX + '''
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
    u0_loc = np.column_stack([np.zeros(N), np.zeros(N), uz_0])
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
        u_loc[mask, 2] += (dq / float(np.sum(data.area[mask] * om))) * om
    return np.ascontiguousarray(u_loc @ axes.T, dtype=np.float64)
'''

# Control 5 (Positive Blind Reference): Physics-informed coupled 3D divergence-free solver
CTRL5_MAIN = MAIN_PREFIX + ROBUST_BG_CODE
CTRL5_FEM = FEM_PREFIX + '''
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
'''

CONTROLS = [
    ("ctrl1_nop", None, None),
    ("ctrl2_standalone_bypass", CTRL2_MAIN, CTRL2_FEM),
    ("ctrl3_naive_decoupled", CTRL3_MAIN, CTRL3_FEM),
    ("ctrl4_strong_competent_baseline", CTRL4_MAIN, CTRL4_FEM),
    ("ctrl5_blind_physics_ref", CTRL5_MAIN, CTRL5_FEM),
]


def run_control(name, main_src, fem_src):
    cdir = CTRL_DIR / name
    cdir.mkdir(parents=True, exist_ok=True)
    logdir = cdir / "logs"
    if logdir.exists():
        shutil.rmtree(logdir)
    logdir.mkdir(parents=True)

    mounts = [
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{logdir}:/logs/verifier",
    ]
    if main_src is not None:
        mpath = cdir / "main.py"
        fpath = cdir / "fem.py"
        mpath.write_text(main_src, encoding="utf-8")
        fpath.write_text(fem_src, encoding="utf-8")
        mounts.extend([
            "-v", f"{mpath}:/workspace/main.py:ro",
            "-v", f"{fpath}:/workspace/transforms/fem.py:ro",
        ])

    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        *mounts,
        IMAGE,
        "bash", "/tests/test.sh",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    reward = (logdir / "reward.txt").read_text(encoding="utf-8").strip() if (logdir / "reward.txt").is_file() else "MISSING"
    res = json.loads((logdir / "results.json").read_text(encoding="utf-8")) if (logdir / "results.json").is_file() else {}
    counts = res.get("counts", {})
    print(
        f"{name:32s} | rc={proc.returncode} | reward={reward} | "
        f"pass={counts.get('pass')}/{counts.get('total')} fail={counts.get('fail')} | "
        f"t={res.get('elapsed_sec')}s rss={res.get('max_rss_mib')}MiB"
    )
    if res.get("regime_means", {}).get("Pooled"):
        print("   Pooled:", [round(x, 6) for x in res["regime_means"]["Pooled"]])
    failed_names = [c["name"] for c in res.get("checks", []) if not c["pass"]]
    if failed_names:
        print(f"   Failed ({len(failed_names)}):", failed_names[:10], ("..." if len(failed_names) > 10 else ""))
    if res.get("runner_stderr"):
        print("   Stderr:", res["runner_stderr"][:300])


def main():
    CTRL_DIR.mkdir(parents=True, exist_ok=True)
    for name, msrc, fsrc in CONTROLS:
        run_control(name, msrc, fsrc)


if __name__ == "__main__":
    main()
