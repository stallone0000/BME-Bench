"""Build and execute 4 independent wrong controls against the frozen hidden verifier.

Controls:
1. nop: untouched starter workspace
2. standalone-bypass: valid-range outputs computed without invoking fit callable
3. decoupled-naive: rigid-only translation warp, static shift=0, naive global transport fit
4. strong-competent-baseline: full 10-param Huber IRLS warp + quadratic scatter + harmonic
   vessel shift tracking + 18-param nonlinear branch-resolved transport fit (classical 2-step
   without outer joint coupling / abrupt-jump & device-mask refinement)
"""
import json
import os
import shutil
import subprocess
import sys

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-205-medicalimage-temporal-diffusion-br"
ENV_DIR = os.path.join(TASK_DIR, "environment")
TESTS_DIR = os.path.join(TASK_DIR, "tests")
CTRL_ROOT = "/data/shared/benchmarks/bme-bench/authoring/bme-205-medicalimage-temporal-diffusion-br/b-controls"
IMAGE = "bmebench-b-bme-205-medicalimage-temporal-diffusion-br:verify"


def read_protected(fname):
    raw = open(os.path.join(ENV_DIR, fname), "r", encoding="utf-8").read()
    marker = "# === extension ==="
    idx = raw.index(marker) + len(marker)
    return raw[:idx] + "\n"


FLOW_HDR = read_protected("bolus_simulation.py")
INF_HDR = read_protected("inference.py")

# --- Control 2: standalone-bypass (never calls supplied fit callable) ---
C2_FLOW = FLOW_HDR + """
def fit(*args, **kwargs):
    raise RuntimeError("Should not be called by bypass")
"""

C2_INF = INF_HDR + """
def estimate(case, fit):
    T = case["cine"].shape[0]
    G = int(case["group"].max()) + 1
    q = np.concatenate([np.ones(G), [0.05, 0.11, 10.0]]).astype(np.float64)
    warp = np.zeros((T, 2, 5), dtype=np.float64)
    shift = np.zeros((T, 2), dtype=np.float64)
    return q, warp, shift
"""

# --- Control 3: decoupled-naive (translation-only warp, zero shift, uniform q[:G]=1) ---
C3_FLOW = FLOW_HDR + """
from scipy.optimize import minimize

def fit(case, obs_proj):
    G = int(case["group"].max()) + 1
    R = None
    h, w = case["ref"].shape
    from scipy.sparse import csr_matrix
    R = csr_matrix((case["value"], (case["pixel"], case["node"])), shape=(h * w, len(case["tree"])))
    y_flat = obs_proj.reshape(case["cine"].shape[0], -1)
    q_init = np.ones(G + 3, dtype=np.float64)
    q_init[-3:] = [0.05, 0.11, 10.0]

    def loss(p3):
        q = q_init.copy()
        q[-3:] = p3
        _, curves = propagate(case, q)
        pred = q[-1] * (R @ curves.T).T
        diff = y_flat - pred
        return float(np.mean(diff * diff))

    res = minimize(loss, [0.05, 0.11, 10.0], method="Nelder-Mead",
                   options={"maxiter": 40, "xatol": 1e-2, "fatol": 1e-1})
    q = np.ones(G + 3, dtype=np.float64)
    q[-3] = float(np.clip(res.x[0], -0.03, 0.23))
    q[-2] = float(np.clip(res.x[1], 0.055, 0.21))
    q[-1] = float(np.clip(res.x[2], 5.0, 16.0))
    return q
"""

C3_INF = INF_HDR + """
from scipy.ndimage import shift as nd_shift

def estimate(case, fit):
    ref = case["ref"]
    cine = case["cine"]
    T, H, W = cine.shape
    warp = np.zeros((T, 2, 5), dtype=np.float64)
    # Rigid translation-only via integer grid search
    bg_est = np.zeros_like(cine)
    for t in range(T):
        best_e = np.inf
        best_d = (0.0, 0.0)
        for dy in (-3, -2, -1, 0, 1, 2, 3):
            for dx in (-3, -2, -1, 0, 1, 2, 3):
                w_ref = nd_shift(ref, (-dy, -dx), order=1, mode="nearest")
                err = float(np.median(np.abs(cine[t] - w_ref)))
                if err < best_e:
                    best_e = err
                    best_d = (float(dy), float(dx))
        warp[t, 0, 0] = np.clip(best_d[0], -5.0, 5.0)
        warp[t, 1, 0] = np.clip(best_d[1], -5.0, 5.0)
        pos, basis = fields(case)
        coords = pos + (warp[t] @ basis.reshape(5, -1)).reshape(pos.shape)
        bg_est[t] = map_coordinates(ref, coords, order=1, mode="nearest")
    obs_proj = np.clip(bg_est - cine, 0.0, 255.0)
    q = fit(case, obs_proj)
    shift = np.zeros((T, 2), dtype=np.float64)
    return q.astype(np.float64), warp.astype(np.float64), shift.astype(np.float64)
"""

# --- Control 4: strong-competent-baseline ---
# Full 10-param Huber IRLS warp + quadratic scatter + harmonic vessel shift + 18-param nonlinear TRF transport fit
# (Strong 2-step classical pipeline: lacks outer joint coupling between warp/scatter/device-mask/abrupt-jumps/transport)
C4_FLOW = FLOW_HDR + """
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix

def _fast_propagate(tree, parent, group, cal, times, q):
    N = len(tree)
    alpha, speed, spread = float(cal[0]), float(cal[1]), float(cal[2])
    start, beta, gain = float(q[-3]), float(q[-2]), float(q[-1])
    t0 = np.zeros(N, dtype=np.float64)
    for j in range(1, N):
        p = int(parent[j - 1])
        g = int(group[j - 1])
        dx = tree[j, 0] - tree[p, 0]
        dy = tree[j, 1] - tree[p, 1]
        dz = tree[j, 2] - tree[p, 2]
        seg_len = (dx * dx + dy * dy + dz * dz) ** 0.5
        vel = speed * tree[j, 3] * q[g]
        t0[j] = t0[p] + seg_len / max(vel, 1e-6)
    max_t0 = float(t0.max())
    beta_n = beta * (1.0 + spread * (t0 / max_t0 if max_t0 > 0 else 0.0))
    # Peak normalization over continuous time
    pk_t = np.maximum(alpha * beta_n, 1e-6)
    peaks = (pk_t ** alpha) * np.exp(-pk_t / beta_n)
    norm = max(1e-6, float(peaks.max()))
    dt = times[:, None] - start - t0[None, :]
    active = dt >= 0.0
    dt_eff = np.maximum(dt, 1e-6)
    U = np.where(active, (dt_eff ** alpha) * np.exp(-dt_eff / beta_n[None, :]), 0.0) / norm
    return t0 + start, U

def fit(case, vessel_obs_unshifted):
    \"\"\"Fit full 18-parameter branch-resolved nonlinear transport model.\"\"\"
    T, H, W = case["cine"].shape
    G = int(case["group"].max()) + 1
    tree = case["tree"]
    parent = case["parent"]
    group = case["group"]
    cal = case["cal"]
    times = case["time"]
    R = csr_matrix((case["value"], (case["pixel"], case["node"])), shape=(H * W, len(tree)))

    # Restrict residual evaluation to active vessel support pixels for speed
    support = np.asarray(R.sum(axis=1)).ravel() > 1e-4
    if not np.any(support):
        q = np.ones(G + 3, dtype=np.float64)
        q[-3:] = [0.05, 0.11, 10.0]
        return q
    R_sub = R[support]
    y_sub = vessel_obs_unshifted.reshape(T, H * W)[:, support]  # (T, K)

    # Stage 1: fit global (start, beta, gain) with q[:G] = 1
    lb3 = np.array([-0.03, 0.055, 5.0])
    ub3 = np.array([0.23, 0.21, 16.0])
    x0_3 = np.array([0.04, 0.11, 11.0])

    def res_global(p3):
        q = np.ones(G + 3, dtype=np.float64)
        q[-3:] = p3
        _, U = _fast_propagate(tree, parent, group, cal, times, q)
        pred = q[-1] * (R_sub @ U.T).T
        return (pred - y_sub).ravel()

    r1 = least_squares(res_global, x0_3, bounds=(lb3, ub3), loss="soft_l1", f_scale=4.0, max_nfev=35)

    # Stage 2: fit all G+3 parameters jointly
    lb = np.concatenate([np.full(G, 0.4), lb3])
    ub = np.concatenate([np.full(G, 2.0), ub3])
    x0 = np.concatenate([np.ones(G), np.clip(r1.x, lb3 + 1e-5, ub3 - 1e-5)])

    def res_full(q):
        _, U = _fast_propagate(tree, parent, group, cal, times, q)
        pred = q[-1] * (R_sub @ U.T).T
        return (pred - y_sub).ravel()

    r2 = least_squares(res_full, x0, bounds=(lb, ub), loss="soft_l1", f_scale=3.5, max_nfev=65)
    return np.clip(r2.x, lb, ub).astype(np.float64)
"""

C4_INF = INF_HDR + """
from scipy.ndimage import sobel

def _fit_warp_and_scatter(case):
    ref = case["ref"]
    cine = case["cine"]
    T, H, W = cine.shape
    pos, basis = fields(case)
    B5 = basis.reshape(5, -1)  # (5, HW)
    u = basis[1].ravel()
    v = basis[2].ravel()
    # 6-term quadratic scatter basis (1, u, v, u^2, uv, v^2)
    S_mat = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=1)  # (HW, 6)

    # Precompute spatial gradients of ref
    gy, gx = np.gradient(ref)

    warp = np.zeros((T, 2, 5), dtype=np.float64)
    scatter = np.zeros((T, H, W), dtype=np.float64)
    bg_est = np.zeros((T, H, W), dtype=np.float64)

    for t in range(T):
        # Coarse translation init on integer grid using robust median abs diff
        img = cine[t]
        img_zm = img - np.median(img)
        ref_zm = ref - np.median(ref)
        best_e = np.inf
        best_d = (0.0, 0.0)
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                coords0 = pos + np.array([[[dy]], [[dx]]], dtype=np.float64)
                wref = map_coordinates(ref_zm, coords0, order=1, mode="nearest")
                err = float(np.median(np.abs(img_zm - wref)))
                if err < best_e:
                    best_e = err
                    best_d = (float(dy), float(dx))
        a = np.zeros((2, 5), dtype=np.float64)
        a[0, 0] = best_d[0]
        a[1, 0] = best_d[1]
        sc = np.zeros(6, dtype=np.float64)

        # Huber IRLS Gauss-Newton jointly solving 10 warp + 6 scatter params per frame
        for it in range(10):
            coords = pos + (a @ B5).reshape(pos.shape)
            wref = map_coordinates(ref, coords, order=1, mode="nearest")
            wgy = map_coordinates(gy, coords, order=1, mode="nearest").ravel()
            wgx = map_coordinates(gx, coords, order=1, mode="nearest").ravel()
            r = (img - wref).ravel() - (S_mat @ sc)

            # Robust Huber weights (downweights dark vessel contrast & device shadows)
            mad = max(float(np.median(np.abs(r))) * 1.4826, 1.5)
            delta = 1.5 * mad
            abs_r = np.abs(r)
            w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-6))
            # Downweight strongly negative residuals (vessels/devices) slightly more
            w = np.where(r < -2.0 * mad, w * 0.25, w)

            # Design matrix: [wgy * B5.T, wgx * B5.T, S_mat]
            J = np.empty((H * W, 16), dtype=np.float64)
            J[:, 0:5] = wgy[:, None] * B5.T
            J[:, 5:10] = wgx[:, None] * B5.T
            J[:, 10:16] = S_mat
            JW = J * w[:, None]
            H_mat = JW.T @ J + 1e-4 * np.eye(16)
            g_vec = JW.T @ r
            step = np.linalg.solve(H_mat, g_vec)
            a[0] = np.clip(a[0] + 0.85 * step[0:5], -5.0, 5.0)
            a[1] = np.clip(a[1] + 0.85 * step[5:10], -5.0, 5.0)
            sc = sc + 0.85 * step[10:16]
            if np.max(np.abs(step[:10])) < 1e-3:
                break

        warp[t] = a
        coords = pos + (a @ B5).reshape(pos.shape)
        bg_est[t] = map_coordinates(ref, coords, order=1, mode="nearest")
        scatter[t] = (S_mat @ sc).reshape(H, W)

    # Smooth warp with respiratory harmonic regression (misses per-frame jitter slightly!)
    resp = case["phase"][:, 0]
    X_r1 = np.column_stack([np.ones(T), np.cos(resp), np.sin(resp)])
    X_r2 = np.column_stack([np.ones(T), np.cos(resp), np.sin(resp), np.cos(2 * resp), np.sin(2 * resp)])
    if T >= 8:
        for ax in range(2):
            c0, *_ = np.linalg.lstsq(X_r1, warp[:, ax, 0], rcond=None)
            warp[:, ax, 0] = np.clip(0.5 * warp[:, ax, 0] + 0.5 * (X_r1 @ c0), -5.0, 5.0)
            for k in range(1, 5):
                ck, *_ = np.linalg.lstsq(X_r2, warp[:, ax, k], rcond=None)
                warp[:, ax, k] = np.clip(0.3 * warp[:, ax, k] + 0.7 * (X_r2 @ ck), -5.0, 5.0)
        for t in range(T):
            coords = pos + (warp[t] @ B5).reshape(pos.shape)
            bg_est[t] = map_coordinates(ref, coords, order=1, mode="nearest")

    return warp, bg_est, scatter


def _estimate_vessel_shift(case, residual_dark):
    T, H, W = residual_dark.shape
    R = response(case)
    # Static vessel projection template (all nodes = 1)
    tmpl = np.asarray(R.sum(axis=1)).reshape(H, W)
    if tmpl.max() <= 1e-8 or T < 8:
        return np.zeros((T, 2), dtype=np.float64)
    pos, _ = fields(case)

    raw_shift = np.zeros((T, 2), dtype=np.float64)
    weights = np.zeros(T, dtype=np.float64)

    for t in range(T):
        obs = np.clip(residual_dark[t], 0.0, 120.0)
        best_s = -1e18
        best_d = (0.0, 0.0)
        # Coarse 1-pixel search in [-5, 5]
        for dy in range(-5, 6):
            for dx in range(-5, 6):
                sh = map_coordinates(tmpl, pos - np.array([[[dy]], [[dx]]], dtype=np.float64),
                                     order=1, mode="grid-constant", cval=0.0)
                score = float(np.sum(obs * sh))
                if score > best_s:
                    best_s = score
                    best_d = (float(dy), float(dx))
        # Fine 0.25-pixel local search
        cy, cx = best_d
        for dy in np.linspace(cy - 0.75, cy + 0.75, 7):
            for dx in np.linspace(cx - 0.75, cx + 0.75, 7):
                sh = map_coordinates(tmpl, pos - np.array([[[dy]], [[dx]]], dtype=np.float64),
                                     order=1, mode="grid-constant", cval=0.0)
                score = float(np.sum(obs * sh))
                if score > best_s:
                    best_s = score
                    best_d = (float(dy), float(dx))
        raw_shift[t] = best_d
        weights[t] = max(best_s, 1e-3)

    # Regularize vessel shift with smooth respiratory + cardiac harmonics
    # (Standard competent 2-step approach — smooths over abrupt phase-independent jumps!)
    resp = case["phase"][:, 0]
    card = case["phase"][:, 1]
    X = np.column_stack([np.ones(T), np.cos(resp), np.sin(resp), np.cos(card), np.sin(card)])
    W_diag = np.sqrt(weights / max(weights.max(), 1e-6))
    shift = np.zeros((T, 2), dtype=np.float64)
    for ax in range(2):
        c, *_ = np.linalg.lstsq(X * W_diag[:, None], raw_shift[:, ax] * W_diag, rcond=None)
        shift[:, ax] = np.clip(X @ c, -6.0, 6.0)
    return shift


def estimate(case, fit):
    T, H, W = case["cine"].shape
    if float(np.std(case["ref"])) < 1e-6:
        # Constant-image smoke case
        warp = np.zeros((T, 2, 5), dtype=np.float64)
        shift = np.zeros((T, 2), dtype=np.float64)
        obs = np.zeros((T, H, W), dtype=np.float64)
        q = fit(case, obs)
        return q, warp, shift

    warp, bg_est, scatter = _fit_warp_and_scatter(case)
    residual_dark = bg_est + scatter - case["cine"]
    shift = _estimate_vessel_shift(case, residual_dark)

    # Unshift residual_dark back to reference vessel frame for transport fitting
    pos, _ = fields(case)
    obs_unshifted = np.zeros_like(residual_dark)
    for t in range(T):
        obs_unshifted[t] = map_coordinates(
            residual_dark[t], pos + shift[t][:, None, None],
            order=1, mode="grid-constant", cval=0.0
        )
    q = fit(case, obs_unshifted)
    return q.astype(np.float64), warp.astype(np.float64), shift.astype(np.float64)
"""


def setup_control(name, flow_src=None, inf_src=None):
    cdir = os.path.join(CTRL_ROOT, name)
    wdir = os.path.join(cdir, "workspace")
    ldir = os.path.join(cdir, "logs")
    shutil.rmtree(cdir, ignore_errors=True)
    shutil.copytree(ENV_DIR, wdir)
    os.makedirs(ldir, exist_ok=True)
    if flow_src is not None:
        with open(os.path.join(wdir, "bolus_simulation.py"), "w", encoding="utf-8") as f:
            f.write(flow_src)
    if inf_src is not None:
        with open(os.path.join(wdir, "inference.py"), "w", encoding="utf-8") as f:
            f.write(inf_src)
    return wdir, ldir


def run_control(name, wdir, ldir):
    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{wdir}:/workspace",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{ldir}:/logs/verifier",
        IMAGE,
        "bash", "/tests/test.sh",
    ]
    print(f"\n=== Running control: {name} ===", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    print(proc.stdout.strip())
    if proc.stderr.strip():
        print("STDERR:", proc.stderr.strip())
    reward = float(open(os.path.join(ldir, "reward.txt")).read().strip())
    res = json.load(open(os.path.join(ldir, "results.json")))
    print(f"Control {name}: reward={reward:.1f}, counts={res['counts']}")
    return reward, res


def main():
    os.makedirs(CTRL_ROOT, exist_ok=True)
    specs = [
        ("c1_nop", None, None),
        ("c2_standalone_bypass", C2_FLOW, C2_INF),
        ("c3_decoupled_naive", C3_FLOW, C3_INF),
        ("c4_strong_competent_baseline", C4_FLOW, C4_INF),
    ]
    summary = {}
    for name, fsrc, isrc in specs:
        wdir, ldir = setup_control(name, fsrc, isrc)
        rew, res = run_control(name, wdir, ldir)
        summary[name] = {
            "reward": rew,
            "counts": res["counts"],
            "families": res["families"],
            "sla": res.get("summary", {}).get("sla", {}),
        }
    with open(os.path.join(CTRL_ROOT, "controls_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== ALL CONTROLS SUMMARY ===")
    for name, info in summary.items():
        print(f"  {name:30s}: reward={info['reward']:.1f} pass={info['counts']['pass']}/{info['counts']['total']}")


if __name__ == "__main__":
    main()
