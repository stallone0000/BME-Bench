"""Role B independent wrong-control suite (private under authoring/.../b-controls/)."""
import json
import os
import shutil
import subprocess
import time

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-281-medicalimage-spinflowsim-a-blood-f"
CTRL_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-281-medicalimage-spinflowsim-a-blood-f/b-controls"
IMG_TAG = "bmebench-b-bme-281-medicalimage-spinflowsim-a-blood-f:verify"

STARTER_SYN = open(os.path.join(TASK_DIR, "environment", "syn.py"), "rb").read()
MARKER = b"    # BEGIN EXTENSION\n"
PREFIX = STARTER_SYN[: STARTER_SYN.index(MARKER) + len(MARKER)].decode("utf-8")

# Control 2: Compilable standalone bypass that modifies prefix / bypasses upstream physics
CTRL2_SYN = (
    '"""Standalone bypass ignoring upstream simulator."""\n'
    "import numpy as np\n"
    "class pipenet:\n"
    "    @staticmethod\n"
    "    def encode(walk, gradients, dt):\n"
    "        return np.ones(gradients.shape[0], dtype=np.float64)\n"
    "    @staticmethod\n"
    "    def reconstruct(y, b, x, sigma, spectra, properties):\n"
    "        V, T, M = y.shape\n"
    "        N, K, _ = spectra.shape\n"
    "        w = np.full((V, T, N, K), 1.0 / (N * K), dtype=np.float64)\n"
    "        return np.full(V, 0.2), np.full(V, 1.0), w, np.ones((V, T, M))\n"
)

# Control 3: Decoupled / static baseline (exact encode, decoupled IVIM, static flow across phases, gain=1)
CTRL3_EXT = '''
    @staticmethod
    def encode(walk, gradients, dt):
        gamma = 267.522187e6
        g_flat = np.asarray(gradients, dtype=np.float64).reshape(gradients.shape[0], -1)
        w_flat = np.asarray(walk, dtype=np.float64).reshape(-1, walk.shape[2])
        phase = -gamma * float(dt) * (g_flat @ w_flat)
        return np.abs(np.exp(1j * phase).mean(axis=1))

    @staticmethod
    def reconstruct(y, b, x, sigma, spectra, properties):
        V, T, M = y.shape
        N, K, _ = spectra.shape
        idx_hi = b > 100.0
        idx_lo = (b > 0.0) & (b <= 100.0)
        y_med = np.nanmedian(y, axis=1)
        f_est = np.full(V, 0.20, dtype=np.float64)
        d_est = np.full(V, 1.00, dtype=np.float64)
        b_hi = b[idx_hi]
        for v in range(V):
            yv = y_med[v, idx_hi]
            ok = np.isfinite(yv) & (yv > 0.02)
            if ok.sum() >= 2:
                X = np.column_stack([np.ones(ok.sum()), -b_hi[ok] / 1000.0])
                coef, *_ = np.linalg.lstsq(X, np.log(yv[ok]), rcond=None)
                d_est[v] = np.clip(coef[1], 0.2, 3.0)
                f_est[v] = np.clip(1.0 - np.exp(coef[0]), 0.0, 0.5)
        # Static flow across all phases: pick single (n, k) minimizing median low-b residual
        S_obs = spectra[:, :, :60]
        E_lo = np.exp(-np.outer(d_est, b[idx_lo]) / 1000.0)
        y_lo = np.nan_to_num(y_med[:, idx_lo], nan=0.0)
        ok_lo = np.isfinite(y_med[:, idx_lo])
        w_est = np.zeros((V, T, N, K), dtype=np.float64)
        for v in range(V):
            pred_s = (1.0 - f_est[v]) * E_lo[v][None, None, :] + f_est[v] * S_obs
            err = np.where(ok_lo[v][None, None, :], (y_lo[v][None, None, :] - pred_s) ** 2, 0.0).sum(axis=2)
            n_best, k_best = divmod(int(np.argmin(err)), K)
            w_est[v, :, n_best, k_best] = 1.0
        gain = np.ones((V, T, M), dtype=np.float64)
        return f_est, d_est, w_est, gain
'''

# Control 4a: Strong Competent Baseline A (exact encode, robust Huber-IRLS joint (f,d),
# fixed-network 2-knot linear interpolation across phases, robust zero-mean affine-only gain)
CTRL4A_EXT = '''
    @staticmethod
    def encode(walk, gradients, dt):
        gamma = 267.522187e6
        g_flat = np.asarray(gradients, dtype=np.float64).reshape(gradients.shape[0], -1)
        w_flat = np.asarray(walk, dtype=np.float64).reshape(-1, walk.shape[2])
        phase = -gamma * float(dt) * (g_flat @ w_flat)
        return np.abs(np.exp(1j * phase).mean(axis=1))

    @staticmethod
    def reconstruct(y, b, x, sigma, spectra, properties):
        V, T, M = y.shape
        N, K, _ = spectra.shape
        idx_b0 = b == 0.0
        idx_lo = (b > 0.0) & (b <= 100.0)
        idx_hi = b > 100.0
        valid = np.isfinite(y)
        y_safe = np.where(valid, y, 0.0)
        S_obs = spectra[:, :, :60]
        sub = 5
        K_fine = (K - 1) * sub + 1
        k_grid = np.linspace(0.0, K - 1.0, K_fine)
        k0_g = np.minimum(np.floor(k_grid).astype(int), K - 2)
        al_g = k_grid - k0_g
        S_fine = (1.0 - al_g[None, :, None]) * S_obs[:, k0_g, :] + al_g[None, :, None] * S_obs[:, k0_g + 1, :]
        Sf_flat = S_fine.reshape(N * K_fine, 60)
        Sf_sq = Sf_flat * Sf_flat

        gain = np.ones((V, T, M), dtype=np.float64)
        with np.errstate(all="ignore"):
            y_med = np.nanmedian(y, axis=1)
        b_hi = b[idx_hi]
        f_est = np.full(V, 0.20, dtype=np.float64)
        d_est = np.full(V, 1.00, dtype=np.float64)
        for v in range(V):
            yv = y_med[v, idx_hi]
            ok = np.isfinite(yv) & (yv > 0.02)
            if ok.sum() >= 2:
                X = np.column_stack([np.ones(ok.sum()), -b_hi[ok] / 1000.0])
                coef, *_ = np.linalg.lstsq(X, np.log(yv[ok]), rcond=None)
                d_est[v] = np.clip(coef[1], 0.2, 3.0)
                f_est[v] = np.clip(1.0 - np.exp(coef[0]), 0.0, 0.5)

        best_net = np.zeros(V, dtype=int)
        best_k = np.full((V, T), (K - 1) / 2.0)

        for outer in range(3):
            b_lo = b[idx_lo]
            E_lo = np.exp(-np.outer(d_est, b_lo) / 1000.0)
            g_lo, y_lo, v_lo = gain[:, :, idx_lo], y_safe[:, :, idx_lo], valid[:, :, idx_lo]
            scale_lo = g_lo * f_est[:, None, None]
            target_lo = y_lo - g_lo * (1.0 - f_est[:, None, None]) * E_lo[:, None, :]
            B_raw = target_lo / np.maximum(scale_lo, 1e-3)
            w_lo = np.where(v_lo & (B_raw > -0.4) & (B_raw < 1.4), 1.0, 0.0)
            A_wt = (w_lo * scale_lo * scale_lo).reshape(V * T, 60)
            B_wt = (w_lo * scale_lo * target_lo).reshape(V * T, 60)
            loss_grid = (A_wt @ Sf_sq.T - 2.0 * (B_wt @ Sf_flat.T)).reshape(V, T, N, K_fine)
            best_kf_per_n = np.argmin(loss_grid, axis=3)
            min_loss_per_n = np.take_along_axis(loss_grid, best_kf_per_n[:, :, :, None], axis=3)[..., 0]
            best_net = np.argmin(min_loss_per_n.sum(axis=1), axis=1)
            best_kf = best_kf_per_n[np.arange(V)[:, None], np.arange(T)[None, :], best_net[:, None]]
            best_k = k_grid[best_kf]

            k0_c = np.minimum(np.floor(best_k).astype(int), K - 2)
            al_c = best_k - k0_c
            B_full = np.zeros((V, T, M), dtype=np.float64)
            B_full[:, :, idx_b0] = 1.0
            B_full[:, :, idx_lo] = (
                (1.0 - al_c[:, :, None]) * S_obs[best_net[:, None], k0_c]
                + al_c[:, :, None] * S_obs[best_net[:, None], k0_c + 1]
            )

            for _ in range(5):
                E_all = np.exp(-np.outer(d_est, b) / 1000.0)
                s_all = (1.0 - f_est[:, None, None]) * E_all[:, None, :] + f_est[:, None, None] * B_full
                res = np.where(valid, y_safe - gain * s_all, 0.0)
                h = 2.5 * sigma
                wh = np.where(valid, np.where(np.abs(res) <= h, 1.0, h / np.maximum(np.abs(res), 1e-12)), 0.0)
                Jf = gain * (B_full - E_all[:, None, :])
                Jd = gain * (-(1.0 - f_est[:, None, None]) * (b[None, None, :] / 1000.0) * E_all[:, None, :])
                Hff = np.sum(wh * Jf * Jf, axis=(1, 2)) + 1e-9
                Hfd = np.sum(wh * Jf * Jd, axis=(1, 2))
                Hdd = np.sum(wh * Jd * Jd, axis=(1, 2)) + 1e-9
                gf = np.sum(wh * Jf * res, axis=(1, 2))
                gd = np.sum(wh * Jd * res, axis=(1, 2))
                det = np.maximum(Hff * Hdd - Hfd * Hfd, 1e-12)
                f_est = np.clip(f_est + np.clip((Hdd * gf - Hfd * gd) / det, -0.05, 0.05), 0.0, 0.5)
                d_est = np.clip(d_est + np.clip((Hff * gd - Hfd * gf) / det, -0.3, 0.3), 0.2, 3.0)

            E_all = np.exp(-np.outer(d_est, b) / 1000.0)
            s_all = (1.0 - f_est[:, None, None]) * E_all[:, None, :] + f_est[:, None, None] * B_full
            a_arr = np.zeros((T, M))
            c_arr = np.zeros((T, M))
            for m in range(M):
                for t in range(T):
                    s_col = s_all[:, t, m]
                    v_col = valid[:, t, m] & (s_col > 0.02)
                    wt = np.where(v_col, s_col * s_col, 0.0)
                    res_g = np.where(v_col, y_safe[:, t, m] / np.maximum(s_col, 1e-6) - 1.0, 0.0)
                    a, c = 0.0, 0.0
                    for _ in range(4):
                        err = np.abs(res_g - (a + c * x))
                        sig_g = sigma / np.maximum(s_col, 1e-3)
                        h = 2.5 * sig_g
                        wc = wt * np.where(err <= h, 1.0, h / np.maximum(err, 1e-12))
                        S0 = wc.sum()
                        if S0 < 1e-12:
                            break
                        Sx, Sxx = np.dot(wc, x), np.dot(wc, x * x)
                        Sy, Sxy = np.dot(wc, res_g), np.dot(wc, x * res_g)
                        det = S0 * Sxx - Sx * Sx
                        if det > 1e-12:
                            a = (Sxx * Sy - Sx * Sxy) / det
                            c = (S0 * Sxy - Sx * Sy) / det
                    a_arr[t, m], c_arr[t, m] = a, c
            a_arr -= a_arr.mean(axis=0, keepdims=True)
            c_arr -= c_arr.mean(axis=0, keepdims=True)
            gain = np.clip(1.0 + a_arr[None, :, :] + c_arr[None, :, :] * x[:, None, None], 0.45, 1.55)

        w_est = np.zeros((V, T, N, K), dtype=np.float64)
        k0_c = np.minimum(np.floor(best_k).astype(int), K - 2)
        al_c = best_k - k0_c
        vv, tt = np.arange(V)[:, None], np.arange(T)[None, :]
        w_est[vv, tt, best_net[:, None], k0_c] = 1.0 - al_c
        w_est[vv, tt, best_net[:, None], k0_c + 1] = al_c
        return f_est, d_est, w_est, gain
'''

# Control 4b: Strong Competent Baseline B (exact encode, joint Huber-IRLS (f,d),
# fixed-network 2-knot ML, non-parametric median + Savitzky-Golay spatial gain smoothing)
CTRL4B_EXT = '''
    @staticmethod
    def encode(walk, gradients, dt):
        gamma = 267.522187e6
        g_flat = np.asarray(gradients, dtype=np.float64).reshape(gradients.shape[0], -1)
        w_flat = np.asarray(walk, dtype=np.float64).reshape(-1, walk.shape[2])
        phase = -gamma * float(dt) * (g_flat @ w_flat)
        return np.abs(np.exp(1j * phase).mean(axis=1))

    @staticmethod
    def reconstruct(y, b, x, sigma, spectra, properties):
        from scipy.signal import savgol_filter, medfilt
        V, T, M = y.shape
        N, K, _ = spectra.shape
        idx_b0 = b == 0.0
        idx_lo = (b > 0.0) & (b <= 100.0)
        idx_hi = b > 100.0
        valid = np.isfinite(y)
        y_safe = np.where(valid, y, 0.0)
        S_obs = spectra[:, :, :60]
        sub = 5
        K_fine = (K - 1) * sub + 1
        k_grid = np.linspace(0.0, K - 1.0, K_fine)
        k0_g = np.minimum(np.floor(k_grid).astype(int), K - 2)
        al_g = k_grid - k0_g
        S_fine = (1.0 - al_g[None, :, None]) * S_obs[:, k0_g, :] + al_g[None, :, None] * S_obs[:, k0_g + 1, :]
        Sf_flat = S_fine.reshape(N * K_fine, 60)
        Sf_sq = Sf_flat * Sf_flat

        gain = np.ones((V, T, M), dtype=np.float64)
        with np.errstate(all="ignore"):
            y_med = np.nanmedian(y, axis=1)
        b_hi = b[idx_hi]
        f_est = np.full(V, 0.20, dtype=np.float64)
        d_est = np.full(V, 1.00, dtype=np.float64)
        for v in range(V):
            yv = y_med[v, idx_hi]
            ok = np.isfinite(yv) & (yv > 0.02)
            if ok.sum() >= 2:
                X = np.column_stack([np.ones(ok.sum()), -b_hi[ok] / 1000.0])
                coef, *_ = np.linalg.lstsq(X, np.log(yv[ok]), rcond=None)
                d_est[v] = np.clip(coef[1], 0.2, 3.0)
                f_est[v] = np.clip(1.0 - np.exp(coef[0]), 0.0, 0.5)

        best_net = np.zeros(V, dtype=int)
        best_k = np.full((V, T), (K - 1) / 2.0)

        for outer in range(3):
            b_lo = b[idx_lo]
            E_lo = np.exp(-np.outer(d_est, b_lo) / 1000.0)
            g_lo, y_lo, v_lo = gain[:, :, idx_lo], y_safe[:, :, idx_lo], valid[:, :, idx_lo]
            scale_lo = g_lo * f_est[:, None, None]
            target_lo = y_lo - g_lo * (1.0 - f_est[:, None, None]) * E_lo[:, None, :]
            B_raw = target_lo / np.maximum(scale_lo, 1e-3)
            w_lo = np.where(v_lo & (B_raw > -0.4) & (B_raw < 1.4), 1.0, 0.0)
            A_wt = (w_lo * scale_lo * scale_lo).reshape(V * T, 60)
            B_wt = (w_lo * scale_lo * target_lo).reshape(V * T, 60)
            loss_grid = (A_wt @ Sf_sq.T - 2.0 * (B_wt @ Sf_flat.T)).reshape(V, T, N, K_fine)
            best_kf_per_n = np.argmin(loss_grid, axis=3)
            min_loss_per_n = np.take_along_axis(loss_grid, best_kf_per_n[:, :, :, None], axis=3)[..., 0]
            best_net = np.argmin(min_loss_per_n.sum(axis=1), axis=1)
            best_kf = best_kf_per_n[np.arange(V)[:, None], np.arange(T)[None, :], best_net[:, None]]
            best_k = k_grid[best_kf]

            k0_c = np.minimum(np.floor(best_k).astype(int), K - 2)
            al_c = best_k - k0_c
            B_full = np.zeros((V, T, M), dtype=np.float64)
            B_full[:, :, idx_b0] = 1.0
            B_full[:, :, idx_lo] = (
                (1.0 - al_c[:, :, None]) * S_obs[best_net[:, None], k0_c]
                + al_c[:, :, None] * S_obs[best_net[:, None], k0_c + 1]
            )

            for _ in range(5):
                E_all = np.exp(-np.outer(d_est, b) / 1000.0)
                s_all = (1.0 - f_est[:, None, None]) * E_all[:, None, :] + f_est[:, None, None] * B_full
                res = np.where(valid, y_safe - gain * s_all, 0.0)
                h = 2.5 * sigma
                wh = np.where(valid, np.where(np.abs(res) <= h, 1.0, h / np.maximum(np.abs(res), 1e-12)), 0.0)
                Jf = gain * (B_full - E_all[:, None, :])
                Jd = gain * (-(1.0 - f_est[:, None, None]) * (b[None, None, :] / 1000.0) * E_all[:, None, :])
                Hff = np.sum(wh * Jf * Jf, axis=(1, 2)) + 1e-9
                Hfd = np.sum(wh * Jf * Jd, axis=(1, 2))
                Hdd = np.sum(wh * Jd * Jd, axis=(1, 2)) + 1e-9
                gf = np.sum(wh * Jf * res, axis=(1, 2))
                gd = np.sum(wh * Jd * res, axis=(1, 2))
                det = np.maximum(Hff * Hdd - Hfd * Hfd, 1e-12)
                f_est = np.clip(f_est + np.clip((Hdd * gf - Hfd * gd) / det, -0.05, 0.05), 0.0, 0.5)
                d_est = np.clip(d_est + np.clip((Hff * gd - Hfd * gf) / det, -0.3, 0.3), 0.2, 3.0)

            E_all = np.exp(-np.outer(d_est, b) / 1000.0)
            s_all = (1.0 - f_est[:, None, None]) * E_all[:, None, :] + f_est[:, None, None] * B_full
            g_new = np.ones((V, T, M), dtype=np.float64)
            for m in range(M):
                for t in range(T):
                    v_col = valid[:, t, m] & (s_all[:, t, m] > 0.03)
                    if v_col.sum() < 15:
                        continue
                    idx_v = np.flatnonzero(v_col)
                    ratio = y_safe[idx_v, t, m] / s_all[idx_v, t, m]
                    interp = np.interp(np.arange(V), idx_v, ratio)
                    mf = medfilt(interp, kernel_size=11)
                    g_new[:, t, m] = savgol_filter(mf, window_length=31, polyorder=1)
            gain = np.clip(g_new, 0.45, 1.55)

        w_est = np.zeros((V, T, N, K), dtype=np.float64)
        k0_c = np.minimum(np.floor(best_k).astype(int), K - 2)
        al_c = best_k - k0_c
        vv, tt = np.arange(V)[:, None], np.arange(T)[None, :]
        w_est[vv, tt, best_net[:, None], k0_c] = 1.0 - al_c
        w_est[vv, tt, best_net[:, None], k0_c + 1] = al_c
        return f_est, d_est, w_est, gain
'''

CONTROLS = [
    ("ctrl1_nop", STARTER_SYN.decode("utf-8")),
    ("ctrl2_standalone_bypass", CTRL2_SYN),
    ("ctrl3_decoupled_static", PREFIX + CTRL3_EXT),
    ("ctrl4a_scb_affine", PREFIX + CTRL4A_EXT),
    ("ctrl4b_scb_smooth", PREFIX + CTRL4B_EXT),
]

summary = {}
for name, code in CONTROLS:
    syn_file = os.path.join(CTRL_DIR, f"{name}_syn.py")
    log_dir = os.path.join(CTRL_DIR, f"out_{name}")
    shutil.rmtree(log_dir, ignore_errors=True)
    os.makedirs(log_dir, exist_ok=True)
    with open(syn_file, "w", encoding="utf-8") as fh:
        fh.write(code)
    os.chmod(syn_file, 0o644)

    t0 = time.monotonic()
    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{syn_file}:/workspace/syn.py:ro",
        "-v", f"{TASK_DIR}/tests:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier",
        IMG_TAG,
        "bash", "/tests/test.sh",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=420)
    dt = time.monotonic() - t0
    reward = open(os.path.join(log_dir, "reward.txt")).read().strip()
    rj = json.load(open(os.path.join(log_dir, "results.json")))
    counts = rj["counts"]
    failed_cases = [c["id"] for c in rj["cases"] if not c["passed"]]
    summary[name] = {
        "reward": float(reward),
        "elapsed_sec": round(dt, 2),
        "counts": counts,
        "failed_cases": failed_cases,
        "pooled": rj.get("summary", {}).get("pooled"),
        "peak": rj.get("summary", {}).get("peak"),
    }
    print(f"[{name:24s}] reward={reward} time={dt:5.1f}s pass={counts['pass']}/{counts['total']} fail={counts['fail']} failed={failed_cases[:8]}")
    if res.returncode != 0:
        print("  STDERR:", res.stderr[:400])

with open(os.path.join(CTRL_DIR, "controls_summary.json"), "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=2)
print("\nSaved controls_summary.json")
