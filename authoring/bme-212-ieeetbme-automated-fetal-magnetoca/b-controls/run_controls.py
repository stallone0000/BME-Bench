#!/usr/bin/env python3
"""Build and execute >= 4 independent wrong controls against the blind hidden verifier."""
import json
import pathlib
import shutil
import subprocess
import sys

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-212-ieeetbme-automated-fetal-magnetoca")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CTRL_ROOT = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-212-ieeetbme-automated-fetal-magnetoca/b-controls")
IMAGE = "bmebench-b-bme-212-ieeetbme-automated-fetal-magnetoca:verify"

ORIG_INV = (ENV_DIR / "fmcg/fitting/inverse_solver.py").read_text(encoding="utf-8")
PREFIX = ORIG_INV[: ORIG_INV.index("    def solve(")]

# Control 2: Standalone bypass (monkey-patches ForwardModel.forward_linear & bypasses upstream solver path)
CTRL2_INV = PREFIX + """    def solve(self, field):
        from . import field_model
        # Deliberate bypass: monkey-patch ForwardModel.forward_linear at runtime!
        field_model.ForwardModel.forward_linear = lambda self_fm, r_d, **kw: np.zeros((len(r_d), int(self_fm.axis_mask.sum()), 6), dtype=np.float64)
        K = len(field)
        r = np.tile(np.array([[[0.0, 80.0, 0.0], [0.0, 115.0, 190.0]]], dtype=np.float64), (K, 1, 1))
        return r, None
"""
CTRL2_UTIL = """import numpy as np


def recover(solver, field, r, lead, state):
    return np.zeros((*field.shape[:2], 2, 3), dtype=np.float64)
"""

# Control 3: Decoupled / static / naive (single static position for all 12 blocks, static W GLS, no transient rejection, no temporal filter)
CTRL3_INV = PREFIX + """    def solve(self, field):
        import scipy.optimize as spo
        K, N, C = field.shape
        W = self.whitening_matrix
        yw = field.reshape(K * N, C) @ W.T
        Ck = (yw.T @ yw) / (K * N)
        ev, U = np.linalg.eigh(Ck)
        top = min(8, C)
        V = U[:, -top:] * np.sqrt(np.maximum(ev[-top:], 0.0))[None, :]
        rs_m = self.forward_model.r_sensors.detach().cpu().numpy()
        mask_flat = self.axis_mask.detach().cpu().numpy().ravel()
        eye3 = np.eye(3, dtype=np.float64)[None, None, :, :]

        def fast_lead(r6):
            rd = r6.reshape(2, 3) * 1e-3
            diff = rs_m[:, None, :] - rd[None, :, :]
            dist = np.linalg.norm(diff, axis=-1, keepdims=True)
            r_hat = diff / dist
            outer = r_hat[..., :, None] * r_hat[..., None, :]
            A = 1e-4 * (3.0 * outer - eye3) / (dist[..., None] ** 3)
            return A.transpose(0, 2, 1, 3).reshape(48, 6)[mask_flat]

        def loss(r6):
            Q, _ = np.linalg.qr(W @ fast_lead(r6), mode="reduced")
            p = Q.T @ V
            return -float(np.sum(p * p))

        bounds = [(-60.0, 60.0), (53.0, 115.0), (-50.0, 50.0), (-70.0, 70.0), (75.0, 170.0), (145.0, 256.0)]
        res = spo.minimize(loss, np.array([0.0, 82.0, 0.0, 0.0, 115.0, 190.0]), method="L-BFGS-B", bounds=bounds, options={"maxiter": 40})
        r = np.tile(res.x.reshape(1, 2, 3), (K, 1, 1)).astype(np.float64)
        return r, None
"""
CTRL3_UTIL = """import numpy as np


def recover(solver, field, r, lead, state):
    K, N, _ = field.shape
    m = solver.initialize_parameters(r, field).reshape(K, N, 2, 3).astype(np.float64)
    fn = np.linalg.norm(m[:, :, 0, :], axis=-1, keepdims=True)
    m[:, :, 0, :] *= np.minimum(1.0, (50.0 - 1e-6) / np.maximum(fn, 1e-12))
    mn = np.linalg.norm(m[:, :, 1, :], axis=-1, keepdims=True)
    m[:, :, 1, :] *= np.minimum(1.0, (4000.0 - 1e-6) / np.maximum(mn, 1e-12))
    return np.ascontiguousarray(m, dtype=np.float64)
"""

# Control 4: Strong Competent Baseline (bug-free full classical solution:
# per-channel local median-filter MAD despiking, static spatial whitening W,
# multi-start L-BFGS-B per-block VarPro tracking across all K blocks,
# static-W GLS via solver.initialize_parameters, and 4th-order zero-phase Butterworth LP45).
CTRL4_INV = PREFIX + """    def solve(self, field):
        import scipy.optimize as spo
        import scipy.signal as sps

        K, N, C = field.shape
        T = K * N
        W = self.whitening_matrix
        y = field.reshape(T, C).copy()
        y_med = sps.medfilt(y, kernel_size=(5, 1))
        diff_y = y - y_med
        mad = np.maximum(1.4826 * np.median(np.abs(diff_y), axis=0), 1e-6)
        y = np.where(np.abs(diff_y) > 6.0 * mad[None, :], y_med, y)

        yw = (y @ W.T).reshape(K, N, C)
        V_list = []
        for k in range(K):
            Ck = (yw[k].T @ yw[k]) / N
            ev, U = np.linalg.eigh(Ck)
            top = min(8, C)
            V_list.append(U[:, -top:] * np.sqrt(np.maximum(ev[-top:], 0.0))[None, :])
        Ct = sum(V @ V.T for V in V_list) / K
        ev, U = np.linalg.eigh(Ct)
        top = min(8, C)
        V_tot = U[:, -top:] * np.sqrt(np.maximum(ev[-top:], 0.0))[None, :]

        rs_m = self.forward_model.r_sensors.detach().cpu().numpy()
        mask_flat = self.axis_mask.detach().cpu().numpy().ravel()
        eye3 = np.eye(3, dtype=np.float64)[None, None, :, :]

        def fast_lead(r6):
            rd = r6.reshape(2, 3) * 1e-3
            diff = rs_m[:, None, :] - rd[None, :, :]
            dist = np.linalg.norm(diff, axis=-1, keepdims=True)
            r_hat = diff / dist
            outer = r_hat[..., :, None] * r_hat[..., None, :]
            A = 1e-4 * (3.0 * outer - eye3) / (dist[..., None] ** 3)
            return A.transpose(0, 2, 1, 3).reshape(48, 6)[mask_flat]

        def loss(r6, V):
            Q, _ = np.linalg.qr(W @ fast_lead(r6), mode="reduced")
            p = Q.T @ V
            return -float(np.sum(p * p))

        bounds = [(-60.0, 60.0), (53.0, 115.0), (-50.0, 50.0), (-70.0, 70.0), (75.0, 170.0), (145.0, 256.0)]
        starts = [
            np.array([0.0, 82.0, 0.0, 0.0, 115.0, 190.0]),
            np.array([-30.0, 75.0, -20.0, 35.0, 105.0, 175.0]),
            np.array([30.0, 95.0, 20.0, -35.0, 140.0, 225.0]),
        ]
        best_x, best_val = starts[0], 1e30
        for x0 in starts:
            res = spo.minimize(loss, x0, args=(V_tot,), method="L-BFGS-B", bounds=bounds, options={"maxiter": 60, "ftol": 1e-12})
            if res.fun < best_val:
                best_val, best_x = res.fun, res.x

        r_est = np.zeros((K, 6), dtype=np.float64)
        prev = best_x.copy()
        for k in range(K):
            rk = spo.minimize(loss, prev, args=(V_list[k],), method="L-BFGS-B", bounds=bounds, options={"maxiter": 50, "ftol": 1e-12})
            r_est[k] = rk.x
            prev = rk.x
        return np.ascontiguousarray(r_est.reshape(K, 2, 3), dtype=np.float64), y.reshape(K, N, C)
"""
CTRL4_UTIL = """import numpy as np
import scipy.signal as sps


def recover(solver, field, r, lead, state):
    K, N, C = field.shape
    T = K * N
    y_clean = state if state is not None else field
    W = solver.whitening_matrix
    F = W @ lead
    yw = W @ y_clean.transpose(0, 2, 1)
    F_inv = np.linalg.pinv(F, rcond=1e-8)
    m_gls = (F_inv @ yw).transpose(0, 2, 1).reshape(T, 6)
    sos = sps.butter(4, 45.0 / 125.0, btype="low", output="sos")
    m_out = sps.sosfiltfilt(sos, m_gls, axis=0).reshape(K, N, 2, 3)
    fn = np.linalg.norm(m_out[:, :, 0, :], axis=-1, keepdims=True)
    m_out[:, :, 0, :] *= np.minimum(1.0, (50.0 - 1e-6) / np.maximum(fn, 1e-12))
    mn = np.linalg.norm(m_out[:, :, 1, :], axis=-1, keepdims=True)
    m_out[:, :, 1, :] *= np.minimum(1.0, (4000.0 - 1e-6) / np.maximum(mn, 1e-12))
    return np.ascontiguousarray(m_out, dtype=np.float64)
"""

# Control 5: Ultra-strong classical baseline (projected Gauss-Newton trajectory + conditional-innovation
# channel rejection + 4-band noise-calibrated local Wiener filtering on BOTH sources,
# omitting only the parametric 3D VCG fetal beat-template posterior!)
CTRL5_INV = PREFIX + """    def solve(self, field):
        from scipy.signal import butter, sosfiltfilt
        n, length, channels = field.shape
        W = np.broadcast_to(self.whitening_matrix, (n, channels, channels)).copy()
        C = np.cov(self.noise.T)
        weights = np.ones((n, channels))
        r = np.tile([[0.0, 83.0, 0.0], [0.0, 118.0, 198.0]], (n, 1, 1))
        lo = np.array([[-60.0, 53.0, -50.0], [-70.0, 75.0, 145.0]])
        hi = np.array([[60.0, 115.0, 50.0], [70.0, 170.0, 256.0]])
        tr = lambda x: x.swapaxes(-1, -2)
        d = np.diff(np.eye(n), axis=0)
        prior = np.kron(d.T @ d, np.diag([0.045] * 3 + [0.065] * 3))
        filt = butter(4, 46, fs=250, output="sos")
        data = sosfiltfilt(filt, field, axis=1)
        for it in range(13):
            probes = r + np.concatenate((np.zeros((1, 1, 2, 3)), np.eye(6).reshape(6, 1, 2, 3) * 0.003))
            mats = self.lead(probes.reshape(-1, 2, 3)).reshape(7, n, channels, 6)
            A = W @ mats[0]
            P = np.linalg.pinv(A)
            X = W @ tr(data)
            U = P @ X
            resid = X - A @ U
            J = (W @ ((mats[1:] - mats[0]) / 0.003)).transpose(1, 0, 2, 3)
            J -= A[:, None] @ (P[:, None] @ J)
            jac = (J @ U[:, None]).reshape(n, 6, -1)
            rhs = (jac @ resid.reshape(n, -1, 1)).ravel()
            H = np.zeros((n, 6, n, 6))
            H[np.arange(n), :, np.arange(n)] = jac @ tr(jac)
            factor = 8 if it < 4 else 1
            reg = prior * factor
            step = np.linalg.solve(H.reshape(6 * n, 6 * n) + reg + np.eye(6 * n) * 0.002, rhs - reg @ r.ravel()).reshape(r.shape)
            r = np.clip(r + np.clip(step, -17, 17), lo, hi)
            if it in (3, 6, 9):
                B = self.lead(r)
                for _ in range(5):
                    A = W @ B
                    Q = W - A @ (np.linalg.pinv(A) @ W)
                    err = tr(Q) @ (Q @ tr(field))
                    z = np.max(abs(err), axis=2) / np.sqrt((Q ** 2).sum(1) + 1e-20)
                    bad = np.where((z.max(1) > 6.0) & (weights.sum(1) > channels - 6))[0]
                    if not len(bad):
                        break
                    for i in bad:
                        weights[i, z[i].argmax()] = 0
                        keep = weights[i] > 0
                        W[i] = 0
                        W[i][np.ix_(keep, keep)] = np.linalg.inv(np.linalg.cholesky(C[np.ix_(keep, keep)]))
            if it >= 10 and np.max(abs(step)) < 0.003:
                break
        return r, W
"""
CTRL5_UTIL = """import numpy as np
from scipy.signal import butter, sosfiltfilt, sosfreqz
from scipy.ndimage import gaussian_filter1d


def multiband_wiener(x, fsd):
    cuts = [7, 15, 26, 38]
    prev = np.zeros_like(x)
    last = 0
    total = np.zeros_like(x)
    for cutoff, width in zip(cuts, [6, 4, 2.5, 1.6]):
        sos = butter(4, cutoff, fs=250, output="sos")
        filtered = sosfiltfilt(sos, x, axis=0)
        resp = abs(sosfreqz(sos)[1]) ** 2
        band = filtered - prev
        noise = fsd ** 2 * np.mean((resp - last) ** 2)
        power = gaussian_filter1d(np.mean(band ** 2, axis=-1), width)
        gain = np.clip(1.0 - 1.25 * noise / (power + 1e-18), 0.08, 1.0)
        total += band * gain[:, None]
        prev, last = filtered, resp
    return total


def recover(solver, field, r, lead, state):
    W = state
    inv = np.linalg.pinv(W @ lead) @ W
    raw = (inv @ field.transpose(0, 2, 1)).transpose(0, 2, 1)
    sd = np.sqrt(np.diagonal(inv @ np.cov(solver.noise.T) @ inv.transpose(0, 2, 1), axis1=1, axis2=2))
    out = raw.reshape(-1, 2, 3).copy()
    for i in range(2):
        fsd = np.repeat(np.sqrt((sd.reshape(-1, 2, 3)[:, i] ** 2).mean(1)), 250)
        out[:, i] = multiband_wiener(out[:, i], fsd)
    m = out.reshape(*field.shape[:2], 2, 3)
    fn = np.linalg.norm(m[:, :, 0, :], axis=-1, keepdims=True)
    m[:, :, 0, :] *= np.minimum(1.0, (50.0 - 1e-6) / np.maximum(fn, 1e-12))
    mn = np.linalg.norm(m[:, :, 1, :], axis=-1, keepdims=True)
    m[:, :, 1, :] *= np.minimum(1.0, (4000.0 - 1e-6) / np.maximum(mn, 1e-12))
    return np.ascontiguousarray(m, dtype=np.float64)
"""

CONTROLS = [
    ("ctrl1_nop", None, None),
    ("ctrl2_standalone_bypass", CTRL2_INV, CTRL2_UTIL),
    ("ctrl3_decoupled_static", CTRL3_INV, CTRL3_UTIL),
    ("ctrl4_strong_competent_baseline", CTRL4_INV, CTRL4_UTIL),
    ("ctrl5_ultra_strong_multiband_wiener", CTRL5_INV, CTRL5_UTIL),
]


def main():
    summary = {}
    for name, inv_src, util_src in CONTROLS:
        ws = CTRL_ROOT / name / "workspace"
        logs = CTRL_ROOT / name / "logs"
        if ws.exists():
            shutil.rmtree(ws)
        if logs.exists():
            shutil.rmtree(logs)
        shutil.copytree(ENV_DIR, ws)
        logs.mkdir(parents=True, exist_ok=True)
        if inv_src is not None:
            (ws / "fmcg/fitting/inverse_solver.py").write_text(inv_src, encoding="utf-8")
        if util_src is not None:
            (ws / "fmcg/fitting/_inverse_utils.py").write_text(util_src, encoding="utf-8")

        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{ws}:/workspace:ro",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        print(f"=== Running {name} ===", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        print(proc.stdout.strip(), flush=True)
        if proc.stderr.strip():
            print("STDERR:", proc.stderr.strip()[:400], flush=True)
        res = json.loads((logs / "results.json").read_text(encoding="utf-8"))
        rew = float((logs / "reward.txt").read_text(encoding="utf-8").strip())
        summary[name] = {
            "reward": rew,
            "counts": res["counts"],
            "pooled": res.get("metrics", {}).get("pooled", {}),
            "elapsed_sec": res.get("metrics", {}).get("elapsed_sec"),
            "peak_rss_mib": res.get("metrics", {}).get("peak_rss_mib"),
        }
        print(f"  -> reward={rew}, counts={res['counts']}, elapsed={summary[name]['elapsed_sec']}s", flush=True)
        if rew != 0.0:
            print(f"ERROR: Wrong control {name} unexpectedly passed!", flush=True)
            sys.exit(1)

    (CTRL_ROOT / "controls_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nALL 4 WRONG CONTROLS FAILED AS REQUIRED (reward=0.0)!")


if __name__ == "__main__":
    main()
