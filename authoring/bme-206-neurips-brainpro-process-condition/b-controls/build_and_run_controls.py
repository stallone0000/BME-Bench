"""Generate and run Role B independent wrong controls (+ blind ref sanity check) against /tests/test.sh."""
import json
import pathlib
import subprocess
import sys

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-206-neurips-brainpro-process-condition")
CTRL_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-206-neurips-brainpro-process-condition/b-controls")
IMG = "bmebench-b-bme-206-neurips-brainpro-process-condition:verify"

SPATIAL_RAW = (TASK_DIR / "environment" / "spatial.py").read_bytes()
MARKER = b"    # Extension point\n"
PREFIX = SPATIAL_RAW[: SPATIAL_RAW.index(MARKER) + len(MARKER)].decode("utf-8")

EXACT_ADJOINT_CODE = '''    def adjoint(self, channel_idx, region_idx):
        w_fine = self.fine_grade_spatial_filters.detach().cpu().numpy()
        w_coarse = self.coarse_grade_spatial_filters.detach().cpu().numpy()
        ch = channel_idx.detach().cpu().numpy()
        reg = region_idx.detach().cpu().numpy()
        fields = w_fine[ch - 1].copy()
        mask = reg != 0
        if np.any(mask):
            uniq, inv, counts = np.unique(reg[mask], return_inverse=True, return_counts=True)
            fields[mask] += w_coarse[uniq[inv] - 1] / counts[inv, None]
        return np.asarray(fields, dtype=np.float64)
'''

BANDED_HELPERS = '''    @staticmethod
    def _build_prior(dynamics):
        _, K, T = dynamics.shape
        ab = np.zeros((17, K * T), dtype=np.float64)
        a1 = dynamics[0]
        a2 = dynamics[1]
        inv_q2 = 1.0 / (dynamics[2] ** 2)
        diag = inv_q2.copy()
        diag[:, :-1] += (a1[:, 1:] ** 2) * inv_q2[:, 1:]
        diag[:, :-2] += (a2[:, 2:] ** 2) * inv_q2[:, 2:]
        ab[0] = diag.T.reshape(-1)
        off8 = np.zeros((K, T), dtype=np.float64)
        off8[:, :-1] = -a1[:, 1:] * inv_q2[:, 1:]
        off8[:, :-2] += a1[:, 2:] * a2[:, 2:] * inv_q2[:, 2:]
        ab[8] = off8.T.reshape(-1)
        off16 = np.zeros((K, T), dtype=np.float64)
        off16[:, :-2] = -a2[:, 2:] * inv_q2[:, 2:]
        ab[16] = off16.T.reshape(-1)
        return ab

    @staticmethod
    def _solve_z(eeg, fields, sigma, g, w_pkt, ab_prior):
        import scipy.linalg as la
        C, T = eeg.shape
        P = T // 20
        ab = ab_prior.copy()
        rhs = np.zeros((T, 8), dtype=np.float64)
        inv_sig2 = 1.0 / (sigma ** 2)
        for j in range(P):
            sl = slice(20 * j, 20 * j + 20)
            tau = w_pkt[:, j] * inv_sig2
            gj = g[:, j]
            tg = tau * gj
            denom = float(np.dot(tg, gj))
            if denom <= 1e-15:
                continue
            tg2 = tg * gj
            ft_d = fields.T * gj[None, :]
            H = (ft_d * tau[None, :]) @ ft_d.T - np.outer(fields.T @ tg2, fields.T @ tg2) / denom
            yj = eeg[:, sl]
            proj = (tg @ yj) / denom
            rhs[sl] = (yj.T * tg[None, :] - proj[:, None] * tg2[None, :]) @ fields
            base = 8 * (20 * j)
            for col in range(8):
                idx = base + col + 8 * np.arange(20)
                for row in range(col, 8):
                    ab[row - col, idx] += H[row, col]
        z_flat = la.solveh_banded(ab, rhs.reshape(-1), lower=True, overwrite_ab=True, overwrite_b=True)
        return z_flat.reshape(T, 8).T

    @staticmethod
    def _fit_gains(y_frames, pred_signal, wt, tau_j, do_affine=True):
        C, P, _ = y_frames.shape
        s2 = np.sum(pred_signal ** 2, axis=2) * wt
        sy = np.sum(pred_signal * (y_frames - pred_signal), axis=2) * wt
        if do_affine:
            A00 = np.sum(s2, axis=1) + 1e-6
            A01 = np.sum(s2 * tau_j[None, :], axis=1)
            A11 = np.sum(s2 * (tau_j[None, :] ** 2), axis=1) + 1e-6
            b0 = np.sum(sy, axis=1)
            b1 = np.sum(sy * tau_j[None, :], axis=1)
            det = A00 * A11 - A01 * A01
            i00, i01, i11 = A11 / det, -A01 / det, A00 / det
            u0 = i00 * b0 + i01 * b1
            v0 = i01 * b0 + i11 * b1
            M = np.array([[np.sum(i00), np.sum(i01)], [np.sum(i01), np.sum(i11)]])
            lam = np.linalg.solve(M, np.array([np.sum(u0), np.sum(v0)]))
            u = np.clip(u0 - i00 * lam[0] - i01 * lam[1], -0.49, 0.49)
            u -= u.mean()
            v = np.clip(v0 - i01 * lam[0] - i11 * lam[1], -0.49, 0.49)
            v -= v.mean()
            return np.maximum(0.12, 1.0 + u[:, None] + v[:, None] * tau_j[None, :])
        A00 = np.sum(s2, axis=1) + 1e-6
        b0 = np.sum(sy, axis=1)
        i00 = 1.0 / A00
        u0 = i00 * b0
        lam = np.sum(u0) / np.sum(i00)
        u = np.clip(u0 - i00 * lam, -0.49, 0.49)
        u -= u.mean()
        return np.broadcast_to(np.maximum(0.12, 1.0 + u[:, None]), (C, P)).copy()
'''

CONTROLS = {}

# Control 1: untouched starter (nop)
CONTROLS["ctrl1_nop"] = SPATIAL_RAW.decode("utf-8")

# Control 2: standalone bypass ignoring coarse regional filters in SpatialLearner
CONTROLS["ctrl2_standalone_bypass"] = PREFIX + '''    def adjoint(self, channel_idx, region_idx):
        # Bypass: ignores coarse_grade_spatial_filters regional aggregation
        w_fine = self.fine_grade_spatial_filters.detach().cpu().numpy()
        ch = channel_idx.detach().cpu().numpy()
        return np.asarray(w_fine[ch - 1].copy(), dtype=np.float64)

    def recover(self, eeg, visible, fields, dynamics, sigma):
        C, T = eeg.shape
        # Naive per-sample pseudoinverse
        pinv = np.linalg.pinv(fields)
        return np.asarray(np.clip(pinv @ eeg, -500.0, 500.0), dtype=np.float64)
'''

# Control 3: decoupled/naive (exact adjoint + RTS smoother, ignores affine gains & contact faults)
CONTROLS["ctrl3_decoupled_no_gain_no_fault"] = PREFIX + EXACT_ADJOINT_CODE + BANDED_HELPERS + '''    def recover(self, eeg, visible, fields, dynamics, sigma):
        C, T = eeg.shape
        P = T // 20
        ab_prior = self._build_prior(dynamics)
        g = np.ones((C, P), dtype=np.float64)
        w_pkt = visible.astype(np.float64)
        return np.asarray(self._solve_z(eeg, fields, sigma, g, w_pkt, ab_prior), dtype=np.float64)
'''

# Control 4: strong competent classical baseline A (exact adjoint + packet fault rejection + static gain u[c] + exact RTS, omits affine drift v[c])
CONTROLS["ctrl4_strong_static_gain"] = PREFIX + EXACT_ADJOINT_CODE + BANDED_HELPERS + '''    def recover(self, eeg, visible, fields, dynamics, sigma):
        C, T = eeg.shape
        P = T // 20
        tau_j = 2.0 * np.arange(P, dtype=np.float64) / max(1, P - 1) - 1.0
        ab_prior = self._build_prior(dynamics)
        inv_sig2 = 1.0 / (sigma ** 2)
        y_frames = eeg.reshape(C, P, 20)
        g = np.ones((C, P), dtype=np.float64)
        r = np.zeros((P, 20), dtype=np.float64)
        for _ in range(4):
            for j in range(P):
                vm = visible[:, j]
                if vm.any():
                    r[j] = np.median(y_frames[vm, j] / g[vm, j, None], axis=0)
            resid0 = y_frames - g[:, :, None] * r[None, :, :]
            pkt_rms = np.sqrt(np.mean(resid0 ** 2, axis=2))
            med_r = float(np.median(pkt_rms[visible])) if visible.any() else 10.0
            w_init = np.where(visible, 1.0 / (1.0 + (pkt_rms / max(5.0, 1.6 * med_r)) ** 2), 0.0)
            g = self._fit_gains(y_frames, np.broadcast_to(r[None, :, :], (C, P, 20)), w_init, tau_j, do_affine=False)
        w_pkt = visible.astype(np.float64).copy()
        for it in range(8):
            Z = self._solve_z(eeg, fields, sigma, g, w_pkt, ab_prior)
            X = (fields @ Z).reshape(C, P, 20)
            for j in range(P):
                tau = w_pkt[:, j] * inv_sig2
                gj = g[:, j]
                tg = tau * gj
                denom = float(np.dot(tg, gj))
                r[j] = (tg @ (y_frames[:, j] - gj[:, None] * X[:, j])) / denom if denom > 1e-12 else 0.0
            pred = X + r[None, :, :]
            pkt_mse = np.mean(((y_frames - g[:, :, None] * pred) / sigma[:, None, None]) ** 2, axis=2)
            vis_vals = pkt_mse[visible]
            med_mse = float(np.median(vis_vals)) if len(vis_vals) > 0 else 1.0
            base_s = max(1.0, 1.08 * med_mse) if it >= 2 else max(1.15, 1.25 * med_mse)
            excess = np.maximum(0.0, pkt_mse / base_s - 1.55)
            w_new = np.where(visible, 1.0 / (1.0 + (excess * 2.2) ** 3), 0.0)
            if it >= 2:
                w_new = np.where((pkt_mse > max(2.4, 2.5 * med_mse)) & visible, 1e-5 / (1.0 + pkt_mse), w_new)
            w_pkt = w_new
            g = self._fit_gains(y_frames, pred, w_pkt * inv_sig2[:, None], tau_j, do_affine=False)
        return np.asarray(self._solve_z(eeg, fields, sigma, g, w_pkt, ab_prior), dtype=np.float64)
'''

# Control 5: strong competent classical baseline B (exact adjoint + full affine gain + packet faults, per-sample ridge WLS without AR(2) RTS)
CONTROLS["ctrl5_strong_no_rts"] = PREFIX + EXACT_ADJOINT_CODE + BANDED_HELPERS + '''    def recover(self, eeg, visible, fields, dynamics, sigma):
        C, T = eeg.shape
        P = T // 20
        tau_j = 2.0 * np.arange(P, dtype=np.float64) / max(1, P - 1) - 1.0
        inv_sig2 = 1.0 / (sigma ** 2)
        y_frames = eeg.reshape(C, P, 20)
        q2 = np.mean(dynamics[2] ** 2, axis=1)
        r_est = np.sqrt(np.clip(-np.mean(dynamics[1], axis=1), 0.01, 0.995))
        prior_var = np.maximum(10.0, q2 / np.maximum(0.02, (1.0 - r_est ** 2) ** 2))
        lam_reg = np.diag(1.0 / prior_var)
        g = np.ones((C, P), dtype=np.float64)
        w_pkt = visible.astype(np.float64).copy()
        r = np.zeros((P, 20), dtype=np.float64)
        Z = np.zeros((8, T), dtype=np.float64)
        for _ in range(3):
            for j in range(P):
                vm = visible[:, j]
                if vm.any():
                    r[j] = np.median(y_frames[vm, j] / g[vm, j, None], axis=0)
            resid0 = y_frames - g[:, :, None] * r[None, :, :]
            pkt_rms = np.sqrt(np.mean(resid0 ** 2, axis=2))
            med_r = float(np.median(pkt_rms[visible])) if visible.any() else 10.0
            w_init = np.where(visible, 1.0 / (1.0 + (pkt_rms / max(5.0, 1.6 * med_r)) ** 2), 0.0)
            g = self._fit_gains(y_frames, np.broadcast_to(r[None, :, :], (C, P, 20)), w_init, tau_j, do_affine=True)
        for _ in range(5):
            for j in range(P):
                sl = slice(20 * j, 20 * j + 20)
                tau = w_pkt[:, j] * inv_sig2
                gj = g[:, j]; tg = tau * gj; denom = float(np.dot(tg, gj))
                if denom <= 1e-12:
                    continue
                tg2 = tg * gj
                ft_d = fields.T * gj[None, :]
                H = (ft_d * tau[None, :]) @ ft_d.T - np.outer(fields.T @ tg2, fields.T @ tg2) / denom + lam_reg
                yj = eeg[:, sl]
                proj = (tg @ yj) / denom
                rhs = fields.T @ (yj * tg[:, None] - tg2[:, None] * proj[None, :])
                Z[:, sl] = np.linalg.solve(H, rhs)
            X = (fields @ Z).reshape(C, P, 20)
            for j in range(P):
                tau = w_pkt[:, j] * inv_sig2; gj = g[:, j]; tg = tau * gj; denom = float(np.dot(tg, gj))
                r[j] = (tg @ (y_frames[:, j] - gj[:, None] * X[:, j])) / denom if denom > 1e-12 else 0.0
            pred = X + r[None, :, :]
            pkt_mse = np.mean(((y_frames - g[:, :, None] * pred) / sigma[:, None, None]) ** 2, axis=2)
            med_mse = float(np.median(pkt_mse[visible])) if visible.any() else 1.0
            w_pkt = np.where((pkt_mse > max(2.4, 2.5 * med_mse)) & visible, 1e-4, visible.astype(np.float64))
            g = self._fit_gains(y_frames, pred, w_pkt * inv_sig2[:, None], tau_j, do_affine=True)
        return np.asarray(Z, dtype=np.float64)
'''

# Blind independent reference solver (positive sanity check before touching oracle!)
CONTROLS["ctrl0_blind_ref"] = PREFIX + EXACT_ADJOINT_CODE + BANDED_HELPERS + '''    def recover(self, eeg, visible, fields, dynamics, sigma):
        C, T = eeg.shape
        P = T // 20
        tau_j = 2.0 * np.arange(P, dtype=np.float64) / max(1, P - 1) - 1.0
        ab_prior = self._build_prior(dynamics)
        inv_sig2 = 1.0 / (sigma ** 2)
        y_frames = eeg.reshape(C, P, 20)
        g = np.ones((C, P), dtype=np.float64)
        r = np.zeros((P, 20), dtype=np.float64)
        for _ in range(4):
            for j in range(P):
                vm = visible[:, j]
                if vm.any():
                    r[j] = np.median(y_frames[vm, j] / g[vm, j, None], axis=0)
            resid0 = y_frames - g[:, :, None] * r[None, :, :]
            pkt_rms = np.sqrt(np.mean(resid0 ** 2, axis=2))
            med_r = float(np.median(pkt_rms[visible])) if visible.any() else 10.0
            w_init = np.where(visible, 1.0 / (1.0 + (pkt_rms / max(5.0, 1.6 * med_r)) ** 2), 0.0)
            g = self._fit_gains(y_frames, np.broadcast_to(r[None, :, :], (C, P, 20)), w_init, tau_j, do_affine=True)
        w_pkt = visible.astype(np.float64).copy()
        for it in range(9):
            Z = self._solve_z(eeg, fields, sigma, g, w_pkt, ab_prior)
            X = (fields @ Z).reshape(C, P, 20)
            for j in range(P):
                tau = w_pkt[:, j] * inv_sig2
                gj = g[:, j]
                tg = tau * gj
                denom = float(np.dot(tg, gj))
                r[j] = (tg @ (y_frames[:, j] - gj[:, None] * X[:, j])) / denom if denom > 1e-12 else 0.0
            pred = X + r[None, :, :]
            pkt_mse = np.mean(((y_frames - g[:, :, None] * pred) / sigma[:, None, None]) ** 2, axis=2)
            vis_vals = pkt_mse[visible]
            med_mse = float(np.median(vis_vals)) if len(vis_vals) > 0 else 1.0
            base_s = max(1.0, 1.08 * med_mse) if it >= 2 else max(1.15, 1.25 * med_mse)
            excess = np.maximum(0.0, pkt_mse / base_s - 1.55)
            w_new = np.where(visible, 1.0 / (1.0 + (excess * 2.2) ** 3), 0.0)
            if it >= 2:
                w_new = np.where((pkt_mse > max(2.4, 2.5 * med_mse)) & visible, 1e-5 / (1.0 + pkt_mse), w_new)
            w_pkt = w_new
            g = self._fit_gains(y_frames, pred, w_pkt * inv_sig2[:, None], tau_j, do_affine=True)
        return np.asarray(self._solve_z(eeg, fields, sigma, g, w_pkt, ab_prior), dtype=np.float64)
'''


def run_control(name, code):
    sp_path = CTRL_DIR / f"{name}_spatial.py"
    log_dir = CTRL_DIR / f"logs_{name}"
    log_dir.mkdir(parents=True, exist_ok=True)
    sp_path.write_text(code, encoding="utf-8")

    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
        "-v", f"{sp_path}:/workspace/spatial.py:ro",
        "-v", f"{log_dir}:/logs/verifier",
        IMG,
        "bash", "/tests/test.sh",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=620)
    reward = (log_dir / "reward.txt").read_text().strip()
    res = json.loads((log_dir / "results.json").read_text())
    print(f"=== {name} | rc={proc.returncode} | reward={reward} | counts={res['counts']} ===")
    for line in proc.stdout.strip().splitlines():
        print(" ", line)
    if proc.stderr.strip():
        print("  STDERR:", proc.stderr.strip()[:300])
    return name, reward, res


if __name__ == "__main__":
    selected = sys.argv[1:] if len(sys.argv) > 1 else list(CONTROLS.keys())
    for k in selected:
        run_control(k, CONTROLS[k])
