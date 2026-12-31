"""Generate and evaluate 5 independent Role B wrong controls against the frozen hidden verifier."""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-287-neurips-deft-disentanglement-enhan")
ENV_MODEL = TASK_DIR / "environment" / "model.py"
TESTS_DIR = TASK_DIR / "tests"
BCTRL_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-287-neurips-deft-disentanglement-enhan/b-controls")
CTRL_DIR = BCTRL_DIR / "controls"
DOCKER_IMAGE = "bmebench-b-bme-287-neurips-deft-disentanglement-enhan:verify"

PREFIX = ENV_MODEL.read_bytes()
MARKER = b"    # BEGIN EDITABLE\n"
PREFIX_TEXT = PREFIX[: PREFIX.index(MARKER) + len(MARKER)].decode("utf-8")

CTRL_BYPASS = PREFIX_TEXT.replace(
    '        result = self(grid)\n        s = result["static_windows"].mean(1)\n        c = result["dynamic_windows"] * torch.exp(-0.5 * s[:, None])\n        return c, s',
    '        return grid[:, 0], prior',
) + """    @staticmethod
    def prepare(eeg, maps, calibration):
        b, w = eeg.shape[:2]
        return torch.zeros(b, 1, w, 6), torch.zeros(b, 6), torch.zeros(b, w, 6)
"""

CTRL_DECOUPLED = PREFIX_TEXT + """    @staticmethod
    def prepare(eeg, maps, calibration):
        import numpy as np
        X = np.fft.rfft(eeg.astype(np.float64), axis=-1)
        scale = np.sqrt(2.0) / 200.0
        low = X[..., [8, 9, 10, 11, 12]] * scale
        high = X[..., [18, 19, 20, 21, 22]] * scale
        F_low = np.concatenate([low.real, low.imag], axis=-1)
        F_high = np.concatenate([high.real, high.imag], axis=-1)
        REF = np.array([8.0, 8.0, 8.0, 5.0, 5.0, 5.0], dtype=np.float64)
        N, W, E, _ = F_low.shape
        Z = np.zeros((N, W, 6), dtype=np.float64)
        for n in range(N):
            # Partial cortical-only unmixing (ignores interference cols 3,4 & unknown gains)
            P3 = np.linalg.pinv(maps[n, :, :3].astype(np.float64))
            for w in range(W):
                sl = P3 @ F_low[n, w]
                sh = P3 @ F_high[n, w]
                P = np.concatenate([np.sum(sl ** 2, axis=-1), np.sum(sh ** 2, axis=-1)])
                Z[n, w] = np.clip(0.5 * np.log(np.maximum(P, 1e-4)) - np.log(REF), -4.5, 4.5)
        prior = np.clip(np.mean(Z[:, [0, 1, 2, 14, 15], :], axis=1), -2.0, 2.0)
        logp = np.full((N, W, 6), 2.5, dtype=np.float32)
        return Z[:, None, :, :].astype(np.float32), prior.astype(np.float32), logp
"""

CTRL_STRONG_COMPETENT = PREFIX_TEXT + """    @staticmethod
    def prepare(eeg, maps, calibration):
        \"\"\"Strong classical DSP baseline: out-of-band artifact rejection + exact closed-form
        static Hadamard subspace gain estimation + GLS 5-source unmixing + exact noise-power
        debiasing + Jensen correction + calibration affine refinement + analytical logp.
        Assumes static gains within each 16s trial (no smooth drift modeling).
        \"\"\"
        import numpy as np

        LOW_BINS = np.array([8, 9, 10, 11, 12])
        HIGH_BINS = np.array([18, 19, 20, 21, 22])
        OUT_MASK = np.ones(101, dtype=bool)
        OUT_MASK[[0, 100]] = False
        OUT_MASK[LOW_BINS] = False
        OUT_MASK[HIGH_BINS] = False
        OUT_BINS = np.flatnonzero(OUT_MASK)
        REF = np.array([8.0, 8.0, 8.0, 5.0, 5.0, 5.0], dtype=np.float64)

        def extract_z_var(x_eeg, x_maps):
            X = np.fft.rfft(x_eeg.astype(np.float64), axis=-1)
            out_p = (2.0 / (200.0 ** 2)) * np.sum(X[..., OUT_BINS].real ** 2 + X[..., OUT_BINS].imag ** 2, axis=-1)
            s2_ew = out_p / (2.0 * len(OUT_BINS) / 200.0)
            med = np.maximum(np.median(s2_ew, axis=(1, 2), keepdims=True), 1e-6)
            healthy = (s2_ew > 0.40 * med) & (s2_ew < 1.85 * med)
            s2_trial = np.sum(s2_ew * healthy, axis=(1, 2)) / np.maximum(np.sum(healthy, axis=(1, 2)), 1.0)

            scale = np.sqrt(2.0) / 200.0
            Xl = X[..., LOW_BINS] * scale
            Xh = X[..., HIGH_BINS] * scale
            Fl = np.concatenate([Xl.real, Xl.imag], axis=-1)
            Fh = np.concatenate([Xh.real, Xh.imag], axis=-1)
            Fall = np.concatenate([Fl, Fh], axis=-1)

            N, W, E, F = Fall.shape
            Z_est = np.zeros((N, W, 6), dtype=np.float64)
            var_est = np.zeros((N, W, 6), dtype=np.float64)
            for n in range(N):
                M = x_maps[n].astype(np.float64)
                s2 = max(s2_trial[n], 1e-6)
                nd = (F / 200.0) * s2
                Q_tot = np.zeros((E, E), dtype=np.float64)
                for w in range(W):
                    idx = np.flatnonzero(healthy[n, w])
                    if idx.size <= 5:
                        continue
                    Qm, _ = np.linalg.qr(M[idx], mode="reduced")
                    Pp = np.eye(idx.size) - Qm @ Qm.T
                    Yw = Fall[n, w, idx]
                    Cw = Yw @ Yw.T - nd * np.eye(idx.size)
                    Q_tot[np.ix_(idx, idx)] += Pp * Cw
                Q_tot = 0.5 * (Q_tot + Q_tot.T)
                _, evecs = np.linalg.eigh(Q_tot)
                d0 = evecs[:, 0]
                if np.sum(d0) < 0:
                    d0 = -d0
                d0 = np.clip(d0, 1e-3, None)
                u0 = -np.log(d0)
                u0 -= np.mean(u0)
                g = np.exp(np.clip(u0, -1.8, 1.8))

                for w in range(W):
                    h = healthy[n, w]
                    if h.sum() < 5:
                        Z_est[n, w] = 0.0
                        var_est[n, w] = 4.0
                        continue
                    A = g[h, None] * M[h]
                    inv_AtA = np.linalg.inv(A.T @ A + 1e-8 * np.eye(5))
                    Wp = inv_AtA @ A.T
                    sl = Wp[:3] @ Fl[n, w, h]
                    sh = Wp[:3] @ Fh[n, w, h]
                    P_obs = np.concatenate([np.sum(sl ** 2, axis=-1), np.sum(sh ** 2, axis=-1)])
                    dinv = np.diag(inv_AtA)[:3]
                    P_n = 0.05 * s2 * np.concatenate([dinv, dinv])
                    P_cl = np.maximum(P_obs - P_n, 0.12 * P_n)
                    snr = np.maximum(P_cl / np.maximum(P_n, 1e-12), 0.5)
                    vz = (1.0 / (10.0 * snr)) * (1.0 + 0.5 / snr)
                    Z_est[n, w] = np.clip(0.5 * np.log(P_cl) - np.log(REF) + 0.5 * vz, -4.5, 4.5)
                    var_est[n, w] = np.clip(vz, 1e-4, 4.0)
            return Z_est, var_est

        cal_eeg, cal_maps, cal_C, cal_S = calibration
        Zc, vc = extract_z_var(cal_eeg, cal_maps)
        Zq, vq = extract_z_var(eeg, maps)

        base_idx = [0, 1, 2, 14, 15]
        inv_vc = 1.0 / vc[:, base_idx, :]
        pr_c = np.sum(Zc[:, base_idx, :] * inv_vc, axis=1) / np.sum(inv_vc, axis=1)
        inv_vq = 1.0 / vq[:, base_idx, :]
        pr_q = np.sum(Zq[:, base_idx, :] * inv_vq, axis=1) / np.sum(inv_vq, axis=1)

        # Calibration affine correction on prior and Z
        Zt_c = cal_S.astype(np.float64)[:, None, :] + np.exp(0.5 * cal_S.astype(np.float64)[:, None, :]) * cal_C.astype(np.float64)
        for d in range(6):
            # Prior calibration
            A_s = np.column_stack([pr_c[:, d], np.ones(len(pr_c))])
            coef_s, _, _, _ = np.linalg.lstsq(A_s, cal_S[:, d].astype(np.float64), rcond=None)
            pr_q[:, d] = coef_s[0] * pr_q[:, d] + coef_s[1]
            # Z calibration
            A_z = np.column_stack([Zc[:, :, d].ravel(), np.ones(Zc.shape[0] * Zc.shape[1])])
            coef_z, _, _, _ = np.linalg.lstsq(A_z, Zt_c[:, :, d].ravel(), rcond=None)
            Zq[:, :, d] = coef_z[0] * Zq[:, :, d] + coef_z[1]

        grid = np.clip(Zq, -5.0, 5.0)[:, None, :, :].astype(np.float32)
        prior = np.clip(pr_q, -2.0, 2.0).astype(np.float32)
        logp = np.clip(-np.log(vq), -7.0, 7.0).astype(np.float32)
        return grid, prior, logp
"""

CTRL_NO_DEBIAS_CONST_LOGP = PREFIX_TEXT + """    @staticmethod
    def prepare(eeg, maps, calibration):
        \"\"\"Drifting gain estimation + 5-source unmixing, but skips noise-floor debiasing
        and outputs constant uncalibrated logp=4.0 (ignores window reliability).
        \"\"\"
        import numpy as np

        LOW_BINS = np.array([8, 9, 10, 11, 12])
        HIGH_BINS = np.array([18, 19, 20, 21, 22])
        OUT_MASK = np.ones(101, dtype=bool)
        OUT_MASK[[0, 100]] = False
        OUT_MASK[LOW_BINS] = False
        OUT_MASK[HIGH_BINS] = False
        OUT_BINS = np.flatnonzero(OUT_MASK)
        REF = np.array([8.0, 8.0, 8.0, 5.0, 5.0, 5.0], dtype=np.float64)

        X = np.fft.rfft(eeg.astype(np.float64), axis=-1)
        out_p = (2.0 / (200.0 ** 2)) * np.sum(X[..., OUT_BINS].real ** 2 + X[..., OUT_BINS].imag ** 2, axis=-1)
        s2_ew = out_p / (2.0 * len(OUT_BINS) / 200.0)
        med = np.maximum(np.median(s2_ew, axis=(1, 2), keepdims=True), 1e-6)
        healthy = (s2_ew > 0.40 * med) & (s2_ew < 1.85 * med)

        scale = np.sqrt(2.0) / 200.0
        Xl = X[..., LOW_BINS] * scale
        Xh = X[..., HIGH_BINS] * scale
        Fl = np.concatenate([Xl.real, Xl.imag], axis=-1)
        Fh = np.concatenate([Xh.real, Xh.imag], axis=-1)
        Fall = np.concatenate([Fl, Fh], axis=-1)

        N, W, E, F = Fall.shape
        tau = np.linspace(-1.0, 1.0, W, dtype=np.float64)
        B_t = np.stack([np.ones(W), tau, tau ** 2 - 1.0 / 3.0], axis=1)
        K_t = B_t.shape[1]
        Z_est = np.zeros((N, W, 6), dtype=np.float64)

        for n in range(N):
            M = maps[n].astype(np.float64)
            H_mat = np.zeros((K_t * E, K_t * E), dtype=np.float64)
            for w in range(W):
                idx = np.flatnonzero(healthy[n, w])
                if idx.size <= 5:
                    continue
                Qm, _ = np.linalg.qr(M[idx], mode="reduced")
                Pp = np.eye(idx.size) - Qm @ Qm.T
                Yw = Fall[n, w, idx]
                Qw = np.zeros((E, E), dtype=np.float64)
                Qw[np.ix_(idx, idx)] = Pp * (Yw @ Yw.T)
                bt = B_t[w]
                H_mat += np.kron(np.outer(bt, bt), Qw)
            H_mat = 0.5 * (H_mat + H_mat.T)
            _, evecs = np.linalg.eigh(H_mat)
            d_mat = B_t @ evecs[:, 0].reshape(K_t, E)
            if np.mean(d_mat) < 0:
                d_mat = -d_mat
            d_mat = np.clip(d_mat, 1e-3, None)
            u_mat = -np.log(d_mat)
            u_mat -= np.mean(u_mat, axis=1, keepdims=True)
            g = np.exp(np.clip(u_mat, -1.8, 1.8))

            for w in range(W):
                h = healthy[n, w]
                if h.sum() < 5:
                    continue
                A = g[w, h, None] * M[h]
                Wp = np.linalg.pinv(A)
                sl = Wp[:3] @ Fl[n, w, h]
                sh = Wp[:3] @ Fh[n, w, h]
                P_obs = np.concatenate([np.sum(sl ** 2, axis=-1), np.sum(sh ** 2, axis=-1)])
                Z_est[n, w] = np.clip(0.5 * np.log(np.maximum(P_obs, 1e-4)) - np.log(REF), -4.5, 4.5)

        prior = np.clip(np.mean(Z_est[:, [0, 1, 2, 14, 15], :], axis=1), -2.0, 2.0)
        logp = np.full((N, W, 6), 4.0, dtype=np.float32)
        return Z_est[:, None, :, :].astype(np.float32), prior.astype(np.float32), logp
"""

CTRL_STRONG_ALS_DRIFT = PREFIX_TEXT + """    @staticmethod
    def prepare(eeg, maps, calibration):
        \"\"\"Super-strong classical baseline: out-of-band artifact screening + 32-iter Huber-weighted
        alternating least squares with smooth non-periodic polynomial+sinusoidal gain drift +
        GLS 5-source unmixing + noise debiasing + calibration empirical-Bayes temporal posterior.
        Loses accuracy because alternating updates converge poorly under strong field overlap.
        \"\"\"
        import numpy as np
        from itertools import permutations

        BANDS = [8, 9, 10, 11, 12, 18, 19, 20, 21, 22]
        REF = np.array([8.0] * 3 + [5.0] * 3)
        n, w, m, _ = eeg.shape
        a = maps.astype(float)[:, None]
        spec = np.fft.rfft(eeg, axis=-1) * (np.sqrt(2.0) / 200.0)
        band = spec[..., BANDS]
        y = np.stack([band.real, band.imag], axis=-1).reshape(n, w, m, 20).astype(float)
        hf = np.mean(np.abs(spec[..., 55:95]) ** 2, -1) * 10000.0
        floor = np.median(hf, (1, 2), keepdims=True)
        good = (hf > floor * 0.05) & (hf < floor * 3.8)
        variance = floor / 20000.0

        tau = np.linspace(-1.0, 1.0, w)
        B_t = np.stack([np.ones(w), tau, tau ** 2 - 1.0 / 3.0, np.sin(np.pi * tau)], axis=1)
        BtB_inv = np.linalg.pinv(B_t)

        g = np.ones((n, w, m), dtype=float)
        wt = good.astype(float)
        for _ in range(32):
            ga = g[..., None] * a
            wga = wt[..., None] * ga
            inv = np.linalg.solve(ga.swapaxes(-1, -2) @ wga + 1e-6 * np.eye(5), wga.swapaxes(-1, -2))
            s_hat = inv @ y
            pred = a @ s_hat
            num = np.sum(pred * y, axis=-1)
            den = np.sum(pred * pred, axis=-1)
            valid = good & (den > 1e-3) & (num > 0.0)
            g_raw = np.where(valid, np.clip(num / np.maximum(den, 1e-6), 0.25, 3.5), g)
            u_raw = np.log(g_raw)
            # Smooth over time via B_t projection
            coef = np.einsum("kw,nwm->nkm", BtB_inv, u_raw)
            u_sm = np.einsum("wk,nkm->nwm", B_t, coef)
            u_sm -= np.mean(u_sm, axis=2, keepdims=True)
            g = np.exp(np.clip(u_sm, -1.6, 1.6))
            res = y - g[..., None] * pred
            err = np.mean(res ** 2, axis=-1)
            wt = good / (1.0 + err / (8.0 * variance))

        ga = g[..., None] * a
        wga = wt[..., None] * ga
        inv = np.linalg.solve(ga.swapaxes(-1, -2) @ wga + 1e-6 * np.eye(5), wga.swapaxes(-1, -2))
        x = inv @ y
        power = np.sum(x[:, :, :3].reshape(n, w, 3, 2, 10) ** 2, -1)
        noise = 10.0 * variance * np.sum(inv[:, :, :3] ** 2, -1)
        power = power.transpose(0, 1, 3, 2).reshape(n, w, 6)
        noise = np.tile(noise, (1, 1, 2))
        z = 0.5 * np.log(np.maximum(power - noise, 0.25) / REF ** 2)
        var = np.clip(0.0004 + noise / (10.0 * np.maximum(power - noise, 0.5)), 0.0002, 0.6)

        ref = calibration[2].astype(float)
        ref = np.concatenate([ref[:, :, [*idx, *(j + 3 for j in idx)]] for idx in permutations(range(3))])
        examples = ref[:, 3:14].reshape(len(ref), -1)
        mu = examples.mean(0)
        cov = 1.10 * np.cov(examples.T) + 0.0007 * np.eye(66)
        rest = np.r_[:3, 14:16]
        r, rvar = z[:, rest], var[:, rest]
        s = np.median(r, 1)
        for _ in range(3):
            wr = 1.0 / (rvar + 0.16 * (r - s[:, None]) ** 2)
            s = (r * wr).sum(1) / wr.sum(1)
        vs = 1.0 / wr.sum(1)
        scale = np.exp(0.5 * s[:, None])
        obs = ((z[:, 3:14] - s[:, None]) / scale).reshape(len(s), -1)
        v = (var[:, 3:14] / scale ** 2).reshape(len(s), -1)
        eye = np.eye(66)
        col = np.tile(np.eye(6), (11, 1))
        offset = (col * (vs / scale[:, 0] ** 2)[:, None]) @ col.T
        for _ in range(2):
            system = cov + offset + eye * v[..., None]
            alpha = np.linalg.solve(system, (obs - mu)[..., None])
            content = mu + (cov @ alpha)[..., 0]
            v = v + 0.05 * (obs - content) ** 2
        style = s + vs / scale[:, 0] * (col.T @ alpha)[..., 0]
        clean = np.broadcast_to(style[:, None], z.shape).copy()
        clean[:, 3:14] += content.reshape(len(s), 11, 6) * np.exp(0.5 * style[:, None])
        clean[:, 1:] += 0.085 * np.diff(clean, axis=1)
        logp = np.log(np.clip(1.0 / (0.007 + var * 0.09), 65.0, 150.0))
        return np.clip(clean[:, None], -5.0, 5.0).astype(np.float32), np.clip(style, -2.0, 2.0).astype(np.float32), logp.astype(np.float32)
"""


def run_control(name: str, model_code: str | None) -> dict:
    CTRL_DIR.mkdir(parents=True, exist_ok=True)
    log_dir = CTRL_DIR / f"logs_{name}"
    log_dir.mkdir(parents=True, exist_ok=True)
    for f in log_dir.glob("*"):
        f.unlink()

    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier:rw",
    ]
    if model_code is not None:
        mpath = CTRL_DIR / f"model_{name}.py"
        mpath.write_text(model_code, encoding="utf-8")
        cmd.extend(["-v", f"{mpath}:/workspace/model.py:ro"])
    cmd.extend([DOCKER_IMAGE, "bash", "/tests/test.sh"])

    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    results = json.loads((log_dir / "results.json").read_text(encoding="utf-8"))
    reward = float((log_dir / "reward.txt").read_text(encoding="utf-8").strip())
    print(f"[{name}] reward={reward:.1f} pass={results['counts']['pass']}/{results['counts']['total']} "
          f"time={results.get('runtime', {}).get('total_prepare_sec', 0)}s", flush=True)
    if results.get("metrics"):
        for k, v in results["metrics"].items():
            print(f"   {k:15s}: mean={v['mean']:.5f} (ceil {v['mean_ceiling']:.5f}, hr={v['mean_headroom_pct']:+.1f}%) | "
                  f"max={v['max']:.5f} ({v['max_cohort']}, ceil {v['single_ceiling']:.5f}, hr={v['single_headroom_pct']:+.1f}%)",
                  flush=True)
    else:
        failed = [c for c in results["cases"] if not c["passed"]]
        for c in failed[:4]:
            print(f"   FAIL {c['name']}: {c['detail']}", flush=True)
    return {"name": name, "reward": reward, "results": results}


def main():
    controls = [
        ("1_nop", None),
        ("2_standalone_bypass", CTRL_BYPASS),
        ("3_decoupled_cortical_only", CTRL_DECOUPLED),
        ("4_strong_competent_static_gain", CTRL_STRONG_COMPETENT),
        ("5_drift_no_debias_const_logp", CTRL_NO_DEBIAS_CONST_LOGP),
        ("6_strong_als_drifting_gain", CTRL_STRONG_ALS_DRIFT),
    ]
    summary = []
    for name, code in controls:
        summary.append(run_control(name, code))
    (CTRL_DIR / "controls_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
