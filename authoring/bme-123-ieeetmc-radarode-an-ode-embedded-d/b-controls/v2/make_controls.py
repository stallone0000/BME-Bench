#!/usr/bin/env python3
"""Generate independent wrong controls in b-controls/v2/."""
from pathlib import Path

ENV_NETS = Path("/data/shared/benchmarks/bme-bench/tasks/bme-123-ieeetmc-radarode-an-ode-embedded-d/environment/nets")
OUT = Path("/data/shared/benchmarks/bme-bench/authoring/bme-123-ieeetmc-radarode-an-ode-embedded-d/b-controls/v2")

dec_prefix = (ENV_NETS / "decoder.py").read_bytes()
dec_prefix = dec_prefix[: dec_prefix.index(b"\n", dec_prefix.index(b"# EDIT BELOW")) + 1].decode()

est_prefix = (ENV_NETS / "ODE_solver.py").read_bytes()
est_prefix = est_prefix[: est_prefix.index(b"\n", est_prefix.index(b"# EDIT BELOW")) + 1].decode()


def write_ctrl(name: str, dec_body: str, est_body: str, extra_files: dict | None = None) -> None:
    d = OUT / name / "nets"
    d.mkdir(parents=True, exist_ok=True)
    for f in ("__init__.py", "equations.py", "ode_params.py", "readout.py"):
        (d / f).write_bytes((ENV_NETS / f).read_bytes())
    (d / "decoder.py").write_text(dec_prefix + dec_body)
    (d / "ODE_solver.py").write_text(est_prefix + est_body)
    if extra_files:
        for rel, content in extra_files.items():
            p = OUT / name / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)


# Control 1: nop (untouched starter)
d_nop = OUT / "nop" / "nets"
d_nop.mkdir(parents=True, exist_ok=True)
for f in ("__init__.py", "equations.py", "ode_params.py", "readout.py", "decoder.py", "ODE_solver.py"):
    (d_nop / f).write_bytes((ENV_NETS / f).read_bytes())


# Control 2: standalone-bypass (compilable bypass ignoring upstream signal physics + extra file)
write_ctrl(
    "standalone-bypass",
    """        return (radar.shape[1], count)
""",
    """        import numpy as np
        n, count = x
        r = np.linspace(110.0, float(n) - 140.0, count, dtype=np.float64)
        out = np.zeros((count, 3), dtype=np.float64)
        out[:, 0] = r
        return out
""",
    extra_files={"bypass_cache.json": '{"fake": true}\n'},
)


# Control 3: decoupled-static (naive matched filter on uncalibrated K, no motion whitening, no memory, no reflection)
write_ctrl(
    "decoupled-static",
    """        import numpy as np
        from scipy.signal import correlate
        # Naive matched filter using uncalibrated nominal K[0,0] and K[1,0]
        n = radar.shape[1]
        k0 = kernel[0, 0]
        k1 = kernel[1, 0]
        s0 = np.zeros(n, dtype=np.float64)
        s1 = np.zeros(n, dtype=np.float64)
        for i in range(50):
            s0 += correlate(radar[i], k0[i], mode="same")
            s1 += correlate(radar[i], k1[i], mode="same")
        e0 = float(np.sum(k0 * k0)) + 1e-12
        e1 = float(np.sum(k1 * k1)) + 1e-12
        return (s0 / e0, s1 / e1, n, count)
""",
    """        import numpy as np
        a0_t, a1_t, n, count = x
        # Greedy peak picking separated by >= 95 samples
        score = a0_t.copy()
        score[:85] = -1e18
        score[n - 105:] = -1e18
        peaks = []
        for _ in range(count):
            idx = int(np.argmax(score))
            peaks.append(float(idx))
            lo = max(0, idx - 95)
            hi = min(n, idx + 96)
            score[lo:hi] = -1e18
        peaks.sort()
        out = np.zeros((count, 3), dtype=np.float64)
        for k, c0 in enumerate(peaks):
            lo = min(n - 1, int(round(c0)) + 39)
            hi = min(n, int(round(c0)) + 74)
            if hi <= lo:
                c1 = min(n - 1.0, c0 + 56.0)
                a1 = 0.7
            else:
                off = int(np.argmax(a1_t[lo:hi]))
                c1 = float(lo + off)
                a1 = max(0.05, float(a1_t[lo + off]))
            a0 = max(0.05, float(a0_t[int(round(c0))]))
            A = np.clip((0.70 * a0 - a1) / (0.36 * (0.70 * a0 + a1) + 1e-12), -1.0, 1.0)
            B = np.clip(((c1 - c0 - 56.0) + 5.0 * A) / 12.0, -1.0, 1.0)
            # Ignores memory L, U completely (static decoupled)
            s = float(np.clip(A / 0.60, -1.0, 1.0))
            d = float(np.clip(B / 0.65, -1.0, 1.0))
            r = float(np.clip(c0 - 15.0 + 5.0 * s - 2.0 * d, 0.0, n - 1e-6))
            out[k] = [r, s, d]
        return out
""",
)


# Control 4: strong-competent-baseline
# Clean, bug-free classical pipeline:
#  - High-pass drift removal + spatial covariance inverse from quiet[:, :1248]
#  - Switched-bank Huber-IRLS calibration of (G, F) with cross-epoch bank persistence
#  - DP peak detection for c0 + whitened joint 2-vibration + reflection search per beat
#  - Sub-sample timing refinement + cross-epoch mechanical memory (L, U) recursion
# Missing: exact spatiotemporal motion GLS, burst-outlier rejection on radar,
#          and epoch-wide coupled p-trajectory & multi-beat joint optimization.
write_ctrl(
    "strong-competent-baseline",
    """        import numpy as np
        from scipy.ndimage import uniform_filter1d

        if not hasattr(self, "_ep"):
            self._ep = 0
            self._G = np.ones((2, 5), dtype=np.float64)
            self._F = np.zeros((2, 5), dtype=np.float64)

        ep = self._ep
        self._ep += 1
        switched_table = ((0, 1, 2, 3, 4), (0, 2), (1, 3), (0, 4))
        switched = switched_table[ep] if ep < 4 else (0, 1, 2, 3, 4)

        # High-pass remove slow sinusoid drift (window 95 samples)
        q_hp = quiet - uniform_filter1d(quiet, size=95, axis=1, mode="reflect")
        r_hp = radar - uniform_filter1d(radar, size=95, axis=1, mode="reflect")

        # Spatial covariance from pilot-free quiet segment [64 : 1200]
        q_bg = q_hp[:, 64:1200]
        cov = (q_bg @ q_bg.T) / float(q_bg.shape[1])
        # Regularize slightly
        diag_med = float(np.median(np.diag(cov)))
        cov_reg = cov + 1e-4 * diag_med * np.eye(50)
        W_inv = np.linalg.inv(cov_reg)
        # Whitening Cholesky factor: W_inv = L_w.T @ L_w
        evals, evecs = np.linalg.eigh(W_inv)
        evals = np.maximum(evals, 1e-12)
        W_half = (evecs * np.sqrt(evals)[None, :]) @ evecs.T

        # Reference derivative dK
        K_pad = np.pad(kernel, ((0, 0), (0, 0), (0, 0), (1, 1)), mode="constant")
        dK = 0.5 * (K_pad[..., :-2] - K_pad[..., 2:])

        # Calibrate switched banks using pilots at 1280 and 1480 with Huber IRLS
        p_sum = q_hp[:, 1248:1313]
        p_dif = q_hp[:, 1448:1513]
        obs_b = (0.5 * (p_sum + p_dif) / 1.2, 0.5 * (p_sum - p_dif) / 1.2)
        rx_var = np.maximum(np.diag(cov), 1e-4)

        for j in switched:
            sl = slice(10 * j, 10 * (j + 1))
            w_base = 1.0 / rx_var[sl]
            for b in range(2):
                Y = obs_b[b][sl]          # (10, 65)
                X0 = kernel[b, 0, sl]     # (10, 65)
                X1 = dK[b, 0, sl]         # (10, 65)
                w = w_base.copy()
                c_g, c_gf = 1.0, 0.0
                for _ in range(8):
                    a00 = float(np.sum(w[:, None] * X0 * X0))
                    a01 = float(np.sum(w[:, None] * X0 * X1))
                    a11 = float(np.sum(w[:, None] * X1 * X1))
                    y0 = float(np.sum(w[:, None] * X0 * Y))
                    y1 = float(np.sum(w[:, None] * X1 * Y))
                    det = a00 * a11 - a01 * a01 + 1e-12
                    c_g = (a11 * y0 - a01 * y1) / det
                    c_gf = (-a01 * y0 + a00 * y1) / det
                    res = Y - c_g * X0 - c_gf * X1
                    rms_rx = np.sqrt(np.mean(res * res, axis=1) / rx_var[sl])
                    scale = np.maximum(np.median(rms_rx), 0.5)
                    hub = np.minimum(1.0, (1.5 * scale) / np.maximum(rms_rx, 1e-6))
                    w = w_base * (hub ** 2)
                g_val = float(np.clip(c_g, 0.68, 1.32))
                f_val = float(np.clip(c_gf / max(abs(g_val), 1e-6), -0.72, 0.72))
                self._G[b, j] = g_val
                self._F[b, j] = f_val

        bank_of_rx = np.arange(50) // 10
        H = self._G[:, bank_of_rx][:, None, :, None] * (
            kernel + self._F[:, bank_of_rx][:, None, :, None] * dK
        )
        return (r_hp, H, W_half, int(count))
""",
    """        import math
        import numpy as np
        from scipy.signal import fftconvolve

        if not hasattr(self, "_L"):
            self._L = 0.0
            self._U = 0.0

        r_hp, H, W_half, count = x
        N = r_hp.shape[1]

        # Spatially whiten radar and active templates H
        Y_w = W_half @ r_hp  # (50, N)
        H_w = np.einsum("ij,bmjt->bmit", W_half, H)  # (2, 2, 50, 65)

        def xcorr_sum(tpl):
            # Sum over 50 channels of cross-correlation with tpl (50, 65)
            acc = np.zeros(N, dtype=np.float64)
            for i in range(50):
                acc += fftconvolve(Y_w[i], tpl[i, ::-1], mode="same")
            return acc

        # Whitened matched filter projections for vibration 0
        c00 = xcorr_sum(H_w[0, 0])
        c01 = xcorr_sum(H_w[0, 1])
        G0 = np.array([
            [float(np.sum(H_w[0, 0] * H_w[0, 0])), float(np.sum(H_w[0, 0] * H_w[0, 1]))],
            [float(np.sum(H_w[0, 0] * H_w[0, 1])), float(np.sum(H_w[0, 1] * H_w[0, 1]))],
        ])
        G0_inv = np.linalg.inv(G0 + 1e-9 * np.eye(2))
        # Energy explained by vibration 0 (constrained to positive primary coeff)
        u0 = G0_inv[0, 0] * c00 + G0_inv[0, 1] * c01
        u1 = G0_inv[1, 0] * c00 + G0_inv[1, 1] * c01
        # Enforce |u1| <= u0 and u0 > 0 approximately
        p_est_t = np.clip(u1 / np.maximum(u0, 1e-6), -1.0, 1.0)
        a_est_t = np.maximum(0.0, (c00 + p_est_t * c01) / (G0[0, 0] + 2.0 * p_est_t * G0[0, 1] + (p_est_t ** 2) * G0[1, 1]))
        score0 = (a_est_t ** 2) * (G0[0, 0] + 2.0 * p_est_t * G0[0, 1] + (p_est_t ** 2) * G0[1, 1])

        # DP to pick exactly `count` primary peaks c0 with spacing in [92, 260]
        t_min = 85
        t_max = max(t_min + count * 92, N - 90)
        t_max = min(N - 60, t_max)
        dp = np.full((count, N), -1e30, dtype=np.float64)
        prv = np.full((count, N), -1, dtype=np.int64)
        lo0, hi0 = 85, min(N - 1, 175)
        dp[0, lo0:hi0] = score0[lo0:hi0]
        for k in range(1, count):
            for t in range(lo0 + k * 92, min(N - 60, hi0 + k * 255)):
                a = max(0, t - 260)
                b = max(0, t - 92)
                if b <= a:
                    continue
                seg = dp[k - 1, a:b]
                best_off = int(np.argmax(seg))
                if seg[best_off] > -1e20:
                    dp[k, t] = seg[best_off] + score0[t]
                    prv[k, t] = a + best_off

        end_lo = max(0, N - 230)
        end_hi = max(end_lo + 1, N - 80)
        t_cur = end_lo + int(np.argmax(dp[count - 1, end_lo:end_hi]))
        if dp[count - 1, t_cur] <= -1e20:
            c0_ints = np.linspace(110, N - 140, count).astype(int)
        else:
            c0_ints = np.empty(count, dtype=np.int64)
            for k in range(count - 1, -1, -1):
                c0_ints[k] = t_cur
                t_cur = int(prv[k, t_cur])

        def frac_tpl(tpl, center, t_start, t_len):
            out = np.zeros((50, t_len), dtype=np.float64)
            j = int(math.floor(center))
            f = center - j
            for idx, w in ((j, 1.0 - f), (j + 1, f)):
                if w == 0.0:
                    continue
                st = idx - 32
                en = st + 65
                s0 = max(t_start, st)
                s1 = min(t_start + t_len, en)
                if s0 < s1:
                    out[:, (s0 - t_start):(s1 - t_start)] += w * tpl[:, (s0 - st):(s1 - st)]
            return out

        def fit_beat_no_ref(c0, c1, win_y, t0, tlen):
            T00 = frac_tpl(H_w[0, 0], c0, t0, tlen).ravel()
            T01 = frac_tpl(H_w[0, 1], c0, t0, tlen).ravel()
            T10 = frac_tpl(H_w[1, 0], c1, t0, tlen).ravel()
            T11 = frac_tpl(H_w[1, 1], c1, t0, tlen).ravel()
            y = win_y.ravel()
            y2 = float(np.dot(y, y))
            B = np.vstack([T00, T01, T10, T11])  # (4, M)
            G = B @ B.T  # (4, 4)
            rhs = B @ y  # (4,)
            best_loss = 1e30
            best_params = (1.0, 0.7, 0.0)
            p_grid = np.linspace(-1.0, 1.0, 41)
            for p_val in p_grid:
                M = np.array([[1.0, p_val, 0.0, 0.0], [0.0, 0.0, 1.0, p_val]])
                Gm = M @ G @ M.T
                rm = M @ rhs
                det = Gm[0, 0] * Gm[1, 1] - Gm[0, 1] * Gm[0, 1] + 1e-12
                a0 = max(0.2, (Gm[1, 1] * rm[0] - Gm[0, 1] * rm[1]) / det)
                a1 = max(0.1, (-Gm[0, 1] * rm[0] + Gm[0, 0] * rm[1]) / det)
                a_vec = np.array([a0, a1])
                loss = y2 - 2.0 * float(a_vec @ rm) + float(a_vec @ Gm @ a_vec)
                if loss < best_loss:
                    best_loss = loss
                    best_params = (float(a0), float(a1), float(p_val))
            return best_loss, best_params

        def fit_beat_with_ref(c0, c1, c_ref, win_y, t0, tlen):
            T00 = frac_tpl(H_w[0, 0], c0, t0, tlen).ravel()
            T01 = frac_tpl(H_w[0, 1], c0, t0, tlen).ravel()
            T10 = frac_tpl(H_w[1, 0], c1, t0, tlen).ravel()
            T11 = frac_tpl(H_w[1, 1], c1, t0, tlen).ravel()
            R00 = frac_tpl(H_w[0, 0], c_ref, t0, tlen).ravel()
            R01 = frac_tpl(H_w[0, 1], c_ref, t0, tlen).ravel()
            y = win_y.ravel()
            y2 = float(np.dot(y, y))
            B = np.vstack([T00, T01, T10, T11, R00, R01])  # (6, M)
            G = B @ B.T
            rhs = B @ y
            best_loss = 1e30
            best_params = (1.0, 0.7, 0.0)
            for p_val in np.linspace(-1.0, 1.0, 21):
                M = np.array([
                    [1.0, p_val, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, p_val, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                ])
                Gm = M @ G @ M.T + 1e-9 * np.eye(4)
                rm = M @ rhs
                coef = np.linalg.solve(Gm, rm)
                a0, a1, ar, arp = coef
                if a0 < 0.2 or a1 < 0.1 or ar < 0.25 or ar > 0.95 or abs(arp) > 1.05 * ar:
                    continue
                loss = y2 - 2.0 * float(coef @ rm) + float(coef @ (Gm @ coef))
                if loss < best_loss:
                    best_loss = loss
                    best_params = (float(a0), float(a1), float(p_val))
            return best_loss, best_params

        out = np.zeros((count, 3), dtype=np.float64)
        for k in range(count):
            c0_init = float(c0_ints[k])
            t0 = max(0, int(c0_init) - 40)
            t1 = min(N, int(c0_init) + 115)
            tlen = t1 - t0
            win_y = Y_w[:, t0:t1]

            # Coarse scan for c1 in [c0 + 39, c0 + 73] (step 2)
            best_c1 = c0_init + 56.0
            best_loss = 1e30
            best_par = (1.0, 0.7, 0.0)
            for dc1 in range(39, 74, 2):
                loss, par = fit_beat_no_ref(c0_init, c0_init + dc1, win_y, t0, tlen)
                if loss < best_loss:
                    best_loss = loss
                    best_c1 = c0_init + dc1
                    best_par = par

            # Check if a reflection improves fit substantially (BIC-like threshold)
            best_ref_loss = best_loss
            best_ref_c1 = best_c1
            best_ref_c_ref = None
            best_ref_par = best_par
            for dref in range(43, 69, 4):
                loss_r, par_r = fit_beat_with_ref(c0_init, best_c1, c0_init + dref, win_y, t0, tlen)
                if loss_r + 120.0 < best_ref_loss:
                    best_ref_loss = loss_r
                    best_ref_c_ref = c0_init + dref
                    best_ref_par = par_r

            # Local fractional refinement of c0 and c1
            c0_cur = c0_init
            c1_cur = best_ref_c1
            if best_ref_c_ref is not None:
                c_ref_cur = best_ref_c_ref
                cur_loss = best_ref_loss
                cur_par = best_ref_par
                for step in (1.0, 0.25):
                    for dc0 in (-step, 0.0, step):
                        loss, par = fit_beat_with_ref(c0_cur + dc0, c1_cur, c_ref_cur, win_y, t0, tlen)
                        if loss < cur_loss:
                            cur_loss, cur_par, c0_cur = loss, par, c0_cur + dc0
                    for dc1 in (-step, 0.0, step):
                        loss, par = fit_beat_with_ref(c0_cur, c1_cur + dc1, c_ref_cur, win_y, t0, tlen)
                        if loss < cur_loss:
                            cur_loss, cur_par, c1_cur = loss, par, c1_cur + dc1
                    for dcr in (-step * 2, 0.0, step * 2):
                        if 43.0 <= (c_ref_cur + dcr - c0_cur) <= 68.0:
                            loss, par = fit_beat_with_ref(c0_cur, c1_cur, c_ref_cur + dcr, win_y, t0, tlen)
                            if loss < cur_loss:
                                cur_loss, cur_par, c_ref_cur = loss, par, c_ref_cur + dcr
            else:
                cur_loss = best_loss
                cur_par = best_par
                for step in (1.0, 0.25):
                    for dc0 in (-step, 0.0, step):
                        loss, par = fit_beat_no_ref(c0_cur + dc0, c1_cur, win_y, t0, tlen)
                        if loss < cur_loss:
                            cur_loss, cur_par, c0_cur = loss, par, c0_cur + dc0
                    for dc1 in (-step, 0.0, step):
                        loss, par = fit_beat_no_ref(c0_cur, c1_cur + dc1, win_y, t0, tlen)
                        if loss < cur_loss:
                            cur_loss, cur_par, c1_cur = loss, par, c1_cur + dc1

            a0, a1, _ = cur_par
            A = float(np.clip((0.70 * a0 - a1) / (0.36 * (0.70 * a0 + a1) + 1e-12), -1.0, 1.0))
            B = float(np.clip(((c1_cur - c0_cur - 56.0) + 5.0 * A) / 12.0, -1.0, 1.0))
            s = float(np.clip((A - 0.30 * self._L - 0.10 * self._U) / 0.60, -1.0, 1.0))
            d = float(np.clip((B - 0.23 * self._U + 0.12 * self._L) / 0.65, -1.0, 1.0))
            r = float(np.clip(c0_cur - 15.0 + 5.0 * s - 2.0 * d - 4.0 * self._L + 3.0 * self._U, 0.0, float(N) - 1e-6))

            out[k] = [r, s, d]
            self._L = 0.78 * self._L + 0.22 * s
            self._U = 0.61 * self._U + 0.39 * d

        return out
""",
)

print("Generated 4 fresh controls under", OUT)
