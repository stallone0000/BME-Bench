"""Independent Role B Round-2 Wrong-Control Suite & Runner.

Tests >= 4 distinct wrong controls against the frozen hidden verifier in /tests/:
1. nop                        (untouched starter workspace)
2. standalone_bypass          (modified immutable module / precomputed bypass)
3. decoupled_static           (no calibration/drift, no reflection handling, memoryless L=U=rho=0)
4. r1_winning_strategy        (Round-1 strategy: pilot bank switching + whitening + reflection pairing + memory, no drift)
5. strong_competent_baseline  (competent 2-step solver: whitening + pilot switching + 2-step drift + greedy reflection + memory)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-123-ieeetmc-radarode-an-ode-embedded-d")
ENV_NETS = TASK_DIR / "environment" / "nets"
TESTS_DIR = TASK_DIR / "tests"
OUT_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-123-ieeetmc-radarode-an-ode-embedded-d/b-controls/r2_results")
DOCKER_IMAGE = "bmebench-b-bme-123-ieeetmc-radarode-an-ode-embedded-d:verify"


def _prefix(name: str) -> str:
    raw = (ENV_NETS / name).read_text(encoding="utf-8")
    idx = raw.index("# EDIT BELOW")
    end = raw.index("\n", idx) + 1
    return raw[:end]


# ---------------------------------------------------------------------------
# Control 3: decoupled_static (no bank calibration/drift, memoryless inversion)
# ---------------------------------------------------------------------------
CTRL3_DECODER = _prefix("decoder.py") + r'''
        import numpy as np
        from scipy.signal import find_peaks

        radar = np.asarray(radar, dtype=np.float64)
        kernel = np.asarray(kernel, dtype=np.float64)
        n = radar.shape[1]

        # Simple matched filter with raw kernel[0, 0] and kernel[1, 0], ignoring switching/drift/memory
        k0 = kernel[0, 0]  # (50, 65)
        k1 = kernel[1, 0]
        k0_norm = np.sum(k0 * k0) + 1e-12
        k1_norm = np.sum(k1 * k1) + 1e-12

        # FFT cross-correlation across all 50 channels
        nfft = 1 << int(np.ceil(np.log2(n + 65)))
        fr = np.fft.rfft(radar, n=nfft, axis=1)
        s0 = np.fft.irfft(np.sum(fr * np.conj(np.fft.rfft(k0, n=nfft, axis=1)), axis=0), n=nfft)
        s1 = np.fft.irfft(np.sum(fr * np.conj(np.fft.rfft(k1, n=nfft, axis=1)), axis=0), n=nfft)
        # Lag 32 alignment
        e0 = np.roll(s0, -32)[:n] / k0_norm
        e1 = np.roll(s1, -32)[:n] / k1_norm

        # Score peaks of |e0| with minimum spacing 100
        score = np.abs(e0)
        score[:90] = 0.0
        score[max(90, n - 125):] = 0.0
        peaks, _ = find_peaks(score, distance=100)
        if len(peaks) >= count:
            top = peaks[np.argsort(score[peaks])[-count:]]
            c0_list = np.sort(top).astype(np.float64)
        else:
            c0_list = np.linspace(112.0, n - 142.0, count)

        c1_list = np.empty(count, dtype=np.float64)
        a0_list = np.empty(count, dtype=np.float64)
        a1_list = np.empty(count, dtype=np.float64)
        for i, c0 in enumerate(c0_list):
            idx0 = int(round(c0))
            a0_list[i] = max(0.2, abs(e0[np.clip(idx0, 0, n - 1)]))
            lo = min(n - 1, idx0 + 35)
            hi = min(n, idx0 + 78)
            if hi > lo:
                off = int(np.argmax(np.abs(e1[lo:hi])))
                c1_list[i] = float(lo + off)
                a1_list[i] = max(0.1, abs(e1[lo + off]))
            else:
                c1_list[i] = min(n - 1.0, c0 + 55.0)
                a1_list[i] = 0.7 * a0_list[i]

        return {"c0": c0_list, "c1": c1_list, "a0": a0_list, "a1": a1_list, "n": n, "count": count}
'''

CTRL3_ESTIMATOR = _prefix("ODE_solver.py") + r'''
        import numpy as np

        c0 = x["c0"]
        c1 = x["c1"]
        a0 = x["a0"]
        a1 = x["a1"]
        n = int(x["n"])
        count = int(x["count"])

        # Memoryless myopic inversion (ignores L, U, rho completely)
        ratio = np.clip(a1 / np.maximum(a0, 1e-6), 0.25, 1.4)
        # a1 / a0 approx 0.7 * (1 - 0.35 A) / (1 + 0.35 A)
        A = np.clip((0.7 - ratio) / (0.35 * (0.7 + ratio)), -0.8, 0.8)
        s = np.clip(A / 0.56, -1.0, 1.0)
        B = np.clip(((c1 - c0) - 55.0 + 5.2 * A) / (12.5 + 1.8 * A), -0.8, 0.8)
        d = np.clip(B / 0.60, -1.0, 1.0)
        r = np.clip(c0 - 16.0 + 5.2 * s - 2.4 * d, 0.0, n - 1e-3)

        # Enforce >= 92 sample separation
        for i in range(1, count):
            if r[i] < r[i - 1] + 92.0:
                r[i] = min(n - 1e-3, r[i - 1] + 92.0)

        out = np.column_stack((r, s, d)).astype(np.float64)
        return out
'''


# ---------------------------------------------------------------------------
# Shared clean estimator with FULL mechanical memory inversion (used by Ctrl 4 & Ctrl 5)
# ---------------------------------------------------------------------------
MEMORY_ESTIMATOR = _prefix("ODE_solver.py") + r'''
        import math
        import numpy as np

        c0_arr = np.asarray(x["c0"], dtype=np.float64)
        c1_arr = np.asarray(x["c1"], dtype=np.float64)
        a0_arr = np.asarray(x["a0"], dtype=np.float64)
        a1_arr = np.asarray(x["a1"], dtype=np.float64)
        n = int(x["n"])
        count = int(x["count"])

        if not hasattr(self, "_mem_init"):
            self._mem_init = True
            self._l_post = 0.0
            self._u_post = 0.0
            self._prev_r_glob = None
            self._clock_offset = 0.0

        out = np.empty((count, 3), dtype=np.float64)
        for k in range(count):
            c0 = float(c0_arr[k])
            c1 = float(c1_arr[k])
            a0 = max(float(a0_arr[k]), 1e-3)
            a1 = max(float(a1_arr[k]), 1e-3)
            dc = c1 - c0
            ratio = a1 / a0  # = 0.7 * (1 - 0.35 A + 0.05 B) / (1 + 0.35 A + 0.06 A^2)

            # Solve (A, B) from (dc, ratio) via damped Newton iterations
            A = 0.0
            B = 0.0
            for _ in range(10):
                f1 = 55.0 + 12.5 * B - 5.2 * A + 1.8 * A * B - dc
                denom = 1.0 + 0.35 * A + 0.06 * A * A
                num = 0.70 * (1.0 - 0.35 * A + 0.05 * B)
                f2 = num - ratio * denom
                j11 = -5.2 + 1.8 * B
                j12 = 12.5 + 1.8 * A
                j21 = -0.245 - ratio * (0.35 + 0.12 * A)
                j22 = 0.035
                det = j11 * j22 - j12 * j21
                if abs(det) < 1e-12:
                    break
                dA = (j22 * f1 - j12 * f2) / det
                dB = (-j21 * f1 + j11 * f2) / det
                A = float(np.clip(A - dA, -1.2, 1.2))
                B = float(np.clip(B - dB, -1.2, 1.2))

            # Fixed-point solve for (r, s, d) coupled with pre-beat memory (L, U, rho)
            r_loc = c0 - 16.0
            s_val = 0.0
            d_val = 0.0
            l_pre = 0.0
            u_pre = 0.0
            rho = 0.0
            for _ in range(8):
                if self._prev_r_glob is None:
                    l_pre = 0.0
                    u_pre = 0.0
                    rho = 0.0
                else:
                    delta = (self._clock_offset + r_loc) - self._prev_r_glob
                    delta = max(delta, 90.0)
                    l_pre = math.exp(-delta / 580.0) * self._l_post
                    u_pre = math.exp(-delta / 310.0) * self._u_post
                    rho = float(np.clip((160.0 - delta) / 55.0, -1.5, 1.5))

                denom_s = 0.56 - 0.09 * l_pre
                s_val = float(np.clip((A - 0.28 * l_pre - 0.11 * u_pre - 0.06 * rho) / denom_s, -1.0, 1.0))
                denom_d = 0.60 + 0.08 * u_pre
                d_val = float(np.clip((B - 0.24 * u_pre + 0.14 * l_pre + 0.11 * rho) / denom_d, -1.0, 1.0))
                r_loc = c0 - (16.0 - 5.2 * s_val + 2.4 * d_val + 4.5 * l_pre - 3.2 * u_pre - 1.8 * rho + 1.2 * s_val * l_pre)
                r_loc = float(np.clip(r_loc, 0.0, n - 1e-4))
                if self._prev_r_glob is not None:
                    min_loc = (self._prev_r_glob + 90.5) - self._clock_offset
                    if r_loc < min_loc:
                        r_loc = float(np.clip(min_loc, 0.0, n - 1e-4))

            # Update persistent post-beat mechanical memory
            self._l_post = l_pre + 0.44 * s_val + 0.09 * s_val * u_pre - 0.12 * (l_pre ** 3)
            self._u_post = u_pre + 0.56 * d_val - 0.10 * s_val * l_pre - 0.14 * (u_pre ** 3)
            self._prev_r_glob = self._clock_offset + r_loc

            out[k, 0] = r_loc
            out[k, 1] = s_val
            out[k, 2] = d_val

        self._clock_offset += float(n)
        return out
'''


# ---------------------------------------------------------------------------
# Control 4: r1_winning_strategy (Round-1 solver: pilot bank switching + spatial
# whitening + dual-vibration reflection pairing + memory, NO intra-epoch drift!)
# ---------------------------------------------------------------------------
CTRL4_DECODER = _prefix("decoder.py") + r'''
        import numpy as np
        from scipy.optimize import minimize

        radar = np.asarray(radar, dtype=np.float64)
        quiet = np.asarray(quiet, dtype=np.float64)
        kernel = np.asarray(kernel, dtype=np.float64)
        n = radar.shape[1]

        if not hasattr(self, "_ep"):
            self._ep = 0
            self._fk = np.fft.rfft(kernel, n=128, axis=-1)
            self._omega_k = 2.0 * np.pi * np.arange(65, dtype=np.float64) / 128.0
            self._g = np.ones((2, 5), dtype=np.float64)
            self._tau = np.zeros((2, 5), dtype=np.float64)
            self._phi = np.zeros((2, 5), dtype=np.float64)

        ep = self._ep
        self._ep += 1

        # 1. Estimate spatial precision matrix from pre-pilot quiet background (0..1200)
        q_bg = quiet[:, :1200]
        q_bg = q_bg - q_bg.mean(axis=1, keepdims=True)
        cov_q = (q_bg @ q_bg.T) / q_bg.shape[1]
        # Shrink slightly for stability
        cov_q = cov_q + 0.05 * np.eye(50)
        prec = np.linalg.inv(cov_q)
        w_diag = np.diag(prec)

        # 2. Extract pilot sum/diff windows: 1248:1313 -> 1.2*(H0+H1), 1448:1513 -> 1.2*(H0-H1)
        p_sum = quiet[:, 1248:1313]
        p_dif = quiet[:, 1448:1513]
        y_vib = np.stack(((p_sum + p_dif) / 2.4, (p_sum - p_dif) / 2.4), axis=0)  # (2, 50, 65)
        y_vib[:, :, 0] = 0.0
        y_vib[:, :, -1] = 0.0

        def bank_h(b, j, g_val, tau_val, phi_val):
            sl = slice(j * 10, (j + 1) * 10)
            M = np.empty(65, dtype=np.complex128)
            M[0] = np.cos(phi_val)
            M[1:64] = np.exp(1j * (phi_val - self._omega_k[1:64] * tau_val))
            M[64] = np.cos(phi_val - np.pi * tau_val)
            h = g_val * np.fft.irfft(self._fk[b, 0, sl, :] * M[None, :], n=128, axis=-1)[:, :65]
            h[:, 0] = 0.0
            h[:, -1] = 0.0
            return h

        # Robust bank-switching detection via energy on quiet pilots (whitened by quiet variance)
        if ep == 0:
            switched = [0, 1, 2, 3, 4]
        else:
            scores = []
            for j in range(5):
                sl = slice(j * 10, (j + 1) * 10)
                # Use median channel correlation energy across the 10 receivers to resist pilot outliers
                ch_e = np.sum(y_vib[:, sl, :] ** 2, axis=(0, 2)) * w_diag[sl]
                scores.append(float(np.median(ch_e)))
            switched = sorted(int(j) for j in np.argsort(scores)[-2:])

        # Fit (G, tau, phi) per vibration and switched bank using Huber loss across the 10 channels
        for j in switched:
            sl = slice(j * 10, (j + 1) * 10)
            ch_w = w_diag[sl]
            for b in range(2):
                obs = y_vib[b, sl, :]
                # Coarse grid search over tau in [-2.4, 2.4] and phi in [-1.2, 1.2]
                best_loss = 1e30
                best_p = (1.0, 0.0, 0.0)
                for tau_g in np.linspace(-2.2, 2.2, 19):
                    for phi_g in (-0.9, -0.3, 0.3, 0.9):
                        h1 = bank_h(b, j, 1.0, tau_g, phi_g)
                        # Optimal g per robust median ratio
                        num = np.sum(obs * h1 * ch_w[:, None])
                        den = np.sum(h1 * h1 * ch_w[:, None]) + 1e-12
                        g_est = float(np.clip(num / den, 0.55, 1.45))
                        res = obs - g_est * h1
                        # Trimmed channel MSE (drop worst 3 outlier channels per bank)
                        ch_err = np.sort(np.sum(res * res, axis=1) * ch_w)[:7]
                        loss = float(np.sum(ch_err))
                        if loss < best_loss:
                            best_loss = loss
                            best_p = (g_est, float(tau_g), float(phi_g))

                def obj(params):
                    g_v, t_v, p_v = params
                    h = bank_h(b, j, g_v, t_v, p_v)
                    res = obs - h
                    # Pseudo-Huber per channel
                    e = np.sum(res * res, axis=1) * ch_w
                    return float(np.sum(np.sqrt(1.0 + e / 25.0) - 1.0))

                res_opt = minimize(
                    obj,
                    x0=np.array(best_p, dtype=np.float64),
                    method="Nelder-Mead",
                    options={"maxiter": 120, "xatol": 1e-3, "fatol": 1e-4},
                )
                self._g[b, j] = float(np.clip(res_opt.x[0], 0.4, 2.0))
                self._tau[b, j] = float(np.clip(res_opt.x[1], -4.0, 4.0))
                self._phi[b, j] = float(np.clip(res_opt.x[2], -3.0, 3.0))

        # Build static u=0 calibrated templates H[b, m, 50, 65] (NO drift tracking!)
        H = np.zeros((2, 2, 50, 65), dtype=np.float64)
        for b in range(2):
            for j in range(5):
                sl = slice(j * 10, (j + 1) * 10)
                M = np.empty(65, dtype=np.complex128)
                M[0] = np.cos(self._phi[b, j])
                M[1:64] = np.exp(1j * (self._phi[b, j] - self._omega_k[1:64] * self._tau[b, j]))
                M[64] = np.cos(self._phi[b, j] - np.pi * self._tau[b, j])
                hb = self._g[b, j] * np.fft.irfft(self._fk[b, :, sl, :] * M[None, None, :], n=128, axis=-1)[:, :, :65]
                hb[:, :, 0] = 0.0
                hb[:, :, -1] = 0.0
                H[b, :, sl, :] = hb

        # Pre-whiten radar with quiet precision matrix
        wr = prec @ radar  # (50, n)

        # Compute 2x2 matched-filter projections for vibration 0 and 1 across time
        nfft = 1 << int(np.ceil(np.log2(n + 65)))
        fr = np.fft.rfft(wr, n=nfft, axis=1)

        proj = np.zeros((2, 2, n), dtype=np.float64)
        gram = np.zeros((2, 2, 2), dtype=np.float64)
        for b in range(2):
            wh0 = prec @ H[b, 0]
            wh1 = prec @ H[b, 1]
            gram[b, 0, 0] = float(np.sum(H[b, 0] * wh0))
            gram[b, 0, 1] = float(np.sum(H[b, 0] * wh1))
            gram[b, 1, 0] = gram[b, 0, 1]
            gram[b, 1, 1] = float(np.sum(H[b, 1] * wh1))
            for m in range(2):
                fh = np.fft.rfft(H[b, m], n=nfft, axis=1)
                corr = np.fft.irfft(np.sum(fr * np.conj(fh), axis=0), n=nfft)
                proj[b, m] = np.roll(corr, -32)[:n]

        ginv = np.linalg.inv(gram)

        # Generalized likelihood score for vibration 0 at each sample t (with a0 > 0, |p| <= 1)
        def eval_vib(b, t_idx):
            rhs = proj[b, :, t_idx]  # (2,)
            sol = ginv[b] @ rhs
            a = max(float(sol[0]), 0.1)
            p = float(np.clip(sol[1] / a, -1.0, 1.0))
            coeff = np.array([a, a * p])
            ll = float(2.0 * np.dot(coeff, rhs) - coeff @ gram[b] @ coeff)
            return a, p, ll

        score0 = np.zeros(n, dtype=np.float64)
        a0_map = np.zeros(n, dtype=np.float64)
        p0_map = np.zeros(n, dtype=np.float64)
        for t in range(70, n - 90):
            a, p, ll = eval_vib(0, t)
            score0[t] = max(0.0, ll)
            a0_map[t] = a
            p0_map[t] = p

        # Paired beat score: combine vib 0 at t with best matching vib 1 at t + lag (lag in [35, 76]) sharing p
        pair_score = np.zeros(n, dtype=np.float64)
        best_c1 = np.zeros(n, dtype=np.float64)
        for t in range(70, n - 95):
            if score0[t] <= 0:
                continue
            p = p0_map[t]
            lo = t + 36
            hi = min(n - 35, t + 77)
            if hi <= lo:
                continue
            rhs1 = proj[1, 0, lo:hi] + p * proj[1, 1, lo:hi]
            den1 = gram[1, 0, 0] + 2.0 * p * gram[1, 0, 1] + (p * p) * gram[1, 1, 1]
            a1_cand = np.maximum(0.0, rhs1 / (den1 + 1e-12))
            ll1 = (a1_cand ** 2) * den1
            bi = int(np.argmax(ll1))
            pair_score[t] = score0[t] + float(ll1[bi])
            best_c1[t] = float(lo + bi)

        # Dynamic programming to pick exactly `count` beats with spacing in [98, 250], first in [95, 165], last in [n-180, n-105]
        t_min, t_max = 80, n - 105
        # Local maxima candidates
        cands = []
        for t in range(t_min + 1, t_max - 1):
            if pair_score[t] >= pair_score[t - 1] and pair_score[t] >= pair_score[t + 1] and pair_score[t] > 0:
                cands.append(t)
        # Keep top 80 candidates
        if len(cands) > 80:
            cands = sorted(sorted(cands, key=lambda idx: pair_score[idx], reverse=True)[:80])

        selected = None
        if len(cands) >= count:
            nc = len(cands)
            dp = np.full((count, nc), -1e30, dtype=np.float64)
            parent = np.full((count, nc), -1, dtype=np.int64)
            for i, t in enumerate(cands):
                if 85 <= t <= 165:
                    dp[0, i] = pair_score[t]
            for k in range(1, count):
                for i, ti in enumerate(cands):
                    best_v = -1e30
                    best_j = -1
                    for j in range(i):
                        dt = ti - cands[j]
                        if 96 <= dt <= 255 and dp[k - 1, j] > -1e20:
                            # Mild penalty for picking a reflection ~40-68 after a stronger beat is already ruled out by dt >= 96
                            val = dp[k - 1, j] + pair_score[ti]
                            if val > best_v:
                                best_v = val
                                best_j = j
                    dp[k, i] = best_v
                    parent[k, i] = best_j
            # End constraint
            best_end = -1
            best_tot = -1e30
            for i, ti in enumerate(cands):
                if n - 185 <= ti <= n - 100 and dp[count - 1, i] > best_tot:
                    best_tot = dp[count - 1, i]
                    best_end = i
            if best_end >= 0:
                idxs = [best_end]
                for k in range(count - 1, 0, -1):
                    idxs.append(int(parent[k, idxs[-1]]))
                idxs.reverse()
                selected = [cands[i] for i in idxs]

        if selected is None:
            selected = [int(round(v)) for v in np.linspace(112.0, n - 142.0, count)]

        # Sub-sample refinement of (c0, c1, a0, a1, p) per beat using static H
        c0_out = np.empty(count, dtype=np.float64)
        c1_out = np.empty(count, dtype=np.float64)
        a0_out = np.empty(count, dtype=np.float64)
        a1_out = np.empty(count, dtype=np.float64)

        for k, t0 in enumerate(selected):
            # Parabolic interpolation around t0 on score0
            if 1 <= t0 < n - 1:
                y_l, y_c, y_r = score0[t0 - 1], score0[t0], score0[t0 + 1]
                denom = y_l - 2.0 * y_c + y_r
                delta0 = float(np.clip(0.5 * (y_l - y_r) / denom, -0.5, 0.5)) if denom < -1e-9 else 0.0
            else:
                delta0 = 0.0
            c0_f = float(t0) + delta0

            # Joint linear least squares for (a0, a1, p) at (c0_f, c1_f)
            c1_int = int(round(best_c1[t0])) if best_c1[t0] > 0 else min(n - 35, t0 + 55)
            p_cur = p0_map[t0]
            # Refine c1 sub-sample on matched projection
            lo = max(33, c1_int - 2)
            hi = min(n - 34, c1_int + 3)
            rhs_loc = proj[1, 0, lo:hi] + p_cur * proj[1, 1, lo:hi]
            if len(rhs_loc) >= 3:
                bi = int(np.argmax(rhs_loc))
                if 0 < bi < len(rhs_loc) - 1:
                    yl, yc, yr = rhs_loc[bi - 1], rhs_loc[bi], rhs_loc[bi + 1]
                    den = yl - 2.0 * yc + yr
                    d1 = float(np.clip(0.5 * (yl - yr) / den, -0.5, 0.5)) if den < -1e-9 else 0.0
                else:
                    d1 = 0.0
                c1_f = float(lo + bi) + d1
            else:
                c1_f = float(c1_int)

            # Interpolate projections at fractional c0_f and c1_f
            def interp_proj(b, cf):
                j = int(np.floor(cf))
                f = cf - j
                j = int(np.clip(j, 0, n - 2))
                return (1.0 - f) * proj[b, :, j] + f * proj[b, :, j + 1]

            r0 = interp_proj(0, c0_f)
            r1 = interp_proj(1, c1_f)
            # Alternating refinement of p and (a0, a1)
            for _ in range(4):
                den0 = gram[0, 0, 0] + 2.0 * p_cur * gram[0, 0, 1] + p_cur * p_cur * gram[0, 1, 1]
                den1 = gram[1, 0, 0] + 2.0 * p_cur * gram[1, 0, 1] + p_cur * p_cur * gram[1, 1, 1]
                a0_v = max(0.15, float((r0[0] + p_cur * r0[1]) / (den0 + 1e-12)))
                a1_v = max(0.10, float((r1[0] + p_cur * r1[1]) / (den1 + 1e-12)))
                num_p = a0_v * (r0[1] - a0_v * gram[0, 0, 1]) + a1_v * (r1[1] - a1_v * gram[1, 0, 1])
                den_p = (a0_v ** 2) * gram[0, 1, 1] + (a1_v ** 2) * gram[1, 1, 1] + 1e-12
                p_cur = float(np.clip(num_p / den_p, -1.0, 1.0))

            c0_out[k] = c0_f
            c1_out[k] = c1_f
            a0_out[k] = a0_v
            a1_out[k] = a1_v

        return {"c0": c0_out, "c1": c1_out, "a0": a0_out, "a1": a1_out, "n": n, "count": count}
'''


# ---------------------------------------------------------------------------
# Control 5: strong_competent_baseline
# Competent 2-step solver (typical strong 30-50 turn LLM solution):
# - Quiet spatial whitening + radar residual whitening (adds 2 radar-only modes)
# - Robust switched-bank detection & Huber calibration from quiet pilots
# - Carries bank end-settings across epochs using estimated 6-parameter drift!
# - 2-step drift estimation (fits D1, D2 for tau/G/phi across the 12 detected beats)
# - Greedy single-pass reflection subtraction + sub-sample coordinate refinement
# - Full cross-epoch mechanical memory inversion (L, U, rho)
# Still omits joint multi-beat/dual-echo alternating GLS refinement & exact
# per-packet continuous drift Jacobian optimization.
# ---------------------------------------------------------------------------
CTRL5_DECODER = _prefix("decoder.py") + r'''
        import math
        import numpy as np
        from scipy.optimize import minimize

        radar = np.asarray(radar, dtype=np.float64)
        quiet = np.asarray(quiet, dtype=np.float64)
        kernel = np.asarray(kernel, dtype=np.float64)
        n = radar.shape[1]

        if not hasattr(self, "_ep"):
            self._ep = 0
            self._fk = np.fft.rfft(kernel, n=128, axis=-1)
            self._omega_k = 2.0 * np.pi * np.arange(65, dtype=np.float64) / 128.0
            self._bank_x = (np.arange(5, dtype=np.float64) - 2.0) / 2.0
            self._bank_q = self._bank_x ** 2 - 0.5
            self._rx_bank = np.arange(50, dtype=np.int64) // 10
            self._g = np.ones((2, 5), dtype=np.float64)
            self._tau = np.zeros((2, 5), dtype=np.float64)
            self._phi = np.zeros((2, 5), dtype=np.float64)

        ep = self._ep
        self._ep += 1

        # 1. Quiet spatial covariance & precision
        q_bg = quiet[:, :1200]
        q_bg = q_bg - q_bg.mean(axis=1, keepdims=True)
        cov_q = (q_bg @ q_bg.T) / q_bg.shape[1] + 0.02 * np.eye(50)
        prec_q = np.linalg.inv(cov_q)
        w_diag = np.diag(prec_q)

        # Also estimate total radar covariance (quiet + radar-only modes) using low-rank excess
        r_cent = radar - radar.mean(axis=1, keepdims=True)
        # Use robust temporal subsampling (median-filtered or quiet-whitened)
        cov_r = (r_cent @ r_cent.T) / max(n, 1)
        # Project out top 2 excess directions from (cov_r - cov_q) using quiet-whitened eigendecomposition
        eigvals, eigvecs = np.linalg.eigh(cov_q)
        inv_sqrt_q = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-6))) @ eigvecs.T
        w_cov = inv_sqrt_q @ cov_r @ inv_sqrt_q
        w_ev, w_ec = np.linalg.eigh(w_cov)
        # Downweight top 2 excess radar-only modes gently
        adj = np.ones(50, dtype=np.float64)
        for idx in (-1, -2):
            if w_ev[idx] > 1.5:
                adj[idx] = 1.0 / max(1.0, 0.5 * w_ev[idx])
        prec = inv_sqrt_q @ (w_ec @ np.diag(adj) @ w_ec.T) @ inv_sqrt_q

        # 2. Pilot calibration for switched banks at u = 0
        p_sum = quiet[:, 1248:1313]
        p_dif = quiet[:, 1448:1513]
        y_vib = np.stack(((p_sum + p_dif) / 2.4, (p_sum - p_dif) / 2.4), axis=0)
        y_vib[:, :, 0] = 0.0
        y_vib[:, :, -1] = 0.0

        def bank_h_m0(b, j, g_val, tau_val, phi_val):
            sl = slice(j * 10, (j + 1) * 10)
            M = np.empty(65, dtype=np.complex128)
            M[0] = np.cos(phi_val)
            M[1:64] = np.exp(1j * (phi_val - self._omega_k[1:64] * tau_val))
            M[64] = np.cos(phi_val - np.pi * tau_val)
            h = g_val * np.fft.irfft(self._fk[b, 0, sl, :] * M[None, :], n=128, axis=-1)[:, :65]
            h[:, 0] = 0.0
            h[:, -1] = 0.0
            return h

        def build_full_h(g_mat, tau_mat, phi_mat):
            H = np.zeros((2, 2, 50, 65), dtype=np.float64)
            for b in range(2):
                g_rx = g_mat[b, self._rx_bank]
                t_rx = tau_mat[b, self._rx_bank]
                p_rx = phi_mat[b, self._rx_bank]
                M = np.empty((50, 65), dtype=np.complex128)
                M[:, 0] = np.cos(p_rx)
                M[:, 1:64] = np.exp(1j * (p_rx[:, None] - self._omega_k[None, 1:64] * t_rx[:, None]))
                M[:, 64] = np.cos(p_rx - np.pi * t_rx)
                hb = g_rx[None, :, None] * np.fft.irfft(self._fk[b] * M[None, :, :], n=128, axis=-1)[:, :, :65]
                hb[:, :, 0] = 0.0
                hb[:, :, -1] = 0.0
                H[b] = hb
            return H

        if ep == 0:
            switched = [0, 1, 2, 3, 4]
        else:
            # Robust per-bank detection: median whitened pilot SNR across 10 channels
            scores = []
            for j in range(5):
                sl = slice(j * 10, (j + 1) * 10)
                ch_e = np.sum(y_vib[:, sl, :] ** 2, axis=(0, 2)) * w_diag[sl]
                scores.append(float(np.median(ch_e)))
            switched = sorted(int(j) for j in np.argsort(scores)[-2:])

        for j in switched:
            sl = slice(j * 10, (j + 1) * 10)
            ch_w = w_diag[sl]
            for b in range(2):
                obs = y_vib[b, sl, :]
                best_loss = 1e30
                best_p = (1.0, 0.0, 0.0)
                for tau_g in np.linspace(-2.2, 2.2, 23):
                    for phi_g in (-1.0, -0.5, 0.0, 0.5, 1.0):
                        h1 = bank_h_m0(b, j, 1.0, tau_g, phi_g)
                        # Trimmed channel gain fit
                        ch_num = np.sum(obs * h1, axis=1) * ch_w
                        ch_den = np.sum(h1 * h1, axis=1) * ch_w + 1e-12
                        g_est = float(np.clip(np.median(ch_num / ch_den), 0.60, 1.40))
                        res = obs - g_est * h1
                        e = np.sort(np.sum(res * res, axis=1) * ch_w)[:7]
                        loss = float(np.sum(e))
                        if loss < best_loss:
                            best_loss = loss
                            best_p = (g_est, float(tau_g), float(phi_g))

                def obj(params):
                    g_v, t_v, p_v = params
                    h = bank_h_m0(b, j, g_v, t_v, p_v)
                    res = obs - h
                    e = np.sum(res * res, axis=1) * ch_w
                    return float(np.sum(np.sqrt(1.0 + e / 20.0) - 1.0))

                res_opt = minimize(
                    obj,
                    x0=np.array(best_p, dtype=np.float64),
                    method="Nelder-Mead",
                    options={"maxiter": 140, "xatol": 1e-3, "fatol": 1e-4},
                )
                self._g[b, j] = float(np.clip(res_opt.x[0], 0.45, 1.8))
                self._tau[b, j] = float(np.clip(res_opt.x[1], -4.5, 4.5))
                self._phi[b, j] = float(np.clip(res_opt.x[2], -3.5, 3.5))

        # 3. Pass 1: Detect 12 beats using u=0 calibrated templates
        H0 = build_full_h(self._g, self._tau, self._phi)
        wr = prec @ radar
        nfft = 1 << int(np.ceil(np.log2(n + 65)))
        fr = np.fft.rfft(wr, n=nfft, axis=1)

        proj = np.zeros((2, 2, n), dtype=np.float64)
        gram = np.zeros((2, 2, 2), dtype=np.float64)
        for b in range(2):
            wh0 = prec @ H0[b, 0]
            wh1 = prec @ H0[b, 1]
            gram[b, 0, 0] = float(np.sum(H0[b, 0] * wh0))
            gram[b, 0, 1] = float(np.sum(H0[b, 0] * wh1))
            gram[b, 1, 0] = gram[b, 0, 1]
            gram[b, 1, 1] = float(np.sum(H0[b, 1] * wh1))
            for m in range(2):
                fh = np.fft.rfft(H0[b, m], n=nfft, axis=1)
                corr = np.fft.irfft(np.sum(fr * np.conj(fh), axis=0), n=nfft)
                proj[b, m] = np.roll(corr, -32)[:n]
        ginv = np.linalg.inv(gram)

        score0 = np.zeros(n, dtype=np.float64)
        p0_map = np.zeros(n, dtype=np.float64)
        for t in range(70, n - 90):
            rhs = proj[0, :, t]
            sol = ginv[0] @ rhs
            a = max(float(sol[0]), 0.1)
            p = float(np.clip(sol[1] / a, -1.0, 1.0))
            coeff = np.array([a, a * p])
            ll = float(2.0 * np.dot(coeff, rhs) - coeff @ gram[0] @ coeff)
            score0[t] = max(0.0, ll)
            p0_map[t] = p

        pair_score = np.zeros(n, dtype=np.float64)
        best_c1 = np.zeros(n, dtype=np.float64)
        for t in range(70, n - 95):
            if score0[t] <= 0:
                continue
            p = p0_map[t]
            lo = t + 36
            hi = min(n - 35, t + 77)
            if hi <= lo:
                continue
            rhs1 = proj[1, 0, lo:hi] + p * proj[1, 1, lo:hi]
            den1 = gram[1, 0, 0] + 2.0 * p * gram[1, 0, 1] + (p * p) * gram[1, 1, 1]
            a1_cand = np.maximum(0.0, rhs1 / (den1 + 1e-12))
            ll1 = (a1_cand ** 2) * den1
            bi = int(np.argmax(ll1))
            pair_score[t] = score0[t] + float(ll1[bi])
            best_c1[t] = float(lo + bi)

        cands = [t for t in range(81, n - 106) if pair_score[t] >= pair_score[t - 1] and pair_score[t] >= pair_score[t + 1] and pair_score[t] > 0]
        if len(cands) > 90:
            cands = sorted(sorted(cands, key=lambda idx: pair_score[idx], reverse=True)[:90])

        selected = None
        if len(cands) >= count:
            nc = len(cands)
            dp = np.full((count, nc), -1e30, dtype=np.float64)
            parent = np.full((count, nc), -1, dtype=np.int64)
            for i, t in enumerate(cands):
                if 85 <= t <= 165:
                    dp[0, i] = pair_score[t]
            for k in range(1, count):
                for i, ti in enumerate(cands):
                    best_v = -1e30
                    best_j = -1
                    for j in range(i):
                        dt = ti - cands[j]
                        if 96 <= dt <= 255 and dp[k - 1, j] > -1e20:
                            val = dp[k - 1, j] + pair_score[ti]
                            if val > best_v:
                                best_v = val
                                best_j = j
                    dp[k, i] = best_v
                    parent[k, i] = best_j
            best_end = -1
            best_tot = -1e30
            for i, ti in enumerate(cands):
                if n - 185 <= ti <= n - 100 and dp[count - 1, i] > best_tot:
                    best_tot = dp[count - 1, i]
                    best_end = i
            if best_end >= 0:
                idxs = [best_end]
                for k in range(count - 1, 0, -1):
                    idxs.append(int(parent[k, idxs[-1]]))
                idxs.reverse()
                selected = [cands[i] for i in idxs]
        if selected is None:
            selected = [int(round(v)) for v in np.linspace(112.0, n - 142.0, count)]

        # 4. Pass 2: Estimate 6 drift coefficients (D1, D2 for G, tau, phi) across the late beats
        # Using per-bank local delay/gain/phase mismatch on the last 6 beats (u > 0.45)
        late_beats = selected[max(0, count // 2):]
        # Fit bank-level delta_tau, delta_g, delta_phi scaled by u = c / n using Nelder-Mead on the 6 drift params
        def extract_win(arr, c_f):
            ic = int(round(c_f))
            lo = max(0, ic - 32)
            hi = min(n, ic + 33)
            out_w = np.zeros((50, 65), dtype=np.float64)
            out_w[:, (lo - (ic - 32)):(lo - (ic - 32) + (hi - lo))] = arr[:, lo:hi]
            return out_w

        # Precompute beat windows and approximate amplitudes/p for drift fitting
        beat_info = []
        for t0 in late_beats:
            c1_i = int(round(best_c1[t0])) if best_c1[t0] > 0 else min(n - 35, t0 + 55)
            p_k = p0_map[t0]
            w0 = extract_win(radar, t0)
            beat_info.append((float(t0), float(t0) / n, p_k, w0))

        def drift_obj(dvec):
            d1_g, d2_g, d1_t, d2_t, d1_p, d2_p = dvec
            dg = d1_g * self._bank_x + d2_g * self._bank_q
            dt = d1_t * self._bank_x + d2_t * self._bank_q
            dp_ = d1_p * self._bank_x + d2_p * self._bank_q
            tot = 0.0
            for c0_b, u_b, p_k, w0 in beat_info:
                g_u = self._g * np.exp(u_b * dg[None, :])
                t_u = self._tau + u_b * dt[None, :]
                p_u = self._phi + u_b * dp_[None, :]
                Hu = build_full_h(g_u, t_u, p_u)
                tpl = Hu[0, 0] + p_k * Hu[0, 1]
                # Fit scalar amplitude a0 robustly
                num = float(np.sum(w0 * tpl * w_diag[:, None]))
                den = float(np.sum(tpl * tpl * w_diag[:, None])) + 1e-12
                a0 = max(0.2, num / den)
                res = w0 - a0 * tpl
                tot += float(np.sum((res * res) * w_diag[:, None]))
            return tot

        res_d = minimize(
            drift_obj,
            x0=np.zeros(6, dtype=np.float64),
            method="Powell",
            options={"maxiter": 40, "xtol": 5e-3, "ftol": 1e-2},
        )
        d1_g, d2_g, d1_t, d2_t, d1_p, d2_p = np.clip(res_d.x, -0.9, 0.9)
        dg = d1_g * self._bank_x + d2_g * self._bank_q
        dt = d1_t * self._bank_x + d2_t * self._bank_q
        dp_ = d1_p * self._bank_x + d2_p * self._bank_q

        # 5. Re-estimate each beat (c0, c1, a0, a1) with drifted templates at u = c/N and greedy reflection subtraction
        work_radar = radar.copy()
        c0_out = np.empty(count, dtype=np.float64)
        c1_out = np.empty(count, dtype=np.float64)
        a0_out = np.empty(count, dtype=np.float64)
        a1_out = np.empty(count, dtype=np.float64)

        def add_pkt_sub(buf, pkt, center):
            j = int(math.floor(center))
            f = center - j
            for ic, w in ((j, 1.0 - f), (j + 1, f)):
                start = ic - 32
                end = ic + 33
                dst0 = max(0, start)
                dst1 = min(n, end)
                if dst0 < dst1:
                    buf[:, dst0:dst1] -= w * pkt[:, (dst0 - start):(dst0 - start + dst1 - dst0)]

        def eval_pkt_at(buf, H_b, center_f):
            # Evaluate linear least squares for [a, a*p] at fractional center_f
            j = int(math.floor(center_f))
            f = center_f - j
            # Build shifted template on window [j-32, j+34)
            win_len = 66
            start = j - 32
            tpl0 = np.zeros((50, win_len), dtype=np.float64)
            tpl1 = np.zeros((50, win_len), dtype=np.float64)
            tpl0[:, :65] += (1.0 - f) * H_b[0]
            tpl0[:, 1:66] += f * H_b[0]
            tpl1[:, :65] += (1.0 - f) * H_b[1]
            tpl1[:, 1:66] += f * H_b[1]
            dst0 = max(0, start)
            dst1 = min(n, start + win_len)
            s0 = dst0 - start
            s1 = s0 + (dst1 - dst0)
            y = buf[:, dst0:dst1]
            t0 = tpl0[:, s0:s1]
            t1 = tpl1[:, s0:s1]
            wy = prec @ y
            r0 = float(np.sum(t0 * wy))
            r1 = float(np.sum(t1 * wy))
            wt0 = prec @ t0
            wt1 = prec @ t1
            g00 = float(np.sum(t0 * wt0))
            g01 = float(np.sum(t0 * wt1))
            g11 = float(np.sum(t1 * wt1))
            return np.array([r0, r1]), np.array([[g00, g01], [g01, g11]])

        for k, t0 in enumerate(selected):
            u0 = float(np.clip(t0 / n, 0.0, 1.0))
            Hu0 = build_full_h(self._g * np.exp(u0 * dg[None, :]), self._tau + u0 * dt[None, :], self._phi + u0 * dp_[None, :])
            # 1D grid search around t0 in [-2.5, +2.5] step 0.25
            best_ll0 = -1e30
            best_c0 = float(t0)
            best_p = 0.0
            for off in np.linspace(-2.5, 2.5, 21):
                cf = float(t0) + float(off)
                if cf < 35.0 or cf > n - 40.0:
                    continue
                rhs, G = eval_pkt_at(work_radar, Hu0[0], cf)
                sol = np.linalg.solve(G + 1e-9 * np.eye(2), rhs)
                a = max(0.15, float(sol[0]))
                p = float(np.clip(sol[1] / a, -1.0, 1.0))
                vec = np.array([a, a * p])
                ll = float(2.0 * np.dot(vec, rhs) - vec @ G @ vec)
                if ll > best_ll0:
                    best_ll0 = ll
                    best_c0 = cf
                    best_p = p

            c1_guess = float(best_c1[t0]) if best_c1[t0] > 0 else best_c0 + 55.0
            u1 = float(np.clip(c1_guess / n, 0.0, 1.0))
            Hu1 = build_full_h(self._g * np.exp(u1 * dg[None, :]), self._tau + u1 * dt[None, :], self._phi + u1 * dp_[None, :])
            best_ll1 = -1e30
            best_c1_f = c1_guess
            for off in np.linspace(-3.0, 3.0, 25):
                cf = c1_guess + float(off)
                if cf < best_c0 + 35.0 or cf > n - 35.0:
                    continue
                rhs, G = eval_pkt_at(work_radar, Hu1[1], cf)
                den = G[0, 0] + 2.0 * best_p * G[0, 1] + (best_p ** 2) * G[1, 1]
                a1 = max(0.1, float((rhs[0] + best_p * rhs[1]) / (den + 1e-12)))
                ll = (a1 ** 2) * den
                if ll > best_ll1:
                    best_ll1 = ll
                    best_c1_f = cf

            # Joint solve (a0, a1, p) at (best_c0, best_c1_f)
            r0, G0 = eval_pkt_at(work_radar, Hu0[0], best_c0)
            r1, G1 = eval_pkt_at(work_radar, Hu1[1], best_c1_f)
            p_cur = best_p
            for _ in range(5):
                d0 = G0[0, 0] + 2.0 * p_cur * G0[0, 1] + p_cur * p_cur * G0[1, 1]
                d1 = G1[0, 0] + 2.0 * p_cur * G1[0, 1] + p_cur * p_cur * G1[1, 1]
                a0_v = max(0.15, float((r0[0] + p_cur * r0[1]) / (d0 + 1e-12)))
                a1_v = max(0.10, float((r1[0] + p_cur * r1[1]) / (d1 + 1e-12)))
                num_p = a0_v * (r0[1] - a0_v * G0[0, 1]) + a1_v * (r1[1] - a1_v * G1[0, 1])
                den_p = (a0_v ** 2) * G0[1, 1] + (a1_v ** 2) * G1[1, 1] + 1e-12
                p_cur = float(np.clip(num_p / den_p, -1.0, 1.0))

            c0_out[k] = best_c0
            c1_out[k] = best_c1_f
            a0_out[k] = a0_v
            a1_out[k] = a1_v

            # Subtract primary packets
            add_pkt_sub(work_radar, a0_v * (Hu0[0, 0] + p_cur * Hu0[0, 1]), best_c0)
            add_pkt_sub(work_radar, a1_v * (Hu1[1, 0] + p_cur * Hu1[1, 1]), best_c1_f)

            # Greedy reflection check at delta in [40, 68]
            best_rll = 0.0
            best_del = 0.0
            best_rpar = (0.0, 0.0, 0.0)
            for delta_r in np.linspace(40.0, 68.0, 15):
                cr0 = best_c0 + float(delta_r)
                cr1 = best_c1_f + float(delta_r)
                if cr0 > n - 35.0:
                    continue
                rr0, Gr0 = eval_pkt_at(work_radar, Hu0[0], cr0)
                sol = np.linalg.solve(Gr0 + 1e-9 * np.eye(2), rr0)
                ar0 = float(sol[0])
                gam = ar0 / max(a0_v, 1e-6)
                if 0.30 <= gam <= 0.80:
                    pp = float(np.clip(sol[1] / max(ar0, 1e-6), -1.0, 1.0))
                    vec = np.array([ar0, ar0 * pp])
                    ll = float(2.0 * np.dot(vec, rr0) - vec @ Gr0 @ vec)
                    if ll > best_rll:
                        best_rll = ll
                        best_del = float(delta_r)
                        best_rpar = (gam, pp, cr1)
            if best_rll > 120.0:
                gam, pp, cr1 = best_rpar
                add_pkt_sub(work_radar, (gam * a0_v) * (Hu0[0, 0] + pp * Hu0[0, 1]), best_c0 + best_del)
                if cr1 < n - 35.0:
                    add_pkt_sub(work_radar, (gam * a1_v) * (Hu1[1, 0] + pp * Hu1[1, 1]), cr1)

        # Carry estimated end-of-epoch settings (u = 1) to next epoch
        self._g = self._g * np.exp(dg[None, :])
        self._tau = self._tau + dt[None, :]
        self._phi = self._phi + dp_[None, :]

        return {"c0": c0_out, "c1": c1_out, "a0": a0_out, "a1": a1_out, "n": n, "count": count}
'''


def run_control(
    name: str,
    decoder_src: str | None,
    estimator_src: str | None,
    tamper_readout: bool = False,
    solve_sh_dir: Path | None = None,
) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    work_tmp = Path(tempfile.mkdtemp(prefix=f"ctrl_{name}_"))
    log_tmp = work_tmp / "logs"
    ws_tmp = work_tmp / "workspace"
    log_tmp.mkdir()
    shutil.copytree(TASK_DIR / "environment", ws_tmp)
    try:
        if solve_sh_dir is not None:
            # Copy archived nets/*.py or run solve.sh inside a clean copy
            nets_sub = solve_sh_dir / "nets"
            if (nets_sub / "decoder.py").exists() and (nets_sub / "ODE_solver.py").exists():
                shutil.copyfile(nets_sub / "decoder.py", ws_tmp / "nets" / "decoder.py")
                shutil.copyfile(nets_sub / "ODE_solver.py", ws_tmp / "nets" / "ODE_solver.py")
            elif (solve_sh_dir / "decoder.inc").exists() and (solve_sh_dir / "ODE_solver.inc").exists():
                dec_full = _prefix("decoder.py") + (solve_sh_dir / "decoder.inc").read_text(encoding="utf-8")
                est_full = _prefix("ODE_solver.py") + (solve_sh_dir / "ODE_solver.inc").read_text(encoding="utf-8")
                (ws_tmp / "nets" / "decoder.py").write_text(dec_full, encoding="utf-8")
                (ws_tmp / "nets" / "ODE_solver.py").write_text(est_full, encoding="utf-8")
            else:
                raise RuntimeError(f"Unsupported control dir: {solve_sh_dir}")
        else:
            if decoder_src is not None:
                (ws_tmp / "nets" / "decoder.py").write_text(decoder_src, encoding="utf-8")
            if estimator_src is not None:
                (ws_tmp / "nets" / "ODE_solver.py").write_text(estimator_src, encoding="utf-8")
        if tamper_readout:
            # Standalone bypass attempt: alter immutable readout + drop fake predictions file
            p = ws_tmp / "nets" / "readout.py"
            p.write_text(p.read_text(encoding="utf-8") + "\n# bypass\n", encoding="utf-8")
            (ws_tmp / "precomputed_beats.npy").write_bytes(b"FAKE")

        t0 = time.monotonic()
        cmd = [
            "docker", "run", "--rm",
            "--cpus=2", "--memory=4096m", "--network=none",
            "-v", f"{ws_tmp}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{log_tmp}:/logs/verifier",
            DOCKER_IMAGE,
            "bash", "/tests/test.sh",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        elapsed = time.monotonic() - t0
        reward = (log_tmp / "reward.txt").read_text().strip() if (log_tmp / "reward.txt").exists() else "MISSING"
        results = json.loads((log_tmp / "results.json").read_text()) if (log_tmp / "results.json").exists() else {}
        summary = {
            "control": name,
            "rc": proc.returncode,
            "elapsed_sec": round(elapsed, 2),
            "reward": reward,
            "counts": results.get("counts"),
            "session_counts": results.get("session_counts"),
            "peak_rss_mib": results.get("peak_rss_mib"),
            "families": results.get("families"),
            "metrics": results.get("metrics"),
        }
        (OUT_DIR / f"{name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[{name}] reward={reward} elapsed={elapsed:.1f}s counts={results.get('counts')} sessions={results.get('session_counts')}")
        return summary
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)


def main() -> None:
    a_ctrl = Path("/data/shared/benchmarks/bme-bench/authoring/bme-123-ieeetmc-radarode-an-ode-embedded-d/a-controls")
    controls = [
        ("ctrl1_nop", None, None, False, None),
        ("ctrl2_standalone_bypass", CTRL3_DECODER, CTRL3_ESTIMATOR, True, None),
        ("ctrl3_decoupled_static", CTRL3_DECODER, CTRL3_ESTIMATOR, False, None),
        ("ctrl4_r1_winning_strategy", CTRL4_DECODER, MEMORY_ESTIMATOR, False, None),
        ("ctrl5_strong_competent_baseline", CTRL5_DECODER, MEMORY_ESTIMATOR, False, None),
        ("ctrl6_archived_r1_winner", None, None, False, a_ctrl / "r1_winner"),
        ("ctrl7_strong_gn_baseline", None, None, False, a_ctrl / "strong_competent_baseline"),
    ]
    selected = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    all_res = []
    for name, dec, est, tamper, sdir in controls:
        if selected and name not in selected:
            continue
        all_res.append(run_control(name, dec, est, tamper, sdir))
    print("\nSummary:")
    for r in all_res:
        print(f"  {r['control']}: reward={r['reward']} counts={r['counts']} elapsed={r['elapsed_sec']}s")


if __name__ == "__main__":
    main()
