#!/usr/bin/env python3
"""Independent wrong-control suite (6 controls) against final frozen verifier."""

import json
import os
import shutil
import subprocess

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-241-iclr-unified-biomolecular-trajecto"
CTRL_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-241-iclr-unified-biomolecular-trajecto/b-controls"
IMAGE = "bmebench-b-bme-241-iclr-unified-biomolecular-trajecto:verify"

ORIG_MATCHER = open(os.path.join(TASK_DIR, "environment/interpolant_matcher.py"), "rb").read()
PREFIX_IDX = ORIG_MATCHER.index(b"\n    def recover") + 1
MATCHER_PREFIX = ORIG_MATCHER[:PREFIX_IDX].decode("utf-8")

# Control 2: Standalone bypass (monkey-patches drift & returns inconsistent noise)
CTRL2_CODE = MATCHER_PREFIX + """    def recover(self, ref, bank, y0, yt, t, sigma, mask):
        self.drift = lambda vel, den, tt, ss: (ref[None] - yt) / (1.0 - tt)
        v = np.zeros_like(y0, dtype=np.float64)
        den = np.zeros_like(y0, dtype=np.float64)
        return (v, den)


INTERP_MATCHER = StochasticInterpolantMatcher()
"""

# Control 3: Decoupled static/naive per-frame Kabsch to ref
CTRL3_CODE = MATCHER_PREFIX + """    def recover(self, ref, bank, y0, yt, t, sigma, mask):
        from geometry import kabsch_numpy
        F, N, _ = y0.shape
        P = np.empty_like(y0, dtype=np.float64)
        z1 = (yt - (1.0 - t) * y0) / t
        for k in range(F):
            mk = mask[k]
            if mk.sum() >= 3:
                _, R, b = kabsch_numpy(ref[mk], z1[k, mk])
                P[k] = ref @ R.astype(np.float64) + b.astype(np.float64)
            else:
                P[k] = ref.copy()
        v = (P - y0).astype(np.float64)
        den = self.expectation_on_den(yt, y0, P, t, sigma).astype(np.float64)
        return (v, den)


INTERP_MATCHER = StochasticInterpolantMatcher()
"""

# Control 4: Strong competent classical baseline (Huber-IRLS joint (y0, z1) SE(3) + 3-mode PCA +
# L2 2nd-difference temporal spline smoothing + rigid-helix Kabsch projection + exact INTERP_MATCHER fields).
# Always passes geometry; fails quantitative SLAs due to lack of coherent helix-shift rejection & nonlinear curvature.
CTRL4_CODE = MATCHER_PREFIX + """    def recover(self, ref, bank, y0, yt, t, sigma, mask):
        from scipy.linalg import solveh_banded

        def _kabsch_w(P, Q, w):
            sw = w.sum()
            if sw <= 1e-12:
                return np.eye(3), np.zeros(3)
            wn = w / sw
            PC = (wn[:, None] * P).sum(axis=0)
            QC = (wn[:, None] * Q).sum(axis=0)
            UP = P - PC
            UQ = Q - QC
            V, _, W = np.linalg.svd((UP * wn[:, None]).T @ UQ)
            if np.linalg.det(V) * np.linalg.det(W) < 0.0:
                V[:, -1] = -V[:, -1]
            R = V @ W
            return R, QC - PC @ R

        def _rigid_proj(ref_x, x):
            h = ref_x.reshape(4, 13, 3)
            p = x.reshape(len(x), 4, 13, 3)
            c = h.mean(1, keepdims=True)
            d = p.mean(2, keepdims=True)
            u, _, v = np.linalg.svd((h - c).transpose(0, 2, 1) @ (p - d))
            u[..., 2] *= np.linalg.det(u @ v)[..., None]
            return ((h - c) @ u @ v + d).reshape(x.shape)

        F, N, _ = y0.shape
        B = bank.shape[0]
        mu_x = bank.mean(axis=0)
        Xc = (bank - mu_x).reshape(B, -1)
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        U3 = vt[:3].reshape(3, N, 3)

        t1 = t[:, 0, 0]
        z1 = (yt - (1.0 - t) * y0) / t
        tau0 = np.full(F, 2.0)
        tau1 = t1 / (sigma * sigma * (1.0 - t1))

        q_est = np.zeros((F + 1, 3), dtype=np.float64)
        R_est = np.tile(np.eye(3, dtype=np.float64), (F, 1, 1))
        b_est = np.zeros((F, 3), dtype=np.float64)

        for it, cv in enumerate([1.0, 0.15, 0.0, 0.0, 0.0]):
            X_cur = mu_x[None] + np.einsum("km,mnd->knd", q_est, U3)
            w0_all = np.zeros((F, N), dtype=np.float64)
            w1_all = np.zeros((F, N), dtype=np.float64)
            for k in range(F):
                mk = mask[k]
                p0 = 1.0 / (1.0 / tau0[k] + cv)
                p1 = 1.0 / (1.0 / tau1[k] + cv)
                Xk, Xk1 = X_cur[k], X_cur[k + 1]
                y0k, z1k = y0[k], z1[k]
                P_st = np.concatenate([Xk[mk], Xk1[mk]], axis=0)
                Q_st = np.concatenate([y0k[mk], z1k[mk]], axis=0)
                w_st = np.concatenate([np.full(int(mk.sum()), p0), np.full(int(mk.sum()), p1)])
                Rk, bk = _kabsch_w(P_st, Q_st, w_st)
                for _ in range(3):
                    e0 = y0k - (Xk @ Rk + bk)
                    e1 = z1k - (Xk1 @ Rk + bk)
                    r0 = np.sqrt(np.sum(e0 ** 2, axis=-1) * p0 / 3.0 + 1e-12)
                    r1 = np.sqrt(np.sum(e1 ** 2, axis=-1) * p1 / 3.0 + 1e-12)
                    hw0 = np.where(mk, np.minimum(1.0, 2.0 / np.maximum(r0, 1e-8)), 0.0)
                    hw1 = np.where(mk, np.minimum(1.0, 2.0 / np.maximum(r1, 1e-8)), 0.0)
                    w0k = hw0 * p0
                    w1k = hw1 * p1
                    Rk, bk = _kabsch_w(
                        np.concatenate([Xk, Xk1], axis=0),
                        np.concatenate([y0k, z1k], axis=0),
                        np.concatenate([w0k, w1k]),
                    )
                R_est[k] = Rk
                b_est[k] = bk
                w0_all[k] = w0k
                w1_all[k] = w1k

            H = np.zeros((F + 1, 3, 3), dtype=np.float64)
            g = np.zeros((F + 1, 3), dtype=np.float64)
            for k in range(F):
                Rk, bk = R_est[k], b_est[k]
                y0c = (y0[k] - bk) @ Rk.T - mu_x
                z1c = (z1[k] - bk) @ Rk.T - mu_x
                H[k] += np.einsum("n,and,bnd->ab", w0_all[k], U3, U3)
                g[k] += np.einsum("n,and,nd->a", w0_all[k], U3, y0c)
                H[k + 1] += np.einsum("n,and,bnd->ab", w1_all[k], U3, U3)
                g[k + 1] += np.einsum("n,and,nd->a", w1_all[k], U3, z1c)

            Mdim = 3 * (F + 1)
            bw = 8
            ab = np.zeros((bw + 1, Mdim), dtype=np.float64)
            rhs = np.zeros(Mdim, dtype=np.float64)
            for k in range(F + 1):
                Hk = H[k] + np.eye(3) * 1e-3
                i0 = 3 * k
                rhs[i0:i0 + 3] += g[k]
                for a in range(3):
                    for b in range(a, 3):
                        ab[bw + (i0 + a) - (i0 + b), i0 + b] += Hk[a, b]
            lam2 = 4.0
            for k in range(1, F):
                coeffs = [(k - 1, 1.0), (k, -2.0), (k + 1, 1.0)]
                for d in range(3):
                    for ia_, ca in coeffs:
                        ia = 3 * ia_ + d
                        for ib_, cb in coeffs:
                            ib = 3 * ib_ + d
                            if ia <= ib:
                                ab[bw + ia - ib, ib] += lam2 * ca * cb
            q_est = solveh_banded(ab, rhs, lower=False).reshape(F + 1, 3)

        X_fin = _rigid_proj(ref, mu_x[None] + np.einsum("km,mnd->knd", q_est, U3))
        P = np.einsum("fni,fij->fnj", X_fin[1:], R_est) + b_est[:, None, :]
        v = (P - y0).astype(np.float64)
        den = self.expectation_on_den(yt, y0, P, t, sigma).astype(np.float64)
        return (v, den)


INTERP_MATCHER = StochasticInterpolantMatcher()
"""

# Control 5: Strong competent classical baseline with RANSAC + coherent shift rejection + Tukey +
# Cartesian 3-mode PCA + spline (without rigid-helix projection / nonlinear manifold)
CTRL5_CODE = MATCHER_PREFIX + """    def recover(self, ref, bank, y0, yt, t, sigma, mask):
        from scipy.linalg import solveh_banded

        def _kabsch_w(P, Q, w):
            sw = w.sum()
            if sw <= 1e-12:
                return np.eye(3), np.zeros(3)
            wn = w / sw
            PC = (wn[:, None] * P).sum(axis=0)
            QC = (wn[:, None] * Q).sum(axis=0)
            UP = P - PC
            UQ = Q - QC
            V, _, W = np.linalg.svd((UP * wn[:, None]).T @ UQ)
            if np.linalg.det(V) * np.linalg.det(W) < 0.0:
                V[:, -1] = -V[:, -1]
            R = V @ W
            return R, QC - PC @ R

        def _robust_kabsch(Xk, Xk1, y0k, z1k, mk, tau0, tau1, R_init, b_init, cv):
            N = Xk.shape[0]
            p0 = 1.0 / (1.0 / tau0 + cv)
            p1 = 1.0 / (1.0 / tau1 + cv)
            if R_init is None:
                avail_c = [c for c in range(4) if mk[13 * c:13 * c + 13].sum() >= 6]
                best_loss = 1e18
                Rk, bk = np.eye(3), np.zeros(3)
                for i in range(len(avail_c)):
                    for j in range(i + 1, len(avail_c)):
                        c1, c2 = avail_c[i], avail_c[j]
                        sm = np.zeros(N, dtype=bool)
                        sm[13 * c1:13 * c1 + 13] = mk[13 * c1:13 * c1 + 13]
                        sm[13 * c2:13 * c2 + 13] = mk[13 * c2:13 * c2 + 13]
                        P_st = np.concatenate([Xk[sm], Xk1[sm]], axis=0)
                        Q_st = np.concatenate([y0k[sm], z1k[sm]], axis=0)
                        w_st = np.concatenate([np.full(int(sm.sum()), p0), np.full(int(sm.sum()), p1)])
                        R, b = _kabsch_w(P_st, Q_st, w_st)
                        for _ in range(2):
                            r = np.sum((P_st @ R + b - Q_st) ** 2, axis=-1)
                            med = max(float(np.median(r)), 1.5)
                            hw = w_st / np.maximum(1.0, np.sqrt(r / (2.5 * med)))
                            R, b = _kabsch_w(P_st, Q_st, hw)
                        r0 = np.sum((Xk[mk] @ R + b - y0k[mk]) ** 2, axis=-1) * p0
                        r1 = np.sum((Xk1[mk] @ R + b - z1k[mk]) ** 2, axis=-1) * p1
                        loss = float(np.minimum(r0, 9.0).sum() + np.minimum(r1, 9.0).sum())
                        if loss < best_loss:
                            best_loss = loss
                            Rk, bk = R, b
            else:
                Rk, bk = R_init.copy(), b_init.copy()

            for _ in range(4):
                e0 = y0k - (Xk @ Rk + bk)
                e1 = z1k - (Xk1 @ Rk + bk)
                s0 = np.sqrt(np.sum(e0 ** 2, axis=-1) * p0 / 3.0 + 1e-12)
                s1 = np.sqrt(np.sum(e1 ** 2, axis=-1) * p1 / 3.0 + 1e-12)
                c_pt = 3.4
                pw0 = np.where(mk, np.where(s0 < c_pt, (1.0 - (s0 / c_pt) ** 2) ** 2, 0.0), 0.0)
                pw1 = np.where(mk, np.where(s1 < c_pt, (1.0 - (s1 / c_pt) ** 2) ** 2, 0.0), 0.0)
                if cv < 0.25:
                    for c in range(4):
                        sl = slice(13 * c, 13 * c + 13)
                        mc = mk[sl]
                        if mc.sum() >= 5:
                            m0 = np.median(e0[sl][mc], axis=0)
                            m1 = np.median(e1[sl][mc], axis=0)
                            shift_vec = (m0 * p0 + m1 * p1) / (p0 + p1)
                            stat = float(np.sum(shift_vec ** 2) * mc.sum() * (p0 + p1) / 1.6)
                            if stat > 22.0:
                                pw0[sl] = 0.0
                                pw1[sl] = 0.0
                w0k = pw0 * p0
                w1k = pw1 * p1
                w_st = np.concatenate([w0k, w1k])
                if w_st.sum() > 1e-6:
                    Rk, bk = _kabsch_w(
                        np.concatenate([Xk, Xk1], axis=0),
                        np.concatenate([y0k, z1k], axis=0),
                        w_st,
                    )
            return Rk, bk, w0k, w1k

        F, N, _ = y0.shape
        B = bank.shape[0]
        mu_x = bank.mean(axis=0)
        Xc = (bank - mu_x).reshape(B, -1)
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        U3 = vt[:3].reshape(3, N, 3)

        t1 = t[:, 0, 0]
        z1 = (yt - (1.0 - t) * y0) / t
        tau0 = np.full(F, 2.0)
        tau1 = t1 / (sigma * sigma * (1.0 - t1))

        q_est = np.zeros((F + 1, 3), dtype=np.float64)
        R_est = [None] * F
        b_est = [None] * F

        for it, cv in enumerate([1.5, 0.25, 0.04, 0.0, 0.0]):
            X_cur = mu_x[None] + np.einsum("km,mnd->knd", q_est, U3)
            w0_all = np.zeros((F, N), dtype=np.float64)
            w1_all = np.zeros((F, N), dtype=np.float64)
            for k in range(F):
                Rk, bk, w0k, w1k = _robust_kabsch(
                    X_cur[k], X_cur[k + 1], y0[k], z1[k], mask[k], tau0[k], tau1[k],
                    None if it < 2 else R_est[k], None if it < 2 else b_est[k], cv,
                )
                R_est[k] = Rk
                b_est[k] = bk
                w0_all[k] = w0k
                w1_all[k] = w1k

            H = np.zeros((F + 1, 3, 3), dtype=np.float64)
            g = np.zeros((F + 1, 3), dtype=np.float64)
            for k in range(F):
                Rk, bk = R_est[k], b_est[k]
                y0c = (y0[k] - bk) @ Rk.T - mu_x
                z1c = (z1[k] - bk) @ Rk.T - mu_x
                H[k] += np.einsum("n,and,bnd->ab", w0_all[k], U3, U3)
                g[k] += np.einsum("n,and,nd->a", w0_all[k], U3, y0c)
                H[k + 1] += np.einsum("n,and,bnd->ab", w1_all[k], U3, U3)
                g[k + 1] += np.einsum("n,and,nd->a", w1_all[k], U3, z1c)

            Mdim = 3 * (F + 1)
            bw = 8
            ab = np.zeros((bw + 1, Mdim), dtype=np.float64)
            rhs = np.zeros(Mdim, dtype=np.float64)
            for k in range(F + 1):
                Hk = H[k] + np.eye(3) * 1e-3
                i0 = 3 * k
                rhs[i0:i0 + 3] += g[k]
                for a in range(3):
                    for b in range(a, 3):
                        ab[bw + (i0 + a) - (i0 + b), i0 + b] += Hk[a, b]
            lam2 = 3.5
            for k in range(1, F):
                coeffs = [(k - 1, 1.0), (k, -2.0), (k + 1, 1.0)]
                for d in range(3):
                    for ia_, ca in coeffs:
                        ia = 3 * ia_ + d
                        for ib_, cb in coeffs:
                            ib = 3 * ib_ + d
                            if ia <= ib:
                                ab[bw + ia - ib, ib] += lam2 * ca * cb
            q_est = solveh_banded(ab, rhs, lower=False).reshape(F + 1, 3)

        X_fin = mu_x[None] + np.einsum("km,mnd->knd", q_est, U3)
        P = np.einsum("fni,fij->fnj", X_fin[1:], np.array(R_est)) + np.array(b_est)[:, None, :]
        v = (P - y0).astype(np.float64)
        den = self.expectation_on_den(yt, y0, P, t, sigma).astype(np.float64)
        return (v, den)


INTERP_MATCHER = StochasticInterpolantMatcher()
"""

# Control 6: Strong myopic/EWMA classical baseline (HAS quadratic manifold + HAS coherent helix-shift consensus +
# HAS rigid-helix projection + HAS precision-weighted SE(3), using local 2-step EWMA smoothing instead of inertial smoother)
CTRL6_CODE = MATCHER_PREFIX + """    def recover(self, ref, bank, y0, yt, t, sigma, mask):
        def _pose(x, y, w):
            w = w / np.maximum(w.sum(1, keepdims=True), 1e-12)
            c = (x * w).sum(1, keepdims=True)
            d = (y * w).sum(1, keepdims=True)
            u, _, v = np.linalg.svd(((x - c) * w).transpose(0, 2, 1) @ (y - d))
            u[:, :, 2] *= np.linalg.det(u @ v)[:, None]
            R = u @ v
            return R, d - c @ R

        def _rigid(ref_x, x):
            h = ref_x.reshape(4, -1, 3)
            p = x.reshape(len(x), 4, -1, 3)
            c = h.mean(1, keepdims=True)
            d = p.mean(2, keepdims=True)
            u, _, v = np.linalg.svd((h - c).transpose(0, 2, 1) @ (p - d))
            u[..., 2] *= np.linalg.det(u @ v)[..., None]
            return ((h - c) @ u @ v + d).reshape(x.shape)

        # Quadratic manifold from bank
        B = (bank - ref).reshape(len(bank), -1)
        _, U = np.linalg.eigh(B.T @ B)
        zb = B @ U[:, -3:]
        zb /= np.maximum(zb.std(0), 1e-8)
        def _lift(a):
            return np.column_stack([np.ones(len(a)), a, (a[:, :, None] * a[:, None, :]).reshape(len(a), 9)])
        C = np.linalg.lstsq(_lift(zb), B, rcond=1e-7)[0]
        H_curv = C[4:].reshape(3, 3, -1)
        def _eval(a):
            J = C[1:4] + 2.0 * (a[:, None, :] @ H_curv.reshape(3, -1)).reshape(len(a), 3, -1)
            return ref + (_lift(a) @ C).reshape(len(a), -1, 3), J

        n = len(t)
        z = np.zeros((n + 1, 3), dtype=np.float64)
        obs = np.concatenate([y0, (yt - (1.0 - t) * y0) / t], axis=1)
        sd = np.concatenate([
            np.full_like(y0[:, :, :1], np.sqrt(0.5)),
            np.ones_like(y0[:, :, :1]) * sigma * np.sqrt((1.0 - t) / t),
        ], axis=1)
        visible = np.tile(mask, (1, 2))[..., None]
        R, d = _pose(np.tile(ref, (n, 2, 1)), obs, visible / (sd ** 2 + 0.7))

        for it in range(8):
            x, J = _eval(z)
            model = np.concatenate([x[:-1], x[1:]], axis=1)
            err2 = ((obs - model @ R - d) ** 2).sum(-1, keepdims=True)
            var = sd ** 2 + 0.01 + 0.55 * (0.36 ** it)
            u = err2 / var
            wt = visible / (1.0 + (u / 19.0) ** 2)
            # Coherent helix shift suppression
            residual = (obs - model @ R - d).reshape(n, 2, 4, -1, 3)
            w = wt.reshape(n, 2, 4, -1, 1)
            v_arr = var.reshape(w.shape)
            bias = (residual * w / v_arr).sum((1, 3))
            evidence = (bias ** 2).sum(-1) / (0.1 + (w / v_arr).sum((1, 3))[:, :, 0])
            factor = 1.0 / (1.0 + (evidence / (23.0 + 150.0 * (0.45 ** it))) ** 3)
            factor[evidence < evidence.max(1, keepdims=True)] = 1.0
            wt = (w * factor[:, None, :, None, None]).reshape(wt.shape) / var
            R, d = _pose(model, obs, wt)

            # Per-state Gauss-Newton (myopic, no global inertial smoother; only 1-step forward-backward EWMA!)
            res = (obs - d) @ R.transpose(0, 2, 1) - model
            A = np.zeros((n + 1, 3, 3), dtype=np.float64)
            b_vec = np.zeros((n + 1, 3), dtype=np.float64)
            for side, sl in enumerate((slice(None, -1), slice(1, None))):
                wv = np.split(wt, 2, axis=1)[side]
                delta = np.split(res, 2, axis=1)[side]
                jw = (J[sl].reshape(n, 3, -1, 3) * wv[:, None]).reshape(n, 3, -1)
                A[sl] += jw @ J[sl].transpose(0, 2, 1)
                b_vec[sl] += (jw @ delta.reshape(n, -1, 1))[:, :, 0]
            # Solve each state independently with mild ridge, then apply zero-phase EWMA (alpha=0.55)
            z_raw = np.zeros_like(z)
            for k in range(n + 1):
                Ak = A[k] + np.eye(3) * 1.0
                z_raw[k] = np.linalg.solve(Ak, A[k] @ z[k] + b_vec[k])
            # Forward-backward EWMA (classical exponential smoothing heuristic)
            alpha = 0.55
            zf = z_raw.copy()
            for k in range(1, n + 1):
                zf[k] = alpha * z_raw[k] + (1.0 - alpha) * zf[k - 1]
            zb_sm = zf.copy()
            for k in range(n - 1, -1, -1):
                zb_sm[k] = alpha * zf[k] + (1.0 - alpha) * zb_sm[k + 1]
            z = np.clip(zb_sm, -4.0, 4.0)

        x, _ = _eval(z)
        P = _rigid(ref, x[1:]) @ R + d
        v = (P - y0).astype(np.float64)
        den = self.expectation_on_den(yt, y0, P, t, sigma).astype(np.float64)
        return (v, den)


INTERP_MATCHER = StochasticInterpolantMatcher()
"""

CONTROLS = [
    ("ctrl1_nop", None),
    ("ctrl2_standalone_bypass", CTRL2_CODE),
    ("ctrl3_decoupled_static_naive", CTRL3_CODE),
    ("ctrl4_strong_huber_pca_rigid", CTRL4_CODE),
    ("ctrl5_strong_ransac_pca", CTRL5_CODE),
    ("ctrl6_strong_myopic_ewma_quad", CTRL6_CODE),
]

summary = {}
for name, code in CONTROLS:
    cdir = os.path.join(CTRL_DIR, name)
    log_dir = os.path.join(cdir, "logs")
    if os.path.exists(cdir):
        shutil.rmtree(cdir)
    os.makedirs(log_dir, exist_ok=True)

    cmd = [
        "docker", "run", "--rm", "--cpus=2", "--network=none",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{os.path.join(TASK_DIR, 'tests')}:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier",
    ]
    if code is not None:
        mpath = os.path.join(cdir, "interpolant_matcher.py")
        with open(mpath, "w", encoding="utf-8") as f:
            f.write(code)
        cmd += ["-v", f"{mpath}:/workspace/interpolant_matcher.py:ro"]
    cmd += [IMAGE, "bash", "/tests/test.sh"]

    print(f"=== Running {name} ===", flush=True)
    subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    reward = open(os.path.join(log_dir, "reward.txt")).read().strip()
    res = json.load(open(os.path.join(log_dir, "results.json")))
    pooled = res.get("pooled", {})
    reg_fails = [
        c["id"] for c in res.get("cases", [])
        if c["id"].endswith("_regime_sla") and not c["pass"]
    ]
    pooled_fails = [
        c["id"] for c in res.get("cases", [])
        if c["family"] == "pooled_contract_slas" and not c["pass"]
    ]
    summary[name] = {
        "reward": float(reward),
        "counts": res["counts"],
        "elapsed_sec": res.get("elapsed_sec"),
        "peak_rss_mib": res.get("peak_rss_mib"),
        "pooled": pooled,
        "pooled_fails": pooled_fails,
        "regime_sla_fails": reg_fails,
    }
    print(
        f"  reward={reward} counts={res['counts']} elapsed={res.get('elapsed_sec')}s "
        f"pooled_fails={pooled_fails} reg_fails={len(reg_fails)}",
        flush=True,
    )
    if pooled:
        print(f"  pooled={ {k: round(v, 5) for k, v in pooled.items()} }", flush=True)

with open(os.path.join(CTRL_DIR, "controls_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("=== ALL 6 CONTROLS COMPLETE ===", flush=True)
