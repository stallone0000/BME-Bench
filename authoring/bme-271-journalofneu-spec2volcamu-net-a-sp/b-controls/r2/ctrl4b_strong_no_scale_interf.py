import numpy as np
import torch.nn as nn
from instrument import features, maps, volumes


class SpectrogramEncoder(nn.Module):
    def restore(self, power, lead, spectra):
        # Strong Stage 1 missing recorder-scale switching and oblique interference separation:
        # handles NaNs, sensor broadband offsets, cap shift d, per-region spectral shifts, Huber IRLS.
        N = power.shape[0]
        run_len = N // 3
        lead64 = np.asarray(lead, dtype=np.float64)
        f_grid = np.arange(12, dtype=np.float64)
        mus = np.empty(6)
        sigmas = np.empty(6)
        for r in range(6):
            y = np.log(np.maximum(np.asarray(spectra[r], dtype=np.float64), 1e-30))
            idx = np.argsort(y)[-6:]
            c2, c1, _ = np.polyfit(f_grid[idx], y[idx], 2)
            c2 = min(c2, -1e-4)
            sigmas[r] = np.sqrt(-0.5 / c2)
            mus[r] = -c1 / (2.0 * c2)

        def shift_lead(d):
            ad = abs(d)
            if ad < 1e-12:
                return lead64.copy()
            return (1.0 - ad) * lead64 + ad * np.roll(lead64, 1 if d > 0 else -1, axis=0)

        def build_phi(d_val, del_vec):
            Le = shift_lead(d_val)
            Se = np.exp(-0.5 * ((f_grid[None, :] - (mus + del_vec)[:, None]) / sigmas[:, None]) ** 2)
            return (Le[:, None, :] * Se.T[None, :, :]).reshape(192, 6)

        A_out = np.zeros((N, 6, 10), dtype=np.float64)
        for run in range(3):
            sl = slice(run * run_len, (run + 1) * run_len)
            X = np.asarray(power[sl], dtype=np.float64)
            L = X.shape[0]
            valid = np.isfinite(X[:, :, 0, 0])
            off = np.where(np.isfinite(np.nanmedian(X, axis=(0, 2, 3))), np.nanmedian(X, axis=(0, 2, 3)), 0.0)
            Y = X - off[None, :, None, None]

            def loss_p(dv, delv):
                Pn = build_phi(dv, delv)
                tot = 0.0
                for i in range(L):
                    ve = valid[i]
                    mm = np.repeat(ve, 12)
                    Ph = Pn[mm]
                    yi = Y[i, ve].reshape(-1, 10)
                    c = np.linalg.solve(Ph.T @ Ph + 1e-3 * np.eye(6), Ph.T @ yi)
                    r = yi - Ph @ c
                    ar = np.abs(r)
                    tot += float(np.sum(np.where(ar <= 0.3, 0.5 * r * r, 0.3 * (ar - 0.15))))
                return tot

            dg = np.linspace(-1.0, 1.0, 11)
            d_cur = float(dg[int(np.argmin([loss_p(dv, np.zeros(6)) for dv in dg]))])
            deltas = np.zeros(6)
            for r in range(6):
                gd = np.linspace(-1.25, 1.25, 9)
                vals = []
                for v in gd:
                    dv = deltas.copy()
                    dv[r] = v
                    vals.append(loss_p(d_cur, dv))
                deltas[r] = float(gd[int(np.argmin(vals))])
            Pn = build_phi(d_cur, deltas)
            for i in range(L):
                ve = valid[i]
                mm = np.repeat(ve, 12)
                Ph = Pn[mm]
                yi = Y[i, ve].reshape(-1, 10)
                C = np.linalg.solve(Ph.T @ Ph + 1e-3 * np.eye(6), Ph.T @ yi)
                for _ in range(3):
                    R = yi - Ph @ C
                    hw = np.where(np.abs(R) <= 0.25, 1.0, 0.25 / np.maximum(np.abs(R), 1e-9))
                    At = np.einsum("mt,mi,mj->tij", hw, Ph, Ph)
                    At[:, np.arange(6), np.arange(6)] += 1e-3
                    bt = np.einsum("mt,mi,mt->ti", hw, Ph, yi)
                    C = np.linalg.solve(At, bt[..., None])[..., 0].T
                A_out[run * run_len + i] = np.clip(C, -2.0, 2.0)
        return A_out

    def forward(self, power, lead, spectra):
        a = self.restore(power, lead, spectra)
        return a, features(a, spectra)


class VolumeDecoder(nn.Module):
    def calibrate(self, response, basis, paired):
        # Competent Stage 2 with vigilance HMM + tissue offset + Huber IRLS + load gain + drainage
        R = np.asarray(response, dtype=np.float64)
        B = np.asarray(basis, dtype=np.float64)
        P = np.asarray(paired, dtype=np.float64)
        N, M = R.shape[0], P.shape[0]
        run_len = N // 3
        m_v = np.any(B > 0, axis=0)
        X_sp = np.column_stack([B[r][m_v] for r in range(6)] + [np.ones(int(np.sum(m_v)))])
        Y = P[:, m_v] @ np.linalg.pinv(X_sp)[:6].T

        t_w = np.array([1.0, 0.85, 0.68, 0.50, 0.32, 0.15])
        t_w /= np.sum(t_w)
        R_bar = np.einsum("nrt,t->nr", R[:, :, :6], t_w)
        R_bar_c = R_bar - np.median(R_bar, axis=1, keepdims=True)
        groups = [([0, 1, 2], [3, 4, 5]), ([1, 2, 3], [4, 5, 0]), ([2, 3, 4], [5, 0, 1])]

        def hmm_fb(ll_p, ll_n, p_stay=0.88):
            T = len(ll_p)
            ls, lw = np.log(p_stay), np.log(1.0 - p_stay)
            a = np.zeros((T, 2))
            a[0] = [np.log(0.5) + ll_n[0], np.log(0.5) + ll_p[0]]
            for t in range(1, T):
                for s, ll in ((0, ll_n[t]), (1, ll_p[t])):
                    v0 = a[t - 1, s] + ls
                    v1 = a[t - 1, 1 - s] + lw
                    m = max(v0, v1)
                    a[t, s] = m + np.log(np.exp(v0 - m) + np.exp(v1 - m)) + ll
            b = np.zeros((T, 2))
            for t in range(T - 2, -1, -1):
                for s in (0, 1):
                    v0 = ls + (ll_n[t + 1] if s == 0 else ll_p[t + 1]) + b[t + 1, s]
                    v1 = lw + (ll_p[t + 1] if s == 0 else ll_n[t + 1]) + b[t + 1, 1 - s]
                    m = max(v0, v1)
                    b[t, s] = m + np.log(np.exp(v0 - m) + np.exp(v1 - m))
            lp = a + b
            return 1.0 / (1.0 + np.exp(-np.clip(lp[:, 1] - lp[:, 0], -40.0, 40.0)))

        cand = []
        for gp, gn in groups:
            u = np.clip(0.5 * (np.median(R_bar_c[:, gp], axis=1) - np.median(R_bar_c[:, gn], axis=1)), -0.42, 0.42)
            mu = float(np.clip(np.median(np.abs(u)), 0.05, 0.22))
            s2 = max(float(np.var(u)) - mu * mu, 0.002)
            pa = np.full(N, 0.5)
            for _ in range(6):
                for run in range(3):
                    sl = slice(run * run_len, (run + 1) * run_len)
                    ur = u[sl]
                    pa[sl] = hmm_fb(-0.5 * (ur - mu) ** 2 / s2, -0.5 * (ur + mu) ** 2 / s2)
                se = 2.0 * pa - 1.0
                mu = float(np.clip(np.mean(se * u), 0.03, 0.25))
                s2 = float(np.clip(np.mean((u - se * mu) ** 2), 0.002, 0.12))
            cand.append(pa)

        best = (np.inf, 0, 0, 5, 0.38)
        for pi in range(3):
            for pol in (0, 1):
                phi = cand[pi] if pol == 0 else (1.0 - cand[pi])
                reac = 1.5 * phi[:M] + 0.5 * (1.0 - phi[:M])
                for H in range(3, 9):
                    ld = np.sqrt(np.mean(R[:M, :, :H] ** 2, axis=(1, 2)))
                    for kv in (0.28, 0.36, 0.44, 0.50):
                        fac = reac * (0.28 + 0.72 / (1.0 + np.exp((ld - kv) / 0.035)))
                        lt = 0.0
                        for r in range(6):
                            nbrs = [(r - 1) % 6, r, (r + 1) % 6]
                            Xr = (R[:M, nbrs, :] * fac[:, None, None]).reshape(M, 30)
                            w = np.linalg.solve(Xr.T @ Xr + 0.4 * np.eye(30), Xr.T @ Y[:, r])
                            res = Y[:, r] - Xr @ w
                            ar = np.abs(res)
                            lt += float(np.sum(np.where(ar <= 0.2, 0.5 * res * res, 0.2 * (ar - 0.1))))
                        if lt < best[0]:
                            best = (lt, pi, pol, H, kv)
        _, pi, pol, H_b, k_b = best
        phi = cand[pi] if pol == 0 else (1.0 - cand[pi])
        ld_all = np.sqrt(np.mean(R[:, :, :H_b] ** 2, axis=(1, 2)))
        fac_all = (1.5 * phi + 0.5 * (1.0 - phi)) * (0.28 + 0.72 / (1.0 + np.exp((ld_all - k_b) / 0.035)))
        out = np.zeros((N - M, 6), dtype=np.float64)
        for r in range(6):
            nbrs = [(r - 1) % 6, r, (r + 1) % 6]
            Xr = (R[:M, nbrs, :] * fac_all[:M, None, None]).reshape(M, 30)
            Xq = (R[M:, nbrs, :] * fac_all[M:, None, None]).reshape(N - M, 30)
            w = np.linalg.solve(Xr.T @ Xr + 0.4 * np.eye(30), Xr.T @ Y[:, r])
            for _ in range(5):
                res = Y[:, r] - Xr @ w
                wt = np.where(np.abs(res) <= 0.2, 1.0, 0.2 / np.maximum(np.abs(res), 1e-9))
                w = np.linalg.solve((Xr * wt[:, None]).T @ Xr + 0.4 * np.eye(30), (Xr * wt[:, None]).T @ Y[:, r])
            out[:, r] = Xq @ w
        return np.clip(out, -4.0, 4.0)

    def forward(self, response, atlas, mask, paired):
        basis = maps(atlas, mask)
        coeff = self.calibrate(response, basis, paired)
        return coeff, volumes(coeff, basis)


class Reconstruction(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SpectrogramEncoder()
        self.decoder = VolumeDecoder()

    def forward(self, power, lead, spectra, atlas, mask, paired):
        activity, response = self.encoder(power, lead, spectra)
        coeff, volume = self.decoder(response, atlas, mask, paired)
        return activity, coeff, volume
