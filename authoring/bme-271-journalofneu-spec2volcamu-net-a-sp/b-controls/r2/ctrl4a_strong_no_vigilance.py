import numpy as np
import torch.nn as nn
from instrument import features, maps, volumes


class SpectrogramEncoder(nn.Module):
    def restore(self, power, lead, spectra):
        # Strong Stage 1: handles NaNs, nullspace 2-cluster recorder scale switching,
        # sensor broadband offsets, cap shift d, per-region spectral shifts, oblique coherent
        # interference subspace separation, and Huber IRLS against transients.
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

        def huber_irls(Phi, Y, w_ef, n_iter=3, delta=2.5, ridge=1e-4):
            K = Phi.shape[1]
            W0 = w_ef[:, None]
            Pw = Phi * W0
            Yw = Y * W0
            C = np.linalg.solve(Pw.T @ Pw + ridge * np.eye(K), Pw.T @ Yw)
            for _ in range(n_iter):
                R = (Y - Phi @ C) * W0
                ar = np.abs(R)
                hw = np.where(ar <= delta, 1.0, delta / np.maximum(ar, 1e-9))
                wt = (W0 * W0) * hw
                At = np.einsum("mt,mi,mj->tij", wt, Phi, Phi)
                At[:, np.arange(K), np.arange(K)] += ridge
                bt = np.einsum("mt,mi,mt->ti", wt, Phi, Y)
                C = np.linalg.solve(At, bt[..., None])[..., 0].T
            return C

        def cluster_scales(raw_s, L):
            lr = np.log(np.maximum(raw_s, 1e-6))
            order = np.argsort(lr)
            best_sse = np.inf
            best_cut = max(1, int(0.3 * L))
            for cut in range(max(1, int(np.floor(0.25 * L))), min(L - 1, int(np.ceil(0.75 * L))) + 1):
                c0, c1 = lr[order[:cut]], lr[order[cut:]]
                g_e = np.exp(np.median(c0) - np.median(c1))
                if not (0.38 <= g_e <= 0.70):
                    continue
                sse = np.sum((c0 - np.mean(c0)) ** 2) + np.sum((c1 - np.mean(c1)) ** 2)
                if sse < best_sse:
                    best_sse, best_cut = sse, cut
            if not np.isfinite(best_sse):
                return np.ones(L)
            hi_m = np.median(raw_s[order[best_cut:]])
            lo_m = np.median(raw_s[order[:best_cut]])
            g_hat = np.clip(lo_m / max(hi_m, 1e-6), 0.43, 0.63)
            s_norm = raw_s / max(hi_m, 1e-6)
            is_lo = np.zeros(L, dtype=bool)
            is_lo[order[:best_cut]] = True
            return np.array([
                np.clip(s_norm[i], 0.956 * (g_hat if is_lo[i] else 1.0), 1.044 * (g_hat if is_lo[i] else 1.0))
                for i in range(L)
            ])

        A_out = np.zeros((N, 6, 10), dtype=np.float64)
        for run in range(3):
            sl = slice(run * run_len, (run + 1) * run_len)
            X = np.asarray(power[sl], dtype=np.float64)
            L = X.shape[0]
            valid = np.isfinite(X[:, :, 0, 0])
            dX = X[:, :, :, 1:] - X[:, :, :, :-1]
            dX_f = np.where(np.isfinite(dX), dX, 0.0).reshape(L, 192, 9)
            p95 = np.nanpercentile(np.abs(dX), 95)
            U_pc, _, _ = np.linalg.svd(np.transpose(np.clip(dX_f, -3 * p95, 3 * p95), (1, 0, 2)).reshape(192, L * 9), full_matrices=False)
            U_sig = U_pc[:, :min(12, U_pc.shape[1])]
            null_res = np.full((L, 16, 12, 9), np.nan)
            for i in range(L):
                ve = valid[i]
                mm = np.repeat(ve, 12)
                Ui = U_sig[mm]
                yi = dX[i, ve].reshape(-1, 9)
                coef, _, _, _ = np.linalg.lstsq(Ui, yi, rcond=None)
                null_res[i, ve] = (yi - Ui @ coef).reshape(-1, 12, 9)
            ef_s = np.maximum(np.where(np.isfinite(np.nanmedian(np.abs(null_res), axis=(0, 3))), np.nanmedian(np.abs(null_res), axis=(0, 3)), 0.05), 1e-4)
            ep_raw = np.array([np.nanmedian(np.abs(null_res[i]) / ef_s[:, :, None]) for i in range(L)])
            s_est = cluster_scales(ep_raw, L)
            X_un = X / s_est[:, None, None, None]
            sens_off = np.where(np.isfinite(np.nanmedian(X_un, axis=(0, 2, 3))), np.nanmedian(X_un, axis=(0, 2, 3)), 0.0)
            Y = X_un - sens_off[None, :, None, None]
            nstd = np.nanmedian(np.abs(null_res / s_est[:, None, None, None]), axis=(0, 3)) / (0.6745 * np.sqrt(2.0))
            nstd = np.clip(np.where(np.isfinite(nstd), nstd, 0.04), 0.01, 0.5)

            d_cur = 0.0
            deltas_cur = np.zeros(6)
            int_atoms = np.zeros((192, 0), dtype=np.float64)

            def solve_all(Phi_full, n_irls=3):
                K = Phi_full.shape[1]
                C_all = np.zeros((L, K, 10), dtype=np.float64)
                wf = (1.0 / nstd).reshape(192)
                for i in range(L):
                    ve = valid[i]
                    mm = np.repeat(ve, 12)
                    C_all[i] = huber_irls(Phi_full[mm], Y[i, ve].reshape(-1, 10), wf[mm], n_iter=n_irls)
                return C_all

            for outer in range(2):
                wf = (1.0 / nstd).reshape(192)
                def loss_p(dv, delv):
                    Pn = build_phi(dv, delv)
                    Pa = np.hstack([Pn, int_atoms]) if int_atoms.shape[1] > 0 else Pn
                    tot = 0.0
                    for i in range(L):
                        ve = valid[i]
                        mm = np.repeat(ve, 12)
                        Pw = Pa[mm] * wf[mm, None]
                        yw = Y[i, ve].reshape(-1, 10) * wf[mm, None]
                        c = np.linalg.solve(Pw.T @ Pw + 1e-4 * np.eye(Pa.shape[1]), Pw.T @ yw)
                        r = yw - Pw @ c
                        ar = np.abs(r)
                        tot += float(np.sum(np.where(ar <= 2.5, 0.5 * r * r, 2.5 * (ar - 1.25))))
                    return tot
                dg = np.linspace(-1.0, 1.0, 13)
                d_cur = float(dg[int(np.argmin([loss_p(dv, deltas_cur) for dv in dg]))])
                for r in range(6):
                    gd = np.linspace(-1.25, 1.25, 9)
                    vals = []
                    for v in gd:
                        dv = deltas_cur.copy()
                        dv[r] = v
                        vals.append(loss_p(d_cur, dv))
                    deltas_cur[r] = float(gd[int(np.argmin(vals))])
                Pn = build_phi(d_cur, deltas_cur)
                Cn = solve_all(Pn, n_irls=2)
                R_perp = Y - np.einsum("mk,lkt->lmt", Pn, Cn).reshape(L, 16, 12, 10)
                mad_ef = np.maximum(np.where(np.isfinite(np.nanmedian(np.abs(R_perp), axis=(0, 3))), np.nanmedian(np.abs(R_perp), axis=(0, 3)), nstd), nstd)
                Rc = np.clip(np.where(np.isfinite(R_perp), R_perp, 0.0), -4.5 * mad_ef[None, :, :, None], 4.5 * mad_ef[None, :, :, None])
                Rw = np.transpose((Rc / nstd[None, :, :, None]).reshape(L, 192, 10), (1, 0, 2)).reshape(192, L * 10)
                Us, Ss, _ = np.linalg.svd(Rw, full_matrices=False)
                K_det = int(np.sum(Ss[:3] > 1.25 * (np.sqrt(192.0) + np.sqrt(L * 10.0))))
                if K_det > 0:
                    Uo = Us[:, :K_det] * nstd.ravel()[:, None]
                    Ce = np.zeros((K_det, L, 10))
                    for i in range(L):
                        ve = valid[i]
                        mm = np.repeat(ve, 12)
                        Ce[:, i, :] = huber_irls(Uo[mm], R_perp[i, ve].reshape(-1, 10), wf[mm], n_iter=2, delta=3.0)
                    Cem = Ce.reshape(K_det, L * 10)
                    Ym = np.transpose(Y.reshape(L, 192, 10), (1, 0, 2)).reshape(192, L * 10)
                    Aob = np.zeros((192, K_det))
                    for m in range(192):
                        ok = np.isfinite(Ym[m])
                        if np.sum(ok) < K_det + 8:
                            continue
                        yo = Ym[m, ok]
                        med = np.median(yo)
                        md = max(np.median(np.abs(yo - med)), nstd.ravel()[m])
                        yc = np.clip(yo, med - 5 * md, med + 5 * md)
                        Cm = Cem[:, ok]
                        Aob[m] = np.linalg.solve(Cm @ Cm.T + 1e-4 * np.eye(K_det), Cm @ yc)
                    int_atoms, _ = np.linalg.qr(Aob)
                else:
                    int_atoms = np.zeros((192, 0))
            Pn = build_phi(d_cur, deltas_cur)
            Pa = np.hstack([Pn, int_atoms]) if int_atoms.shape[1] > 0 else Pn
            C_all = solve_all(Pa, n_irls=4)
            A_out[sl] = np.clip(C_all[:, :6, :], -2.0, 2.0)
        return A_out

    def forward(self, power, lead, spectra):
        a = self.restore(power, lead, spectra)
        return a, features(a, spectra)


class VolumeDecoder(nn.Module):
    def calibrate(self, response, basis, paired):
        # Strong competent Stage 2: removes common tissue offset, robust Huber IRLS,
        # fits multi-region neighbor drainage + nonlinear load saturation across H in 3..8 & k,
        # WITHOUT latent vigilance state switching (assumes constant reactivity=1.0).
        R = np.asarray(response, dtype=np.float64)
        B = np.asarray(basis, dtype=np.float64)
        P = np.asarray(paired, dtype=np.float64)
        N, M = R.shape[0], P.shape[0]
        m_v = np.any(B > 0, axis=0)
        X_sp = np.column_stack([B[r][m_v] for r in range(6)] + [np.ones(int(np.sum(m_v)))])
        Y = P[:, m_v] @ np.linalg.pinv(X_sp)[:6].T

        best = (np.inf, 5, 0.38)
        for H in range(3, 9):
            load = np.sqrt(np.mean(R[:M, :, :H] ** 2, axis=(1, 2)))
            for kv in (0.28, 0.35, 0.42, 0.49):
                g = 0.28 + 0.72 / (1.0 + np.exp((load - kv) / 0.035))
                lt = 0.0
                for r in range(6):
                    nbrs = [(r - 1) % 6, r, (r + 1) % 6]
                    Xr = (R[:M, nbrs, :] * g[:, None, None]).reshape(M, 30)
                    w = np.linalg.solve(Xr.T @ Xr + 0.4 * np.eye(30), Xr.T @ Y[:, r])
                    for _ in range(3):
                        res = Y[:, r] - Xr @ w
                        wt = np.where(np.abs(res) <= 0.2, 1.0, 0.2 / np.maximum(np.abs(res), 1e-9))
                        w = np.linalg.solve((Xr * wt[:, None]).T @ Xr + 0.4 * np.eye(30), (Xr * wt[:, None]).T @ Y[:, r])
                    res = Y[:, r] - Xr @ w
                    ar = np.abs(res)
                    lt += float(np.sum(np.where(ar <= 0.2, 0.5 * res * res, 0.2 * (ar - 0.1))))
                if lt < best[0]:
                    best = (lt, H, kv)
        _, H_b, k_b = best
        load_all = np.sqrt(np.mean(R[:, :, :H_b] ** 2, axis=(1, 2)))
        g_all = 0.28 + 0.72 / (1.0 + np.exp((load_all - k_b) / 0.035))
        out = np.zeros((N - M, 6), dtype=np.float64)
        for r in range(6):
            nbrs = [(r - 1) % 6, r, (r + 1) % 6]
            Xr = (R[:M, nbrs, :] * g_all[:M, None, None]).reshape(M, 30)
            Xq = (R[M:, nbrs, :] * g_all[M:, None, None]).reshape(N - M, 30)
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
