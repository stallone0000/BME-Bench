#!/usr/bin/env bash
# Control 4: strong-competent-baseline
# A genuinely strong, bug-free classical implementation:
#   - Jointly estimates bipolar odd-echo affine phase P_l(x,y) and unwraps 5-echo + (0,3)/(1,4) pairs with outlier rejection,
#     but models F_l(x,y) with a smooth global quadratic polynomial (misses local susceptibility lobes).
#   - Estimates electronic gain G[l,c] robustly from pilot via alternating IRLS.
#   - Computes scout-weighted MMSE local complex kernel bank accounting for duplicate boundary taps,
#     but uses isotropic sigma^2 * I noise regularization (ignores off-diagonal receiver noise coupling cov).
set -eu
cat > /workspace/datasets.py <<'PY'
"""Strong competent classical field estimator (bipolar affine P + robust IRLS + global quadratic B0 model)."""
import numpy as np


class Calibration:
    def __init__(self, scan):
        self.scan = scan
        self.img_cal = scan['reference'].reshape(len(scan['reference']), -1)
        self.grd = scan['xy'].reshape(-1, 2)
        self.src_vecs = scan['offsets']

    def pairs(self, shot, readout, voxel_inds, field):
        grd_batch = self.grd[voxel_inds]
        src_vecs_batch = self.src_vecs[readout, shot]
        target_batch = self.img_cal[:, voxel_inds].T
        db0_vals = field[shot].ravel()[voxel_inds]
        source_phase = np.exp(1j * 2 * np.pi * db0_vals * self.scan['te'])
        source_batch_temp = self.scan['moving'][shot].reshape(len(self.img_cal), -1)[:, voxel_inds].T * source_phase[:, None]
        exps = np.exp(-2j * np.pi * np.einsum('bd,jd->bj', grd_batch, src_vecs_batch))
        source_batch = np.einsum('bc,bj->bjc', source_batch_temp, exps)
        return source_batch, target_batch

    def estimate(self):
        nav = self.scan['nav']
        times = self.scan['times']
        xy = self.scan['xy']
        L, E, nh, nw = nav.shape
        N = xy.shape[0]
        x_e, y_e = xy[::2, ::2, 0], xy[::2, ::2, 1]
        x_f, y_f = xy[..., 0].ravel(), xy[..., 1].ravel()
        # Global quadratic polynomial basis (6 params: 1, x, y, x^2, y^2, xy)
        def poly_basis(xx, yy):
            return np.stack([np.ones_like(xx), xx, yy, xx * xx, yy * yy, xx * yy], axis=1)

        B_e = poly_basis(x_e.ravel(), y_e.ravel())
        B_f = poly_basis(x_f, y_f)

        f_grid = np.linspace(-65.0, 65.0, 521)
        E_grid = np.exp(-2j * np.pi * times[:, None] * f_grid[None, :])
        pg = np.linspace(-5.4, 5.4, 21)
        PX, PY = np.meshgrid(pg, pg, indexing='ij')
        PX_f, PY_f = PX.ravel(), PY.ravel()
        dt03 = times[3] - times[0]
        dt14 = times[4] - times[1]

        out = np.zeros((L, N, N), dtype=np.float64)
        for l in range(L):
            nl = nav[l]
            obs = (nl != 0)
            is_5 = obs.all(axis=0)
            is_03 = obs[0] & obs[3] & (~obs[1])
            is_14 = obs[1] & obs[4] & (~obs[0])

            y5, x5 = np.where(is_5)
            n5 = len(y5)
            f5_est = np.zeros(n5)
            w5_est = np.zeros(n5)
            q5 = np.zeros(n5, dtype=np.complex128)
            if n5 > 0:
                v5 = nl[:, y5, x5]
                rot = v5[:, :, None] * E_grid[:, None, :]
                ze, zo = rot[0] + rot[2] + rot[4], rot[1] + rot[3]
                scores = np.abs(ze) + np.abs(zo)
                s_drop = np.stack([
                    np.abs(rot[2] + rot[4]) + np.abs(zo),
                    np.abs(ze) + np.abs(rot[3]),
                    np.abs(rot[0] + rot[4]) + np.abs(zo),
                    np.abs(ze) + np.abs(rot[1]),
                    np.abs(rot[0] + rot[2]) + np.abs(zo),
                ], axis=0)
                comb = 0.45 * scores + 0.55 * np.max(s_drop, axis=0)
                bk = np.argmax(comb, axis=1)
                f5_est = f_grid[bk]
                idx_n = np.arange(n5)
                q5 = zo[idx_n, bk] * np.conj(ze[idx_n, bk])
                mag5 = np.sqrt(np.mean(np.abs(v5) ** 2, axis=0))
                coh = comb[idx_n, bk] / np.maximum(np.sum(np.abs(v5), axis=0), 1e-9)
                w5_est = np.where((mag5 > 0.16) & (coh > 0.72), mag5 ** 2, 0.0)

            p0, px, py = 0.0, 0.0, 0.0
            good5 = w5_est > 0
            if np.sum(good5) >= 3:
                xg, yg = x_e[y5[good5], x5[good5]], y_e[y5[good5], x5[good5]]
                qg = q5[good5] / np.maximum(np.abs(q5[good5]), 1e-12)
                wg = w5_est[good5]
                proj = np.sum((wg * qg)[None, :] * np.exp(-1j * (PX_f[:, None] * xg[None, :] + PY_f[:, None] * yg[None, :])), axis=1)
                bi = int(np.argmax(np.abs(proj)))
                px, py, p0 = float(PX_f[bi]), float(PY_f[bi]), float(np.angle(proj[bi]))
                A_aff = np.stack([np.ones_like(xg), xg, yg], axis=1)
                for _ in range(5):
                    res = np.angle(qg * np.exp(-1j * (p0 + px * xg + py * yg)))
                    rw = wg / (1.0 + (res / 0.35) ** 2)
                    dp = np.linalg.lstsq(A_aff * np.sqrt(rw)[:, None], res * np.sqrt(rw), rcond=None)[0]
                    p0 = float(np.angle(np.exp(1j * (p0 + dp[0]))))
                    px = float(np.clip(px + dp[1], -5.4, 5.4))
                    py = float(np.clip(py + dp[2], -5.4, 5.4))

            # Initial quadratic polynomial from 5-echo sites (robust IRLS)
            coef = np.zeros(6, dtype=np.float64)
            if np.sum(good5) >= 6:
                idx_g = y5[good5] * nw + x5[good5]
                Bg = B_e[idx_g]
                wg = w5_est[good5].copy()
                for _ in range(3):
                    coef = np.linalg.lstsq(Bg * np.sqrt(wg)[:, None], f5_est[good5] * np.sqrt(wg), rcond=None)[0]
                    r_f = f5_est[good5] - Bg @ coef
                    wg = w5_est[good5] / (1.0 + (r_f / 6.0) ** 2)
            F_e = (B_e @ coef).reshape(nh, nw)

            y03, x03 = np.where(is_03)
            y14, x14 = np.where(is_14)
            for it in range(6):
                P_e = p0 + px * x_e + py * y_e
                nl_c = nl.copy()
                nl_c[1] *= np.exp(-1j * P_e)
                nl_c[3] *= np.exp(-1j * P_e)
                rows_B, rows_y, rows_w = [], [], []
                if n5 > 0:
                    v5c = nl_c[:, y5, x5]
                    fl = F_e[y5, x5]
                    rot5 = v5c * np.exp(-2j * np.pi * times[:, None] * fl[None, :])
                    b_est = np.angle(np.sum(rot5, axis=0))
                    r_ph = np.angle(rot5 * np.exp(-1j * b_est[None, :]))
                    me = np.abs(v5c)
                    we = (me ** 2) / (1.0 + (r_ph / 0.40) ** 2) ** 2
                    tbar = np.sum(we * times[:, None], axis=0) / np.maximum(np.sum(we, axis=0), 1e-12)
                    dtc = 2.0 * np.pi * (times[:, None] - tbar[None, :])
                    prec = np.sum(we * (dtc ** 2), axis=0)
                    df = np.clip(np.where(prec > 1e-8, np.sum(we * dtc * r_ph, axis=0) / np.maximum(prec, 1e-8), 0.0), -10.0, 10.0)
                    rows_B.append(B_e[y5 * nw + x5])
                    rows_y.append(fl + df)
                    rows_w.append(np.where(np.max(me, axis=0) > 0.14, prec, 0.0))
                for ys, xs, e1, e2, dt_p in [(y03, x03, 0, 3, dt03), (y14, x14, 1, 4, dt14)]:
                    if len(ys) > 0:
                        v1, v2 = nl_c[e1, ys, xs], nl_c[e2, ys, xs]
                        fl = F_e[ys, xs]
                        r_ph = np.angle(v2 * np.conj(v1) * np.exp(-2j * np.pi * dt_p * fl))
                        m12, m22 = np.abs(v1) ** 2, np.abs(v2) ** 2
                        hm = (m12 * m22) / np.maximum(m12 + m22, 1e-12)
                        rw = 1.0 / (1.0 + (r_ph / 0.45) ** 2) ** 2
                        prec = hm * ((2.0 * np.pi * dt_p) ** 2) * rw
                        df = r_ph / (2.0 * np.pi * dt_p)
                        rows_B.append(B_e[ys * nw + xs])
                        rows_y.append(fl + df)
                        rows_w.append(np.where(np.minimum(np.abs(v1), np.abs(v2)) > 0.12, prec, 0.0))
                if rows_B:
                    Ba = np.concatenate(rows_B, axis=0)
                    ya = np.concatenate(rows_y, axis=0)
                    wa = np.concatenate(rows_w, axis=0)
                    H = (Ba * wa[:, None]).T @ Ba + 1e-6 * np.eye(6)
                    rhs = (Ba * wa[:, None]).T @ ya
                    coef = np.linalg.solve(H, rhs)
                    F_e = np.clip((B_e @ coef).reshape(nh, nw), -65.0, 65.0)
            out[l] = np.clip((B_f @ coef).reshape(N, N), -65.0, 65.0)
        return out
PY

cat > /workspace/grogify.py <<'PY'
"""Strong competent classical kernel bank: robust pilot G + scout weights + duplicate taps,
but isotropic sigma^2 * I regularization (ignores receiver noise correlation cov)."""
import numpy as np
from datasets import Calibration


def _estimate_gain(scan):
    pilot = scan['pilot']
    mov_e = scan['moving'][:, :, ::2, ::2]
    L, C = pilot.shape[:2]
    G_out = np.ones((L, C), dtype=np.complex128)
    for l in range(L):
        pl = pilot[l].reshape(C, -1)
        ml = mov_e[l].reshape(C, -1)
        obs = np.any(pl != 0, axis=0)
        pl, ml = pl[:, obs], ml[:, obs]
        if pl.shape[1] == 0:
            continue
        g = np.ones(C, dtype=np.complex128)
        w = np.ones_like(pl, dtype=np.float64)
        for _ in range(12):
            gm = g[:, None] * ml
            u = np.sum(w * np.conj(gm) * pl, axis=0) / np.maximum(np.sum(w * (np.abs(gm) ** 2), axis=0), 1e-12)
            um = u[None, :] * ml
            g = np.sum(w * np.conj(um) * pl, axis=1) / np.maximum(np.sum(w * (np.abs(um) ** 2), axis=1), 1e-12)
            z = np.log(g)
            z -= np.mean(z)
            z = np.clip(z.real, -0.40, 0.40) + 1j * np.clip(z.imag, -0.87, 0.87)
            z -= np.mean(z)
            g = np.exp(z)
            res = np.abs(pl - g[:, None] * um)
            w = 1.0 / (1.0 + (res / 0.045) ** 2) ** 1.5
        G_out[l] = g
    return G_out


def calibrate(scan):
    data = Calibration(scan)
    field = data.estimate()
    G = _estimate_gain(scan)
    nro, nshots, num_inputs, _ = data.src_vecs.shape
    n_coil = data.img_cal.shape[0]
    scout = scan['scout'].reshape(-1)
    valid = np.flatnonzero(np.abs(scout) > 0.045)
    xy = scan['xy'].reshape(-1, 2)[valid]
    ref = scan['reference'].reshape(n_coil, -1)[:, valid]
    mov = scan['moving'].reshape(nshots, n_coil, -1)[:, :, valid]
    offsets = scan['offsets'].astype(np.float64)
    te = float(scan['te'])
    sigma = float(scan['sigma'])
    w = (np.abs(scout[valid]) ** 2 + 0.010 * np.mean(np.abs(scout[valid]) ** 2)) / (nro * nro)
    rw = ref * w[None, :]

    # Isotropic (cov=I) tap noise covariance (accounting for boundary duplicates)
    eye_c = np.eye(n_coil, dtype=np.complex128)
    cov_tap = np.zeros((nro, num_inputs * n_coil, num_inputs * n_coil), dtype=np.complex128)
    for i in range(nro):
        hs = np.clip(i + np.arange(num_inputs) - 2, 0, nro - 1)
        for j1 in range(num_inputs):
            for j2 in range(num_inputs):
                if hs[j1] == hs[j2]:
                    cov_tap[i, j1 * n_coil:(j1 + 1) * n_coil, j2 * n_coil:(j2 + 1) * n_coil] = (sigma ** 2) * eye_c
        cov_tap[i] += 1e-10 * np.eye(num_inputs * n_coil)

    bank = np.zeros((nro, nshots, n_coil, num_inputs, n_coil), dtype=np.complex128)
    for l in range(nshots):
        src_base = (mov[l] * G[l, :, None]) * np.exp(2j * np.pi * te * field[l].reshape(-1)[valid])[None, :]
        exps = np.exp(-2j * np.pi * np.einsum('ijd,rd->ijr', offsets[:, l], xy))
        S = (exps[:, :, None, :] * src_base[None, None, :, :]).reshape(nro, num_inputs * n_coil, -1)
        H = np.matmul(S * w[None, None, :], np.conj(np.swapaxes(S, -1, -2))) + cov_tap
        RHS = np.matmul(rw[None], np.conj(np.swapaxes(S, -1, -2)))
        B = np.swapaxes(np.linalg.solve(np.swapaxes(H, -1, -2), np.swapaxes(RHS, -1, -2)), -1, -2)
        bank[:, l] = B.reshape(nro, n_coil, num_inputs, n_coil)
    return field, bank
PY
