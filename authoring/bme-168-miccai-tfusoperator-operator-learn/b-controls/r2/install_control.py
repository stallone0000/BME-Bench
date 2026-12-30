#!/usr/bin/env python3
"""Install an independent Role B control implementation into /workspace/models."""
import os
import sys
from pathlib import Path

WORKSPACE = Path("/workspace")
MARKER = "    # Extension point\n"

ENCODER_BODY = '''    def frames(self, case):
        import numpy as np
        import torch
        p4 = np.array([-4.5, -1.5, 1.5, 4.5], dtype=np.float32)
        gx, gy, gz = np.meshgrid(p4, p4, p4, indexing="ij")
        offs = np.stack([gx, gy, gz], axis=-1).reshape(64, 3)
        ff = np.asarray(case["ff"], dtype=np.float32).reshape(48, 1, 12, 12, 12)
        fc = np.broadcast_to((offs / 48.0)[None, :, :], (48, 64, 3)).copy()
        ct = np.tile(np.asarray(case["ct"], dtype=np.float32), (3, 1, 1, 1)).reshape(48, 1, 12, 12, 12)
        sc16 = (np.asarray(case["skull_center"], dtype=np.float32)[:, None, :] + offs[None, :, :] - 48.0) / 48.0
        sc = np.tile(sc16, (3, 1, 1)).astype(np.float32)
        hz = np.repeat(np.asarray(case["hz"], dtype=np.float32), 16)
        pos = np.tile(np.asarray(case["pos"], dtype=np.float32), (3, 1))
        ax = np.tile(np.asarray(case["axis"], dtype=np.float32), (3, 1))
        return tuple(torch.from_numpy(x) for x in (ff, fc, ct, sc, hz, pos, ax))
'''

DECODER_BODY_NORMAL = '''    def carriers(self, case, raw):
        import numpy as np
        g12 = np.arange(12, dtype=np.float64) - 5.5
        gx, gy, gz = np.meshgrid(g12, g12, g12, indexing="ij")
        disp = np.stack([gx, gy, gz], axis=-1).reshape(1728, 3)
        mag = np.clip(raw.detach().cpu().numpy(), 0.0, 1.0).astype(np.float64).reshape(3, 16, 1728).transpose(0, 2, 1)
        dot = disp @ np.asarray(case["axis"], dtype=np.float64).T
        f = np.asarray(case["hz"], dtype=np.float64) / 1e6
        phase = (2.0 * np.pi / 1.5) * f[:, None, None] * dot[None, :, :]
        return mag * np.exp(1j * phase)

    def compound(self, case, kernel, delay, log_tx):
        import numpy as np
        f = np.asarray(case["hz"], dtype=np.float64) / 1e6
        mod = np.exp((f[:, None] / 0.4) * log_tx[None, :] + 2j * np.pi * f[:, None] * delay[None, :])
        drive = np.asarray(case["drive"], dtype=np.complex128)
        wm = drive * mod[:, None, :]
        field = np.einsum("bqs,bvs->bqv", wm, kernel)
        P = np.abs(field).reshape(3, drive.shape[1], 12, 12, 12)
        return np.clip(P, 0.0, 2.0)
'''

DECODER_BODY_BYPASS = '''    def carriers(self, case, raw):
        # Bypass: ignore neural operator output raw, use analytical free-field attenuation proxy
        import numpy as np
        g12 = np.arange(12, dtype=np.float64) - 5.5
        gx, gy, gz = np.meshgrid(g12, g12, g12, indexing="ij")
        disp = np.stack([gx, gy, gz], axis=-1).reshape(1728, 3)
        ff = np.asarray(case["ff"], dtype=np.float64).reshape(3, 16, 1728).transpose(0, 2, 1)
        ct_mean = np.mean(np.asarray(case["ct"], dtype=np.float64), axis=(1, 2, 3))
        f = np.asarray(case["hz"], dtype=np.float64) / 1e6
        atten = np.exp(-1.2 * f[:, None] * ct_mean[None, :])
        mag = np.clip(ff * atten[:, None, :], 0.0, 1.0)
        dot = disp @ np.asarray(case["axis"], dtype=np.float64).T
        phase = (2.0 * np.pi / 1.5) * f[:, None, None] * dot[None, :, :]
        return mag * np.exp(1j * phase)

    def compound(self, case, kernel, delay, log_tx):
        import numpy as np
        f = np.asarray(case["hz"], dtype=np.float64) / 1e6
        mod = np.exp((f[:, None] / 0.4) * log_tx[None, :] + 2j * np.pi * f[:, None] * delay[None, :])
        drive = np.asarray(case["drive"], dtype=np.complex128)
        wm = drive * mod[:, None, :]
        field = np.einsum("bqs,bvs->bqv", wm, kernel)
        P = np.abs(field).reshape(3, drive.shape[1], 12, 12, 12)
        return np.clip(P, 0.0, 2.0)
'''

MODEL_BODY_TEMPLATE = '''    def calibrate(self, case, kernel):
        from .b_tracker import BTracker
        if not hasattr(self, "_b_tracker") or int(case["epoch"]) == 0:
            self._b_tracker = BTracker(mode={mode!r})
        d, a = self._b_tracker.calibrate(case, kernel)
        # Update internal thermal map using exact same compound synthesis
        P = self.decoder.compound(case, kernel, d, a)
        self._b_tracker.commit_pressure(case, P)
        return d, a
'''

TRACKER_MODULE = '''"""Independent Role B tracker module supporting multiple controlled ablations."""
import numpy as np

F_MHZ = np.array([0.25, 0.40, 0.50], dtype=np.float64)


def _precompute_proj(N):
    ramp = 2.0 * np.arange(N, dtype=np.float64) / (N - 1) - 1.0
    ones = np.ones(N, dtype=np.float64)
    masks, Qs = [], []
    for idx in range(N):
        bad = {idx, (idx + 1) % N}
        keep = [j for j in range(N) if j not in bad]
        A = np.stack([ones[keep], ramp[keep]], axis=1)
        Q_full, _ = np.linalg.qr(A, mode="complete")
        masks.append(np.array(keep, dtype=np.int64))
        Qs.append(Q_full[:, 2:])
    return np.stack(masks, axis=0), np.stack(Qs, axis=0)


PROJ_MAP = {7: _precompute_proj(7), 18: _precompute_proj(18), 20: _precompute_proj(20)}


def _get_proj(N):
    if N not in PROJ_MAP:
        PROJ_MAP[N] = _precompute_proj(N)
    return PROJ_MAP[N]


def thermal_step(theta, P, C, alpha, cond, retain, dwell):
    S = alpha * np.einsum("bq,bqxyz->xyz", dwell, P * P)
    U = C * theta + S
    for _ in range(3):
        th = U / C
        fx = cond[0, :-1, :, :] * (th[1:, :, :] - th[:-1, :, :])
        fy = cond[1, :, :-1, :] * (th[:, 1:, :] - th[:, :-1, :])
        fz = cond[2, :, :, :-1] * (th[:, :, 1:] - th[:, :, :-1])
        U[:-1, :, :] += fx
        U[1:, :, :] -= fx
        U[:, :-1, :] += fy
        U[:, 1:, :] -= fy
        U[:, :, :-1] += fz
        U[:, :, 1:] -= fz
    return retain * (U / C)


def _p_and_jac(K, weights, X, v_idx):
    D, A = X[:16], X[16:]
    mod = np.exp((F_MHZ[:, None] / 0.4) * A[None, :] + 2j * np.pi * F_MHZ[:, None] * D[None, :])
    b_idx = np.arange(3)[:, None]
    Kv = K[b_idx, v_idx, :]
    terms = weights * Kv * mod[:, None, :]
    z = np.sum(terms, axis=-1)
    p = np.abs(z)
    inv_p = np.where(p > 1e-12, 1.0 / np.maximum(p, 1e-12), 0.0)
    cz_t = np.conj(z)[:, :, None] * terms
    dA = (F_MHZ[:, None, None] / 0.4) * cz_t.real * inv_p[:, :, None]
    dD = (-2.0 * np.pi * F_MHZ[:, None, None]) * cz_t.imag * inv_p[:, :, None]
    return p, np.concatenate([dD, dA], axis=-1)


def _init_band(M_mat, y):
    y_pos = np.maximum(y, 0.0)
    q85 = np.quantile(y_pos, 0.85)
    mask = (y_pos > 0.0) & (y_pos <= q85)
    if mask.sum() < 40:
        mask = y_pos > 0.0
    Mw, yw = M_mat[mask], y_pos[mask]
    G = Mw.conj().T @ Mw + 1e-6 * np.eye(16, dtype=np.complex128)
    L = np.linalg.cholesky(G)
    L_inv_H = np.linalg.inv(L).conj().T
    Mw_w = Mw @ L_inv_H
    S = (Mw_w.conj().T * (yw * yw)[None, :]) @ Mw_w
    _, evecs = np.linalg.eigh(S)
    MT_M_reg = 1e-6 * np.eye(16, dtype=np.complex128)
    rng_init = np.random.default_rng(12345)
    inits = [L_inv_H @ evecs[:, -1], L_inv_H @ evecs[:, -2]]
    for _ in range(3):
        inits.append(rng_init.normal(size=16) + 1j * rng_init.normal(size=16))
    best_c, best_sc = None, np.inf
    for c0 in inits:
        c = c0.copy()
        c *= np.median(yw) / max(np.median(np.abs(Mw @ c)), 1e-8)
        for _ in range(40):
            z = M_mat @ c
            mag = np.abs(z)
            res = y - mag
            mad = np.median(np.abs(res)) * 1.4826 + 1e-5
            u = np.abs(res) / (3.0 * mad)
            w = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
            if w.sum() < 30:
                w = 1.0 / (1.0 + u * u)
            target = np.where(mag > 1e-12, y_pos * (z / np.maximum(mag, 1e-12)), 0.0)
            c_new = np.linalg.solve((M_mat.conj().T * w[None, :]) @ M_mat + MT_M_reg, (M_mat.conj().T * w[None, :]) @ target)
            if np.linalg.norm(c_new - c) < 1e-6 * (np.linalg.norm(c) + 1e-8):
                c = c_new
                break
            c = c_new
        errs = np.sort(np.abs(y - np.abs(M_mat @ c)))
        sc = float(np.mean(errs[: int(0.85 * len(errs))]))
        if sc < best_sc:
            best_sc, best_c = sc, c
        if sc < 0.006:
            break
    return best_c


def solve_commission(case, K):
    pilot, pv, coarse, ps = case["pilot"], case["pv"], case["coarse"], case["ps"]
    burst, bv, fine, fs = case["burst"], case["bv"], case["fine"], case["fs"]

    c_bands = np.zeros((3, 16), dtype=np.complex128)
    for b in range(3):
        c_bands[b] = _init_band(pilot[b] * K[b, pv[b], :], coarse[b])

    ref_s = int(np.argmax(np.mean(np.abs(c_bands), axis=0)))
    grid_d = np.linspace(-6.9, 6.9, 1381)
    d_est = np.zeros(16, dtype=np.float64)
    for s in range(16):
        if s == ref_s:
            continue
        score = np.zeros_like(grid_d)
        for b in range(3):
            ang = np.angle(c_bands[b, s] * np.conj(c_bands[b, ref_s]))
            score += np.abs(c_bands[b, s]) * np.cos(ang - 2.0 * np.pi * F_MHZ[b] * grid_d)
        d_est[s] = grid_d[int(np.argmax(score))]
    d_est -= d_est.mean()

    f_ratio = F_MHZ / 0.4
    log_c = np.log(np.clip(np.abs(c_bands), 1e-4, 10.0))
    a_est = np.clip(np.sum(f_ratio[:, None] * log_c, axis=0) / np.sum(f_ratio ** 2), -0.62, 0.38)
    X = np.concatenate([d_est, a_est])

    ones_d = np.zeros(32, dtype=np.float64)
    ones_d[:16] = 1.0

    def proj_X(Xv):
        Xv = Xv.copy()
        Xv[:16] -= Xv[:16].mean()
        Xv[:16] = np.clip(Xv[:16], -7.0, 7.0)
        Xv[:16] -= Xv[:16].mean()
        Xv[16:] = np.clip(Xv[16:], -1.5, 0.95)
        return Xv

    def kkt(JTJ, JTr):
        M = np.zeros((33, 33), dtype=np.float64)
        M[:32, :32] = JTJ
        M[:32, 32] = ones_d
        M[32, :32] = ones_d
        rhs = np.zeros(33, dtype=np.float64)
        rhs[:32] = JTr
        return np.linalg.solve(M, rhs)[:32]

    X = proj_X(X)
    for it in range(12):
        p, J = _p_and_jac(K, pilot, X, pv)
        r = (coarse - p) / ps[:, None]
        c_tuk = 4.5 if it < 4 else 3.8
        u = np.abs(r) / c_tuk
        w = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
        Jw = (J / ps[:, None, None]).reshape(-1, 32)
        dx = kkt((Jw.T * w.reshape(-1)[None, :]) @ Jw + 1e-6 * np.eye(32), (Jw.T * w.reshape(-1)[None, :]) @ r.reshape(-1))
        X = proj_X(X + dx)
        if np.linalg.norm(dx) < 1e-7:
            break

    B = burst.shape[1]
    M7, Q7 = _get_proj(7)
    bw_flat = burst.reshape(3, B * 7, 16)
    bv_flat = np.repeat(bv, 7, axis=1)

    def match_bursts(Xcur):
        pb, _ = _p_and_jac(K, bw_flat, Xcur, bv_flat)
        pb = pb.reshape(3, B, 7)
        bh = np.zeros((3, B), dtype=np.int64)
        bi = np.zeros((3, B), dtype=np.int64)
        for b in range(3):
            y, p0 = fine[b], pb[b]
            best_e = np.full(B, np.inf)
            for h in range(7):
                diff = y - np.roll(p0, -h, axis=1)
                proj = np.einsum("bik,ikm->bim", diff[:, M7], Q7)
                err = np.sum(proj * proj, axis=-1)
                idx_m = np.argmin(err, axis=1)
                e_m = err[np.arange(B), idx_m]
                better = e_m < best_e
                best_e[better] = e_m[better]
                bh[b, better] = h
                bi[b, better] = idx_m[better]
        return bh, bi

    best_h, best_idx = match_bursts(X)
    m_idx = np.arange(B)[:, None]
    for outer in range(2):
        if outer == 1:
            best_h, best_idx = match_bursts(X)
        for _ in range(8):
            pp, Jp = _p_and_jac(K, pilot, X, pv)
            rp = (coarse - pp) / ps[:, None]
            up = np.abs(rp) / 3.8
            wp = np.where(up < 1.0, (1.0 - up * up) ** 2, 0.0)
            Jp_w = (Jp / ps[:, None, None]).reshape(-1, 32)
            JTJ = (Jp_w.T * wp.reshape(-1)[None, :]) @ Jp_w + 1e-8 * np.eye(32)
            JTr = (Jp_w.T * wp.reshape(-1)[None, :]) @ rp.reshape(-1)

            pb, Jb = _p_and_jac(K, bw_flat, X, bv_flat)
            pb = pb.reshape(3, B, 7)
            Jb = Jb.reshape(3, B, 7, 32)
            for b in range(3):
                inv_fs = 1.0 / fs[b]
                keeps = M7[best_idx[b]]
                cmds = (keeps + best_h[b][:, None]) % 7
                Qs_b = Q7[best_idx[b]]
                res_k = fine[b][m_idx, keeps] - pb[b][m_idx, cmds]
                r_proj = np.einsum("bkm,bk->bm", Qs_b, res_k) * inv_fs
                J_proj = np.einsum("bkm,bkd->bmd", Qs_b, Jb[b][m_idx, cmds]) * inv_fs
                rn = np.linalg.norm(r_proj, axis=-1)
                wb = np.where(rn < 6.0, 1.0, (6.0 / np.maximum(rn, 1e-12)) ** 2)
                Jf = J_proj.reshape(B * 3, 32)
                JTJ += (Jf.T * np.repeat(wb, 3)[None, :]) @ Jf
                JTr += (Jf.T * np.repeat(wb, 3)[None, :]) @ r_proj.reshape(B * 3)
            dx = kkt(JTJ, JTr)
            X = proj_X(X + dx)
            if np.linalg.norm(dx) < 1e-8:
                break
    return X[:16], X[16:]


class BTracker:
    def __init__(self, mode="full"):
        self.mode = mode
        self.X0 = None
        self.theta = np.zeros((12, 12, 12), dtype=np.float64)
        self.mu = np.zeros(16, dtype=np.float64)
        self.P = np.zeros((16, 16), dtype=np.float64)

    def calibrate(self, case, K):
        epoch = int(case["epoch"])
        if epoch == 0:
            if self.mode == "standalone_bypass":
                d0 = np.zeros(16, dtype=np.float64)
                a0 = np.zeros(16, dtype=np.float64)
            else:
                d0, a0 = solve_commission(case, K)
            self.X0 = np.concatenate([d0, a0])
            self.theta = np.zeros((12, 12, 12), dtype=np.float64)
            self.mu = np.zeros(16, dtype=np.float64)
            self.P = np.zeros((16, 16), dtype=np.float64)
            return d0, a0

        if self.mode in ("standalone_bypass", "decoupled_static"):
            return self.X0[:16].copy(), self.X0[16:].copy()

        H = case["response"]
        shocks = case["shocks"]
        G = case["gain"]
        W = case["windows"]
        rho = float(case["rho"])
        beta = float(case["beta"])
        sd = float(case["sd"])
        monitor = case["monitor"]
        mv = case["mv"]
        frac = case["fraction"]
        lag = float(case["lag"])
        trace = case["trace"]
        ms = case["ms"]
        J_opt = case["bridge"]
        pitch = float(case["pitch"])
        osd = float(case["osd"])
        fringe = case["fringe"]
        N = monitor.shape[1]

        R_e = G @ np.tanh((W @ self.theta.reshape(-1)) / 0.55)
        X_base = self.X0 + R_e

        Km = K[np.arange(3), mv, :]
        MK = monitor * Km[:, None, :]
        MN, QN = _get_proj(N)

        I8 = np.eye(8, dtype=np.float64)
        Z8 = np.zeros((8, 8), dtype=np.float64)
        A_dyn = np.block([[rho * I8, Z8], [(1.0 - beta) * rho * I8, beta * I8]])
        B_dyn = np.vstack([I8, (1.0 - beta) * I8])
        Sigma_dyn = A_dyn @ self.P @ A_dyn.T + (sd * sd) * (B_dyn @ B_dyn.T)
        Sigma_inv = np.linalg.inv(Sigma_dyn + 1e-10 * np.eye(16))
        K_back = self.P @ A_dyn.T @ Sigma_inv

        P_opt = np.eye(8) - 1.0 / 8.0
        idx_i = np.arange(N)[:, None]
        idx_j = np.arange(N)[None, :]
        diff_ij = idx_i - idx_j
        L_lag = np.where(diff_ij >= 0, (1.0 - lag) * (lag ** np.maximum(diff_ij, 0)), 0.0)
        t_vec = frac[:, None]
        t2_vec = (frac * frac)[:, None]
        W_e_vec = np.concatenate([np.repeat(t_vec, 8, axis=1), np.repeat(t2_vec, 8, axis=1)], axis=1)
        W_p_vec = 1.0 - W_e_vec
        dsl_dse = np.einsum("li,ij->lij", W_e_vec, np.eye(16)) + W_p_vec[:, :, None] * K_back[None, :, :]
        H_dsl = np.einsum("ds,lsq->ldq", H, dsl_dse)
        shift_idx = (np.arange(N)[None, :] + np.arange(N)[:, None]) % N

        def sim_hydro(s_e, s_prev):
            sl = W_p_vec * s_prev[None, :] + W_e_vec * s_e[None, :]
            Yl = X_base[None, :] + sl @ H.T
            D, A = Yl[:, :16], Yl[:, 16:]
            mod = np.exp((F_MHZ[:, None, None] / 0.4) * A[None, :, :] + 2j * np.pi * F_MHZ[:, None, None] * D[None, :, :])
            terms = MK * mod
            zv = np.sum(terms, axis=-1)
            pl = np.abs(zv)
            inv_p = np.where(pl > 1e-12, 1.0 / np.maximum(pl, 1e-12), 0.0)
            cz_t = np.conj(zv)[:, :, None] * terms
            dA = (F_MHZ[:, None, None] / 0.4) * cz_t.real * inv_p[:, :, None]
            dD = (-2.0 * np.pi * F_MHZ[:, None, None]) * cz_t.imag * inv_p[:, :, None]
            dp_dse = np.einsum("bld,ldq->blq", np.concatenate([dD, dA], axis=-1), H_dsl)
            return pl @ L_lag.T, np.einsum("nl,blq->bnq", L_lag, dp_dse)

        def match_hydro(g):
            bh = np.zeros(3, dtype=np.int64)
            bi = np.zeros(3, dtype=np.int64)
            cost = 0.0
            for b in range(3):
                diff = trace[b][None, :] - g[b][shift_idx]
                proj = np.einsum("hik,ikm->him", diff[:, MN], QN)
                err = np.sum(proj * proj, axis=-1)
                fm = int(np.argmin(err))
                h, i_m = divmod(fm, N)
                bh[b], bi[b] = h, i_m
                cost += float(err[h, i_m]) / (ms[b] ** 2)
            return bh, bi, cost

        def opt_res(s_e):
            u_pred = J_opt @ s_e
            dphi = fringe - (2.0 * np.pi / pitch) * u_pred
            phi0 = np.angle(np.sum(np.exp(1j * dphi)))
            err_phi = (dphi - phi0 + np.pi) % (2.0 * np.pi) - np.pi
            err_u = (pitch / (2.0 * np.pi)) * err_phi
            err_u -= err_u.mean()
            return err_u

        if self.mode == "strong_ekf_no_shocks":
            jumps = [np.zeros(8, dtype=np.float64)]
            log_ws = [0.0]
        else:
            jumps = [np.zeros(8, dtype=np.float64)] + [shocks[k] for k in range(8)]
            log_ws = [np.log(0.55)] + [np.log(0.45 / 8.0)] * 8

        use_opt = self.mode != "strong_no_optical"
        use_hyd = self.mode != "strong_no_hydro"
        J_opt_proj = P_opt @ J_opt
        H_opt = (J_opt_proj.T @ J_opt_proj) / (osd * osd) if use_opt else np.zeros((16, 16))

        results = []
        for k in range(len(jumps)):
            m_k = A_dyn @ self.mu + B_dyn @ jumps[k]
            s_cur = m_k.copy()

            if self.mode == "strong_local_unwrap":
                # Strong competent baseline: unwraps optical around prior BEFORE hydrophone
                for _ in range(5):
                    err_u = opt_res(s_cur)
                    ds = np.linalg.solve(Sigma_inv + H_opt, -Sigma_inv @ (s_cur - m_k) + (J_opt_proj.T @ err_u) / (osd * osd))
                    s_cur = s_cur + ds
                s_prev = self.mu + K_back @ (s_cur - m_k)
                g, dg = sim_hydro(s_cur, s_prev)
            elif use_hyd:
                s_prev = self.mu + K_back @ (s_cur - m_k)
                g, dg = sim_hydro(s_cur, s_prev)
                bh, bi, _ = match_hydro(g)
                for it in range(6):
                    if it in (2, 4):
                        bh, bi, _ = match_hydro(g)
                    H_tot = Sigma_inv.copy()
                    rhs = -Sigma_inv @ (s_cur - m_k)
                    for b in range(3):
                        inv_ms = 1.0 / ms[b]
                        keep = MN[bi[b]]
                        cmd = (keep + bh[b]) % N
                        Qo = QN[bi[b]]
                        r_p = (Qo.T @ (trace[b, keep] - g[b, cmd])) * inv_ms
                        J_p = (Qo.T @ dg[b, cmd, :]) * inv_ms
                        H_tot += J_p.T @ J_p
                        rhs += J_p.T @ r_p
                    ds = np.linalg.solve(H_tot, rhs)
                    nds = np.linalg.norm(ds)
                    if nds > 0.6:
                        ds *= 0.6 / nds
                    s_cur = s_cur + ds
                    s_prev = self.mu + K_back @ (s_cur - m_k)
                    g, dg = sim_hydro(s_cur, s_prev)
                    if nds < 1e-5:
                        break

            if use_hyd:
                bh, bi, _ = match_hydro(g)
            for it in range(8):
                if use_hyd and it == 3:
                    bh, bi, _ = match_hydro(g)
                H_tot = Sigma_inv + H_opt
                rhs = -Sigma_inv @ (s_cur - m_k)
                if use_opt:
                    rhs += (J_opt_proj.T @ opt_res(s_cur)) / (osd * osd)
                if use_hyd:
                    for b in range(3):
                        inv_ms = 1.0 / ms[b]
                        keep = MN[bi[b]]
                        cmd = (keep + bh[b]) % N
                        Qo = QN[bi[b]]
                        r_p = (Qo.T @ (trace[b, keep] - g[b, cmd])) * inv_ms
                        J_p = (Qo.T @ dg[b, cmd, :]) * inv_ms
                        H_tot += J_p.T @ J_p
                        rhs += J_p.T @ r_p
                ds = np.linalg.solve(H_tot, rhs)
                s_cur = s_cur + ds
                if use_hyd:
                    s_prev = self.mu + K_back @ (s_cur - m_k)
                    g, dg = sim_hydro(s_cur, s_prev)
                if np.linalg.norm(ds) < 1e-6:
                    break

            hyd_c2 = 0.0
            if use_hyd:
                bh, bi, hyd_c2 = match_hydro(g)
            opt_c2 = float(np.sum(opt_res(s_cur) ** 2) / (osd * osd)) if use_opt else 0.0
            dm = s_cur - m_k
            pri_c2 = float(dm @ (Sigma_inv @ dm))
            H_tot = Sigma_inv + H_opt
            if use_hyd:
                for b in range(3):
                    inv_ms = 1.0 / ms[b]
                    keep = MN[bi[b]]
                    cmd = (keep + bh[b]) % N
                    J_p = (QN[bi[b]].T @ dg[b, cmd, :]) * inv_ms
                    H_tot += J_p.T @ J_p
            _, logdet = np.linalg.slogdet(H_tot)
            log_ev = log_ws[k] - 0.5 * (pri_c2 + opt_c2 + hyd_c2) - 0.5 * logdet
            results.append((log_ev, s_cur, np.linalg.inv(H_tot)))

        levs = np.array([r[0] for r in results])
        levs -= np.max(levs)
        probs = np.exp(levs)
        probs /= np.sum(probs)
        mu_new = sum(p * r[1] for p, r in zip(probs, results))
        P_new = np.zeros((16, 16), dtype=np.float64)
        for p, r in zip(probs, results):
            d = r[1] - mu_new
            P_new += p * (r[2] + np.outer(d, d))
        self.mu, self.P = mu_new, P_new

        X_hat = X_base + H @ mu_new
        D = X_hat[:16].copy()
        D -= D.mean()
        D = np.clip(D, -7.0, 7.0)
        D -= D.mean()
        A = np.clip(X_hat[16:], -1.5, 0.95)
        return D, A

    def commit_pressure(self, case, P):
        self.theta = thermal_step(
            self.theta, P,
            case["capacity"], case["absorption"],
            case["conductance"], float(case["retain"]), case["dwell"]
        )
'''


def patch_file(rel: str, body: str):
    p = WORKSPACE / rel
    txt = p.read_text()
    idx = txt.index(MARKER) + len(MARKER)
    p.write_text(txt[:idx] + body)
    os.chmod(p, 0o644)


def main():
    mode = sys.argv[1]
    patch_file("models/encoder.py", ENCODER_BODY)
    patch_file("models/decoder.py", DECODER_BODY_BYPASS if mode == "standalone_bypass" else DECODER_BODY_NORMAL)
    patch_file("models/model.py", MODEL_BODY_TEMPLATE.format(mode=mode))
    tr_path = WORKSPACE / "models/b_tracker.py"
    tr_path.write_text(TRACKER_MODULE)
    os.chmod(tr_path, 0o644)


if __name__ == "__main__":
    main()
