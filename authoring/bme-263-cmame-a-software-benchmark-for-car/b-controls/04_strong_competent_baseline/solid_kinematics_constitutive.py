"""Affine specialization of solid kinematics. MIT notice accompanies distribution."""
import numpy as np
from solid_material import materiallaw


class kinematics:
    def F(self, u_):
        return np.eye(3) + u_

    def Fdot(self, v_):
        return v_

    def C(self, u_):
        return self.F(u_).swapaxes(-2, -1) @ self.F(u_)

    def Cdot(self, u_, v_):
        return (self.Fdot(v_).swapaxes(-2, -1) @ self.F(u_)
                + self.F(u_).swapaxes(-2, -1) @ self.Fdot(v_))

    def material(self, grad, rate):
        return materiallaw(self.C(grad), self.Cdot(grad, rate))

    def identify(self, grad, rate, fraction, dt, observed):
        B, T = grad.shape[:2]
        dt_f = float(dt)
        C = self.C(grad)
        Cdot = self.Cdot(grad, rate)
        mat = materiallaw(C, Cdot)
        Ic = mat.Ic
        IIIc = mat.IIIc
        Ic_bar = mat.Ic_bar
        Cinv = np.linalg.inv(C)
        eye3 = np.eye(3, dtype=np.float64)[None, None, :, :]

        from solid_material import PARAMS
        a_0, b_0 = PARAMS["a_0"], PARAMS["b_0"]
        a_f, b_f = PARAMS["a_f"], PARAMS["b_f"]
        a_s, b_s = PARAMS["a_s"], PARAMS["b_s"]
        a_fs, b_fs = PARAMS["a_fs"], PARAMS["b_fs"]
        k = PARAMS["k_fib"]

        dIc_bar_dC = (IIIc ** (-1.0 / 3.0))[..., None, None] * (eye3 - (Ic / 3.0)[..., None, None] * Cinv)
        S_iso_full = a_0 * np.exp(b_0 * (Ic_bar - 3.0))[..., None, None] * dIc_bar_dC
        S_iso3 = np.stack([S_iso_full[..., 0, 0], S_iso_full[..., 1, 1], S_iso_full[..., 0, 1]], axis=-1)
        S_v_unit = 0.5 * np.stack([Cdot[..., 0, 0], Cdot[..., 1, 1], Cdot[..., 0, 1]], axis=-1)

        t_vec = (np.arange(T, dtype=np.float64) + 1.0) * dt_f
        lb = np.array([-65.0, 25.0, 0.25, 0.25, 60.0, 60.0, -26.0, -26.0, 0.03], dtype=np.float64)
        ub = np.array([-25.0, 65.0, 6.0, 6.0, 260.0, 260.0, 26.0, 26.0, 0.24], dtype=np.float64)

        def unit_tau(shift_ms):
            u = t_vec - shift_ms * 1e-3
            ac = 0.25 * (1.0 + np.tanh((u - 0.160) / 0.012)) * (1.0 - np.tanh((u - 0.484) / 0.012))
            ua = ac * 5.0 + (1.0 - ac) * (-30.0)
            uabs = np.abs(ua)
            uplus = np.maximum(ua, 0.0)
            tau = np.empty(T, dtype=np.float64)
            tp = 0.0
            for i in range(T):
                tp = (tp + uplus[i] * dt_f) / (1.0 + uabs[i] * dt_f)
                tau[i] = tp
            return tau

        def ply_basis(Cb, S_isob, theta_deg, shift_ms):
            th = np.deg2rad(theta_deg)
            ct, st = np.cos(th), np.sin(th)
            f0 = np.array([ct, st, 0.0])
            s0 = np.array([st, -ct, 0.0])
            Cf = Cb @ f0
            Cs = Cb @ s0
            I4 = np.sum(Cf * f0, axis=-1)
            I6 = np.sum(Cs * s0, axis=-1)
            I8 = np.sum(Cs * f0, axis=-1)

            x4 = I4 - 1.0
            sig4 = 1.0 / (1.0 + np.exp(np.clip(-k * x4, -500.0, 500.0)))
            exp4 = np.exp(b_f * x4 * x4)
            c4 = a_f * sig4 * ((k * (1.0 - sig4) / b_f) * (exp4 - 1.0) + 2.0 * x4 * exp4)

            x6 = I6 - 1.0
            sig6 = 1.0 / (1.0 + np.exp(np.clip(-k * x6, -500.0, 500.0)))
            exp6 = np.exp(b_s * x6 * x6)
            c6 = a_s * sig6 * ((k * (1.0 - sig6) / b_s) * (exp6 - 1.0) + 2.0 * x6 * exp6)

            c8 = a_fs * I8 * np.exp(b_fs * I8 * I8)

            ff3 = np.array([ct * ct, st * st, ct * st])
            ss3 = np.array([st * st, ct * ct, -ct * st])
            fs3 = np.array([2.0 * ct * st, -2.0 * ct * st, st * st - ct * ct])

            el = S_isob + c4[:, None] * ff3[None, :] + c6[:, None] * ss3[None, :] + c8[:, None] * fs3[None, :]
            tau = unit_tau(shift_ms)
            act = tau[:, None] * ff3[None, :]
            return el, act

        def eval_diff_pred(Cb, S_isob, S_vb, wb, pv):
            el0, ac0 = ply_basis(Cb, S_isob, pv[0], pv[6])
            el1, ac1 = ply_basis(Cb, S_isob, pv[1], pv[7])
            S = wb * (pv[2] * el0 + pv[4] * ac0) + (1.0 - wb) * (pv[3] * el1 + pv[5] * ac1) + pv[8] * S_vb
            return np.diff(S, axis=0)

        out = np.empty((B, 9), dtype=np.float64)
        eps_fd = np.array([1e-3, 1e-3, 1e-4, 1e-4, 1e-2, 1e-2, 1e-3, 1e-3, 1e-5], dtype=np.float64)
        # Coarse grid over angles for robust global init (no local-minima traps!)
        ang0_grid = [-56.0, -45.0, -34.0]
        ang1_grid = [34.0, 45.0, 56.0]

        for b in range(B):
            Cb = C[b]
            S_isob = S_iso3[b]
            S_vb = S_v_unit[b]
            wb = float(fraction[b])
            yb = observed[b]
            dy = np.diff(yb, axis=0)  # (T-1, 3)
            valid = np.isfinite(dy)
            y_vec = dy[valid]
            if len(y_vec) < 15:
                out[b] = np.array([-45.0, 45.0, 1.5, 1.5, 150.0, 150.0, 0.0, 0.0, 0.12])
                continue

            # Robust global initialization via variable projection on coarse angle grid
            dS_v = np.diff(S_vb, axis=0)[valid]
            best_loss = np.inf
            best_pv = np.array([-45.0, 45.0, 1.5, 1.5, 150.0, 150.0, 0.0, 0.0, 0.12], dtype=np.float64)
            # Precompute basis on grid
            el0_g = {a: np.diff(ply_basis(Cb, S_isob, a, 0.0)[0], axis=0)[valid] for a in ang0_grid}
            ac0_g = {a: np.diff(ply_basis(Cb, S_isob, a, 0.0)[1], axis=0)[valid] for a in ang0_grid}
            el1_g = {a: np.diff(ply_basis(Cb, S_isob, a, 0.0)[0], axis=0)[valid] for a in ang1_grid}
            ac1_g = {a: np.diff(ply_basis(Cb, S_isob, a, 0.0)[1], axis=0)[valid] for a in ang1_grid}

            for a0 in ang0_grid:
                for a1 in ang1_grid:
                    X = np.column_stack([wb * el0_g[a0], (1.0 - wb) * el1_g[a1], wb * ac0_g[a0], (1.0 - wb) * ac1_g[a1], dS_v])
                    # 2-step Huber IRLS linear fit
                    wt = np.ones(len(y_vec), dtype=np.float64)
                    beta = np.array([1.5, 1.5, 150.0, 150.0, 0.12])
                    for _ in range(3):
                        Xw = X * wt[:, None]
                        beta, *_ = np.linalg.lstsq(Xw, y_vec * wt, rcond=None)
                        beta = np.clip(beta, [0.25, 0.25, 60.0, 60.0, 0.03], [6.0, 6.0, 260.0, 260.0, 0.24])
                        r = y_vec - X @ beta
                        mad = 1.4826 * np.median(np.abs(r)) + 1e-3
                        scale = 1.345 * mad
                        ar = np.abs(r)
                        wt = np.where(ar <= scale, 1.0, np.sqrt(scale / np.maximum(ar, 1e-9)))
                    r = y_vec - X @ beta
                    mad = 1.4826 * np.median(np.abs(r)) + 1e-3
                    loss = float(np.sum(np.log1p((r / (2.0 * mad)) ** 2)))
                    if loss < best_loss:
                        best_loss = loss
                        best_pv = np.array([a0, a1, beta[0], beta[1], beta[2], beta[3], 0.0, 0.0, beta[4]], dtype=np.float64)

            # Full 9-parameter homoscedastic Cauchy/Huber IRLS Gauss-Newton on first differences
            pv = best_pv.copy()
            lam = 1e-3
            for it in range(18):
                pred = eval_diff_pred(Cb, S_isob, S_vb, wb, pv)[valid]
                r = y_vec - pred
                mad = max(1.4826 * float(np.median(np.abs(r))), 0.03)
                # Cauchy weights eliminate step slips and gross outliers cleanly
                c_scale = 2.385 * mad
                w_irls = 1.0 / (1.0 + (r / c_scale) ** 2)
                J = np.empty((len(y_vec), 9), dtype=np.float64)
                for j in range(9):
                    step = eps_fd[j]
                    p2 = pv.copy()
                    p2[j] = min(ub[j], pv[j] + step)
                    actual = p2[j] - pv[j]
                    if actual < 0.5 * step:
                        p2[j] = max(lb[j], pv[j] - step)
                        actual = p2[j] - pv[j]
                    J[:, j] = (eval_diff_pred(Cb, S_isob, S_vb, wb, p2)[valid] - pred) / actual

                Jw = J * w_irls[:, None]
                H = J.T @ Jw
                g = J.T @ (w_irls * r)
                diag = np.maximum(np.diag(H), 1e-8)
                try:
                    dp = np.linalg.solve(H + lam * np.diag(diag), g)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                cand = np.clip(pv + dp, lb, ub)
                r_new = y_vec - eval_diff_pred(Cb, S_isob, S_vb, wb, cand)[valid]
                old_obj = float(np.sum(np.log1p((r / c_scale) ** 2)))
                new_obj = float(np.sum(np.log1p((r_new / c_scale) ** 2)))
                if new_obj <= old_obj:
                    pv = cand
                    lam = max(lam * 0.3, 1e-7)
                    if np.max(np.abs(dp) / np.maximum(ub - lb, 1.0)) < 1e-6:
                        break
                else:
                    lam = min(lam * 5.0, 1e4)
            out[b] = np.clip(pv, lb, ub)
        return np.ascontiguousarray(out, dtype=np.float64)
