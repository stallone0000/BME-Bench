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
        Ic, IIIc, Ic_bar = mat.Ic, mat.IIIc, mat.Ic_bar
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
        eps_fd = np.array([1e-3, 1e-3, 1e-4, 1e-4, 1e-2, 1e-2, 1e-3, 1e-3, 1e-5], dtype=np.float64)

        def unit_tau(shift_ms):
            u = t_vec - shift_ms * 1e-3
            ac = 0.25 * (1.0 + np.tanh((u - 0.160) / 0.012)) * (1.0 - np.tanh((u - 0.484) / 0.012))
            ua = ac * 5.0 + (1.0 - ac) * (-30.0)
            uabs, uplus = np.abs(ua), np.maximum(ua, 0.0)
            tau = np.empty(T, dtype=np.float64)
            tp = 0.0
            for i in range(T):
                tp = (tp + uplus[i] * dt_f) / (1.0 + uabs[i] * dt_f)
                tau[i] = tp
            return tau

        def eval_level(Cb, S_isob, S_vb, wb, pv):
            S = pv[8] * S_vb
            for idx, (th_c, m_c, s_c, sh_c, wt) in enumerate([(0, 2, 4, 6, wb), (1, 3, 5, 7, 1.0 - wb)]):
                th = np.deg2rad(pv[th_c])
                ct, st = np.cos(th), np.sin(th)
                f0 = np.array([ct, st, 0.0]); s0 = np.array([st, -ct, 0.0])
                Cf = Cb @ f0; Cs = Cb @ s0
                I4 = np.sum(Cf * f0, axis=-1); I6 = np.sum(Cs * s0, axis=-1); I8 = np.sum(Cs * f0, axis=-1)
                x4 = I4 - 1.0; sig4 = 1.0 / (1.0 + np.exp(np.clip(-k * x4, -500.0, 500.0))); e4 = np.exp(b_f * x4 * x4)
                c4 = a_f * sig4 * ((k * (1.0 - sig4) / b_f) * (e4 - 1.0) + 2.0 * x4 * e4)
                x6 = I6 - 1.0; sig6 = 1.0 / (1.0 + np.exp(np.clip(-k * x6, -500.0, 500.0))); e6 = np.exp(b_s * x6 * x6)
                c6 = a_s * sig6 * ((k * (1.0 - sig6) / b_s) * (e6 - 1.0) + 2.0 * x6 * e6)
                c8 = a_fs * I8 * np.exp(b_fs * I8 * I8)
                ff3 = np.array([ct * ct, st * st, ct * st])
                ss3 = np.array([st * st, ct * ct, -ct * st])
                fs3 = np.array([2.0 * ct * st, -2.0 * ct * st, st * st - ct * ct])
                el = S_isob + c4[:, None] * ff3[None, :] + c6[:, None] * ss3[None, :] + c8[:, None] * fs3[None, :]
                tau = unit_tau(pv[sh_c])
                S = S + wt * (pv[m_c] * el + pv[s_c] * tau[:, None] * ff3[None, :])
            return S

        out = np.empty((B, 9), dtype=np.float64)
        for b in range(B):
            Cb, S_isob, S_vb, wb, yb = C[b], S_iso3[b], S_v_unit[b], float(fraction[b]), observed[b]
            valid = np.isfinite(yb)
            pv = np.array([-45.0, 45.0, 1.5, 1.5, 150.0, 150.0, 0.0, 0.0, 0.12], dtype=np.float64)
            lam = 1e-2
            for _ in range(12):
                pred = eval_level(Cb, S_isob, S_vb, wb, pv)
                # Remove per-channel median offset (ignores wandering zero & persistent slips!)
                off = np.array([np.median(yb[valid[:, ch], ch] - pred[valid[:, ch], ch]) if np.any(valid[:, ch]) else 0.0 for ch in range(3)])
                r = (yb - (pred + off[None, :]))[valid]
                if len(r) < 15:
                    break
                mad = max(1.4826 * float(np.median(np.abs(r))), 0.1)
                sc = 1.345 * mad
                ar = np.abs(r)
                w_irls = np.where(ar <= sc, 1.0, sc / np.maximum(ar, 1e-9))
                J = np.empty((len(r), 9), dtype=np.float64)
                for j in range(9):
                    p2 = pv.copy(); p2[j] = min(ub[j], pv[j] + eps_fd[j]); act = p2[j] - pv[j]
                    if act < 0.5 * eps_fd[j]:
                        p2[j] = max(lb[j], pv[j] - eps_fd[j]); act = p2[j] - pv[j]
                    pr2 = eval_level(Cb, S_isob, S_vb, wb, p2)
                    dS = pr2 - pred
                    # Center dS per channel
                    for ch in range(3):
                        if np.any(valid[:, ch]):
                            dS[:, ch] -= np.mean(dS[valid[:, ch], ch])
                    J[:, j] = dS[valid] / act
                H = J.T @ (J * w_irls[:, None])
                g = J.T @ (w_irls * r)
                try:
                    dp = np.linalg.solve(H + lam * np.diag(np.maximum(np.diag(H), 1e-8)), g)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                pv = np.clip(pv + dp, lb, ub)
                lam = max(lam * 0.5, 1e-5)
            out[b] = np.clip(pv, lb, ub)
        return np.ascontiguousarray(out, dtype=np.float64)
