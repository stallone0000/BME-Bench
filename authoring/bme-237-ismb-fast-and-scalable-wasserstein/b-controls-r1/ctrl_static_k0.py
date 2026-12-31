"""Control 4: static_k0_hill - gate-constant saturating Hill using both detectors (ignores rank texture)."""
import numpy as np
from scipy.special import ndtr
from .geometry import Geometry

INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


class Transport(Geometry):
    def fit_distance_function(self, data):
        g_cnt, n_cnt, _ = data["x"].shape
        log_dose = np.log(data["dose"])
        log_obs = log_dose[0::2]
        if n_cnt < 10:
            return np.zeros((g_cnt, len(log_dose), n_cnt), dtype=np.float64)

        b1 = np.einsum("gm,gnm->gn", data["reporter"], data["x"]) + data["bias"][:, None]
        a1 = np.einsum("gm,gnm->gn", data["reporter"], self.direction)
        mix, edge, sigma, counts = data["mix"], data["edge"], data["sigma"], data["counts"]
        eye = np.eye(3)
        prec = np.diag([0.02, 0.02, 0.02])

        def eval_gate(th, sc, b1g, a1g, ed, sg, cn):
            A = np.exp(np.clip(th[0], -8, 4))
            logC = th[1]
            h = np.exp(np.clip(th[2], -4, 4))
            u = h * (log_obs - logC)
            sigm = 1.0 / (1.0 + np.exp(-np.clip(u, -40, 40)))
            s = A * sigm  # (5,)
            om = 1.0 - sigm
            ds = np.stack([s, -s * om * h, s * om * u], axis=1)  # (5, 3)
            nll = 0.5 * float(th @ (prec @ th))
            grad = prec @ th
            F = prec.copy()
            for p in (0, 1):
                mu = (sc[None, :] + s[:, None]) if p == 0 else (b1g[None, :] + a1g[None, :] * s[:, None])
                ap = np.ones(n_cnt) if p == 0 else a1g
                inv_s = 1.0 / sg[p]
                z = (ed[p][None, None, :] - mu[:, :, None]) * inv_s
                cdf = ndtr(z)
                pdf = np.exp(-0.5 * z * z) * INV_SQRT_2PI
                bp = np.empty((5, n_cnt, 24))
                bp[..., 0] = cdf[..., 0]
                bp[..., 1:-1] = cdf[..., 1:] - cdf[..., :-1]
                bp[..., -1] = 1.0 - cdf[..., -1]
                P = np.maximum(mix @ bp.mean(axis=1), 1e-15)
                cnp = cn[:, p, :]
                nll -= float(np.sum(cnp * np.log(P)))
                dbp = np.empty((5, n_cnt, 24))
                dbp[..., 0] = -pdf[..., 0] * inv_s
                dbp[..., 1:-1] = (pdf[..., :-1] - pdf[..., 1:]) * inv_s
                dbp[..., -1] = pdf[..., -1] * inv_s
                dp_ds = np.einsum("jrb,r->jb", dbp, ap) / n_cnt  # (5, 24)
                JP = np.einsum("wj,jb,jm->wbm", mix, dp_ds, ds)
                grad += np.einsum("wb,wbm->m", -cnp / P, JP)
                wt = np.sqrt(cnp.sum(axis=1, keepdims=True) / P)
                Jw = (JP * wt[:, :, None]).reshape(-1, 3)
                F += Jw.T @ Jw
            return nll, grad, F

        out = np.zeros((g_cnt, len(log_dose), n_cnt), dtype=np.float64)
        for g in range(g_cnt):
            th = np.array([0.1, 0.0, 0.1])
            obj, gr, H = eval_gate(th, self.score[g], b1[g], a1[g], edge[g], sigma[g], counts[g])
            lam = 1e-3
            for _ in range(20):
                if np.linalg.norm(gr, np.inf) < 1e-6:
                    break
                step = -np.linalg.solve(H + lam * eye, gr)
                if np.linalg.norm(step) > 1.5:
                    step *= 1.5 / np.linalg.norm(step)
                ok = False
                for ls in range(6):
                    t2 = th + (0.5 ** ls) * step
                    o2, g2, H2 = eval_gate(t2, self.score[g], b1[g], a1[g], edge[g], sigma[g], counts[g])
                    if o2 < obj:
                        th, obj, gr, H = t2, o2, g2, H2
                        lam = max(lam * 0.3, 1e-6)
                        ok = True
                        break
                if not ok:
                    lam = min(lam * 10.0, 1e7)
            s_g = np.exp(th[0]) / (1.0 + np.exp(np.exp(th[2]) * (th[1] - log_dose)))
            out[g] = np.clip(s_g[:, None], 0.0, 6.0)
        return out
