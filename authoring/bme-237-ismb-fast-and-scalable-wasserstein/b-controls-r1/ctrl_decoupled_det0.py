"""Control 3: decoupled_det0_only - uses Geometry & cosine Hill on Detector 0 only (ignores Detector 1)."""
import numpy as np
from scipy.special import ndtr
from .geometry import Geometry

INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def _pav_nondecreasing(y):
    n = len(y)
    vals = y.astype(np.float64).copy()
    wts = np.ones(n, dtype=np.float64)
    idx = np.arange(n)
    k = 0
    for i in range(1, n):
        k += 1
        vals[k] = y[i]
        wts[k] = 1.0
        idx[k] = i
        while k > 0 and vals[k - 1] > vals[k]:
            tw = wts[k - 1] + wts[k]
            vals[k - 1] = (vals[k - 1] * wts[k - 1] + vals[k] * wts[k]) / tw
            wts[k - 1] = tw
            k -= 1
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for b in range(k + 1):
        cnt = int(wts[b])
        out[pos:pos + cnt] = vals[b]
        pos += cnt
    return out


class Transport(Geometry):
    def fit_distance_function(self, data):
        g_cnt, n_cnt, _ = data["x"].shape
        log_dose = np.log(data["dose"])
        log_obs = log_dose[0::2]
        if n_cnt < 10:
            return np.zeros((g_cnt, len(log_dose), n_cnt), dtype=np.float64)

        order = np.argsort(self.score, axis=1, kind="stable")
        inv_order = np.argsort(order, axis=1)
        sc_s = np.take_along_axis(self.score, order, axis=1)
        mix, edge, sigma, counts = data["mix"], data["edge"], data["sigma"], data["counts"]

        u_s = (np.arange(n_cnt, dtype=np.float64) + 0.5) / n_cnt
        K = 7
        B = np.cos(np.outer(np.arange(K, dtype=np.float64), np.pi * u_s))
        pen = np.array([0.02 if k == 0 else 20.0 * (k ** 2.5) for _ in range(3) for k in range(K)])
        prec = np.diag(pen)
        eye = np.eye(3 * K)

        def eval_gate(th, sc, ed0, sg0, cn0):
            th3 = th.reshape(3, K)
            A = np.exp(np.clip(th3[0] @ B, -8, 4))
            logC = th3[1] @ B
            h = np.exp(np.clip(th3[2] @ B, -4, 4))
            u = h[None, :] * (log_obs[:, None] - logC[None, :])
            sigm = 1.0 / (1.0 + np.exp(-np.clip(u, -40, 40)))
            s = A[None, :] * sigm
            om = 1.0 - sigm
            ds = np.stack([s, -s * om * h[None, :], s * om * u], axis=0)
            mu = sc[None, :] + s
            inv_s = 1.0 / sg0
            z = (ed0[None, None, :] - mu[:, :, None]) * inv_s
            cdf = ndtr(z)
            pdf = np.exp(-0.5 * z * z) * INV_SQRT_2PI
            bp = np.empty((5, n_cnt, 24))
            bp[..., 0] = cdf[..., 0]
            bp[..., 1:-1] = cdf[..., 1:] - cdf[..., :-1]
            bp[..., -1] = 1.0 - cdf[..., -1]
            P = np.maximum(mix @ bp.mean(axis=1), 1e-15)
            nll = -float(np.sum(cn0 * np.log(P))) + 0.5 * float(th @ (prec @ th))
            dbp = np.empty((5, n_cnt, 24))
            dbp[..., 0] = -pdf[..., 0] * inv_s
            dbp[..., 1:-1] = (pdf[..., :-1] - pdf[..., 1:]) * inv_s
            dbp[..., -1] = pdf[..., -1] * inv_s
            Z = ((ds / n_cnt)[:, :, :, None] * B.T[None, None, :, :]).transpose(1, 2, 0, 3).reshape(5, n_cnt, 3 * K)
            JP = np.einsum("wj,jrb,jrm->wbm", mix, dbp, Z)
            grad = np.einsum("wb,wbm->m", -cn0 / P, JP) + prec @ th
            wt = np.sqrt(cn0.sum(axis=1, keepdims=True) / P)
            Jw = (JP * wt[:, :, None]).reshape(-1, 3 * K)
            F = Jw.T @ Jw + prec
            return nll, grad, F

        thetas = np.zeros((g_cnt, 3 * K))
        for g in range(g_cnt):
            th = np.zeros(3 * K)
            th[0] = 0.1
            obj, gr, H = eval_gate(th, sc_s[g], edge[g, 0], sigma[g, 0], counts[g, :, 0, :])
            lam = 1e-2
            for _ in range(18):
                if np.linalg.norm(gr, np.inf) < 1e-5:
                    break
                step = -np.linalg.solve(H + lam * eye, gr)
                if np.linalg.norm(step) > 1.5:
                    step *= 1.5 / np.linalg.norm(step)
                ok = False
                for ls in range(6):
                    t2 = th + (0.5 ** ls) * step
                    o2, g2, H2 = eval_gate(t2, sc_s[g], edge[g, 0], sigma[g, 0], counts[g, :, 0, :])
                    if o2 < obj:
                        th, obj, gr, H = t2, o2, g2, H2
                        lam = max(lam * 0.3, 1e-6)
                        ok = True
                        break
                if not ok:
                    lam = min(lam * 10.0, 1e7)
            thetas[g] = th

        th3 = thetas.reshape(g_cnt, 3, K)
        logA_s = np.einsum("gk,kn->gn", th3[:, 0, :], B)
        logC_s = np.einsum("gk,kn->gn", th3[:, 1, :], B)
        logh_s = np.einsum("gk,kn->gn", th3[:, 2, :], B)
        s_s = np.exp(logA_s)[:, None, :] / (1.0 + np.exp(np.exp(logh_s)[:, None, :] * (logC_s[:, None, :] - log_dose[None, :, None])))
        s_s = np.clip(s_s, 0.0, 6.0)
        for g in range(g_cnt):
            for d in range(9):
                fs = _pav_nondecreasing(sc_s[g] + s_s[g, d])
                s_s[g, d] = np.clip(fs - sc_s[g], 0.0, 6.0)
            s_s[g] = np.maximum.accumulate(s_s[g], axis=0)
        return np.take_along_axis(s_s, inv_order[:, None, :], axis=2)
