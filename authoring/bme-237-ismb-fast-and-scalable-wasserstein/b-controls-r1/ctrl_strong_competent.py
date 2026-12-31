"""Control 5: strong_competent_baseline - genuinely competent, bug-free, multi-start converged
per-gate MAP solver with both detectors, exact Gaussian bin likelihood, exact 3x5 mix,
7-mode DCT-II Hill parametrization, analytic Fisher scoring, and hard constraint projection,
using standard fixed smoothness regularization (no plate-level adaptive Empirical Bayes)."""
import numpy as np
from scipy.special import ndtr
from .geometry import Geometry

INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def _pav_nondecreasing(y):
    n = len(y)
    vals = y.astype(np.float64).copy()
    wts = np.ones(n, dtype=np.float64)
    k = 0
    for i in range(1, n):
        k += 1
        vals[k] = y[i]
        wts[k] = 1.0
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
        b1 = np.einsum("gm,gnm->gn", data["reporter"], data["x"]) + data["bias"][:, None]
        a1 = np.einsum("gm,gnm->gn", data["reporter"], self.direction)
        b1_s = np.take_along_axis(b1, order, axis=1)
        a1_s = np.take_along_axis(a1, order, axis=1)
        mix, edge, sigma, counts = data["mix"], data["edge"], data["sigma"], data["counts"]

        u_s = (np.arange(n_cnt, dtype=np.float64) + 0.5) / n_cnt
        K = 7
        B = np.cos(np.outer(np.arange(K, dtype=np.float64), np.pi * u_s))
        B1 = np.ones((1, n_cnt), dtype=np.float64)

        def eval_gate(th, Basis, sc, b1g, a1g, ed, sg, cn, prec):
            kk = Basis.shape[0]
            th3 = th.reshape(3, kk)
            A = np.exp(np.clip(th3[0] @ Basis, -8, 4))
            logC = th3[1] @ Basis
            h = np.exp(np.clip(th3[2] @ Basis, -4, 4))
            u = h[None, :] * (log_obs[:, None] - logC[None, :])
            sigm = 1.0 / (1.0 + np.exp(-np.clip(u, -40, 40)))
            s = A[None, :] * sigm
            om = 1.0 - sigm
            ds = np.stack([s, -s * om * h[None, :], s * om * u], axis=0)
            nll = 0.5 * float(th @ (prec @ th))
            grad = prec @ th
            F = prec.copy()
            for p in (0, 1):
                mu = (sc[None, :] + s) if p == 0 else (b1g[None, :] + a1g[None, :] * s)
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
                W = ds * (ap[None, None, :] / n_cnt)
                Z = (W[:, :, :, None] * Basis.T[None, None, :, :]).transpose(1, 2, 0, 3).reshape(5, n_cnt, 3 * kk)
                JP = np.einsum("wj,jrb,jrm->wbm", mix, dbp, Z)
                grad += np.einsum("wb,wbm->m", -cnp / P, JP)
                wt = np.sqrt(cnp.sum(axis=1, keepdims=True) / P)
                Jw = (JP * wt[:, :, None]).reshape(-1, 3 * kk)
                F += Jw.T @ Jw
            return nll, grad, F

        def solve_gn(th0, Basis, sc, b1g, a1g, ed, sg, cn, prec, max_iter):
            th = th0.copy()
            eye = np.eye(len(th))
            obj, gr, H = eval_gate(th, Basis, sc, b1g, a1g, ed, sg, cn, prec)
            lam = 1e-3
            for _ in range(max_iter):
                if np.linalg.norm(gr, np.inf) < 1e-5:
                    break
                step = -np.linalg.solve(H + lam * eye, gr)
                ns = np.linalg.norm(step)
                if ns > 1.5:
                    step *= 1.5 / ns
                ok = False
                for ls in range(6):
                    t2 = th + (0.5 ** ls) * step
                    o2, g2, H2 = eval_gate(t2, Basis, sc, b1g, a1g, ed, sg, cn, prec)
                    if o2 < obj:
                        th, obj, gr, H = t2, o2, g2, H2
                        lam = max(lam * 0.3, 1e-6)
                        ok = True
                        break
                if not ok:
                    lam = min(lam * 10.0, 1e7)
            return th, obj

        # Standard fixed L2 roughness penalty on cosine modes k >= 1 (15 * k^2)
        pen = np.array([0.02 if k == 0 else 15.0 * (k ** 2) for _ in range(3) for k in range(K)])
        prec_full = np.diag(pen)
        prec_1 = np.diag([0.02, 0.02, 0.02])

        thetas = np.zeros((g_cnt, 3 * K))
        for g in range(g_cnt):
            mids = np.concatenate([[edge[g, 0, 0] - 0.2], 0.5 * (edge[g, 0, :-1] + edge[g, 0, 1:]), [edge[g, 0, -1] + 0.2]])
            c2 = counts[g, 2, 0]
            est_A = max(0.3, min(4.5, (np.sum(c2 * mids) / np.sum(c2) - sc_s[g].mean()) * 1.2))
            best_t, best_o = None, np.inf
            for c0 in (-0.3, 0.3):
                t1, o1 = solve_gn(np.array([np.log(est_A), c0, 0.1]), B1, sc_s[g], b1_s[g], a1_s[g],
                                  edge[g], sigma[g], counts[g], prec_1, 14)
                if o1 < best_o:
                    best_o, best_t = o1, t1
            th0 = np.zeros(3 * K)
            th0[0], th0[K], th0[2 * K] = best_t
            thetas[g], _ = solve_gn(th0, B, sc_s[g], b1_s[g], a1_s[g], edge[g], sigma[g], counts[g], prec_full, 20)

        th3 = thetas.reshape(g_cnt, 3, K)
        logA_s = np.einsum("gk,kn->gn", th3[:, 0, :], B)
        logC_s = np.einsum("gk,kn->gn", th3[:, 1, :], B)
        logh_s = np.einsum("gk,kn->gn", th3[:, 2, :], B)
        s_s = np.exp(logA_s)[:, None, :] / (1.0 + np.exp(np.exp(logh_s)[:, None, :] * (logC_s[:, None, :] - log_dose[None, :, None])))

        # Hard constraint projection (range [0,6], y >= 0, rank order, dose monotonicity)
        s_in = np.take_along_axis(s_s, inv_order[:, None, :], axis=2)
        neg_d = np.where(self.direction < -1e-12, -data["x"] / np.where(self.direction < -1e-12, self.direction, -1.0), 6.0)
        s_ub = np.minimum(6.0, np.min(neg_d, axis=2))  # (G, N)
        s_ub_s = np.take_along_axis(s_ub, order, axis=1)
        s_s = np.clip(s_s, 0.0, s_ub_s[:, None, :])
        for g in range(g_cnt):
            for d in range(9):
                fs = _pav_nondecreasing(sc_s[g] + s_s[g, d])
                s_s[g, d] = np.clip(fs - sc_s[g], 0.0, s_ub_s[g])
            s_s[g] = np.maximum.accumulate(s_s[g], axis=0)
        return np.take_along_axis(s_s, inv_order[:, None, :], axis=2)
