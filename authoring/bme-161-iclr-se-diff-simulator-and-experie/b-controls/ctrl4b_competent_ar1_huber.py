"""Control 4b: Very strong competent baseline (AR(1) prewhitening + Einthoven M + 1/sigma + drift + jitter + Huber soft_l1, ONLY lacking explicit step-changepoint modeling)."""
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter
from .plant import FS, M


def fit(data):
    y = data["y"]
    phase = data["phase"]
    u = data["u"]
    nom_c = data["center"]
    nom_w = data["width"]
    sigma = data["sigma"]
    rho = float(data["rho"])
    obs = np.isfinite(y[:, :, 0])
    s_rho = np.sqrt(1.0 - rho ** 2)

    def whiten(x):
        z = np.empty_like(x)
        z[..., 0] = x[..., 0]
        z[..., 1:] = (x[..., 1:] - rho * x[..., :-1]) / s_rho
        return z

    t_lin = np.linspace(-1.0, 1.0, 300)
    D_w = np.column_stack([whiten(np.ones(300)), whiten(t_lin)])
    Q_d, _ = np.linalg.qr(D_w)

    X_orth = np.column_stack([np.ones(10), u])
    Q_orth, _ = np.linalg.qr(X_orth, mode="complete")
    N_j = Q_orth[:, 2:]

    y_clean = np.where(np.isfinite(y), y, 0.0)
    Y_w = whiten(y_clean)
    Y_p = (Y_w - (Y_w @ Q_d) @ Q_d.T) / sigma[:, :, None]

    def basis_p(c_, d_, w_, j_):
        ph = phase - j_[:, None]
        offset = ph[:, :-1, None] - c_ - u[:, None, None] * d_
        delta = (offset + np.pi) % (2.0 * np.pi) - np.pi
        force = -delta * np.exp(-0.5 * (delta / w_) ** 2)
        padded = np.pad(force.transpose(0, 2, 1), ((0, 0), (0, 0), (1, 0)))
        rend = lfilter([1.0 / FS], [1.0, -(1.0 - 1.0 / FS)], padded, axis=-1)
        rw = whiten(rend)
        return rw - (rw @ Q_d) @ Q_d.T

    def solve_ab(c_, d_, w_, j_):
        bp_all = basis_p(c_, d_, w_, j_)
        H_limb = np.zeros((20, 20))
        g_limb = np.zeros(20)
        A = np.zeros((8, 5))
        B = np.zeros((8, 5))
        for i in range(10):
            for l in range(6):
                if not obs[i, l]:
                    continue
                bp = bp_all[i] / sigma[i, l]
                yp = Y_p[i, l]
                G5 = bp @ bp.T
                rhs5 = bp @ yp
                m0, m1, ui = M[l, 0], M[l, 1], u[i]
                coeffs = np.array([m0, m1, ui * m0, ui * m1])
                for ai in range(4):
                    ca = coeffs[ai]
                    if ca == 0.0:
                        continue
                    g_limb[ai * 5:(ai + 1) * 5] += ca * rhs5
                    for bi in range(ai, 4):
                        cb = coeffs[bi]
                        if cb == 0.0:
                            continue
                        blk = (ca * cb) * G5
                        H_limb[ai * 5:(ai + 1) * 5, bi * 5:(bi + 1) * 5] += blk
                        if bi != ai:
                            H_limb[bi * 5:(bi + 1) * 5, ai * 5:(ai + 1) * 5] += blk
        H_limb += 1e-10 * np.eye(20)
        xl = np.linalg.solve(H_limb, g_limb)
        A[0], A[1], B[0], B[1] = xl[0:5], xl[5:10], xl[10:15], xl[15:20]
        for l in range(6, 12):
            H_p = np.zeros((10, 10))
            g_p = np.zeros(10)
            for i in range(10):
                if not obs[i, l]:
                    continue
                bp = bp_all[i] / sigma[i, l]
                yp = Y_p[i, l]
                G5 = bp @ bp.T
                rhs5 = bp @ yp
                ui = u[i]
                H_p[0:5, 0:5] += G5
                H_p[0:5, 5:10] += ui * G5
                H_p[5:10, 0:5] += ui * G5
                H_p[5:10, 5:10] += (ui * ui) * G5
                g_p[0:5] += rhs5
                g_p[5:10] += ui * rhs5
            H_p += 1e-10 * np.eye(10)
            xp = np.linalg.solve(H_p, g_p)
            A[l - 4], B[l - 4] = xp[0:5], xp[5:10]
        gains = M @ (A + u[:, None, None] * B)
        res = Y_p - (gains @ bp_all) / sigma[:, :, None]
        return A, B, res

    lb = np.concatenate([nom_c - 0.40 * nom_w, -0.50 * nom_w, np.maximum(0.036, 0.80 * nom_w), np.full(8, -0.45)])
    ub = np.concatenate([nom_c + 0.40 * nom_w, 0.50 * nom_w, np.minimum(0.495, 1.20 * nom_w), np.full(8, 0.45)])
    p0 = np.clip(np.concatenate([nom_c, np.zeros(5), nom_w, np.zeros(8)]), lb + 1e-6, ub - 1e-6)

    def res_fn(p):
        _, _, r = solve_ab(p[:5], p[5:10], p[10:15], N_j @ p[15:])
        return r[obs].ravel()

    opt = least_squares(res_fn, p0, bounds=(lb, ub), loss="soft_l1", f_scale=2.0, max_nfev=35, xtol=1e-5, ftol=1e-5)
    p = opt.x
    c, d, w = p[:5].copy(), p[5:10].copy(), p[10:15].copy()
    A, B, _ = solve_ab(c, d, w, N_j @ p[15:])
    ab = np.abs(A) + np.abs(B)
    over = ab > 5900.0
    if np.any(over):
        sc = 5900.0 / ab[over]
        A[over] *= sc
        B[over] *= sc
    return (c, d, w, A, B)
