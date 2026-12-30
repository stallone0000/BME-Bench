import numpy as np
import scipy.linalg as la
from scipy.sparse.linalg import cg, LinearOperator

def unit_prfs(xy, sigma, gaze):
    pts = np.linspace(-3.5, 3.5, 8, dtype=np.float64)
    xx, yy = np.meshgrid(pts, pts)
    gx, gy = xx.ravel(), yy.ravel()
    cx = xy[None, :, 0] + gaze[:, None, 0]
    cy = xy[None, :, 1] + gaze[:, None, 1]
    dx = gx[None, None, :] - cx[:, :, None]
    dy = gy[None, None, :] - cy[:, :, None]
    raw = np.exp(-(dx * dx + dy * dy) / (2.0 * (sigma[None, :, None] ** 2)))
    return raw / raw.sum(axis=-1, keepdims=True)

def ar1_precision(t_idx, rho):
    n = len(t_idx)
    if rho == 0.0 or n <= 1:
        return np.eye(n, dtype=np.float64)
    P = np.zeros((n, n), dtype=np.float64)
    dt = np.diff(t_idx)
    a = rho ** dt
    inv1 = 1.0 / (1.0 - a * a)
    P[0, 0] = inv1[0]
    P[-1, -1] = inv1[-1]
    P[1:-1, 1:-1] += np.diag(inv1[:-1] + inv1[1:] - 1.0)
    idx = np.arange(n - 1)
    P[idx, idx + 1] = -a * inv1
    P[idx + 1, idx] = -a * inv1
    return P

def temporal_qt(keep, z, rho):
    t_idx = np.flatnonzero(keep)
    Pt = ar1_precision(t_idx, rho)
    Zk = z[t_idx]
    PtZ = Pt @ Zk
    Qt = Pt - PtZ @ la.pinv(Zk.T @ PtZ) @ PtZ.T
    return t_idx, Pt, Qt

def spatial_prec(noise, modes):
    inv_d = 1.0 / (noise * noise)
    DinvM = inv_d[:, None] * modes
    L = modes.shape[1]
    Lc = la.cholesky(np.eye(L) + modes.T @ DinvM, lower=True)
    tmp = la.solve_triangular(Lc, DinvM.T, lower=True)
    Sinv = np.diag(inv_d) - tmp.T @ tmp
    return 0.5 * (Sinv + Sinv.T)

def calibrate_gls_nofault(loc):
    xy, sigma, group = loc["xy"], loc["sigma"], loc["group"]
    gaze, known = loc["gaze"], loc["known"]
    noise, modes, rho = loc["noise"], loc["modes"], float(loc["rho"])
    run = loc["runs"][0]
    y, h, z, keep = run["y"], run["h"], run["z"], run["keep"]
    slot, look, options = run["slot"], run["look"], run["options"]
    V = len(sigma)
    U = unit_prfs(xy, sigma, gaze)
    g_idx = options[0, look]
    a0 = (U[g_idx] @ known[slot, :64, None])[:, :, 0]
    a1 = (U[g_idx] @ known[slot, 64:, None])[:, :, 0]
    T = y.shape[0]
    D0 = np.zeros((T, V)); D1 = np.zeros((T, V))
    for g in range(h.shape[0]):
        vg = group == g
        D0[:, vg] = h[g] @ a0[:, vg]
        D1[:, vg] = h[g] @ a1[:, vg]
    t_idx, _, Qt = temporal_qt(keep, z, rho)
    yk, d0k, d1k = y[t_idx], D0[t_idx], D1[t_idx]
    Sinv = spatial_prec(noise, modes)
    QtD0 = Qt @ d0k; QtD1 = Qt @ d1k
    H = np.empty((2*V, 2*V), dtype=np.float64)
    H[0::2, 0::2] = (d0k.T @ QtD0) * Sinv
    G01 = (d0k.T @ QtD1) * Sinv
    H[0::2, 1::2] = G01; H[1::2, 0::2] = G01.T
    H[1::2, 1::2] = (d1k.T @ QtD1) * Sinv
    QtYS = (Qt @ yk) @ Sinv
    rhs = np.empty(2*V, dtype=np.float64)
    rhs[0::2] = np.sum(d0k * QtYS, axis=0)
    rhs[1::2] = np.sum(d1k * QtYS, axis=0)
    W = la.solve(H + 1e-8 * np.eye(2*V), rhs, assume_a="pos").reshape(V, 2)
    return np.ascontiguousarray(np.clip(W, -1.99, 1.99), dtype=np.float64)

def recover_gls_nofault(scan, maps):
    group = scan["group"]
    cov, noise, modes, rho = scan["cov"], scan["noise"], scan["modes"], float(scan["rho"])
    runs = scan["runs"]
    R, V = len(runs), len(group)
    N = runs[0]["slot"].shape[0]
    B = int(runs[0]["epoch"].max()) + 1
    K = runs[0]["options"].shape[0]
    Sinv = spatial_prec(noise, modes)
    cov_inv = la.inv(cov)

    rinfo = []
    for run in runs:
        t_idx, Pt, Qt = temporal_qt(run["keep"], run["z"], rho)
        yk, Zk, hk = run["y"][t_idx], run["z"][t_idx], run["h"][:, t_idx, :]
        rinfo.append(dict(t_idx=t_idx, Pt=Pt, Qt=Qt, yk=yk, Zk=Zk, hk=hk))

    def solve_X(run_indices, O_mat):
        M_by, hk_by = {}, {}
        block_H = np.broadcast_to(cov_inv, (N, 128, 128)).copy()
        rhs = np.zeros((N, 128), dtype=np.float64)
        for r in run_indices:
            info = rinfo[r]
            run = runs[r]
            g_idx = run["options"][O_mat[r, run["epoch"]], run["look"]]
            inv_slot = np.argsort(run["slot"])
            Mr = maps[g_idx[inv_slot]]
            M_by[r] = Mr
            hk_ord = info["hk"][:, :, inv_slot]
            hk_by[r] = hk_ord
            Qhk = np.einsum("ij,gjn->gin", info["Qt"], hk_ord)
            T_gg = np.einsum("gtn,htn->ngh", hk_ord, Qhk)
            G_cnt = hk_ord.shape[0]
            for g1 in range(G_cnt):
                v1 = group == g1
                M1T = np.swapaxes(Mr[:, v1, :], 1, 2)
                for g2 in range(G_cnt):
                    v2 = group == g2
                    SM2 = Sinv[np.ix_(v1, v2)] @ Mr[:, v2, :]
                    block_H += T_gg[:, g1, g2][:, None, None] * (M1T @ SM2)
            QYS = (info["Qt"] @ info["yk"]) @ Sinv
            ba = np.empty((N, V), dtype=np.float64)
            for g in range(G_cnt):
                vg = group == g
                ba[:, vg] = hk_ord[g].T @ QYS[:, vg]
            rhs += (ba[:, None, :] @ Mr)[:, 0, :]
        diag_inv = np.linalg.inv(block_H)
        Mp = LinearOperator((N*128, N*128), matvec=lambda x: (diag_inv @ x.reshape(N, 128, 1))[:, :, 0].ravel(), dtype=np.float64)
        def mv(xf):
            Xm = xf.reshape(N, 128)
            out = Xm @ cov_inv
            for r in run_indices:
                b = (M_by[r] @ Xm[:, :, None])[:, :, 0]
                hk_ord = hk_by[r]
                S = np.empty((hk_ord.shape[1], V), dtype=np.float64)
                for g in range(hk_ord.shape[0]):
                    vg = group == g
                    S[:, vg] = hk_ord[g] @ b[:, vg]
                QS = (rinfo[r]["Qt"] @ S) @ Sinv
                ba = np.empty((N, V), dtype=np.float64)
                for g in range(hk_ord.shape[0]):
                    vg = group == g
                    ba[:, vg] = hk_ord[g].T @ QS[:, vg]
                out += (ba[:, None, :] @ M_by[r])[:, 0, :]
            return out.ravel()
        op = LinearOperator((N*128, N*128), matvec=mv, dtype=np.float64)
        x_sol, _ = cg(op, rhs.ravel(), M=Mp, rtol=1e-6, maxiter=25)
        return x_sol.reshape(N, 128)

    def score_run(r, X_ref):
        info = rinfo[r]
        run = runs[r]
        yk, hk, Qt = info["yk"], info["hk"], info["Qt"]
        beta_c = np.empty((K, N, V), dtype=np.float64)
        for k in range(K):
            beta_c[k] = (maps[run["options"][k, run["look"]]] @ X_ref[run["slot"]][:, :, None])[:, :, 0]
        S_ep = np.zeros((B, K, len(info["t_idx"]), V), dtype=np.float64)
        for b in range(B):
            eb = run["epoch"] == b
            for k in range(K):
                for g in range(hk.shape[0]):
                    vg = group == g
                    S_ep[b, k][:, vg] = hk[g][:, eb] @ beta_c[k][eb][:, vg]
        best_s, best_p = np.inf, (0, 0)
        for o0 in range(K):
            for o1 in range(K):
                diff = yk - (S_ep[0, o0] + (S_ep[1, o1] if B > 1 else 0.0))
                sc = float(np.sum(diff * ((Qt @ diff) @ Sinv)))
                if sc < best_s:
                    best_s, best_p = sc, (o0, o1)
        return best_p

    O_est = np.zeros((R, B), dtype=np.int64)
    if R > 1 and K > 1:
        X0 = solve_X([0], O_est)
        for r in range(1, R):
            p = score_run(r, X0)
            for b in range(B):
                O_est[r, b] = p[b]
    X_fin = solve_X(list(range(R)), O_est)
    return np.ascontiguousarray(O_est, dtype=np.int64), np.ascontiguousarray(np.clip(X_fin, -7.99, 7.99), dtype=np.float64)
