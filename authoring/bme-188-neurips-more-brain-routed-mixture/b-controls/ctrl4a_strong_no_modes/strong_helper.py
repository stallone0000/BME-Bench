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

def calibrate_strong_nomodes(loc):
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
    t_idx, Pt, Qt = temporal_qt(keep, z, rho)
    yk, d0k, d1k, Zk = y[t_idx], D0[t_idx], D1[t_idx], z[t_idx]
    # Exact per-voxel AR(1) GLS + Huber IRLS (ignoring cross-voxel modes!)
    L_Pt = la.cholesky(Pt, lower=True)
    # Transform y, D0, D1, Z by L_Pt^T (since Pt = L_Pt @ L_Pt.T -> wait: Cholesky lower=True gives Pt = L @ L.T, so whitener is L.T!)
    Lw = L_Pt.T
    yw, d0w, d1w, zw = Lw @ yk, Lw @ d0k, Lw @ d1k, Lw @ Zk
    Qz, _ = la.qr(zw, mode="economic")
    yp = yw - Qz @ (Qz.T @ yw)
    d0p = d0w - Qz @ (Qz.T @ d0w)
    d1p = d1w - Qz @ (Qz.T @ d1w)
    w_rob = np.ones_like(yp)
    for _ in range(4):
        s00 = np.sum(w_rob * d0p * d0p, axis=0) + 1e-8
        s01 = np.sum(w_rob * d0p * d1p, axis=0)
        s11 = np.sum(w_rob * d1p * d1p, axis=0) + 1e-8
        b0 = np.sum(w_rob * d0p * yp, axis=0)
        b1 = np.sum(w_rob * d1p * yp, axis=0)
        det = s00 * s11 - s01 * s01
        W = np.stack([(s11 * b0 - s01 * b1) / det, (s00 * b1 - s01 * b0) / det], axis=-1)
        res = yp - d0p * W[:, 0] - d1p * W[:, 1]
        mad = np.median(np.abs(res), axis=0) * 1.4826 + 1e-6
        w_rob = 1.0 / np.maximum(1.0, np.abs(res) / (1.5 * mad))
    return np.ascontiguousarray(np.clip(W, -1.99, 1.99), dtype=np.float64)

def recover_strong_nomodes(scan, maps):
    group = scan["group"]
    cov, noise, modes, rho = scan["cov"], scan["noise"], scan["modes"], float(scan["rho"])
    runs = scan["runs"]
    R, V = len(runs), len(group)
    N = runs[0]["slot"].shape[0]
    B = int(runs[0]["epoch"].max()) + 1
    K = runs[0]["options"].shape[0]
    # Marginal per-voxel variance (diagonal only, ignoring off-diagonal spatial modes!)
    var_diag = noise ** 2 + np.sum(modes ** 2, axis=1)
    inv_v = 1.0 / var_diag
    cov_inv = la.inv(cov)

    rinfo = []
    for run in runs:
        t_idx, Pt, Qt = temporal_qt(run["keep"], run["z"], rho)
        yk, Zk, hk = run["y"][t_idx], run["z"][t_idx], run["h"][:, t_idx, :]
        PtZ = Pt @ Zk
        Ginv_PtZ = la.solve(Zk.T @ PtZ, PtZ.T, assume_a="pos")
        # Detect gross per-voxel Huber weights from initial deconvolution
        Qz, _ = la.qr(Zk, mode="economic")
        yp = yk - Qz @ (Qz.T @ yk)
        res0 = np.empty_like(yk)
        for g in range(hk.shape[0]):
            vg = group == g
            Hp = hk[g] - Qz @ (Qz.T @ hk[g])
            b0 = la.solve(Hp.T @ Hp + 0.08 * np.eye(N), Hp.T @ yp[:, vg], assume_a="pos")
            res0[:, vg] = yp[:, vg] - Hp @ b0
        mad = np.median(np.abs(res0), axis=0) * 1.4826 + 1e-6
        w_huber = 1.0 / np.maximum(1.0, np.abs(res0) / (2.0 * mad))
        rinfo.append(dict(t_idx=t_idx, Pt=Pt, Qt=Qt, yk=yk, Zk=Zk, hk=hk, Ginv_PtZ=Ginv_PtZ, w_huber=w_huber))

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
            T_gg = np.einsum("gtn,gtn->ng", hk_ord, Qhk)
            for g in range(hk_ord.shape[0]):
                vg = group == g
                Mg = Mr[:, vg, :]
                Mgw = Mg * inv_v[vg][None, :, None]
                block_H += T_gg[:, g][:, None, None] * (np.swapaxes(Mg, 1, 2) @ Mgw)
            # Huber-winsorized y for stability
            QYS = (info["Qt"] @ info["yk"]) * inv_v[None, :]
            ba = np.empty((N, V), dtype=np.float64)
            for g in range(hk_ord.shape[0]):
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
                QS = (rinfo[r]["Qt"] @ S) * inv_v[None, :]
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
        yk, hk, Zk, Pt, Ginv_PtZ = info["yk"], info["hk"], info["Zk"], info["Pt"], info["Ginv_PtZ"]
        wh = info["w_huber"]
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
                res = diff - Zk @ (Ginv_PtZ @ diff)
                sc = float(np.sum((wh * res) * ((Pt @ (wh * res)) * inv_v[None, :])))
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
