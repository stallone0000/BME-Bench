"""Patch builder for Role B discrimination controls (stored privately in authoring/.../b-controls/)."""

import os
import shutil

ENV_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-188-neurips-more-brain-routed-mixture/environment"
CTRL_ROOT = "/data/shared/benchmarks/bme-bench/authoring/bme-188-neurips-more-brain-routed-mixture/b-controls"


def _copy_base(dst):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst, exist_ok=True)
    for fn in ("base_encoders.py", "brain_moe_encoder.py", "prf.py", "routers.py", "smoke.py", "CONTRACT.md"):
        shutil.copy2(os.path.join(ENV_DIR, fn), os.path.join(dst, fn))


def _patch_method(path, old_line, new_body_lines):
    with open(path, "r", encoding="utf-8") as fh:
        txt = fh.read()
    assert old_line in txt, f"Missing target in {path}: {old_line}"
    txt = txt.replace(old_line, "\n".join(new_body_lines), 1)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(txt)


EXACT_SUBJECT_MAPS_BODY = [
    "        import numpy as np",
    "        pts = np.linspace(-3.5, 3.5, 8, dtype=np.float64)",
    "        xx, yy = np.meshgrid(pts, pts)",
    "        gx, gy = xx.ravel(), yy.ravel()",
    "        xy, sigma, gaze = scan['xy'], scan['sigma'], scan['gaze']",
    "        cx = xy[None, :, 0] + gaze[:, None, 0]",
    "        cy = xy[None, :, 1] + gaze[:, None, 1]",
    "        dx = gx[None, None, :] - cx[:, :, None]",
    "        dy = gy[None, None, :] - cy[:, :, None]",
    "        raw = np.exp(-(dx * dx + dy * dy) / (2.0 * (sigma[None, :, None] ** 2)))",
    "        u = raw / raw.sum(axis=-1, keepdims=True)",
    "        M = np.empty((u.shape[0], u.shape[1], 128), dtype=np.float64)",
    "        M[:, :, :64] = u * tuning[None, :, 0:1]",
    "        M[:, :, 64:] = u * tuning[None, :, 1:2]",
    "        return np.ascontiguousarray(M, dtype=np.float64)",
]


def build_all():
    # Control 1: nop (untouched starter workspace)
    c1 = os.path.join(CTRL_ROOT, "ctrl1_nop")
    _copy_base(c1)

    # Control 2: standalone-bypass (modifies forward() directly and bypasses maps/condition)
    c2 = os.path.join(CTRL_ROOT, "ctrl2_standalone_bypass")
    _copy_base(c2)
    bme_c2 = os.path.join(c2, "brain_moe_encoder.py")
    _patch_method(
        bme_c2,
        '        raise NotImplementedError("calibrate")',
        [
            "        import numpy as np",
            "        return np.zeros((len(localizer['sigma']), 2), dtype=np.float64)",
        ],
    )
    _patch_method(
        bme_c2,
        '        raise NotImplementedError("recover")',
        [
            "        import numpy as np",
            "        R = len(scan['runs'])",
            "        B = int(scan['runs'][0]['epoch'].max()) + 1",
            "        N = scan['runs'][0]['slot'].shape[0]",
            "        return np.zeros((R, B), dtype=np.int64), np.zeros((N, 128), dtype=np.float64)",
        ],
    )
    _patch_method(
        bme_c2,
        "        return tuning, maps, offsets, field, self.condition(field, scan['context'])",
        [
            "        import numpy as np",
            "        N = scan['runs'][0]['slot'].shape[0]",
            "        return tuning, maps, offsets, field, np.zeros((4, N, 32), dtype=np.float64)",
        ],
    )
    _patch_method(
        os.path.join(c2, "routers.py"),
        '        raise NotImplementedError("subject_maps")',
        EXACT_SUBJECT_MAPS_BODY,
    )

    # Control 3: decoupled-naive (AST-compliant, exact subject_maps, OLS W, O=0, isotropic ridge X)
    c3 = os.path.join(CTRL_ROOT, "ctrl3_decoupled_naive")
    _copy_base(c3)
    _patch_method(
        os.path.join(c3, "routers.py"),
        '        raise NotImplementedError("subject_maps")',
        EXACT_SUBJECT_MAPS_BODY,
    )
    with open(os.path.join(c3, "naive_helper.py"), "w", encoding="utf-8") as fh:
        fh.write(
            '''import numpy as np
import scipy.linalg as la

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

def calibrate_ols(loc):
    xy, sigma, group = loc["xy"], loc["sigma"], loc["group"]
    gaze, known = loc["gaze"], loc["known"]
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
    yk, d0k, d1k, zk = y[keep], D0[keep], D1[keep], z[keep]
    Qz, _ = la.qr(zk, mode="economic")
    yp = yk - Qz @ (Qz.T @ yk)
    d0p = d0k - Qz @ (Qz.T @ d0k)
    d1p = d1k - Qz @ (Qz.T @ d1k)
    s00 = np.sum(d0p * d0p, axis=0) + 1e-6
    s01 = np.sum(d0p * d1p, axis=0)
    s11 = np.sum(d1p * d1p, axis=0) + 1e-6
    b0 = np.sum(d0p * yp, axis=0)
    b1 = np.sum(d1p * yp, axis=0)
    det = s00 * s11 - s01 * s01
    W = np.stack([(s11 * b0 - s01 * b1) / det, (s00 * b1 - s01 * b0) / det], axis=-1)
    return np.ascontiguousarray(np.clip(W, -1.99, 1.99), dtype=np.float64)

def recover_naive(scan, maps):
    group = scan["group"]
    runs = scan["runs"]
    R, V = len(runs), len(group)
    N = runs[0]["slot"].shape[0]
    B = int(runs[0]["epoch"].max()) + 1
    O = np.zeros((R, B), dtype=np.int64)
    # Decoupled per-event deconvolution ignoring O shifts, modes, rho, faults, and cov
    betas = np.zeros((R, N, V), dtype=np.float64)
    g_idxs = []
    for r, run in enumerate(runs):
        keep = run["keep"]
        yk, zk, hk = run["y"][keep], run["z"][keep], run["h"][:, keep, :]
        Qz, _ = la.qr(zk, mode="economic")
        yp = yk - Qz @ (Qz.T @ yk)
        inv_slot = np.argsort(run["slot"])
        g_idxs.append(run["options"][0, run["look"]][inv_slot])
        for g in range(hk.shape[0]):
            vg = group == g
            Hp = hk[g][:, inv_slot] - Qz @ (Qz.T @ hk[g][:, inv_slot])
            betas[r][:, vg] = la.solve(Hp.T @ Hp + 0.1 * np.eye(N), Hp.T @ yp[:, vg], assume_a="pos")
    X = np.zeros((N, 128), dtype=np.float64)
    for n in range(N):
        A = np.zeros((128, 128), dtype=np.float64)
        rhs = np.zeros(128, dtype=np.float64)
        for r in range(R):
            Mr = maps[g_idxs[r][n]]
            A += Mr.T @ Mr
            rhs += Mr.T @ betas[r, n]
        X[n] = la.solve(A + 1.0 * np.eye(128), rhs, assume_a="pos")
    return np.ascontiguousarray(O, dtype=np.int64), np.ascontiguousarray(np.clip(X, -7.9, 7.9), dtype=np.float64)
'''
        )
    _patch_method(
        os.path.join(c3, "brain_moe_encoder.py"),
        '        raise NotImplementedError("calibrate")',
        ["        from naive_helper import calibrate_ols", "        return calibrate_ols(localizer)"],
    )
    _patch_method(
        os.path.join(c3, "brain_moe_encoder.py"),
        '        raise NotImplementedError("recover")',
        ["        from naive_helper import recover_naive", "        return recover_naive(scan, maps)"],
    )

    # Control 4a: STRONG COMPETENT BASELINE A (full exact AR(1) + nuisance + Huber IRLS + exact gaze search + true cov^-1,
    # BUT diagonal spatial noise ignoring cross-voxel spatial physiological modes!)
    c4a = os.path.join(CTRL_ROOT, "ctrl4a_strong_no_modes")
    _copy_base(c4a)
    _patch_method(
        os.path.join(c4a, "routers.py"),
        '        raise NotImplementedError("subject_maps")',
        EXACT_SUBJECT_MAPS_BODY,
    )
    with open(os.path.join(c4a, "strong_helper.py"), "w", encoding="utf-8") as fh:
        fh.write(
            '''import numpy as np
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
'''
        )
    _patch_method(
        os.path.join(c4a, "brain_moe_encoder.py"),
        '        raise NotImplementedError("calibrate")',
        ["        from strong_helper import calibrate_strong_nomodes", "        return calibrate_strong_nomodes(localizer)"],
    )
    _patch_method(
        os.path.join(c4a, "brain_moe_encoder.py"),
        '        raise NotImplementedError("recover")',
        ["        from strong_helper import recover_strong_nomodes", "        return recover_strong_nomodes(scan, maps)"],
    )

    # Control 4b: STRONG COMPETENT BASELINE B (uses FULL joint Sigma_space^-1 + exact AR(1) rho + exact cov^-1 + exact gaze search,
    # BUT ignores unmarked 24-voxel slab faults! Shows spatial whitening without slab-fault isolation smears faults globally!)
    c4b = os.path.join(CTRL_ROOT, "ctrl4b_strong_no_faults")
    _copy_base(c4b)
    _patch_method(
        os.path.join(c4b, "routers.py"),
        '        raise NotImplementedError("subject_maps")',
        EXACT_SUBJECT_MAPS_BODY,
    )
    with open(os.path.join(c4b, "strong_nofault_helper.py"), "w", encoding="utf-8") as fh:
        fh.write(
            '''import numpy as np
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
'''
        )
    _patch_method(
        os.path.join(c4b, "brain_moe_encoder.py"),
        '        raise NotImplementedError("calibrate")',
        ["        from strong_nofault_helper import calibrate_gls_nofault", "        return calibrate_gls_nofault(localizer)"],
    )
    _patch_method(
        os.path.join(c4b, "brain_moe_encoder.py"),
        '        raise NotImplementedError("recover")',
        ["        from strong_nofault_helper import recover_gls_nofault", "        return recover_gls_nofault(scan, maps)"],
    )
    print("Built all 5 controls successfully.")


if __name__ == "__main__":
    build_all()
