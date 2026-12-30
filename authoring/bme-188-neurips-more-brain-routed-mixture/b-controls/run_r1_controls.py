"""Build and execute Round 1 independent wrong controls against frozen hidden verifier."""
import json
import os
import shutil
import subprocess
import time

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-188-neurips-more-brain-routed-mixture"
ENV_DIR = os.path.join(TASK_DIR, "environment")
TESTS_DIR = os.path.join(TASK_DIR, "tests")
CTRL_ROOT = "/data/shared/benchmarks/bme-bench/authoring/bme-188-neurips-more-brain-routed-mixture/b-controls"
LOG_ROOT = os.path.join(CTRL_ROOT, "r1_logs")
IMAGE = "bmebench-b-bme-188-neurips-more-brain-routed-mixture:verify"

SOLVER_CODE = r'''"""Configurable control solver for Round 1 discrimination testing."""
import numpy as np

GRID_1D = np.linspace(-3.5, 3.5, 8, dtype=np.float64)
_XX, _YY = np.meshgrid(GRID_1D, GRID_1D)
GX = np.ascontiguousarray(_XX.ravel(), dtype=np.float64)
GY = np.ascontiguousarray(_YY.ravel(), dtype=np.float64)


def compute_phi(xy, sigma, gaze):
    cx = gaze[:, None, 0] + xy[None, :, 0]
    cy = gaze[:, None, 1] + xy[None, :, 1]
    dx = GX[None, None, :] - cx[:, :, None]
    dy = GY[None, None, :] - cy[:, :, None]
    d2 = dx * dx + dy * dy
    logp = -d2 / (2.0 * (sigma[None, :, None] ** 2))
    logp -= np.max(logp, axis=2, keepdims=True)
    p = np.exp(logp)
    p /= np.sum(p, axis=2, keepdims=True)
    return p


def build_maps(scan, tuning):
    phi = compute_phi(scan["xy"], scan["sigma"], scan["gaze"])
    J, V, _ = phi.shape
    M = np.empty((J, V, 128), dtype=np.float64)
    M[:, :, :64] = phi * tuning[None, :, 0:1]
    M[:, :, 64:] = phi * tuning[None, :, 1:2]
    return np.ascontiguousarray(M, dtype=np.float64)


def apply_mixing(D, f):
    half = D.shape[1] // 2
    A = np.empty_like(D)
    fcol = f[:, None]
    A[:, :half] = (1.0 - fcol) * D[:, :half] + fcol * D[:, half:]
    A[:, half:] = (1.0 - fcol) * D[:, half:] + fcol * D[:, :half]
    return A


def ar1_cov_inv(t_idx, rho):
    m = len(t_idx)
    P = np.zeros((m, m), dtype=np.float64)
    if m <= 1 or rho == 0.0:
        np.fill_diagonal(P, 1.0)
        return P
    dt = np.diff(t_idx).astype(np.float64)
    a = rho ** dt
    inv_v = 1.0 / np.maximum(1e-12, 1.0 - a * a)
    P[0, 0] = 1.0 + (a[0] ** 2) * inv_v[0]
    for i in range(1, m - 1):
        P[i, i] = inv_v[i - 1] + (a[i] ** 2) * inv_v[i]
    P[m - 1, m - 1] = inv_v[m - 2]
    off = -a * inv_v
    idx = np.arange(m - 1)
    P[idx, idx + 1] = off
    P[idx + 1, idx] = off
    return P


def spatial_prec_factors(noise, modes, use_modes=True):
    d_inv = 1.0 / np.maximum(1e-12, noise * noise)
    if not use_modes or modes.shape[1] == 0:
        return d_inv, None, None
    L = modes.shape[1]
    DiM = d_inv[:, None] * modes
    core_inv = np.linalg.inv(np.eye(L) + modes.T @ DiM)
    return d_inv, DiM, core_inv


def apply_S_clean(X_tv, d_inv, DiM, core_inv):
    out = X_tv * d_inv[None, :]
    if DiM is not None:
        out -= ((X_tv @ DiM) @ core_inv) @ DiM.T
    return out


def apply_S_fvar(R_kv, d_inv, modes, fvar_kv, use_modes=True):
    inv_diag = 1.0 / (1.0 / d_inv[None, :] + fvar_kv)
    out = R_kv * inv_diag
    if not use_modes or modes.shape[1] == 0:
        return out
    L = modes.shape[1]
    DiM_R = np.einsum("tv,vl->tl", out, modes)
    G = np.eye(L)[None, :, :] + np.einsum("tv,va,vb->tab", inv_diag, modes, modes)
    sol = np.linalg.solve(G, DiM_R[:, :, None])[:, :, 0]
    out -= inv_diag * (sol @ modes.T)
    return out


def detect_faults(R_kv, noise, modes, use_modes=True):
    Tk, V = R_kv.shape
    if V < 24 or V % 24 != 0:
        return np.zeros((Tk, V), dtype=np.float64)
    n_slabs = V // 24
    d_inv = 1.0 / np.maximum(1e-12, noise * noise)
    fvar = np.zeros((Tk, V), dtype=np.float64)
    L = modes.shape[1]
    for _ in range(2):
        if use_modes and L > 0:
            inv_d = 1.0 / (noise[None, :] ** 2 + fvar)
            G = np.eye(L)[None, :, :] + np.einsum("tv,va,vb->tab", inv_d, modes, modes)
            rhs = np.einsum("tv,vl->tl", R_kv * inv_d, modes)
            m_hat = np.linalg.solve(G, rhs[:, :, None])[:, :, 0]
            r_ind = R_kv - m_hat @ modes.T
        else:
            r_ind = R_kv
        z2 = (r_ind ** 2) * d_inv[None, :]
        chi2 = z2.reshape(Tk, n_slabs, 24).sum(axis=2)
        med_chi2 = float(np.median(chi2))
        slab_var = (r_ind ** 2).reshape(Tk, n_slabs, 24).mean(axis=2)
        base_var = float(np.median(slab_var))
        is_f = (chi2 > max(60.0, 4.0 * med_chi2)) & (slab_var > max(0.35, 3.5 * base_var))
        fvar = np.repeat(np.where(is_f, np.maximum(slab_var - base_var, 1.0), 0.0), 24, axis=1)
    return fvar


def make_Q(P_t, z_k):
    PZ = P_t @ z_k
    G_inv = np.linalg.pinv(z_k.T @ PZ + 1e-10 * np.eye(z_k.shape[1]))
    return lambda M_kv: P_t @ M_kv - PZ @ (G_inv @ (PZ.T @ M_kv))


def compute_fault_hat(R_kv, fvar, Qop, d_inv, DiM, core_inv):
    if not np.any(fvar > 0):
        return np.zeros_like(R_kv)
    f_mask = fvar > 0.0
    sf = np.sqrt(fvar[f_mask])
    Mr = Qop(apply_S_clean(R_kv, d_inv, DiM, core_inv))
    rhs = sf * Mr[f_mask]
    x_s = np.zeros_like(rhs)
    r_s = rhs.copy()
    p_s = r_s.copy()
    rr = float(np.dot(r_s, r_s))
    tmp = np.zeros_like(R_kv)
    for _ in range(12):
        if rr < 1e-10:
            break
        tmp.fill(0.0)
        tmp[f_mask] = sf * p_s
        Mp = Qop(apply_S_clean(tmp, d_inv, DiM, core_inv))
        Ap = p_s + sf * Mp[f_mask]
        alpha = rr / (float(np.dot(p_s, Ap)) + 1e-18)
        x_s += alpha * p_s
        r_s -= alpha * Ap
        rr_new = float(np.dot(r_s, r_s))
        p_s = r_s + (rr_new / (rr + 1e-18)) * p_s
        rr = rr_new
    out = np.zeros_like(R_kv)
    out[f_mask] = sf * x_s
    return out


def fit_beta(R_kv, z_k, t_idx, rho, fvar):
    Tk, V = R_kv.shape
    if V < 24 or V % 24 != 0:
        Pt = ar1_cov_inv(t_idx, rho)
        PZ = Pt @ z_k
        return np.linalg.lstsq(z_k.T @ PZ + 1e-10 * np.eye(z_k.shape[1]), PZ.T @ R_kv, rcond=None)[0]
    beta = np.empty((z_k.shape[1], V), dtype=np.float64)
    for sl in range(V // 24):
        cols = slice(24 * sl, 24 * (sl + 1))
        clean = fvar[:, 24 * sl] == 0.0
        if np.sum(clean) < z_k.shape[1] + 2:
            clean = np.ones(Tk, dtype=bool)
        Pt_c = ar1_cov_inv(t_idx[clean], rho)
        Zc = z_k[clean]
        PZc = Pt_c @ Zc
        beta[:, cols] = np.linalg.lstsq(Zc.T @ PZc + 1e-10 * np.eye(z_k.shape[1]), PZc.T @ R_kv[clean, cols], rcond=None)[0]
    return beta


def solve_calibrate(localizer, mode):
    xy, sigma, group, gaze = localizer["xy"], localizer["sigma"], localizer["group"], localizer["gaze"]
    noise, modes, rho = localizer["noise"], localizer["modes"], float(localizer["rho"])
    U = localizer["known"]
    run = localizer["runs"][0]
    V = xy.shape[0]
    phi = compute_phi(xy, sigma, gaze)
    j = run["options"][0, run["look"]]
    E = len(j)
    U_ev = U[run["slot"]]
    g0 = np.einsum("evp,ep->ev", phi[j], U_ev[:, :64], optimize=True)
    g1 = np.einsum("evp,ep->ev", phi[j], U_ev[:, 64:], optimize=True)

    keep = run["keep"]
    t_idx = np.flatnonzero(keep)
    Tk = len(t_idx)
    y_k = run["y"][keep]
    z_k = run["z"][keep]
    h_k = run["h"][:, keep, :]
    retain, strength = run["retain"], run["strength"]
    seg_k, leak_k = run["segment"][keep], run["leak"][keep]
    n_seg = int(run["segment"].max()) + 1

    use_ar1 = mode not in ("naive",)
    use_modes = mode not in ("naive", "strong_no_modes")
    use_faults = mode not in ("naive", "strong_no_faults")
    use_adapt = mode not in ("naive", "r0_linear_gls", "strong_static_adapt")
    use_static_adapt = mode == "strong_static_adapt"
    use_leak_infer = mode not in ("naive", "r0_linear_gls", "strong_avg_leak")
    use_avg_leak = mode == "strong_avg_leak"

    P_t = ar1_cov_inv(t_idx, rho if use_ar1 else 0.0)
    Qop = make_Q(P_t, z_k)
    d_inv, DiM, core_inv = spatial_prec_factors(noise, modes, use_modes=use_modes)

    # Linear init
    Qy = Qop(y_k)
    W = np.zeros((V, 2), dtype=np.float64)
    for g_i in range(h_k.shape[0]):
        mask = group == g_i
        if not np.any(mask):
            continue
        Hg = h_k[g_i]
        QHg = Qop(Hg)
        A0, A1 = Hg @ g0[:, mask], Hg @ g1[:, mask]
        QA0, QA1 = QHg @ g0[:, mask], QHg @ g1[:, mask]
        a00 = np.sum(A0 * QA0, axis=0) + 1e-3
        a01 = np.sum(A0 * QA1, axis=0)
        a11 = np.sum(A1 * QA1, axis=0) + 1e-3
        b0, b1 = np.sum(A0 * Qy[:, mask], axis=0), np.sum(A1 * Qy[:, mask], axis=0)
        det = a00 * a11 - a01 * a01
        W[mask, 0] = (a11 * b0 - a01 * b1) / det
        W[mask, 1] = (-a01 * b0 + a00 * b1) / det
    W = np.clip(W, -1.9, 1.9)

    if mode in ("naive", "bypass") or V < 24:
        return np.ascontiguousarray(W, dtype=np.float64)

    u = np.zeros(n_seg, dtype=np.int64)
    fvar = np.zeros((Tk, V), dtype=np.float64)
    f_hat = np.zeros_like(y_k)

    def fwd_jac(W_cur):
        d = g0 * W_cur[None, :, 0] + g1 * W_cur[None, :, 1]
        if use_adapt:
            S = np.zeros((E, V), dtype=np.float64)
            b = np.empty((E, V), dtype=np.float64)
            dS0 = np.zeros((E, V), dtype=np.float64)
            dS1 = np.zeros((E, V), dtype=np.float64)
            db0 = np.empty((E, V), dtype=np.float64)
            db1 = np.empty((E, V), dtype=np.float64)
            for e in range(E):
                inv_d = 1.0 / (1.0 + strength * S[e])
                b[e] = d[e] * inv_d
                inv_d2 = inv_d * inv_d
                db0[e] = g0[e] * inv_d - d[e] * strength * dS0[e] * inv_d2
                db1[e] = g1[e] * inv_d - d[e] * strength * dS1[e] * inv_d2
                if e < E - 1:
                    de = d[e]
                    de2 = de * de
                    dphi = (1.0 - retain[e]) * 1.28 * de / ((0.64 + de2) ** 2)
                    S[e + 1] = retain[e] * S[e] + (1.0 - retain[e]) * (de2 / (0.64 + de2))
                    dS0[e + 1] = retain[e] * dS0[e] + dphi * g0[e]
                    dS1[e + 1] = retain[e] * dS1[e] + dphi * g1[e]
        elif use_static_adapt:
            # Competent heuristic: constant average adaptation S_bar = 0.45
            inv_d = 1.0 / (1.0 + 0.45 * strength)[None, :]
            b = d * inv_d
            db0 = g0 * inv_d
            db1 = g1 * inv_d
        else:
            b = d
            db0 = g0
            db1 = g1
        D = np.empty((Tk, V), dtype=np.float64)
        J0 = np.empty((Tk, V), dtype=np.float64)
        J1 = np.empty((Tk, V), dtype=np.float64)
        for g_i in range(h_k.shape[0]):
            mask = group == g_i
            if np.any(mask):
                Hg = h_k[g_i]
                D[:, mask] = Hg @ b[:, mask]
                J0[:, mask] = Hg @ db0[:, mask]
                J1[:, mask] = Hg @ db1[:, mask]
        return D, J0, J1

    def get_f():
        if use_leak_infer:
            return leak_k[np.arange(Tk), u[seg_k]]
        if use_avg_leak:
            return 0.5 * (leak_k[:, 0] + leak_k[:, 1])
        return np.zeros(Tk, dtype=np.float64)

    for outer in range(4):
        D, _, _ = fwd_jac(W)
        f_cur = get_f()
        if use_leak_infer:
            beta = fit_beta(y_k - apply_mixing(D, f_cur), z_k, t_idx, rho if use_ar1 else 0.0, fvar)
            y_cl = y_k - z_k @ beta
            for s_i in range(n_seg):
                rows = seg_k == s_i
                vals = []
                for cand in (0, 1):
                    res = y_cl[rows] - apply_mixing(D[rows], leak_k[rows, cand])
                    vals.append(np.sum(res * apply_S_fvar(res, d_inv, modes, fvar[rows], use_modes=use_modes)))
                u[s_i] = 0 if vals[0] <= vals[1] else 1
            f_cur = get_f()

        if use_faults and outer >= 1:
            A_cur = apply_mixing(D, f_cur)
            beta = fit_beta(y_k - A_cur, z_k, t_idx, rho if use_ar1 else 0.0, fvar)
            fvar = detect_faults(y_k - A_cur - z_k @ beta, noise, modes, use_modes=use_modes)
            f_hat = compute_fault_hat(y_k - A_cur, fvar, Qop, d_inv, DiM, core_inv)

        for _ in range(2):
            D, J0, J1 = fwd_jac(W)
            res = (y_k - f_hat) - apply_mixing(D, f_cur)
            def apply_J(dw):
                return apply_mixing(J0 * dw[None, :, 0] + J1 * dw[None, :, 1], f_cur)
            def apply_JT(G_tv):
                GD = apply_mixing(G_tv, f_cur)
                return np.column_stack([np.sum(J0 * GD, axis=0), np.sum(J1 * GD, axis=0)])
            rhs = apply_JT(Qop(apply_S_clean(res, d_inv, DiM, core_inv))).ravel()
            def mv(vf):
                return apply_JT(Qop(apply_S_clean(apply_J(vf.reshape(V, 2)), d_inv, DiM, core_inv))).ravel() + 1e-4 * vf
            x_cg = np.zeros(2 * V)
            r_cg = rhs.copy()
            p_cg = r_cg.copy()
            rr = float(np.dot(r_cg, r_cg))
            for _it in range(22):
                if rr < 1e-11:
                    break
                Ap = mv(p_cg)
                alpha = rr / (float(np.dot(p_cg, Ap)) + 1e-18)
                x_cg += alpha * p_cg
                r_cg -= alpha * Ap
                rr_new = float(np.dot(r_cg, r_cg))
                p_cg = r_cg + (rr_new / (rr + 1e-18)) * p_cg
                rr = rr_new
            W = np.clip(W + x_cg.reshape(V, 2), -1.95, 1.95)
    return np.ascontiguousarray(W, dtype=np.float64)


def solve_recover(scan, M, mode):
    group, cov, noise, modes, rho = scan["group"], scan["cov"], scan["noise"], scan["modes"], float(scan["rho"])
    runs = scan["runs"]
    R = len(runs)
    N = runs[0]["slot"].shape[0]
    V = M.shape[1]
    B = int(runs[0]["epoch"].max()) + 1
    K = runs[0]["options"].shape[0]

    if V < 24:
        return np.zeros((R, B), dtype=np.int64), np.zeros((N, 128), dtype=np.float64)

    if mode == "bypass":
        # Standalone bypass: ignores passed maps M, uses fixed positive constant maps!
        M_use = np.abs(M) + 0.05
    else:
        M_use = M

    use_ar1 = mode not in ("naive",)
    use_modes = mode not in ("naive", "strong_no_modes")
    use_faults = mode not in ("naive", "strong_no_faults")
    use_adapt = mode not in ("naive", "r0_linear_gls", "strong_static_adapt", "bypass")
    use_static_adapt = mode == "strong_static_adapt"
    use_leak_infer = mode not in ("naive", "r0_linear_gls", "strong_avg_leak", "bypass")
    use_avg_leak = mode == "strong_avg_leak"

    cov_inv = np.eye(128) if mode == "naive" else np.linalg.inv(cov + 1e-10 * np.eye(128))
    d_inv, DiM, core_inv = spatial_prec_factors(noise, modes, use_modes=use_modes)

    rinfo = []
    for r in range(R):
        run = runs[r]
        keep = run["keep"]
        t_idx = np.flatnonzero(keep)
        Tk = len(t_idx)
        P_t = ar1_cov_inv(t_idx, rho if use_ar1 else 0.0)
        z_k = run["z"][keep]
        Qop = make_Q(P_t, z_k)
        n_seg = int(run["segment"].max()) + 1
        rinfo.append(dict(
            t_idx=t_idx, Tk=Tk, z_k=z_k, Qop=Qop, y_k=run["y"][keep],
            h_k=run["h"][:, keep, :], seg_k=run["segment"][keep],
            leak_k=run["leak"][keep], n_seg=n_seg,
            u=np.zeros(n_seg, dtype=np.int64),
            fvar=np.zeros((Tk, V), dtype=np.float64),
            f_hat=np.zeros((Tk, V), dtype=np.float64),
        ))

    def get_f_r(r):
        ri = rinfo[r]
        if use_leak_infer:
            return ri["leak_k"][np.arange(ri["Tk"]), ri["u"][ri["seg_k"]]]
        if use_avg_leak:
            return 0.5 * (ri["leak_k"][:, 0] + ri["leak_k"][:, 1])
        return np.zeros(ri["Tk"], dtype=np.float64)

    def fwd_cache(r, X_cur, o_r):
        run, ri = runs[r], rinfo[r]
        slot = run["slot"]
        j = run["options"][o_r[run["epoch"]], run["look"]]
        E = len(slot)
        M_ev = M_use[j]
        d = np.einsum("evk,ek->ev", M_ev, X_cur[slot], optimize=True)
        retain, strength = run["retain"], run["strength"]
        if use_adapt:
            S = np.zeros((E, V), dtype=np.float64)
            b = np.empty((E, V), dtype=np.float64)
            denom = np.empty((E, V), dtype=np.float64)
            dphi = np.empty((E - 1, V), dtype=np.float64)
            for e in range(E):
                den = 1.0 + strength * S[e]
                denom[e] = den
                b[e] = d[e] / den
                if e < E - 1:
                    de = d[e]
                    de2 = de * de
                    S[e + 1] = retain[e] * S[e] + (1.0 - retain[e]) * (de2 / (0.64 + de2))
                    dphi[e] = (1.0 - retain[e]) * 1.28 * de / ((0.64 + de2) ** 2)
        elif use_static_adapt:
            denom = np.broadcast_to((1.0 + 0.45 * strength)[None, :], (E, V)).copy()
            b = d / denom
            dphi = np.zeros((E - 1, V), dtype=np.float64)
        else:
            denom = np.ones((E, V), dtype=np.float64)
            b = d
            dphi = np.zeros((E - 1, V), dtype=np.float64)
        D = np.empty((ri["Tk"], V), dtype=np.float64)
        for g_i in range(ri["h_k"].shape[0]):
            mask = group == g_i
            if np.any(mask):
                D[:, mask] = ri["h_k"][g_i] @ b[:, mask]
        return D, dict(M_ev=M_ev, d=d, denom=denom, dphi=dphi)

    def update_u_f(r, D, do_f=True):
        ri = rinfo[r]
        if use_leak_infer:
            f_cur = get_f_r(r)
            beta = fit_beta(ri["y_k"] - apply_mixing(D, f_cur), ri["z_k"], ri["t_idx"], rho if use_ar1 else 0.0, ri["fvar"])
            y_cl = ri["y_k"] - ri["z_k"] @ beta
            for s_i in range(ri["n_seg"]):
                rows = ri["seg_k"] == s_i
                vals = []
                for c_u in (0, 1):
                    res = y_cl[rows] - apply_mixing(D[rows], ri["leak_k"][rows, c_u])
                    vals.append(np.sum(res * apply_S_fvar(res, d_inv, modes, ri["fvar"][rows], use_modes=use_modes)))
                ri["u"][s_i] = 0 if vals[0] <= vals[1] else 1
        if use_faults and do_f:
            f_cur = get_f_r(r)
            A_cur = apply_mixing(D, f_cur)
            beta = fit_beta(ri["y_k"] - A_cur, ri["z_k"], ri["t_idx"], rho if use_ar1 else 0.0, ri["fvar"])
            ri["fvar"] = detect_faults(ri["y_k"] - A_cur - ri["z_k"] @ beta, noise, modes, use_modes=use_modes)
            ri["f_hat"] = compute_fault_hat(ri["y_k"] - A_cur, ri["fvar"], ri["Qop"], d_inv, DiM, core_inv)

    def gn_step(X_cur, O_cur, active_runs, cg_iters=22):
        caches, f_map, res_map = {}, {}, {}
        for r in active_runs:
            D, c = fwd_cache(r, X_cur, O_cur[r])
            ri = rinfo[r]
            f_cur = get_f_r(r)
            caches[r], f_map[r], res_map[r] = c, f_cur, (ri["y_k"] - ri["f_hat"]) - apply_mixing(D, f_cur)

        def apply_J_r(r, dX):
            run, ri, c = runs[r], rinfo[r], caches[r]
            slot = run["slot"]
            E = len(slot)
            dd = np.einsum("evk,ek->ev", c["M_ev"], dX[slot], optimize=True)
            if use_adapt:
                dS = np.zeros(V, dtype=np.float64)
                db = np.empty((E, V), dtype=np.float64)
                retain, strength = run["retain"], run["strength"]
                for e in range(E):
                    inv_d = 1.0 / c["denom"][e]
                    db[e] = dd[e] * inv_d - c["d"][e] * strength * dS * (inv_d * inv_d)
                    if e < E - 1:
                        dS = retain[e] * dS + c["dphi"][e] * dd[e]
            else:
                db = dd / c["denom"]
            dD = np.empty((ri["Tk"], V), dtype=np.float64)
            for g_i in range(ri["h_k"].shape[0]):
                mask = group == g_i
                if np.any(mask):
                    dD[:, mask] = ri["h_k"][g_i] @ db[:, mask]
            return apply_mixing(dD, f_map[r])

        def apply_JT_r(r, G_tv):
            run, ri, c = runs[r], rinfo[r], caches[r]
            slot = run["slot"]
            E = len(slot)
            G_D = apply_mixing(G_tv, f_map[r])
            gb = np.empty((E, V), dtype=np.float64)
            for g_i in range(ri["h_k"].shape[0]):
                mask = group == g_i
                if np.any(mask):
                    gb[:, mask] = ri["h_k"][g_i].T @ G_D[:, mask]
            if use_adapt:
                retain, strength = run["retain"], run["strength"]
                gd = np.empty((E, V), dtype=np.float64)
                gS_next = np.zeros(V, dtype=np.float64)
                for e in range(E - 1, -1, -1):
                    inv_d = 1.0 / c["denom"][e]
                    gd[e] = gb[e] * inv_d + (c["dphi"][e] * gS_next if e < E - 1 else 0.0)
                    gS_next = -gb[e] * c["d"][e] * strength * (inv_d * inv_d) + (retain[e] * gS_next if e < E - 1 else 0.0)
            else:
                gd = gb / c["denom"]
            out = np.zeros((N, 128), dtype=np.float64)
            out[slot] = np.einsum("ev,evk->ek", gd, c["M_ev"], optimize=True)
            return out

        rhs = -(X_cur @ cov_inv)
        for r in active_runs:
            ri = rinfo[r]
            rhs += apply_JT_r(r, ri["Qop"](apply_S_clean(res_map[r], d_inv, DiM, core_inv)))
        rhs_flat = rhs.ravel()

        def mv(vf):
            dX = vf.reshape(N, 128)
            out = dX @ cov_inv
            for r in active_runs:
                ri = rinfo[r]
                out += apply_JT_r(r, ri["Qop"](apply_S_clean(apply_J_r(r, dX), d_inv, DiM, core_inv)))
            return out.ravel()

        x_cg = np.zeros_like(rhs_flat)
        r_cg = rhs_flat.copy()
        p_cg = r_cg.copy()
        rr = float(np.dot(r_cg, r_cg))
        for _ in range(cg_iters):
            if rr < 1e-10:
                break
            Ap = mv(p_cg)
            alpha = rr / (float(np.dot(p_cg, Ap)) + 1e-18)
            x_cg += alpha * p_cg
            r_cg -= alpha * Ap
            rr_new = float(np.dot(r_cg, r_cg))
            p_cg = r_cg + (rr_new / (rr + 1e-18)) * p_cg
            rr = rr_new
        return np.clip(X_cur + x_cg.reshape(N, 128), -7.9, 7.9)

    def reg_run(r, X_cur):
        ri = rinfo[r]
        best_s = np.inf
        best_o = np.zeros(B, dtype=np.int64)
        best_u = ri["u"].copy()
        for o0 in range(K):
            for o1 in range(K):
                oc = np.array([o0, o1], dtype=np.int64)
                D, _ = fwd_cache(r, X_cur, oc)
                if use_leak_infer:
                    f_mid = 0.5 * (ri["leak_k"][:, 0] + ri["leak_k"][:, 1])
                    beta = fit_beta(ri["y_k"] - apply_mixing(D, f_mid), ri["z_k"], ri["t_idx"], rho if use_ar1 else 0.0, ri["fvar"])
                    y_cl = ri["y_k"] - ri["z_k"] @ beta
                    uc = np.zeros(ri["n_seg"], dtype=np.int64)
                    for s_i in range(ri["n_seg"]):
                        rows = ri["seg_k"] == s_i
                        vals = []
                        for cu in (0, 1):
                            res = y_cl[rows] - apply_mixing(D[rows], ri["leak_k"][rows, cu])
                            vals.append(np.sum(res * apply_S_fvar(res, d_inv, modes, ri["fvar"][rows], use_modes=use_modes)))
                        uc[s_i] = 0 if vals[0] <= vals[1] else 1
                    fc = ri["leak_k"][np.arange(ri["Tk"]), uc[ri["seg_k"]]]
                else:
                    uc = ri["u"].copy()
                    fc = get_f_r(r)
                res = (ri["y_k"] - ri["f_hat"]) - apply_mixing(D, fc)
                sc = float(np.sum(res * ri["Qop"](apply_S_clean(res, d_inv, DiM, core_inv))))
                if sc < best_s:
                    best_s = sc
                    best_o = oc
                    best_u = uc
        ri["u"] = best_u
        return best_o

    O = np.zeros((R, B), dtype=np.int64)
    X = np.zeros((N, 128), dtype=np.float64)
    if mode == "bypass":
        X = gn_step(X, O, [0], cg_iters=10)
        return np.ascontiguousarray(O, dtype=np.int64), np.ascontiguousarray(X, dtype=np.float64)

    for it in range(2):
        X = gn_step(X, O, [0], cg_iters=18)
        D0, _ = fwd_cache(0, X, O[0])
        update_u_f(0, D0, do_f=(it >= 1))
    n_outer = 2 if mode in ("naive", "r0_linear_gls") else 3
    for outer in range(n_outer):
        if outer in (0, 1):
            for r in range(1, R):
                O[r] = reg_run(r, X)
                Dr, _ = fwd_cache(r, X, O[r])
                update_u_f(r, Dr, do_f=True)
        X = gn_step(X, O, list(range(R)), cg_iters=25 if outer < n_outer - 1 else 35)
        for r in range(R):
            Dr, _ = fwd_cache(r, X, O[r])
            update_u_f(r, Dr, do_f=True)
    return np.ascontiguousarray(O, dtype=np.int64), np.ascontiguousarray(X, dtype=np.float64)
'''


def build_control_workspace(ctrl_name, mode):
    cdir = os.path.join(CTRL_ROOT, ctrl_name)
    if os.path.exists(cdir):
        shutil.rmtree(cdir)
    os.makedirs(cdir, exist_ok=True)
    for fn in os.listdir(ENV_DIR):
        if fn.endswith(".py") or fn == "CONTRACT.md":
            shutil.copy2(os.path.join(ENV_DIR, fn), os.path.join(cdir, fn))
    with open(os.path.join(cdir, "r1_ctrl_solver.py"), "w", encoding="utf-8") as fh:
        fh.write(SOLVER_CODE)

    bme_path = os.path.join(cdir, "brain_moe_encoder.py")
    with open(bme_path, "r", encoding="utf-8") as fh:
        src = fh.read()
    src = src.replace(
        'raise NotImplementedError("calibrate")',
        f'from r1_ctrl_solver import solve_calibrate; return solve_calibrate(localizer, "{mode}")',
    )
    src = src.replace(
        'raise NotImplementedError("recover")',
        f'from r1_ctrl_solver import solve_recover; return solve_recover(scan, maps, "{mode}")',
    )
    with open(bme_path, "w", encoding="utf-8") as fh:
        fh.write(src)

    rtr_path = os.path.join(cdir, "routers.py")
    with open(rtr_path, "r", encoding="utf-8") as fh:
        rsrc = fh.read()
    rsrc = rsrc.replace(
        'raise NotImplementedError("subject_maps")',
        'from r1_ctrl_solver import build_maps; return build_maps(scan, tuning)',
    )
    with open(rtr_path, "w", encoding="utf-8") as fh:
        fh.write(rsrc)
    return cdir


def run_control(ctrl_name, mode):
    cdir = build_control_workspace(ctrl_name, mode)
    ldir = os.path.join(LOG_ROOT, ctrl_name)
    if os.path.exists(ldir):
        shutil.rmtree(ldir)
    os.makedirs(ldir, exist_ok=True)
    cname = f"bme188-ctrl-{ctrl_name.replace('_', '-')}"
    t0 = time.monotonic()
    cmd = [
        "docker", "run", "--rm", "--name", cname, "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{cdir}:/workspace:ro",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{ldir}:/logs/verifier",
        IMAGE,
        "bash", "/tests/test.sh",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=450)
    dt = time.monotonic() - t0
    with open(os.path.join(ldir, "reward.txt")) as fh:
        reward = float(fh.read().strip())
    with open(os.path.join(ldir, "results.json")) as fh:
        data = json.load(fh)
    failed_fams = [k for k, v in data["families"].items() if v["fail"] > 0]
    pooled = data.get("metrics", {}).get("pooled", {})
    worst = data.get("metrics", {}).get("worst_regime", {})
    print(f"[{ctrl_name:28s}] reward={reward:.1f} pass={data['counts']['pass']}/{data['counts']['total']} "
          f"fail_fams={len(failed_fams)} time={dt:.1f}s")
    if pooled:
        print("   pooled:", {k: round(v, 4) for k, v in pooled.items()})
        print("   worst :", {k: round(v, 4) for k, v in worst.items()})
    else:
        print("   failed families:", failed_fams[:6])
    return ctrl_name, reward, data, dt


if __name__ == "__main__":
    os.makedirs(LOG_ROOT, exist_ok=True)
    controls = [
        ("r1_ctrl2_standalone_bypass", "bypass"),
        ("r1_ctrl3_decoupled_naive", "naive"),
        ("r1_ctrl4_r0_winner_linear", "r0_linear_gls"),
        ("r1_ctrl5a_strong_static_adpt", "strong_static_adapt"),
        ("r1_ctrl5b_strong_avg_leak", "strong_avg_leak"),
        ("r1_ctrl5c_strong_no_faults", "strong_no_faults"),
        ("r1_ctrl5d_strong_no_modes", "strong_no_modes"),
    ]
    summary = {}
    for name, mode in controls:
        _, rew, data, dt = run_control(name, mode)
        summary[name] = {
            "reward": rew,
            "counts": data["counts"],
            "failed_families": [k for k, v in data["families"].items() if v["fail"] > 0],
            "metrics": data.get("metrics", {}),
            "elapsed_sec": round(dt, 2),
        }
    with open(os.path.join(LOG_ROOT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("\nALL CONTROLS DONE. rewards:", {k: v["reward"] for k, v in summary.items()})
