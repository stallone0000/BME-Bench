"""Control 4: strong-competent classical baseline.
Clean, bug-free full pipeline:
- NaN column interpolation + 3x3 nanmedian despiking on drafts
- Dose-informed Hungarian matching with lateral reflection check
- Robust Huber scalar per-beam gain estimation (ignores 2D planar log-gain tilt)
- Joint Huber-dose + calibrated-draft + smoothness L-BFGS-B MAP refinement
- Exact aperture support, PTV mean=1 normalization, and [0, 4] bounds.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize


def _huber(r, delta):
    ar = np.abs(r)
    q = ar <= delta
    return float(np.sum(np.where(q, 0.5 * r * r, delta * (ar - 0.5 * delta)))), np.where(q, r, delta * np.sign(r))


def recover(A, dose, valid, ptv, organ, angles, nominal, drafts, aperture):
    v_idx = np.flatnonzero(valid.ravel())
    ptv_idx = np.flatnonzero(ptv.ravel())
    A_v = A[v_idx]
    A_ptv = A[ptv_idx]
    y_v = dose.ravel()[v_idx]
    ap_mask = aperture > 0.0
    active = np.flatnonzero(ap_mask.ravel())
    A_va = A_v[:, active]
    A_ptv_a = A_ptv[:, active]

    # 1. Despike & interpolate NaNs in drafts
    cleaned = np.zeros_like(drafts, dtype=np.float64)
    inlier = np.isfinite(drafts)
    for k in range(9):
        d = drafts[k].copy()
        med = np.zeros_like(d)
        for z in range(12):
            for u in range(16):
                patch = d[max(0, z - 1) : min(12, z + 2), max(0, u - 1) : min(16, u + 2)]
                fp = patch[np.isfinite(patch)]
                med[z, u] = float(np.median(fp)) if fp.size else 0.0
        fin = np.isfinite(d)
        imp = fin & (np.abs(d - med) > np.maximum(0.28, 0.35 * med))
        inlier[k] = fin & (~imp)
        filled = np.where(inlier[k], d, med)
        for z in range(12):
            ok = inlier[k, z]
            if ok.any() and not ok.all():
                idx = np.arange(16)
                need = (~ok) & (med[z] == 0.0)
                if need.any():
                    filled[z, need] = np.interp(idx[need], idx[ok], filled[z, ok])
        cleaned[k] = np.maximum(filled, 0.0)

    # 2. Match drafts to beams via aperture*nominal correlation with flip test
    ref = aperture * np.maximum(nominal, 0.05)
    cost = np.zeros((9, 9), dtype=np.float64)
    best_flip = np.zeros((9, 9), dtype=bool)
    for b in range(9):
        rb = ref[b].ravel()
        rb = rb - rb.mean()
        rn = float(np.linalg.norm(rb)) + 1e-8
        ap_b = ap_mask[b]
        for k in range(9):
            bc, bf = 1e9, False
            for fl in (False, True):
                dk = cleaned[k][:, ::-1] if fl else cleaned[k]
                mk = inlier[k][:, ::-1] if fl else inlier[k]
                out_m = mk & (~ap_b)
                in_m = mk & ap_b
                leak = (
                    float(np.mean(dk[out_m] ** 2)) / (float(np.mean(dk[in_m] ** 2)) + 1e-6)
                    if out_m.any() and in_m.any()
                    else 0.0
                )
                v = (dk * ap_b).ravel()
                v = v - v.mean()
                vn = float(np.linalg.norm(v)) + 1e-8
                cv = (1.0 - float(np.dot(rb, v)) / (rn * vn)) + 1.2 * leak
                if cv < bc:
                    bc, bf = cv, fl
            cost[b, k] = bc
            best_flip[b, k] = bf

    _, perm_map = linear_sum_assignment(cost)
    aligned = np.zeros((9, 12, 16), dtype=np.float64)
    al_ok = np.zeros((9, 12, 16), dtype=bool)
    for b in range(9):
        k = int(perm_map[b])
        if best_flip[b, k]:
            aligned[b] = cleaned[k][:, ::-1] * ap_mask[b]
            al_ok[b] = inlier[k][:, ::-1] & ap_mask[b]
        else:
            aligned[b] = cleaned[k] * ap_mask[b]
            al_ok[b] = inlier[k] & ap_mask[b]

    # 3. Robust Huber scalar per-beam gain estimation (9 parameters, no planar tilt)
    B_mat = np.column_stack([A_v[:, b * 192 : (b + 1) * 192] @ aligned[b].ravel() for b in range(9)])
    B_ptv = np.column_stack([A_ptv[:, b * 192 : (b + 1) * 192] @ aligned[b].ravel() for b in range(9)])

    def gain_obj(g):
        r = B_mat @ g - y_v
        fl, gl = _huber(r, 0.025)
        mp = float(np.mean(B_ptv @ g)) - 1.0
        f = fl + 120.0 * (mp ** 2)
        grad = B_mat.T @ gl + (240.0 * mp / ptv_idx.size) * B_ptv.sum(axis=0)
        return f, grad

    rg = minimize(gain_obj, np.ones(9), jac=True, method="L-BFGS-B", bounds=[(0.2, 4.0)] * 9, options={"maxiter": 40})
    X_cal = aligned * rg.x[:, None, None]

    # 4. Joint Huber dose + scalar-calibrated draft + smoothness MAP refinement
    x_prior = X_cal.ravel()[active]
    ok_act = al_ok.ravel()[active]
    w_dr = np.where(ok_act, 1.0, 0.0)

    def map_obj(x):
        r_d = A_va @ x - y_v
        f_d, g_d = _huber(r_d, 0.022)
        f = 2200.0 * f_d
        grad = 2200.0 * (A_va.T @ g_d)

        mp = float(np.mean(A_ptv_a @ x)) - 1.0
        f += 2.0e5 * (mp ** 2)
        grad += (4.0e5 * mp / ptv_idx.size) * np.asarray(A_ptv_a.sum(axis=0)).ravel()

        r_f = x - x_prior
        f += 6.0 * float(np.sum(w_dr * (r_f ** 2)))
        grad += 12.0 * w_dr * r_f

        X3 = np.zeros(1728, dtype=np.float64)
        X3[active] = x
        X3 = X3.reshape(9, 12, 16)
        dz = X3[:, 1:, :] - X3[:, :-1, :]
        du = X3[:, :, 1:] - X3[:, :, :-1]
        lam = 4.0
        f += 0.5 * lam * float(np.sum(dz ** 2) + np.sum(du ** 2))
        G3 = np.zeros_like(X3)
        G3[:, 1:, :] += lam * dz
        G3[:, :-1, :] -= lam * dz
        G3[:, :, 1:] += lam * du
        G3[:, :, :-1] -= lam * du
        grad += G3.ravel()[active]
        return f, grad

    res = minimize(
        map_obj,
        np.clip(x_prior, 0.0, 4.0),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, 4.0)] * active.size,
        options={"maxiter": 60},
    )
    X = np.zeros(1728, dtype=np.float64)
    X[active] = res.x
    X = X.reshape(9, 12, 16)
    D = (A @ X.ravel()).reshape(12, 32, 32)
    m = float(D[ptv].mean())
    if m > 1e-8:
        X = np.clip(X / m, 0.0, 4.0)
    return X
