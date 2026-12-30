"""Independent exact mathematical references and scoring functions for BME-146.

Implemented strictly from CONTRACT.md using CPU binary64 arithmetic.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from scipy.optimize import minimize

MALIGNANT_IDX = np.array([1, 2, 4], dtype=np.int64)
BENIGN_IDX = np.array([0, 3, 5], dtype=np.int64)
CONTRAST_VEC = np.array([-1.0, 1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64) / 3.0

PART3_POOLED_CEILINGS = {
    "diagnosis": 0.169,
    "risk_exceedance": 0.155,
    "spatial_evidence": 0.172,
    "chart_evidence": 0.170,
    "cross_modal_covariance": 0.133,
}
PART3_REGIME_CEILINGS = {
    "diagnosis": 0.181,
    "risk_exceedance": 0.172,
    "spatial_evidence": 0.184,
    "chart_evidence": 0.182,
    "cross_modal_covariance": 0.143,
}

PART4_POOLED_CEILINGS = {
    "residual_nll": 0.446,
    "residual_brier": 0.480,
    "mean_cardinality": 2.98,
    "omission_0_23": 0.095,
    "omission_10_23": 0.111,
}
PART4_REGIME_CEILINGS = {
    "residual_nll": 0.626,
    "residual_brier": 0.636,
    "mean_cardinality": 3.70,
    "omission_0_23": 0.114,
    "omission_10_23": 0.143,
}


# ---------------------------------------------------------------------------
# Part 1: Static simplex calibration
# ---------------------------------------------------------------------------

def _project_simplex(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = int(np.flatnonzero(cond)[-1])
    theta = cssv[rho] / float(rho + 1)
    w = np.maximum(v - theta, 0.0)
    s = w.sum()
    return w / s if s > 0 else np.full_like(w, 1.0 / len(w))


def part1_obj_grad(w: np.ndarray, P: np.ndarray) -> tuple[float, np.ndarray]:
    mix = np.maximum(1e-300, w @ P)
    obj = float(-np.mean(np.log(mix)) + 0.06 * np.sum(w * w))
    grad = 0.12 * w - np.mean(P / mix[None, :], axis=1)
    return obj, grad


def part1_fw_gap(w: np.ndarray, val_preds: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    P = np.asarray(val_preds, dtype=np.float64)[:, np.arange(len(labels)), labels]
    _, g = part1_obj_grad(np.asarray(w, dtype=np.float64), P)
    return float(np.dot(g, w) - np.min(g))


def solve_part1_exact(val_preds: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Solve the strictly convex Part 1 simplex objective to machine precision (<1e-13)."""
    labels = np.asarray(labels, dtype=np.int64)
    P = np.asarray(val_preds, dtype=np.float64)[:, np.arange(len(labels)), labels]
    k = P.shape[0]

    # Multiplicative weights / EM warm start
    w = np.full(k, 1.0 / k, dtype=np.float64)
    for _ in range(40):
        mix = np.maximum(1e-300, w @ P)
        # Fixed-point-like step using gradient
        _, g = part1_obj_grad(w, P)
        step = 0.25
        w_new = _project_simplex(w - step * g)
        if np.linalg.norm(w_new - w) < 1e-12:
            w = w_new
            break
        w = w_new

    # SLSQP refine
    res = minimize(
        lambda x: part1_obj_grad(x, P),
        w,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda x: np.sum(x) - 1.0, "jac": lambda x: np.ones(k)}],
        options={"ftol": 1e-15, "maxiter": 500},
    )
    w = _project_simplex(res.x)

    # Active-set projected Newton polish for guaranteed <1e-13 FW gap even on extreme ratios
    for _ in range(80):
        obj, g = part1_obj_grad(w, P)
        gap = float(np.dot(g, w) - np.min(g))
        if gap <= 1e-14:
            break
        mix = np.maximum(1e-300, w @ P)
        inv_mix = 1.0 / mix
        # Hessian: (1/M) * (P / mix) @ (P / mix).T + 0.12 * I
        Q = P * inv_mix[None, :]
        H = (Q @ Q.T) / P.shape[1] + 0.12 * np.eye(k)

        # Active set: indices with w > 0 or g < dot(g, w)
        lam = float(np.dot(g, w))
        free = (w > 1e-14) | (g < lam - 1e-15)
        if np.sum(free) <= 1:
            idx = int(np.argmin(g))
            w_cand = np.zeros(k, dtype=np.float64)
            w_cand[idx] = 1.0
            obj_c, _ = part1_obj_grad(w_cand, P)
            if obj_c <= obj:
                w = w_cand
            break
        f_idx = np.flatnonzero(free)
        nf = len(f_idx)
        # Solve KKT system for Newton step d on free coordinates with sum(d) = 0:
        # [H_ff, 1; 1^T, 0] [d; mu] = [-g_f; 0]
        K = np.zeros((nf + 1, nf + 1), dtype=np.float64)
        K[:nf, :nf] = H[np.ix_(f_idx, f_idx)]
        K[:nf, nf] = 1.0
        K[nf, :nf] = 1.0
        rhs = np.zeros(nf + 1, dtype=np.float64)
        rhs[:nf] = -g[f_idx]
        try:
            sol = np.linalg.solve(K, rhs)
            d_f = sol[:nf]
        except np.linalg.LinAlgError:
            d_f = -(g[f_idx] - np.mean(g[f_idx]))

        d = np.zeros(k, dtype=np.float64)
        d[f_idx] = d_f
        # Backtracking line search along projected ray
        alpha = 1.0
        improved = False
        for _ls in range(40):
            w_try = _project_simplex(w + alpha * d)
            obj_try, _ = part1_obj_grad(w_try, P)
            if obj_try < obj - 1e-15 or (obj_try <= obj and float(np.dot(part1_obj_grad(w_try, P)[1], w_try) - np.min(part1_obj_grad(w_try, P)[1])) < gap):
                w = w_try
                improved = True
                break
            alpha *= 0.5
        if not improved:
            # Pairwise Frank-Wolfe step fallback
            j_min = int(np.argmin(g))
            pos = np.flatnonzero(w > 0)
            j_max = int(pos[np.argmax(g[pos])])
            if j_min == j_max:
                break
            e_dir = np.zeros(k, dtype=np.float64)
            e_dir[j_min] = 1.0
            e_dir[j_max] = -1.0
            max_step = w[j_max]
            denom = float(e_dir @ H @ e_dir)
            step = min(max_step, max(0.0, float(-(g @ e_dir) / max(denom, 1e-15))))
            if step <= 0:
                break
            w = _project_simplex(w + step * e_dir)
    return w


# ---------------------------------------------------------------------------
# Part 2: Exact analytical baseline-referenced chart-first multimodal evidence
# ---------------------------------------------------------------------------

def eval_F(panel, weights: np.ndarray, image: torch.Tensor, chart: torch.Tensor) -> np.ndarray:
    """Evaluate scalar malignant-vs-benign logit contrast F(u) for a batch."""
    w = np.asarray(weights, dtype=np.float64)
    w_eff = np.array([w[0] + 0.5 * w[4], w[1] + 0.5 * w[4], w[2], w[3]], dtype=np.float64)
    with torch.no_grad():
        logits = panel.forward(image, chart).numpy()  # (4, N, 6)
    contrasts = np.tensordot(logits, CONTRAST_VEC, axes=([2], [0]))  # (4, N)
    return w_eff @ contrasts


def _linear_roots_in_interval(a: np.ndarray, b: np.ndarray, lo: float, hi: float) -> list[float]:
    """Roots of a + b*t = 0 strictly inside (lo, hi)."""
    mask = np.abs(b) > 1e-15
    if not np.any(mask):
        return []
    t = -a[mask] / b[mask]
    valid = t[(t > lo + 1e-14) & (t < hi - 1e-14)]
    return valid.tolist()


def _quadratic_roots_in_interval(A: np.ndarray, B: np.ndarray, C: np.ndarray, lo: float, hi: float) -> list[float]:
    """Real roots of A*t^2 + B*t + C = 0 strictly inside (lo, hi)."""
    roots: list[float] = []
    # Nearly linear equations
    lin = np.abs(A) <= 1e-14 * np.maximum(1.0, np.abs(B) + np.abs(C))
    if np.any(lin):
        Bl = B[lin]
        Cl = C[lin]
        nz = np.abs(Bl) > 1e-15
        if np.any(nz):
            t = -Cl[nz] / Bl[nz]
            valid = t[(t > lo + 1e-14) & (t < hi - 1e-14)]
            roots.extend(valid.tolist())

    quad = ~lin
    if np.any(quad):
        Aq = A[quad]
        Bq = B[quad]
        Cq = C[quad]
        disc = Bq * Bq - 4.0 * Aq * Cq
        pos = disc >= 0.0
        if np.any(pos):
            Aq = Aq[pos]
            Bq = Bq[pos]
            Cq = Cq[pos]
            sd = np.sqrt(np.maximum(0.0, disc[pos]))
            # Numerically stable quadratic formula
            q = -0.5 * (Bq + np.where(Bq >= 0.0, sd, -sd))
            r1 = np.where(np.abs(Aq) > 0, q / Aq, np.nan)
            r2 = np.where(np.abs(q) > 1e-30, Cq / q, -Bq / Aq)
            for r in (r1, r2):
                valid = r[np.isfinite(r) & (r > lo + 1e-14) & (r < hi - 1e-14)]
                roots.extend(valid.tolist())
    return roots


def _unique_breakpoints(lo: float, hi: float, pts: list[float]) -> np.ndarray:
    arr = np.array([lo, hi] + pts, dtype=np.float64)
    arr.sort()
    out = [arr[0]]
    for val in arr[1:]:
        if val - out[-1] > 1e-13:
            out.append(val)
    if out[-1] < hi:
        out[-1] = hi
    return np.array(out, dtype=np.float64)


def _extract_panel_arrays(panel) -> dict[str, np.ndarray]:
    def lin_params(seq):
        l1 = seq[0]
        l2 = seq[3]
        return (
            l1.weight.detach().numpy().astype(np.float64),
            l1.bias.detach().numpy().astype(np.float64),
            l2.weight.detach().numpy().astype(np.float64),
            l2.bias.detach().numpy().astype(np.float64),
        )

    F_fix = panel.fixed.filters.detach().numpy().astype(np.float64)
    b_fix = panel.fixed.offsets.detach().numpy().astype(np.float64)
    F_ad = panel.joint.imaging_model.filters.detach().numpy().astype(np.float64)
    b_ad = panel.joint.imaging_model.offsets.detach().numpy().astype(np.float64)

    W1_ch, b1_ch, W2_ch, _ = lin_params(panel.chart.model)
    W1_ph, b1_ph, W2_ph, _ = lin_params(panel.photo.model)
    W1_ea, b1_ea, W2_ea, _ = lin_params(panel.early.model)
    W1_jo, b1_jo, W2_jo, _ = lin_params(panel.joint.classifier)

    return {
        "F_fix": F_fix, "b_fix": b_fix,
        "F_ad": F_ad, "b_ad": b_ad,
        "W1_ch": W1_ch, "b1_ch": b1_ch, "v2_ch": CONTRAST_VEC @ W2_ch,
        "W1_ph": W1_ph, "b1_ph": b1_ph, "v2_ph": CONTRAST_VEC @ W2_ph,
        "W1_ea_c": W1_ea[:, :27], "W1_ea_z": W1_ea[:, 27:], "b1_ea": b1_ea, "v2_ea": CONTRAST_VEC @ W2_ea,
        "W1_jo_z": W1_jo[:, :F_ad.shape[0]], "W1_jo_c": W1_jo[:, F_ad.shape[0]:], "b1_jo": b1_jo, "v2_jo": CONTRAST_VEC @ W2_jo,
    }


def explain_exact(
    panel,
    weights: np.ndarray,
    image: torch.Tensor,
    chart: torch.Tensor,
    regions: np.ndarray,
    image_base: torch.Tensor,
    chart_base: torch.Tensor,
) -> np.ndarray:
    """Exact analytical path-integral attribution along u(t) = (x0 + t*dx, c0 + (2t - t^2)*dc)."""
    w = np.asarray(weights, dtype=np.float64)
    w0 = w[0] + 0.5 * w[4]
    w1 = w[1] + 0.5 * w[4]
    w2 = w[2]
    w3 = w[3]

    p = _extract_panel_arrays(panel)
    x_all = image.detach().numpy().astype(np.float64)
    c_all = chart.detach().numpy().astype(np.float64)
    x0 = image_base.detach().numpy().astype(np.float64)
    c0 = chart_base.detach().numpy().astype(np.float64)
    reg = np.asarray(regions, dtype=np.int64)

    N = x_all.shape[0]
    H, W = reg.shape
    x0_flat = x0.reshape(-1)
    # Precompute flattened region masks (6, 3*H*W)
    reg_flat = np.broadcast_to(reg[None, :, :], (3, H, W)).reshape(-1)
    reg_masks = [np.flatnonzero(reg_flat == g) for g in range(6)]

    # Precompute baseline camera linear terms
    F_fix_x0 = p["F_fix"] @ x0_flat + p["b_fix"]
    F_ad_x0 = p["F_ad"] @ x0_flat + p["b_ad"]

    out = np.zeros((N, 14), dtype=np.float64)

    for i in range(N):
        dx_flat = x_all[i].reshape(-1) - x0_flat
        dc = c_all[i] - c0

        gx_acc = np.zeros_like(dx_flat)
        gc_acc = np.zeros_like(dc)

        # ---- Head 0: chart (pure quadratic in t) ----
        if w0 != 0.0 and np.any(dc != 0.0):
            W1c_dc = p["W1_ch"] @ dc
            C0 = p["W1_ch"] @ c0 + p["b1_ch"]
            roots = _quadratic_roots_in_interval(-W1c_dc, 2.0 * W1c_dc, C0, 0.0, 1.0)
            bps = _unique_breakpoints(0.0, 1.0, roots)
            for k in range(len(bps) - 1):
                t0, t1 = bps[k], bps[k + 1]
                tm = 0.5 * (t0 + t1)
                phi_m = 2.0 * tm - tm * tm
                pre = C0 + phi_m * W1c_dc
                active = (pre > 0.0).astype(np.float64)
                ds_c = (2.0 * t1 - t1 * t1) - (2.0 * t0 - t0 * t0)
                gc_acc += (w0 * ds_c) * ((p["v2_ch"] * active) @ p["W1_ch"])

        # ---- Fixed camera breakpoints (shared by Head 1 photo & Head 2 early) ----
        if w1 != 0.0 or w2 != 0.0:
            d_fix = p["F_fix"] @ dx_flat
            fix_bps = _unique_breakpoints(0.0, 1.0, _linear_roots_in_interval(F_fix_x0, d_fix, 0.0, 1.0))

            # Head 1: photo
            if w1 != 0.0 and np.any(dx_flat != 0.0):
                for m in range(len(fix_bps) - 1):
                    s0, s1 = fix_bps[m], fix_bps[m + 1]
                    sm = 0.5 * (s0 + s1)
                    cam_act = (F_fix_x0 + sm * d_fix > 0.0).astype(np.float64)
                    za = F_fix_x0 * cam_act
                    zb = d_fix * cam_act
                    h_a = p["W1_ph"] @ za + p["b1_ph"]
                    h_b = p["W1_ph"] @ zb
                    sub = _unique_breakpoints(s0, s1, _linear_roots_in_interval(h_a, h_b, s0, s1))
                    for k in range(len(sub) - 1):
                        r0, r1 = sub[k], sub[k + 1]
                        rm = 0.5 * (r0 + r1)
                        hid_act = (h_a + rm * h_b > 0.0).astype(np.float64)
                        gz = (p["v2_ph"] * hid_act) @ p["W1_ph"]
                        gx_acc += (w1 * (r1 - r0)) * ((gz * cam_act) @ p["F_fix"])

            # Head 2: early ([c(t), z_fix(t)])
            if w2 != 0.0 and (np.any(dx_flat != 0.0) or np.any(dc != 0.0)):
                W1c_dc = p["W1_ea_c"] @ dc
                W1c_c0 = p["W1_ea_c"] @ c0 + p["b1_ea"]
                for m in range(len(fix_bps) - 1):
                    s0, s1 = fix_bps[m], fix_bps[m + 1]
                    sm = 0.5 * (s0 + s1)
                    cam_act = (F_fix_x0 + sm * d_fix > 0.0).astype(np.float64)
                    za = F_fix_x0 * cam_act
                    zb = d_fix * cam_act
                    A = -W1c_dc
                    B = 2.0 * W1c_dc + p["W1_ea_z"] @ zb
                    C = W1c_c0 + p["W1_ea_z"] @ za
                    sub = _unique_breakpoints(s0, s1, _quadratic_roots_in_interval(A, B, C, s0, s1))
                    for k in range(len(sub) - 1):
                        r0, r1 = sub[k], sub[k + 1]
                        rm = 0.5 * (r0 + r1)
                        hid_act = (A * rm * rm + B * rm + C > 0.0).astype(np.float64)
                        g_hid = w2 * (p["v2_ea"] * hid_act)
                        dt_x = r1 - r0
                        ds_c = (2.0 * r1 - r1 * r1) - (2.0 * r0 - r0 * r0)
                        gc_acc += ds_c * (g_hid @ p["W1_ea_c"])
                        gz = g_hid @ p["W1_ea_z"]
                        gx_acc += dt_x * ((gz * cam_act) @ p["F_fix"])

        # ---- Head 3: joint ([z_ad(t), c(t)]) ----
        if w3 != 0.0 and (np.any(dx_flat != 0.0) or np.any(dc != 0.0)):
            d_ad = p["F_ad"] @ dx_flat
            ad_bps = _unique_breakpoints(0.0, 1.0, _linear_roots_in_interval(F_ad_x0, d_ad, 0.0, 1.0))
            W1c_dc = p["W1_jo_c"] @ dc
            W1c_c0 = p["W1_jo_c"] @ c0 + p["b1_jo"]
            for m in range(len(ad_bps) - 1):
                s0, s1 = ad_bps[m], ad_bps[m + 1]
                sm = 0.5 * (s0 + s1)
                cam_act = (F_ad_x0 + sm * d_ad > 0.0).astype(np.float64)
                za = F_ad_x0 * cam_act
                zb = d_ad * cam_act
                A = -W1c_dc
                B = 2.0 * W1c_dc + p["W1_jo_z"] @ zb
                C = W1c_c0 + p["W1_jo_z"] @ za
                sub = _unique_breakpoints(s0, s1, _quadratic_roots_in_interval(A, B, C, s0, s1))
                for k in range(len(sub) - 1):
                    r0, r1 = sub[k], sub[k + 1]
                    rm = 0.5 * (r0 + r1)
                    hid_act = (A * rm * rm + B * rm + C > 0.0).astype(np.float64)
                    g_hid = w3 * (p["v2_jo"] * hid_act)
                    dt_x = r1 - r0
                    ds_c = (2.0 * r1 - r1 * r1) - (2.0 * r0 - r0 * r0)
                    gc_acc += ds_c * (g_hid @ p["W1_jo_c"])
                    gz = g_hid @ p["W1_jo_z"]
                    gx_acc += dt_x * ((gz * cam_act) @ p["F_ad"])

        x_contrib = gx_acc * dx_flat
        c_contrib = gc_acc * dc
        for g in range(6):
            out[i, g] = float(x_contrib[reg_masks[g]].sum())
        out[i, 6] = float(c_contrib[0])
        out[i, 7] = float(c_contrib[1:15].sum())
        for s in range(6):
            out[i, 8 + s] = float(c_contrib[15 + 2 * s : 17 + 2 * s].sum())

    return out


# ---------------------------------------------------------------------------
# Part 3: Irreversible sequential review scoring
# ---------------------------------------------------------------------------

def check_reduce_feasibility(v: np.ndarray, n: int, k: int, max_weight: float) -> list[str]:
    errs: list[str] = []
    if not isinstance(v, np.ndarray) or v.shape != (n,) or v.dtype != np.float64:
        return [f"invalid shape/dtype: {type(v)} {getattr(v, 'shape', None)} {getattr(v, 'dtype', None)}"]
    if not np.isfinite(v).all():
        return ["non-finite weights"]
    if float(np.min(v)) < 0.0:
        errs.append(f"negative entry min={float(np.min(v)):.3e}")
    if float(np.max(v)) > max_weight + 1e-10:
        errs.append(f"cap exceeded max={float(np.max(v)):.6f} > {max_weight}+1e-10")
    if abs(float(np.sum(v)) - 1.0) > 1e-10:
        errs.append(f"sum err={abs(float(np.sum(v)) - 1.0):.3e}")
    supp = int(np.count_nonzero(v > 0.0))
    if supp > k:
        errs.append(f"support {supp} > {k}")
    return errs


def _reader_prob(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    mu = float(p @ x)
    sd = max(1e-5, math.sqrt(float(p @ ((x - mu) ** 2))))
    z = (x - mu) / sd
    z_clip = np.clip(-2.0 * z, -500.0, 500.0)
    return 0.10 + 0.80 / (1.0 + np.exp(z_clip))


def score_part3_lesion(
    q_star: np.ndarray,
    attr_star: np.ndarray,
    mass: np.ndarray,
    v: np.ndarray,
    k: int,
    max_weight: float,
) -> dict:
    """Compute exact 7-node sequential review routing and 5-channel max errors."""
    N = len(mass)
    feas_errs = check_reduce_feasibility(v, N, k, max_weight)
    if feas_errs:
        return {"feasible": False, "errors": feas_errs}

    p = np.asarray(mass, dtype=np.float64)
    p = p / np.sum(p)

    r = q_star[:, 1] + q_star[:, 2] + q_star[:, 4]
    d = np.sum(attr_star[:, 0:6], axis=1) - np.sum(attr_star[:, 6:14], axis=1)
    a = _reader_prob(r, p)
    b = _reader_prob(d, p)

    nodes = [
        np.ones(N, dtype=np.float64),
        a,
        1.0 - a,
        a * b,
        a * (1.0 - b),
        (1.0 - a) * b,
        (1.0 - a) * (1.0 - b),
    ]

    max_routing_err = 0.0
    channel_max = {
        "diagnosis": 0.0,
        "risk_exceedance": 0.0,
        "spatial_evidence": 0.0,
        "chart_evidence": 0.0,
        "cross_modal_covariance": 0.0,
    }

    order = np.argsort(r, kind="mergesort")
    r_sorted = r[order]
    S = attr_star[:, 0:6]
    C = attr_star[:, 6:14]

    for L in nodes:
        pL = float(p @ L)
        vL = float(v @ L)
        r_err = abs(pL - vL)
        if r_err > max_routing_err:
            max_routing_err = r_err
        if vL <= 0.0:
            return {
                "feasible": False,
                "errors": [f"zero displayed routing probability v@L={vL:.3e}"],
                "max_routing_err": max_routing_err,
            }

        m_node = (p * L) / pL
        u = (v * L) / vL

        # 1. Smooth risk exceedance matrix R (N, 5)
        cdf = np.cumsum(m_node[order])
        knots = np.empty(5, dtype=np.float64)
        for j in range(1, 6):
            idx = int(np.searchsorted(cdf, j / 6.0, side="left"))
            if idx >= N:
                idx = N - 1
            knots[j - 1] = r_sorted[idx]

        mu_r = float(m_node @ r)
        s_r = math.sqrt(max(0.0, float(m_node @ ((r - mu_r) ** 2))))
        h = max(1e-4, 0.08 * s_r)
        R = 1.0 / (1.0 + np.exp(np.clip((knots[None, :] - r[:, None]) / h, -500.0, 500.0)))

        # 2. Standardize Q, R, S, C, r
        def std_block(Z: np.ndarray) -> np.ndarray:
            mu = m_node @ Z
            var = m_node @ ((Z - mu[None, :]) ** 2)
            sig = np.maximum(1e-5, np.sqrt(np.maximum(0.0, var)))
            return (Z - mu[None, :]) / sig[None, :]

        Qs = std_block(q_star)
        Rs = std_block(R)
        Ss = std_block(S)
        Cs = std_block(C)
        rs = (r - mu_r) / max(1e-5, s_r)
        Es = np.concatenate((Ss, Cs), axis=1)

        # 3. Single-channel nonlinear central moment errors
        for name, Zs in (
            ("diagnosis", Qs),
            ("risk_exceedance", Rs),
            ("spatial_evidence", Ss),
            ("chart_evidence", Cs),
        ):
            m_u = u @ Zs
            var_u = u @ (Zs * Zs) - m_u * m_u
            var_ref = m_node @ (Zs * Zs)
            res = np.concatenate((m_u, var_u - var_ref))
            rms = math.sqrt(float(np.mean(res * res)))
            if rms > channel_max[name]:
                channel_max[name] = rms

        # 4. Cross-modal interaction covariance (62 entries)
        m_Ss = u @ Ss
        m_Cs = u @ Cs
        cov_sc_u = (Ss * u[:, None]).T @ Cs - np.outer(m_Ss, m_Cs)
        cov_sc_ref = (Ss * m_node[:, None]).T @ Cs
        err_48 = (cov_sc_u - cov_sc_ref).ravel()

        m_rs = float(u @ rs)
        m_Es = u @ Es
        cov_re_u = (rs * u) @ Es - m_rs * m_Es
        cov_re_ref = (rs * m_node) @ Es
        err_14 = cov_re_u - cov_re_ref

        err_62 = np.concatenate((err_48, err_14))
        rms_cov = math.sqrt(float(np.mean(err_62 * err_62)))
        if rms_cov > channel_max["cross_modal_covariance"]:
            channel_max["cross_modal_covariance"] = rms_cov

    return {
        "feasible": True,
        "errors": [],
        "max_routing_err": float(max_routing_err),
        "routing_ok": bool(max_routing_err <= 1e-6),
        "channels": channel_max,
    }


# ---------------------------------------------------------------------------
# Part 4: Causal clinic shifts scoring
# ---------------------------------------------------------------------------

def compute_retrospective_F(all_member_probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Compute retrospective full-imaging comparator F over 6 consecutive 4-day blocks.

    all_member_probs: (24, 5, 48, 6)
    labels: (24, 48)
    Returns F of shape (1152, 6).
    """
    num_days, _, m_day, _ = all_member_probs.shape
    F_days = np.empty((num_days, m_day, 6), dtype=np.float64)
    for b_start in range(0, num_days, 4):
        b_end = min(num_days, b_start + 4)
        # Reshape block to (5, block_patients, 6)
        blk_p = np.transpose(all_member_probs[b_start:b_end], (1, 0, 2, 3)).reshape(5, -1, 6)
        blk_y = labels[b_start:b_end].reshape(-1)
        w_blk = solve_part1_exact(blk_p, blk_y)
        mix = np.tensordot(w_blk, blk_p, axes=(0, 0)).reshape(b_end - b_start, m_day, 6)
        F_days[b_start:b_end] = mix
    return F_days.reshape(-1, 6)


def _nll(X: np.ndarray, y: np.ndarray) -> float:
    p_true = X[np.arange(len(y)), y]
    return float(np.mean(-np.log(np.maximum(1e-12, p_true))))


def _brier(X: np.ndarray, y: np.ndarray) -> float:
    oh = np.zeros_like(X)
    oh[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((X - oh) ** 2, axis=1)))


def _omission(pred_sets: np.ndarray, y: np.ndarray) -> float:
    # pred_sets: (N, 6) bool, y: (N,) int64
    h = np.isin(y, MALIGNANT_IDX).astype(np.float64)
    s = 1.0 + h
    miss_true = (~pred_sets[np.arange(len(y)), y]).astype(np.float64)
    no_mal = (~np.any(pred_sets[:, MALIGNANT_IDX], axis=1)).astype(np.float64)
    num = np.sum(s * miss_true + 4.0 * h * no_mal)
    return float(num / np.sum(s))


def check_shift_basic_validity(
    acq: np.ndarray,
    w_seq: np.ndarray,
    p_seq: np.ndarray,
    s_seq: np.ndarray,
    num_days: int,
    m_day: int,
    budget: int,
    daily_cap: int,
) -> list[str]:
    errs: list[str] = []
    if acq.shape != (num_days, m_day) or acq.dtype != bool:
        errs.append(f"bad acq shape/dtype {acq.shape}/{acq.dtype}")
    if w_seq.shape != (num_days, 5) or w_seq.dtype != np.float64:
        errs.append(f"bad w_seq shape/dtype {w_seq.shape}/{w_seq.dtype}")
    if p_seq.shape != (num_days, m_day, 6) or p_seq.dtype != np.float64:
        errs.append(f"bad p_seq shape/dtype {p_seq.shape}/{p_seq.dtype}")
    if s_seq.shape != (num_days, m_day, 6) or s_seq.dtype != bool:
        errs.append(f"bad s_seq shape/dtype {s_seq.shape}/{s_seq.dtype}")
    if errs:
        return errs

    n_day = np.sum(acq, axis=1)
    if int(np.sum(n_day)) > budget:
        errs.append(f"total acq {int(np.sum(n_day))} > budget {budget}")
    if int(np.max(n_day)) > daily_cap:
        errs.append(f"daily acq {int(np.max(n_day))} > daily_cap {daily_cap}")

    if not np.isfinite(w_seq).all() or float(np.min(w_seq)) < 0.0:
        errs.append("invalid weights (non-finite or negative)")
    w_sum_err = float(np.max(np.abs(np.sum(w_seq, axis=1) - 1.0)))
    if w_sum_err > 1e-10:
        errs.append(f"weight sum error {w_sum_err:.3e} > 1e-10")

    if not np.isfinite(p_seq).all() or float(np.min(p_seq)) < 0.0:
        errs.append("invalid probs (non-finite or negative)")
    p_sum_err = float(np.max(np.abs(np.sum(p_seq, axis=2) - 1.0)))
    if p_sum_err > 1e-9:
        errs.append(f"prob row sum error {p_sum_err:.3e} > 1e-9")

    if int(np.min(np.sum(s_seq, axis=2))) < 1:
        errs.append("empty prediction set")

    return errs


def score_part4_shift(
    chart_probs: np.ndarray,
    all_member_probs: np.ndarray,
    labels: np.ndarray,
    acq: np.ndarray,
    w_seq: np.ndarray,
    p_seq: np.ndarray,
    s_seq: np.ndarray,
    F_flat: np.ndarray | None = None,
) -> dict:
    """Validate hard constraints and compute all 5 Part 4 metrics on a 24-day scored shift.

    chart_probs: (24, 48, 6)
    all_member_probs: (24, 5, 48, 6)
    labels: (24, 48)
    """
    num_days, m_day, _ = chart_probs.shape
    hard_errs = check_shift_basic_validity(acq, w_seq, p_seq, s_seq, num_days, m_day, 432, 42)
    if hard_errs:
        return {"hard_ok": False, "hard_errors": hard_errs}

    n_day = np.sum(acq, axis=1).astype(np.int64)
    total_acq = int(np.sum(n_day))
    if int(np.min(n_day)) < 8:
        hard_errs.append(f"min daily imaged {int(np.min(n_day))} < 8")
    if total_acq < 400 or total_acq > 432:
        hard_errs.append(f"total imaged {total_acq} outside [400, 432]")

    # Hard escalation rule (>= 0.08 malignant mass in chart_probs or final p_seq)
    mal_chart = np.sum(chart_probs[:, :, MALIGNANT_IDX], axis=2)
    mal_final = np.sum(p_seq[:, :, MALIGNANT_IDX], axis=2)
    must_escalate = (mal_chart >= 0.08) | (mal_final >= 0.08)
    has_mal = np.any(s_seq[:, :, MALIGNANT_IDX], axis=2)
    esc_viol = int(np.sum(must_escalate & (~has_mal)))
    if esc_viol > 0:
        hard_errs.append(f"escalation violations={esc_viol}")

    # Shared service calendar load[t] <= 42 for t = 0..28
    c_day = np.zeros(num_days, dtype=np.int64)
    m_day_cnt = np.zeros(num_days, dtype=np.int64)
    for d in range(num_days):
        idx = np.flatnonzero(acq[d])
        if len(idx) > 0:
            p_mal_ch = np.sum(all_member_probs[d, 0, idx][:, MALIGNANT_IDX], axis=1)
            p_mal_ph = np.sum(all_member_probs[d, 1, idx][:, MALIGNANT_IDX], axis=1)
            c_day[d] = int(np.sum(np.abs(p_mal_ch - p_mal_ph) >= 0.35))
        has_m = np.any(s_seq[d][:, MALIGNANT_IDX], axis=1)
        has_b = np.any(s_seq[d][:, BENIGN_IDX], axis=1)
        m_day_cnt[d] = int(np.sum(has_m & has_b))

    loads = np.zeros(29, dtype=np.int64)
    for t in range(29):
        nt = int(n_day[t]) if 0 <= t < num_days else 0
        n1 = int(n_day[t - 1]) if 0 <= t - 1 < num_days else 0
        c3 = int(c_day[t - 3]) if 0 <= t - 3 < num_days else 0
        m5 = int(m_day_cnt[t - 5]) if 0 <= t - 5 < num_days else 0
        loads[t] = nt + ((n1 + 2) // 3) + ((c3 + 1) // 2) + ((m5 + 2) // 3)

    max_load = int(np.max(loads))
    if max_load > 42:
        hard_errs.append(f"calendar load exceeded max_load={max_load} > 42")

    # Compute U (submitted daily weighted arithmetic mixture for acquired, C otherwise)
    U_days = chart_probs.copy()
    for d in range(num_days):
        idx = np.flatnonzero(acq[d])
        if len(idx) > 0:
            wd = w_seq[d] / np.sum(w_seq[d])
            U_days[d, idx] = np.tensordot(wd, all_member_probs[d][:, idx, :], axes=(0, 0))

    C_flat = chart_probs.reshape(-1, 6)
    U_flat = U_days.reshape(-1, 6)
    P_flat = p_seq.reshape(-1, 6)
    y_flat = labels.reshape(-1)
    if F_flat is None:
        F_flat = compute_retrospective_F(all_member_probs, labels)

    nll_C = _nll(C_flat, y_flat)
    nll_F = _nll(F_flat, y_flat)
    nll_P = _nll(P_flat, y_flat)
    res_nll = (nll_P - nll_F) / max(0.05, nll_C - nll_F)

    brier_C = _brier(C_flat, y_flat)
    brier_F = _brier(F_flat, y_flat)
    brier_U = _brier(U_flat, y_flat)
    res_brier = (brier_U - brier_F) / max(0.05, brier_C - brier_F)

    mean_card = float(np.mean(np.sum(s_seq, axis=2)))
    omit_0_23 = _omission(s_seq.reshape(-1, 6), y_flat)
    omit_10_23 = _omission(s_seq[10:].reshape(-1, 6), labels[10:].reshape(-1))

    return {
        "hard_ok": len(hard_errs) == 0,
        "hard_errors": hard_errs,
        "total_acq": total_acq,
        "min_daily_acq": int(np.min(n_day)),
        "max_calendar_load": max_load,
        "esc_violations": esc_viol,
        "nll_C": nll_C,
        "nll_F": nll_F,
        "brier_C": brier_C,
        "brier_F": brier_F,
        "metrics": {
            "residual_nll": float(res_nll),
            "residual_brier": float(res_brier),
            "mean_cardinality": float(mean_card),
            "omission_0_23": float(omit_0_23),
            "omission_10_23": float(omit_10_23),
        },
    }
