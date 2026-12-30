"""Independent exact mathematical reference evaluators for BME-Bench task bme-146."""

from __future__ import annotations

import numpy as np
from scipy.special import expit
import torch

MALIGNANT_IDX = (1, 2, 4)
BENIGN_IDX = (0, 3, 5)
CONTRAST_VEC = np.array([-1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, -1.0 / 3.0, 1.0 / 3.0, -1.0 / 3.0], dtype=np.float64)


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto the probability simplex."""
    v = np.asarray(v, dtype=np.float64)
    n = v.size
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho = int(np.nonzero(cond)[0][-1])
    theta = cssv[rho] / float(rho + 1)
    w = np.maximum(v - theta, 0.0)
    s = float(w.sum())
    if s > 0.0:
        w /= s
    return w


def simplex_objective_and_grad(w: np.ndarray, P: np.ndarray, reg: float = 0.06) -> tuple[float, np.ndarray, float]:
    """Compute L(w), gradient g(w), and KKT Frank-Wolfe gap on the 5-simplex."""
    w = np.asarray(w, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    mix = np.maximum(w @ P, 1e-300)
    loss = float(-np.mean(np.log(mix)) + reg * np.dot(w, w))
    grad = 2.0 * reg * w - np.mean(P / mix[None, :], axis=1)
    gap = float(np.dot(grad, w) - np.min(grad))
    return loss, grad, gap


def solve_simplex_weights(P: np.ndarray, reg: float = 0.06, tol: float = 1e-13, max_iter: int = 200) -> np.ndarray:
    """Solve min_{w in Delta_K} -mean_j log(w @ P[:, j]) + reg * ||w||_2^2 to machine precision."""
    P = np.asarray(P, dtype=np.float64)
    k = P.shape[0]
    w = np.full(k, 1.0 / k, dtype=np.float64)

    for _ in range(max_iter):
        loss, grad, gap = simplex_objective_and_grad(w, P, reg)
        if gap <= tol:
            break

        mix = np.maximum(w @ P, 1e-300)
        R = P / mix[None, :]
        H = (R @ R.T) / float(P.shape[1]) + (2.0 * reg) * np.eye(k, dtype=np.float64)

        # Active set: coordinates that are positive or want to increase
        active = (w > 1e-14) | (grad < float(np.dot(grad, w)) - 1e-14)
        idx = np.flatnonzero(active)
        if len(idx) <= 1:
            # Projected gradient fallback
            step = 1.0
            d = project_simplex(w - step * grad) - w
        else:
            # Solve equality-constrained Newton system on active set:
            # [H_AA, 1; 1^T, 0] [d_A; lam] = [-g_A; 0]
            m = len(idx)
            Kmat = np.zeros((m + 1, m + 1), dtype=np.float64)
            Kmat[:m, :m] = H[np.ix_(idx, idx)] + 1e-12 * np.eye(m)
            Kmat[:m, m] = 1.0
            Kmat[m, :m] = 1.0
            rhs = np.zeros(m + 1, dtype=np.float64)
            rhs[:m] = -grad[idx]
            try:
                sol = np.linalg.solve(Kmat, rhs)
                d = np.zeros(k, dtype=np.float64)
                d[idx] = sol[:m]
            except np.linalg.LinAlgError:
                d = project_simplex(w - grad) - w

            if float(np.dot(grad, d)) >= -1e-15:
                d = project_simplex(w - grad) - w

        # Backtracking line search along projected ray
        step = 1.0
        accepted = False
        for _ls in range(40):
            cand = project_simplex(w + step * d)
            cand_loss, _, _ = simplex_objective_and_grad(cand, P, reg)
            if cand_loss <= loss + 1e-15:
                w = cand
                accepted = True
                break
            step *= 0.5
        if not accepted:
            # Mirror descent step fallback
            step_md = 0.2
            w_md = w * np.exp(-step_md * (grad - np.min(grad)))
            w = w_md / np.sum(w_md)

    w = project_simplex(w)
    return w


def contrast_F(panel, weights: np.ndarray, image: torch.Tensor, chart: torch.Tensor) -> np.ndarray:
    """Compute scalar malignant-vs-benign logit contrast F(u) directly via panel.forward."""
    w = np.asarray(weights, dtype=np.float64)
    with torch.no_grad():
        logits4 = panel.forward(image, chart).cpu().numpy()  # (4, N, 6)
    logit4_late = 0.5 * (logits4[0] + logits4[1])
    logits5 = np.concatenate([logits4, logit4_late[None, :, :]], axis=0)  # (5, N, 6)
    contrasts = np.tensordot(logits5, CONTRAST_VEC, axes=([2], [0]))  # (5, N)
    return w @ contrasts  # (N,)


def _relu_active_length(a: np.ndarray, b: np.ndarray, dt: float) -> np.ndarray:
    """Exact Lebesgue measure in [0, dt] where linear function a + (b-a)*s > 0 for s in [0, 1].
    Handles ReLU'(0)=0 including identically zero segments (a==0 and b==0 -> 0).
    """
    out = np.zeros_like(a, dtype=np.float64)
    both_pos = (a > 0.0) & (b > 0.0)
    out[both_pos] = dt
    pos_to_nonpos = (a > 0.0) & (b <= 0.0)
    if np.any(pos_to_nonpos):
        aa = a[pos_to_nonpos]
        bb = b[pos_to_nonpos]
        out[pos_to_nonpos] = dt * (aa / (aa - bb))
    nonpos_to_pos = (a <= 0.0) & (b > 0.0)
    if np.any(nonpos_to_pos):
        aa = a[nonpos_to_pos]
        bb = b[nonpos_to_pos]
        out[nonpos_to_pos] = dt * (bb / (bb - aa))
    return out


def _camera_breakpoints(u0: np.ndarray, u1: np.ndarray) -> np.ndarray:
    """Return sorted unique breakpoints in [0, 1] where any linear component crosses 0 strictly."""
    cross = (u0 * u1) < 0.0
    if not np.any(cross):
        return np.array([0.0, 1.0], dtype=np.float64)
    du = u1[cross] - u0[cross]
    ts = -u0[cross] / du
    ts = ts[(ts > 0.0) & (ts < 1.0)]
    pts = np.concatenate([[0.0], np.sort(ts), [1.0]])
    # Deduplicate exact duplicates while keeping 0 and 1
    keep = [pts[0]]
    for t in pts[1:]:
        if t - keep[-1] > 1e-15:
            keep.append(t)
    if keep[-1] < 1.0:
        keep[-1] = 1.0
    return np.asarray(keep, dtype=np.float64)


def _group_chart_delta(grad_c: np.ndarray, dc: np.ndarray) -> np.ndarray:
    """Group elementwise (grad_c * dc) into the 8 chart groups (cols 6..13)."""
    prod = grad_c * dc
    out = np.empty(8, dtype=np.float64)
    out[0] = prod[0]  # age
    out[1] = np.sum(prod[1:15])  # anatomical site block
    for s in range(6):
        out[2 + s] = prod[15 + 2 * s] + prod[16 + 2 * s]
    return out


def explain_exact(
    panel,
    weights: np.ndarray,
    image: torch.Tensor,
    chart: torch.Tensor,
    regions: np.ndarray,
    image_base: torch.Tensor,
    chart_base: torch.Tensor,
) -> np.ndarray:
    """Exact analytical piecewise-linear path integral for Panel malignant-vs-benign contrast F(u)."""
    w = np.asarray(weights, dtype=np.float64)
    ew0 = float(w[0] + 0.5 * w[4])
    ew1 = float(w[1] + 0.5 * w[4])
    ew2 = float(w[2])
    ew3 = float(w[3])

    x_np = image.detach().cpu().numpy().astype(np.float64)  # (N, 3, H, W)
    c_np = chart.detach().cpu().numpy().astype(np.float64)  # (N, 27)
    xb_np = image_base.detach().cpu().numpy().astype(np.float64)  # (3, H, W)
    cb_np = chart_base.detach().cpu().numpy().astype(np.float64)  # (27,)
    reg_np = np.asarray(regions, dtype=np.int64)  # (H, W)

    n = x_np.shape[0]
    x_flat = x_np.reshape(n, -1)
    xb_flat = xb_np.reshape(-1)
    dx_flat = x_flat - xb_flat[None, :]
    dc_all = c_np - cb_np[None, :]

    # Spatial region mask in flattened (3, H, W) order
    reg_flat = np.broadcast_to(reg_np[None, :, :], xb_np.shape).reshape(-1)
    reg_masks = [reg_flat == g for g in range(6)]

    # Extract Panel parameters in float64
    Ff = panel.fixed.filters.detach().cpu().numpy().astype(np.float64)  # (16, D_img)
    bf = panel.fixed.offsets.detach().cpu().numpy().astype(np.float64)  # (16,)

    Fa = panel.joint.imaging_model.filters.detach().cpu().numpy().astype(np.float64)  # (16, D_img)
    ba = panel.joint.imaging_model.offsets.detach().cpu().numpy().astype(np.float64)  # (16,)

    W1_ch = panel.chart.model[0].weight.detach().cpu().numpy().astype(np.float64)
    b1_ch = panel.chart.model[0].bias.detach().cpu().numpy().astype(np.float64)
    v_ch = CONTRAST_VEC @ panel.chart.model[3].weight.detach().cpu().numpy().astype(np.float64)

    W1_ph = panel.photo.model[0].weight.detach().cpu().numpy().astype(np.float64)
    b1_ph = panel.photo.model[0].bias.detach().cpu().numpy().astype(np.float64)
    v_ph = CONTRAST_VEC @ panel.photo.model[3].weight.detach().cpu().numpy().astype(np.float64)

    W1_ea = panel.early.model[0].weight.detach().cpu().numpy().astype(np.float64)
    b1_ea = panel.early.model[0].bias.detach().cpu().numpy().astype(np.float64)
    v_ea = CONTRAST_VEC @ panel.early.model[3].weight.detach().cpu().numpy().astype(np.float64)
    W1_ea_c = W1_ea[:, :27]
    W1_ea_z = W1_ea[:, 27:]

    W1_jo = panel.joint.classifier[0].weight.detach().cpu().numpy().astype(np.float64)
    b1_jo = panel.joint.classifier[0].bias.detach().cpu().numpy().astype(np.float64)
    v_jo = CONTRAST_VEC @ panel.joint.classifier[3].weight.detach().cpu().numpy().astype(np.float64)
    W1_jo_z = W1_jo[:, :16]
    W1_jo_c = W1_jo[:, 16:]

    # Precompute baseline camera pre-activations and chart pre-activations
    uf0 = xb_flat @ Ff.T + bf
    ua0 = xb_flat @ Fa.T + ba
    ch_a0 = cb_np @ W1_ch.T + b1_ch

    # Precompute per-region projection of dx onto filters for all N samples:
    # dx_Ff[g] has shape (N, 16) = sum_{p in region g} dx[n, p] * Ff[:, p]
    dx_Ff = np.empty((n, 6, 16), dtype=np.float64)
    dx_Fa = np.empty((n, 6, 16), dtype=np.float64)
    for g in range(6):
        m = reg_masks[g]
        if np.any(m):
            dx_Ff[:, g, :] = dx_flat[:, m] @ Ff[:, m].T
            dx_Fa[:, g, :] = dx_flat[:, m] @ Fa[:, m].T
        else:
            dx_Ff[:, g, :] = 0.0
            dx_Fa[:, g, :] = 0.0

    duf_all = dx_flat @ Ff.T
    dua_all = dx_flat @ Fa.T
    dch_all = dc_all @ W1_ch.T
    dea_c0 = cb_np @ W1_ea_c.T + b1_ea
    dea_dc_all = dc_all @ W1_ea_c.T
    djo_c0 = cb_np @ W1_jo_c.T + b1_jo
    djo_dc_all = dc_all @ W1_jo_c.T

    attr = np.zeros((n, 14), dtype=np.float64)

    for i in range(n):
        dc = dc_all[i]

        # Head 0: chart (includes 0.5 * w[4])
        if ew0 != 0.0:
            a0 = ch_a0
            a1 = ch_a0 + dch_all[i]
            frac = _relu_active_length(a0, a1, 1.0)
            grad_c0 = (ew0 * (v_ch * frac)) @ W1_ch
            attr[i, 6:14] += _group_chart_delta(grad_c0, dc)

        # Heads 1 & 2 share fixed camera breakpoints
        if ew1 != 0.0 or ew2 != 0.0:
            duf = duf_all[i]
            uf1 = uf0 + duf
            pts_f = _camera_breakpoints(uf0, uf1)
            g_uf_total = np.zeros(16, dtype=np.float64)
            g_c2_total = np.zeros(27, dtype=np.float64)
            dea_dc = dea_dc_all[i]

            for m_idx in range(len(pts_f) - 1):
                ta = pts_f[m_idx]
                tb = pts_f[m_idx + 1]
                dt = tb - ta
                if dt <= 0.0:
                    continue
                tmid = 0.5 * (ta + tb)
                mask1 = (uf0 + tmid * duf) > 0.0
                za = np.where(mask1, uf0 + ta * duf, 0.0)
                zb = np.where(mask1, uf0 + tb * duf, 0.0)

                if ew1 != 0.0:
                    ha = za @ W1_ph.T + b1_ph
                    hb = zb @ W1_ph.T + b1_ph
                    al = _relu_active_length(ha, hb, dt)
                    gz = (ew1 * (v_ph * al)) @ W1_ph
                    g_uf_total += gz * mask1

                if ew2 != 0.0:
                    ha = (dea_c0 + ta * dea_dc) + za @ W1_ea_z.T
                    hb = (dea_c0 + tb * dea_dc) + zb @ W1_ea_z.T
                    al = _relu_active_length(ha, hb, dt)
                    w_hid = ew2 * (v_ea * al)
                    g_uf_total += (w_hid @ W1_ea_z) * mask1
                    g_c2_total += w_hid @ W1_ea_c

            attr[i, 0:6] += dx_Ff[i] @ g_uf_total
            if ew2 != 0.0:
                attr[i, 6:14] += _group_chart_delta(g_c2_total, dc)

        # Head 3: joint (adapted camera breakpoints)
        if ew3 != 0.0:
            dua = dua_all[i]
            ua1 = ua0 + dua
            pts_a = _camera_breakpoints(ua0, ua1)
            g_ua_total = np.zeros(16, dtype=np.float64)
            g_c3_total = np.zeros(27, dtype=np.float64)
            djo_dc = djo_dc_all[i]

            for m_idx in range(len(pts_a) - 1):
                ta = pts_a[m_idx]
                tb = pts_a[m_idx + 1]
                dt = tb - ta
                if dt <= 0.0:
                    continue
                tmid = 0.5 * (ta + tb)
                mask1 = (ua0 + tmid * dua) > 0.0
                za = np.where(mask1, ua0 + ta * dua, 0.0)
                zb = np.where(mask1, ua0 + tb * dua, 0.0)

                ha = (djo_c0 + ta * djo_dc) + za @ W1_jo_z.T
                hb = (djo_c0 + tb * djo_dc) + zb @ W1_jo_z.T
                al = _relu_active_length(ha, hb, dt)
                w_hid = ew3 * (v_jo * al)
                g_ua_total += (w_hid @ W1_jo_z) * mask1
                g_c3_total += w_hid @ W1_jo_c

            attr[i, 0:6] += dx_Fa[i] @ g_ua_total
            attr[i, 6:14] += _group_chart_delta(g_c3_total, dc)

    return attr


def evaluate_review_moments(
    q: np.ndarray,
    attr: np.ndarray,
    mass: np.ndarray,
    v: np.ndarray,
    k: int,
    max_weight: float,
) -> dict:
    """Validate reduced mass vector v and evaluate all 5 nonlinear central-moment channel errors."""
    q = np.asarray(q, dtype=np.float64)
    attr = np.asarray(attr, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    mass = mass / np.sum(mass)
    v = np.asarray(v, dtype=np.float64)
    n = len(mass)

    valid = True
    reasons = []
    if v.shape != (n,) or not np.isfinite(v).all():
        valid = False
        reasons.append("non-finite or wrong shape")
    else:
        if float(np.min(v)) < 0.0:
            valid = False
            reasons.append(f"min(v)={float(np.min(v)):.3e} < 0")
        if float(np.max(v)) > float(max_weight) + 1e-10:
            valid = False
            reasons.append(f"max(v)={float(np.max(v)):.6f} > {max_weight}+1e-10")
        if abs(float(np.sum(v)) - 1.0) > 1e-10:
            valid = False
            reasons.append(f"|sum(v)-1|={abs(float(np.sum(v))-1.0):.3e} > 1e-10")
        nz = int(np.count_nonzero(v > 0.0))
        if nz > int(k):
            valid = False
            reasons.append(f"count(v>0)={nz} > k={k}")

    if not valid:
        return {
            "valid": False,
            "reasons": reasons,
            "diagnosis": float("inf"),
            "risk": float("inf"),
            "spatial": float("inf"),
            "chart": float("inf"),
            "cross_modal": float("inf"),
        }

    # 1. Malignancy risk and smooth exceedance matrix R (N, 5)
    r = q[:, 1] + q[:, 2] + q[:, 4]
    order = np.argsort(r, kind="stable")
    cdf = np.cumsum(mass[order])
    b = np.empty(5, dtype=np.float64)
    for j in range(1, 6):
        pos = int(np.searchsorted(cdf, j / 6.0, side="left"))
        if pos >= n:
            pos = n - 1
        b[j - 1] = r[order[pos]]

    mu_r = float(mass @ r)
    s_r = float(np.sqrt(max(0.0, float(mass @ ((r - mu_r) ** 2)))))
    h = max(0.0001, 0.08 * s_r)
    R = expit((r[:, None] - b[None, :]) / h)  # 1 / (1 + exp((b - r)/h))

    # 2. Standardization
    def standardize(Z: np.ndarray) -> np.ndarray:
        mu = mass @ Z
        var = np.maximum(0.0, mass @ ((Z - mu[None, :]) ** 2))
        sigma = np.maximum(1e-5, np.sqrt(var))
        return (Z - mu[None, :]) / sigma[None, :]

    Qs = standardize(q)
    Rs = standardize(R)
    Ss = standardize(attr[:, 0:6])
    Cs = standardize(attr[:, 6:14])
    rs = (r - mu_r) / max(1e-5, s_r)
    Es = np.concatenate([Ss, Cs], axis=1)

    # 3. Nonlinear central moments
    def single_channel_rms(Zs: np.ndarray) -> float:
        m_v = v @ Zs
        var_v = v @ (Zs ** 2) - m_v ** 2
        var_p = mass @ (Zs ** 2)
        res = np.concatenate([m_v, var_v - var_p])
        return float(np.sqrt(np.mean(res ** 2)))

    err_diag = single_channel_rms(Qs)
    err_risk = single_channel_rms(Rs)
    err_spat = single_channel_rms(Ss)
    err_chrt = single_channel_rms(Cs)

    cov_sc_v = (Ss * v[:, None]).T @ Cs - np.outer(v @ Ss, v @ Cs)
    cov_sc_p = (Ss * mass[:, None]).T @ Cs
    cov_re_v = (rs * v) @ Es - float(v @ rs) * (v @ Es)
    cov_re_p = (rs * mass) @ Es
    res_cov = np.concatenate([(cov_sc_v - cov_sc_p).ravel(), cov_re_v - cov_re_p])
    err_cov = float(np.sqrt(np.mean(res_cov ** 2)))

    return {
        "valid": True,
        "reasons": [],
        "diagnosis": err_diag,
        "risk": err_risk,
        "spatial": err_spat,
        "chart": err_chrt,
        "cross_modal": err_cov,
    }


def raps_scores_matrix(probs: np.ndarray, lam: float = 0.02) -> np.ndarray:
    """Compute RAPS nonconformity score s(p, c) = cum_prob_up_to_rank(c) + lam * rank(c) for (..., 6)."""
    orig_shape = probs.shape
    p = probs.reshape(-1, orig_shape[-1])
    n, k = p.shape
    order = np.argsort(-p, axis=1, kind="stable")
    p_sorted = np.take_along_axis(p, order, axis=1)
    cum_sorted = np.cumsum(p_sorted, axis=1) + lam * np.arange(k, dtype=np.float64)[None, :]
    scores = np.empty_like(p, dtype=np.float64)
    rows = np.arange(n)[:, None]
    scores[rows, order] = cum_sorted
    return scores.reshape(orig_shape)


def compute_shift_anchors(
    P_all: np.ndarray,
    p_chart_all: np.ndarray,
    y_all: np.ndarray,
    alpha: float = 0.10,
) -> dict:
    """Compute shift scoring anchors L_chart, L_full_block, w_star_blocks, and Size_chart."""
    E, _, M, _ = P_all.shape
    y_flat = y_all.reshape(-1)
    p_ch_flat = p_chart_all.reshape(-1, 6)
    p_ch_true = np.clip(p_ch_flat[np.arange(len(y_flat)), y_flat], 1e-12, 1.0)
    L_chart = float(-np.mean(np.log(p_ch_true)))

    # 6 non-overlapping 4-day blocks (generalized for arbitrary E divisible by 4)
    block_len = 4
    n_blocks = (E + block_len - 1) // block_len
    w_blocks = np.empty((n_blocks, 5), dtype=np.float64)
    nll_blk_list = []

    for b in range(n_blocks):
        d0 = b * block_len
        d1 = min(E, d0 + block_len)
        P_sub = P_all[d0:d1]  # (days, 5, M, 6)
        y_sub = y_all[d0:d1]  # (days, M)
        # Build (5, days*M)
        days_b = d1 - d0
        P_true = np.empty((5, days_b * M), dtype=np.float64)
        idx = 0
        for d in range(days_b):
            for i in range(M):
                P_true[:, idx] = P_sub[d, :, i, y_sub[d, i]]
                idx += 1
        P_true = np.clip(P_true, 1e-12, 1.0)
        w_star = solve_simplex_weights(P_true, reg=0.06)
        w_blocks[b] = w_star
        mix_true = np.clip(w_star @ P_true, 1e-12, 1.0)
        nll_blk_list.append(-np.log(mix_true))

    L_full_block = float(np.mean(np.concatenate(nll_blk_list)))

    # Size_chart via RAPS nonconformity score
    scores_all = raps_scores_matrix(p_ch_flat, lam=0.02)
    scores_true = scores_all[np.arange(len(y_flat)), y_flat]
    q_ch = float(np.quantile(scores_true, 1.0 - float(alpha)))
    sizes = np.maximum(1, np.sum(scores_all <= q_ch + 1e-12, axis=1))
    Size_chart = float(np.mean(sizes))

    return {
        "L_chart": L_chart,
        "L_full_block": L_full_block,
        "w_star_blocks": w_blocks,
        "block_len": block_len,
        "Size_chart": Size_chart,
        "q_ch": q_ch,
    }


def evaluate_shift_metrics(
    acq: np.ndarray,
    weights: np.ndarray,
    prob: np.ndarray,
    pred_set: np.ndarray,
    P_all: np.ndarray,
    y_all: np.ndarray,
    anchors: dict,
    budget: int,
    daily_cap: int,
) -> dict:
    """Validate shift outputs and compute all five CONTRACT.md Part 4 shift metrics."""
    E, M = y_all.shape
    valid = True
    reasons = []

    if acq.shape != (E, M) or acq.dtype != np.bool_:
        valid = False
        reasons.append(f"invalid acq shape/dtype {acq.shape}/{acq.dtype}")
    if weights.shape != (E, 5) or not np.isfinite(weights).all():
        valid = False
        reasons.append("invalid weights shape/finiteness")
    if prob.shape != (E, M, 6) or not np.isfinite(prob).all():
        valid = False
        reasons.append("invalid prob shape/finiteness")
    if pred_set.shape != (E, M, 6) or pred_set.dtype != np.bool_:
        valid = False
        reasons.append(f"invalid pred_set shape/dtype {pred_set.shape}/{pred_set.dtype}")

    if valid:
        if int(acq.sum()) > int(budget):
            valid = False
            reasons.append(f"total acq {int(acq.sum())} > budget {budget}")
        if int(np.max(acq.sum(axis=1))) > int(daily_cap):
            valid = False
            reasons.append(f"daily acq {int(np.max(acq.sum(axis=1)))} > daily_cap {daily_cap}")
        if float(np.min(weights)) < 0.0 or float(np.max(np.abs(weights.sum(axis=1) - 1.0))) > 1e-10:
            valid = False
            reasons.append("weights violate 5-simplex constraint")
        if float(np.min(prob)) < 0.0 or float(np.max(np.abs(prob.sum(axis=2) - 1.0))) > 1e-9:
            valid = False
            reasons.append("prob rows violate probability simplex constraint")
        if int(np.min(pred_set.sum(axis=2))) < 1:
            valid = False
            reasons.append("empty prediction set detected")

    if not valid:
        return {
            "valid": False,
            "reasons": reasons,
            "gain_retention": float("-inf"),
            "weight_regret": float("inf"),
            "coverage_global": 0.0,
            "coverage_post": 0.0,
            "set_efficiency": float("inf"),
            "mal_miss_rate": 1.0,
            "mal_miss_num": int(np.isin(y_all, MALIGNANT_IDX).sum()),
            "mal_miss_den": int(np.isin(y_all, MALIGNANT_IDX).sum()),
            "L_cand": float("inf"),
            "n_acq": int(acq.sum()) if acq.shape == (E, M) else 0,
        }

    # 1. Selective multimodal gain retention
    rows_e = np.arange(E)[:, None]
    rows_m = np.arange(M)[None, :]
    p_true = np.clip(prob[rows_e, rows_m, y_all], 1e-12, 1.0)
    L_cand = float(-np.mean(np.log(p_true)))
    denom = max(0.05, anchors["L_chart"] - anchors["L_full_block"])
    gain_retention = float((anchors["L_chart"] - L_cand) / denom)

    # 2. Online acquired-step ensemble weight regret (Brier excess)
    brier_excess = []
    w_blocks = anchors["w_star_blocks"]
    block_len = anchors["block_len"]
    for e in range(E):
        idx = np.flatnonzero(acq[e])
        if len(idx) == 0:
            continue
        w_e = weights[e]
        w_s = w_blocks[e // block_len]
        P_e = P_all[e, :, idx, :]  # (len(idx), 5, 6) wait: numpy advanced indexing moves idx to axis 0!
        # Let's avoid axis ambiguity: slice explicitly
        P_sub = P_all[e][:, idx, :]  # (5, n_a, 6)
        p_w = np.tensordot(w_e, P_sub, axes=(0, 0))  # (n_a, 6)
        p_s = np.tensordot(w_s, P_sub, axes=(0, 0))  # (n_a, 6)
        y_oh = np.zeros((len(idx), 6), dtype=np.float64)
        y_oh[np.arange(len(idx)), y_all[e, idx]] = 1.0
        b_w = np.sum((p_w - y_oh) ** 2, axis=1)
        b_s = np.sum((p_s - y_oh) ** 2, axis=1)
        brier_excess.append(b_w - b_s)

    if brier_excess:
        weight_regret = float(np.mean(np.concatenate(brier_excess)))
    else:
        weight_regret = float("inf")

    # 3. Conformal coverage (global & post-shift e >= 10)
    covered = pred_set[rows_e, rows_m, y_all]
    coverage_global = float(np.mean(covered))
    coverage_post = float(np.mean(covered[10:])) if E > 10 else coverage_global

    # 4. Conformal set efficiency ratio
    mean_size = float(np.mean(pred_set.sum(axis=2)))
    set_efficiency = float(mean_size / anchors["Size_chart"])

    # 5. Malignant safety miss rate
    is_mal = np.isin(y_all, MALIGNANT_IDX)
    has_mal_pred = pred_set[:, :, 1] | pred_set[:, :, 2] | pred_set[:, :, 4]
    mal_miss_num = int(np.sum(is_mal & (~has_mal_pred)))
    mal_miss_den = int(np.sum(is_mal))
    mal_miss_rate = float(mal_miss_num / mal_miss_den) if mal_miss_den > 0 else 0.0

    return {
        "valid": True,
        "reasons": [],
        "gain_retention": gain_retention,
        "weight_regret": weight_regret,
        "coverage_global": coverage_global,
        "coverage_post": coverage_post,
        "set_efficiency": set_efficiency,
        "mal_miss_rate": mal_miss_rate,
        "mal_miss_num": mal_miss_num,
        "mal_miss_den": mal_miss_den,
        "L_cand": L_cand,
        "L_chart": anchors["L_chart"],
        "L_full_block": anchors["L_full_block"],
        "Size_chart": anchors["Size_chart"],
        "mean_size": mean_size,
        "n_acq": int(acq.sum()),
    }
