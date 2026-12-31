"""Control 0: Blind principled joint multimodal solver built purely from CONTRACT.md.

Implements:
1. Robust 2-version mixture EM on paired panel (512, 3, 16) fitting within-stream affine
   transforms (b_{v,m}, A_{v,m}) via Huber/Tukey IRLS and full 48x48 cross-stream residual
   covariance Sigma_res_v = G_v G_v^T + D_v (capturing version-dependent shared technical
   variation and per-channel measurement noise).
2. Joint 48-dim multimodal patient restoration on (2560, 3, 16):
   - Adapts biological prior (mu_z, Sigma_z) from panel to shifted patient cohorts via EM
     while preserving low-rank+diagonal biological factor structure;
   - Fits severity-dependent logistic version prior P(v_i = 1 | z_i);
   - Runs joint 48-dim cavity/expectation-propagation outlier & multi-coordinate burst
     detection under each version v, marginalizing shared technical variation G_v G_v^T and
     handling missing coordinates/whole streams directly through A_{v, O, :};
   - Combines version posteriors via marginal log-likelihood + P(v_i | z_i).
3. Exact convex Cox calibration on [0.25, 2.0] with tied monthly risk sets and Breslow h.
"""
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits


class CoxLoss(torch.nn.Module):
    def __init__(self):
        super(CoxLoss, self).__init__()

    @staticmethod
    def get_R_matrix(survival_time):
        return survival_time[None, :] >= survival_time[:, None]

    def neg_par_log_likelihood(self, pred, labels):
        survival_time = labels[:, 1]
        survival_event = labels[:, 0].reshape((-1, 1))
        pred = pred.reshape((-1, 1))
        n_observed = torch.sum(survival_event)
        R_matrix = self.get_R_matrix(survival_time).to(pred)
        risk_set_sum = R_matrix.mm(torch.exp(pred))
        diff = pred - torch.log(risk_set_sum)
        sum_diff_in_observed = torch.transpose(diff, 0, 1).mm(survival_event)
        return (-(sum_diff_in_observed) / n_observed).reshape((-1,))

    def forward(self, y_pred, labels, **_):
        return self.neg_par_log_likelihood(y_pred, labels)

    def calibrate(self, score, labels):
        score = np.asarray(score, dtype=np.float64)
        events = labels[:, 0] == 1.0
        times = labels[:, 1]
        ev_times = times[events]
        ev_scores = score[events]
        order = np.argsort(-times, kind="mergesort")
        t_sorted = times[order]
        idx = np.searchsorted(-t_sorted, -ev_times, side="right") - 1

        def npll(a):
            av = a * score
            shift = float(np.max(av))
            csum = np.cumsum(np.exp(av - shift)[order])
            return float(np.mean(np.log(csum[idx]) + shift - a * ev_scores))

        grid = np.linspace(0.25, 2.0, 71)
        vals = [npll(float(g)) for g in grid]
        bi = int(np.argmin(vals))
        lo = float(grid[max(0, bi - 2)])
        hi = float(grid[min(len(grid) - 1, bi + 2)])
        res = minimize_scalar(npll, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
        cands = [0.25, float(res.x), 2.0]
        cvals = [npll(c) for c in cands]
        mv = min(cvals)
        b = min(c for c, v in zip(cands, cvals) if v <= mv + 1e-14)
        av = b * score
        shift = float(np.max(av))
        csum = np.cumsum(np.exp(av - shift)[order])
        inv_d = np.exp(-shift) / csum[idx]
        h = np.array([float(np.sum(inv_d[ev_times <= u])) for u in (12.0, 36.0, 60.0)], dtype=np.float64)
        return float(b), h


def _weighted_affine_irls(Z, X, row_w, n_irls=5):
    """Fit X ~ b + Z @ A.T robustly using row weights and per-cell Huber/Tukey weights."""
    n, d = Z.shape
    Z_aug = np.column_stack([np.ones(n, dtype=np.float64), Z])  # (n, d+1)
    cell_w = np.broadcast_to(row_w[:, None], (n, d)).copy()
    W = np.zeros((d + 1, d), dtype=np.float64)
    reg = np.eye(d + 1, dtype=np.float64) * 1e-4
    reg[0, 0] = 1e-8
    for it in range(n_irls):
        for j in range(d):
            wj = cell_w[:, j]
            Zw = Z_aug * wj[:, None]
            lhs = Z_aug.T @ Zw + reg
            rhs = Z_aug.T @ (wj * X[:, j])
            W[:, j] = np.linalg.solve(lhs, rhs)
        resid = X - Z_aug @ W
        # Robust scale per coordinate weighted by row_w
        abs_r = np.abs(resid)
        # Weighted median approximation on rows with row_w > 0.25
        active = row_w > 0.25
        if np.sum(active) < 25:
            active = np.argsort(-row_w)[: max(25, n // 4)]
        med = np.median(abs_r[active], axis=0)
        scale = np.maximum(1.4826 * med, 0.08)
        u = abs_r / scale[None, :]
        # Smooth Tukey/Student-t style weight suppressing gross errors (> 3.5 sigma)
        c_w = 1.0 / (1.0 + (u / 2.8) ** 4)
        cell_w = row_w[:, None] * c_w
    b = W[0]
    A = W[1:].T  # (d, d) so pred = b + Z @ A.T
    resid = X - (b[None, :] + Z @ A.T)
    return b, A, resid, cell_w


def _estimate_residual_cov(resid_48, row_w, cell_w_48):
    """Estimate 48x48 residual covariance Sigma_res = G G^T + D robustly from panel residuals."""
    n, D = resid_48.shape
    # Use clean inlier weights: zero out gross faults via cell_w_48 / (row_w + 1e-12)
    inlier_w = np.clip(cell_w_48 / np.maximum(row_w[:, None], 1e-8), 0.0, 1.0)
    # Mask gross outliers per cell (where inlier_w < 0.35)
    clean_mask = inlier_w > 0.35
    # Robust weighted covariance with pairwise observation counts
    W_eff = row_w[:, None] * np.where(clean_mask, inlier_w, 0.0)
    # Mean should be ~0 already; subtract residual weighted mean
    w_sum = np.maximum(W_eff.sum(axis=0), 1e-6)
    mu = (W_eff * resid_48).sum(axis=0) / w_sum
    R = np.where(clean_mask, resid_48 - mu[None, :], 0.0)
    RW = R * np.sqrt(W_eff)
    # Pairwise weight sum
    denom = np.sqrt(W_eff).T @ np.sqrt(W_eff)
    # Actually unbiased weighted cov using indicator W_eff_i * W_eff_j:
    num = (R * W_eff).T @ (R * (W_eff > 0))
    den = W_eff.T @ (W_eff > 0).astype(np.float64)
    # Symmetrize properly:
    mask_f = clean_mask.astype(np.float64)
    rw_row = row_w[:, None] * mask_f
    num = (R * rw_row).T @ (R * mask_f)
    den = rw_row.T @ mask_f
    cov = num / np.maximum(den, 10.0)
    cov = 0.5 * (cov + cov.T)

    # Extract clean low-rank (shared technical) + diagonal structure
    # Diagonal noise floor from lower eigenvalues
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-5)
    med_ev = float(np.median(eigvals[:36]))
    # Keep top shared-tech modes significantly above noise floor (up to 4 modes)
    tech_mask = eigvals > 1.8 * med_ev
    if np.sum(tech_mask) > 6:
        idx_top = np.argsort(eigvals)[-6:]
        tech_mask = np.zeros(D, dtype=bool)
        tech_mask[idx_top] = True
    if np.any(tech_mask):
        ev_excess = np.maximum(eigvals[tech_mask] - med_ev, 0.0)
        G = eigvecs[:, tech_mask] * np.sqrt(ev_excess)[None, :]
        G_cov = G @ G.T
        diag_rem = np.maximum(np.diag(cov) - np.diag(G_cov), 0.35 * med_ev)
        # Shrink diagonal slightly toward median noise floor
        diag_clean = 0.75 * diag_rem + 0.25 * med_ev
        cov_clean = G_cov + np.diag(diag_clean)
    else:
        diag_clean = np.maximum(np.diag(cov), 1e-4)
        cov_clean = np.diag(diag_clean)
    return cov_clean, diag_clean


def _fit_panel_mixture(central, local):
    """Unsupervised 2-version robust EM on complete paired panel (512, 3, 16)."""
    n = central.shape[0]
    # Step 1: Single global robust fit per stream to get 48-dim residuals for initialization
    res_init = np.empty((n, 48), dtype=np.float64)
    for m in range(3):
        _, _, r_m, _ = _weighted_affine_irls(central[:, m, :], local[:, m, :], np.ones(n, dtype=np.float64), n_irls=3)
        res_init[:, 16 * m : 16 * (m + 1)] = r_m

    # Clip gross outliers before PCA split so bursts don't define a fake cluster
    med_abs = np.maximum(1.4826 * np.median(np.abs(res_init), axis=0), 0.10)
    res_clip = np.clip(res_init, -2.5 * med_abs[None, :], 2.5 * med_abs[None, :])
    res_centered = res_clip - np.mean(res_clip, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(res_centered, full_matrices=False)
    proj = res_centered @ vt[0]
    # Split on median of first PC (deterministic tie-break via sign of sum of vt[0])
    if np.sum(vt[0]) < 0:
        proj = -proj
    p1 = 1.0 / (1.0 + np.exp(-np.clip(2.0 * (proj - np.median(proj)) / (np.std(proj) + 1e-6), -10.0, 10.0)))
    resp = np.column_stack([1.0 - p1, p1])

    # Run robust 2-version EM on panel
    b_list = [np.zeros((3, 16)), np.zeros((3, 16))]
    A_list = [np.zeros((3, 16, 16)), np.zeros((3, 16, 16))]
    cov_list = [np.eye(48) * 0.05, np.eye(48) * 0.05]
    diag_list = [np.full(48, 0.01), np.full(48, 0.01)]
    pi_panel = np.array([0.5, 0.5], dtype=np.float64)

    for em_it in range(8):
        resid_v = np.empty((2, n, 48), dtype=np.float64)
        cellw_v = np.empty((2, n, 48), dtype=np.float64)
        for v in (0, 1):
            rw = resp[:, v]
            for m in range(3):
                b_vm, A_vm, r_vm, cw_vm = _weighted_affine_irls(
                    central[:, m, :], local[:, m, :], rw, n_irls=4 if em_it < 4 else 5
                )
                b_list[v][m] = b_vm
                A_list[v][m] = A_vm
                resid_v[v, :, 16 * m : 16 * (m + 1)] = r_vm
                cellw_v[v, :, 16 * m : 16 * (m + 1)] = cw_vm
            cov_v, diag_v = _estimate_residual_cov(resid_v[v], rw, cellw_v[v])
            cov_list[v] = cov_v
            diag_list[v] = diag_v

        pi_panel = np.clip(resp.mean(axis=0), 0.05, 0.95)
        pi_panel /= pi_panel.sum()

        # Robust E-step across all 48 coordinates using Huber-capped Mahalanobis or Student-t
        log_lik = np.empty((n, 2), dtype=np.float64)
        for v in (0, 1):
            # Inflate residual variance on cells with gross errors so a burst doesn't flip version!
            rv = resid_v[v]  # (n, 48)
            # First detect gross cells relative to marginal cov diagonal
            marg_std = np.sqrt(np.maximum(np.diag(cov_list[v]), 1e-4))
            # Soft clip extreme residuals when evaluating version likelihood (robustified Mahalanobis)
            # Better: remove shared tech first, then robustify coordinate residual!
            eigvals, eigvecs = np.linalg.eigh(cov_list[v])
            inv_cov = (eigvecs / np.maximum(eigvals, 1e-5)[None, :]) @ eigvecs.T
            logdet = float(np.sum(np.log(np.maximum(eigvals, 1e-5))))
            # Iterative per-row outlier masking for version log-likelihood (2 steps)
            # Estimate shared tech projection using robust Huber weights
            w_cell = 1.0 / (1.0 + (np.abs(rv) / (3.0 * marg_std[None, :])) ** 4)
            # Fast robust clipped residual for Mahalanobis: cap |rv_j| at 3.2 * marg_std_j
            # Actually compute exact likelihood with per-cell outlier variance inflation!
            rv_cap = np.clip(rv, -3.2 * marg_std[None, :], 3.2 * marg_std[None, :])
            quad = np.einsum("ni,ij,nj->n", rv_cap, inv_cov, rv_cap)
            # Add small penalty for clipped cells (outlier slab log-density)
            is_out = (np.abs(rv) > 3.2 * marg_std[None, :]).astype(np.float64)
            out_pen = is_out.sum(axis=1) * 4.5
            log_lik[:, v] = np.log(pi_panel[v]) - 0.5 * (logdet + quad) - out_pen

        lmax = np.max(log_lik, axis=1, keepdims=True)
        probs = np.exp(log_lik - lmax)
        resp = probs / np.sum(probs, axis=1, keepdims=True)

    # Final clean refit with converged responsibilities + estimate fault rate
    fault_rates = []
    for v in (0, 1):
        rw = resp[:, v]
        res_48 = np.empty((n, 48), dtype=np.float64)
        cw_48 = np.empty((n, 48), dtype=np.float64)
        for m in range(3):
            b_vm, A_vm, r_vm, cw_vm = _weighted_affine_irls(central[:, m, :], local[:, m, :], rw, n_irls=5)
            b_list[v][m] = b_vm
            A_list[v][m] = A_vm
            res_48[:, 16 * m : 16 * (m + 1)] = r_vm
            cw_48[:, 16 * m : 16 * (m + 1)] = cw_vm
        cov_v, diag_v = _estimate_residual_cov(res_48, rw, cw_48)
        cov_list[v] = cov_v
        diag_list[v] = diag_v
        inlier_w = cw_48 / np.maximum(rw[:, None], 1e-8)
        fault_rates.append(float(np.clip(np.sum(rw[:, None] * (inlier_w < 0.35)) / max(np.sum(rw) * 48.0, 1.0), 0.01, 0.25)))

    # Assemble 48x48 block-diagonal A_v and 48-dim b_v
    A_48 = []
    b_48 = []
    for v in (0, 1):
        Av = np.zeros((48, 48), dtype=np.float64)
        for m in range(3):
            Av[16 * m : 16 * (m + 1), 16 * m : 16 * (m + 1)] = A_list[v][m]
        A_48.append(Av)
        b_48.append(b_list[v].reshape(48))

    return b_48, A_48, cov_list, diag_list, float(np.mean(fault_rates))


def _joint_cavity_posterior(
    x_obs,
    obs_mask,
    b_v,
    A_v,
    Sigma_res_v,
    mu_z,
    Sigma_z,
    p_out,
    tau_out_sq=6.5,
    n_iter=5,
    init_extra=None,
):
    """Joint 48-dim expectation-propagation / cavity outlier + burst posterior for one version.

    Vectorized across batches of patients for speed.
    """
    n, D = x_obs.shape
    # Marginal clean covariance of x given v: S_clean = A_v Sigma_z A_v^T + Sigma_res_v
    AS = A_v @ Sigma_z  # (48, 48)
    S_clean = AS @ A_v.T + Sigma_res_v  # (48, 48)
    S_clean = 0.5 * (S_clean + S_clean.T)
    mu_x = b_v + A_v @ mu_z  # (48,)
    log_odds = np.log(np.clip(p_out, 1e-4, 0.45) / (1.0 - np.clip(p_out, 1e-4, 0.45)))

    z_hat = np.empty((n, D), dtype=np.float64)
    z_post_var_diag = np.empty((n, D), dtype=np.float64)
    log_ev = np.empty(n, dtype=np.float64)
    out_prob_all = np.zeros((n, D), dtype=np.float64)
    extra_all = np.zeros((n, D), dtype=np.float64) if init_extra is None else init_extra.copy()

    diag_idx = np.arange(D)
    batch_size = 256

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = x_obs[start:end]
        ob = obs_mask[start:end]
        nb = end - start

        rb = np.where(ob, xb - mu_x[None, :], 0.0)
        ob_f = ob.astype(np.float64)
        S_base = S_clean[None, :, :] * (ob_f[:, :, None] * ob_f[:, None, :])
        S_base[:, diag_idx, diag_idx] += (~ob).astype(np.float64)

        extra = extra_all[start:end].copy()
        p_o = np.zeros((nb, D), dtype=np.float64)

        for it in range(n_iter):
            M = S_base.copy()
            M[:, diag_idx, diag_idx] += extra
            P = np.linalg.inv(M)
            p_diag = np.maximum(P[:, diag_idx, diag_idx], 1e-12)
            alpha = np.einsum("nij,nj->ni", P, rb)
            v_clean = np.maximum(1.0 / p_diag - extra, 1e-5)
            r_loo = alpha / p_diag
            v_out = v_clean + tau_out_sq
            log_bf = 0.5 * (np.log(v_clean / v_out) + (r_loo ** 2) * (1.0 / v_clean - 1.0 / v_out))
            logit = np.clip(log_odds + log_bf, -30.0, 30.0)
            p_o = np.where(ob, 1.0 / (1.0 + np.exp(-logit)), 0.0)

            shrink = np.clip(1.0 - p_o * (tau_out_sq / v_out), 1e-4, 1.0)
            e_target = np.where(ob, v_clean * (1.0 - shrink) / shrink, 0.0)
            e_target = np.minimum(e_target, 1e4)
            damp = 0.75 if it < n_iter - 1 else 0.85
            extra = (1.0 - damp) * extra + damp * e_target

        extra_all[start:end] = extra
        extra_final = np.where(p_o > 0.65, np.maximum(extra, 1e4), extra)
        M = S_base.copy()
        M[:, diag_idx, diag_idx] += extra_final
        L = np.linalg.cholesky(M)
        y_tmp = np.linalg.solve(L, rb[:, :, None])[:, :, 0]
        alpha = np.linalg.solve(np.swapaxes(L, 1, 2), y_tmp[:, :, None])[:, :, 0]
        alpha_obs = np.where(ob, alpha, 0.0)

        z_b = mu_z[None, :] + alpha_obs @ AS
        z_hat[start:end] = z_b

        M_ev = S_base.copy()
        is_bad = (p_o > 0.5) & ob
        M_ev[:, diag_idx, diag_idx] += np.where(is_bad, tau_out_sq, 0.0)
        L_ev = np.linalg.cholesky(M_ev)
        y_ev = np.linalg.solve(L_ev, rb[:, :, None])[:, :, 0]
        logdet_ev = 2.0 * np.sum(np.log(np.maximum(L_ev[:, diag_idx, diag_idx], 1e-12)), axis=1)
        quad_ev = np.sum(y_ev ** 2, axis=1)
        n_obs = ob_f.sum(axis=1)
        n_bad = is_bad.sum(axis=1).astype(np.float64)
        n_good = n_obs - n_bad
        log_prior_mask = n_bad * np.log(np.clip(p_out, 1e-4, 0.45)) + n_good * np.log(1.0 - np.clip(p_out, 1e-4, 0.45))
        log_ev[start:end] = -0.5 * (logdet_ev + quad_ev + n_obs * np.log(2.0 * np.pi)) + log_prior_mask
        out_prob_all[start:end] = p_o

    return z_hat, log_ev, out_prob_all, extra_all


def _fit_logistic_version(Z, gamma1, l2=8.0):
    """Regularized logistic regression for P(v=1 | z) using top biological PCs."""
    # Project Z onto top 4 PCs so logistic regression is low-variance and captures severity
    mu = np.mean(Z, axis=0)
    Zc = Z - mu[None, :]
    _, _, vt = np.linalg.svd(Zc, full_matrices=False)
    V = vt[:4].T  # (48, 4)
    F = Zc @ V    # (n, 4)
    F_std = np.std(F, axis=0) + 1e-6
    Fn = F / F_std[None, :]
    X = np.column_stack([np.ones(len(Z), dtype=np.float64), Fn])  # (n, 5)
    w = np.zeros(5, dtype=np.float64)
    p_bar = float(np.clip(np.mean(gamma1), 0.03, 0.97))
    w[0] = np.log(p_bar / (1.0 - p_bar))
    reg = np.diag([0.1, l2, l2, l2, l2])
    for _ in range(12):
        eta = np.clip(X @ w, -12.0, 12.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        grad = X.T @ (p - gamma1) + reg @ w
        W_diag = np.maximum(p * (1.0 - p), 1e-5)
        H = (X * W_diag[:, None]).T @ X + reg
        step = np.linalg.solve(H, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-6:
            break
    eta = np.clip(X @ w, -8.0, 8.0)
    p1 = 1.0 / (1.0 + np.exp(-eta))
    return np.clip(p1, 0.02, 0.98)


def restore_joint(central, local, x):
    """Joint multimodal 2-version paired measurement transfer."""
    central = np.asarray(central, dtype=np.float64)
    local = np.asarray(local, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)

    # Trivial identity shortcut (e.g., smoke test where local == central)
    if np.array_equal(central, local):
        return np.where(np.isnan(x), np.nan, np.clip(x, -12.0, 12.0))

    with threadpool_limits(limits=1, user_api="blas"):
        b_48, A_48, cov_res, diag_res, p_out_panel = _fit_panel_mixture(central, local)

        Z_p = central.reshape(central.shape[0], 48)
        mu_panel = np.mean(Z_p, axis=0)
        Zc_p = Z_p - mu_panel[None, :]
        Sigma_panel = (Zc_p.T @ Zc_p) / len(Z_p) + 1e-5 * np.eye(48)
        ev_p, evec_p = np.linalg.eigh(Sigma_panel)
        k_bio = 12
        U_bio = evec_p[:, -k_bio:]
        idio_var = float(np.clip(np.median(ev_p[:-k_bio]), 1e-4, 0.05))

        x_48 = x.reshape(x.shape[0], 48)
        obs_48 = ~np.isnan(x_48)
        n_pat = x_48.shape[0]

        mu_z = mu_panel.copy()
        Sigma_z = Sigma_panel.copy()
        p_v1 = np.full(n_pat, 0.5, dtype=np.float64)
        p_out = float(np.clip(p_out_panel, 0.025, 0.14))
        ex0, ex1 = None, None

        for pat_it in range(3):
            n_cav = 4 if pat_it == 0 else (2 if pat_it == 1 else 3)
            z0, ev0, out0, ex0 = _joint_cavity_posterior(
                x_48, obs_48, b_48[0], A_48[0], cov_res[0], mu_z, Sigma_z, p_out, n_iter=n_cav, init_extra=ex0
            )
            z1, ev1, out1, ex1 = _joint_cavity_posterior(
                x_48, obs_48, b_48[1], A_48[1], cov_res[1], mu_z, Sigma_z, p_out, n_iter=n_cav, init_extra=ex1
            )
            log_p0 = np.log(1.0 - p_v1) + ev0
            log_p1 = np.log(p_v1) + ev1
            lmax = np.maximum(log_p0, log_p1)
            w0 = np.exp(log_p0 - lmax)
            w1 = np.exp(log_p1 - lmax)
            gamma1 = w1 / (w0 + w1)
            gamma0 = 1.0 - gamma1

            z_hat = gamma0[:, None] * z0 + gamma1[:, None] * z1
            if pat_it == 2:
                break

            mu_new = (np.sum(z_hat, axis=0) + 16.0 * mu_panel) / (n_pat + 16.0)
            dev = z_hat - mu_new[None, :]
            F_pat = dev @ U_bio
            cov_F = (F_pat.T @ F_pat) / n_pat
            cov_F_panel = U_bio.T @ Sigma_panel @ U_bio
            cov_F_upd = (n_pat * cov_F + 24.0 * cov_F_panel) / (n_pat + 24.0)
            Sigma_z = U_bio @ (1.03 * cov_F_upd) @ U_bio.T + idio_var * np.eye(48)
            Sigma_z = 0.5 * (Sigma_z + Sigma_z.T)
            mu_z = mu_new

            p_v1 = _fit_logistic_version(z_hat, gamma1, l2=10.0)

            out_exp = gamma0[:, None] * out0 + gamma1[:, None] * out1
            obs_cnt = float(obs_48.sum())
            p_out = float(np.clip((out_exp[obs_48].sum() + 40.0 * p_out_panel) / (obs_cnt + 40.0), 0.015, 0.22))

    y = z_hat.reshape(x.shape)
    return np.where(np.isnan(x), np.nan, np.clip(y, -12.0, 12.0))
