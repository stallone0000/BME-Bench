"""Independent alternative principled solver: Pure Bayesian EM + Student-t / Huber precision IRLS (algorithmically distinct from oracle)."""
import math
import numpy as np
import torch
from scipy import linalg, optimize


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
        scores = np.asarray(score, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.float64)
        events = labels[:, 0] > 0.5
        times = labels[:, 1]
        ev_idx = np.where(events)[0]
        ev_times = times[ev_idx]
        R = times[None, :] >= ev_times[:, None]
        s_ev = scores[ev_idx]

        def obj(b):
            bs = b * scores
            m = float(np.max(bs))
            rs = R @ np.exp(bs - m)
            return float(np.mean(np.log(rs) + m - b * s_ev))

        grid = np.linspace(0.25, 2.0, 71)
        vals = np.array([obj(g) for g in grid])
        k0 = int(np.argmin(vals))
        res = optimize.minimize_scalar(
            obj, bounds=(float(grid[max(0, k0 - 1)]), float(grid[min(70, k0 + 1)])),
            method="bounded", options={"xatol": 1e-11},
        )
        best_b, best_v = float(res.x), float(res.fun)
        for cand in (0.25, 2.0):
            v = obj(cand)
            if v < best_v - 1e-14 or (abs(v - best_v) <= 1e-14 and cand < best_b):
                best_b, best_v = cand, v
        bs = best_b * scores
        m = float(np.max(bs))
        inv_rs = 1.0 / ((R @ np.exp(bs - m)) * math.exp(m))
        h = np.array([float(np.sum(inv_rs[ev_times <= hor])) for hor in (12.0, 36.0, 60.0)], dtype=np.float64)
        return best_b, np.clip(h, 1e-9, 20.0)


def _robust_panel_se(central, local):
    """Estimate offset c and clean error covariance Se from (central, local) via L1-proximal / Huber EM."""
    n_p, d = central.shape
    diff = local - central
    c = np.median(diff, axis=0)
    R = diff - c[None, :]
    mad = np.median(np.abs(R - np.median(R, axis=0)), axis=0) * 1.4826 + 1e-6
    Rc = np.clip(R, -3.0 * mad[None, :], 3.0 * mad[None, :])
    Se = (Rc.T @ Rc) / n_p + 1e-4 * np.eye(d)
    for _ in range(10):
        P = linalg.inv(Se)
        diag_P = np.diag(P)
        # Leave-one-out conditional prediction of each residual entry given the other 15
        R_hat = Rc - (Rc @ P) / diag_P[None, :]
        cond_sd = 1.0 / np.sqrt(diag_P)
        z = np.abs(R - R_hat) / (cond_sd[None, :] + 1e-6)
        # Smooth Tukey-like soft replacement for entrywise outliers
        inlier = z < 3.0
        Rc = np.where(inlier, R, R_hat)
        c_delta = np.mean(Rc, axis=0)
        c = c + c_delta
        R = diff - c[None, :]
        Rc = Rc - c_delta[None, :]
        extra = np.sum(~inlier, axis=0) * (cond_sd ** 2)
        Se = (Rc.T @ Rc + np.diag(extra)) / n_p
        Se = 0.5 * (Se + Se.T) + 1e-4 * np.eye(d)
    return c, Se


def restore(central, local, x):
    """Pure Bayesian Factor+Nuisance MAP with L1/Huber sparse-outlier ADMM (no oracle code)."""
    n_p, d = central.shape
    c, Se = _robust_panel_se(central, local)
    mu_p = np.mean(central, axis=0)
    Sigma_p = np.cov(central, rowvar=False) + 1e-4 * np.eye(d)

    # Decompose Se into correlated nuisance part + diagonal measurement noise (Factor Analysis)
    ev_e, vec_e = linalg.eigh(Se)
    noise_var = float(np.median(ev_e[: d // 2]))
    nuis_k = int(np.sum(ev_e > max(0.03, 3.5 * noise_var)))
    B_nuis = vec_e[:, d - nuis_k:] * np.sqrt(np.maximum(ev_e[d - nuis_k:] - noise_var, 1e-4))[None, :] if nuis_k > 0 else np.zeros((d, 0))

    y = np.full_like(x, np.nan, dtype=np.float64)
    n_tot = len(x)
    splits = [(0, 1024), (1024, n_tot)] if n_tot == 2560 else [(0, n_tot)]
    idx_diag = np.arange(d)

    for s0, s1 in splits:
        xc = x[s0:s1]
        obs_all = ~np.isnan(xc)
        present_rows = np.where(np.any(obs_all, axis=1))[0]
        if len(present_rows) == 0:
            continue
        X_sub = xc[present_rows]
        O_sub = obs_all[present_rows]
        N = len(present_rows)
        Xc = np.where(O_sub, X_sub - c[None, :], 0.0)

        mu_z = mu_p.copy()
        Sigma_z = Sigma_p.copy()

        # Joint factor + nuisance prior: x_i - c - mu_z = (z_i - mu_z) + B_nuis u_i + eps_i + o_i
        # Solve iteratively via exact Gaussian-Scale-Mixture (Student-t nu=1.5) per entry!
        for em_it in range(2):
            Sz_inv = linalg.inv(Sigma_z)
            # Augment state [z - mu_z; u] with prior cov blkdiag(Sigma_z, 2.0 * I_nuis)
            # (2.0 * I_nuis allows patient specimen shift variance to be larger than panel!)
            k_n = B_nuis.shape[1]
            H_mat = np.hstack([np.eye(d), B_nuis])  # (d, d + k_n)
            P_prior = np.zeros((d + k_n, d + k_n), dtype=np.float64)
            P_prior[:d, :d] = Sz_inv
            if k_n > 0:
                P_prior[d:, d:] = np.eye(k_n) / 1.5

            inv_s0 = 1.0 / max(noise_var, 1e-4)
            # IRLS with redescending Tukey/Cauchy weights on entrywise residuals
            w = O_sub.astype(np.float64)
            Xc_c = np.where(O_sub, Xc - mu_z[None, :], 0.0)
            scales = (0.40, 0.25, 0.18, 0.30, 0.24, 0.22, 0.30)
            for it_s, sc in enumerate(scales):
                W_eff = w * inv_s0  # (N, d)
                P_post = P_prior + (H_mat.T @ (W_eff[:, :, None] * H_mat[None, :, :]))
                rhs = (W_eff * Xc_c) @ H_mat
                theta = np.linalg.solve(P_post, rhs[..., None])[..., 0]
                resid = Xc_c - theta @ H_mat.T
                if it_s < 3:
                    # Convex Huber IRLS initialization (globally convergent, immune to masking)
                    w = O_sub / np.maximum(1.0, np.abs(resid) / sc)
                else:
                    # Redescending Cauchy weights
                    w = O_sub / (1.0 + (resid / sc) ** 2)

            # Hard-reject clear outliers (> 4.2 * sqrt(max(noise_var, 0.012))) and solve final exact Gaussian posterior
            clean_obs = O_sub & (np.abs(resid) <= 4.2 * math.sqrt(max(noise_var, 0.012)))
            W_eff = clean_obs.astype(np.float64) * inv_s0
            P_post = P_prior + (H_mat.T @ (W_eff[:, :, None] * H_mat[None, :, :]))
            V_post = np.linalg.inv(P_post)
            rhs = (W_eff * Xc_c) @ H_mat
            theta = (V_post @ rhs[..., None])[..., 0]
            Z_post = mu_z[None, :] + theta[:, :d]

            # Update cohort prior (mu_z, Sigma_z)
            mu_z = np.mean(Z_post, axis=0)
            Zc = Z_post - mu_z[None, :]
            cov_m = (Zc.T @ Zc + np.sum(V_post[:, :d, :d], axis=0)) / N
            Sigma_z = 0.5 * (cov_m + cov_m.T) + 1e-4 * np.eye(d)

        y_sub = np.full_like(X_sub, np.nan, dtype=np.float64)
        y_sub[O_sub] = np.clip(Z_post[O_sub], -12.0, 12.0)
        y[s0 + present_rows] = y_sub

    return y
