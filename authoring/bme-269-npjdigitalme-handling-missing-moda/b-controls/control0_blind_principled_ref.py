"""Control 0: Blind independent principled reference solver built strictly from CONTRACT.md."""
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


def _detect_outliers_cd(R, P_x, thresh=3.3, max_out=6):
    N, d = R.shape
    O = np.zeros_like(R)
    idx_n = np.arange(N)
    diag_P = np.diagonal(P_x, axis1=1, axis2=2)
    sqrt_diag = np.sqrt(np.maximum(diag_P, 1e-12))
    out_mask = np.zeros((N, d), dtype=bool)
    g = (P_x @ R[..., None])[..., 0]
    for _ in range(max_out):
        scores = np.where(diag_P > 1e-6, np.abs(g) / sqrt_diag, 0.0)
        scores_new = np.where(out_mask, 0.0, scores)
        j_star = np.argmax(scores_new, axis=1)
        active = scores_new[idx_n, j_star] > thresh
        if not np.any(active):
            break
        out_mask[idx_n[active], j_star[active]] = True
        for _sw in range(3):
            for k in range(d):
                rows_k = np.where(out_mask[:, k])[0]
                if len(rows_k) == 0:
                    continue
                delta = g[rows_k, k] / diag_P[rows_k, k]
                O[rows_k, k] += delta
                g[rows_k] -= delta[:, None] * P_x[rows_k, :, k]
    return out_mask, R - O


def restore(central, local, x):
    n_p, d = central.shape
    Z_aug = np.column_stack([central, np.ones(n_p)])
    W_fwd = np.linalg.lstsq(Z_aug, local, rcond=None)[0]
    for _ in range(12):
        res = local - Z_aug @ W_fwd
        mad = np.median(np.abs(res - np.median(res, axis=0)), axis=0) * 1.4826 + 1e-6
        u = np.abs(res) / (1.345 * mad[None, :])
        w = np.where(u <= 1.0, 1.0, 1.0 / u)
        for j in range(d):
            Zw = Z_aug * w[:, j][:, None]
            W_fwd[:, j] = np.linalg.solve(Zw.T @ Z_aug + 1e-8 * np.eye(d + 1), Zw.T @ local[:, j])
    A = W_fwd[:d, :].T
    c = W_fwd[d, :]

    res_p = local - (central @ A.T + c[None, :])
    mad_p = np.median(np.abs(res_p - np.median(res_p, axis=0)), axis=0) * 1.4826 + 1e-6
    R_clip = np.clip(res_p, -3.5 * mad_p[None, :], 3.5 * mad_p[None, :])
    Sigma_e = (R_clip.T @ R_clip) / n_p + 1e-4 * np.eye(d)
    for _ in range(6):
        P_e = linalg.inv(Sigma_e)
        out_m, R_clean = _detect_outliers_cd(res_p, np.broadcast_to(P_e, (n_p, d, d)), thresh=3.4, max_out=6)
        cond_var = 1.0 / np.maximum(np.diag(P_e), 1e-12)
        Sigma_e = (R_clean.T @ R_clean + np.diag(np.sum(out_m, axis=0) * cond_var)) / n_p
        Sigma_e = 0.5 * (Sigma_e + Sigma_e.T) + 1e-4 * np.eye(d)

    P_e = linalg.inv(Sigma_e)
    out_m, _ = _detect_outliers_cd(res_p, np.broadcast_to(P_e, (n_p, d, d)), thresh=3.4, max_out=6)
    for j in range(d):
        ok = ~out_m[:, j]
        if np.sum(ok) > d + 5:
            W_fwd[:, j] = np.linalg.lstsq(Z_aug[ok], local[ok, j], rcond=None)[0]
    A = W_fwd[:d, :].T
    c = W_fwd[d, :]
    res_p = local - (central @ A.T + c[None, :])
    out_m, R_clean = _detect_outliers_cd(res_p, np.broadcast_to(P_e, (n_p, d, d)), thresh=3.4, max_out=6)
    cond_var = 1.0 / np.maximum(np.diag(P_e), 1e-12)
    Sigma_e = (R_clean.T @ R_clean + np.diag(np.sum(out_m, axis=0) * cond_var)) / n_p
    Sigma_e = 0.5 * (Sigma_e + Sigma_e.T) + 1e-4 * np.eye(d)

    mu_p = np.mean(central, axis=0)
    Sigma_p = np.cov(central, rowvar=False) + 1e-4 * np.eye(d)

    y = np.full_like(x, np.nan, dtype=np.float64)
    n_tot = len(x)
    splits = [(0, 1024), (1024, n_tot)] if n_tot == 2560 else [(0, n_tot)]
    idx_diag = np.arange(d)
    MISS_TAU = 1e9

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
        Se = Sigma_e.copy()

        for em_it in range(4):
            Sx = A @ Sigma_z @ A.T + Se
            Sx_eff = np.broadcast_to(Sx, (N, d, d)).copy()
            Sx_eff[:, idx_diag, idx_diag] += np.where(O_sub, 0.0, MISS_TAU)
            P_x = np.linalg.inv(Sx_eff)
            m_f = O_sub.astype(np.float64)
            P_x = P_x * m_f[:, :, None] * m_f[:, None, :]

            R_x = np.where(O_sub, Xc - (mu_z @ A.T)[None, :], 0.0)
            out_mask, _ = _detect_outliers_cd(R_x, P_x, thresh=3.3, max_out=6)

            clean_obs = O_sub & (~out_mask)
            Sz_inv = linalg.inv(Sigma_z)
            Se_eff = np.broadcast_to(Se, (N, d, d)).copy()
            Se_eff[:, idx_diag, idx_diag] += np.where(clean_obs, 0.0, MISS_TAU)
            Se_inv = np.linalg.inv(Se_eff)
            c_f = clean_obs.astype(np.float64)
            Se_inv = Se_inv * c_f[:, :, None] * c_f[:, None, :]
            Xc_clean = np.where(clean_obs, Xc, 0.0)

            AT_Se_inv = A.T @ Se_inv
            P_post = Sz_inv + (AT_Se_inv @ A)
            V_post = np.linalg.inv(P_post)
            rhs = (Sz_inv @ mu_z) + (AT_Se_inv @ Xc_clean[..., None])[..., 0]
            Z_post = (V_post @ rhs[..., None])[..., 0]

            mu_z = np.mean(Z_post, axis=0)
            Zc = Z_post - mu_z[None, :]
            cov_m = (Zc.T @ Zc + np.sum(V_post, axis=0)) / N
            Sigma_z = 0.5 * (cov_m + cov_m.T) + 1e-4 * np.eye(d)

            if em_it >= 1 and N >= 64:
                R_raw = Xc - Z_post @ A.T
                sd_se = np.sqrt(np.maximum(np.diag(Se), 1e-6))
                inlier = clean_obs & (np.abs(R_raw) <= 3.5 * sd_se[None, :])
                R_in = np.where(inlier, R_raw, 0.0)
                in_f = inlier.astype(np.float64)
                cnt_mat = in_f.T @ in_f
                AVAT_mean = A @ np.mean(V_post, axis=0) @ A.T
                Se_emp = np.where(cnt_mat > 40, (R_in.T @ R_in) / np.maximum(cnt_mat, 1.0) + AVAT_mean, Sigma_e)
                ev_s, vec_s = linalg.eigh(0.5 * (Se_emp + Se_emp.T))
                Se_emp = (vec_s * np.maximum(ev_s, 1e-4)) @ vec_s.T
                Se = 0.25 * Sigma_e + 0.75 * Se_emp

        y_sub = np.full_like(X_sub, np.nan, dtype=np.float64)
        y_sub[O_sub] = np.clip(Z_post[O_sub], -12.0, 12.0)
        y[s0 + present_rows] = y_sub

    return y
