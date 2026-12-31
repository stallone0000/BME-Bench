# This code is based on the original work by AI21 Labs Ltd. and HuggingFace Inc.,
# which is derived from EleutherAI's GPT-NeoX library and the GPT-NeoX/OPT implementations.
# Modified by AILS Lab. Further modified here for CPU panel inference and fixed projections.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import numpy as np
import torch
from torch import nn


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch,
        num_key_value_heads,
        n_rep,
        slen,
        head_dim,
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_size = self.head_dim = 120
        self.num_heads = self.num_key_value_heads = self.num_key_value_groups = 1
        self.o_projs = nn.ModuleList([nn.Identity()])

    def forward(self, hidden_states):
        bsz, q_len, q_hidden_size = hidden_states.size()
        value_states = hidden_states
        value_states = value_states.view(
            bsz,
            q_len,
            self.num_key_value_heads,
            self.head_dim,
        ).transpose(1, 2)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        orig_seq_len = q_len // 2
        def visibility(b, h, q_idx, kv_idx):
            mask1 = (kv_idx < orig_seq_len) & (q_idx < orig_seq_len) & (q_idx >= kv_idx)
            mask2 = (
                (kv_idx >= orig_seq_len) & (q_idx < orig_seq_len) & (kv_idx >= orig_seq_len + q_idx + 2 * 1)
            )
            mask3 = (
                (kv_idx < orig_seq_len) & (q_idx >= orig_seq_len) & (q_idx >= kv_idx + orig_seq_len + 2 * 1)
            )
            mask4 = (kv_idx >= orig_seq_len) & (q_idx >= orig_seq_len) & (q_idx <= kv_idx)

            # Combine all mask conditions
            mask = mask1 | mask2 | mask3 | mask4
            return mask
        pos = torch.arange(q_len)
        target = pos % orig_seq_len + torch.where(pos < orig_seq_len, 1, -1)
        dist = (target[:, None] - pos % orig_seq_len).abs() - 1
        valid = visibility(None, None, pos[:, None], pos)
        scores = (-2.6 * dist).masked_fill(~valid, -torch.inf)
        attn_output = scores.softmax(-1) @ value_states
        attn_output = attn_output[:, :, :, :self.head_dim]

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()
        attn_output = self.o_projs[0](attn_output)
        return self.final_fusion_repos_formasked(attn_output)

    def final_fusion_repos_formasked(self, hidden_states):
        """
        Work for repose the predicted token position regarding the the final fused bidirectional hidden states.
        """
        b, l, h = hidden_states.shape
        mid_len = l // 2
        assert mid_len > 2 * 1, "sequence length must be larger than 2 * 1 for final fusion."

        fused_hidden_states = torch.zeros(b, mid_len, h, dtype=hidden_states.dtype, device=hidden_states.device)

        head_indices = torch.arange(1, device=hidden_states.device)
        fused_hidden_states[:, head_indices, :] = hidden_states[:, mid_len + 1 + head_indices, :]

        middle_indices = torch.arange(mid_len - (2 * 1), device=hidden_states.device)
        fused_hidden_states[:, 1 + middle_indices, :] = hidden_states[:, middle_indices, :] + hidden_states[:, mid_len + 1 + middle_indices + 1, :]

        tail_indices = torch.arange(1, device=hidden_states.device)
        fused_hidden_states[:, mid_len - 1 - tail_indices, :] = hidden_states[:, mid_len - 1 - 1 - tail_indices, :]

        return fused_hidden_states

    def encode(self, panel, signal, flags, calibration):
        """Supply two inclusive directional streams in physical cycle order."""
        signal = signal - 1e-3 * np.nan_to_num(np.nanmean(signal, axis=1, keepdims=True), nan=0.0)
        return _encode_hmm(panel, signal, flags, calibration, use_outlier_mix=True, use_full_cov=True, use_flags=True, use_joint_trans=True, use_preferred_succ=True, deconvolve=True)


"""Independent blind Bayesian reference solver built strictly from CONTRACT.md."""
import numpy as np


def _logsumexp(a, axis=-1, keepdims=False):
    m = np.max(a, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True) + 1e-300)
    if not keepdims:
        res = np.squeeze(res, axis=axis)
    return res


def _fit_hmm_params(cal_panel, cal_signal, cal_flags, cal_states,
                    use_outlier_mix=True, use_full_cov=True,
                    use_flags=True, use_joint_trans=True,
                    use_preferred_succ=True):
    C, T, _ = cal_signal.shape
    s = cal_states[:, :, 0]  # (C, T) 0..7
    h = cal_states[:, :, 1]  # (C, T) 0..2
    d = cal_states[:, :, 2]  # (C, T) 0..4
    z = 15 * s + 5 * h + d   # (C, T) 0..119

    # Physical nucleotide for every calibration cycle
    c_idx = np.arange(C)[:, None]
    t_idx = np.arange(T)[None, :]
    b = cal_panel[c_idx, s, t_idx + h]  # (C, T) 0..3

    # 1. Initial state distribution pi(s0, h0, d0)
    pi_s = (np.bincount(s[:, 0], minlength=8) + 0.5) / (C + 4.0)
    pi_h = (np.bincount(h[:, 0], minlength=3) + 0.5) / (C + 1.5)
    pi_d = (np.bincount(d[:, 0], minlength=5) + 0.5) / (C + 2.5)
    pi_z = np.bincount(z[:, 0], minlength=120).astype(np.float64)
    pi_fact = (pi_s[:, None, None] * pi_h[None, :, None] * pi_d[None, None, :]).reshape(120)
    # Empirical Bayes shrinkage towards factorized prior
    alpha0 = 15.0
    pi = (pi_z + alpha0 * pi_fact) / (C + alpha0)
    log_pi = np.log(np.clip(pi, 1e-12, 1.0))

    # 2. Marginal transition matrices for s, h, d
    s_prev, s_next = s[:, :-1].ravel(), s[:, 1:].ravel()
    h_prev, h_next = h[:, :-1].ravel(), h[:, 1:].ravel()
    d_prev, d_next = d[:, :-1].ravel(), d[:, 1:].ravel()

    # Template transition matrix (8, 8)
    Ts_cnt = np.zeros((8, 8), dtype=np.float64)
    np.add.at(Ts_cnt, (s_prev, s_next), 1.0)
    if use_preferred_succ:
        # Shrink off-diagonal slightly toward uniform off-diagonal, stay toward empirical stay
        Ts = np.zeros((8, 8), dtype=np.float64)
        for i in range(8):
            tot = Ts_cnt[i].sum()
            stay = Ts_cnt[i, i]
            p_stay = (stay + 1.0) / (tot + 2.0)
            off = Ts_cnt[i].copy()
            off[i] = 0.0
            off_tot = off.sum()
            # Dirichlet smoothing over 7 off-diagonal states
            p_off = (off + 0.35) / (off_tot + 7.0 * 0.35)
            p_off[i] = 0.0
            Ts[i] = (1.0 - p_stay) * p_off
            Ts[i, i] = p_stay
    else:
        # Uniform off-diagonal baseline
        stay_tot = np.sum(s_prev == s_next)
        p_stay = (stay_tot + 1.0) / (len(s_prev) + 2.0)
        Ts = np.full((8, 8), (1.0 - p_stay) / 7.0, dtype=np.float64)
        np.fill_diagonal(Ts, p_stay)

    # Phase transition matrix (3, 3)
    Th_cnt = np.zeros((3, 3), dtype=np.float64)
    np.add.at(Th_cnt, (h_prev, h_next), 1.0)
    Th = (Th_cnt + 0.5) / (Th_cnt.sum(axis=1, keepdims=True) + 1.5)

    # Dye transition matrix (5, 5)
    Td_cnt = np.zeros((5, 5), dtype=np.float64)
    np.add.at(Td_cnt, (d_prev, d_next), 1.0)
    Td = (Td_cnt + 0.5) / (Td_cnt.sum(axis=1, keepdims=True) + 2.5)

    # 3. Joint change-indicator distribution P(ds, dh, dd) to capture coupled simultaneous jumps
    ds = (s_next != s_prev).astype(np.int64)
    dh = (h_next != h_prev).astype(np.int64)
    dd = (d_next != d_prev).astype(np.int64)
    chg_idx = 4 * ds + 2 * dh + dd  # 0..7
    if use_joint_trans:
        chg_cnt = np.bincount(chg_idx, minlength=8).astype(np.float64)
        # Marginal probabilities
        p_ds = (ds.sum() + 0.5) / (len(ds) + 1.0)
        p_dh = (dh.sum() + 0.5) / (len(dh) + 1.0)
        p_dd = (dd.sum() + 0.5) / (len(dd) + 1.0)
        indep = np.array([
            (p_ds if (k & 4) else (1 - p_ds)) *
            (p_dh if (k & 2) else (1 - p_dh)) *
            (p_dd if (k & 1) else (1 - p_dd))
            for k in range(8)
        ])
        p_chg = (chg_cnt + 8.0 * indep) / (len(ds) + 8.0)
        # Ratio multiplier w(ds, dh, dd) = P_joint(ds,dh,dd) / (P(ds)P(dh)P(dd))
        chg_ratio = np.clip(p_chg / np.clip(indep, 1e-9, 1.0), 0.05, 50.0)
    else:
        chg_ratio = np.ones(8, dtype=np.float64)

    # 4. Flag emission likelihoods P(f0, f1, f2 | ds, dh, dd)
    # Estimate both marginal per-channel and weakly-shrunk joint P(flag | chg)
    f_obs = cal_flags[:, 1:, :].reshape(-1, 3).astype(np.int64)
    f_code = 4 * f_obs[:, 0] + 2 * f_obs[:, 1] + f_obs[:, 2]  # 0..7
    if use_flags:
        # Per-factor P(f_k = 1 | delta_k)
        p_f_marg = np.zeros((3, 2), dtype=np.float64)  # (factor, delta) -> P(f=1)
        deltas = [ds, dh, dd]
        for k in range(3):
            for dv in (0, 1):
                mask = (deltas[k] == dv)
                p_f_marg[k, dv] = (f_obs[mask, k].sum() + 0.5) / (mask.sum() + 1.0)
        # Joint table (8 chg_codes, 8 flag_codes) shrunk toward independent factor model
        f_tab = np.zeros((8, 8), dtype=np.float64)
        np.add.at(f_tab, (chg_idx, f_code), 1.0)
        p_flag_given_chg = np.zeros((8, 8), dtype=np.float64)
        for c_code in range(8):
            c_bits = ((c_code >> 2) & 1, (c_code >> 1) & 1, c_code & 1)
            ind_f = np.array([
                (p_f_marg[0, c_bits[0]] if (fc & 4) else (1 - p_f_marg[0, c_bits[0]])) *
                (p_f_marg[1, c_bits[1]] if (fc & 2) else (1 - p_f_marg[1, c_bits[1]])) *
                (p_f_marg[2, c_bits[2]] if (fc & 1) else (1 - p_f_marg[2, c_bits[2]]))
                for fc in range(8)
            ])
            p_flag_given_chg[c_code] = (f_tab[c_code] + 12.0 * ind_f) / (f_tab[c_code].sum() + 12.0)
        log_p_flag = np.log(np.clip(p_flag_given_chg, 1e-9, 1.0))  # (8, 8)
    else:
        log_p_flag = np.zeros((8, 8), dtype=np.float64)

    # 5. Emission model: 20 classes (b in 0..3, d in 0..4) with robust EM for isolated erroneous incorporation
    valid = np.all(np.isfinite(cal_signal), axis=-1)
    y_val = cal_signal[valid]       # (N, 4)
    b_val = b[valid]                # (N,)
    d_val = d[valid]                # (N,)

    # Initial robust means using component-wise median per (b, d)
    means = np.zeros((4, 5, 4), dtype=np.float64)
    counts = np.zeros((4, 5), dtype=np.float64)
    for bi in range(4):
        for di in range(5):
            m = (b_val == bi) & (d_val == di)
            counts[bi, di] = m.sum()
            if m.sum() >= 3:
                means[bi, di] = np.median(y_val[m], axis=0)
            elif m.sum() > 0:
                means[bi, di] = np.mean(y_val[m], axis=0)
    # Fill any tiny cell via additive model: mu(b, d) = mu(b, 0) + mean_b'(mu(b', d) - mu(b', 0))
    for di in range(1, 5):
        diffs = [means[bi, di] - means[bi, 0] for bi in range(4) if counts[bi, di] >= 5 and counts[bi, 0] >= 5]
        shift = np.mean(diffs, axis=0) if diffs else np.zeros(4)
        for bi in range(4):
            if counts[bi, di] < 5:
                means[bi, di] = means[bi, 0] + shift

    # Initial pooled covariance using trimmed residuals (inliers)
    res0 = y_val - means[b_val, d_val]
    sq_norm = np.sum(res0 ** 2, axis=-1)
    thresh = np.quantile(sq_norm, 0.85)
    inliers = sq_norm <= thresh
    if inliers.sum() >= 20:
        cov_pool = (res0[inliers].T @ res0[inliers]) / max(inliers.sum() - 1, 1)
    else:
        cov_pool = np.cov(res0.T) if len(res0) > 5 else np.eye(4)
    if not use_full_cov:
        cov_pool = np.diag(np.diag(cov_pool))
    cov_pool = cov_pool + 1e-4 * np.eye(4)

    # EM to refine means, covariance(s), and outlier misincorporation rate eps
    eps = 0.04 if use_outlier_mix else 0.0
    # Per-dye covariance (5, 4, 4) shrunk toward pooled covariance
    covs_d = np.repeat(cov_pool[None, :, :], 5, axis=0)
    n_em = 12 if use_outlier_mix else 2

    def _gauss_logpdf_all(Y, mu_bd, cov_d):
        # Y: (N, 4), mu_bd: (4, 5, 4), cov_d: (5, 4, 4) -> (N, 4, 5)
        out = np.empty((Y.shape[0], 4, 5), dtype=np.float64)
        for di in range(5):
            Cmat = cov_d[di]
            if not use_full_cov:
                Cmat = np.diag(np.diag(Cmat))
            L = np.linalg.cholesky(Cmat + 1e-6 * np.eye(4))
            logdet = 2.0 * np.sum(np.log(np.diag(L)))
            invL = np.linalg.inv(L)
            # (N, 4, 4) diff: Y[:, None, :] - mu_bd[None, :, di, :]
            diff = Y[:, None, :] - mu_bd[None, :, di, :]
            w = np.einsum('ij,nbj->nbi', invL, diff)
            maha = np.sum(w * w, axis=-1)
            out[:, :, di] = -0.5 * (4.0 * np.log(2.0 * np.pi) + logdet + maha)
        return out

    N = len(y_val)
    idx_n = np.arange(N)
    for it in range(n_em):
        lpdf = _gauss_logpdf_all(y_val, means, covs_d)  # (N, 4, 5)
        # For each sample n with true (b_n, d_n), compute posterior over true base vs 3 wrong bases
        lp_for_d = lpdf[idx_n, :, d_val]  # (N, 4)
        if use_outlier_mix:
            # Prior weights: (1 - eps) on b_val, eps/3 on others
            w_prior = np.full((N, 4), max(eps, 1e-5) / 3.0, dtype=np.float64)
            w_prior[idx_n, b_val] = max(1.0 - eps, 1e-5)
            log_post = lp_for_d + np.log(w_prior)
            log_post -= _logsumexp(log_post, axis=-1, keepdims=True)
            resp = np.exp(log_post)  # (N, 4)
            # Update eps
            p_true_inlier = resp[idx_n, b_val]
            eps = float(np.clip(1.0 - np.mean(p_true_inlier), 1e-4, 0.35))
        else:
            resp = np.zeros((N, 4), dtype=np.float64)
            resp[idx_n, b_val] = 1.0

        # M-step for means[bi, di]
        new_means = means.copy()
        for di in range(5):
            md = (d_val == di)
            if not np.any(md):
                continue
            Yd = y_val[md]
            Rd = resp[md]  # (Nd, 4)
            for bi in range(4):
                wsum = Rd[:, bi].sum()
                if wsum > 3.0:
                    new_means[bi, di] = (Rd[:, bi:bi+1] * Yd).sum(axis=0) / wsum
        means = new_means

        # M-step for covariances (per dye, shrunk toward pooled)
        num_pool = np.zeros((4, 4), dtype=np.float64)
        den_pool = 0.0
        num_d = np.zeros((5, 4, 4), dtype=np.float64)
        den_d = np.zeros(5, dtype=np.float64)
        for di in range(5):
            md = (d_val == di)
            if not np.any(md):
                continue
            Yd = y_val[md]
            Rd = resp[md]
            for bi in range(4):
                diff = Yd - means[bi, di]
                w = Rd[:, bi]
                S = (diff * w[:, None]).T @ diff
                num_d[di] += S
                den_d[di] += w.sum()
            num_pool += num_d[di]
            den_pool += den_d[di]
        cov_pool = num_pool / max(den_pool, 1.0)
        if not use_full_cov:
            cov_pool = np.diag(np.diag(cov_pool))
        cov_pool = cov_pool + 1e-5 * np.eye(4)
        for di in range(5):
            # Shrink per-dye cov toward pooled cov
            shrink = 40.0
            Cd = (num_d[di] + shrink * cov_pool) / (den_d[di] + shrink)
            if not use_full_cov:
                Cd = np.diag(np.diag(Cd))
            covs_d[di] = Cd + 1e-5 * np.eye(4)

    # Precompute precision / cholesky for fast emission evaluation
    prec_d = []
    for di in range(5):
        L = np.linalg.cholesky(covs_d[di])
        logdet = 2.0 * np.sum(np.log(np.diag(L)))
        invL = np.linalg.inv(L)
        prec_d.append((invL, logdet))

    return {
        "log_pi": log_pi,
        "Ts": Ts,
        "Th": Th,
        "Td": Td,
        "chg_ratio": chg_ratio,
        "log_p_flag": log_p_flag,
        "means": means,
        "prec_d": prec_d,
        "eps": eps,
        "use_outlier_mix": use_outlier_mix,
    }


def _build_transition_matrices(params):
    """Build 8 transition matrices T_mat[f_code, prev_z, next_z] (normalized or joint with flags)."""
    Ts, Th, Td = params["Ts"], params["Th"], params["Td"]
    chg_ratio = params["chg_ratio"]
    log_p_flag = params["log_p_flag"]

    # Base factorized transition (8,3,5, 8,3,5)
    # Index z = 15*s + 5*h + d
    T_base = (
        Ts[:, None, None, :, None, None]
        * Th[None, :, None, None, :, None]
        * Td[None, None, :, None, None, :]
    )
    ds = (np.arange(8)[:, None] != np.arange(8)[None, :]).astype(np.int64)
    dh = (np.arange(3)[:, None] != np.arange(3)[None, :]).astype(np.int64)
    dd = (np.arange(5)[:, None] != np.arange(5)[None, :]).astype(np.int64)
    chg = (
        4 * ds[:, None, None, :, None, None]
        + 2 * dh[None, :, None, None, :, None]
        + dd[None, None, :, None, None, :]
    )  # (8,3,5,8,3,5)

    T_joint = T_base * chg_ratio[chg]
    T_joint = T_joint.reshape(120, 120)
    T_joint /= np.clip(T_joint.sum(axis=1, keepdims=True), 1e-12, None)
    log_T_base = np.log(np.clip(T_joint, 1e-12, 1.0))  # (120, 120)

    chg_flat = chg.reshape(120, 120)
    # For each of 8 flag codes, log_T[f_code] = log P(z_t | z_{t-1}) + log P(f_t | chg(z_{t-1}, z_t))
    log_T = np.empty((8, 120, 120), dtype=np.float64)
    for fc in range(8):
        log_T[fc] = log_T_base + log_p_flag[chg_flat, fc]
    return log_T  # (8, 120, 120)


def _compute_log_emissions(panel, signal, params):
    """Compute log P(y_t | z_t) of shape (B, T, 120)."""
    B, T, _ = signal.shape
    means = params["means"]       # (4, 5, 4)
    prec_d = params["prec_d"]
    eps = params["eps"]
    use_mix = params["use_outlier_mix"]

    valid = np.all(np.isfinite(signal), axis=-1)  # (B, T)
    Y = np.where(valid[:, :, None], signal, 0.0)

    # First compute log N(y; mu_{b, d}, Sigma_d) for all b in 0..3, d in 0..4 -> (B, T, 4, 5)
    lpdf = np.empty((B, T, 4, 5), dtype=np.float64)
    for di in range(5):
        invL, logdet = prec_d[di]
        diff = Y[:, :, None, :] - means[None, None, :, di, :]  # (B, T, 4, 4)
        w = np.einsum('ij,rtbj->rtbi', invL, diff)
        maha = np.sum(w * w, axis=-1)
        lpdf[:, :, :, di] = -0.5 * (4.0 * np.log(2.0 * np.pi) + logdet + maha)

    # Mixture over base errors: for true base b, log((1-eps)*N_b + (eps/3)*sum_{b'!=b} N_{b'})
    if use_mix and eps > 1e-6:
        log_1me = np.log(1.0 - eps)
        log_e3 = np.log(eps / 3.0)
        lem_bd = np.empty((B, T, 4, 5), dtype=np.float64)
        for bi in range(4):
            others = [k for k in range(4) if k != bi]
            parts = np.stack([
                lpdf[:, :, bi, :] + log_1me,
                lpdf[:, :, others[0], :] + log_e3,
                lpdf[:, :, others[1], :] + log_e3,
                lpdf[:, :, others[2], :] + log_e3,
            ], axis=0)
            lem_bd[:, :, bi, :] = _logsumexp(parts, axis=0)
    else:
        lem_bd = lpdf

    # Zero out dropped cycles (missing -> flat emission 0.0)
    lem_bd = np.where(valid[:, :, None, None], lem_bd, 0.0)

    # Map (b, d) to (s, h, d) via panel[b, s, t+h]
    # panel: (B, 8, T+2). Build base_idx of shape (B, T, 8, 3)
    t_idx = np.arange(T)
    base_sh = np.stack([
        panel[:, :, t_idx + 0].transpose(0, 2, 1),
        panel[:, :, t_idx + 1].transpose(0, 2, 1),
        panel[:, :, t_idx + 2].transpose(0, 2, 1),
    ], axis=-1)  # (B, T, 8, 3)

    b_idx = np.arange(B)[:, None, None, None]
    tt_idx = np.arange(T)[None, :, None, None]
    # Gather lem_bd[b, t, base_sh[b, t, s, h], :] -> (B, T, 8, 3, 5)
    lem_z = lem_bd[b_idx, tt_idx, base_sh, :].reshape(B, T, 120)
    return lem_z


def _deconvolve_streams(a_pred, b_pred, T, deconvolve=True):
    """
    a_pred: (B, T, 120) where a_pred[:, t, :] is desired left message to target t (valid for t=1..T-1).
    b_pred: (B, T, 120) where b_pred[:, t, :] is desired right message to target t (valid for t=0..T-2).
    Returns (left, right) float32 in [-100, 100].
    """
    B = a_pred.shape[0]
    r = np.exp(-2.6)

    # Stabilize & center each message so dynamic range fits comfortably in [-40, 40]
    def _center(x):
        mx = np.max(x, axis=-1, keepdims=True)
        xc = np.clip(x - mx, -50.0, 0.0)
        return xc - 0.5 * (np.max(xc, axis=-1, keepdims=True) + np.min(xc, axis=-1, keepdims=True))

    a_c = _center(a_pred)
    b_c = _center(b_pred)

    if not deconvolve:
        # Naive placement without deconvolving the exponential attention kernel
        left = np.zeros((B, T, 120), dtype=np.float32)
        right = np.zeros((B, T, 120), dtype=np.float32)
        left[:, :T - 1, :] = np.clip(a_c[:, 1:, :], -100.0, 100.0).astype(np.float32)
        right[:, 1:, :] = np.clip(b_c[:, :T - 1, :], -100.0, 100.0).astype(np.float32)
        return left, right

    # Compute exact Fusion.forward scaling constants c_t
    # For target t:
    # t=0: Z_0 = sum_{k=0}^{T-2} r^k, c_0 = 1/Z_0
    # 1<=t<=T-2: Z_t = sum_{k=0}^{t-1} r^k + sum_{k=0}^{T-2-t} r^k, c_t = 2/Z_t
    # t=T-1: Z_{T-1} = sum_{k=0}^{T-2} r^k, c_{T-1} = 1/Z_{T-1}
    geom = (1.0 - r ** np.arange(T + 1)) / (1.0 - r)  # geom[n] = sum_{k=0}^{n-1} r^k
    c = np.empty(T, dtype=np.float64)
    c[0] = 1.0 / geom[T - 1]
    c[T - 1] = 1.0 / geom[T - 1]
    for t in range(1, T - 1):
        c[t] = 2.0 / (geom[t] + geom[T - 1 - t])

    # Left deconvolution: L_{t-1} = a_t/c_t - r * a_{t-1}/c_{t-1} for t=2..T-1, L_0 = a_1/c_1
    a_scaled = a_c / c[None, :, None]
    left = np.zeros((B, T, 120), dtype=np.float64)
    left[:, 0, :] = a_scaled[:, 1, :]
    if T > 2:
        left[:, 1:T - 1, :] = a_scaled[:, 2:T, :] - r * a_scaled[:, 1:T - 1, :]
    left[:, T - 1, :] = 0.0

    # Right deconvolution: R_{t+1} = b_t/c_t - r * b_{t+1}/c_{t+1} for t=0..T-3, R_{T-1} = b_{T-2}/c_{T-2}
    b_scaled = b_c / c[None, :, None]
    right = np.zeros((B, T, 120), dtype=np.float64)
    right[:, T - 1, :] = b_scaled[:, T - 2, :]
    if T > 2:
        right[:, 1:T - 1, :] = b_scaled[:, 0:T - 2, :] - r * b_scaled[:, 1:T - 1, :]
    right[:, 0, :] = 0.0

    left = np.clip(left, -100.0, 100.0).astype(np.float32)
    right = np.clip(right, -100.0, 100.0).astype(np.float32)
    return left, right


def _encode_hmm(panel, signal, flags, calibration,
               use_outlier_mix=True, use_full_cov=True,
               use_flags=True, use_joint_trans=True,
               use_preferred_succ=True, deconvolve=True):
    cal_panel, cal_signal, cal_flags, cal_states = calibration
    params = _fit_hmm_params(
        cal_panel, cal_signal, cal_flags, cal_states,
        use_outlier_mix=use_outlier_mix,
        use_full_cov=use_full_cov,
        use_flags=use_flags,
        use_joint_trans=use_joint_trans,
        use_preferred_succ=use_preferred_succ,
    )
    log_T = _build_transition_matrices(params)  # (8, 120, 120)
    T_exp = np.exp(log_T)                       # (8, 120, 120)
    T_exp_T = np.transpose(T_exp, (0, 2, 1))    # (8, 120, 120) for backward matmul

    B, T, _ = signal.shape
    lem = _compute_log_emissions(panel, signal, params)  # (B, T, 120)
    f_code = (4 * flags[:, :, 0].astype(np.int64)
              + 2 * flags[:, :, 1].astype(np.int64)
              + flags[:, :, 2].astype(np.int64))  # (B, T)

    # Forward predictive messages a_pred[:, t, :] = log P(z_t | y_{0:t-1}, f_{1:t})
    # Normalized probability vectors in linear space for fast BLAS matmul!
    a_pred = np.zeros((B, T, 120), dtype=np.float64)
    pi_vec = np.exp(params["log_pi"] - _logsumexp(params["log_pi"]))
    alpha = np.broadcast_to(pi_vec[None, :], (B, 120)).copy()
    a_pred[:, 0, :] = params["log_pi"][None, :]

    for t in range(1, T):
        # Multiply alpha (at t-1) by emission at t-1
        log_filt = np.log(np.clip(alpha, 1e-300, None)) + lem[:, t - 1, :]
        log_filt -= _logsumexp(log_filt, axis=-1, keepdims=True)
        filt = np.exp(log_filt)  # (B, 120)
        # Transition using flag at edge t
        fc = f_code[:, t]  # (B,)
        # Group by flag code (at most 8) for BLAS matmul
        nxt = np.empty((B, 120), dtype=np.float64)
        for code in range(8):
            idx = np.where(fc == code)[0]
            if len(idx) > 0:
                nxt[idx] = filt[idx] @ T_exp[code]
        nxt_sum = np.sum(nxt, axis=-1, keepdims=True)
        nxt = nxt / np.clip(nxt_sum, 1e-300, None)
        alpha = nxt
        a_pred[:, t, :] = np.log(np.clip(alpha, 1e-300, None))

    # Backward messages b_pred[:, t, :] = log P(y_{t+1:T-1}, f_{t+1:T-1} | z_t)
    b_pred = np.zeros((B, T, 120), dtype=np.float64)
    beta = np.ones((B, 120), dtype=np.float64) / 120.0
    for t in range(T - 2, -1, -1):
        # Emission at t+1 * beta at t+1
        log_wb = np.log(np.clip(beta, 1e-300, None)) + lem[:, t + 1, :]
        log_wb -= _logsumexp(log_wb, axis=-1, keepdims=True)
        wb = np.exp(log_wb)  # (B, 120)
        # Transition backwards across edge t+1 using flag at t+1
        fc = f_code[:, t + 1]
        prv = np.empty((B, 120), dtype=np.float64)
        for code in range(8):
            idx = np.where(fc == code)[0]
            if len(idx) > 0:
                prv[idx] = wb[idx] @ T_exp_T[code]
        prv_sum = np.sum(prv, axis=-1, keepdims=True)
        prv = prv / np.clip(prv_sum, 1e-300, None)
        beta = prv
        b_pred[:, t, :] = np.log(np.clip(beta, 1e-300, None))

    # At t=0, left does not contribute, so include log_pi in b_pred[:, 0, :]!
    b_pred[:, 0, :] = b_pred[:, 0, :] + params["log_pi"][None, :]

    return _deconvolve_streams(a_pred, b_pred, T, deconvolve=deconvolve)
