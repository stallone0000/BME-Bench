"""Build clean workspace overlays for blind reference solver and independent wrong controls."""
from __future__ import annotations

from pathlib import Path

ENV_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-208-neurips-spera-spherical-prior-eeg/environment/eeg")
CTRL_ROOT = Path("/data/shared/benchmarks/bme-bench/authoring/bme-208-neurips-spera-spherical-prior-eeg/b-controls-r1")
MARKER = "# BEGIN EXTENSION\n"

SPATIAL_PREFIX = (ENV_DIR / "spatial.py").read_text(encoding="utf-8")
SPATIAL_PREFIX = SPATIAL_PREFIX[: SPATIAL_PREFIX.index(MARKER) + len(MARKER)]

ENCODER_PREFIX = (ENV_DIR / "encoder.py").read_text(encoding="utf-8")
ENCODER_PREFIX = ENCODER_PREFIX[: ENCODER_PREFIX.index(MARKER) + len(MARKER)]


GOOD_LEAD_FIELD = '''    @torch.no_grad()
    def lead_field(self, xyz, poles):
        """Return the calibrated average-reference field [C,K] as float64 NumPy."""
        import numpy as np
        u = np.asarray(xyz, dtype=np.float32)
        p = np.asarray(poles, dtype=np.float32)
        C = u.shape[0]
        joint = np.concatenate([u, p], axis=0)
        coords = torch.from_numpy(joint).unsqueeze(0)
        bias = self.forward(coords)
        block = bias[0, :C, C:].detach().cpu().numpy().astype(np.float64)
        block = block - block.mean(axis=0, keepdims=True)
        std = block.std(axis=0, keepdims=True)
        return block / std
'''

BYPASS_LEAD_FIELD = '''    def lead_field(self, xyz, poles):
        """Standalone NumPy Legendre bypass ignoring PairwiseLegendreBias.forward."""
        import numpy as np
        u = np.asarray(xyz, dtype=np.float64)
        p = np.asarray(poles, dtype=np.float64)
        u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-6)
        p = p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-6)
        x = np.clip(u @ p.T, -1.0, 1.0)
        c = self.coeff.detach().cpu().numpy().astype(np.float64)
        Pm2 = np.ones_like(x)
        val = c[0] * Pm2
        if len(c) > 1:
            Pm1 = x
            val = val + c[1] * Pm1
            for l in range(2, len(c)):
                Pl = ((2 * l - 1) * x * Pm1 - (l - 1) * Pm2) / float(l)
                val = val + c[l] * Pl
                Pm2, Pm1 = Pm1, Pl
        val = val - val.mean(axis=0, keepdims=True)
        return val / val.std(axis=0, keepdims=True)
'''


def make_encoder_ext(mode: str, S: int = 32) -> str:
    return f'''    def recover(self, record, field):
        """Causal state-space recovery ({mode})."""
        from ._blind_filter import run_gate
        return run_gate(self, record, field, mode={mode!r}, S={S})
'''


BLIND_FILTER_PY = '''"""Independent blind causal GPB1/EnKF filter strictly from CONTRACT.md."""
from __future__ import annotations

import math
import numpy as np
import torch
from .config import EEGModelConfig
from .spatial import PairwiseLegendreBias


def _compute_f_cap(coeff, cap, poles):
    k = PairwiseLegendreBias(EEGModelConfig()).requires_grad_(False)
    k.coeff.copy_(torch.tensor(coeff, dtype=torch.float32))
    return k.lead_field(cap, poles)


def _build_gate_maps(rec, F_cap, use_memory: bool):
    C = rec["xyz"].shape[0]
    K = rec["poles"].shape[0]
    N = K + 2
    L = 10
    M = rec["leads"].shape[1]
    b = int(rec["index"][0])
    freq = rec["freq"]
    decay = rec["decay"]
    amp = rec["amp"][0]
    oc = rec["ocular"]
    drive = rec["drive"]
    alpha = float(rec["dynamics"][0]) if use_memory else 1.0
    eta = float(rec["dynamics"][1])
    D = rec["leads"][0]

    Ds = 2 * N + 2 + C
    n_eps = 2 + L * 2 * N

    w_from_s = np.zeros((2, Ds), dtype=np.float64)
    w_from_e = np.zeros((2, n_eps), dtype=np.float64)
    if b == 0:
        w_from_e[:, 0:2] = np.eye(2)
    else:
        w_from_s[:, 2*N:2*N+2] = eta * np.eye(2)
        w_from_e[:, 0:2] = math.sqrt(1.0 - eta * eta) * np.eye(2)

    th = 2.0 * math.pi * freq / 200.0
    R_blk = np.zeros((2 * N, 2 * N), dtype=np.float64)
    Q_std = np.zeros(2 * N, dtype=np.float64)
    for m in range(N):
        c_m = decay[m] * math.cos(th[m])
        s_m = decay[m] * math.sin(th[m])
        R_blk[2*m, 2*m] = c_m
        R_blk[2*m, 2*m+1] = -s_m
        R_blk[2*m+1, 2*m] = s_m
        R_blk[2*m+1, 2*m+1] = c_m
        sd = math.sqrt(1.0 - decay[m] * decay[m])
        Q_std[2*m] = sd
        Q_std[2*m+1] = sd

    z_from_s = np.zeros((2 * N, Ds), dtype=np.float64)
    z_from_e = np.zeros((2 * N, n_eps), dtype=np.float64)
    if b > 0:
        z_from_s[:, 0:2*N] = np.eye(2 * N)

    H_from_s = np.zeros((C, Ds), dtype=np.float64)
    H_from_e = np.zeros((C, n_eps), dtype=np.float64)
    if b > 0 and use_memory:
        H_from_s[:, 2*N+2:] = np.eye(C)

    uN_from_s = np.zeros((K * L, Ds), dtype=np.float64)
    uN_from_e = np.zeros((K * L, n_eps), dtype=np.float64)
    Z_from_s = np.zeros((M * L, Ds), dtype=np.float64)
    Z_from_e = np.zeros((M * L, n_eps), dtype=np.float64)

    V_from_z = np.zeros((C, 2 * N), dtype=np.float64)
    for m in range(K):
        V_from_z[:, 2*m] = F_cap[:, m] * amp[m]
    for m in range(2):
        V_from_z[:, 2*(K+m)] = oc[:, m] * amp[K+m]

    for i in range(L):
        off = 2 + i * 2 * N
        if b == 0 and i == 0:
            z_from_s[:] = 0.0
            z_from_e[:] = 0.0
            z_from_e[:, off:off+2*N] = np.eye(2 * N)
        else:
            z_from_s = R_blk @ z_from_s
            z_from_e = R_blk @ z_from_e
            z_from_e[:, off:off+2*N] += np.diag(Q_std)

        for m in range(K):
            row = m * L + i
            uN_from_s[row] = amp[m] * z_from_s[2*m]
            uN_from_e[row] = amp[m] * z_from_e[2*m]

        V_s = V_from_z @ z_from_s + drive[:, i, :] @ w_from_s
        V_e = V_from_z @ z_from_e + drive[:, i, :] @ w_from_e

        Z_i_s = D @ (V_s - H_from_s)
        Z_i_e = D @ (V_e - H_from_e)
        for m in range(M):
            Z_from_s[m * L + i] = Z_i_s[m]
            Z_from_e[m * L + i] = Z_i_e[m]

        if use_memory:
            H_from_s = alpha * H_from_s + (1.0 - alpha) * V_s
            H_from_e = alpha * H_from_e + (1.0 - alpha) * V_e

    sn_from_s = np.vstack([z_from_s, w_from_s, H_from_s])
    sn_from_e = np.vstack([z_from_e, w_from_e, H_from_e])
    return sn_from_s, sn_from_e, uN_from_s, uN_from_e, Z_from_s, Z_from_e


def run_gate(encoder, rec, G, mode: str = "bayes", S: int = 32):
    b = int(rec["index"][0])
    C = rec["xyz"].shape[0]
    K = rec["poles"].shape[0]
    N = K + 2
    M = rec["leads"].shape[1]
    L = 10
    g = int(rec["gap"][0])
    Ds = 2 * N + 2 + C
    D = rec["leads"][0]
    sigma = rec["sigma"][0]
    alpha, eta, h_ret, k_ret = [float(x) for x in rec["dynamics"]]
    p_f, s_f, r_f = [float(x) for x in rec["fault"]]
    y = rec["y"][0]
    M1 = M // 2

    use_memory = mode not in ("no_memory",)
    use_cap = mode not in ("static_cap",)
    use_markov = mode not in ("map_mean", "no_markov", "myopic")
    map_plugin = mode in ("map_mean",)
    S_eff = 1 if mode in ("map_mean", "mean_only") else S

    if b == 0:
        seed_bytes = (
            rec["xyz"].tobytes() + rec["poles"].tobytes() + rec["freq"].tobytes()
        )
        seed_val = int(np.frombuffer(seed_bytes[:8], dtype=np.uint64)[0] % (2**31 - 1))
        st = dict(
            mu=np.zeros(Ds, dtype=np.float64),
            P=np.zeros((Ds, Ds), dtype=np.float64),
            prob_ed=None,
            rng=np.random.default_rng(seed_val),
            ens_err=np.zeros((S_eff, Ds), dtype=np.float64),
        )
        encoder._stream_state = st
    else:
        st = encoder._stream_state

    if mode == "myopic" and b > 0:
        st["mu"] = np.zeros(Ds, dtype=np.float64)
        st["P"] = np.zeros((Ds, Ds), dtype=np.float64)
        st["P"][:2*N, :2*N] = np.eye(2 * N)
        st["P"][2*N:2*N+2, 2*N:2*N+2] = np.eye(2)
        st["ens_err"][:] = 0.0

    F_cap = _compute_f_cap(rec["coeff"], rec["cap"], rec["poles"]) if use_cap else G
    sn_s, sn_e, uN_s, uN_e, Z_s, Z_e = _build_gate_maps(rec, F_cap, use_memory=use_memory)

    mu = st["mu"]
    P = st["P"]
    mu_sn = sn_s @ mu
    mu_uN = uN_s @ mu
    mu_Z = Z_s @ mu

    PS_sn = P @ sn_s.T
    PS_uN = P @ uN_s.T
    PS_Z = P @ Z_s.T

    P_sn = sn_s @ PS_sn + sn_e @ sn_e.T
    P_uN = uN_s @ PS_uN + uN_e @ uN_e.T
    P_Z = Z_s @ PS_Z + Z_e @ Z_e.T
    Cov_sn_Z = sn_s @ PS_Z + sn_e @ Z_e.T
    Cov_uN_Z = uN_s @ PS_Z + uN_e @ Z_e.T

    used = np.where(np.any(D != 0, axis=0))[0]
    cand_e = np.append(used, C)
    n_used = len(used)
    prior_ed = np.zeros((C + 1, g + 1), dtype=np.float64)
    if b == 0 or not use_markov:
        for e in used:
            prior_ed[e, :] = (p_f / n_used) / (g + 1)
        prior_ed[C, :] = (1.0 - p_f) / (g + 1)
    else:
        p_prev = st["prob_ed"]
        valid_mask = np.zeros(C + 1, dtype=bool)
        valid_mask[used] = True
        valid_mask[C] = True
        retained_prob_e = float(p_prev[valid_mask].sum())
        renew_total = (1.0 - retained_prob_e) + retained_prob_e * (1.0 - h_ret)
        for e in cand_e:
            row_prev = p_prev[e]
            row_sum = float(row_prev.sum())
            if row_sum > 0.0:
                prior_ed[e, :] += h_ret * (k_ret * row_prev + (1.0 - k_ret) * row_sum / (g + 1))
        for e in used:
            prior_ed[e, :] += renew_total * (p_f / n_used) / (g + 1)
        prior_ed[C, :] += renew_total * (1.0 - p_f) / (g + 1)

    idx_l = np.arange(L)
    Sig_a = (s_f ** 2) * (r_f ** np.abs(idx_l[:, None] - idx_l[None, :]))
    L_alp = np.eye(L, dtype=np.float64)
    c_alp = np.zeros(L, dtype=np.float64)
    if use_memory:
        for i in range(L):
            for j in range(i):
                L_alp[i, j] = -(1.0 - alpha) * (alpha ** (i - 1 - j))
            c_alp[i] = (1.0 - alpha) * (alpha ** (L - 1 - i))
    Var_haL = float(c_alp @ Sig_a @ c_alp)

    y_obs_parts = [y[:M1, :].reshape(-1)]
    if M > M1:
        y_obs_parts.append(y[M1:, :L - g].reshape(-1))
    y_obs = np.concatenate(y_obs_parts)
    n_y = len(y_obs)

    noise_var_parts = [np.repeat(sigma[:M1] ** 2, L)]
    if M > M1:
        noise_var_parts.append(np.repeat(sigma[M1:] ** 2, L - g))
    R_diag = np.concatenate(noise_var_parts)

    Sig_a_inv = np.linalg.inv(Sig_a + 1e-12 * np.eye(L))
    _, logdet_a = np.linalg.slogdet(Sig_a)

    log_w = np.full((C + 1, g + 1), -np.inf, dtype=np.float64)
    hyp_post = {}

    for d in range(g + 1):
        sel = []
        for m in range(M1):
            for i in range(L):
                sel.append(m * L + i)
        for m in range(M1, M):
            for i in range(d, d + L - g):
                sel.append(m * L + i)
        sel = np.array(sel, dtype=np.int64)

        mu_y0 = mu_Z[sel]
        S0 = P_Z[np.ix_(sel, sel)].copy()
        S0[np.diag_indices(n_y)] += R_diag + 1e-12
        L0 = np.linalg.cholesky(S0)
        logdet_S0 = 2.0 * float(np.sum(np.log(np.diag(L0))))
        innov = y_obs - mu_y0

        v0 = np.linalg.solve(L0, innov)
        S0inv_innov = np.linalg.solve(L0.T, v0)
        quad0 = float(np.dot(v0, v0))

        if prior_ed[C, d] > 0.0:
            ll = -0.5 * (n_y * math.log(2.0 * math.pi) + logdet_S0 + quad0)
            log_w[C, d] = math.log(prior_ed[C, d]) + ll
            hyp_post[(C, d)] = (sel, S0, L0, S0inv_innov, None, None)

        m_arr = sel // L
        t_arr = sel % L
        L_alp_t = L_alp[t_arr, :]

        for e in used:
            if prior_ed[e, d] <= 0.0:
                continue
            d_col = D[m_arr, e]
            B_ed = d_col[:, None] * L_alp_t
            W = np.linalg.solve(L0, B_ed)
            M_mat = Sig_a_inv + W.T @ W
            LM = np.linalg.cholesky(M_mat)
            logdet_S = logdet_S0 + float(logdet_a) + 2.0 * float(np.sum(np.log(np.diag(LM))))
            Wt_v0 = W.T @ v0
            u_M = np.linalg.solve(LM, Wt_v0)
            quad = quad0 - float(np.dot(u_M, u_M))
            ll = -0.5 * (n_y * math.log(2.0 * math.pi) + logdet_S + quad)
            log_w[e, d] = math.log(prior_ed[e, d]) + ll
            hyp_post[(e, d)] = (sel, B_ed, L0, W, LM, v0, u_M)

    max_lw = float(np.max(log_w))
    w_ed = np.exp(log_w - max_lw)
    w_ed /= float(np.sum(w_ed))
    st["prob_ed"] = w_ed

    clock_out = np.clip(w_ed.sum(axis=0)[None, :], 0.0, 1.0)
    clock_out /= float(np.sum(clock_out))
    contact_out = np.clip(w_ed.sum(axis=1)[None, :], 0.0, 1.0)
    contact_out /= float(np.sum(contact_out))

    best_idx = np.unravel_index(int(np.argmax(w_ed)), w_ed.shape)
    e_map, d_map = int(best_idx[0]), int(best_idx[1])

    mu_sn_mix = np.zeros(Ds, dtype=np.float64)
    mu_uN_mix = np.zeros(K * L, dtype=np.float64)
    post_list = []

    items = [((e_map, d_map), hyp_post[(e_map, d_map)])] if map_plugin else list(hyp_post.items())
    for (e, d), info in items:
        w_h = 1.0 if map_plugin else float(w_ed[e, d])
        if w_h < 1e-6:
            continue
        if e == C:
            sel, S0, L0, S0inv_innov, _, _ = info
            C_sn_y = Cov_sn_Z[:, sel]
            C_uN_y = Cov_uN_Z[:, sel]
            m_sn_h = mu_sn + C_sn_y @ S0inv_innov
            m_uN_h = mu_uN + C_uN_y @ S0inv_innov
            A_sn = np.linalg.solve(L0, C_sn_y.T)
            A_uN = np.linalg.solve(L0, C_uN_y.T)
            P_sn_h = P_sn - A_sn.T @ A_sn
            P_uN_h = P_uN - A_uN.T @ A_uN
        else:
            sel, B_ed, L0, W, LM, v0, u_M = info
            z_M = np.linalg.solve(LM.T, u_M)
            Sinv_innov = np.linalg.solve(L0.T, v0 - W @ z_M)
            C_sn_y = Cov_sn_Z[:, sel].copy()
            if use_memory:
                C_sn_y[2*N + 2 + e, :] += (c_alp @ Sig_a) @ B_ed.T
            C_uN_y = Cov_uN_Z[:, sel]
            m_sn_h = mu_sn + C_sn_y @ Sinv_innov
            m_uN_h = mu_uN + C_uN_y @ Sinv_innov
            A_sn = np.linalg.solve(L0, C_sn_y.T)
            A_uN = np.linalg.solve(L0, C_uN_y.T)
            G_sn = np.linalg.solve(LM, W.T @ A_sn)
            G_uN = np.linalg.solve(LM, W.T @ A_uN)
            P_sn_h = P_sn - (A_sn.T @ A_sn - G_sn.T @ G_sn)
            if use_memory:
                P_sn_h[2*N + 2 + e, 2*N + 2 + e] += Var_haL
            P_uN_h = P_uN - (A_uN.T @ A_uN - G_uN.T @ G_uN)

        mu_sn_mix += w_h * m_sn_h
        mu_uN_mix += w_h * m_uN_h
        post_list.append((w_h, m_sn_h, P_sn_h, m_uN_h, P_uN_h))

    w_sum = sum(x[0] for x in post_list)
    mu_sn_mix /= w_sum
    mu_uN_mix /= w_sum

    P_sn_mix = np.zeros((Ds, Ds), dtype=np.float64)
    P_uN_mix = np.zeros((K * L, K * L), dtype=np.float64)
    for w_h, m_sn_h, P_sn_h, m_uN_h, P_uN_h in post_list:
        wn = w_h / w_sum
        dsn = m_sn_h - mu_sn_mix
        duN = m_uN_h - mu_uN_mix
        P_sn_mix += wn * (P_sn_h + np.outer(dsn, dsn))
        P_uN_mix += wn * (P_uN_h + np.outer(duN, duN))

    P_sn_mix = 0.5 * (P_sn_mix + P_sn_mix.T)
    P_uN_mix = 0.5 * (P_uN_mix + P_uN_mix.T)

    if S_eff == 1:
        uN_ens = mu_uN_mix.reshape(1, K, L)
    else:
        rng = st["rng"]
        ens_err = st["ens_err"]
        n_eps = sn_e.shape[1]
        eps_s = rng.normal(size=(S_eff, n_eps))
        s_prop = ens_err @ sn_s.T + eps_s @ sn_e.T
        uN_prop = ens_err @ uN_s.T + eps_s @ uN_e.T
        Z_prop = ens_err @ Z_s.T + eps_s @ Z_e.T

        info_map = hyp_post[(e_map, d_map)]
        sel_m = info_map[0]
        y_err = Z_prop[:, sel_m] + rng.normal(size=(S_eff, n_y)) * np.sqrt(R_diag)[None, :]
        if e_map < C:
            L_a_chol = np.linalg.cholesky(Sig_a + 1e-12 * np.eye(L))
            a_s = rng.normal(size=(S_eff, L)) @ L_a_chol.T
            B_m = info_map[1]
            y_err = y_err + a_s @ B_m.T
            if use_memory:
                s_prop[:, 2*N + 2 + e_map] += a_s @ c_alp
            L0_m, W_m, LM_m = info_map[2], info_map[3], info_map[4]
            v_e = np.linalg.solve(L0_m, y_err.T)
            u_e = np.linalg.solve(LM_m, W_m.T @ v_e)
            z_e = np.linalg.solve(LM_m.T, u_e)
            Sinv_ye = np.linalg.solve(L0_m.T, v_e - W_m @ z_e)
            C_sn_ym = Cov_sn_Z[:, sel_m].copy()
            if use_memory:
                C_sn_ym[2*N + 2 + e_map, :] += (c_alp @ Sig_a) @ B_m.T
            C_uN_ym = Cov_uN_Z[:, sel_m]
        else:
            L0_m = info_map[2]
            v_e = np.linalg.solve(L0_m, y_err.T)
            Sinv_ye = np.linalg.solve(L0_m.T, v_e)
            C_sn_ym = Cov_sn_Z[:, sel_m]
            C_uN_ym = Cov_uN_Z[:, sel_m]

        ens_err = s_prop - (C_sn_ym @ Sinv_ye).T
        uN_err = uN_prop - (C_uN_ym @ Sinv_ye).T
        ens_err -= ens_err.mean(axis=0, keepdims=True)
        uN_err -= uN_err.mean(axis=0, keepdims=True)

        tr_exact = max(float(np.trace(P_uN_mix)), 1e-12)
        tr_ens = max(float(np.mean(np.sum(uN_err ** 2, axis=1))), 1e-12)
        scale_u = math.sqrt(min(max(tr_exact / tr_ens, 0.25), 4.0))
        uN_err *= scale_u
        st["ens_err"] = ens_err
        uN_ens = (mu_uN_mix[None, :] + uN_err).reshape(S_eff, K, L)

    st["mu"] = mu_sn_mix
    st["P"] = P_sn_mix

    wave = np.einsum("ck,skl->scl", G, uN_ens)
    max_v = np.max(np.abs(wave), axis=(1, 2), keepdims=True)
    scale_clip = np.where(max_v > 14.99, 14.99 / np.maximum(max_v, 1e-12), 1.0)
    wave = wave * scale_clip
    return wave, clock_out, contact_out
'''


def build_variant(name: str, spatial_ext: str, encoder_ext: str):
    d = CTRL_ROOT / name / "eeg"
    d.mkdir(parents=True, exist_ok=True)
    for fname in ("__init__.py", "config.py", "layers.py", "views.py"):
        (d / fname).write_bytes((ENV_DIR / fname).read_bytes())
    (d / "spatial.py").write_text(SPATIAL_PREFIX + spatial_ext, encoding="utf-8")
    (d / "encoder.py").write_text(ENCODER_PREFIX + encoder_ext, encoding="utf-8")
    (d / "_blind_filter.py").write_text(BLIND_FILTER_PY, encoding="utf-8")


def main():
    build_variant("blind_bayes", GOOD_LEAD_FIELD, make_encoder_ext("bayes", S=32))
    build_variant("ctrl2_standalone_bypass", BYPASS_LEAD_FIELD, make_encoder_ext("bayes", S=32))
    build_variant("ctrl3_decoupled_nomem", GOOD_LEAD_FIELD, make_encoder_ext("no_memory", S=32))
    build_variant("ctrl4_strong_competent_map_mean", GOOD_LEAD_FIELD, make_encoder_ext("map_mean", S=1))
    build_variant("ctrl5_strong_competent_static_cap", GOOD_LEAD_FIELD, make_encoder_ext("static_cap", S=32))
    print("Built all 5 overlays in", CTRL_ROOT)


if __name__ == "__main__":
    main()
