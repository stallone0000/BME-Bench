"""Control 4b: Stronger Competent Baseline — Gauss-Newton IRLS (Huber/Cauchy) in float64.

A very capable engineer's Gauss-Newton IRLS implementation:
- Exact 0.5-75 Hz bandlimit nullspace (118 DOF) with 1/f spectral initialization.
- Exact blockwise 5-tap reflection filter H in float64.
- Exact Jacobian of frozen MultiScalePatchEmbedding wrt missing samples via torch.func.jacrev.
- Iterative Reweighted Levenberg-Marquardt / Gauss-Newton using Huber/Tukey weights on
  individual words (ignoring packet structure and without hard 2-of-11 block selection).
"""
import numpy as np
import torch


def _build_mats():
    T = 800
    t = np.arange(T, dtype=np.float64)
    rows = [np.ones(T, dtype=np.float64) / np.sqrt(T)]
    for k in [1] + list(range(301, 400)):
        rows.append(np.sqrt(2.0 / T) * np.cos(2.0 * np.pi * k * t / T))
        rows.append(np.sqrt(2.0 / T) * np.sin(2.0 * np.pi * k * t / T))
    rows.append(((-1.0) ** t) / np.sqrt(T))
    B_out = np.stack(rows, axis=0)

    cols, pen = [], []
    for k in range(2, 301):
        w = (k * 0.25) ** 1.3
        cols.append(np.sqrt(2.0 / T) * np.cos(2.0 * np.pi * k * t / T))
        cols.append(np.sqrt(2.0 / T) * np.sin(2.0 * np.pi * k * t / T))
        pen.extend([w * w, w * w])
    U_in = np.stack(cols, axis=1)

    H_blk = np.zeros((200, 200), dtype=np.float64)
    w5 = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    for i in range(200):
        for d, wd in zip((-2, -1, 0, 1, 2), w5):
            idx = i + d
            if idx < 0:
                idx = -1 - idx
            elif idx >= 200:
                idx = 399 - idx
            H_blk[i, idx] += wd
    H = np.kron(np.eye(4), H_blk)
    return B_out, U_in, np.array(pen, dtype=np.float64), H


_CACHE = {}


def _patch_val_and_jac(emb, f_blocks: torch.Tensor, sel_idx: torch.Tensor):
    """Compute value [N_g, K_g] and Jacobian [N_g, K_g, p_g] for one scale."""
    N_g, p_g = f_blocks.shape
    def single_patch(xp):
        # xp: [p_g] -> [K_g]
        x_t = xp.view(1, 1, p_g)
        x_t = emb.temporal_conv(x_t)
        x_t = emb.to_dmodel(x_t).view(-1)
        if emb.use_spectral:
            spec = torch.abs(torch.fft.rfft(xp, dim=-1, norm="forward"))
            x_t = x_t + emb.spectral_proj(spec)
        return x_t[sel_idx]

    vals = torch.vmap(single_patch)(f_blocks)
    jacs = torch.vmap(torch.func.jacrev(single_patch))(f_blocks)
    return vals.detach().numpy().astype(np.float64), jacs.detach().numpy().astype(np.float64)


def recover_impl(self, received, indices, side, sigma):
    if "B_out" not in _CACHE:
        _CACHE["B_out"], _CACHE["U_in"], _CACHE["pen"], _CACHE["H"] = _build_mats()
    B_out, U_in, pen, H = _CACHE["B_out"], _CACHE["U_in"], _CACHE["pen"], _CACHE["H"]

    B, C, T = received.shape
    out = np.empty_like(received, dtype=np.float32)

    idx_t = [torch.from_numpy(np.asarray(idx, dtype=np.int64)) for idx in indices]
    # Only use high-precision words + low-precision words with Huber IRLS
    hi_counts = (4, 8, 12)
    scale_embs = [self.scale_embeds[g].detach().numpy().astype(np.float64) for g in range(3)]
    chan_embs = self.channel_embeds.detach().numpy().astype(np.float64)

    for b in range(B):
        for c in range(C):
            y_obs = received[b, c].astype(np.float64)
            miss = np.isnan(y_obs)
            obs = ~miss

            Uo = U_in[obs]
            coef = np.linalg.solve(Uo.T @ Uo + np.diag(1e-4 * pen), Uo.T @ y_obs[obs])
            x = U_in @ coef
            x[obs] = y_obs[obs]

            Bm = B_out[:, miss]
            U_s, S_s, Vt = np.linalg.svd(Bm, full_matrices=True)
            dx_proj = Vt[:202].T @ ((S_s / (S_s ** 2 + 1e-12)) * (U_s.T @ (-(B_out @ x))))
            x[miss] += dx_proj
            x[obs] = y_obs[obs]
            N_null = Vt[202:].T  # [320, 118]
            HN = H[:, miss] @ N_null  # [800, 118]

            targets_hi = [
                side[g][b, c, :, : hi_counts[g]].astype(np.float64)
                - scale_embs[g][indices[g][: hi_counts[g]]]
                - chan_embs[c, indices[g][: hi_counts[g]]]
                for g in range(3)
            ]
            sig_hi = [sigma[g][: hi_counts[g]].astype(np.float64) for g in range(3)]

            # 8 iterations of word-level Huber IRLS Gauss-Newton on high-precision words
            # (classic strong baseline: uses exact Jacobian + nullspace + IRLS, but lacks
            # coarse low-prec basin finding and exact 2-of-11 packet combinatorial pruning)
            for it in range(8):
                f = (H @ x).astype(np.float32)
                f_t = torch.from_numpy(f)
                res_all = []
                J_all = []
                sig_all = []
                for g, p in enumerate((50, 100, 200)):
                    N_g = T // p
                    vals, jacs = _patch_val_and_jac(self.patch_embedding_list[g], f_t.view(N_g, p), idx_t[g][: hi_counts[g]])
                    r_g = (targets_hi[g] - vals).reshape(-1)
                    # Build Jacobian wrt z [N_g * hi, 118]
                    J_g = np.empty((N_g, hi_counts[g], N_null.shape[1]), dtype=np.float64)
                    for j in range(N_g):
                        J_g[j] = jacs[j] @ HN[j * p : (j + 1) * p]
                    res_all.append(r_g)
                    J_all.append(J_g.reshape(-1, N_null.shape[1]))
                    sig_all.append(np.tile(sig_hi[g], N_g))

                r_vec = np.concatenate(res_all)
                J_mat = np.vstack(J_all)
                s_vec = np.concatenate(sig_all)

                # Word-level Huber IRLS weight (scale adapts from 0.02 down to 3*sigma)
                delta = 0.02 if it < 3 else (0.002 if it < 5 else 3.0 * s_vec)
                abs_r = np.abs(r_vec)
                w_rob = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))
                w_tot = w_rob / (s_vec ** 2)
                JW = J_mat.T * w_tot[None, :]
                lam = 1e-2 if it < 3 else 1e-5
                A = JW @ J_mat + lam * np.mean(np.diag(JW @ J_mat)) * np.eye(N_null.shape[1])
                rhs = JW @ r_vec
                dz = np.linalg.solve(A, rhs)
                step = 0.7 if it < 3 else 1.0
                x[miss] += step * (N_null @ dz)
                x[obs] = y_obs[obs]

            rec = np.clip(x.astype(np.float32), -12.0, 12.0)
            rec[obs] = received[b, c, obs]
            out[b, c] = rec
    return out
