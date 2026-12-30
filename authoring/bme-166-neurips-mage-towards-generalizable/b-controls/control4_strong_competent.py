"""Control 4: Strong Competent Baseline (genuinely competent robust PyTorch solver).

Represents the exact caliber of a strong, bug-free engineering solution:
- Exact preservation of observed finite samples.
- Exact 0.5-75 Hz bandlimit nullspace parameterization (118 DOF) with spectral prior init.
- Exact blockwise 5-tap binomial reflection smoothing filter.
- Direct differentiation through the real frozen MultiScalePatchEmbedding.
- Multi-stage optimization:
  Stage 1: Robust Cauchy / Huber loss over all scales & packets (both high- and low-prec)
           weighted by 1/sigma, using PyTorch L-BFGS to reject damaged packets.
  Stage 2: Iterative Reweighted Least Squares (IRLS) / soft Huber refinement using
           packet-norm Huber weights without exact combinatorial 2-of-11 hard-selection
           or float64 Gauss-Newton polish.
"""
import numpy as np
import torch


def _build_band_matrix():
    T = 800
    t = np.arange(T, dtype=np.float64)
    rows = [np.ones(T, dtype=np.float64) / np.sqrt(T)]
    for k in [1] + list(range(301, 400)):
        rows.append(np.sqrt(2.0 / T) * np.cos(2.0 * np.pi * k * t / T))
        rows.append(np.sqrt(2.0 / T) * np.sin(2.0 * np.pi * k * t / T))
    rows.append(((-1.0) ** t) / np.sqrt(T))
    B_out = np.stack(rows, axis=0)

    cols = []
    pen = []
    for k in range(2, 301):
        f = k * 0.25
        w = f ** 1.3
        cols.append(np.sqrt(2.0 / T) * np.cos(2.0 * np.pi * k * t / T))
        cols.append(np.sqrt(2.0 / T) * np.sin(2.0 * np.pi * k * t / T))
        pen.extend([w * w, w * w])
    U_in = np.stack(cols, axis=1)
    return B_out, U_in, np.array(pen, dtype=np.float64)


_CACHE = {}


def _smooth_torch(x_1d: torch.Tensor) -> torch.Tensor:
    xb = x_1d.view(4, 200)
    padded = torch.cat([xb[:, 1:2], xb[:, 0:1], xb, xb[:, 199:200], xb[:, 198:199]], dim=-1)
    f = (
        padded[:, 0:200]
        + 4.0 * padded[:, 1:201]
        + 6.0 * padded[:, 2:202]
        + 4.0 * padded[:, 3:203]
        + padded[:, 4:204]
    ) / 16.0
    return f.reshape(800)


def recover_impl(self, received, indices, side, sigma):
    if "B_out" not in _CACHE:
        _CACHE["B_out"], _CACHE["U_in"], _CACHE["pen"] = _build_band_matrix()
    B_out = _CACHE["B_out"]
    U_in = _CACHE["U_in"]
    pen = _CACHE["pen"]

    B, C, T = received.shape
    out = np.empty_like(received, dtype=np.float32)

    idx_t = [torch.from_numpy(np.asarray(idx, dtype=np.int64)) for idx in indices]
    sig_t = [torch.from_numpy(np.asarray(s, dtype=np.float32)) for s in sigma]
    scale_embs = [self.scale_embeds[g].detach() for g in range(3)]
    chan_embs = self.channel_embeds.detach()

    for b in range(B):
        for c in range(C):
            y_obs = received[b, c].astype(np.float64)
            miss = np.isnan(y_obs)
            obs = ~miss

            # 1. Strong bandlimited 1/f spectral initialization
            Uo = U_in[obs]
            coef = np.linalg.solve(Uo.T @ Uo + np.diag(1e-4 * pen), Uo.T @ y_obs[obs])
            x_init = U_in @ coef
            x_init[obs] = y_obs[obs]

            # Exact nullspace of out-of-band constraints on missing samples
            Bm = B_out[:, miss]
            U_s, S_s, Vt = np.linalg.svd(Bm, full_matrices=True)
            # Project x_init onto exact bandlimited hyperplane B_out @ x = 0
            resid_out = -(B_out @ x_init)
            dx_proj = Vt[:202].T @ ((S_s / (S_s ** 2 + 1e-10)) * (U_s.T @ resid_out))
            x_base = x_init.copy()
            x_base[miss] += dx_proj
            x_base[obs] = y_obs[obs]
            N_null = Vt[202:].T  # [320, 118]

            x_base_t = torch.from_numpy(x_base.astype(np.float32))
            miss_idx_t = torch.from_numpy(np.nonzero(miss)[0].astype(np.int64))
            N_null_t = torch.from_numpy(N_null.astype(np.float32))

            targets = [
                torch.from_numpy(side[g][b, c].copy()) - scale_embs[g][idx_t[g]] - chan_embs[c, idx_t[g]]
                for g in range(3)
            ]

            z = torch.zeros(N_null.shape[1], dtype=torch.float32, requires_grad=True)

            # Stage 1: Cauchy robust loss on all packets (unweighted feature scale to find basin)
            opt1 = torch.optim.LBFGS([z], lr=0.8, max_iter=25, line_search_fn="strong_wolfe")

            def closure1():
                opt1.zero_grad()
                x_full = x_base_t.clone()
                x_full[miss_idx_t] = x_base_t[miss_idx_t] + N_null_t @ z
                f_full = _smooth_torch(x_full)
                loss = 0.0
                for g, p in enumerate((50, 100, 200)):
                    emb = self.patch_embedding_list[g]
                    N_g = T // p
                    pred = emb(f_full.view(1, 1, N_g, p))[0, 0][:, idx_t[g]]
                    diff = pred - targets[g]
                    # Packet-level Cauchy robust loss at coarse scale delta=0.015
                    pk_err2 = diff.view(N_g, -1, 4).pow(2).sum(dim=-1)
                    loss = loss + torch.sum(torch.log1p(pk_err2 / (0.015 ** 2)))
                loss = loss + 1e-3 * torch.sum(z * z)
                loss.backward()
                return loss

            opt1.step(closure1)

            # Stage 2: Tighter Huber / Cauchy robust optimization weighted by 1/sigma
            opt2 = torch.optim.LBFGS([z], lr=0.8, max_iter=35, line_search_fn="strong_wolfe")

            def closure2():
                opt2.zero_grad()
                x_full = x_base_t.clone()
                x_full[miss_idx_t] = x_base_t[miss_idx_t] + N_null_t @ z
                f_full = _smooth_torch(x_full)
                loss = 0.0
                for g, p in enumerate((50, 100, 200)):
                    emb = self.patch_embedding_list[g]
                    N_g = T // p
                    pred = emb(f_full.view(1, 1, N_g, p))[0, 0][:, idx_t[g]]
                    u = (pred - targets[g]) / sig_t[g]
                    # Packet-level robust Cauchy loss (c = 3.5 sigma)
                    pk_u2 = u.view(N_g, -1, 4).pow(2).sum(dim=-1)
                    loss = loss + torch.sum(torch.log1p(pk_u2 / (3.5 ** 2)))
                loss.backward()
                return loss

            opt2.step(closure2)

            with torch.no_grad():
                x_rec = x_base_t.clone()
                x_rec[miss_idx_t] = x_base_t[miss_idx_t] + N_null_t @ z
                rec = np.clip(x_rec.numpy().astype(np.float32), -12.0, 12.0)
                rec[obs] = received[b, c, obs]
                out[b, c] = rec
    return out
