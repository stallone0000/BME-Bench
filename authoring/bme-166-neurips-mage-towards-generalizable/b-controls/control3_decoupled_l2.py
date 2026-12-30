"""Control 3: Decoupled / Naive L2 neural inversion (ignores packet damage).

Uses exact bandlimit nullspace + exact 5-tap filter + frozen MultiScalePatchEmbedding,
minimizing standard 1/sigma^2 weighted L2 loss via L-BFGS without outlier/damage rejection.
"""
import numpy as np
import torch


def _build_band_and_filter():
    T = 800
    t = np.arange(T, dtype=np.float64)
    rows = [np.ones(T, dtype=np.float64) / np.sqrt(T)]
    for k in [1] + list(range(301, 400)):
        rows.append(np.sqrt(2.0 / T) * np.cos(2.0 * np.pi * k * t / T))
        rows.append(np.sqrt(2.0 / T) * np.sin(2.0 * np.pi * k * t / T))
    rows.append(((-1.0) ** t) / np.sqrt(T))
    B_out = np.stack(rows, axis=0)  # [202, 800]

    H_blk = np.zeros((200, 200), dtype=np.float64)
    w = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    for i in range(200):
        for d, wd in zip((-2, -1, 0, 1, 2), w):
            idx = i + d
            if idx < 0:
                idx = -1 - idx
            elif idx >= 200:
                idx = 399 - idx
            H_blk[i, idx] += wd
    H = np.kron(np.eye(4), H_blk)
    return B_out, H


_CACHE = {}


def _smooth_torch(x_1d: torch.Tensor) -> torch.Tensor:
    # x_1d: [800] -> [4, 200]
    xb = x_1d.view(4, 200)
    padded = torch.cat([xb[:, 1:2], xb[:, 0:1], xb, xb[:, 199:200], xb[:, 198:199]], dim=-1)
    f = (padded[:, 0:200] + 4.0 * padded[:, 1:201] + 6.0 * padded[:, 2:202] + 4.0 * padded[:, 3:203] + padded[:, 4:204]) / 16.0
    return f.reshape(800)


def recover_impl(self, received, indices, side, sigma):
    if "B_out" not in _CACHE:
        _CACHE["B_out"], _CACHE["H"] = _build_band_and_filter()
    B_out = _CACHE["B_out"]

    B, C, T = received.shape
    out = np.empty_like(received, dtype=np.float32)

    idx_t = [torch.from_numpy(np.asarray(idx, dtype=np.int64)) for idx in indices]
    inv_sig_t = [torch.from_numpy((1.0 / np.asarray(s, dtype=np.float64)).astype(np.float32)) for s in sigma]
    scale_embs = [self.scale_embeds[g].detach() for g in range(3)]
    chan_embs = self.channel_embeds.detach()

    for b in range(B):
        for c in range(C):
            y_obs = received[b, c].astype(np.float64)
            miss = np.isnan(y_obs)
            obs = ~miss

            # Bandlimited linear init + nullspace
            Bm = B_out[:, miss]
            rhs = -(B_out[:, obs] @ y_obs[obs])
            U_s, S_s, Vt = np.linalg.svd(Bm, full_matrices=True)
            # Minimum-norm particular solution (damped)
            x0_m = Vt[:202].T @ ((S_s / (S_s ** 2 + 1e-6)) * (U_s.T @ rhs))
            N_null = Vt[202:].T  # [320, 118]

            x_base = np.zeros(T, dtype=np.float32)
            x_base[obs] = received[b, c, obs]
            x_base[miss] = x0_m.astype(np.float32)

            x_base_t = torch.from_numpy(x_base)
            miss_idx_t = torch.from_numpy(np.nonzero(miss)[0].astype(np.int64))
            N_null_t = torch.from_numpy(N_null.astype(np.float32))

            targets = [
                torch.from_numpy(side[g][b, c].copy()) - scale_embs[g][idx_t[g]] - chan_embs[c, idx_t[g]]
                for g in range(3)
            ]

            z = torch.zeros(N_null.shape[1], dtype=torch.float32, requires_grad=True)
            opt = torch.optim.LBFGS([z], lr=0.8, max_iter=15, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                x_full = x_base_t.clone()
                x_full[miss_idx_t] = x_base_t[miss_idx_t] + N_null_t @ z
                f_full = _smooth_torch(x_full)
                loss = 0.0
                for g, p in enumerate((50, 100, 200)):
                    emb = self.patch_embedding_list[g]
                    N_g = T // p
                    pred = emb(f_full.view(1, 1, N_g, p))[0, 0][:, idx_t[g]]
                    res = (pred - targets[g]) * inv_sig_t[g]
                    # Naive L2 (ignores packet damage!)
                    loss = loss + torch.mean(res * res)
                loss = loss + 1e-4 * torch.mean(z * z)
                loss.backward()
                return loss

            opt.step(closure)
            with torch.no_grad():
                x_rec = x_base_t.clone()
                x_rec[miss_idx_t] = x_base_t[miss_idx_t] + N_null_t @ z
                rec = np.clip(x_rec.numpy().astype(np.float32), -12.0, 12.0)
                rec[obs] = received[b, c, obs]
                out[b, c] = rec
    return out
