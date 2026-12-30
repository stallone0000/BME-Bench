"""Control 3: Decoupled / static solver using MultiScalePatchEmbedding but ignoring
(d, a) skew/loading, persistent states H & G, and circular buffer shift s.

Uses the exact 0.5-75 Hz band-limited subspace and optimizes MultiScalePatchEmbedding(F)
against side with Huber loss assuming d=0, a=0, H=0, G=0, s=0.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F_nn


def _build_bandlimit_matrix() -> np.ndarray:
    n = 800
    t = np.arange(n, dtype=np.float64)
    rows = [np.ones(n, dtype=np.float64) / np.sqrt(n)]
    ang1 = 2.0 * np.pi * t / n
    rows.append(np.sqrt(2.0 / n) * np.cos(ang1))
    rows.append(np.sqrt(2.0 / n) * np.sin(ang1))
    for k in range(301, 400):
        ang = 2.0 * np.pi * k * t / n
        rows.append(np.sqrt(2.0 / n) * np.cos(ang))
        rows.append(np.sqrt(2.0 / n) * np.sin(ang))
    rows.append(((-1.0) ** t) / np.sqrt(n))
    return np.stack(rows, axis=0)


_B_MAT = _build_bandlimit_matrix()
_SMOOTH_K = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float32).view(1, 1, 5) / 16.0


def _static_forward_F(x_t: torch.Tensor) -> torch.Tensor:
    """Static d=0, a=0, H=0, G=0 forward transform matching smoke.py."""
    xb = x_t.view(19 * 4, 1, 200)
    # Endpoint repetition reflection: -2->1, -1->0, 200->199, 201->198
    pad_l = torch.cat([xb[:, :, 1:2], xb[:, :, 0:1]], dim=-1)
    pad_r = torch.cat([xb[:, :, 199:200], xb[:, :, 198:199]], dim=-1)
    xp = torch.cat([pad_l, xb, pad_r], dim=-1)
    U = F_nn.conv1d(xp, _SMOOTH_K).view(19, 4, 200)
    mean_u = U.mean(dim=0)
    sp = torch.fft.rfft(mean_u, dim=-1)
    sp[:, :7] = 0
    sp[:, 15:] = 0
    C = torch.fft.irfft(sp, n=200, dim=-1)
    R = 0.68 * torch.tanh(C / 0.8)
    W = U - 0.90 * R.unsqueeze(0)
    F_sig = torch.asinh(0.55 * W) / 0.55
    return F_sig.reshape(1, 19, 800)


def _project_unit_energy(y_in: np.ndarray, obs_mask: np.ndarray, received: np.ndarray) -> np.ndarray:
    out = y_in.astype(np.float32).copy()
    out[obs_mask] = received[obs_mask]
    for c in range(19):
        obs = obs_mask[0, c]
        miss = ~obs
        for _ in range(4):
            e_cur = float(np.sum(out[0, c].astype(np.float64) ** 2))
            if abs(e_cur / 800.0 - 1.0) <= 1e-7:
                break
            e_obs = float(np.sum(out[0, c, obs].astype(np.float64) ** 2))
            e_miss = float(np.sum(out[0, c, miss].astype(np.float64) ** 2))
            scale = np.sqrt(max(800.0 - e_obs, 1e-12) / max(e_miss, 1e-12))
            out[0, c, miss] = np.clip(out[0, c, miss].astype(np.float64) * scale, -11.95, 11.95).astype(np.float32)
    out[obs_mask] = received[obs_mask]
    return out


def recover_impl(self, received, indices, side, sigma):
    obs_mask = np.isfinite(received)
    x_init = np.zeros((1, 19, 800), dtype=np.float64)
    x_init[obs_mask] = received[obs_mask].astype(np.float64)

    # Band-limited init + nullspace basis per lead
    bases = []
    miss_idxs = []
    x0_miss_list = []
    for c in range(19):
        obs = obs_mask[0, c]
        miss = ~obs
        m_idx = np.flatnonzero(miss)
        miss_idxs.append(m_idx)
        rhs = -(_B_MAT[:, obs] @ x_init[0, c, obs])
        A = _B_MAT[:, miss]  # [202, 320]
        U, S, Vt = np.linalg.svd(A, full_matrices=True)
        # Keep directions with small singular value as nullspace + damped solution
        s_inv = np.where(S > 1e-6, 1.0 / S, 0.0)
        x0_m = Vt[:len(S)].T @ (s_inv * (U.T @ rhs))
        x0_m = np.clip(x0_m, -10.0, 10.0)
        x_init[0, c, miss] = x0_m
        x0_miss_list.append(torch.from_numpy(x0_m.astype(np.float32)))
        # Nullspace columns: 320 - 202 = 118
        bases.append(torch.from_numpy(Vt[len(S):].T.astype(np.float32)))  # [320, 118]

    base_x = torch.from_numpy(x_init.astype(np.float32))
    side_t = [torch.from_numpy(s.copy()) for s in side]
    idx_t = [torch.from_numpy(i.copy()) for i in indices]
    # Static assumption: use only low-precision packets (or Huber across all assuming s=0)
    hp_cut = (4, 8, 12)

    z = torch.zeros((19, 118), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([z], lr=1.0, max_iter=15, history_size=10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        x_cur = base_x.clone()
        for c in range(19):
            delta = bases[c] @ z[c]
            x_cur[0, c, miss_idxs[c]] = x0_miss_list[c] + delta
        F_sig = _static_forward_F(x_cur)
        feats = self(F_sig)
        loss = torch.tensor(0.0, dtype=torch.float32)
        for g in range(3):
            pred = feats[g][..., idx_t[g]]
            # Static solver ignores shift & uses Huber on low-precision + naive high-precision
            diff = pred[..., hp_cut[g]:] - side_t[g][..., hp_cut[g]:]
            loss = loss + F_nn.huber_loss(diff, torch.zeros_like(diff), delta=0.02, reduction="mean")
        loss.backward()
        return loss

    opt.step(closure)

    with torch.no_grad():
        x_fin = base_x.clone()
        for c in range(19):
            x_fin[0, c, miss_idxs[c]] = x0_miss_list[c] + (bases[c] @ z[c])
        y_np = x_fin.numpy()

    return _project_unit_energy(y_np, obs_mask, received)
