"""Control 4: Strong competent classical baseline (gpt-6.2-sol medium caliber).

Implements the complete physical forward model:
- Exact 0.5-75 Hz band-limited affine subspace parameterization per lead
- [1,4,6,4,1]/16 smoothing, per-lead/block (d, a) skew & loading
- Shared active reference R = 0.68 * tanh(C / 0.8) across all 19 leads
- Persistent states H (4-16 Hz differential) and G (nonlinear compressor)
- Unreported circular buffer shift s in 0..10 identification per lead & block
  by trimmed packet residual over all 11 shifts (dropping top 2 damaged packets)
- Robust packet outlier rejection (drop 2 damaged HP packets + Huber LP packets)
- Two-stage alternating PyTorch L-BFGS optimization over (z, d, a) in float32
  with active reference R re-estimation and exact unit-energy projection.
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

_REGIME_BOUNDS = {
    (36, 40, 32): (0.135, 0.120),
    (40, 40, 44): (0.200, 0.085),
    (32, 36, 40): (0.090, 0.175),
    (40, 32, 36): (0.165, 0.145),
}


def _hp_slots(b: int):
    slots = [(0, 4 * b + k, 0) for k in range(4)]
    slots += [(1, 2 * b, 0), (1, 2 * b, 4), (1, 2 * b + 1, 0), (1, 2 * b + 1, 4)]
    slots += [(2, b, 0), (2, b, 4), (2, b, 8)]
    return slots


_ALL_SLOTS = [_hp_slots(b) for b in range(4)]


def _compute_U_V_R_F(x_t: torch.Tensor, d_t: torch.Tensor, a_t: torch.Tensor,
                     H_t: torch.Tensor, G_t: torch.Tensor):
    xb = x_t.view(19 * 4, 1, 200)
    pad_l = torch.cat([xb[:, :, 1:2], xb[:, :, 0:1]], dim=-1)
    pad_r = torch.cat([xb[:, :, 199:200], xb[:, :, 198:199]], dim=-1)
    xp = torch.cat([pad_l, xb, pad_r], dim=-1)
    U = F_nn.conv1d(xp, _SMOOTH_K).view(19, 4, 200)

    U_l = torch.cat([U[:, :, :1], U[:, :, :-1]], dim=-1)
    U_r = torch.cat([U[:, :, 1:], U[:, :, -1:]], dim=-1)
    V = U + d_t.unsqueeze(-1) * 0.5 * (U_r - U_l) + a_t.unsqueeze(-1) * (U_r + U_l - 2.45 * U)

    mean_V = V.mean(dim=0)
    sp = torch.fft.rfft(mean_V, dim=-1)
    sp[:, :7] = 0
    sp[:, 15:] = 0
    C = torch.fft.irfft(sp, n=200, dim=-1)
    R = 0.68 * torch.tanh(C / 0.8)

    W = V - (0.90 + a_t.unsqueeze(-1)) * R.unsqueeze(0) - H_t
    q = 0.55 + G_t
    F_sig = (torch.asinh(q.unsqueeze(-1) * W) / q.unsqueeze(-1)).reshape(1, 19, 800)
    return V, F_sig


def _detect_shifts_and_inliers(pred_feats, side_np, idx_np):
    """For each lead c and block b, find shift s in 0..10 minimizing trimmed (9 of 11) packet L1 error."""
    shifts = np.zeros((19, 4), dtype=np.int64)
    hp_inlier = np.ones((19, 4, 11), dtype=bool)
    pred_sel = [pred_feats[g].detach().numpy()[0][:, :, idx_np[g]] for g in range(3)]

    for c in range(19):
        for b in range(4):
            slots = _ALL_SLOTS[b]
            p_pkts = np.stack([pred_sel[g][c, pj, w0:w0 + 4] for (g, pj, w0) in slots], axis=0)  # [11, 4]
            s_pkts = np.stack([side_np[g][0, c, pj, w0:w0 + 4] for (g, pj, w0) in slots], axis=0)  # [11, 4]

            best_s = 0
            best_score = 1e30
            best_errs = None
            for s in range(11):
                # Logical packet i went to received slot (i + s) % 11
                recv_aligned = np.roll(s_pkts, -s, axis=0)
                pkt_err = np.mean(np.abs(p_pkts - recv_aligned), axis=-1)  # [11]
                # Drop 2 worst packets (damaged)
                order = np.argsort(pkt_err)
                score = float(np.sum(pkt_err[order[:9]]))
                if score < best_score:
                    best_score = score
                    best_s = s
                    best_errs = pkt_err

            shifts[c, b] = best_s
            bad2 = np.argsort(best_errs)[-2:]
            hp_inlier[c, b, bad2] = False

    return shifts, hp_inlier


def _unroll_hp_side(side_np, shifts):
    """Return unshifted copy of side_np where high-precision slots are restored to logical positions."""
    out = [s.copy() for s in side_np]
    for c in range(19):
        for b in range(4):
            s = int(shifts[c, b])
            slots = _ALL_SLOTS[b]
            recv_pkts = [side_np[g][0, c, pj, w0:w0 + 4] for (g, pj, w0) in slots]
            for i in range(11):
                g, pj, w0 = slots[i]
                out[g][0, c, pj, w0:w0 + 4] = recv_pkts[(i + s) % 11]
    return out


def _project_unit_energy(y_in: np.ndarray, obs_mask: np.ndarray, received: np.ndarray) -> np.ndarray:
    out = y_in.astype(np.float32).copy()
    out[obs_mask] = received[obs_mask]
    for c in range(19):
        obs = obs_mask[0, c]
        miss = ~obs
        for _ in range(5):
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
    # Initialize per-instrument persistent states H and G on first call
    if not hasattr(self, "_ctrl4_H"):
        self._ctrl4_H = np.zeros((1, 19, 800), dtype=np.float64)
        self._ctrl4_G = np.zeros((19, 4), dtype=np.float64)
        self._ctrl4_d = np.zeros((19, 4), dtype=np.float64)
        self._ctrl4_a = np.zeros((19, 4), dtype=np.float64)
        self._ctrl4_ep = 0

    widths = tuple(int(i.shape[0]) for i in indices)
    d_max, a_max = _REGIME_BOUNDS.get(widths, (0.20, 0.175))
    obs_mask = np.isfinite(received)

    # Exact 0.5-75 Hz band-limited affine subspace per lead
    x_init = np.zeros((1, 19, 800), dtype=np.float64)
    x_init[obs_mask] = received[obs_mask].astype(np.float64)
    bases = []
    miss_idxs = []
    x0_miss_list = []
    for c in range(19):
        obs = obs_mask[0, c]
        miss = ~obs
        miss_idxs.append(np.flatnonzero(miss))
        rhs = -(_B_MAT[:, obs] @ x_init[0, c, obs])
        A = _B_MAT[:, miss]
        U, S, Vt = np.linalg.svd(A, full_matrices=True)
        s_inv = np.where(S > 1e-6, 1.0 / S, 0.0)
        x0_m = np.clip(Vt[:len(S)].T @ (s_inv * (U.T @ rhs)), -10.0, 10.0)
        x_init[0, c, miss] = x0_m
        x0_miss_list.append(torch.from_numpy(x0_m.astype(np.float32)))
        bases.append(torch.from_numpy(Vt[len(S):].T.astype(np.float32)))  # [320, 118]

    base_x = torch.from_numpy(x_init.astype(np.float32))
    H_t = torch.from_numpy(self._ctrl4_H[0].reshape(19, 4, 200).astype(np.float32))
    G_t = torch.from_numpy(self._ctrl4_G.astype(np.float32))
    idx_t = [torch.from_numpy(i.copy()) for i in indices]
    side_lp_t = [torch.from_numpy(s.copy()) for s in side]
    hp_cut = (4, 8, 12)

    # Warm-start (d, a) from prior epoch except at period resets 0, 4, 8
    if self._ctrl4_ep in (0, 4, 8):
        d_init = np.zeros((19, 4), dtype=np.float32)
        a_init = np.full((19, 4), 0.5 * a_max, dtype=np.float32)
    else:
        d_init = (0.70 * self._ctrl4_d).astype(np.float32)
        a_init = (0.70 * self._ctrl4_a + 0.15 * a_max).astype(np.float32)

    z = torch.zeros((19, 118), dtype=torch.float32, requires_grad=True)
    d_p = torch.tensor(d_init, dtype=torch.float32, requires_grad=True)
    a_p = torch.tensor(a_init, dtype=torch.float32, requires_grad=True)

    # Stage 1: Coarse fit using low-precision packets (unshifted) with Huber loss
    opt1 = torch.optim.LBFGS([z, d_p, a_p], lr=1.0, max_iter=20, history_size=12, line_search_fn="strong_wolfe")

    def closure1():
        opt1.zero_grad()
        x_cur = base_x.clone()
        for c in range(19):
            x_cur[0, c, miss_idxs[c]] = x0_miss_list[c] + (bases[c] @ z[c])
        d_c = torch.clamp(d_p, -d_max, d_max)
        a_c = torch.clamp(a_p, 0.0, a_max)
        _, F_sig = _compute_U_V_R_F(x_cur, d_c, a_c, H_t, G_t)
        feats = self(F_sig)
        loss = torch.tensor(0.0, dtype=torch.float32)
        for g in range(3):
            pred_lp = feats[g][..., idx_t[g]][..., hp_cut[g]:]
            targ_lp = side_lp_t[g][..., hp_cut[g]:]
            loss = loss + F_nn.huber_loss(pred_lp, targ_lp, delta=0.015, reduction="mean")
        loss.backward()
        return loss

    opt1.step(closure1)

    # Stage 2 & 3: Identify circular buffer shift s & top-2 damaged HP packets, refine with L-BFGS
    for refine_round in range(2):
        with torch.no_grad():
            d_p.clamp_(-d_max, d_max)
            a_p.clamp_(0.0, a_max)
            x_cur = base_x.clone()
            for c in range(19):
                x_cur[0, c, miss_idxs[c]] = x0_miss_list[c] + (bases[c] @ z[c])
            _, F_sig = _compute_U_V_R_F(x_cur, d_p, a_p, H_t, G_t)
            pred_feats = self(F_sig)

        shifts, hp_inlier = _detect_shifts_and_inliers(pred_feats, side, indices)
        side_unrolled = _unroll_hp_side(side, shifts)
        side_u_t = [torch.from_numpy(s) for s in side_unrolled]

        # Build HP inlier masks per scale [1, 19, n_patches, hp_cut]
        hp_masks = [torch.zeros((1, 19, side[g].shape[2], hp_cut[g]), dtype=torch.float32) for g in range(3)]
        for c in range(19):
            for b in range(4):
                for u, (g, pj, w0) in enumerate(_ALL_SLOTS[b]):
                    if hp_inlier[c, b, u]:
                        hp_masks[g][0, c, pj, w0:w0 + 4] = 1.0

        hp_weight = 200.0 if refine_round == 0 else 2000.0
        opt2 = torch.optim.LBFGS([z, d_p, a_p], lr=1.0, max_iter=25, history_size=15, line_search_fn="strong_wolfe")

        def closure2():
            opt2.zero_grad()
            x_cur = base_x.clone()
            for c in range(19):
                x_cur[0, c, miss_idxs[c]] = x0_miss_list[c] + (bases[c] @ z[c])
            d_c = torch.clamp(d_p, -d_max, d_max)
            a_c = torch.clamp(a_p, 0.0, a_max)
            _, F_sig = _compute_U_V_R_F(x_cur, d_c, a_c, H_t, G_t)
            feats = self(F_sig)
            loss = torch.tensor(0.0, dtype=torch.float32)
            for g in range(3):
                pred_all = feats[g][..., idx_t[g]]
                # High-precision inlier loss
                hp_diff = (pred_all[..., :hp_cut[g]] - side_u_t[g][..., :hp_cut[g]]) * hp_masks[g]
                loss = loss + hp_weight * torch.mean(hp_diff * hp_diff)
                # Low-precision Huber loss
                lp_diff = pred_all[..., hp_cut[g]:] - side_u_t[g][..., hp_cut[g]:]
                loss = loss + F_nn.huber_loss(lp_diff, torch.zeros_like(lp_diff), delta=0.015, reduction="mean")
            loss.backward()
            return loss

        opt2.step(closure2)

    with torch.no_grad():
        d_p.clamp_(-d_max, d_max)
        a_p.clamp_(0.0, a_max)
        x_fin = base_x.clone()
        for c in range(19):
            x_fin[0, c, miss_idxs[c]] = x0_miss_list[c] + (bases[c] @ z[c])
        y_np = _project_unit_energy(x_fin.numpy(), obs_mask, received)

        # Update persistent states H and G from recovered y_np and estimated (d, a)
        d_est = d_p.numpy().astype(np.float64)
        a_est = a_p.numpy().astype(np.float64)
        y64 = y_np.astype(np.float64)
        x_diff = y64 - np.mean(y64, axis=1, keepdims=True)
        sp = np.fft.rfft(x_diff, axis=-1)
        sp[:, :, :16] = 0.0
        sp[:, :, 65:] = 0.0
        P_val = np.fft.irfft(sp, n=800, axis=-1)
        self._ctrl4_H = 0.62 * self._ctrl4_H + 0.19 * P_val

        V_t, _ = _compute_U_V_R_F(torch.from_numpy(y_np), d_p, a_p, H_t, G_t)
        V64 = V_t.numpy().astype(np.float64)
        self._ctrl4_G = 0.70 * self._ctrl4_G + 0.30 * np.mean((V64 * V64) / (1.0 + V64 * V64), axis=-1)
        self._ctrl4_d = d_est
        self._ctrl4_a = a_est
        self._ctrl4_ep += 1

    return y_np
