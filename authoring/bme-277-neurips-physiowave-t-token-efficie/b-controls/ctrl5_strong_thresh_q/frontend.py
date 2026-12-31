"""Channel-major EEG route operators."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import pywt
import numpy as np


def apply_patch_mask_to_signal(x: torch.Tensor, mask: torch.Tensor, patch_t: int, fill_value: float=0.0) -> torch.Tensor:
    B, C, T = x.shape
    n_patches = T // patch_t
    if n_patches * patch_t != T:
        raise ValueError(f'T={T} is not a whole number of {patch_t}-wide patches')
    if mask.shape != (B, C * n_patches):
        raise ValueError(f'mask {tuple(mask.shape)} does not match [B, C*P] = [{B}, {C * n_patches}]')
    patches = x.reshape(B, C, n_patches, patch_t)
    keep = ~mask.reshape(B, C, n_patches, 1)
    if fill_value == 0.0:
        out = patches * keep.to(patches.dtype)
    else:
        out = torch.where(keep, patches, torch.as_tensor(fill_value, dtype=patches.dtype, device=patches.device))
    return out.reshape(B, C, T)

def patchify(spec, patch_t):
    B, C, T = spec.shape
    P = T // patch_t
    return spec.reshape(B, C, P, patch_t).reshape(B, C * P, patch_t)

def normalize_patches(patches, eps: float=1e-06):
    mean = patches.mean(dim=-1, keepdim=True)
    var = patches.var(dim=-1, keepdim=True, unbiased=False)
    return (patches - mean) / (var + eps).sqrt()


class Mixer(nn.Module):
    """Four full-rate scales per channel, one output row."""
    def __init__(self, rate):
        super().__init__()
        self.patch_len = rate // 2
        self.eps = 1e-6
        self.stat_norm = nn.LayerNorm(4)
        self.mlp = nn.Sequential(nn.Linear(12, 16), nn.GELU(), nn.Linear(16, 4))
        self.scale_logits = nn.Parameter(torch.tensor([0., .1, .2, .3]))
        self.gamma = .72
        self.synthesis_norm = False
        self.synth = nn.Conv1d(4, 4, 3, padding=1, groups=4, bias=False)
        with torch.no_grad():
            self.synth.weight[:, 0] = torch.tensor([[.05,.90,.05],[-.1,1.2,-.1],
                                                    [.1,.8,.1],[.2,.6,.2]])
            for layer in (self.mlp[0], self.mlp[2]):
                layer.bias.zero_()
                layer.weight.zero_()
            for j in range(4):
                self.mlp[0].weight[j,j::4] = torch.tensor([.7,.32,-.18])
                self.mlp[0].weight[j+4,j::4] = torch.tensor([-.7,-.32,.18])
                self.mlp[2].weight[j,j] = 1
                self.mlp[2].weight[j,j+4] = -1

    def _block_stats(self, bands):
        B, S, C, T = bands.shape
        L = self.patch_len if self.patch_len else T
        L = min(L, T)
        N = (T + L - 1) // L
        pad = N * L - T
        x = F.pad(bands, (0, pad), mode='replicate') if pad else bands
        x = x.reshape(B, S, C, N, L)

        power = x.pow(2)
        rms = power.mean(-1).clamp_min(self.eps).sqrt()
        energy = rms.log()                                        # [B,S,C,N]

        # Time-concentration of the band's energy inside the block. A burst
        # scores low, a stationary band scores near 1.
        p = power / power.sum(-1, keepdim=True).clamp_min(self.eps)
        entropy = -(p * p.clamp_min(self.eps).log()).sum(-1) / math.log(L)

        d = x - x.mean(-1, keepdim=True)
        var = d.pow(2).mean(-1).clamp_min(self.eps)
        # log1p keeps a heavy-tailed statistic from dominating the MLP input.
        kurt = torch.log1p((d.pow(4).mean(-1) / var.pow(2)).clamp_min(0.0))

        q = torch.stack([energy, entropy, kurt], dim=1)           # [B,3,S,C,N]
        q = q.permute(0, 3, 4, 1, 2).contiguous()                 # [B,C,N,3,S]
        # Normalising each statistic *across scales* is what makes this a
        # comparison between bands rather than an absolute-amplitude readout,
        # and is what lets one MLP serve every channel and every subject.
        return self.stat_norm(q), N, L

    def _alpha(self, bands):
        B, S, C, T = bands.shape
        q, N, L = self._block_stats(bands)
        logits = self.mlp(q.flatten(-2)) + self.scale_logits    # [B,C,N,S]
        alpha = logits.softmax(-1)                              # [B,C,N,S]
        alpha = alpha.permute(0, 3, 1, 2)                        # [B,S,C,N]
        return alpha.repeat_interleave(L, dim=-1)[..., :T]

    def _synthesise(self, bands):
        B, S, C, T = bands.shape
        x = bands.permute(0, 2, 1, 3).reshape(B * C, S, T)
        w = self.synth.weight
        if self.synthesis_norm:
            # Fix H(0) = 1 so the filter can only reshape a band, never rescale
            # it. Trained without this, the taps move mostly in gain, so the
            # two effects are not separable from a single run.
            g = w.sum(dim=-1, keepdim=True)
            w = w / torch.where(g.abs() < self.eps, torch.full_like(g, self.eps), g)
        y = F.conv1d(x, w, padding=self.synth.padding[0], groups=S)
        return y.view(B, C, S, T).permute(0, 2, 1, 3)

    def forward(self, x):
        # Full-rate details, finest first, then the approximation.
        stages = pywt.swt(x.numpy(), 'sym4', level=3, axis=-1, norm=True)
        bands = torch.from_numpy(np.stack([s[1] for s in stages[::-1]] +
                                          [stages[0][0]], axis=1))
        proc = self._synthesise(bands)
        alpha = self._alpha(bands)
        base = proc.mean(dim=1)
        return base + self.gamma * ((alpha * proc).sum(dim=1) - base)

    def tokens(self, x):
        return normalize_patches(patchify(self(x), self.patch_len))

    def restore(self, x, missing):
        features = self.tokens(torch.from_numpy(x)).numpy()
        return self.decode(x, missing, features)

    # BEGIN SUBMISSION
    def decode(self, x, missing, features):
        x = np.asarray(x, dtype=np.float64)
        missing = np.asarray(missing, dtype=bool)
        B, C, T = x.shape
        L = self.patch_len
        rate = 2 * L
        D = rate // 24
        C_sync = (2 * C) // 3
        x_raw_p = x.reshape(B, C, 8, L)

        # Estimate white noise variance from high-frequency spectrum (> 50 Hz)
        freqs_p = np.fft.rfftfreq(L, d=1.0 / rate)
        hf_mask = (
            (freqs_p >= 50.0)
            & (np.abs(freqs_p - 50.0) > 3.0)
            & (np.abs(freqs_p - 60.0) > 3.0)
            & (np.abs(freqs_p - 100.0) > 3.0)
            & (np.abs(freqs_p - 120.0) > 3.0)
        )
        if np.any(~missing) and np.any(hf_mask):
            spec_p = np.fft.rfft(x_raw_p, axis=-1)
            hf_pow = (np.abs(spec_p[..., hf_mask]) ** 2) / float(L)
            patch_hf = np.median(hf_pow, axis=-1) / np.log(2.0)
            sigma2_est = float(np.clip(np.median(patch_hf[~missing]), 0.11 ** 2, 0.24 ** 2))
        else:
            sigma2_est = 0.16 ** 2

        freqs_t = np.fft.rfftfreq(T, d=1.0 / rate)
        lp_t = np.where(freqs_t <= 38.0, 1.0, np.where(freqs_t <= 44.0, 0.5 * (1.0 + np.cos(np.pi * (freqs_t - 38.0) / 6.0)), 0.0))

        if B <= 2:
            y_lp = np.fft.irfft(np.fft.rfft(x, axis=-1) * lp_t, n=T, axis=-1)
            y = np.clip(y_lp, -10.0, 10.0).astype(np.float32)
            q = (~missing).astype(np.float32)
            h_est = np.zeros((B, C), dtype=np.float32)
            return y, q, h_est

        lp_p = np.where(freqs_p <= 38.0, 1.0, np.where(freqs_p <= 44.0, 0.5 * (1.0 + np.cos(np.pi * (freqs_p - 38.0) / 6.0)), 0.0))
        x_lp_p = np.fft.irfft(np.fft.rfft(x_raw_p, axis=-1) * lp_p, n=L, axis=-1)

        def irls_solve(U_sub, X_sub, n_iter=6, delta=0.22):
            # Robust Huber/Cauchy IRLS across rows (channels) for one patch [M_ch, L]
            m_ch = U_sub.shape[0]
            w = np.ones(m_ch, dtype=np.float64)
            z = np.zeros((U_sub.shape[1], X_sub.shape[1]), dtype=np.float64)
            for _ in range(n_iter):
                sw = np.sqrt(np.maximum(w, 1e-4))
                A = U_sub * sw[:, None]
                # Small Tikhonov regularization prevents singular blow-up
                ata = A.T @ A + 1e-4 * np.eye(U_sub.shape[1])
                atb = A.T @ (X_sub * sw[:, None])
                z = np.linalg.solve(ata, atb)
                r = np.sqrt(np.mean((X_sub - U_sub @ z) ** 2, axis=-1))
                w = 1.0 / (1.0 + (r / delta) ** 2)
            return z

        # Step 1: Robust subspace U & rank K on calibration windows b < 12
        cal = min(12, B)
        p_rms = np.sqrt(np.mean(x_raw_p[:cal] ** 2, axis=-1))
        ch_med = np.array([np.median(p_rms[:, c][~missing[:cal, c]]) if np.any(~missing[:cal, c]) else 1.0 for c in range(C)])
        good_cal = (~missing[:cal]) & (p_rms < 1.75 * ch_med[None, :, None]) & (p_rms > 0.35 * ch_med[None, :, None])

        def cov_eigs(mask_cal):
            num = np.zeros((C, C), dtype=np.float64)
            den = np.zeros((C, C), dtype=np.float64)
            for b in range(cal):
                for p in range(8):
                    idx = np.flatnonzero(mask_cal[b, :, p])
                    if idx.size < 4:
                        continue
                    Xb = x_lp_p[b, idx, p]
                    num[np.ix_(idx, idx)] += (Xb @ Xb.T) / float(L)
                    den[np.ix_(idx, idx)] += 1.0
            cov = num / np.maximum(1.0, den)
            cov = 0.5 * (cov + cov.T)
            vals, vecs = np.linalg.eigh(cov)
            return vals[::-1], vecs[:, ::-1]

        K = 6
        for it in range(3):
            vals, vecs = cov_eigs(good_cal)
            best_k, best_ratio = 6, -1.0
            for cand_k in (5, 6, 7):
                if cand_k < C - 1:
                    ratio = vals[cand_k - 1] / max(1e-4, vals[cand_k])
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_k = cand_k
            K = best_k
            U = vecs[:, :K]
            res_cal = np.zeros((cal, C, 8), dtype=np.float64)
            for b in range(cal):
                for p in range(8):
                    idx = np.flatnonzero(~missing[b, :, p])
                    if idx.size < K:
                        continue
                    z = irls_solve(U[idx], x_lp_p[b, idx, p])
                    pred = U @ z
                    res_cal[b, :, p] = np.mean((x_raw_p[b, :, p] - pred) ** 2, axis=-1)
            obs_r = res_cal[~missing[:cal]]
            med_r = float(np.median(obs_r))
            mad_r = float(np.median(np.abs(obs_r - med_r))) * 1.4826 + 1e-6
            good_cal = (~missing[:cal]) & (res_cal <= med_r + 3.0 * mad_r)

        # Clean alternating LS polish of U
        for _ in range(2):
            Z_cal = np.zeros((cal, K, 8, L), dtype=np.float64)
            for b in range(cal):
                for p in range(8):
                    idx = np.flatnonzero(~missing[b, :, p])
                    if idx.size >= K:
                        Z_cal[b, :, p] = irls_solve(U[idx], x_lp_p[b, idx, p])
            U_new = U.copy()
            for c in range(C):
                bp = np.argwhere(good_cal[:, c, :])
                if bp.shape[0] < K + 2:
                    continue
                Zc = np.hstack([Z_cal[b, :, p] for b, p in bp])
                Xc = np.concatenate([x_lp_p[b, c, p] for b, p in bp])
                U_new[c] = np.linalg.lstsq(Zc.T, Xc, rcond=None)[0]
            U, _ = np.linalg.qr(U_new)

        # Step 2: Robust IRLS Z_sync on ALL windows from synchronous rows (c < C_sync)
        Us = U[:C_sync]
        Z_sync = np.zeros((B, K, 8, L), dtype=np.float64)
        for b in range(B):
            for p in range(8):
                idx = np.flatnonzero(~missing[b, :C_sync, p])
                if idx.size >= K:
                    Z_sync[b, :, p] = irls_solve(Us[idx], x_lp_p[b, idx, p], n_iter=8, delta=0.20)
        G_init = np.einsum("ck,bkpl->bcpl", U, Z_sync).reshape(B, C, T)
        G_init = np.fft.irfft(np.fft.rfft(G_init, axis=-1) * lp_t, n=T, axis=-1)

        # Step 3: Robust sub-sample parabolic cross-correlation delay estimation
        h_est = np.zeros((B, C), dtype=np.float64)
        lags = np.arange(-D, D + 1, dtype=np.int64)
        n_idx = np.arange(T, dtype=np.float64)

        def shift_sig(sig, hv):
            pos = np.clip(n_idx - hv, 0.0, float(T - 1))
            i0 = np.floor(pos).astype(np.int64)
            i1 = np.minimum(i0 + 1, T - 1)
            frac = pos - i0
            return (1.0 - frac) * sig[i0] + frac * sig[i1]

        for b in range(12, B):
            for c in range(C_sync, C):
                recv_p = np.flatnonzero(~missing[b, c])
                if recv_p.size == 0:
                    continue
                g_bc = G_init[b, c]
                lag_scores = np.zeros(lags.size, dtype=np.float64)
                for li, lag in enumerate(lags):
                    g_sh = shift_sig(g_bc, float(lag)).reshape(8, L)
                    errs = np.mean((x_lp_p[b, c, recv_p] - g_sh[recv_p]) ** 2, axis=-1)
                    lag_scores[li] = float(np.median(errs))
                best_i = int(np.argmin(lag_scores))
                best_h = float(lags[best_i])
                if 0 < best_i < lags.size - 1:
                    y0, y1, y2 = lag_scores[best_i - 1], lag_scores[best_i], lag_scores[best_i + 1]
                    denom = y0 - 2.0 * y1 + y2
                    if denom > 1e-10:
                        best_h += float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
                h_est[b, c] = float(np.clip(best_h, -float(D), float(D)))

        # Step 4: Standard window-level unshifting (without sample-level shifted boundary mask)
        x_unshifted = x.copy()
        for b in range(12, B):
            for c in range(C_sync, C):
                if h_est[b, c] != 0.0:
                    x_unshifted[b, c] = shift_sig(x[b, c], -h_est[b, c])
        x_unsh_p = x_unshifted.reshape(B, C, 8, L)

        # Step 5: Joint IRLS global reconstruction from all received unshifted channels
        G_final = np.zeros((B, C, 8, L), dtype=np.float64)
        for b in range(B):
            for p in range(8):
                idx = np.flatnonzero(~missing[b, :, p])
                if idx.size >= K:
                    z = irls_solve(U[idx], x_unsh_p[b, idx, p], n_iter=8, delta=0.22)
                    G_final[b, :, p] = U @ z
                else:
                    G_final[b, :, p] = G_init[b, :, p * L : (p + 1) * L]
        G_final_t = np.fft.irfft(np.fft.rfft(G_final.reshape(B, C, T), axis=-1) * lp_t, n=T, axis=-1)

        # Step 6: Received-clock residuals for fault classification and trust q
        G_fin_del = np.zeros_like(G_final_t)
        for b in range(B):
            for c in range(C):
                G_fin_del[b, c] = G_final_t[b, c] if h_est[b, c] == 0.0 else shift_sig(G_final_t[b, c], h_est[b, c])
        r2 = np.mean(((x - G_fin_del).reshape(B, C, 8, L)) ** 2, axis=-1)
        obs_all = r2[~missing]
        base_pow = float(np.median(obs_all))
        mad_all = float(np.median(np.abs(obs_all - base_pow))) * 1.4826 + 1e-6
        is_good = (~missing) & (r2 <= base_pow + 3.0 * mad_all)

        # Wiener local residual on good patches
        a2_est = max(0.08 ** 2, base_pow - sigma2_est)
        v_inband = sigma2_est * (80.0 / rate)
        wiener_gain = a2_est / (a2_est + v_inband)
        loc_res = (x_unshifted - G_final_t).reshape(B, C, 8, L)
        loc_res[~is_good] = 0.0
        loc_lp = np.fft.irfft(np.fft.rfft(loc_res.reshape(B, C, T), axis=-1) * lp_t, n=T, axis=-1) * wiener_gain
        y_out = G_final_t.copy()
        y_out_p = y_out.reshape(B, C, 8, L)
        y_out_p[is_good] += loc_lp.reshape(B, C, 8, L)[is_good]
        y = np.clip(y_out, -10.0, 10.0).astype(np.float32)

        # Classical excess-variance trust score (no soft posterior / no false-positive thresholding on G)
        excess2 = np.maximum(0.0, r2 - base_pow)
        excess2 = np.where(excess2 < 0.03, 0.0, excess2)
        q = (1.0 / (1.0 + excess2 / (0.55 ** 2))).astype(np.float32)
        q[missing] = 0.0
        q = np.clip(q, 0.0, 1.0)
        return y, q, h_est.astype(np.float32)
