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
        # Low-pass received signal below 40 Hz
        freqs = np.fft.rfftfreq(T, d=1.0 / rate)
        lp = (freqs <= 40.0).astype(np.float64)
        x_lp = np.fft.irfft(np.fft.rfft(x, axis=-1) * lp, n=T, axis=-1)
        x_p = x_lp.reshape(B, C, 8, L)

        # Estimate global rank-6 subspace from calibration windows ignoring missing
        cal = min(12, B)
        obs = (~missing[:cal]).astype(np.float64)
        X_cal = x_p[:cal].transpose(1, 0, 2, 3).reshape(C, -1)
        # Pairwise covariance on jointly observed entries
        M_samp = np.repeat(obs, L, axis=-1).transpose(1, 0, 2).reshape(C, -1)
        num = (X_cal * M_samp) @ (X_cal * M_samp).T
        den = np.maximum(1.0, M_samp @ M_samp.T)
        cov = num / den
        eigvals, eigvecs = np.linalg.eigh(cov)
        K = min(6, max(1, C - 2))
        U = eigvecs[:, -K:]

        # Fill missing patches from U; keep received patches low-passed; ignore delays (h=0)
        y_p = x_p.copy()
        for b in range(B):
            for p in range(8):
                good = np.flatnonzero(~missing[b, :, p])
                if good.size >= K:
                    coef = np.linalg.lstsq(U[good], x_p[b, good, p], rcond=None)[0]
                    pred = U @ coef
                    miss = missing[b, :, p]
                    y_p[b, miss, p] = pred[miss]

        y = np.clip(y_p.reshape(B, C, T), -10.0, 10.0).astype(np.float32)

        # Naive high-energy heuristic for q (misses attenuation & subtle faults)
        rms_p = np.sqrt(np.mean(x.reshape(B, C, 8, L) ** 2, axis=-1))
        med = np.median(rms_p[~missing]) if np.any(~missing) else 1.0
        excess = np.maximum(0.0, rms_p - 1.4 * med)
        q = (1.0 / (1.0 + (excess / 0.55) ** 2)).astype(np.float32)
        q[missing] = 0.0
        h_est = np.zeros((B, C), dtype=np.float32)
        return y, q, h_est
