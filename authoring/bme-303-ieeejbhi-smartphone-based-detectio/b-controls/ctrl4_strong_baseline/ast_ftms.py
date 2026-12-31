"""Control 4 (Strong Competent Baseline): Competent 2D spectrogram outlier detection & inpainting
for wheeze and crackle suppression in mel-fbank space before moment computation.

Preserves repeat+fade frames cleanly and handles moderate events well,
but struggles on sustained harmonic wheezes (>40% duration) and dense crackle variance.
"""

import numpy as np
from scipy import ndimage
import torch
import torch.nn as nn


class FrequencyTransfer(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x, domain_labels, lam, moments=None):
        source_mask = (domain_labels == 1)
        target_mask = (domain_labels == 0)
        B, C, t_dim, f_dim = x.shape
        x_transformed = x.clone()
        for i in range(B):
            if source_mask[i]:
                target_indices = torch.where(target_mask)[0]
                if len(target_indices) > 0:
                    j = target_indices[0]
                    target_mu = x[j:j+1].mean(dim=[2], keepdim=True)
                    target_sig = (x[j:j+1].var(dim=[2], keepdim=True) + self.eps).sqrt()
                    if moments is not None:
                        target_mu, target_sig = moments

                    source_mu = x[i:i+1].mean(dim=[2], keepdim=True)
                    source_sig = (x[i:i+1].var(dim=[2], keepdim=True) + self.eps).sqrt()


                    mu_mix = (1 - lam) * source_mu + lam * target_mu
                    sig_mix = (1 - lam) * source_sig + lam * target_sig

                    x_norm = (x[i:i+1] - source_mu) / source_sig
                    x_transformed[i] = x_norm * sig_mix + mu_mix
        return x_transformed

    def estimate(self, source, observed, recovered, phone, wave):
        """2D mel-spectrogram tonal (frequency-median) and transient (time-median) outlier inpainting."""
        rec = np.asarray(recovered, dtype=np.float64).copy()
        T, F = rec.shape

        # Operate on active non-fade body frames (0..388), leaving exact fade tail (388..398) intact
        body = rec[:388, :].copy()

        # 1. Detect narrowband wheeze peaks via frequency-axis median background (skipping dead bin 3)
        active_bins = [b for b in range(2, 46) if b != 3]
        sub = body[:, active_bins]
        freq_bg = ndimage.median_filter(sub, size=(1, 7), mode="nearest")
        tonal_excess = sub - freq_bg
        # Detect transient crackles via temporal median filter across 11 frames (110 ms)
        time_bg = ndimage.median_filter(sub, size=(11, 1), mode="nearest")
        trans_excess = sub - time_bg

        # Replace detected tonal spikes with freq_bg and transient spikes with time_bg
        cleaned = sub.copy()
        tonal_mask = tonal_excess > 1.35
        cleaned[tonal_mask] = freq_bg[tonal_mask]
        trans_mask = (trans_excess > 1.45) & (~tonal_mask)
        cleaned[trans_mask] = time_bg[trans_mask]

        rec[:388, active_bins] = cleaned

        mu = np.mean(rec, axis=0)
        sig = np.sqrt(np.var(rec, axis=0, ddof=1) + self.eps)
        return np.clip(mu, -20.0, 30.0), np.clip(sig, 0.00099, 20.0)
