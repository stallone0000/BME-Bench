"""Control 5 (Very Strong Classical Baseline): STFT-domain tonal (wheeze) and transient (crackle)
median-filter background separation + exact util.utils.features recomputation.

Uses waveform-level STFT suppression followed by exact normative features() computation
to preserve repeat+fade geometry, but uses standard classical 2D median masking without
joint respiratory-envelope harmonic/crackle modeling.
"""

import numpy as np
from scipy import ndimage, signal
import torch
import torch.nn as nn
from util.utils import features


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
        """STFT-domain tonal + transient median replacement, then normative features()."""
        w = np.asarray(wave, dtype=np.float64)
        fs = 4000
        nperseg = 256
        noverlap = 192
        f, t_stft, Zxx = signal.stft(w, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap)
        mag = np.abs(Zxx)
        phase = np.angle(Zxx)
        log_mag = np.log(mag + 1e-12)

        # Frequency-axis median for narrowband wheeze detection (in 130-1050 Hz band)
        band = (f >= 130.0) & (f <= 1050.0)
        freq_med = ndimage.median_filter(log_mag, size=(9, 1), mode="nearest")
        time_med = ndimage.median_filter(log_mag, size=(1, 9), mode="nearest")

        # Tonal wheeze mask: sharp narrowband peak above frequency-axis median
        wheeze_mask = band[:, None] & ((log_mag - freq_med) > 1.15)
        # Transient crackle mask: sharp temporal spike above time-axis median
        crackle_mask = band[:, None] & (~wheeze_mask) & ((log_mag - time_med) > 1.25)

        clean_log_mag = log_mag.copy()
        clean_log_mag[wheeze_mask] = freq_med[wheeze_mask]
        clean_log_mag[crackle_mask] = time_med[crackle_mask]

        Z_clean = np.exp(clean_log_mag) * np.exp(1j * phase)
        _, w_clean = signal.istft(Z_clean, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap)
        w_clean = np.asarray(w_clean[:w.shape[0]], dtype=np.float64)

        feat_bg = features(w_clean).astype(np.float64)
        mu = np.mean(feat_bg, axis=0)
        sig = np.sqrt(np.var(feat_bg, axis=0, ddof=1) + self.eps)
        return np.clip(mu, -20.0, 30.0), np.clip(sig, 0.00099, 20.0)
