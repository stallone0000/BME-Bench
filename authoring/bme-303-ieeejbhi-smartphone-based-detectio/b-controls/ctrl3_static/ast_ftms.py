"""Control 3: Decoupled naive robust quantile moments ignoring fade-out and sustained wheezes."""

import numpy as np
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
        """Naive median/MAD robust statistics on recovered fbank."""
        rec = np.asarray(recovered, dtype=np.float64)
        med = np.median(rec, axis=0)
        mad = np.median(np.abs(rec - med[None, :]), axis=0) * 1.4826
        sig = np.sqrt(mad ** 2 + self.eps)
        return np.clip(med, -20.0, 30.0), np.clip(sig, 0.00099, 20.0)
