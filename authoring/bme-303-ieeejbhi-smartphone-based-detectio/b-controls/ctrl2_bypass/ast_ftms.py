"""Control 2: Standalone bypass returning source moments instead of target clean background moments."""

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
        """Bypass phone background estimation by copying scope source statistics."""
        mu = np.clip(source.mean(0), -20.0, 30.0)
        sig = np.clip(np.sqrt(source.var(0, ddof=1) + self.eps), 0.00099, 20.0)
        return mu, sig
