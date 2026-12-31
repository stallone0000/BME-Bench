# SPDX-License-Identifier: GPL-3.0-only
# Modified 2026-12-30 for the offline ensemble benchmark.
import torch
import torch.nn as nn

def dirichlet_kl_batch(alpha1: torch.Tensor, alpha2: torch.Tensor) -> torch.Tensor:
    sum1 = alpha1.sum(dim=1)
    sum2 = alpha2.sum(dim=1)

    term1 = torch.lgamma(sum1) - torch.lgamma(sum2)

    term2 = torch.lgamma(alpha2).sum(dim=1) - torch.lgamma(alpha1).sum(dim=1)

    term3 = ((alpha1 - alpha2) *
            (torch.digamma(alpha1) - torch.digamma(sum1).unsqueeze(1))
    ).sum(dim=1)

    return term1 + term2 + term3

class BFNBase(nn.Module):
    def __init__(self, *args, **kwargs):
        super(BFNBase, self).__init__(*args, **kwargs)
    def continuous_var_interpolation_update(self, t, x, sigma1, prior=None):
        if prior is None:
            prior = [torch.zeros_like(x).to(x.device), torch.ones_like(x).to(x.device)]

        gamma = 1 - torch.pow(sigma1, t)

        x_flow = [gamma * x, (1 - gamma) * prior[1]]

        mu = x_flow[0] + torch.sqrt(x_flow[1]) * torch.randn_like(x).to(x.device)

        return mu

    def discrete_var_interpolation_update(self, t, x, K, sigma1, prior=None):
        if prior is None:
            prior = torch.ones_like(x).to(x.device) / K

        gamma = 1 - torch.pow(sigma1, t)

        x_flow = gamma * x + (1 - gamma) * prior

        dirichlet_dist = torch.distributions.Dirichlet(x_flow)
        theta = dirichlet_dist.sample().to(x.device)

        return theta

