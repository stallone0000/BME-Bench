import math
import torch
from torch import nn


class GaussianBank(nn.Module):

    def forward(self, mu_list, logvar_list, mod_list, eps=1e-08):
        logvar = [logvar_list[mod + 1] for mod in mod_list] + [logvar_list[0]]
        mu = [mu_list[mod + 1] for mod in mod_list] + [mu_list[0]]
        logvar = torch.stack(logvar, 0)
        mu = torch.stack(mu, 0)
        var = torch.exp(logvar) + eps
        T = 1.0 / var
        pd_mu = torch.sum(mu * T, dim=0) / torch.sum(T, dim=0)
        pd_var = 1.0 / torch.sum(T, dim=0)
        pd_logvar = torch.log(pd_var)
        return (pd_mu, pd_logvar)

    # Extension
    @staticmethod
    def calibrate(scan, atlas, present, signature, noise, psf):
        """Decoupled/naive control: global scalar gain only, no spatial bias/ghost correction."""
        delta = torch.zeros_like(scan)
        sd = torch.ones_like(scan)
        for m in range(4):
            if not bool(present[m]):
                continue
            ratio = scan[m] / atlas[m].clamp_min(0.05)
            gain = float(torch.median(ratio))
            gain = max(0.3, min(3.0, gain))
            est = scan[m] / gain - atlas[m]
            delta[m] = est.clamp(-2.0, 2.0)
            sd[m] = float(max(0.005, min(1.0, float(noise[m]) / gain)))
        return delta, sd
