"""Control 3: Decoupled static per-cell NB+ambient inference (ignores spatial paths)."""
import torch
from panel import profiles


def reconstruct_impl(self, head, latent, genes, assay):
    P, theta_mat = profiles(self, head, latent, genes)
    theta = theta_mat[0]
    counts = assay["counts"]
    depth = assay["depth"]
    ambient = assay["ambient"]
    spike = assay["spike"].to(torch.float64)
    exposure = float(assay["exposure"])
    N = int(counts.shape[0])
    meas = counts[0] >= 0
    counts_m = counts[:, meas]
    P_m = P[:, meas]
    amb_m = ambient[meas]
    theta_m = theta[meas]
    spike_m = spike[meas]

    eff_m = ((spike_m + 1.0) / (exposure + 1.0)).clamp(min=0.05, max=20.0)
    F = 25
    f_grid = torch.linspace(0.0, 1.0, F, dtype=torch.float64)
    mix = (1.0 - f_grid.view(1, F, 1)) * P_m.view(15, 1, -1) + f_grid.view(1, F, 1) * amb_m.view(1, 1, -1)
    rb = (mix * eff_m.view(1, 1, -1)).clamp(min=1e-12)
    lrb = torch.log(rb)
    th3 = theta_m.view(1, 1, -1)

    ll = torch.empty((N, 15, F), dtype=torch.float64)
    chunk = 256
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        y3 = counts_m[i0:i1].to(torch.float64).unsqueeze(1)
        y_th = y3 + th3
        d3 = depth[i0:i1].view(-1, 1, 1)
        ld3 = torch.log(d3)
        for m in range(F):
            mu = d3 * rb[:, m, :].unsqueeze(0)
            ll[i0:i1, :, m] = (y3 * (ld3 + lrb[:, m, :].unsqueeze(0)) - y_th * torch.log(mu + th3)).sum(dim=2)

    ll = ll - torch.logsumexp(ll.reshape(N, 15 * F), dim=1).view(N, 1, 1)
    q = torch.exp(ll)
    weights = q.sum(dim=2)
    weights = weights / weights.sum(dim=1, keepdim=True)
    fraction = (q.sum(dim=1) * f_grid.unsqueeze(0)).sum(dim=1).clamp(0.0, 1.0)
    return weights, fraction
