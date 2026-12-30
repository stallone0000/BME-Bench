"""Control 4b: Even stronger competent baseline (joint NB+spike MoM eff + 2-step decoupled fixed-stickiness HMMs)."""
import math
import torch
from panel import profiles
from ctrl_strong_competent_v2 import _hmm_fb, _ll_table


def reconstruct_impl(self, head, latent, genes, assay):
    P, theta_mat = profiles(self, head, latent, genes)
    theta = theta_mat[0]
    counts = assay["counts"]
    depth = assay["depth"]
    ambient = assay["ambient"]
    spike = assay["spike"].to(torch.float64)
    exposure = float(assay["exposure"])
    paths = assay["paths"]
    N = int(counts.shape[0])
    meas = counts[0] >= 0
    counts_m, P_m, amb_m, theta_m, spike_m = counts[:, meas], P[:, meas], ambient[meas], theta[meas], spike[meas]

    eff_m = ((spike_m + 1.0) / (exposure + 1.0)).clamp(min=0.05, max=20.0)
    F = 21
    f_grid = torch.linspace(0.0, 1.0, F, dtype=torch.float64)
    diff_f = f_grid.unsqueeze(0) - f_grid.unsqueeze(1)
    kern = torch.exp(-0.5 * (diff_f / 0.06) ** 2)
    kern /= kern.sum(dim=1, keepdim=True)
    log_Tf = torch.log((0.92 * kern + 0.08 / F).clamp(min=1e-12))
    log_pif = torch.full((F,), -math.log(F), dtype=torch.float64)
    log_Tl = torch.log(torch.full((5, 5), 0.10 / 4, dtype=torch.float64).fill_diagonal_(0.90))
    log_pil = torch.full((5,), -math.log(5.0), dtype=torch.float64)
    log_Tr = torch.log(torch.full((3, 3), 0.10 / 2, dtype=torch.float64).fill_diagonal_(0.90))
    log_pir = torch.full((3,), -math.log(3.0), dtype=torch.float64)
    inv_p0 = torch.argsort(paths[0].reshape(-1))
    inv_p1 = torch.argsort(paths[1].reshape(-1))
    inv_p2 = torch.argsort(paths[2].reshape(-1))
    y_sum = counts_m.to(torch.float64).sum(dim=0) + spike_m
    th3 = theta_m.view(1, 1, -1)

    for _ in range(2):
        ll = _ll_table(counts_m, depth, P_m, amb_m, theta_m, eff_m, f_grid)
        ll = ll - ll.amax(dim=(1, 2), keepdim=True)
        em_f = torch.logsumexp(ll, dim=1)
        em_f = em_f - torch.logsumexp(em_f, dim=1, keepdim=True)
        lp_f, _, _ = _hmm_fb(em_f[paths[2]], log_Tf, log_pif)
        qf = torch.exp(lp_f.reshape(N, F)[inv_p2])
        fraction = (qf * f_grid.unsqueeze(0)).sum(dim=1).clamp(0.0, 1.0)

        ll_k = torch.empty((N, 15), dtype=torch.float64)
        for i0 in range(0, N, 256):
            i1 = min(N, i0 + 256)
            fr = fraction[i0:i1].view(-1, 1, 1)
            mix = (1.0 - fr) * P_m.unsqueeze(0) + fr * amb_m.view(1, 1, -1)
            mu = (depth[i0:i1].view(-1, 1, 1) * eff_m.view(1, 1, -1) * mix).clamp(min=1e-12)
            y = counts_m[i0:i1].to(torch.float64).unsqueeze(1)
            ll_k[i0:i1] = (y * torch.log(mu) - (y + th3) * torch.log(mu + th3)).sum(dim=2)
        ll_k = ll_k - ll_k.amax(dim=1, keepdim=True)
        ll_lr = ll_k.view(N, 5, 3)

        em_l = torch.logsumexp(ll_lr, dim=2)
        em_r = torch.logsumexp(ll_lr, dim=1)
        lp_l, _, _ = _hmm_fb(em_l[paths[0]], log_Tl, log_pil)
        lp_r, _, _ = _hmm_fb(em_r[paths[1]], log_Tr, log_pir)
        pl = torch.exp(lp_l.reshape(N, 5)[inv_p0])
        pr = torch.exp(lp_r.reshape(N, 3)[inv_p1])
        weights = (pl.unsqueeze(2) * pr.unsqueeze(1)).reshape(N, 15)
        weights = weights / weights.sum(dim=1, keepdim=True)

        c_ig = depth.unsqueeze(1) * ((1.0 - fraction).unsqueeze(1) * (weights @ P_m) + fraction.unsqueeze(1) * amb_m.unsqueeze(0))
        eff_m = ((y_sum + 0.5) / (exposure + c_ig.sum(dim=0) + 0.5)).clamp(min=0.05, max=20.0)

    return weights, fraction
