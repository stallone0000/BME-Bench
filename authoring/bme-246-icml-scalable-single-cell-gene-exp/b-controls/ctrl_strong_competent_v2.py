"""Control 4a: Strong competent baseline (EB spike eff + 2-step decoupled 1D HMMs with EM on Ch0/Ch1)."""
import math
import torch
from panel import profiles


def _hmm_fb(log_emit, log_T, log_pi):
    B, L, S = log_emit.shape
    alpha = torch.empty((B, L, S), dtype=torch.float64)
    beta = torch.zeros((B, L, S), dtype=torch.float64)
    a = log_pi.unsqueeze(0) + log_emit[:, 0]
    a = a - torch.logsumexp(a, dim=-1, keepdim=True)
    alpha[:, 0] = a
    for t in range(1, L):
        a = torch.logsumexp(a.unsqueeze(2) + log_T.unsqueeze(0), dim=1) + log_emit[:, t]
        a = a - torch.logsumexp(a, dim=-1, keepdim=True)
        alpha[:, t] = a
    b = torch.zeros((B, S), dtype=torch.float64)
    for t in range(L - 2, -1, -1):
        nxt = log_emit[:, t + 1] + b
        b = torch.logsumexp(log_T.unsqueeze(0) + nxt.unsqueeze(1), dim=2)
        b = b - torch.logsumexp(b, dim=-1, keepdim=True)
        beta[:, t] = b
    log_post = alpha + beta
    log_post = log_post - torch.logsumexp(log_post, dim=-1, keepdim=True)
    xi_sum = torch.zeros((S, S), dtype=torch.float64)
    for t in range(L - 1):
        lp = alpha[:, t].unsqueeze(2) + log_T.unsqueeze(0) + (log_emit[:, t + 1] + beta[:, t + 1]).unsqueeze(1)
        lp = lp - torch.logsumexp(lp.reshape(B, S * S), dim=1).view(B, 1, 1)
        xi_sum += torch.exp(lp).sum(dim=0)
    pi_est = torch.exp(log_post[:, 0]).mean(dim=0)
    return log_post, xi_sum, pi_est


def _ll_table(counts_m, depth, P_m, amb_m, theta_m, eff_m, f_grid):
    N = int(counts_m.shape[0])
    F = len(f_grid)
    mix = (1.0 - f_grid.view(1, F, 1)) * P_m.view(15, 1, -1) + f_grid.view(1, F, 1) * amb_m.view(1, 1, -1)
    rb = (mix * eff_m.view(1, 1, -1)).clamp(min=1e-12)
    lrb = torch.log(rb)
    th3 = theta_m.view(1, 1, -1)
    ll = torch.empty((N, 15, F), dtype=torch.float64)
    for i0 in range(0, N, 256):
        i1 = min(N, i0 + 256)
        y3 = counts_m[i0:i1].to(torch.float64).unsqueeze(1)
        y_th = y3 + th3
        d3 = depth[i0:i1].view(-1, 1, 1)
        ld3 = torch.log(d3)
        for m in range(F):
            mu = d3 * rb[:, m, :].unsqueeze(0)
            ll[i0:i1, :, m] = (y3 * (ld3 + lrb[:, m, :].unsqueeze(0)) - y_th * torch.log(mu + th3)).sum(dim=2)
    return ll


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

    var_s = ((spike - exposure) ** 2).mean().item()
    sig2 = max(0.05, min(1.5, math.log(1.0 + max(0.0, var_s - exposure) / (exposure * exposure + 1e-6))))
    prior_strength = 1.0 / sig2
    eff_m = ((spike_m + prior_strength) / (exposure + prior_strength)).clamp(min=0.05, max=20.0)

    F = 25
    f_grid = torch.linspace(0.0, 1.0, F, dtype=torch.float64)
    ll = _ll_table(counts_m, depth, P_m, amb_m, theta_m, eff_m, f_grid)
    ll = ll - ll.amax(dim=(1, 2), keepdim=True)

    em_f = torch.logsumexp(ll, dim=1)
    em_f = em_f - torch.logsumexp(em_f, dim=1, keepdim=True)
    diff_f = f_grid.unsqueeze(0) - f_grid.unsqueeze(1)
    kern = torch.exp(-0.5 * (diff_f / 0.06) ** 2)
    kern /= kern.sum(dim=1, keepdim=True)
    log_Tf = torch.log((0.92 * kern + 0.08 / F).clamp(min=1e-12))
    log_pif = torch.full((F,), -math.log(F), dtype=torch.float64)
    lp_f, _, _ = _hmm_fb(em_f[paths[2]], log_Tf, log_pif)
    inv_p2 = torch.argsort(paths[2].reshape(-1))
    qf = torch.exp(lp_f.reshape(N, F)[inv_p2])
    fraction = (qf * f_grid.unsqueeze(0)).sum(dim=1).clamp(0.0, 1.0)

    # Chunked fixed-f state likelihood
    ll_k = torch.empty((N, 15), dtype=torch.float64)
    th3 = theta_m.view(1, 1, -1)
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
    log_Tl = torch.log(torch.full((5, 5), 0.06 / 4, dtype=torch.float64).fill_diagonal_(0.94))
    log_pil = torch.full((5,), -math.log(5.0), dtype=torch.float64)
    log_Tr = torch.log(torch.full((3, 3), 0.06 / 2, dtype=torch.float64).fill_diagonal_(0.94))
    log_pir = torch.full((3,), -math.log(3.0), dtype=torch.float64)
    for _ in range(2):
        lp_l, xi_l, pi_l = _hmm_fb(em_l[paths[0]], log_Tl, log_pil)
        log_Tl = torch.log(((xi_l + 0.2) / (xi_l.sum(dim=1, keepdim=True) + 1.0)).clamp(min=1e-12))
        log_pil = torch.log((pi_l + 0.01) / (pi_l.sum() + 0.05))
        lp_r, xi_r, pi_r = _hmm_fb(em_r[paths[1]], log_Tr, log_pir)
        log_Tr = torch.log(((xi_r + 0.2) / (xi_r.sum(dim=1, keepdim=True) + 0.6)).clamp(min=1e-12))
        log_pir = torch.log((pi_r + 0.01) / (pi_r.sum() + 0.03))
    inv_p0 = torch.argsort(paths[0].reshape(-1))
    inv_p1 = torch.argsort(paths[1].reshape(-1))
    pl = torch.exp(lp_l.reshape(N, 5)[inv_p0])
    pr = torch.exp(lp_r.reshape(N, 3)[inv_p1])
    weights = (pl.unsqueeze(2) * pr.unsqueeze(1)).reshape(N, 15)
    weights = weights / weights.sum(dim=1, keepdim=True)
    return weights, fraction
