"""Independent blind reference solver: 3-channel coupled BP + EM + Poisson-NB Newton efficiency."""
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
    log_cav = log_post - log_emit
    log_cav = log_cav - torch.logsumexp(log_cav, dim=-1, keepdim=True)

    xi_sum = torch.zeros((S, S), dtype=torch.float64)
    for t in range(L - 1):
        lp = alpha[:, t].unsqueeze(2) + log_T.unsqueeze(0) + (log_emit[:, t + 1] + beta[:, t + 1]).unsqueeze(1)
        lp = lp - torch.logsumexp(lp.reshape(B, S * S), dim=1).view(B, 1, 1)
        xi_sum += torch.exp(lp).sum(dim=0)

    pi_est = torch.exp(log_post[:, 0]).mean(dim=0)
    return log_post, log_cav, xi_sum, pi_est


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
    # Canonical gene ordering for exact bit-level permutation invariance!
    order = torch.argsort(genes)
    genes_c = genes[order]
    P_c, theta_mat = profiles(self, head, latent, genes_c)
    theta_c = theta_mat[0]

    counts = assay["counts"][:, order]
    depth = assay["depth"]
    ambient = assay["ambient"][order]
    spike = assay["spike"][order].to(torch.float64)
    exposure = float(assay["exposure"])
    paths = assay["paths"]
    N = int(counts.shape[0])

    meas = counts[0] >= 0
    counts_m = counts[:, meas]
    P_m = P_c[:, meas]
    amb_m = ambient[meas]
    theta_m = theta_c[meas]
    spike_m = spike[meas]

    var_s = ((spike - exposure) ** 2).mean().item()
    sig2 = max(0.05, min(1.5, math.log(1.0 + max(0.0, var_s - exposure) / (exposure * exposure + 1e-6))))
    eff_m = ((spike_m + 1.0) / (exposure + 1.0)).clamp(min=0.05, max=20.0)

    F = 25
    f_grid = torch.linspace(0.0, 1.0, F, dtype=torch.float64)
    log_T_l = torch.log(torch.full((5, 5), 0.05 / 4, dtype=torch.float64).fill_diagonal_(0.95))
    log_pi_l = torch.full((5,), -math.log(5.0), dtype=torch.float64)
    log_T_r = torch.log(torch.full((3, 3), 0.05 / 2, dtype=torch.float64).fill_diagonal_(0.95))
    log_pi_r = torch.full((3,), -math.log(3.0), dtype=torch.float64)

    diff_f = f_grid.unsqueeze(0) - f_grid.unsqueeze(1)
    kern = torch.exp(-0.5 * (diff_f / 0.06) ** 2)
    kern /= kern.sum(dim=1, keepdim=True)
    log_T_f = torch.log((0.92 * kern + 0.08 / F).clamp(min=1e-12))
    log_pi_f = torch.full((F,), -math.log(F), dtype=torch.float64)

    cav_l = torch.zeros((N, 5), dtype=torch.float64)
    cav_r = torch.zeros((N, 3), dtype=torch.float64)
    cav_f = torch.zeros((N, F), dtype=torch.float64)

    inv_p0 = torch.argsort(paths[0].reshape(-1))
    inv_p1 = torch.argsort(paths[1].reshape(-1))
    inv_p2 = torch.argsort(paths[2].reshape(-1))

    y_f = counts_m.to(torch.float64)
    y_sum = y_f.sum(dim=0) + spike_m

    for _outer in range(4):
        ll = _ll_table(counts_m, depth, P_m, amb_m, theta_m, eff_m, f_grid)
        ll = ll - ll.amax(dim=(1, 2), keepdim=True)
        ll4 = ll.view(N, 5, 3, F)

        for _bp in range(4):
            em_l = torch.logsumexp(ll4 + cav_r.view(N, 1, 3, 1) + cav_f.view(N, 1, 1, F), dim=(2, 3))
            em_l = em_l - torch.logsumexp(em_l, dim=1, keepdim=True)
            lp_l, lc_l, xi_l, pi_l = _hmm_fb(em_l[paths[0]], log_T_l, log_pi_l)
            cav_l = 0.7 * lc_l.reshape(N, 5)[inv_p0] + 0.3 * cav_l

            em_r = torch.logsumexp(ll4 + cav_l.view(N, 5, 1, 1) + cav_f.view(N, 1, 1, F), dim=(1, 3))
            em_r = em_r - torch.logsumexp(em_r, dim=1, keepdim=True)
            lp_r, lc_r, xi_r, pi_r = _hmm_fb(em_r[paths[1]], log_T_r, log_pi_r)
            cav_r = 0.7 * lc_r.reshape(N, 3)[inv_p1] + 0.3 * cav_r

            em_f = torch.logsumexp(ll4 + cav_l.view(N, 5, 1, 1) + cav_r.view(N, 1, 3, 1), dim=(1, 2))
            em_f = em_f - torch.logsumexp(em_f, dim=1, keepdim=True)
            lp_f, lc_f, xi_f, pi_f = _hmm_fb(em_f[paths[2]], log_T_f, log_pi_f)
            cav_f = 0.7 * lc_f.reshape(N, F)[inv_p2] + 0.3 * cav_f

        T_l = (xi_l + 0.2) / (xi_l.sum(dim=1, keepdim=True) + 1.0)
        log_T_l = torch.log(T_l.clamp(min=1e-12))
        log_pi_l = torch.log((pi_l + 0.01) / (pi_l.sum() + 0.05))

        T_r = (xi_r + 0.2) / (xi_r.sum(dim=1, keepdim=True) + 0.6)
        log_T_r = torch.log(T_r.clamp(min=1e-12))
        log_pi_r = torch.log((pi_r + 0.01) / (pi_r.sum() + 0.03))

        xi_f_norm = xi_f / xi_f.sum().clamp(min=1e-12)
        abs_d = (f_grid.unsqueeze(0) - f_grid.unsqueeze(1)).abs()
        far = abs_d > 0.12
        p_jump = max(0.005, min(0.5, xi_f_norm[far].sum().item() * 1.15))
        near = ~far
        near_mass = xi_f_norm[near].sum().item()
        if near_mass > 1e-6:
            sd_loc = max(0.025, min(0.12, math.sqrt(((abs_d[near] ** 2) * xi_f_norm[near]).sum().item() / near_mass)))
        else:
            sd_loc = 0.05
        kern = torch.exp(-0.5 * (diff_f / sd_loc) ** 2)
        kern /= kern.sum(dim=1, keepdim=True)
        f_marg = torch.exp(lp_f).mean(dim=(0, 1)) + 0.01 / F
        f_marg /= f_marg.sum()
        log_T_f = torch.log(((1.0 - p_jump) * kern + p_jump * f_marg.unsqueeze(0)).clamp(min=1e-12))
        log_pi_f = torch.log((pi_f + 0.01 / F) / (pi_f.sum() + 0.01))

        log_q = ll4 + cav_l.view(N, 5, 1, 1) + cav_r.view(N, 1, 3, 1) + cav_f.view(N, 1, 1, F)
        log_q = log_q - torch.logsumexp(log_q.reshape(N, 15 * F), dim=1).view(N, 1, 1, 1)
        q = torch.exp(log_q)
        weights = q.sum(dim=3).reshape(N, 15)
        weights = weights / weights.sum(dim=1, keepdim=True)
        q_f = q.sum(dim=(1, 2))
        fraction = (q_f * f_grid.unsqueeze(0)).sum(dim=1)

        q_k_1mf = (q * (1.0 - f_grid.view(1, 1, 1, F))).sum(dim=3).reshape(N, 15)
        c_ig = depth.unsqueeze(1) * (q_k_1mf @ P_m + fraction.unsqueeze(1) * amb_m.unsqueeze(0))
        u = torch.log(eff_m)
        sig2 = max(0.05, min(1.5, float((u * u).mean().item())))
        for _ in range(5):
            e = torch.exp(u)
            ec = c_ig * e.unsqueeze(0)
            denom = theta_m.unsqueeze(0) + ec
            grad = y_sum - exposure * e - ((y_f + theta_m.unsqueeze(0)) * ec / denom).sum(dim=0) - u / sig2
            hess = -exposure * e - ((y_f + theta_m.unsqueeze(0)) * theta_m.unsqueeze(0) * ec / (denom * denom)).sum(dim=0) - 1.0 / sig2
            step = (grad / hess.clamp(max=-1e-6)).clamp(-1.0, 1.0)
            u = (u - step).clamp(-3.5, 3.5)
        eff_m = torch.exp(u)

    return weights.clamp(0.0, 1.0), fraction.clamp(0.0, 1.0)
