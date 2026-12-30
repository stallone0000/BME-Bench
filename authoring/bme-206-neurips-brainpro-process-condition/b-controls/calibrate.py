"""Blind calibration script v3: properly initialized REF_SOLVER vs GENIE vs 4 strong baselines."""
import time
import math
import numpy as np
import scipy.linalg as la
import torch

from spatial import SpatialLearner
from window import MaskedWindow, layout, select
from channels import predefined_channels


def _channel_coords():
    y_map = {
        'FP': 0.95, 'AF': 0.78, 'F': 0.58, 'FT': 0.35, 'FC': 0.32,
        'T': 0.0, 'C': 0.0, 'TP': -0.35, 'CP': -0.32, 'P': -0.58,
        'PO': -0.78, 'O': -0.95,
    }
    coords = np.zeros((60, 2), dtype=np.float64)
    for i, ch in enumerate(predefined_channels):
        prefix = ''.join(c for c in ch if c.isalpha() and c != 'Z')
        if ch.endswith('Z'):
            x = 0.0
        else:
            num = int(''.join(c for c in ch if c.isdigit()))
            sign = -1.0 if (num % 2 == 1) else 1.0
            x = sign * min(0.95, 0.14 * ((num + 1) // 2))
        y = y_map.get(prefix, 0.0)
        coords[i] = [x, y]
    return coords

COORDS = _channel_coords()


def exact_adjoint(model, channel_idx, region_idx):
    W_fine = model.fine_grade_spatial_filters.detach().cpu().numpy()
    W_coarse = model.coarse_grade_spatial_filters.detach().cpu().numpy()
    ch = channel_idx.detach().cpu().numpy()
    reg = region_idx.detach().cpu().numpy()
    fields = W_fine[ch - 1].copy()
    mask = reg != 0
    if np.any(mask):
        uniq, inv, counts = np.unique(reg[mask], return_inverse=True, return_counts=True)
        fields[mask] += W_coarse[uniq[inv] - 1] / counts[inv, None]
    return np.asarray(fields, dtype=np.float64)


def make_banks(rng, overlap=0.40, coarse_scale=0.68, fine_scale=0.46):
    centers = rng.uniform(-0.85, 0.85, size=(12, 2))
    widths = rng.uniform(0.35, 0.75, size=(12, 1))
    d2 = ((COORDS[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    smooth = np.exp(-d2 / (2.0 * widths.T ** 2))
    smooth = smooth - smooth.mean(axis=0, keepdims=True)
    smooth /= (np.linalg.norm(smooth, axis=0, keepdims=True) + 1e-12)
    smooth *= math.sqrt(60.0)

    sh_fine = smooth[:, :4] @ rng.normal(0, 0.55, size=(4, 4)) + rng.normal(0, 0.5, size=(60, 4))
    sh_fine = sh_fine / (np.std(sh_fine, axis=0, keepdims=True) + 1e-12) * fine_scale
    sh_coarse = rng.normal(0, coarse_scale, size=(24, 4))

    banks = [None, None, None, (sh_fine, sh_coarse)]
    for cue in (0, 1, 2):
        mix_mat = rng.normal(0, 1.0, size=(4, 4))
        mix_mat /= (np.linalg.norm(mix_mat, axis=0, keepdims=True) + 1e-12)
        indep_fine = smooth[:, 4:10] @ rng.normal(0, 0.55, size=(6, 4)) + rng.normal(0, 0.5, size=(60, 4))
        indep_fine = indep_fine / (np.std(indep_fine, axis=0, keepdims=True) + 1e-12) * fine_scale
        fine = overlap * (sh_fine @ mix_mat) + math.sqrt(max(0.05, 1.0 - overlap ** 2)) * indep_fine
        if cue == 0:
            emph = np.array([1.22 if any(k in ch for k in ('F', 'T', 'C')) else 0.70 for ch in predefined_channels])
        elif cue == 1:
            emph = np.array([1.26 if (any(k in ch for k in ('C', 'P')) and not ch.startswith('FP')) else 0.70 for ch in predefined_channels])
        else:
            emph = np.ones(60)
        fine = fine * emph[:, None]
        fine = fine / (np.std(fine, axis=0, keepdims=True) + 1e-12) * fine_scale

        indep_coarse = rng.normal(0, coarse_scale, size=(24, 4))
        coarse = overlap * (sh_coarse @ mix_mat) + math.sqrt(max(0.05, 1.0 - overlap ** 2)) * indep_coarse
        banks[cue] = (fine, coarse)
    return banks


def sample_dynamics_and_Z(rng, T, cfg):
    fs = 200.0
    t_grid = np.linspace(0.0, 1.0, T)
    dynamics = np.zeros((3, 8, T), dtype=np.float64)
    Z = np.zeros((8, T), dtype=np.float64)

    base_sh = cfg.get('freq_sh', [2.8, 5.5, 9.2, 13.8])
    base_sel = cfg.get('freq_sel', [4.2, 7.6, 11.8, 17.5])
    freqs_base = list(base_sh) + list(base_sel)

    r_lo, r_hi = cfg.get('r_range', (0.962, 0.986))
    f_drift = cfg.get('f_drift', 1.0)
    env_depth = cfg.get('env_depth', 0.35)
    target_std_sh = cfg.get('z_std_sh', 6.4)
    target_std_sel = cfg.get('z_std_sel', 7.0)

    for k in range(8):
        f0 = freqs_base[k] + rng.uniform(-0.45, 0.45)
        ph1 = rng.uniform(0, 2 * np.pi)
        ph2 = rng.uniform(0, 2 * np.pi)
        n_cyc = rng.uniform(0.6, 2.0)
        f_t = np.clip(f0 + f_drift * np.sin(2 * np.pi * n_cyc * t_grid + ph1), 1.5, 34.0)
        r0 = rng.uniform(r_lo, r_hi)
        r_t = np.clip(r0 + 0.008 * np.cos(2 * np.pi * rng.uniform(0.5, 1.8) * t_grid + ph2), 0.92, 0.990)
        w_t = 2.0 * np.pi * f_t / fs
        a1 = 2.0 * r_t * np.cos(w_t)
        a2 = -(r_t ** 2)

        ratio = np.sqrt((1.0 + r_t ** 2) / ((1.0 - r_t ** 2) * ((1.0 - r_t ** 2) ** 2 + 4.0 * (r_t ** 2) * (np.sin(w_t) ** 2))))
        t_std = target_std_sh if k < 4 else target_std_sel
        t_std *= rng.uniform(0.88, 1.12)
        env = 1.0 + env_depth * np.sin(2 * np.pi * rng.uniform(0.7, 2.4) * t_grid + rng.uniform(0, 2 * np.pi))
        q_t = (t_std / np.maximum(ratio, 1.0)) * np.clip(env, 0.45, 1.75)

        dynamics[0, k] = a1
        dynamics[1, k] = a2
        dynamics[2, k] = q_t

        eps = rng.normal(0.0, 1.0, size=T) * q_t
        z_prev2 = 0.0
        z_prev1 = 0.0
        for t in range(T):
            zt = a1[t] * z_prev1 + a2[t] * z_prev2 + eps[t]
            Z[k, t] = zt
            z_prev2 = z_prev1
            z_prev1 = zt

    return dynamics, Z


def sample_reference(rng, T, cfg):
    t_sec = np.arange(T, dtype=np.float64) / 200.0
    drift_amp = cfg.get('ref_drift', 24.0)
    w = rng.normal(0.0, 1.0, size=T)
    drift = np.zeros(T)
    alpha = 0.992
    for t in range(1, T):
        drift[t] = alpha * drift[t - 1] + w[t]
    drift = drift / (np.std(drift) + 1e-12) * drift_amp

    blink = np.zeros(T)
    n_blinks = rng.integers(2, 6)
    blink_amp = cfg.get('ref_blink', 48.0)
    for _ in range(n_blinks):
        t0 = rng.uniform(0.4, 9.6)
        width = rng.uniform(0.08, 0.18)
        amp = blink_amp * rng.uniform(0.6, 1.4) * rng.choice([-1.0, 1.0])
        blink += amp * np.exp(-0.5 * ((t_sec - t0) / width) ** 2)

    f_line = rng.choice([50.0, 60.0])
    line_amp = cfg.get('ref_line', 14.0) * rng.uniform(0.7, 1.3)
    ph = rng.uniform(0, 2 * np.pi)
    line = line_amp * np.sin(2.0 * np.pi * f_line * t_sec + ph)
    return drift + blink + line


def sample_gains(rng, C, P, cfg):
    u_std = cfg.get('u_std', 0.16)
    v_std = cfg.get('v_std', 0.14)
    tau = 2.0 * np.arange(P, dtype=np.float64) / (P - 1) - 1.0
    for _ in range(50):
        u = rng.normal(0.0, u_std, size=C)
        u -= u.mean()
        v = rng.normal(0.0, v_std, size=C)
        v -= v.mean()
        if np.max(np.abs(u)) < 0.45 and np.max(np.abs(v)) < 0.45:
            g = 1.0 + u[:, None] + v[:, None] * tau[None, :]
            if np.min(g) > 0.25:
                return g, u, v
    u = np.clip(u, -0.35, 0.35); u -= u.mean()
    v = np.clip(v, -0.35, 0.35); v -= v.mean()
    g = 1.0 + u[:, None] + v[:, None] * tau[None, :]
    return g, u, v


def sample_visibility(rng, C, P, cfg):
    p_base = cfg.get('vis_prob', 0.50)
    ch_bias = rng.uniform(-0.10, 0.10, size=(C, 1))
    t_grid = np.linspace(0, 2 * np.pi, P)
    t_bias = 0.08 * np.sin(rng.uniform(1.0, 3.0) * t_grid + rng.uniform(0, 2 * np.pi))[None, :]
    probs = np.clip(p_base + ch_bias + t_bias, 0.28, 0.78)
    vis = rng.random((C, P)) < probs
    min_vis = max(12, C // 3)
    for j in range(P):
        cnt = vis[:, j].sum()
        if cnt < min_vis:
            off = np.where(~vis[:, j])[0]
            pick = rng.choice(off, size=min_vis - cnt, replace=False)
            vis[pick, j] = True
    for c in range(C):
        cnt = vis[c].sum()
        if cnt < 12:
            off = np.where(~vis[c])[0]
            pick = rng.choice(off, size=12 - cnt, replace=False)
            vis[c, pick] = True
    return vis


def generate_window(rng, cue, cfg):
    T = 2000
    P = T // 20
    C = int(rng.integers(cfg.get('c_lo', 34), cfg.get('c_hi', 47) + 1))
    idx_pick = rng.choice(60, size=C, replace=False)
    names = [predefined_channels[i] for i in idx_pick]
    ch_idx, reg_idx, imp = layout(names, cue)
    if (reg_idx != 0).sum().item() == 0:
        names[0] = 'C3'
        ch_idx, reg_idx, imp = layout(names, cue)

    banks = make_banks(
        rng,
        overlap=cfg.get('overlap', 0.42),
        coarse_scale=cfg.get('coarse_scale', 0.68),
        fine_scale=cfg.get('fine_scale', 0.46),
    )
    model = select(SpatialLearner(60, 24, 8, 8, T).double(), banks, ch_idx, reg_idx, cue)
    model.eval()
    fields = exact_adjoint(model, ch_idx, reg_idx)

    dynamics, Z = sample_dynamics_and_Z(rng, T, cfg)
    S = fields[:, :4] @ Z[:4]
    D = fields[:, 4:] @ Z[4:]
    X = S + D

    r = sample_reference(rng, T, cfg)
    g, u, v = sample_gains(rng, C, P, cfg)
    visible = sample_visibility(rng, C, P, cfg)

    sig_lo, sig_hi = cfg.get('sigma_range', (1.45, 2.45))
    sigma = rng.uniform(sig_lo, sig_hi, size=C)

    g_rep = np.repeat(g, 20, axis=1)
    y_dev = g_rep * (X + r[None, :])
    y_obs = y_dev.copy()

    clean_mask = visible.copy()
    fault_rate = cfg.get('fault_rate', 0.08)
    fault_probs = cfg.get('fault_weights', [0.35, 0.30, 0.35])
    t_pkt = np.arange(20, dtype=np.float64)
    for j in range(P):
        vis_c = np.where(visible[:, j])[0]
        n_vis = len(vis_c)
        if n_vis <= 10:
            continue
        max_f = max(1, min(int(0.28 * n_vis), n_vis - 10))
        fault_mask = rng.random(n_vis) < fault_rate
        f_idx = np.where(fault_mask)[0]
        if len(f_idx) > max_f:
            f_idx = rng.choice(f_idx, size=max_f, replace=False)
        for ii in f_idx:
            c = vis_c[ii]
            clean_mask[c, j] = False
            sl = slice(20 * j, 20 * j + 20)
            ftype = rng.choice(3, p=fault_probs)
            if ftype == 0:
                amp = rng.choice([-1.0, 1.0]) * rng.uniform(22.0, 65.0)
                tau_d = rng.uniform(4.0, 18.0)
                y_obs[c, sl] += amp * np.exp(-t_pkt / tau_d) + rng.normal(0.0, rng.uniform(3.0, 8.0), size=20)
            elif ftype == 1:
                att = rng.uniform(0.05, 0.45)
                y_obs[c, sl] = att * y_dev[c, sl] + rng.normal(0.0, rng.uniform(3.0, 8.0), size=20)
            else:
                other = rng.choice([cc for cc in range(C) if cc != c])
                mix = rng.uniform(0.35, 0.75)
                y_obs[c, sl] = (1.0 - mix) * y_dev[c, sl] + mix * y_dev[other, sl] + rng.normal(0.0, rng.uniform(3.0, 8.0), size=20)

    y_obs += rng.normal(0.0, 1.0, size=(C, T)) * sigma[:, None]
    with torch.no_grad():
        mw = MaskedWindow().double()
        eeg = mw(torch.from_numpy(y_obs[None, :, :]), torch.from_numpy(~visible.reshape(1, -1)))[0].numpy()

    return {
        'model': model, 'ch_idx': ch_idx, 'reg_idx': reg_idx, 'imp': imp.numpy(),
        'fields': fields, 'dynamics': dynamics, 'sigma': sigma,
        'eeg': eeg, 'visible': visible, 'clean_mask': clean_mask,
        'Z': Z, 'S': S, 'D': D, 'X': X, 'g': g, 'r': r, 'cue': cue,
    }


def score_window(w, Z_hat):
    F = w['fields']
    S_hat = F[:, :4] @ Z_hat[:4]
    D_hat = F[:, 4:] @ Z_hat[4:]
    X_hat = S_hat + D_hat
    E = X_hat - w['X']

    m = w['imp']
    wt = 0.5 + 1.0 / (1.0 + np.exp(-8.0 * (m - 0.5)))
    loss_comb = float(np.mean(wt[:, None] * (E ** 2)))
    loss_sh = float(np.mean((S_hat - w['S']) ** 2))
    loss_sel = float(np.mean((D_hat - w['D']) ** 2))
    dE = E[:, 1:] - E[:, :-1]
    loss_inc = float(np.mean(dE ** 2))

    with torch.no_grad():
        fx_hat = w['model'](torch.from_numpy(X_hat[None, None, :, :] / 100.0), w['ch_idx'], w['reg_idx'])
        fx_tru = w['model'](torch.from_numpy(w['X'][None, None, :, :] / 100.0), w['ch_idx'], w['reg_idx'])
        loss_feat = float(torch.mean((fx_hat - fx_tru) ** 2).item())

    return np.array([loss_comb, loss_sh, loss_sel, loss_inc, loss_feat], dtype=np.float64)


def build_ar2_prior_banded(dynamics):
    _, K, T = dynamics.shape
    N = K * T
    ab = np.zeros((17, N), dtype=np.float64)
    a1 = dynamics[0]
    a2 = dynamics[1]
    inv_q2 = 1.0 / (dynamics[2] ** 2)

    diag = inv_q2.copy()
    diag[:, :-1] += (a1[:, 1:] ** 2) * inv_q2[:, 1:]
    diag[:, :-2] += (a2[:, 2:] ** 2) * inv_q2[:, 2:]
    ab[0] = diag.T.reshape(-1)

    off8 = np.zeros((K, T), dtype=np.float64)
    off8[:, :-1] = -a1[:, 1:] * inv_q2[:, 1:]
    off8[:, :-2] += a1[:, 2:] * a2[:, 2:] * inv_q2[:, 2:]
    ab[8] = off8.T.reshape(-1)

    off16 = np.zeros((K, T), dtype=np.float64)
    off16[:, :-2] = -a2[:, 2:] * inv_q2[:, 2:]
    ab[16] = off16.T.reshape(-1)
    return ab


def solve_z_given_g_w(eeg, fields, sigma, g, w_pkt, ab_prior):
    C, T = eeg.shape
    P = T // 20
    ab = ab_prior.copy()
    rhs = np.zeros((T, 8), dtype=np.float64)
    inv_sig2 = 1.0 / (sigma ** 2)

    for j in range(P):
        sl = slice(20 * j, 20 * j + 20)
        tau = w_pkt[:, j] * inv_sig2
        gj = g[:, j]
        tg = tau * gj
        denom = float(np.dot(tg, gj))
        if denom <= 1e-15:
            continue
        tg2 = tg * gj
        Ft_D = fields.T * gj[None, :]
        H = (Ft_D * tau[None, :]) @ Ft_D.T - np.outer(fields.T @ tg2, fields.T @ tg2) / denom
        yj = eeg[:, sl]
        proj = (tg @ yj) / denom
        rhs[sl] = (yj.T * tg[None, :] - proj[:, None] * tg2[None, :]) @ fields

        base = 8 * (20 * j)
        for col in range(8):
            idx = base + col + 8 * np.arange(20)
            for row in range(col, 8):
                ab[row - col, idx] += H[row, col]

    z_flat = la.solveh_banded(ab, rhs.reshape(-1), lower=True, overwrite_ab=True, overwrite_b=True)
    return z_flat.reshape(T, 8).T


def fit_affine_gains(y_frames, pred_signal, wt, tau_j, do_affine=True):
    C, P, _ = y_frames.shape
    s2 = np.sum(pred_signal ** 2, axis=2) * wt
    sy = np.sum(pred_signal * (y_frames - pred_signal), axis=2) * wt
    if do_affine:
        A00 = np.sum(s2, axis=1) + 1e-6
        A01 = np.sum(s2 * tau_j[None, :], axis=1)
        A11 = np.sum(s2 * (tau_j[None, :] ** 2), axis=1) + 1e-6
        b0 = np.sum(sy, axis=1)
        b1 = np.sum(sy * tau_j[None, :], axis=1)
        det = A00 * A11 - A01 * A01
        i00, i01, i11 = A11 / det, -A01 / det, A00 / det
        u0 = i00 * b0 + i01 * b1
        v0 = i01 * b0 + i11 * b1
        M = np.array([[np.sum(i00), np.sum(i01)], [np.sum(i01), np.sum(i11)]])
        lam = np.linalg.solve(M, np.array([np.sum(u0), np.sum(v0)]))
        u = np.clip(u0 - i00 * lam[0] - i01 * lam[1], -0.49, 0.49); u -= u.mean()
        v = np.clip(v0 - i01 * lam[0] - i11 * lam[1], -0.49, 0.49); v -= v.mean()
        return np.maximum(0.12, 1.0 + u[:, None] + v[:, None] * tau_j[None, :])
    else:
        A00 = np.sum(s2, axis=1) + 1e-6
        b0 = np.sum(sy, axis=1)
        i00 = 1.0 / A00
        u0 = i00 * b0
        lam = np.sum(u0) / np.sum(i00)
        u = np.clip(u0 - i00 * lam, -0.49, 0.49); u -= u.mean()
        return np.broadcast_to(np.maximum(0.12, 1.0 + u[:, None]), (C, P)).copy()


def ref_solver(eeg, visible, fields, dynamics, sigma, do_affine=True, do_fault=True):
    C, T = eeg.shape
    P = T // 20
    tau_j = 2.0 * np.arange(P, dtype=np.float64) / (P - 1) - 1.0
    ab_prior = build_ar2_prior_banded(dynamics)
    inv_sig2 = 1.0 / (sigma ** 2)
    y_frames = eeg.reshape(C, P, 20)

    # Stage 0: Robust pre-initialization of affine gain g and common reference r from raw visible data
    g = np.ones((C, P), dtype=np.float64)
    w_init = visible.astype(np.float64).copy()
    r = np.zeros((P, 20), dtype=np.float64)
    for _ in range(4):
        for j in range(P):
            vm = visible[:, j]
            if vm.any():
                r[j] = np.median(y_frames[vm, j] / g[vm, j, None], axis=0)
        resid0 = y_frames - g[:, :, None] * r[None, :, :]
        pkt_rms = np.sqrt(np.mean(resid0 ** 2, axis=2))
        med_r = float(np.median(pkt_rms[visible])) if visible.any() else 10.0
        w_init = np.where(visible, 1.0 / (1.0 + (pkt_rms / max(5.0, 1.6 * med_r)) ** 2), 0.0)
        g = fit_affine_gains(y_frames, np.broadcast_to(r[None, :, :], (C, P, 20)), w_init, tau_j, do_affine=do_affine)

    w_pkt = visible.astype(np.float64).copy()
    for it in range(9):
        Z = solve_z_given_g_w(eeg, fields, sigma, g, w_pkt, ab_prior)
        X = (fields @ Z).reshape(C, P, 20)

        for j in range(P):
            tau = w_pkt[:, j] * inv_sig2
            gj = g[:, j]
            tg = tau * gj
            denom = float(np.dot(tg, gj))
            if denom > 1e-12:
                r[j] = (tg @ (y_frames[:, j] - gj[:, None] * X[:, j])) / denom
            else:
                r[j] = 0.0

        pred_signal = X + r[None, :, :]
        resid = y_frames - g[:, :, None] * pred_signal
        pkt_mse = np.mean((resid / sigma[:, None, None]) ** 2, axis=2)

        if do_fault:
            # Clean packet has 20*pkt_mse ~ chi2(20), E[pkt_mse] ~ 1.0, P(pkt_mse > 2.0) < 0.005
            vis_vals = pkt_mse[visible]
            med_mse = float(np.median(vis_vals)) if len(vis_vals) > 0 else 1.0
            base_s = max(1.0, 1.08 * med_mse) if it >= 2 else max(1.15, 1.25 * med_mse)
            # Smooth Cauchy/Tukey transition: keep clean packets at ~1.0, sharply reject > 2.2x
            excess = np.maximum(0.0, pkt_mse / base_s - 1.55)
            w_new = np.where(visible, 1.0 / (1.0 + (excess * 2.2) ** 3), 0.0)
            if it >= 2:
                w_new = np.where((pkt_mse > max(2.4, 2.5 * med_mse)) & visible, 1e-5 / (1.0 + pkt_mse), w_new)
            w_pkt = w_new
        else:
            w_pkt = visible.astype(np.float64)

        g = fit_affine_gains(y_frames, pred_signal, w_pkt * inv_sig2[:, None], tau_j, do_affine=do_affine)

    return solve_z_given_g_w(eeg, fields, sigma, g, w_pkt, ab_prior)


def strong_d_frame_wls(eeg, visible, fields, dynamics, sigma):
    """Strong Baseline D: exact adjoint + affine gain + packet faults, but per-sample WLS (no AR(2) smoothing)."""
    C, T = eeg.shape
    P = T // 20
    tau_j = 2.0 * np.arange(P, dtype=np.float64) / (P - 1) - 1.0
    inv_sig2 = 1.0 / (sigma ** 2)
    y_frames = eeg.reshape(C, P, 20)
    # Estimate marginal prior variance per mode for ridge
    q2 = np.mean(dynamics[2] ** 2, axis=1)
    r_est = np.sqrt(np.clip(-np.mean(dynamics[1], axis=1), 0.01, 0.995))
    prior_var = np.maximum(10.0, q2 / np.maximum(0.02, (1.0 - r_est ** 2) ** 2))
    lam_reg = np.diag(1.0 / prior_var)

    g = np.ones((C, P), dtype=np.float64)
    w_pkt = visible.astype(np.float64).copy()
    r = np.zeros((P, 20), dtype=np.float64)
    Z = np.zeros((8, T), dtype=np.float64)

    for _ in range(3):
        for j in range(P):
            vm = visible[:, j]
            if vm.any():
                r[j] = np.median(y_frames[vm, j] / g[vm, j, None], axis=0)
        resid0 = y_frames - g[:, :, None] * r[None, :, :]
        pkt_rms = np.sqrt(np.mean(resid0 ** 2, axis=2))
        med_r = float(np.median(pkt_rms[visible])) if visible.any() else 10.0
        w_init = np.where(visible, 1.0 / (1.0 + (pkt_rms / max(5.0, 1.6 * med_r)) ** 2), 0.0)
        g = fit_affine_gains(y_frames, np.broadcast_to(r[None, :, :], (C, P, 20)), w_init, tau_j, do_affine=True)

    for it in range(5):
        for j in range(P):
            sl = slice(20 * j, 20 * j + 20)
            tau = w_pkt[:, j] * inv_sig2
            gj = g[:, j]; tg = tau * gj; denom = float(np.dot(tg, gj))
            if denom <= 1e-12:
                continue
            tg2 = tg * gj
            Ft_D = fields.T * gj[None, :]
            H = (Ft_D * tau[None, :]) @ Ft_D.T - np.outer(fields.T @ tg2, fields.T @ tg2) / denom + lam_reg
            yj = eeg[:, sl]
            proj = (tg @ yj) / denom
            rhs = fields.T @ (yj * tg[:, None] - tg2[:, None] * proj[None, :])
            Z[:, sl] = np.linalg.solve(H, rhs)
        X = (fields @ Z).reshape(C, P, 20)
        for j in range(P):
            tau = w_pkt[:, j] * inv_sig2; gj = g[:, j]; tg = tau * gj; denom = float(np.dot(tg, gj))
            r[j] = (tg @ (y_frames[:, j] - gj[:, None] * X[:, j])) / denom if denom > 1e-12 else 0.0
        pred = X + r[None, :, :]
        pkt_mse = np.mean(((y_frames - g[:, :, None] * pred) / sigma[:, None, None]) ** 2, axis=2)
        med_mse = float(np.median(pkt_mse[visible])) if visible.any() else 1.0
        w_pkt = np.where((pkt_mse > max(2.4, 2.5 * med_mse)) & visible, 1e-4, visible.astype(np.float64))
        g = fit_affine_gains(y_frames, pred, w_pkt * inv_sig2[:, None], tau_j, do_affine=True)
    return Z


REGIMES = [
    # Affective (cue=0)
    ("aff_01_nominal",       0, dict(c_lo=36, c_hi=46, overlap=0.40, sigma_range=(1.45, 2.35), u_std=0.14, v_std=0.12, ref_drift=22.0, ref_blink=42.0, ref_line=12.0, fault_rate=0.07, vis_prob=0.52)),
    ("aff_02_gain_ref",      0, dict(c_lo=34, c_hi=44, overlap=0.42, sigma_range=(1.55, 2.50), u_std=0.21, v_std=0.20, ref_drift=34.0, ref_blink=68.0, ref_line=20.0, fault_rate=0.08, vis_prob=0.50)),
    ("aff_03_collinear",     0, dict(c_lo=34, c_hi=44, overlap=0.72, sigma_range=(1.45, 2.35), u_std=0.15, v_std=0.14, ref_drift=24.0, ref_blink=46.0, ref_line=13.0, fault_rate=0.08, vis_prob=0.50)),
    ("aff_04_heavy_faults",  0, dict(c_lo=36, c_hi=46, overlap=0.44, sigma_range=(1.45, 2.35), u_std=0.16, v_std=0.15, ref_drift=25.0, ref_blink=52.0, ref_line=14.0, fault_rate=0.15, vis_prob=0.50)),
    # Motor (cue=1)
    ("mot_05_sparse_vis",    1, dict(c_lo=34, c_hi=42, overlap=0.46, sigma_range=(1.45, 2.35), u_std=0.16, v_std=0.14, ref_drift=24.0, ref_blink=46.0, ref_line=13.0, fault_rate=0.08, vis_prob=0.45)),
    ("mot_06_nonstat_chirp", 1, dict(c_lo=36, c_hi=46, overlap=0.46, sigma_range=(1.55, 2.45), u_std=0.16, v_std=0.15, ref_drift=25.0, ref_blink=52.0, ref_line=15.0, fault_rate=0.09, vis_prob=0.50, f_drift=2.6, env_depth=0.55)),
    ("mot_07_bridge_offset", 1, dict(c_lo=34, c_hi=44, overlap=0.44, sigma_range=(1.45, 2.40), u_std=0.17, v_std=0.16, ref_drift=26.0, ref_blink=56.0, ref_line=16.0, fault_rate=0.14, fault_weights=[0.45, 0.10, 0.45], vis_prob=0.50)),
    ("mot_08_low_channels",  1, dict(c_lo=30, c_hi=33, overlap=0.46, sigma_range=(1.40, 2.25), u_std=0.16, v_std=0.14, ref_drift=24.0, ref_blink=46.0, ref_line=13.0, fault_rate=0.08, vis_prob=0.52)),
    # Residual (cue=2)
    ("res_09_full_weight",   2, dict(c_lo=36, c_hi=46, overlap=0.44, sigma_range=(1.50, 2.40), u_std=0.16, v_std=0.15, ref_drift=25.0, ref_blink=50.0, ref_line=14.0, fault_rate=0.08, vis_prob=0.50)),
    ("res_10_heterosced",    2, dict(c_lo=34, c_hi=44, overlap=0.44, sigma_range=(1.00, 3.45), u_std=0.17, v_std=0.15, ref_drift=25.0, ref_blink=52.0, ref_line=15.0, fault_rate=0.09, vis_prob=0.50)),
    ("res_11_highfreq_inc",  2, dict(c_lo=36, c_hi=46, overlap=0.44, sigma_range=(1.45, 2.35), u_std=0.16, v_std=0.15, ref_drift=25.0, ref_blink=55.0, ref_line=18.0, fault_rate=0.09, vis_prob=0.50, freq_sh=[3.8, 7.2, 11.5, 16.5], freq_sel=[5.5, 9.6, 14.2, 21.0])),
    ("res_12_compound",      2, dict(c_lo=32, c_hi=42, overlap=0.58, sigma_range=(1.55, 2.55), u_std=0.19, v_std=0.18, ref_drift=28.0, ref_blink=60.0, ref_line=17.0, fault_rate=0.12, vis_prob=0.48)),
]

CEIL_POOL = np.array([1.38, 1.11, 1.19, 0.86, 0.099])
CEIL_WORST = np.array([1.79, 1.395, 1.395, 0.98, 0.129])
NAMES = ["Combined", "Shared", "Selected", "Increment", "Features"]


def run_eval(n_per_regime=6):
    rng = np.random.default_rng(20260403)
    keys = ["GENIE", "REF_SOLVER", "STRONG_A_STATIC_GAIN", "STRONG_C_NO_FAULT", "STRONG_D_NO_RTS"]
    losses = {k: np.zeros((12, n_per_regime, 5)) for k in keys}
    t0 = time.perf_counter()
    for r_i, (rname, cue, cfg) in enumerate(REGIMES):
        for w_i in range(n_per_regime):
            w = generate_window(rng, cue, cfg)
            ab_prior = build_ar2_prior_banded(w['dynamics'])
            losses["GENIE"][r_i, w_i] = score_window(w, solve_z_given_g_w(w['eeg'], w['fields'], w['sigma'], w['g'], w['clean_mask'].astype(np.float64), ab_prior))
            losses["REF_SOLVER"][r_i, w_i] = score_window(w, ref_solver(w['eeg'], w['visible'], w['fields'], w['dynamics'], w['sigma'], do_affine=True, do_fault=True))
            losses["STRONG_A_STATIC_GAIN"][r_i, w_i] = score_window(w, ref_solver(w['eeg'], w['visible'], w['fields'], w['dynamics'], w['sigma'], do_affine=False, do_fault=True))
            losses["STRONG_C_NO_FAULT"][r_i, w_i] = score_window(w, ref_solver(w['eeg'], w['visible'], w['fields'], w['dynamics'], w['sigma'], do_affine=True, do_fault=False))
            losses["STRONG_D_NO_RTS"][r_i, w_i] = score_window(w, strong_d_frame_wls(w['eeg'], w['visible'], w['fields'], w['dynamics'], w['sigma']))
        print(f"{rname:22s} | GEN:{np.round(np.sqrt(losses['GENIE'][r_i].mean(0)), 3)} | REF:{np.round(np.sqrt(losses['REF_SOLVER'][r_i].mean(0)), 3)}")

    for k in keys:
        arr = losses[k]
        reg_scores = np.sqrt(arr.mean(axis=1))
        pooled = np.sqrt(arr.mean(axis=(0, 1)))
        worst = reg_scores.max(axis=0)
        print(f"\n=== {k} ===")
        for i, nm in enumerate(NAMES):
            hr_p = 100.0 * (CEIL_POOL[i] - pooled[i]) / CEIL_POOL[i]
            hr_w = 100.0 * (CEIL_WORST[i] - worst[i]) / CEIL_WORST[i]
            print(f"  {nm:10s}: pooled={pooled[i]:.4f} (ceil {CEIL_POOL[i]}, hr={hr_p:+.1f}%) | worst={worst[i]:.4f} (ceil {CEIL_WORST[i]}, hr={hr_w:+.1f}%)")
    print(f"\nElapsed: {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    run_eval(n_per_regime=6)
