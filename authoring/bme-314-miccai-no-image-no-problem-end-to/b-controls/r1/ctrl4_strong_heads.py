"""Control 4 (strong-competent-baseline) heads:
A genuinely competent, bug-free, two-stage classical + parametric GPU solver:
1. Polarity mismatch calibration (a, b) shared across slices from central lines {15,16,17}.
2. Robust k-t temporal-harmonic + spatial-smoothness iterative completion with Huber
   outlier downweighting on outer lines (handles gating & phase faults) and background
   phase demodulation.
3. Parametric elliptical + 2nd-order bias-field + scalar blood contrast refinement via
   Adam on GPU, followed by exact 7-part anatomical topology projection.

Designed to represent the strong 30-50 turn baseline (two-stage decoupled k-t recon +
parametric elliptical fit without joint full-physics Gauss-Newton inversion of 6-harmonic
anatomy + spatially-affine complex blood flow + tangential fault projection).
"""

import math
import torch
import torch.nn.functional as F
from operators import fft2c_mri, ifft2c_mri


def _neighbors(mask):
    out = torch.zeros_like(mask)
    out[..., 1:, :] |= mask[..., :-1, :]
    out[..., :-1, :] |= mask[..., 1:, :]
    out[..., :, 1:] |= mask[..., :, :-1]
    out[..., :, :-1] |= mask[..., :, 1:]
    return out


def _calibrate_polarity(hybrid, mask, r_norm):
    """Estimate (a(b,t), b(b,t)) shared across slices from w in {15, 16, 17}."""
    h15 = hybrid[..., 15]
    h16 = hybrid[..., 16]
    h17 = hybrid[..., 17]
    # Sum cross-product across both slices
    prod = ((h15 + h17) * h16.conj()).sum(dim=1, keepdim=True)  # (B, 1, T, H)
    w = prod.abs().clamp_min(1e-7)
    u = r_norm.view(1, 1, 1, -1)
    u_bar = (w * u).sum(dim=-1, keepdim=True) / w.sum(dim=-1, keepdim=True)
    du = u - u_bar
    b_est = (prod[..., 1:] * prod[..., :-1].conj()).sum(dim=-1, keepdim=True).angle() * 8.0
    for _ in range(3):
        corr = prod * torch.exp(-1j * b_est * du)
        a_est = corr.sum(dim=-1, keepdim=True).angle()
        err = (corr * torch.exp(-1j * a_est)).imag
        b_est = b_est + (err * du).sum(dim=-1, keepdim=True) / (w * du * du).sum(dim=-1, keepdim=True).clamp_min(1e-3)
    phase = (a_est + b_est * du).unsqueeze(-1)  # (B, 1, T, H, 1)
    odd_mask = (torch.arange(hybrid.shape[-1], device=hybrid.device) % 2 == 1).view(1, 1, 1, 1, -1)
    return torch.where(odd_mask & mask, hybrid * torch.exp(-1j * phase), hybrid)


def _robust_kt_recon(hybrid_cal, mask):
    """Phase-demodulated robust k-t harmonic completion with outer-line fault rejection."""
    B, S, T, H, W = hybrid_cal.shape
    device = hybrid_cal.device

    # Estimate temporal background phase from central line w=16 to unwrap secular drift
    h16 = hybrid_cal[..., 16]  # (B, S, T, H)
    # Reference frame 0; track frame-to-frame global phase difference
    dphi = (h16[:, :, 1:] * h16[:, :, :-1].conj()).sum(dim=-1).angle()  # (B, S, T-1)
    phi_t = torch.cat([torch.zeros(B, S, 1, device=device), torch.cumsum(dphi, dim=-1)], dim=-1)
    demod = torch.exp(-1j * phi_t)[..., None, None]
    hyb_d = hybrid_cal * demod

    # Temporal harmonic basis (DC + 1st + 2nd harmonics = 5 real basis functions for T=8)
    t_idx = torch.arange(T, device=device, dtype=torch.float32)
    ang = 2.0 * math.pi * t_idx / T
    basis = torch.stack(
        [
            torch.ones_like(ang),
            torch.cos(ang),
            torch.sin(ang),
            torch.cos(2.0 * ang),
            torch.sin(2.0 * ang),
        ],
        dim=-1,
    )  # (T, 5)
    reg = torch.diag(torch.tensor([1e-4, 0.03, 0.03, 0.18, 0.18], device=device))

    # IRLS over outer lines: fit harmonic model per (b, s, r, w) with Huber weights
    m_col = mask.squeeze(-2).float()  # (B, S, T, W)
    outer = torch.ones(W, device=device, dtype=torch.bool)
    outer[15:18] = False
    w_irls = m_col.clone()  # (B, S, T, W)

    # Reshape to solve batched 5x5 systems for all (B, S, W)
    # hyb_d: (B, S, T, H, W) -> (B*S*W, T, H)
    y_mat = hyb_d.permute(0, 1, 4, 2, 3).reshape(B * S * W, T, H)
    w_vec = w_irls.permute(0, 1, 3, 2).reshape(B * S * W, T)
    is_outer = outer.view(1, 1, W).expand(B, S, W).reshape(B * S * W)
    # Stronger regularization on high-frequency outer columns
    w_dist = (torch.arange(W, device=device, dtype=torch.float32) - 16.0).abs()
    col_reg_scale = (1.0 + 0.35 * (w_dist - 1.0).clamp_min(0.0) ** 2).view(1, 1, W).expand(B, S, W).reshape(B * S * W)

    for it in range(5):
        # Normal equations: (B^T diag(w) B + reg) c = B^T diag(w) y
        bw = basis.unsqueeze(0) * w_vec.unsqueeze(-1)  # (N, T, 5)
        ata = torch.bmm(bw.transpose(1, 2), basis.unsqueeze(0).expand(B * S * W, -1, -1))
        ata = ata + reg.unsqueeze(0) * col_reg_scale[:, None, None]
        aty_r = torch.bmm(bw.transpose(1, 2), y_mat.real)
        aty_i = torch.bmm(bw.transpose(1, 2), y_mat.imag)
        coef_r = torch.linalg.solve(ata, aty_r)
        coef_i = torch.linalg.solve(ata, aty_i)
        pred_r = torch.bmm(basis.unsqueeze(0).expand(B * S * W, -1, -1), coef_r)
        pred_i = torch.bmm(basis.unsqueeze(0).expand(B * S * W, -1, -1), coef_i)
        pred = torch.complex(pred_r, pred_i)

        if it < 4:
            res = (y_mat - pred).abs().square().mean(dim=-1).sqrt()  # (N, T)
            scale = (pred.abs().square().mean(dim=-1).sqrt() * 0.12 + 0.025).clamp_min(0.02)
            huber = (scale / res.clamp_min(1e-6)).clamp(0.05, 1.0)
            m_flat = m_col.permute(0, 1, 3, 2).reshape(B * S * W, T)
            w_vec = torch.where(is_outer[:, None], m_flat * huber * huber, m_flat)

    hyb_filled = pred.reshape(B, S, W, T, H).permute(0, 1, 3, 4, 2)
    # Re-apply temporal background phase
    hyb_clean = hyb_filled * torch.exp(1j * phi_t)[..., None, None]
    # Keep clean central lines; blend outer lines using IRLS confidence
    w_final = w_vec.reshape(B, S, W, T).permute(0, 1, 3, 2).unsqueeze(-2)
    hyb_out = torch.where(
        ~outer.view(1, 1, 1, 1, W),
        0.85 * hybrid_cal + 0.15 * hyb_clean,
        w_final * hybrid_cal + (1.0 - w_final) * hyb_clean,
    )
    img = ifft2c_mri(hyb_out, axes=(-1,))
    k_full = fft2c_mri(img)
    return img, k_full


def _fit_elliptical_anatomy(img, y, x):
    """Fit parametric elliptical cavity + epicardium + smooth shading to reconstructed magnitude."""
    B, S, T, H, W = img.shape
    device = img.device
    mag = img.abs().detach()
    N = B * S * T
    mag_n = mag.reshape(N, H, W)

    # Initial center & radii from central moments
    win = ((y.abs() <= 12) & (x.abs() <= 12)).float()
    wm = mag_n * win
    mass = wm.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
    cy = ((wm * y).sum(dim=(-2, -1)) / mass.squeeze(-1).squeeze(-1)).clamp(-4.0, 4.0)
    cx = ((wm * x).sum(dim=(-2, -1)) / mass.squeeze(-1).squeeze(-1)).clamp(-4.0, 4.0)

    # Smooth center across T
    cy = cy.reshape(B, S, T)
    cx = cx.reshape(B, S, T)
    cy = (0.5 * cy + 0.25 * (cy.roll(1, 2) + cy.roll(-1, 2))).reshape(N)
    cx = (0.5 * cx + 0.25 * (cx.roll(1, 2) + cx.roll(-1, 2))).reshape(N)

    # Differentiable elliptical model with quadratic log-gain shading & scalar blood contrast
    with torch.enable_grad():
        p_cy = cy.clone().requires_grad_(True)
        p_cx = cx.clone().requires_grad_(True)
        p_re = torch.full((N,), 5.2, device=device, requires_grad=True)
        p_w = torch.full((N,), 3.0, device=device, requires_grad=True)
        p_e2c = torch.zeros((N,), device=device, requires_grad=True)
        p_e2s = torch.zeros((N,), device=device, requires_grad=True)
        p_w1c = torch.zeros((N,), device=device, requires_grad=True)
        p_w1s = torch.zeros((N,), device=device, requires_grad=True)
        p_logg = torch.zeros((N, 6), device=device, requires_grad=True)
        p_alpha = torch.full((N,), 0.43, device=device, requires_grad=True)
        p_pv = torch.full((N,), 0.30, device=device, requires_grad=True)

        yn = y / 16.0
        xn = x / 16.0
        basis_g = torch.stack([torch.ones_like(yn), yn, xn, yn * yn - 1.0 / 3.0, yn * xn, xn * xn - 1.0 / 3.0], dim=0)  # (6, H, W)

        opt = torch.optim.Adam(
            [p_cy, p_cx, p_re, p_w, p_e2c, p_e2s, p_w1c, p_w1s, p_logg, p_alpha, p_pv],
            lr=0.08,
        )
        for _ in range(45):
            opt.zero_grad(set_to_none=True)
            dy = y.unsqueeze(0) - p_cy[:, None, None]
            dx = x.unsqueeze(0) - p_cx[:, None, None]
            rho = torch.sqrt(dy * dy + dx * dx + 1e-6)
            th = torch.atan2(dy, dx)
            re_th = p_re.clamp(2.5, 8.5)[:, None, None] * (
                1.0
                + p_e2c.clamp(-0.25, 0.25)[:, None, None] * torch.cos(2.0 * th)
                + p_e2s.clamp(-0.25, 0.25)[:, None, None] * torch.sin(2.0 * th)
            )
            w_th = p_w.clamp(1.8, 5.0)[:, None, None] * (
                1.0
                + p_w1c.clamp(-0.25, 0.25)[:, None, None] * torch.cos(th)
                + p_w1s.clamp(-0.25, 0.25)[:, None, None] * torch.sin(th)
            )
            rp_th = re_th + w_th
            pv = p_pv.clamp(0.18, 0.55)[:, None, None]
            u = torch.sigmoid((re_th - rho) / pv)
            v = torch.sigmoid((rp_th - rho) / pv)
            logg = torch.einsum("nc,chw->nhw", p_logg, basis_g).clamp(-1.5, 1.5)
            g = torch.exp(logg)
            alp = p_alpha.clamp(0.28, 0.60)[:, None, None]
            pred_mag = g * (u + alp * (v - u))
            loss_data = (pred_mag - mag_n).square().mean()
            # Mild temporal smoothness on radii & center
            re_t = p_re.reshape(B, S, T)
            cy_t = p_cy.reshape(B, S, T)
            cx_t = p_cx.reshape(B, S, T)
            loss_reg = (
                0.002 * (re_t - re_t.roll(1, 2)).square().mean()
                + 0.002 * ((cy_t - cy_t.roll(1, 2)).square().mean() + (cx_t - cx_t.roll(1, 2)).square().mean())
                + 0.005 * p_logg[:, 1:].square().mean()
            )
            (loss_data + loss_reg).backward()
            opt.step()

    with torch.no_grad():
        dy = y.unsqueeze(0) - p_cy.detach()[:, None, None]
        dx = x.unsqueeze(0) - p_cx.detach()[:, None, None]
        rho = torch.sqrt(dy * dy + dx * dx + 1e-6)
        th = torch.atan2(dy, dx)
        re_th = p_re.detach().clamp(2.5, 8.5)[:, None, None] * (
            1.0
            + p_e2c.detach().clamp(-0.25, 0.25)[:, None, None] * torch.cos(2.0 * th)
            + p_e2s.detach().clamp(-0.25, 0.25)[:, None, None] * torch.sin(2.0 * th)
        )
        w_th = p_w.detach().clamp(1.8, 5.0)[:, None, None] * (
            1.0
            + p_w1c.detach().clamp(-0.25, 0.25)[:, None, None] * torch.cos(th)
            + p_w1s.detach().clamp(-0.25, 0.25)[:, None, None] * torch.sin(th)
        )
        rp_th = re_th + w_th
        pv = p_pv.detach().clamp(0.18, 0.55)[:, None, None]
        p = torch.sigmoid((re_th - rho) / pv).reshape(B, S, T, H, W)
        q = torch.sigmoid((rp_th - rho) / pv).reshape(B, S, T, H, W)
        q = torch.maximum(p, q)
        cy_f = p_cy.detach().clamp(-4.0, 4.0).reshape(B, S, T)
        cx_f = p_cx.detach().clamp(-4.0, 4.0).reshape(B, S, T)

        # Exact 7-part topology projection
        seed = (y == cy_f.round()[..., None, None]) & (x == cx_f.round()[..., None, None])
        inner_ok = (y > -15) & (y < 14) & (x > -15) & (x < 14)
        outer_ok = (y > -16) & (y < 15) & (x > -16) & (x < 15)
        cav = seed.clone()
        cand_c = (p >= 0.5) & inner_ok
        for _ in range(32):
            cav = cav | (_neighbors(cav) & cand_c)
        epi = cav | _neighbors(cav)
        cand_e = ((q >= 0.5) & outer_ok) | epi
        for _ in range(32):
            epi = epi | (_neighbors(epi) & cand_e)
        below = 0.5 - 1e-6
        p = torch.where(cav, p.clamp_min(0.5), p.clamp_max(below))
        q = torch.where(epi, q.clamp_min(0.5), q.clamp_max(below))
        q = torch.maximum(p, q)
    return p, q


def decode(latent):
    hybrid, mask, shape = latent
    B, S, T, H, W = shape
    device = hybrid.device
    y = (torch.arange(H, device=device, dtype=torch.float32) - 16.0)[:, None].expand(H, W)
    x = (torch.arange(W, device=device, dtype=torch.float32) - 16.0)[None, :].expand(H, W)
    r_norm = (torch.arange(H, device=device, dtype=torch.float32) - 16.0) / 8.0

    with torch.no_grad():
        hyb_cal = _calibrate_polarity(hybrid, mask, r_norm)
        img, k_full = _robust_kt_recon(hyb_cal, mask)

    p, q = _fit_elliptical_anatomy(img, y, x)
    return p, q, k_full
