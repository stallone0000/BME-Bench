"""Control 4 heads: Bias-corrected adaptive contour extraction with Fourier & temporal smoothing."""

import math
import torch


def _smooth_contours(r_raw: torch.Tensor, min_r: float, max_r: float) -> torch.Tensor:
    """Apply angular (m<=3) and temporal (f<=2) low-pass Fourier smoothing to polar radii (B,S,T,N_ang)."""
    # Angular FFT along dim=-1
    ang_f = torch.fft.rfft(r_raw, dim=-1)
    ang_f[..., 4:] = 0.0
    r_ang = torch.fft.irfft(ang_f, n=r_raw.shape[-1], dim=-1)
    # Temporal FFT along dim=2 (periodic T=8)
    t_f = torch.fft.rfft(r_ang, dim=2)
    t_f[:, :, 3:, :] = 0.0
    r_smooth = torch.fft.irfft(t_f, n=r_raw.shape[2], dim=2)
    return r_smooth.clamp(min_r, max_r)


@torch.no_grad()
def decode(latent):
    img_rec = latent["img_rec"]
    k_rec = latent["k_rec"]
    B, S, T, H, W = latent["shape"]
    dev = img_rec.device

    mag = img_rec.abs().to(torch.float32)  # (B, S, T, H, W)
    y = torch.arange(H, device=dev, dtype=torch.float32) - 16.0
    x = torch.arange(W, device=dev, dtype=torch.float32) - 16.0
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    yn = yy / 16.0
    xn = xx / 16.0

    # 1. Estimate per-slice temporal-mean receive bias via low-order weighted polynomial fit on bright core
    mag_mean_t = mag.mean(dim=2)  # (B, S, H, W)
    p95 = mag_mean_t.flatten(2).quantile(0.96, dim=-1).view(B, S, 1, 1).clamp(min=1e-6)
    core_wt = (mag_mean_t > 0.68 * p95).to(torch.float32)  # rough cavity pixels

    # Fit linear log-bias [1, yn, xn] on cavity pixels per (B, S)
    ones = torch.ones_like(yn)
    Phi = torch.stack([ones, yn, xn], dim=-1).reshape(H * W, 3)  # (HW, 3)
    log_m = torch.log(mag_mean_t.clamp(min=1e-4)).reshape(B * S, H * W)
    w_vec = core_wt.reshape(B * S, H * W)
    # Solve (Phi^T W Phi + reg I) c = Phi^T W y
    reg = torch.diag(torch.tensor([1e-3, 1.5, 1.5], device=dev))
    Phi_w = Phi.unsqueeze(0) * w_vec.unsqueeze(-1)  # (BS, HW, 3)
    A = torch.bmm(Phi_w.transpose(1, 2), Phi.unsqueeze(0).expand(B * S, -1, -1)) + reg.unsqueeze(0)
    rhs = torch.bmm(Phi_w.transpose(1, 2), log_m.unsqueeze(-1))
    coef = torch.linalg.solve(A, rhs).squeeze(-1)  # (BS, 3)
    # Keep only linear slope for bias correction (preserve mean intensity scale via exp(c0))
    log_bias = (coef[:, 1:2] * yn.reshape(1, H * W) + coef[:, 2:3] * xn.reshape(1, H * W)).clamp(-0.6, 0.6)
    bias_est = torch.exp(log_bias).view(B, S, 1, H, W)
    mag_corr = mag / bias_est

    # 2. Estimate smooth cyclic center (cy, cx) per (B, S, T)
    peak_bst = mag_corr.flatten(3).quantile(0.97, dim=-1).view(B, S, T, 1, 1).clamp(min=1e-6)
    norm_m = mag_corr / peak_bst
    c_wt = torch.clamp(norm_m - 0.65, min=0.0) ** 2
    c_sum = c_wt.sum(dim=(-2, -1)).clamp(min=1e-6)
    cy = (c_wt * yy).sum(dim=(-2, -1)) / c_sum
    cx = (c_wt * xx).sum(dim=(-2, -1)) / c_sum
    # Temporal low-pass filter on center (f <= 2)
    cy_f = torch.fft.rfft(cy, dim=2)
    cy_f[:, :, 3:] = 0.0
    cy = torch.fft.irfft(cy_f, n=T, dim=2).clamp(-3.2, 3.2)
    cx_f = torch.fft.rfft(cx, dim=2)
    cx_f[:, :, 3:] = 0.0
    cx = torch.fft.irfft(cx_f, n=T, dim=2).clamp(-3.2, 3.2)

    # 3. Ray-cast polar profile along N_ang=32 angles and N_rad=48 radial steps from r=0.5..13.5
    N_ang = 32
    N_rad = 52
    angles = torch.linspace(0.0, 2.0 * math.pi, N_ang + 1, device=dev)[:-1]  # (N_ang,)
    radii = torch.linspace(0.5, 13.5, N_rad, device=dev)  # (N_rad,)

    # Build grid_sample coordinates in [-1, 1] for pixel centers 0..31 (align_corners=True)
    # Pixel index = coord + 16.0; normalized = 2 * idx / (W - 1) - 1
    sin_a = torch.sin(angles).view(1, 1, 1, N_ang, 1)
    cos_a = torch.cos(angles).view(1, 1, 1, N_ang, 1)
    rad_v = radii.view(1, 1, 1, 1, N_rad)

    py = cy.unsqueeze(-1).unsqueeze(-1) + sin_a * rad_v + 16.0
    px = cx.unsqueeze(-1).unsqueeze(-1) + cos_a * rad_v + 16.0
    gy = 2.0 * py / (H - 1) - 1.0
    gx = 2.0 * px / (W - 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1).reshape(B * S * T, N_ang, N_rad, 2)

    prof = torch.nn.functional.grid_sample(
        norm_m.reshape(B * S * T, 1, H, W),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).view(B, S, T, N_ang, N_rad)

    # Adaptive thresholds: cavity plateau (~0.98) -> myo (~0.43) -> bg (0.0)
    # Midpoint endo ~ 0.71, midpoint epi ~ 0.215
    thr_endo = 0.70
    thr_epi = 0.215

    # Find first downward crossing along each ray via smooth subpixel interpolation
    below_endo = (prof < thr_endo).to(torch.float32)
    # Cumulative max along radius so once below threshold it stays 1
    crossed_endo = torch.cummax(below_endo, dim=-1).values
    r_endo_raw = radii[0] + (1.0 - crossed_endo).sum(dim=-1) * (radii[1] - radii[0])

    below_epi = (prof < thr_epi).to(torch.float32)
    crossed_epi = torch.cummax(below_epi, dim=-1).values
    r_epi_raw = radii[0] + (1.0 - crossed_epi).sum(dim=-1) * (radii[1] - radii[0])

    # Smooth contours in angle (m<=3) and time (f<=2)
    r_endo_a = _smooth_contours(r_endo_raw, 2.4, 9.0)
    wall_a = _smooth_contours((r_epi_raw - r_endo_a).clamp(1.7, 5.5), 1.75, 5.2)
    r_epi_a = r_endo_a + wall_a

    # Prevent border contact: clamp max extent <= 13.5 from origin
    max_center = torch.maximum(cy.abs(), cx.abs()).unsqueeze(-1)
    r_cap = (13.5 - max_center).clamp(min=4.5)
    r_epi_a = torch.minimum(r_epi_a, r_cap)
    r_endo_a = torch.minimum(r_endo_a, (r_epi_a - 1.75).clamp(min=2.2))

    # Evaluate polar contours on the 32x32 pixel grid via angular Fourier synthesis
    dy = yy.view(1, 1, 1, H, W) - cy.view(B, S, T, 1, 1)
    dx = xx.view(1, 1, 1, H, W) - cx.view(B, S, T, 1, 1)
    rho = torch.sqrt(dy * dy + dx * dx + 1e-12)
    theta = torch.atan2(dy, dx)

    def eval_polar(r_samples: torch.Tensor) -> torch.Tensor:
        # r_samples: (B, S, T, N_ang) -> Fourier modes m=0..3
        F = torch.fft.rfft(r_samples, dim=-1) / N_ang
        out = F[..., 0].real.view(B, S, T, 1, 1).expand(B, S, T, H, W).clone()
        for m in (1, 2, 3):
            cm = 2.0 * F[..., m].real.view(B, S, T, 1, 1)
            sm = -2.0 * F[..., m].imag.view(B, S, T, 1, 1)
            out = out + cm * torch.cos(m * theta) + sm * torch.sin(m * theta)
        return out

    r_endo_grid = eval_polar(r_endo_a)
    r_epi_grid = torch.maximum(eval_polar(r_epi_a), r_endo_grid + 1.70)

    inv_pv = 1.0 / (math.sqrt(2.0) * 0.37)
    p = 0.5 * (1.0 + torch.erf((r_endo_grid - rho) * inv_pv))
    q = 0.5 * (1.0 + torch.erf((r_epi_grid - rho) * inv_pv))
    p = torch.minimum(p, q).clamp(0.0, 1.0).to(torch.float32)
    q = q.clamp(0.0, 1.0).to(torch.float32)
    return (p, q, k_rec.to(torch.complex64))
