"""Independent 12-regime expansion-microscopy benchmark generator and exact CONTRACT evaluator."""
import math
from dataclasses import dataclass
from typing import Dict, Tuple
import torch
from torch.nn import functional as F

# Fixed schedule and thresholds from CONTRACT.md
SCHEDULE = (
    (4, 24, 3),
    (2, 28, 5),
    (1, 36, 5),
)
SMOOTH_DR = 0.0006

POOLED_LIMITS = {
    "A": 0.0298,
    "B": 0.0625,
    "C": 0.043,
    "D": 0.081,
    "E": 0.00336,
}

REGIME_LIMITS = {
    "A": 0.038,
    "B": 0.082,
    "C": 0.053,
    "D": 0.110,
    "E": 0.00425,
}

FACE_LIMIT = 0.00001
STEP_LIMIT = 0.65001
VOL_MIN = 0.05
VOL_MAX = 6.0


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    description: str
    shapes: Tuple[Tuple[int, int, int], ...]  # 4 shapes (D, H, W), all 1 mod 4 in [21, 57]
    lat_range: Tuple[float, float]            # sx, sy in [0.14, 0.20]
    ax_range: Tuple[float, float]             # sz in [0.28, 0.48]
    swell_amp: float                          # radial swelling/compression velocity amplitude (um)
    curl_amp: float                           # divergence-free rotational/shear velocity amplitude (um)
    fourier_amp: float                        # multi-mode smooth Fourier velocity amplitude (um)
    axial_amp: float                          # axial-dominant bowing amplitude (um)
    midfreq_amp: float                        # mid-frequency smooth undulation amplitude (um)
    gain_contrast: float                      # log-amplitude of uneven staining multiplicative shading
    bg_amp: float                             # additive illumination background amplitude
    ch_asym: float                            # complementary channel attenuation strength in [0, 1]
    noise_fixed: float                        # readout/shot noise level on fixed frame
    noise_moving: float                       # readout/shot noise level on moving frame
    blur_fixed: Tuple[float, float]           # (xy_sigma_vox, z_sigma_vox)
    blur_moving: Tuple[float, float]          # (xy_sigma_vox, z_sigma_vox)
    base_std: float = 0.13                    # base per-channel fluorescence std
    gamma_moving: float = 1.0                 # nonlinear intensity distortion on moving frame
    e_true_cap: float = 0.0020                # ensure ground-truth trilinear inverse curvature stays realistic


REGIME_SPECS: Tuple[RegimeSpec, ...] = (
    RegimeSpec(
        name="R01_baseline_swelling",
        description="Moderate-to-large smooth hydrogel swelling and contraction with balanced two-channel staining.",
        shapes=((29, 37, 37), (33, 37, 41), (33, 41, 37), (37, 41, 41)),
        lat_range=(0.16, 0.19), ax_range=(0.30, 0.38),
        swell_amp=1.20, curl_amp=0.55, fourier_amp=0.75, axial_amp=0.40, midfreq_amp=0.10,
        gain_contrast=0.55, bg_amp=0.03, ch_asym=0.15,
        noise_fixed=0.005, noise_moving=0.007,
        blur_fixed=(0.28, 0.20), blur_moving=(0.28, 0.20),
    ),
    RegimeSpec(
        name="R02_strong_local_expansion",
        description="Large localized hydrogel expansion pockets and compensatory compression ridges.",
        shapes=((33, 41, 41), (37, 45, 41), (33, 45, 45), (37, 41, 45)),
        lat_range=(0.15, 0.18), ax_range=(0.30, 0.40),
        swell_amp=2.20, curl_amp=0.60, fourier_amp=0.75, axial_amp=0.45, midfreq_amp=0.10,
        gain_contrast=0.65, bg_amp=0.03, ch_asym=0.18,
        noise_fixed=0.005, noise_moving=0.007,
        blur_fixed=(0.28, 0.20), blur_moving=(0.30, 0.22),
    ),
    RegimeSpec(
        name="R03_high_shear_vortex",
        description="Strong rotational swirl and shear strain with prominent off-diagonal Jacobian components.",
        shapes=((33, 41, 41), (37, 41, 45), (33, 45, 41), (37, 45, 45)),
        lat_range=(0.15, 0.19), ax_range=(0.30, 0.38),
        swell_amp=0.80, curl_amp=1.70, fourier_amp=0.85, axial_amp=0.40, midfreq_amp=0.12,
        gain_contrast=0.60, bg_amp=0.03, ch_asym=0.18,
        noise_fixed=0.005, noise_moving=0.007,
        blur_fixed=(0.28, 0.20), blur_moving=(0.28, 0.20),
    ),
    RegimeSpec(
        name="R04_extreme_axial_anisotropy",
        description="Extreme axial-to-lateral pitch ratio (~3.2x) with prominent z-axis tissue bowing.",
        shapes=((25, 45, 45), (29, 49, 45), (25, 49, 49), (29, 45, 49)),
        lat_range=(0.14, 0.155), ax_range=(0.44, 0.48),
        swell_amp=1.20, curl_amp=0.65, fourier_amp=0.70, axial_amp=1.25, midfreq_amp=0.10,
        gain_contrast=0.65, bg_amp=0.03, ch_asym=0.18,
        noise_fixed=0.005, noise_moving=0.007,
        blur_fixed=(0.28, 0.18), blur_moving=(0.30, 0.20),
    ),
    RegimeSpec(
        name="R05_uneven_staining_gradient",
        description="Severe spatially varying staining and vignetting creating strong local LNCC gradient contrast.",
        shapes=((33, 41, 41), (37, 41, 41), (33, 45, 41), (37, 45, 41)),
        lat_range=(0.15, 0.19), ax_range=(0.30, 0.42),
        swell_amp=1.35, curl_amp=0.75, fourier_amp=0.80, axial_amp=0.45, midfreq_amp=0.10,
        gain_contrast=1.95, bg_amp=0.05, ch_asym=0.30,
        noise_fixed=0.0035, noise_moving=0.0045,
        blur_fixed=(0.28, 0.20), blur_moving=(0.28, 0.20),
        base_std=0.10,
    ),
    RegimeSpec(
        name="R06_channel_asymmetry_dropout",
        description="Complementary regional bleaching and mismatched inter-channel staining gains across frames.",
        shapes=((33, 41, 41), (29, 45, 41), (37, 41, 45), (33, 45, 45)),
        lat_range=(0.15, 0.19), ax_range=(0.30, 0.42),
        swell_amp=1.35, curl_amp=0.75, fourier_amp=0.80, axial_amp=0.45, midfreq_amp=0.10,
        gain_contrast=1.10, bg_amp=0.04, ch_asym=0.72,
        noise_fixed=0.0045, noise_moving=0.006,
        blur_fixed=(0.28, 0.20), blur_moving=(0.30, 0.22),
        base_std=0.11,
    ),
    RegimeSpec(
        name="R07_low_snr_shot_noise",
        description="Low photon count with elevated Poisson-Gaussian fluorescence noise in both frames.",
        shapes=((33, 41, 41), (37, 41, 45), (33, 45, 45), (37, 45, 41)),
        lat_range=(0.16, 0.20), ax_range=(0.30, 0.42),
        swell_amp=1.20, curl_amp=0.65, fourier_amp=0.70, axial_amp=0.45, midfreq_amp=0.09,
        gain_contrast=0.60, bg_amp=0.04, ch_asym=0.18,
        noise_fixed=0.013, noise_moving=0.017,
        blur_fixed=(0.28, 0.20), blur_moving=(0.30, 0.22),
    ),
    RegimeSpec(
        name="R08_interframe_psf_mismatch",
        description="Asymmetric optical PSF blur and axial spherical aberration between fixed and moving scans.",
        shapes=((33, 41, 41), (37, 41, 45), (33, 45, 41), (37, 45, 45)),
        lat_range=(0.15, 0.19), ax_range=(0.30, 0.42),
        swell_amp=1.25, curl_amp=0.65, fourier_amp=0.75, axial_amp=0.45, midfreq_amp=0.10,
        gain_contrast=0.65, bg_amp=0.04, ch_asym=0.18,
        noise_fixed=0.005, noise_moving=0.007,
        blur_fixed=(0.24, 0.16), blur_moving=(0.48, 0.40),
    ),
    RegimeSpec(
        name="R09_multiscale_compound_warp",
        description="Compound macro-scale gel warp superposed with mid-frequency spatial undulations.",
        shapes=((37, 45, 45), (41, 45, 45), (37, 49, 45), (41, 49, 49)),
        lat_range=(0.15, 0.19), ax_range=(0.30, 0.40),
        swell_amp=1.35, curl_amp=0.80, fourier_amp=0.80, axial_amp=0.45, midfreq_amp=0.22,
        gain_contrast=0.70, bg_amp=0.04, ch_asym=0.20,
        noise_fixed=0.005, noise_moving=0.007,
        blur_fixed=(0.26, 0.18), blur_moving=(0.30, 0.22),
    ),
    RegimeSpec(
        name="R10_compact_high_curvature",
        description="Compact volumes (21-29 voxels) with steep deformation gradients near clamped outer faces.",
        shapes=((21, 25, 25), (25, 25, 29), (21, 29, 29), (25, 29, 25)),
        lat_range=(0.15, 0.20), ax_range=(0.28, 0.40),
        swell_amp=0.80, curl_amp=0.48, fourier_amp=0.48, axial_amp=0.32, midfreq_amp=0.07,
        gain_contrast=0.70, bg_amp=0.04, ch_asym=0.20,
        noise_fixed=0.005, noise_moving=0.007,
        blur_fixed=(0.26, 0.18), blur_moving=(0.28, 0.20),
    ),
    RegimeSpec(
        name="R11_large_rectangular_block",
        description="Large non-cubic microscopy blocks (up to 57 voxels) testing rectangular scaling and memory.",
        shapes=((37, 53, 49), (41, 49, 57), (45, 57, 49), (49, 53, 57)),
        lat_range=(0.14, 0.19), ax_range=(0.30, 0.44),
        swell_amp=1.55, curl_amp=0.85, fourier_amp=0.85, axial_amp=0.60, midfreq_amp=0.14,
        gain_contrast=0.80, bg_amp=0.04, ch_asym=0.25,
        noise_fixed=0.005, noise_moving=0.007,
        blur_fixed=(0.28, 0.20), blur_moving=(0.32, 0.22),
    ),
    RegimeSpec(
        name="R12_combined_adversarial_stress",
        description="Simultaneous strong swelling, shear, axial anisotropy, uneven staining, noise and gamma shift.",
        shapes=((29, 45, 45), (33, 49, 45), (33, 45, 49), (37, 49, 49)),
        lat_range=(0.14, 0.165), ax_range=(0.40, 0.47),
        swell_amp=1.40, curl_amp=0.85, fourier_amp=0.75, axial_amp=0.85, midfreq_amp=0.12,
        gain_contrast=1.45, bg_amp=0.05, ch_asym=0.52,
        noise_fixed=0.007, noise_moving=0.009,
        blur_fixed=(0.26, 0.18), blur_moving=(0.38, 0.30),
        base_std=0.11,
        gamma_moving=1.14,
    ),
)


def _sep_gauss_blur_5d(x: torch.Tensor, sigma_xy: float, sigma_z: float) -> torch.Tensor:
    """Separable 3D Gaussian blur on [B, C, D, H, W] with replicate boundary."""
    sigmas = (sigma_z, sigma_xy, sigma_xy)
    out = x
    for axis, sig in enumerate(sigmas):
        if sig <= 1e-4:
            continue
        r = max(1, int(math.ceil(2.5 * sig)))
        k = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
        k = torch.exp(-0.5 * (k / sig) ** 2)
        k = k / k.sum()
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = 2 * r + 1
        pad = [0, 0, 0, 0, 0, 0]
        pad[4 - 2 * axis:6 - 2 * axis] = [r, r]
        c = out.shape[1]
        out = F.conv3d(F.pad(out, pad, mode="replicate"), k.view(shape).expand(c, 1, -1, -1, -1), groups=c)
    return out


def _eval_velocity_field(
    x_phys: torch.Tensor,
    box_phys: torch.Tensor,
    vparams: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Evaluate smooth boundary-vanishing physical velocity field v(x_phys) in um."""
    u = x_phys / box_phys
    uc = u.clamp(0.0, 1.0)
    win = torch.sin(math.pi * uc[..., 0]) * torch.sin(math.pi * uc[..., 1]) * torch.sin(math.pi * uc[..., 2])
    win = win.unsqueeze(-1)

    vel = torch.zeros_like(x_phys)

    c_sw = vparams["sw_centers"]
    a_sw = vparams["sw_amps"]
    r_sw = vparams["sw_radii"]
    for k in range(c_sw.shape[0]):
        diff = x_phys - c_sw[k]
        r2 = (diff * diff).sum(dim=-1, keepdim=True)
        vel = vel + a_sw[k] * diff * torch.exp(-0.5 * r2 / (r_sw[k] ** 2))

    c_cu = vparams["cu_centers"]
    w_cu = vparams["cu_omega"]
    r_cu = vparams["cu_radii"]
    for k in range(c_cu.shape[0]):
        diff = x_phys - c_cu[k]
        r2 = (diff * diff).sum(dim=-1, keepdim=True)
        omega = w_cu[k].expand_as(diff)
        vel = vel + torch.cross(omega, diff, dim=-1) * torch.exp(-0.5 * r2 / (r_cu[k] ** 2))

    k_lo = vparams["lo_k"]
    p_lo = vparams["lo_phase"]
    a_lo = vparams["lo_amp"]
    vel = vel + torch.matmul(torch.sin(torch.matmul(u, k_lo.t()) + p_lo), a_lo)

    k_mid = vparams["mid_k"]
    p_mid = vparams["mid_phase"]
    a_mid = vparams["mid_amp"]
    vel = vel + torch.matmul(torch.sin(torch.matmul(u, k_mid.t()) + p_mid), a_mid)

    k_ax = vparams["ax_k"]
    p_ax = vparams["ax_phase"]
    a_ax = vparams["ax_amp"]
    vel[..., 2] = vel[..., 2] + torch.matmul(torch.sin(torch.matmul(u, k_ax.t()) + p_ax), a_ax)

    return vel * win


def _rk4_flow(
    X0: torch.Tensor,
    box_phys: torch.Tensor,
    vparams: Dict[str, torch.Tensor],
    scale_factor: float,
    n_steps: int = 16,
) -> torch.Tensor:
    X = X0.clone()
    dt = scale_factor / n_steps
    for _ in range(n_steps):
        k1 = _eval_velocity_field(X, box_phys, vparams)
        k2 = _eval_velocity_field(X + 0.5 * dt * k1, box_phys, vparams)
        k3 = _eval_velocity_field(X + 0.5 * dt * k2, box_phys, vparams)
        k4 = _eval_velocity_field(X + dt * k3, box_phys, vparams)
        X = X + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return X


def generate_diffeomorphism(
    shape: Tuple[int, int, int],
    spacing: Tuple[float, float, float],
    spec: RegimeSpec,
    gen: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Generate exact C^inf boundary-clamped diffeomorphic displacement t [D, H, W, 3] in native voxels (float64)."""
    D, H, W = shape
    S = torch.tensor(spacing, dtype=torch.float64, device=device)
    box_phys = torch.tensor([(W - 1) * spacing[0], (H - 1) * spacing[1], (D - 1) * spacing[2]],
                            dtype=torch.float64, device=device)
    box_min = float(box_phys.min().item())

    def r_uniform(sh, lo, hi):
        return lo + (hi - lo) * torch.rand(sh, generator=gen, dtype=torch.float64).to(device)

    def r_normal(sh):
        return torch.randn(sh, generator=gen, dtype=torch.float64).to(device)

    n_sw = 3
    sw_centers = r_uniform((n_sw, 3), 0.25, 0.75) * box_phys
    sw_signs = torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64, device=device)
    sw_radii = r_uniform((n_sw,), 0.30, 0.44) * box_min
    sw_amps = sw_signs * r_uniform((n_sw,), 0.7, 1.0) * (spec.swell_amp / sw_radii)

    n_cu = 2
    cu_centers = r_uniform((n_cu, 3), 0.28, 0.72) * box_phys
    cu_radii = r_uniform((n_cu,), 0.32, 0.46) * box_min
    cu_dir = r_normal((n_cu, 3))
    cu_dir = cu_dir / cu_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cu_omega = cu_dir * (r_uniform((n_cu, 1), 0.7, 1.0) * spec.curl_amp / cu_radii.unsqueeze(-1))

    n_lo = 5
    lo_k = r_uniform((n_lo, 3), -1.15 * math.pi, 1.15 * math.pi)
    lo_phase = r_uniform((n_lo,), 0.0, 2.0 * math.pi)
    lo_amp = r_normal((n_lo, 3)) * (spec.fourier_amp / math.sqrt(n_lo * 3.0))

    n_mid = 5
    mid_k = r_uniform((n_mid, 3), 1.3 * math.pi, 2.0 * math.pi) * torch.sign(r_normal((n_mid, 3)))
    mid_phase = r_uniform((n_mid,), 0.0, 2.0 * math.pi)
    mid_amp = r_normal((n_mid, 3)) * (spec.midfreq_amp / math.sqrt(n_mid * 3.0))

    n_ax = 3
    ax_k = r_uniform((n_ax, 3), -1.15 * math.pi, 1.15 * math.pi)
    ax_phase = r_uniform((n_ax,), 0.0, 2.0 * math.pi)
    ax_amp = r_normal((n_ax,)) * (spec.axial_amp / math.sqrt(n_ax))

    vparams = {
        "sw_centers": sw_centers, "sw_amps": sw_amps, "sw_radii": sw_radii,
        "cu_centers": cu_centers, "cu_omega": cu_omega, "cu_radii": cu_radii,
        "lo_k": lo_k, "lo_phase": lo_phase, "lo_amp": lo_amp,
        "mid_k": mid_k, "mid_phase": mid_phase, "mid_amp": mid_amp,
        "ax_k": ax_k, "ax_phase": ax_phase, "ax_amp": ax_amp,
    }

    zz = torch.arange(D, dtype=torch.float64, device=device)
    yy = torch.arange(H, dtype=torch.float64, device=device)
    xx = torch.arange(W, dtype=torch.float64, device=device)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
    P_idx = torch.stack([gx, gy, gz], dim=-1)
    X0 = P_idx * S

    scale_factor = 1.0
    for _ in range(10):
        X_fwd = _rk4_flow(X0, box_phys, vparams, scale_factor, n_steps=16)
        X_inv = _rk4_flow(X0, box_phys, vparams, -scale_factor, n_steps=16)
        t_vox = (X_fwd - X0) / S
        v_vox = (X_inv - X0) / S
        for arr in (t_vox, v_vox):
            arr[0] = 0.0; arr[-1] = 0.0
            arr[:, 0] = 0.0; arr[:, -1] = 0.0
            arr[:, :, 0] = 0.0; arr[:, :, -1] = 0.0
        min_d, max_d = cell_volume_ratios_minmax(t_vox)
        # Check exact continuous inverse trilinear round-trip floor
        r_uv = (t_vox + trilinear_sample_f64(v_vox, P_idx + t_vox)) * S
        r_vu = (v_vox + trilinear_sample_f64(t_vox, P_idx + v_vox)) * S
        e_floor = math.sqrt(0.5 * (
            float((r_uv * r_uv).sum(-1).mean().item()) +
            float((r_vu * r_vu).sum(-1).mean().item())
        ))
        if min_d >= 0.34 and max_d <= 2.9 and e_floor <= spec.e_true_cap:
            return t_vox
        scale_factor *= 0.84
    return t_vox


def _eval_tissue_channels(
    x_phys: torch.Tensor,
    tparams: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Evaluate continuous 2-channel fluorescent tissue intensity [2, D, H, W] at physical coordinates x_phys."""
    flat = x_phys.reshape(-1, 3)
    N = flat.shape[0]
    D, H, W = x_phys.shape[:3]

    ch0 = torch.zeros(N, dtype=torch.float32, device=x_phys.device)
    ch1 = torch.zeros(N, dtype=torch.float32, device=x_phys.device)

    k_waves = tparams["k_waves"]
    ph_waves = tparams["ph_waves"]
    w0 = tparams["w0"]
    w1 = tparams["w1"]
    rk = tparams["ridge_k"]
    rph = tparams["ridge_ph"]
    rw = tparams["ridge_w"]
    pc = tparams["puncta_c"]
    pr = tparams["puncta_inv_r2"]
    pa1 = tparams["puncta_a1"]
    pa0 = tparams["puncta_a0"]

    chunk = 65536
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        pts = flat[start:end]
        s = torch.cos(torch.matmul(pts, k_waves.t()) + ph_waves)
        ch0[start:end] = torch.matmul(s, w0)
        ch1[start:end] = torch.matmul(s, w1)

        ridges = torch.exp(-6.0 * torch.sin(torch.matmul(pts, rk.t()) + rph).square())
        ch0[start:end] = ch0[start:end] + torch.matmul(ridges, rw)

        diff = pts[:, None, :] - pc[None, :, :]
        dist2 = (diff.square() * pr[None, :, :]).sum(dim=-1)
        blobs = torch.exp(-0.5 * dist2)
        ch1[start:end] = ch1[start:end] + torch.matmul(blobs, pa1)
        ch0[start:end] = ch0[start:end] + torch.matmul(blobs, pa0)

    c0 = F.softplus(1.15 * ch0 + 0.35).view(D, H, W)
    c1 = F.softplus(1.15 * ch1 + 0.35).view(D, H, W)
    return torch.stack([c0, c1], dim=0)


def generate_pair(
    spec: RegimeSpec,
    pair_idx: int,
    seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[float, float, float]]:
    """Generate (pair [2,2,D,H,W] float32 cuda, t_true [D,H,W,3] float64 cuda, spacing)."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    shape = spec.shapes[pair_idx]
    D, H, W = shape

    def ru(lo, hi):
        return float(lo + (hi - lo) * torch.rand((), generator=gen).item())

    sx = round(ru(*spec.lat_range), 4)
    sy = round(ru(*spec.lat_range), 4)
    sz = round(ru(*spec.ax_range), 4)
    spacing = (sx, sy, sz)

    S = torch.tensor(spacing, dtype=torch.float64, device=device)
    box_phys = torch.tensor([(W - 1) * sx, (H - 1) * sy, (D - 1) * sz], dtype=torch.float64, device=device)

    t_true = generate_diffeomorphism(shape, spacing, spec, gen, device)

    f_max_xy = 0.62 * math.pi / max(sx, sy)
    f_max_z = 0.62 * math.pi / sz

    def sample_band(m: int, lo_frac: float, hi_frac: float, amp: float):
        dirs = torch.randn((m, 3), generator=gen, dtype=torch.float32)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        rad = lo_frac + (hi_frac - lo_frac) * torch.rand((m, 1), generator=gen, dtype=torch.float32)
        fmax = torch.tensor([[f_max_xy, f_max_xy, f_max_z]], dtype=torch.float32)
        kw = dirs * rad * fmax
        ph = 2.0 * math.pi * torch.rand((m,), generator=gen, dtype=torch.float32)
        shared = torch.randn((m,), generator=gen, dtype=torch.float32)
        w0 = (0.55 * shared + 0.83 * torch.randn((m,), generator=gen, dtype=torch.float32)) * (amp / math.sqrt(m))
        w1 = (0.55 * shared + 0.83 * torch.randn((m,), generator=gen, dtype=torch.float32)) * (amp / math.sqrt(m))
        return kw, ph, w0, w1

    k1, p1, w0_1, w1_1 = sample_band(24, 0.14, 0.32, 0.55)
    k2, p2, w0_2, w1_2 = sample_band(36, 0.32, 0.62, 0.65)
    k3, p3, w0_3, w1_3 = sample_band(40, 0.62, 1.00, 0.55)

    k_waves = torch.cat([k1, k2, k3], dim=0).to(device)
    ph_waves = torch.cat([p1, p2, p3], dim=0).to(device)
    w0 = torch.cat([w0_1, w0_2, w0_3], dim=0).to(device)
    w1 = torch.cat([w1_1, w1_2, w1_3], dim=0).to(device)

    n_r = 10
    r_dirs = torch.randn((n_r, 3), generator=gen, dtype=torch.float32)
    r_dirs = r_dirs / r_dirs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    r_freq = (0.18 + 0.32 * torch.rand((n_r, 1), generator=gen, dtype=torch.float32)) * torch.tensor(
        [[f_max_xy, f_max_xy, f_max_z]], dtype=torch.float32
    )
    ridge_k = (r_dirs * r_freq).to(device)
    ridge_ph = (2.0 * math.pi * torch.rand((n_r,), generator=gen, dtype=torch.float32)).to(device)
    ridge_w = (0.18 + 0.14 * torch.rand((n_r,), generator=gen, dtype=torch.float32)).to(device)

    n_p = 72
    box_f = box_phys.float().cpu()
    puncta_c = ((-0.05 + 1.10 * torch.rand((n_p, 3), generator=gen, dtype=torch.float32)) * box_f).to(device)
    r_lat = 0.28 + 0.38 * torch.rand((n_p, 1), generator=gen, dtype=torch.float32)
    r_ax = 0.42 + 0.48 * torch.rand((n_p, 1), generator=gen, dtype=torch.float32)
    puncta_inv_r2 = (1.0 / torch.cat([r_lat, r_lat, r_ax], dim=-1).square()).to(device)
    puncta_a1 = (0.35 + 0.55 * torch.rand((n_p,), generator=gen, dtype=torch.float32)).to(device)
    puncta_a0 = puncta_a1 * (0.15 + 0.25 * torch.rand((n_p,), generator=gen, dtype=torch.float32)).to(device)

    tparams = {
        "k_waves": k_waves, "ph_waves": ph_waves, "w0": w0, "w1": w1,
        "ridge_k": ridge_k, "ridge_ph": ridge_ph, "ridge_w": ridge_w,
        "puncta_c": puncta_c, "puncta_inv_r2": puncta_inv_r2,
        "puncta_a1": puncta_a1, "puncta_a0": puncta_a0,
    }

    zz = torch.arange(D, dtype=torch.float64, device=device)
    yy = torch.arange(H, dtype=torch.float64, device=device)
    xx = torch.arange(W, dtype=torch.float64, device=device)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
    P_idx = torch.stack([gx, gy, gz], dim=-1)

    X_mov = (P_idx * S).float()
    X_fix = ((P_idx + t_true) * S).float()

    I_mov = _eval_tissue_channels(X_mov, tparams)
    I_fix = _eval_tissue_channels(X_fix, tparams)

    for c in range(2):
        scale_c = float(I_mov[c].std().item()) + 1e-6
        I_mov[c] = I_mov[c] * (spec.base_std / scale_c)
        I_fix[c] = I_fix[c] * (spec.base_std / scale_c)

    I_fix = _sep_gauss_blur_5d(I_fix[None], spec.blur_fixed[0], spec.blur_fixed[1])[0]
    I_mov = _sep_gauss_blur_5d(I_mov[None], spec.blur_moving[0], spec.blur_moving[1])[0]

    u_norm = torch.stack([
        (gx / (W - 1)).float(),
        (gy / (H - 1)).float(),
        (gz / (D - 1)).float(),
    ], dim=-1)

    def make_shading(contrast: float) -> torch.Tensor:
        out = []
        for _c in range(2):
            slope = (2.0 * torch.rand((3,), generator=gen) - 1.0).to(device)
            slope = slope / slope.norm().clamp_min(1e-6)
            quad = (2.0 * torch.rand((3,), generator=gen) - 1.0).to(device) * 0.4
            lin = ((u_norm - 0.5) * slope).sum(-1)
            qterm = (((u_norm - 0.5) ** 2 - 0.083) * quad).sum(-1)
            field = contrast * (lin + qterm)
            out.append(torch.exp(field))
        return torch.stack(out, dim=0)

    g_fix = make_shading(spec.gain_contrast)
    g_mov = make_shading(spec.gain_contrast)

    if spec.ch_asym > 0.0:
        axis_dir = torch.randn((3,), generator=gen).to(device)
        axis_dir = axis_dir / axis_dir.norm().clamp_min(1e-6)
        proj = ((u_norm - 0.5) * axis_dir).sum(-1)
        w_a = torch.sigmoid(4.5 * proj)
        att0 = 1.0 - spec.ch_asym * 0.85 * w_a
        att1 = 1.0 - spec.ch_asym * 0.85 * (1.0 - w_a)
        g_mov[0] = g_mov[0] * att0
        g_mov[1] = g_mov[1] * att1
        g_fix[0] = g_fix[0] * (1.0 - spec.ch_asym * 0.35 * w_a)
        g_fix[1] = g_fix[1] * (1.0 - spec.ch_asym * 0.35 * (1.0 - w_a))

    def make_bg(amp: float) -> torch.Tensor:
        out = []
        for _c in range(2):
            slope = (2.0 * torch.rand((3,), generator=gen) - 1.0).to(device)
            base = 0.2 + 0.8 * torch.rand((), generator=gen).item()
            bg = amp * (base + 0.5 * ((u_norm - 0.5) * slope).sum(-1))
            out.append(bg.clamp_min(0.0))
        return torch.stack(out, dim=0)

    b_fix = make_bg(spec.bg_amp)
    b_mov = make_bg(spec.bg_amp)

    if abs(spec.gamma_moving - 1.0) > 1e-4:
        I_mov = I_mov.clamp_min(1e-5).pow(spec.gamma_moving)

    I_fix = I_fix * g_fix + b_fix
    I_mov = I_mov * g_mov + b_mov

    n_fix = torch.randn(I_fix.shape, generator=gen, dtype=torch.float32).to(device)
    n_mov = torch.randn(I_mov.shape, generator=gen, dtype=torch.float32).to(device)
    I_fix = I_fix + spec.noise_fixed * (0.5 + 0.8 * I_fix.clamp_min(0.0).sqrt()) * n_fix
    I_mov = I_mov + spec.noise_moving * (0.5 + 0.8 * I_mov.clamp_min(0.0).sqrt()) * n_mov

    pair = torch.stack([I_fix, I_mov], dim=0).contiguous()
    return pair, t_true, spacing


def cell_volume_ratios_minmax(w: torch.Tensor) -> Tuple[float, float]:
    """Exact 8-corner elementary voxel cell determinant test in float64."""
    w64 = w.to(torch.float64)
    D, H, W = w64.shape[:3]
    zz = torch.arange(D, dtype=torch.float64, device=w64.device)
    yy = torch.arange(H, dtype=torch.float64, device=w64.device)
    xx = torch.arange(W, dtype=torch.float64, device=w64.device)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
    Phi = torch.stack([gx, gy, gz], dim=-1) + w64

    ex = Phi[:, :, 1:, :] - Phi[:, :, :-1, :]
    ey = Phi[:, 1:, :, :] - Phi[:, :-1, :, :]
    ez = Phi[1:, :, :, :] - Phi[:-1, :, :, :]

    min_det = float("inf")
    max_det = float("-inf")
    for cz in (0, 1):
        for cy in (0, 1):
            for cx in (0, 1):
                dx = ex[cz:D - 1 + cz, cy:H - 1 + cy, :, :]
                dy = ey[cz:D - 1 + cz, :, cx:W - 1 + cx, :]
                dz = ez[:, cy:H - 1 + cy, cx:W - 1 + cx, :]
                det = (dx * torch.cross(dy, dz, dim=-1)).sum(dim=-1)
                mn = float(det.min().item())
                mx = float(det.max().item())
                if mn < min_det:
                    min_det = mn
                if mx > max_det:
                    max_det = mx
    return min_det, max_det


def physical_jacobian_f64(w: torch.Tensor, spacing: Tuple[float, float, float]) -> torch.Tensor:
    """Physical Jacobian J(w) of p -> S(p + w[p]) w.r.t. Sp, differences before cropping."""
    w64 = w.to(torch.float64)
    sx, sy, sz = (float(s) for s in spacing)
    S = torch.tensor([sx, sy, sz], dtype=torch.float64, device=w64.device)

    dw_dx = torch.empty_like(w64)
    dw_dx[:, :, 1:-1, :] = (w64[:, :, 2:, :] - w64[:, :, :-2, :]) * 0.5
    dw_dx[:, :, 0, :] = w64[:, :, 1, :] - w64[:, :, 0, :]
    dw_dx[:, :, -1, :] = w64[:, :, -1, :] - w64[:, :, -2, :]

    dw_dy = torch.empty_like(w64)
    dw_dy[:, 1:-1, :, :] = (w64[:, 2:, :, :] - w64[:, :-2, :, :]) * 0.5
    dw_dy[:, 0, :, :] = w64[:, 1, :, :] - w64[:, 0, :, :]
    dw_dy[:, -1, :, :] = w64[:, -1, :, :] - w64[:, -2, :, :]

    dw_dz = torch.empty_like(w64)
    dw_dz[1:-1, :, :, :] = (w64[2:, :, :, :] - w64[:-2, :, :, :]) * 0.5
    dw_dz[0, :, :, :] = w64[1, :, :, :] - w64[0, :, :, :]
    dw_dz[-1, :, :, :] = w64[-1, :, :, :] - w64[-2, :, :, :]

    e0 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64, device=w64.device)
    e1 = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64, device=w64.device)
    e2 = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=w64.device)

    col0 = e0 + (dw_dx * S) / sx
    col1 = e1 + (dw_dy * S) / sy
    col2 = e2 + (dw_dz * S) / sz
    return torch.stack([col0, col1, col2], dim=-1)


def trilinear_sample_f64(b: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Exact float64 trilinear interpolation of b [D, H, W, 3] at index coords q [D, H, W, 3], clamped to grid."""
    D, H, W = b.shape[:3]
    qx = q[..., 0].clamp(0.0, float(W - 1))
    qy = q[..., 1].clamp(0.0, float(H - 1))
    qz = q[..., 2].clamp(0.0, float(D - 1))

    x0 = torch.floor(qx).long().clamp(0, W - 2)
    y0 = torch.floor(qy).long().clamp(0, H - 2)
    z0 = torch.floor(qz).long().clamp(0, D - 2)
    x1 = x0 + 1
    y1 = y0 + 1
    z1 = z0 + 1

    fx = (qx - x0.to(torch.float64)).unsqueeze(-1)
    fy = (qy - y0.to(torch.float64)).unsqueeze(-1)
    fz = (qz - z0.to(torch.float64)).unsqueeze(-1)

    c000 = b[z0, y0, x0]
    c001 = b[z0, y0, x1]
    c010 = b[z0, y1, x0]
    c011 = b[z0, y1, x1]
    c100 = b[z1, y0, x0]
    c101 = b[z1, y0, x1]
    c110 = b[z1, y1, x0]
    c111 = b[z1, y1, x1]

    c00 = c000 * (1.0 - fx) + c001 * fx
    c01 = c010 * (1.0 - fx) + c011 * fx
    c10 = c100 * (1.0 - fx) + c101 * fx
    c11 = c110 * (1.0 - fx) + c111 * fx
    c0 = c00 * (1.0 - fy) + c01 * fy
    c1 = c10 * (1.0 - fy) + c11 * fy
    return c0 * (1.0 - fz) + c1 * fz


def compute_metrics(
    u_f32: torch.Tensor,
    v_f32: torch.Tensor,
    t_true_f64: torch.Tensor,
    spacing: Tuple[float, float, float],
) -> Dict[str, float]:
    """Compute exact CONTRACT.md metrics A, B, C, D, E in float64."""
    u = u_f32.to(torch.float64)
    v = v_f32.to(torch.float64)
    t = t_true_f64.to(torch.float64)
    D, H, W = u.shape[:3]
    S = torch.tensor(spacing, dtype=torch.float64, device=u.device)

    Ju = physical_jacobian_f64(u, spacing)
    Jt = physical_jacobian_f64(t, spacing)

    mz, my, mx = D // 8, H // 8, W // 8
    sl = (slice(mz, D - mz), slice(my, H - my), slice(mx, W - mx))

    err = torch.linalg.vector_norm((u[sl] - t[sl]) * S, dim=-1).reshape(-1)
    A = float(err.mean().item())
    err_sorted, _ = torch.sort(err)
    N = err_sorted.numel()
    pos = 0.95 * (N - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, N - 1)
    frac = pos - lo
    B = float((err_sorted[lo] * (1.0 - frac) + err_sorted[hi] * frac).item())

    det_u = torch.linalg.det(Ju[sl]).clamp_min(1e-10)
    det_t = torch.linalg.det(Jt[sl]).clamp_min(1e-10)
    C = float(torch.abs(torch.log(det_u) - torch.log(det_t)).mean().item())

    I3 = torch.eye(3, dtype=torch.float64, device=u.device)
    Eu = 0.5 * (Ju[sl].transpose(-1, -2) @ Ju[sl] - I3)
    Et = 0.5 * (Jt[sl].transpose(-1, -2) @ Jt[sl] - I3)
    D_val = float(torch.linalg.matrix_norm(Eu - Et, ord="fro", dim=(-2, -1)).mean().item())

    zz = torch.arange(D, dtype=torch.float64, device=u.device)
    yy = torch.arange(H, dtype=torch.float64, device=u.device)
    xx = torch.arange(W, dtype=torch.float64, device=u.device)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
    P = torch.stack([gx, gy, gz], dim=-1)

    r_uv = (u + trilinear_sample_f64(v, P + u)) * S
    r_vu = (v + trilinear_sample_f64(u, P + v)) * S
    ms_uv = float((r_uv * r_uv).sum(dim=-1).mean().item())
    ms_vu = float((r_vu * r_vu).sum(dim=-1).mean().item())
    E_val = math.sqrt(0.5 * (ms_uv + ms_vu))

    return {"A": A, "B": B, "C": C, "D": D_val, "E": E_val}
