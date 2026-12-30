"""Independent synthetic pediatric cranial phantom & observation generator.

Strictly follows CONTRACT.md (N=40, D=52, 3.5 mm voxels, 3.7 mm detector pitch,
378 modes = 18 density + 10 inner/outer wall + 5x5x14 local suture deficits,
nonlinear beam hardening, continuous main shift, integer ghosting, row/col
offsets, known Gaussian noise, unflagged impulses, and missing detector bands).
"""

from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F
from geometry import camera

N_GRADED = 40
D_GRADED = 52


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    description: str
    seed_base: int
    g_range: tuple
    k_range: tuple
    du0_abs_range: tuple
    w1_range: tuple
    ghost_mag_choices: tuple
    sigma_rc_range: tuple
    sigma_range: tuple
    imp_prob_range: tuple
    imp_mag_range: tuple
    missing_band_prob: float
    missing_band_count: tuple
    missing_band_width: tuple
    random_drop_range: tuple
    active_sutures_choices: tuple
    pose_obliquity_rad: float
    pose_trans_mm: float
    thick_range: tuple = (0.086, 0.098)


REGIMES = [
    RegimeSpec(
        name="R01_mild_drift",
        description="Mild baseline drift, moderate noise and hardening, clean coverage, 1-2 sutures",
        seed_base=11000,
        g_range=(0.95, 1.05),
        k_range=(0.005, 0.015),
        du0_abs_range=(0.05, 0.35),
        w1_range=(0.17, 0.25),
        ghost_mag_choices=(3, 4),
        sigma_rc_range=(0.05, 0.16),
        sigma_range=(0.25, 0.31),
        imp_prob_range=(0.005, 0.02),
        imp_mag_range=(2.0, 4.0),
        missing_band_prob=0.0,
        missing_band_count=(0, 0),
        missing_band_width=(0, 0),
        random_drop_range=(0.0, 0.0),
        active_sutures_choices=(1, 2),
        pose_obliquity_rad=0.06,
        pose_trans_mm=3.0,
    ),
    RegimeSpec(
        name="R02_severe_hardening",
        description="Strong nonlinear beam hardening k in [0.028, 0.040] and full gain swing",
        seed_base=12000,
        g_range=(0.90, 1.10),
        k_range=(0.028, 0.040),
        du0_abs_range=(0.08, 0.40),
        w1_range=(0.18, 0.28),
        ghost_mag_choices=(3, 4, 5),
        sigma_rc_range=(0.08, 0.20),
        sigma_range=(0.26, 0.34),
        imp_prob_range=(0.01, 0.03),
        imp_mag_range=(2.2, 4.5),
        missing_band_prob=0.20,
        missing_band_count=(1, 1),
        missing_band_width=(2, 3),
        random_drop_range=(0.0, 0.0),
        active_sutures_choices=(2, 3),
        pose_obliquity_rad=0.07,
        pose_trans_mm=3.5,
    ),
    RegimeSpec(
        name="R03_heavy_ghosting",
        description="Strong secondary motion exposure w1 in [0.38, 0.49] across 3-5 px shifts",
        seed_base=13000,
        g_range=(0.93, 1.07),
        k_range=(0.008, 0.020),
        du0_abs_range=(0.08, 0.40),
        w1_range=(0.38, 0.49),
        ghost_mag_choices=(3, 4, 5),
        sigma_rc_range=(0.08, 0.20),
        sigma_range=(0.26, 0.34),
        imp_prob_range=(0.01, 0.03),
        imp_mag_range=(2.2, 4.5),
        missing_band_prob=0.20,
        missing_band_count=(1, 1),
        missing_band_width=(2, 3),
        random_drop_range=(0.0, 0.0),
        active_sutures_choices=(2, 3),
        pose_obliquity_rad=0.07,
        pose_trans_mm=3.5,
    ),
    RegimeSpec(
        name="R04_subpixel_drift_oblique",
        description="Extreme subpixel detector drift [0.45, 0.75] px with oblique non-orthogonal poses",
        seed_base=14000,
        g_range=(0.93, 1.07),
        k_range=(0.010, 0.022),
        du0_abs_range=(0.45, 0.75),
        w1_range=(0.20, 0.32),
        ghost_mag_choices=(3, 4, 5),
        sigma_rc_range=(0.08, 0.22),
        sigma_range=(0.26, 0.35),
        imp_prob_range=(0.01, 0.03),
        imp_mag_range=(2.2, 4.5),
        missing_band_prob=0.25,
        missing_band_count=(1, 1),
        missing_band_width=(2, 3),
        random_drop_range=(0.0, 0.0),
        active_sutures_choices=(2, 3),
        pose_obliquity_rad=0.15,
        pose_trans_mm=6.5,
    ),
    RegimeSpec(
        name="R05_heavy_impulses",
        description="Severe unflagged bipolar impulses p in [0.10, 0.15], magnitude 3-6 mm",
        seed_base=15000,
        g_range=(0.93, 1.07),
        k_range=(0.010, 0.020),
        du0_abs_range=(0.08, 0.42),
        w1_range=(0.18, 0.30),
        ghost_mag_choices=(3, 4, 5),
        sigma_rc_range=(0.08, 0.20),
        sigma_range=(0.26, 0.34),
        imp_prob_range=(0.10, 0.15),
        imp_mag_range=(3.0, 6.0),
        missing_band_prob=0.20,
        missing_band_count=(1, 1),
        missing_band_width=(2, 3),
        random_drop_range=(0.0, 0.0),
        active_sutures_choices=(2, 3),
        pose_obliquity_rad=0.07,
        pose_trans_mm=3.5,
    ),
    RegimeSpec(
        name="R06_stripe_offsets",
        description="Strong correlated row and column readout offsets std in [0.45, 0.60] mm",
        seed_base=16000,
        g_range=(0.93, 1.07),
        k_range=(0.010, 0.020),
        du0_abs_range=(0.08, 0.42),
        w1_range=(0.18, 0.30),
        ghost_mag_choices=(3, 4, 5),
        sigma_rc_range=(0.45, 0.60),
        sigma_range=(0.26, 0.34),
        imp_prob_range=(0.01, 0.04),
        imp_mag_range=(2.2, 4.8),
        missing_band_prob=0.25,
        missing_band_count=(1, 1),
        missing_band_width=(2, 3),
        random_drop_range=(0.0, 0.0),
        active_sutures_choices=(2, 3),
        pose_obliquity_rad=0.07,
        pose_trans_mm=3.5,
    ),
    RegimeSpec(
        name="R07_missing_bands",
        description="Heavy horizontal/vertical detector dropouts removing 12-20% of pixels",
        seed_base=17000,
        g_range=(0.93, 1.07),
        k_range=(0.010, 0.022),
        du0_abs_range=(0.08, 0.42),
        w1_range=(0.18, 0.30),
        ghost_mag_choices=(3, 4, 5),
        sigma_rc_range=(0.10, 0.24),
        sigma_range=(0.26, 0.34),
        imp_prob_range=(0.01, 0.04),
        imp_mag_range=(2.2, 4.8),
        missing_band_prob=1.0,
        missing_band_count=(2, 3),
        missing_band_width=(3, 4),
        random_drop_range=(0.0, 0.0),
        active_sutures_choices=(2, 3),
        pose_obliquity_rad=0.08,
        pose_trans_mm=4.0,
    ),
    RegimeSpec(
        name="R08_high_noise_low_snr",
        description="High Gaussian detector noise sigma in [0.43, 0.50] mm with moderate corruptions",
        seed_base=18000,
        g_range=(0.93, 1.07),
        k_range=(0.008, 0.020),
        du0_abs_range=(0.08, 0.40),
        w1_range=(0.18, 0.28),
        ghost_mag_choices=(3, 4, 5),
        sigma_rc_range=(0.10, 0.22),
        sigma_range=(0.43, 0.50),
        imp_prob_range=(0.01, 0.04),
        imp_mag_range=(2.2, 4.8),
        missing_band_prob=0.25,
        missing_band_count=(1, 1),
        missing_band_width=(2, 3),
        random_drop_range=(0.0, 0.0),
        active_sutures_choices=(2, 3),
        pose_obliquity_rad=0.08,
        pose_trans_mm=4.0,
    ),
    RegimeSpec(
        name="R09_multi_suture_dense",
        description="Dense multi-suture pathology with 4 to 5 active suture regions simultaneously",
        seed_base=19000,
        g_range=(0.92, 1.08),
        k_range=(0.010, 0.022),
        du0_abs_range=(0.10, 0.45),
        w1_range=(0.20, 0.32),
        ghost_mag_choices=(3, 4, 5),
        sigma_rc_range=(0.10, 0.24),
        sigma_range=(0.28, 0.36),
        imp_prob_range=(0.02, 0.05),
        imp_mag_range=(2.4, 5.0),
        missing_band_prob=0.35,
        missing_band_count=(1, 1),
        missing_band_width=(2, 3),
        random_drop_range=(0.0, 0.0),
        active_sutures_choices=(4, 5),
        pose_obliquity_rad=0.08,
        pose_trans_mm=4.0,
    ),
    RegimeSpec(
        name="R10_zero_suture_specificity",
        description="Intact vault (0 active sutures) under elevated ghosting, hardening, stripes, impulses",
        seed_base=20000,
        g_range=(0.91, 1.09),
        k_range=(0.018, 0.032),
        du0_abs_range=(0.15, 0.55),
        w1_range=(0.28, 0.42),
        ghost_mag_choices=(3, 4, 5),
        sigma_rc_range=(0.22, 0.38),
        sigma_range=(0.30, 0.38),
        imp_prob_range=(0.04, 0.08),
        imp_mag_range=(2.5, 5.2),
        missing_band_prob=0.40,
        missing_band_count=(1, 1),
        missing_band_width=(2, 3),
        random_drop_range=(0.0, 0.0),
        active_sutures_choices=(0,),
        pose_obliquity_rad=0.09,
        pose_trans_mm=4.5,
    ),
    RegimeSpec(
        name="R11_thin_cortex_random_dropouts",
        description="Thinner pediatric cranial cortex with scattered random detector dropouts (10-16%)",
        seed_base=21000,
        g_range=(0.92, 1.08),
        k_range=(0.010, 0.022),
        du0_abs_range=(0.10, 0.42),
        w1_range=(0.18, 0.30),
        ghost_mag_choices=(3, 4, 5),
        sigma_rc_range=(0.10, 0.22),
        sigma_range=(0.26, 0.34),
        imp_prob_range=(0.015, 0.04),
        imp_mag_range=(2.2, 4.8),
        missing_band_prob=0.45,
        missing_band_count=(1, 1),
        missing_band_width=(2, 3),
        random_drop_range=(0.10, 0.16),
        active_sutures_choices=(2, 3),
        pose_obliquity_rad=0.08,
        pose_trans_mm=4.0,
        thick_range=(0.072, 0.082),
    ),
    RegimeSpec(
        name="R12_full_compound_stress",
        description="Compound multi-degradation stress across hardening, ghosting, shift, stripes, impulses, noise",
        seed_base=22000,
        g_range=(0.91, 1.09),
        k_range=(0.014, 0.025),
        du0_abs_range=(0.18, 0.50),
        w1_range=(0.22, 0.34),
        ghost_mag_choices=(3, 4, 5),
        sigma_rc_range=(0.18, 0.32),
        sigma_range=(0.30, 0.36),
        imp_prob_range=(0.03, 0.065),
        imp_mag_range=(2.4, 5.0),
        missing_band_prob=0.50,
        missing_band_count=(1, 1),
        missing_band_width=(2, 3),
        random_drop_range=(0.02, 0.04),
        active_sutures_choices=(3, 4),
        pose_obliquity_rad=0.09,
        pose_trans_mm=4.5,
    ),
]


def _rand_u(gen, lo, hi):
    return float(lo + (hi - lo) * torch.rand(1, generator=gen).item())


def _rand_int(gen, lo, hi_inclusive):
    return int(torch.randint(lo, hi_inclusive + 1, (1,), generator=gen).item())


def bilinear_shift_zero(img: torch.Tensor, du: float, dv: float) -> torch.Tensor:
    """Shift 2D image [D, D] by (du, dv) pixels.

    Positive shift moves content toward larger indices:
    output[u, v] samples input at (u - du, v - dv) via bilinear interpolation
    with zero extension of out-of-bounds neighbors (no wrap, no renormalization).
    """
    H, W = img.shape
    dev = img.device
    u = torch.arange(H, device=dev, dtype=torch.float32) - float(du)
    v = torch.arange(W, device=dev, dtype=torch.float32) - float(dv)
    u0 = torch.floor(u).to(torch.long)
    v0 = torch.floor(v).to(torch.long)
    fu = (u - u0.to(torch.float32))[:, None]
    fv = (v - v0.to(torch.float32))[None, :]

    def gather(iu, iv):
        valid_u = (iu >= 0) & (iu < H)
        valid_v = (iv >= 0) & (iv < W)
        cu = iu.clamp(0, H - 1)
        cv = iv.clamp(0, W - 1)
        vals = img[cu[:, None], cv[None, :]]
        return vals * (valid_u[:, None] & valid_v[None, :]).to(img.dtype)

    out = (
        (1.0 - fu) * (1.0 - fv) * gather(u0, v0)
        + (1.0 - fu) * fv * gather(u0, v0 + 1)
        + fu * (1.0 - fv) * gather(u0 + 1, v0)
        + fu * fv * gather(u0 + 1, v0 + 1)
    )
    return out


def build_cranial_atlas_and_modes(gen: torch.Generator, thick_range=(0.082, 0.096), dev: str = "cuda"):
    """Build one randomized asymmetric thin-cortex pediatric skull atlas and 378 modes."""
    N = N_GRADED
    rx0 = _rand_u(gen, 43.0, 47.0)
    ry0 = _rand_u(gen, 51.0, 56.0)
    rz0 = _rand_u(gen, 44.5, 48.5)
    cx0 = _rand_u(gen, -1.8, 1.8)
    cy0 = _rand_u(gen, -2.0, 2.0)
    cz0 = _rand_u(gen, -1.5, 2.0)
    asym_y = _rand_u(gen, 0.04, 0.08)
    asym_xy = _rand_u(gen, -0.035, 0.035)
    thick0 = _rand_u(gen, thick_range[0], thick_range[1])
    base_z = _rand_u(gen, -31.5, -28.5)
    foramen_rx = _rand_u(gen, 21.0, 25.5)
    foramen_ry = _rand_u(gen, 25.0, 29.5)
    peak_att = _rand_u(gen, 0.70, 0.76)

    sub = 4
    offs = (torch.arange(sub, device=dev, dtype=torch.float32) + 0.5) / sub - 0.5
    g = torch.arange(N, device=dev, dtype=torch.float32)
    phys_1d = (((g[:, None] + 0.5 + offs[None, :]) - N / 2.0) * 3.5).reshape(-1)
    X, Y, Z = torch.meshgrid(phys_1d, phys_1d, phys_1d, indexing="ij")

    xc = X - cx0
    yc = Y - cy0
    zc = Z - cz0
    r_raw = torch.sqrt(xc * xc + yc * yc + zc * zc + 1e-6)
    ux, uy, uz = xc / r_raw, yc / r_raw, zc / r_raw

    rx = rx0 * (1.0 - asym_y * uy + asym_xy * ux * uy)
    ry = ry0 * (1.0 + 0.035 * uz - 0.025 * uy)
    rz = rz0 * (1.0 - 0.045 * uy + 0.02 * ux)

    rho = torch.sqrt((xc / rx) ** 2 + (yc / ry) ** 2 + (zc / rz) ** 2)
    thick = thick0 * (1.0 + 0.11 * uz - 0.07 * uy + 0.04 * ux)
    keep = (~(Z < base_z)) & (
        ~((Z < (base_z + 12.0)) & (((xc / foramen_rx) ** 2 + ((yc + 5.0) / foramen_ry) ** 2) < 1.0))
    )

    def shell_pv(r_in, r_out):
        s = (rho <= r_out) & (rho >= r_in) & keep
        return s.float().reshape(N, sub, N, sub, N, sub).mean(dim=(1, 3, 5))

    pv = shell_pv(1.0 - thick, 1.0)
    atlas = pv * peak_att
    mask = atlas > 0.0

    # Physical inner & outer wall partial-volume derivatives (strictly inside mask)
    dr = 0.016
    d_out = (shell_pv(1.0 - thick, 1.0 + dr) - shell_pv(1.0 - thick, 1.0 - dr)) * 0.5
    d_in = (shell_pv(1.0 - thick - dr, 1.0) - shell_pv(1.0 - thick + dr, 1.0)) * 0.5
    d_out[~mask] = 0.0
    d_in[~mask] = 0.0

    c1d = (torch.arange(N, device=dev, dtype=torch.float32) + 0.5 - N / 2.0) * 3.5
    vx, vy, vz = torch.meshgrid(c1d, c1d, c1d, indexing="ij")
    vxc, vyc, vzc = vx - cx0, vy - cy0, vz - cz0
    vr = torch.sqrt(vxc * vxc + vyc * vyc + vzc * vzc + 1e-6)
    nx, ny, nz = vxc / vr, vyc / vr, vzc / vr

    # 18 spatial density variation modes (orthogonal to atlas so global gain g is identifiable)
    basis_18 = [
        nx, ny, nz,
        nx * nz, ny * nz,
        nx * nx - 0.33, ny * ny - 0.33, nz * nz - 0.33,
        nx * (nz * nz - 0.33), ny * (nz * nz - 0.33),
        (nx * nx - 0.33) * nz, (ny * ny - 0.33) * nz,
        nx ** 3 - 0.6 * nx, ny ** 3 - 0.6 * ny, nz ** 3 - 0.6 * nz,
        torch.cos(math.pi * nx) * torch.cos(0.5 * math.pi * nz),
        torch.cos(math.pi * ny) * torch.sin(math.pi * nz),
        torch.sin(math.pi * nx) * torch.cos(math.pi * nz),
    ]
    a_vec = atlas[mask]
    a_unit = a_vec / (torch.linalg.vector_norm(a_vec) + 1e-8)
    raw_d = []
    for b in basis_18:
        v = (atlas * b)[mask]
        v = v - torch.dot(v, a_unit) * a_unit
        raw_d.append(v)
    vecs = torch.stack(raw_d, dim=1)
    Q, _ = torch.linalg.qr(vecs, mode="reduced")
    modes_density = []
    for k in range(18):
        m = torch.zeros_like(atlas)
        v = Q[:, k]
        rms = torch.sqrt((v * v).mean())
        m[mask] = v / (rms + 1e-8) * 0.013
        modes_density.append(m)
    modes_density = torch.stack(modes_density, dim=0)

    # 10 inner/outer wall variation modes (5 outer + 5 inner wall physical derivatives)
    ang_5 = [torch.ones_like(nx), nx, ny, nz, nz * nz - 0.33]
    modes_wall = []
    for w_base in (d_out, d_in):
        Qw, _ = torch.linalg.qr(torch.stack([(w_base * b)[mask] for b in ang_5], dim=1), mode="reduced")
        for k in range(5):
            m = torch.zeros_like(atlas)
            v = Qw[:, k]
            rms = torch.sqrt((v * v).mean())
            m[mask] = v / (rms + 1e-8) * 0.0046
            modes_wall.append(m)
    modes_wall = torch.stack(modes_wall, dim=0)

    # 350 local attenuation deficit modes: [5 regions, 5 nearby tracks, 14 sites]
    reg_jitter = [_rand_u(gen, -0.04, 0.04) for _ in range(5)]
    suture_modes = []
    for reg in range(5):
        jit = reg_jitter[reg]
        for trk in range(5):
            shift = (trk - 2) * 0.072 + jit
            for site in range(14):
                s = (site + 0.5) / 14.0
                if reg == 0:  # sagittal suture (superior midline)
                    ay = -0.50 + 1.00 * s
                    ax = shift
                    az = math.sqrt(max(0.05, 1.0 - ax * ax - ay * ay))
                elif reg == 1:  # metopic suture (anterior frontal)
                    az = 0.06 + 0.70 * s
                    ax = shift
                    ay = math.sqrt(max(0.05, 1.0 - ax * ax - az * az))
                elif reg == 2:  # left coronal suture
                    phi = 0.18 + 0.90 * s
                    ax = -math.sin(phi)
                    az = math.cos(phi)
                    ay = 0.22 + shift
                    nrm = math.sqrt(ax * ax + ay * ay + az * az)
                    ax, ay, az = ax / nrm, ay / nrm, az / nrm
                elif reg == 3:  # right coronal suture
                    phi = 0.18 + 0.90 * s
                    ax = math.sin(phi)
                    az = math.cos(phi)
                    ay = 0.22 + shift
                    nrm = math.sqrt(ax * ax + ay * ay + az * az)
                    ax, ay, az = ax / nrm, ay / nrm, az / nrm
                else:  # lambdoid suture (posterior occipital arch)
                    ang = -0.66 + 1.32 * s
                    ax = math.sin(ang) * 0.85
                    az = 0.16 + 0.38 * math.cos(ang) + shift
                    ay = -math.sqrt(max(0.05, 1.0 - ax * ax - az * az))

                dist2 = (nx - ax) ** 2 + (ny - ay) ** 2 + (nz - az) ** 2
                blob = torch.exp(-0.5 * dist2 / (0.052 ** 2))
                blob = torch.where(dist2 < (0.13 ** 2), blob, torch.zeros_like(blob))
                m = -atlas * blob
                m[~mask] = 0.0
                suture_modes.append(m)

    suture_modes = torch.stack(suture_modes, dim=0).reshape(5, 5, 14, N, N, N)
    track_sum = (-suture_modes).sum(dim=2, keepdim=True)
    scale = torch.where(
        track_sum > atlas[None, None, None],
        atlas[None, None, None] / (track_sum + 1e-8),
        torch.ones_like(track_sum),
    )
    suture_modes = (suture_modes * scale).reshape(350, N, N, N)
    modes = torch.cat([modes_density, modes_wall, suture_modes], dim=0)
    return atlas, modes


def generate_case(regime: RegimeSpec, case_idx: int, dev: str = "cuda"):
    """Generate one complete deterministic case strictly within CONTRACT.md bounds."""
    seed = regime.seed_base + case_idx * 97 + 13
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    atlas, modes = build_cranial_atlas_and_modes(gen, thick_range=regime.thick_range, dev=dev)

    # First 28 continuous mode coefficients: N(0, 0.85^2) clipped to [-1.85, 1.85]
    c28 = (torch.randn(28, generator=gen) * 0.85).clamp(-1.85, 1.85).to(dev)

    # Suture deficit coefficients: active regions sampled without replacement
    n_act = regime.active_sutures_choices[_rand_int(gen, 0, len(regime.active_sutures_choices) - 1)]
    c350 = torch.zeros(350, device=dev, dtype=torch.float32)
    suture_meta = []
    if n_act > 0:
        perm = torch.randperm(5, generator=gen)[:n_act].tolist()
        for r in perm:
            trk = _rand_int(gen, 0, 4)
            length = _rand_int(gen, 6, 12)
            start = _rand_int(gen, 0, 14 - length)
            amp = _rand_u(gen, 0.52, 0.76)
            base = r * 70 + trk * 14
            c350[base + start : base + start + length] = amp
            suture_meta.append((r, trk, start, length, round(amp, 4)))

    coeffs = torch.cat([c28, c350], dim=0)

    # Texture: atlas * 3x3x3 arithmetic mean of N(0, 0.085^2), zero padding, divisor 27
    raw_tex = (torch.randn(1, 1, N_GRADED, N_GRADED, N_GRADED, generator=gen) * 0.085).to(dev)
    tex = atlas * F.avg_pool3d(raw_tex, kernel_size=3, stride=1, padding=1, divisor_override=27)[0, 0]

    target = (atlas + torch.tensordot(coeffs, modes, dims=1) + tex).clamp(0.0, 1.0)

    # Camera poses: approximately frontal (tx~pi/2, tz~0) and lateral (tx~pi/2, tz~pi/2)
    obl = regime.pose_obliquity_rad
    trn = regime.pose_trans_mm
    poses_cpu = torch.tensor(
        [
            [
                math.pi / 2 + _rand_u(gen, -obl, obl),
                _rand_u(gen, -obl, obl),
                _rand_u(gen, -obl, obl),
                _rand_u(gen, -trn, trn),
                _rand_u(gen, -trn, trn),
                _rand_u(gen, -trn, trn),
            ],
            [
                math.pi / 2 + _rand_u(gen, -obl, obl),
                _rand_u(gen, -obl, obl),
                math.pi / 2 + _rand_u(gen, -obl, obl),
                _rand_u(gen, -trn, trn),
                _rand_u(gen, -trn, trn),
                _rand_u(gen, -trn, trn),
            ],
        ],
        dtype=torch.float32,
    )
    oblique_az = _rand_u(gen, 0.55, 1.02)
    if _rand_int(gen, 0, 1) == 1:
        oblique_az = -oblique_az
    pose_B_cpu = torch.tensor(
        [
            [
                math.pi / 2 + _rand_u(gen, -0.18, 0.18),
                _rand_u(gen, -0.14, 0.14),
                oblique_az,
                _rand_u(gen, -trn, trn),
                _rand_u(gen, -trn, trn),
                _rand_u(gen, -trn, trn),
            ]
        ],
        dtype=torch.float32,
    )

    cam = camera(N_GRADED, D_GRADED, poses_cpu.to(dev))
    cam_B = camera(N_GRADED, D_GRADED, pose_B_cpu.to(dev))

    with torch.no_grad():
        clean_p = cam(target[None])[0]

    sigma = _rand_u(gen, regime.sigma_range[0], regime.sigma_range[1])
    obs_views = []
    valid_views = []

    for v in range(2):
        pv = clean_p[v]
        g = _rand_u(gen, regime.g_range[0], regime.g_range[1])
        k = _rand_u(gen, regime.k_range[0], regime.k_range[1])
        q = (g * pv) / (1.0 + k * pv)

        du0 = _rand_u(gen, regime.du0_abs_range[0], regime.du0_abs_range[1]) * (
            1.0 if _rand_int(gen, 0, 1) == 1 else -1.0
        )
        dv0 = _rand_u(gen, regime.du0_abs_range[0], regime.du0_abs_range[1]) * (
            1.0 if _rand_int(gen, 0, 1) == 1 else -1.0
        )

        gmag = regime.ghost_mag_choices[_rand_int(gen, 0, len(regime.ghost_mag_choices) - 1)]
        other = _rand_int(gen, -gmag, gmag)
        sign_main = 1 if _rand_int(gen, 0, 1) == 1 else -1
        if _rand_int(gen, 0, 1) == 0:
            du1, dv1 = sign_main * gmag, other
        else:
            du1, dv1 = other, sign_main * gmag
        w1 = _rand_u(gen, regime.w1_range[0], regime.w1_range[1])

        mixed = (1.0 - w1) * bilinear_shift_zero(q, du0, dv0) + w1 * bilinear_shift_zero(
            q, float(du1), float(dv1)
        )

        sigma_rc = _rand_u(gen, regime.sigma_rc_range[0], regime.sigma_rc_range[1])
        row_off = (torch.randn(D_GRADED, 1, generator=gen) * sigma_rc).to(dev)
        col_off = (torch.randn(1, D_GRADED, generator=gen) * sigma_rc).to(dev)

        pix_noise = (torch.randn(D_GRADED, D_GRADED, generator=gen) * sigma).to(dev)

        p_imp = _rand_u(gen, regime.imp_prob_range[0], regime.imp_prob_range[1])
        imp_u = torch.rand(D_GRADED, D_GRADED, generator=gen)
        imp_mask = (imp_u < p_imp).to(dev)
        imp_sign = torch.where(
            torch.rand(D_GRADED, D_GRADED, generator=gen) < 0.5, -1.0, 1.0
        ).to(dev)
        imp_mag = (
            regime.imp_mag_range[0]
            + (regime.imp_mag_range[1] - regime.imp_mag_range[0])
            * torch.rand(D_GRADED, D_GRADED, generator=gen)
        ).to(dev)
        imp = torch.where(imp_mask, imp_sign * imp_mag, torch.zeros_like(mixed))

        noisy = mixed + row_off + col_off + pix_noise + imp

        valid_v = torch.ones(D_GRADED, D_GRADED, dtype=torch.bool, device=dev)
        if _rand_u(gen, 0.0, 1.0) < regime.missing_band_prob:
            n_bands = _rand_int(gen, regime.missing_band_count[0], regime.missing_band_count[1])
            for _ in range(n_bands):
                bw = _rand_int(gen, regime.missing_band_width[0], regime.missing_band_width[1])
                start_b = _rand_int(gen, 6, D_GRADED - 6 - bw)
                if _rand_int(gen, 0, 1) == 0:
                    valid_v[start_b : start_b + bw, :] = False
                else:
                    valid_v[:, start_b : start_b + bw] = False
        if regime.random_drop_range[1] > 0.0:
            p_drop = _rand_u(gen, regime.random_drop_range[0], regime.random_drop_range[1])
            drop_mask = (torch.rand(D_GRADED, D_GRADED, generator=gen) < p_drop).to(dev)
            valid_v = valid_v & (~drop_mask)

        data_v = torch.where(valid_v, noisy, torch.zeros_like(noisy))
        obs_views.append(data_v)
        valid_views.append(valid_v)

    data = torch.stack(obs_views, dim=0)
    valid = torch.stack(valid_views, dim=0)
    return {
        "cam": cam,
        "cam_B": cam_B,
        "atlas": atlas,
        "modes": modes,
        "target": target,
        "data": data,
        "valid": valid,
        "sigma": float(sigma),
        "coeffs": coeffs,
        "suture_meta": suture_meta,
    }
