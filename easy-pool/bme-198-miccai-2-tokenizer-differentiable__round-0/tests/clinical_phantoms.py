"""Independent synthetic 3D CT clinical benchmark generator (12 scans across 6 regimes)."""

import torch
import torch.nn.functional as F
from reference_ops import ref_patches

# 12 hidden scans across 6 distinct clinical/physical regimes (2 scans per regime).
# Every scan strictly obeys CONTRACT.md:
#   6 <= T <= 32, 16 <= H, W <= 48 (multiples of 4), sz in [1.0, 5.0] mm,
#   sy = 220/(H-1), sx = 260/(W-1), 1 <= M <= 128, questions in [-5, 5],
#   gates strictly positive summing to 1.
SCAN_SPECS = [
    # Regime 1: Thoracic CT with solid/ground-glass nodules & fine-dominant mixed gates
    ("S01_thorax_nodule_A",   "regime_thorax_nodule",     4011, 10, 24, 24, 2.0, 44, 0.98, [1.10, 0.10, -0.35], 0.34),
    ("S02_thorax_nodule_B",   "regime_thorax_nodule",     4022, 14, 28, 28, 1.5, 48, 0.96, [1.05, 0.15, -0.30], 0.34),
    # Regime 2: Contrast-enhanced multiphase abdominal/liver CT activating narrow (100,140) window
    ("S03_abdomen_liver_A",   "regime_abdomen_multiphase", 4033, 12, 24, 28, 2.5, 42, 0.95, [1.05, 0.15, -0.30], 0.34),
    ("S04_abdomen_liver_B",   "regime_abdomen_multiphase", 4044, 16, 28, 32, 3.0, 44, 0.93, [1.05, 0.15, -0.30], 0.34),
    # Regime 3: Cranial/neuro CT with dense skull vault, CSF ventricles, acute hemorrhage, calcifications
    ("S05_neuro_hem_A",       "regime_neuro_hemorrhage",  4055, 10, 24, 24, 2.5, 42, 0.95, [1.05, 0.15, -0.30], 0.34),
    ("S06_neuro_hem_B",       "regime_neuro_hemorrhage",  4066, 12, 28, 28, 2.0, 46, 0.96, [1.00, 0.20, -0.25], 0.34),
    # Regime 4: Thin-slice vascular CT angiography with strong temporal-attention slice coupling
    ("S07_vascular_cta_A",    "regime_vascular_cta",      4077, 18, 24, 24, 1.2, 42, 0.95, [1.05, 0.15, -0.30], 0.34),
    ("S08_vascular_cta_B",    "regime_vascular_cta",      4088, 22, 28, 24, 1.0, 48, 0.96, [1.00, 0.15, -0.25], 0.34),
    # Regime 5: Thick-slice non-stationary thoracoabdominal drift with heavy pair+quartet gates
    ("S09_coarse_drift_A",    "regime_coarse_drift",      4099, 10, 24, 24, 4.5, 40, 0.86, [0.75, 0.25, -0.05], 0.32),
    ("S10_coarse_drift_B",    "regime_coarse_drift",      4100, 12, 28, 28, 5.0, 40, 0.85, [0.70, 0.28,  0.00], 0.32),
    # Regime 6: Low-SNR noisy CT with metallic implant (>1500 HU clip) and streak artifacts
    ("S11_lowsnr_metal_A",    "regime_lowsnr_artifact",   4111, 12, 32, 32, 3.5, 44, 0.94, [1.05, 0.15, -0.30], 0.34),
    ("S12_lowsnr_metal_B",    "regime_lowsnr_artifact",   4122, 16, 36, 36, 3.0, 50, 0.95, [1.00, 0.15, -0.25], 0.34),
]


def build_scan(spec):
    name, regime, seed, T, H, W, sz, M, q_scale, g_bias, g_std = spec
    g = torch.Generator().manual_seed(seed)

    z = torch.linspace(-1.0, 1.0, T, dtype=torch.float64)
    y = torch.linspace(-1.0, 1.0, H, dtype=torch.float64)
    x = torch.linspace(-1.0, 1.0, W, dtype=torch.float64)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")

    hu = torch.full((T, H, W), -980.0, dtype=torch.float64)
    body = (xx / 0.84) ** 2 + (yy / 0.72) ** 2 <= 1.0
    inner = (xx / 0.70) ** 2 + (yy / 0.58) ** 2 <= 1.0
    hu[body] = -85.0
    hu[inner] = 45.0
    spine = ((xx - 0.02) ** 2 / 0.014 + (yy - 0.30) ** 2 / 0.016) <= 1.0
    hu[spine] = 680.0

    if regime == "regime_thorax_nodule":
        l1 = ((xx + 0.28) ** 2 / 0.085 + (yy + 0.04) ** 2 / 0.13 + (zz * 0.3) ** 2) <= 1.0
        l2 = ((xx - 0.28) ** 2 / 0.085 + (yy + 0.04) ** 2 / 0.13 + (zz * 0.3) ** 2) <= 1.0
        hu[l1 | l2] = -760.0
        heart = ((xx - 0.08) ** 2 / 0.05 + (yy + 0.12) ** 2 / 0.06 + (zz + 0.1) ** 2 / 0.35) <= 1.0
        hu[heart] = 65.0
        for _ in range(5):
            cx = (torch.rand(1, generator=g).item() - 0.5) * 0.9
            cy = (torch.rand(1, generator=g).item() - 0.5) * 0.7
            cz = (torch.rand(1, generator=g).item() - 0.5) * 1.3
            rad = 0.07 + 0.05 * torch.rand(1, generator=g).item()
            val = -220.0 + 380.0 * torch.rand(1, generator=g).item()
            hu[(xx - cx) ** 2 + (yy - cy) ** 2 + ((zz - cz) * 0.6) ** 2 <= rad ** 2] = val
        noise_sd = 22.0

    elif regime == "regime_abdomen_multiphase":
        liver = ((xx + 0.25) ** 2 / 0.14 + (yy + 0.05) ** 2 / 0.12 + (zz + 0.1) ** 2 / 0.45) <= 1.0
        hu[liver] = 115.0
        spleen = ((xx - 0.40) ** 2 / 0.05 + (yy - 0.08) ** 2 / 0.06 + (zz + 0.15) ** 2 / 0.35) <= 1.0
        hu[spleen] = 102.0
        aorta = ((xx - 0.04 + 0.03 * torch.sin(3.0 * zz)) ** 2 + (yy - 0.12) ** 2) <= 0.008
        hu[aorta] = 250.0
        for _ in range(4):
            cx = -0.35 + 0.45 * torch.rand(1, generator=g).item()
            cy = -0.20 + 0.40 * torch.rand(1, generator=g).item()
            cz = -0.60 + 1.20 * torch.rand(1, generator=g).item()
            val = 28.0 if torch.rand(1, generator=g).item() < 0.5 else 185.0
            hu[(xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2 <= 0.016] = val
        noise_sd = 20.0

    elif regime == "regime_neuro_hemorrhage":
        hu[:] = -990.0
        outer_s = (xx / 0.66) ** 2 + (yy / 0.76) ** 2 + (zz / 0.94) ** 2 <= 1.0
        inner_s = (xx / 0.56) ** 2 + (yy / 0.66) ** 2 + (zz / 0.84) ** 2 <= 1.0
        hu[outer_s] = 1120.0
        hu[inner_s] = 36.0
        vent = ((xx.abs() - 0.10) ** 2 / 0.009 + (yy + 0.05) ** 2 / 0.032 + (zz - 0.05) ** 2 / 0.14) <= 1.0
        hu[vent] = 8.0
        hem = ((xx - 0.20) ** 2 / 0.025 + (yy - 0.12) ** 2 / 0.03 + (zz + 0.08) ** 2 / 0.12) <= 1.0
        hu[hem] = 74.0
        calc = ((xx + 0.16) ** 2 + (yy - 0.06) ** 2 + (zz - 0.10) ** 2) <= 0.009
        hu[calc] = 460.0
        noise_sd = 18.0

    elif regime == "regime_vascular_cta":
        aorta = ((xx - 0.06 * torch.sin(2.5 * zz)) ** 2 + (yy - 0.05 * torch.cos(2.0 * zz)) ** 2) <= 0.012
        hu[aorta] = 320.0
        branch = ((xx - 0.25 - 0.12 * zz) ** 2 + (yy + 0.15) ** 2) <= 0.007
        hu[branch] = 270.0
        plaque = ((xx - 0.09) ** 2 + (yy - 0.04) ** 2 + (zz + 0.2) ** 2) <= 0.008
        hu[plaque] = 920.0
        l_air = ((xx + 0.35) ** 2 / 0.06 + (yy + 0.08) ** 2 / 0.08 + (zz - 0.5) ** 2 / 0.35) <= 1.0
        hu[l_air] = -740.0
        noise_sd = 24.0

    elif regime == "regime_coarse_drift":
        diaph = zz > (0.15 * xx - 0.10 * yy)
        lung_zone = (~diaph) & (((xx.abs() - 0.28) ** 2 / 0.08 + (yy + 0.04) ** 2 / 0.12) <= 1.0)
        hu[lung_zone] = -750.0
        liver_zone = diaph & (((xx + 0.22) ** 2 / 0.15 + (yy + 0.05) ** 2 / 0.13) <= 1.0)
        hu[liver_zone] = 110.0
        stomach = diaph & (((xx - 0.26) ** 2 / 0.06 + (yy + 0.10) ** 2 / 0.06) <= 1.0)
        hu[stomach & (yy < -0.10)] = -920.0
        hu[stomach & (yy >= -0.10)] = 15.0
        hu[inner] = hu[inner] + 20.0 * zz[inner]
        noise_sd = 26.0

    else:  # regime_lowsnr_artifact
        hu[inner] = 48.0 + 18.0 * zz[inner]
        l_air = ((xx + 0.30) ** 2 / 0.07 + (yy + 0.05) ** 2 / 0.10) <= 1.0
        hu[l_air] = -710.0
        metal = ((xx - 0.18) ** 2 + (yy + 0.16) ** 2 + (zz - 0.05) ** 2) <= 0.011
        hu[metal] = 1650.0
        angle = torch.atan2(yy + 0.16, xx - 0.18)
        hu = hu + 55.0 * torch.cos(6.0 * angle) * torch.exp(-((zz - 0.05) / 0.45) ** 2) * body.double()
        noise_sd = 52.0

    hu = hu + torch.randn((T, H, W), generator=g, dtype=torch.float64) * noise_sd
    sy = 220.0 / (H - 1)
    sx = 260.0 / (W - 1)
    xp = ref_patches(hu, (sz, sy, sx))

    questions = (torch.randn((M, 4), generator=g, dtype=torch.float64) * q_scale).clamp(-5.0, 5.0)
    questions[:6, 3] = torch.tensor([-3.0, -1.8, 0.9, 1.8, 2.8, 3.6], dtype=torch.float64)
    gates = F.softmax(
        torch.randn((M, 3), generator=g, dtype=torch.float64) * g_std
        + torch.tensor(g_bias, dtype=torch.float64),
        dim=-1,
    )
    return {
        "name": name,
        "regime": regime,
        "T": T,
        "H": H,
        "W": W,
        "L": T * (H // 4) * (W // 4),
        "M": M,
        "spacing": (sz, sy, sx),
        "x": xp.contiguous(),
        "questions": questions.contiguous(),
        "gates": gates.contiguous(),
    }


def build_all_scans():
    return [build_scan(spec) for spec in SCAN_SPECS]


def build_boundary_scan_minimal():
    """Minimal valid boundary scan per CONTRACT.md: T=6, H=16, W=16, M=1."""
    g = torch.Generator().manual_seed(9001)
    hu = torch.randn((6, 16, 16), generator=g, dtype=torch.float64) * 300.0 + 50.0
    xp = ref_patches(hu, (5.0, 220.0 / 15.0, 260.0 / 15.0))
    questions = torch.tensor([[4.5, -4.5, 3.0, -5.0]], dtype=torch.float64)
    gates = torch.tensor([[0.70, 0.20, 0.10]], dtype=torch.float64)
    return xp.contiguous(), questions.contiguous(), gates.contiguous()
