"""Independent hidden clinical multiphase CT study & adversarial readout generators.

Covers 6 distinct clinical/physical CT regimes (2 studies each = 12 scored studies),
a minimum-size identical-phase interface case, and 6 adversarial autograd/readout cases.
"""
import numpy as np
import torch
from hidden_reference import ref_patches


def _make_grid(T: int, H: int, W: int):
    z = torch.linspace(-1.0, 1.0, T, dtype=torch.float64)
    y = torch.linspace(-1.0, 1.0, H, dtype=torch.float64)
    x = torch.linspace(-1.0, 1.0, W, dtype=torch.float64)
    return torch.meshgrid(z, y, x, indexing="ij")


def _ellipsoid(zz, yy, xx, cz, cy, cx, rz, ry, rx, sharpness=10.0):
    d2 = ((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
    return torch.sigmoid(sharpness * (1.0 - d2))


def _cylinder(yy, xx, cy, cx, ry, rx, sharpness=12.0):
    d2 = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
    return torch.sigmoid(sharpness * (1.0 - d2))


def _build_torso(
    zz,
    yy,
    xx,
    rng: np.random.Generator,
    lung_base: bool = False,
    bone_hu: float = 640.0,
    noise_std: float = 8.0,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
):
    """Build registered 4-phase (baseline, arterial, venous, delayed) torso CT HU [4, T, H, W]."""
    T, H, W = zz.shape
    hu = torch.full((4, T, H, W), -985.0, dtype=torch.float64)

    # Torso soft-tissue envelope (subcutaneous fat -92 HU)
    body = _ellipsoid(zz, yy, xx, 0.0, 0.04 + shift_y, shift_x, 3.0, 0.72, 0.84, sharpness=13.0)
    hu = hu + body * 893.0

    # Paraspinal & abdominal wall musculature (44 HU -> subtle venous +9 HU)
    cavity = _ellipsoid(zz, yy, xx, 0.0, 0.03 + shift_y, shift_x, 3.0, 0.58, 0.70, sharpness=11.0)
    muscle_curve = torch.tensor([44.0, 48.0, 54.0, 51.0], dtype=torch.float64)[:, None, None, None]
    hu = hu * (1.0 - cavity) + cavity * muscle_curve

    # Vertebral body / spine (posterior midline, positive y)
    spine = _cylinder(yy, xx, 0.43 + shift_y, shift_x, 0.14, 0.14, sharpness=12.0)
    hu = hu * (1.0 - spine) + spine * bone_hu

    # Liver (right upper quadrant -> negative x)
    liver = _ellipsoid(zz, yy, xx, -0.06, -0.06 + shift_y, -0.30 + shift_x, 0.85, 0.34, 0.36, sharpness=10.0)
    liver_curve = torch.tensor([56.0, 72.0, 114.0, 88.0], dtype=torch.float64)[:, None, None, None]
    hu = hu * (1.0 - liver) + liver * liver_curve

    # Spleen (left posterior -> positive x, positive y)
    spleen = _ellipsoid(zz, yy, xx, -0.04, 0.10 + shift_y, 0.42 + shift_x, 0.68, 0.23, 0.22, sharpness=10.0)
    spleen_curve = torch.tensor([48.0, 126.0, 116.0, 80.0], dtype=torch.float64)[:, None, None, None]
    hu = hu * (1.0 - spleen) + spleen * spleen_curve

    # Bilateral kidneys (posterior paraspinal)
    rkid = _ellipsoid(zz, yy, xx, 0.18, 0.24 + shift_y, -0.27 + shift_x, 0.46, 0.16, 0.14, sharpness=10.0)
    lkid = _ellipsoid(zz, yy, xx, 0.14, 0.24 + shift_y, 0.28 + shift_x, 0.46, 0.16, 0.14, sharpness=10.0)
    kid = torch.clamp(rkid + lkid, 0.0, 1.0)
    kid_curve = torch.tensor([36.0, 162.0, 146.0, 112.0], dtype=torch.float64)[:, None, None, None]
    hu = hu * (1.0 - kid) + kid * kid_curve

    # Abdominal aorta (intense arterial bolus + washout)
    aorta = _cylinder(yy, xx, 0.19 + shift_y, 0.05 + shift_x, 0.08, 0.08, sharpness=13.0)
    aorta_curve = torch.tensor([44.0, 305.0, 142.0, 96.0], dtype=torch.float64)[:, None, None, None]
    hu = hu * (1.0 - aorta) + aorta * aorta_curve

    # Main portal vein (venous peak)
    pv = _cylinder(yy, xx, 0.04 + shift_y, -0.10 + shift_x, 0.07, 0.07, sharpness=12.0)
    pv_curve = torch.tensor([42.0, 76.0, 192.0, 112.0], dtype=torch.float64)[:, None, None, None]
    hu = hu * (1.0 - pv) + pv * pv_curve

    if lung_base:
        rlung = _ellipsoid(zz, yy, xx, 0.72, -0.04 + shift_y, -0.32 + shift_x, 0.42, 0.34, 0.28, sharpness=10.0)
        llung = _ellipsoid(zz, yy, xx, 0.75, -0.01 + shift_y, 0.34 + shift_x, 0.40, 0.32, 0.26, sharpness=10.0)
        lung = torch.clamp(rlung + llung, 0.0, 1.0)
        lung_curve = torch.tensor([-765.0, -756.0, -758.0, -762.0], dtype=torch.float64)[:, None, None, None]
        hu = hu * (1.0 - lung) + lung * lung_curve

    if noise_std > 0.0:
        noise = torch.from_numpy(rng.normal(0.0, noise_std, size=(4, T, H, W))).to(torch.float64)
        hu = hu + noise
    return hu


def _sample_multiscale_queries_and_gates(
    rng: np.random.Generator,
    M: int,
    gate_alpha,
    spatial_std: float,
    atten_std: float,
    fine_boost: float = 1.35,
    coarse_damp: float = 0.72,
):
    """Sample clinically realistic multiscale queries [-5, 5]^4 and positive gates summing to 1."""
    g = rng.dirichlet(np.asarray(gate_alpha, dtype=np.float64), size=M)
    g = np.clip(g, 0.025, 1.0)
    g = g / g.sum(axis=1, keepdims=True)

    # Scale query sharpness with multiscale gate: finer queries probe sharper focal regions,
    # coarser quartet-heavy queries probe broader organ/compartment envelopes.
    scale = g[:, 0] * fine_boost + g[:, 1] * 1.0 + g[:, 2] * coarse_damp  # [M]
    q = np.empty((M, 4), dtype=np.float64)
    q[:, :3] = rng.normal(0.0, spatial_std, size=(M, 3)) * scale[:, None]
    q[:, 3] = rng.normal(0.0, atten_std, size=(M,)) * scale

    # Ensure a subset of strong enhancement-sensitive queries probing arterial/delayed kinetics
    n_enh = max(3, M // 5)
    signs = rng.choice([-1.0, 1.0], size=n_enh)
    q[:n_enh, 3] = signs * rng.uniform(atten_std * 1.1, atten_std * 1.9, size=n_enh) * scale[:n_enh]

    q = np.clip(q, -4.75, 4.75)
    return torch.from_numpy(q).to(torch.float64), torch.from_numpy(g).to(torch.float64)


REGIME_SPECS = [
    ("hypervascular_hcc_washout", 0, 2101),
    ("hypervascular_hcc_washout", 1, 2102),
    ("delayed_fibrotic_crossover", 0, 2201),
    ("delayed_fibrotic_crossover", 1, 2202),
    ("multiscale_gate_skew", 0, 2301),
    ("multiscale_gate_skew", 1, 2302),
    ("high_contrast_calc_metal", 0, 2401),
    ("high_contrast_calc_metal", 1, 2402),
    ("anisotropic_slice_spacing", 0, 2501),
    ("anisotropic_slice_spacing", 1, 2502),
    ("low_snr_renal_excretory", 0, 2601),
    ("low_snr_renal_excretory", 1, 2602),
]


def build_scored_study(regime: str, variant: int, seed: int):
    """Build one hidden scored multiphase CT study strictly compliant with CONTRACT.md."""
    rng = np.random.default_rng(seed)
    sx = 0.03 * (1 if variant == 1 else -1)
    sy = -0.02 * (1 if variant == 1 else -1)

    if regime == "hypervascular_hcc_washout":
        if variant == 0:
            T, H, W, s, M = 10, 28, 32, 2.5, 28
        else:
            T, H, W, s, M = 14, 32, 36, 2.0, 36
        zz, yy, xx = _make_grid(T, H, W)
        hu = _build_torso(zz, yy, xx, rng, lung_base=False, noise_std=9.0, shift_x=sx, shift_y=sy)
        # Two LI-RADS hypervascular HCC nodules: intense arterial spike + portal/delayed washout
        l1 = _ellipsoid(zz, yy, xx, -0.18 + 0.14 * variant, -0.14, -0.36, 0.32, 0.14, 0.14, sharpness=12.0)
        l2 = _ellipsoid(zz, yy, xx, 0.26 - 0.12 * variant, 0.02, -0.22, 0.28, 0.12, 0.12, sharpness=12.0)
        hcc1 = torch.tensor([46.0, 198.0, 80.0, 60.0], dtype=torch.float64)[:, None, None, None]
        hcc2 = torch.tensor([48.0, 182.0, 74.0, 56.0], dtype=torch.float64)[:, None, None, None]
        hu = hu * (1.0 - l1) + l1 * hcc1
        hu = hu * (1.0 - l2) + l2 * hcc2
        cyst = _ellipsoid(zz, yy, xx, 0.10, -0.18, -0.18, 0.22, 0.10, 0.10, sharpness=12.0)
        hu = hu * (1.0 - cyst) + cyst * 10.0
        q, g = _sample_multiscale_queries_and_gates(rng, M, [2.8, 1.4, 0.80], spatial_std=0.42, atten_std=0.78)

    elif regime == "delayed_fibrotic_crossover":
        if variant == 0:
            T, H, W, s, M = 12, 28, 32, 3.0, 32
        else:
            T, H, W, s, M = 16, 36, 32, 1.8, 40
        zz, yy, xx = _make_grid(T, H, W)
        hu = _build_torso(zz, yy, xx, rng, lung_base=False, noise_std=9.0, shift_x=sx, shift_y=sy)
        # Progressive delayed-enhancing cholangiocarcinoma / hemangioma right next to arterial washout shunt
        fib = _ellipsoid(zz, yy, xx, -0.06 + 0.12 * variant, -0.10, -0.26, 0.36, 0.16, 0.16, sharpness=11.0)
        fib_curve = torch.tensor([36.0, 50.0, 120.0, 192.0], dtype=torch.float64)[:, None, None, None]
        hu = hu * (1.0 - fib) + fib * fib_curve
        art = _ellipsoid(zz, yy, xx, -0.06 + 0.12 * variant, -0.10, -0.43, 0.30, 0.13, 0.12, sharpness=12.0)
        art_curve = torch.tensor([42.0, 218.0, 90.0, 62.0], dtype=torch.float64)[:, None, None, None]
        hu = hu * (1.0 - art) + art * art_curve
        scar = _ellipsoid(zz, yy, xx, 0.30, -0.20, 0.08, 0.28, 0.12, 0.13, sharpness=11.0)
        scar_curve = torch.tensor([34.0, 44.0, 98.0, 168.0], dtype=torch.float64)[:, None, None, None]
        hu = hu * (1.0 - scar) + scar * scar_curve
        q, g = _sample_multiscale_queries_and_gates(rng, M, [2.6, 1.45, 0.85], spatial_std=0.41, atten_std=0.84)

    elif regime == "multiscale_gate_skew":
        if variant == 0:
            T, H, W, s, M = 10, 28, 32, 3.5, 32
        else:
            T, H, W, s, M = 14, 32, 36, 2.2, 44
        zz, yy, xx = _make_grid(T, H, W)
        hu = _build_torso(zz, yy, xx, rng, lung_base=True, noise_std=8.5, shift_x=sx, shift_y=sy)
        eff = _ellipsoid(zz, yy, xx, 0.56, 0.22, -0.34, 0.28, 0.18, 0.20, sharpness=10.0)
        hu = hu * (1.0 - eff) + eff * 14.0
        dome = _ellipsoid(zz, yy, xx, 0.20, -0.14, -0.26, 0.24, 0.13, 0.14, sharpness=12.0)
        dome_curve = torch.tensor([48.0, 188.0, 86.0, 64.0], dtype=torch.float64)[:, None, None, None]
        hu = hu * (1.0 - dome) + dome * dome_curve
        # Heavily skewed toward pair and quartet gates to test pooling hierarchy coherence
        q, g = _sample_multiscale_queries_and_gates(
            rng, M, [1.85, 1.90, 1.45], spatial_std=0.39, atten_std=0.74, fine_boost=1.22, coarse_damp=0.66
        )

    elif regime == "high_contrast_calc_metal":
        if variant == 0:
            T, H, W, s, M = 12, 32, 36, 2.5, 36
        else:
            T, H, W, s, M = 16, 36, 40, 1.6, 44
        zz, yy, xx = _make_grid(T, H, W)
        hu = _build_torso(zz, yy, xx, rng, lung_base=False, bone_hu=800.0, noise_std=10.0, shift_x=sx, shift_y=sy)
        # Calcified aortic plaque (1150 HU) + clipped surgical clip (1850 HU -> 1500 HU in ch3) + bowel gas
        plaque = _ellipsoid(zz, yy, xx, 0.05, 0.14, 0.04, 0.26, 0.08, 0.09, sharpness=14.0)
        hu = hu * (1.0 - plaque) + plaque * 1150.0
        clip = _ellipsoid(zz, yy, xx, -0.24 + 0.18 * variant, -0.02, -0.12, 0.16, 0.07, 0.08, sharpness=15.0)
        hu = hu * (1.0 - clip) + clip * 1850.0
        gas = _ellipsoid(zz, yy, xx, -0.18, -0.34, 0.16, 0.34, 0.14, 0.18, sharpness=12.0)
        hu = hu * (1.0 - gas) + gas * (-940.0)
        aneu = _ellipsoid(zz, yy, xx, 0.24, 0.08, 0.18, 0.24, 0.11, 0.11, sharpness=12.0)
        aneu_curve = torch.tensor([44.0, 340.0, 152.0, 100.0], dtype=torch.float64)[:, None, None, None]
        hu = hu * (1.0 - aneu) + aneu * aneu_curve
        q, g = _sample_multiscale_queries_and_gates(rng, M, [2.6, 1.40, 0.85], spatial_std=0.40, atten_std=0.68)

    elif regime == "anisotropic_slice_spacing":
        if variant == 0:
            # Thin slices, long z-stack (s=1.0 mm, P=1536, L=6144)
            T, H, W, s, M = 24, 32, 32, 1.0, 40
        else:
            # Thick slices, wide FOV (s=5.0 mm, P=1056, sharp axial jumps)
            T, H, W, s, M = 8, 44, 48, 5.0, 36
        zz, yy, xx = _make_grid(T, H, W)
        hu = _build_torso(zz, yy, xx, rng, lung_base=(variant == 0), noise_std=9.0, shift_x=sx, shift_y=sy)
        f1 = _ellipsoid(zz, yy, xx, -0.52, -0.12, -0.30, 0.18, 0.14, 0.14, sharpness=13.0)
        f2 = _ellipsoid(zz, yy, xx, 0.44, 0.08, -0.26, 0.18, 0.14, 0.14, sharpness=13.0)
        c1 = torch.tensor([45.0, 206.0, 84.0, 60.0], dtype=torch.float64)[:, None, None, None]
        c2 = torch.tensor([38.0, 54.0, 124.0, 178.0], dtype=torch.float64)[:, None, None, None]
        hu = hu * (1.0 - f1) + f1 * c1
        hu = hu * (1.0 - f2) + f2 * c2
        q, g = _sample_multiscale_queries_and_gates(rng, M, [2.7, 1.40, 0.85], spatial_std=0.40, atten_std=0.74)

    elif regime == "low_snr_renal_excretory":
        if variant == 0:
            T, H, W, s, M = 12, 32, 36, 2.0, 44
        else:
            T, H, W, s, M = 16, 36, 36, 2.4, 56
        zz, yy, xx = _make_grid(T, H, W)
        hu = _build_torso(zz, yy, xx, rng, lung_base=False, noise_std=22.0, shift_x=sx, shift_y=sy)
        # Delayed excretory collecting-system opacification (peaks strongly at p=3) + hypervascular RCC (p=1 peak)
        pelvis_r = _ellipsoid(zz, yy, xx, 0.18, 0.22, -0.22, 0.22, 0.09, 0.08, sharpness=12.0)
        pelvis_l = _ellipsoid(zz, yy, xx, 0.14, 0.22, 0.22, 0.22, 0.09, 0.08, sharpness=12.0)
        pelvis = torch.clamp(pelvis_r + pelvis_l, 0.0, 1.0)
        pelvis_curve = torch.tensor([12.0, 22.0, 78.0, 315.0], dtype=torch.float64)[:, None, None, None]
        hu = hu * (1.0 - pelvis) + pelvis * pelvis_curve
        rcc = _ellipsoid(zz, yy, xx, 0.22, 0.28, 0.36, 0.24, 0.12, 0.12, sharpness=12.0)
        rcc_curve = torch.tensor([40.0, 212.0, 100.0, 68.0], dtype=torch.float64)[:, None, None, None]
        hu = hu * (1.0 - rcc) + rcc * rcc_curve
        q, g = _sample_multiscale_queries_and_gates(rng, M, [2.8, 1.30, 0.75], spatial_std=0.43, atten_std=0.85)

    else:
        raise ValueError(f"Unknown regime: {regime}")

    spacing = (float(s), 220.0 / (H - 1), 260.0 / (W - 1))
    phases = [ref_patches(hu[p], spacing) for p in range(4)]
    x = torch.cat(phases, dim=1).contiguous()
    return {
        "id": f"{regime}_v{variant}",
        "regime": regime,
        "variant": variant,
        "dims": {"T": T, "H": H, "W": W, "s": float(s), "M": M, "P": T * (H // 4) * (W // 4)},
        "x": x,
        "questions": q.contiguous(),
        "gates": g.contiguous(),
        "slots": 24,
    }


def build_min_size_interface_case():
    """Minimum-size interface case: T=6, H=W=16, M=1, repeated identical phase."""
    rng = np.random.default_rng(9001)
    T, H, W, s = 6, 16, 16, 3.0
    zz, yy, xx = _make_grid(T, H, W)
    hu0 = _build_torso(zz, yy, xx, rng, lung_base=False, noise_std=6.0)[0]
    spacing = (s, 220.0 / (H - 1), 260.0 / (W - 1))
    p0 = ref_patches(hu0, spacing)
    x = p0.repeat(1, 4, 1, 1).contiguous()  # identical phase repeated 4 times
    q = torch.tensor([[0.75, -0.45, 0.30, 1.15]], dtype=torch.float64)
    g = torch.tensor([[0.50, 0.30, 0.20]], dtype=torch.float64)
    return {"id": "min_size_interface", "x": x, "questions": q, "gates": g, "slots": 24, "T": T, "H": H, "W": W, "M": 1}


def build_readout_autograd_cases():
    """Build 6 adversarial differentiable readout & reverse-autograd test cases."""
    cases = []

    def _base_tensors(seed, T, H, W, M, gate_mult):
        gen = torch.Generator().manual_seed(seed)
        N = (H // 4) * (W // 4)
        P = T * N
        x = torch.randn((1, 4 * T, N, 8), generator=gen, dtype=torch.float64) * 0.45
        q = (torch.rand((M, 4), generator=gen, dtype=torch.float64) * 9.0 - 4.5)
        g_raw = torch.softmax(torch.randn((M, 3), generator=gen, dtype=torch.float64), dim=-1)
        g = g_raw * torch.tensor(gate_mult, dtype=torch.float64)[None, :]
        field = (torch.rand((24, 4 * P), generator=gen, dtype=torch.float64) * 30.0 - 15.0)
        masses = (torch.rand((42,), generator=gen, dtype=torch.float64) * 16.0 - 8.0)
        cz = torch.randn((4, M), generator=gen, dtype=torch.float64)
        cy = torch.randn((4, M, 8), generator=gen, dtype=torch.float64)
        cj = torch.randn((4, M, 8, 4), generator=gen, dtype=torch.float64)
        return x, q, g, field, masses, cz, cy, cj

    # Case 1: Minimum M=1 with unnormalized scaled gates
    x, q, g, field, masses, cz, cy, cj = _base_tensors(7101, 6, 16, 16, 1, [1.45, 0.82, 1.68])
    cases.append({
        "name": "readout_min_m1",
        "x": x, "questions": q, "gates": g, "field": field, "masses": masses,
        "cz": cz, "cy": cy, "cj": cj,
    })

    # Case 2: Exact saliency ties across tracks (smaller i must win tie; fixed indices on backward)
    x, q, g, field, masses, cz, cy, cj = _base_tensors(7102, 6, 16, 16, 16, [0.90, 1.35, 1.55])
    P = 6 * 16
    field = field.clone()
    for r in range(6):
        # Create exact 4-way saliency ties at tracks 3, 7, 11, 15 (tracks 3 and 7 must win!)
        for idx in (3, 7, 11, 15):
            field[r, idx::P] = 12.0 + r * 0.5
        # Suppress other tracks so these 4 strictly tie for top
        mask = torch.ones(P, dtype=torch.bool)
        mask[[3, 7, 11, 15]] = False
        for p in range(4):
            field[r, p * P : (p + 1) * P][mask] = -25.0
    cases.append({
        "name": "readout_saliency_ties",
        "x": x, "questions": q, "gates": g, "field": field, "masses": masses,
        "cz": cz, "cy": cy, "cj": cj,
    })

    # Case 3: Exact peak_hold ties across phases (earlier peak must receive gradient!)
    x, q, g, field, masses, cz, cy, cj = _base_tensors(7103, 6, 16, 16, 18, [1.20, 1.10, 0.85])
    x = x.clone()
    T = 6
    # Phase 1 > baseline, Phase 2 == Phase 1 (exact tie!), Phase 3 == Phase 1 on half and higher on half
    x[0, T : 2 * T, :, 3] = x[0, 0:T, :, 3] + 0.35
    x[0, 2 * T : 3 * T, :, 3] = x[0, T : 2 * T, :, 3]
    x[0, 3 * T : 4 * T, :8, 3] = x[0, T : 2 * T, :8, 3]
    x[0, 3 * T : 4 * T, 8:, 3] = x[0, T : 2 * T, 8:, 3] + 0.25
    cases.append({
        "name": "readout_peak_ties",
        "x": x, "questions": q, "gates": g, "field": field, "masses": masses,
        "cz": cz, "cy": cy, "cj": cj,
    })

    # Case 4: Extreme logits (+/-60 field, +/-20 masses), max M=128, boundary queries +/-5.0
    x, q, g, field, masses, cz, cy, cj = _base_tensors(7104, 6, 16, 16, 128, [0.80, 1.70, 1.25])
    q = q.clone()
    q[:8] = torch.tensor(
        [
            [5.0, 5.0, 5.0, 5.0],
            [-5.0, -5.0, -5.0, -5.0],
            [5.0, -5.0, 5.0, -5.0],
            [-5.0, 5.0, -5.0, 5.0],
            [0.0, 0.0, 0.0, 5.0],
            [0.0, 0.0, 0.0, -5.0],
            [5.0, 0.0, 0.0, 0.0],
            [0.0, 5.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    field = field.clone()
    P = 6 * 16
    field[0, 0] = 60.0
    field[0, 1] = -60.0
    field[1, 2::P] = 60.0
    field[1, 5::P] = 60.0
    field[2, :] = -60.0
    field[2, 10] = -60.0
    field[2, 20] = -60.0
    field = field.clamp(-60.0, 60.0)
    masses = torch.linspace(-20.0, 20.0, 42, dtype=torch.float64)
    cases.append({
        "name": "readout_extreme_logits_m128",
        "x": x, "questions": q, "gates": g, "field": field, "masses": masses,
        "cz": cz, "cy": cy, "cj": cj,
    })

    # Case 5: Washout & delayed crossover across all 4 phases with mixed non-unit gates
    x, q, g, field, masses, cz, cy, cj = _base_tensors(7105, 8, 20, 20, 32, [1.62, 0.88, 1.33])
    x = x.clone()
    T = 8
    N = 25
    # First half of patches: arterial peak + venous/delayed washout
    x[0, T : 2 * T, :12, 3] = x[0, 0:T, :12, 3] + 0.55
    x[0, 2 * T : 3 * T, :12, 3] = x[0, 0:T, :12, 3] + 0.15
    x[0, 3 * T : 4 * T, :12, 3] = x[0, 0:T, :12, 3] - 0.05
    # Second half of patches: delayed progressive peak
    x[0, T : 2 * T, 12:, 3] = x[0, 0:T, 12:, 3] + 0.05
    x[0, 2 * T : 3 * T, 12:, 3] = x[0, 0:T, 12:, 3] + 0.30
    x[0, 3 * T : 4 * T, 12:, 3] = x[0, 0:T, 12:, 3] + 0.65
    cases.append({
        "name": "readout_washout_crossover",
        "x": x, "questions": q, "gates": g, "field": field, "masses": masses,
        "cz": cz, "cy": cy, "cj": cj,
    })

    # Case 6: Skewed priors and high-gain PSD stress (M=64)
    x, q, g, field, masses, cz, cy, cj = _base_tensors(7106, 6, 20, 16, 64, [0.85, 1.50, 1.65])
    masses = masses.clone()
    masses[0] = 20.0
    masses[1:24] = -18.0
    masses[24] = 19.5
    masses[25:36] = -19.5
    masses[36] = 20.0
    masses[37:42] = -20.0
    cases.append({
        "name": "readout_skewed_prior_psd",
        "x": x, "questions": q, "gates": g, "field": field, "masses": masses,
        "cz": cz, "cy": cy, "cj": cj,
    })

    return cases
