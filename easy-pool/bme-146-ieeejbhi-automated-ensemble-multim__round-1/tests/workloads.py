"""Independent deterministic synthetic dermatology panel & hidden workload generator."""

from __future__ import annotations

import numpy as np
import torch
from src.panel import Camera, Panel

# Classes: 0=AK, 1=BCC, 2=MEL, 3=NEV, 4=SCC, 5=SEK
# Malignant M = {1, 2, 4}, Benign B = {0, 3, 5}
CLASS_BASE_PRIOR = np.array([0.16, 0.16, 0.13, 0.28, 0.11, 0.16], dtype=np.float64)

# Realistic clinical chart class profiles (clear non-ambiguous patients have crisp clinical signal;
# ambiguous patients have missing symptoms & overlapping demographics -> high imaging VOI!)
AGE_MEAN = np.array([0.74, 0.56, 0.48, 0.28, 0.80, 0.65], dtype=np.float64)
AGE_STD = np.array([0.055, 0.06, 0.07, 0.06, 0.055, 0.06], dtype=np.float64)

# 14 anatomical sites:
# 0:arm, 1:neck, 2:face, 3:hand, 4:forearm, 5:chest, 6:nose, 7:thigh,
# 8:scalp, 9:ear, 10:back, 11:foot, 12:abdomen, 13:lip
SITE_PROBS = np.array([
    [0.04, 0.03, 0.34, 0.18, 0.24, 0.01, 0.05, 0.01, 0.04, 0.02, 0.01, 0.01, 0.01, 0.01],  # AK: sun-exposed face/forearm/hand
    [0.03, 0.08, 0.28, 0.01, 0.03, 0.06, 0.32, 0.01, 0.04, 0.07, 0.04, 0.01, 0.01, 0.01],  # BCC: nose/face/ear
    [0.08, 0.03, 0.03, 0.02, 0.03, 0.14, 0.01, 0.16, 0.02, 0.01, 0.32, 0.08, 0.06, 0.01],  # MEL: back/thigh/chest/foot
    [0.18, 0.08, 0.04, 0.02, 0.08, 0.16, 0.01, 0.12, 0.02, 0.01, 0.14, 0.02, 0.11, 0.01],  # NEV: trunk/limbs (young)
    [0.03, 0.04, 0.16, 0.14, 0.08, 0.02, 0.06, 0.01, 0.18, 0.16, 0.01, 0.01, 0.01, 0.09],  # SCC: scalp/ear/lip/hand
    [0.05, 0.12, 0.06, 0.01, 0.03, 0.24, 0.01, 0.04, 0.03, 0.01, 0.28, 0.01, 0.10, 0.01],  # SEK: chest/back/abdomen/neck
], dtype=np.float64)
SITE_PROBS /= SITE_PROBS.sum(axis=1, keepdims=True)

# 6 symptoms: itch, growth, pain, change, bleeding, elevation (P(true | observed))
SYMPTOM_TRUE_PROBS = np.array([
    [0.86, 0.12, 0.10, 0.16, 0.08, 0.08],  # AK: itchy, flat/scaly, not bleeding/growing
    [0.18, 0.80, 0.14, 0.45, 0.88, 0.84],  # BCC: bleeding, growing, elevated, painless
    [0.14, 0.88, 0.12, 0.94, 0.30, 0.22],  # MEL: rapid change & growth, flat/mildly raised
    [0.06, 0.05, 0.03, 0.05, 0.03, 0.24],  # NEV: quiet/stable
    [0.35, 0.86, 0.90, 0.72, 0.78, 0.84],  # SCC: painful, bleeding, growing, elevated
    [0.82, 0.10, 0.04, 0.08, 0.05, 0.94],  # SEK: stuck-on elevated, itchy, no bleed/pain/growth
], dtype=np.float64)

# Physical optical density (RGB) profiles per class:
# (core_rgb [3], border_rgb [3], asymmetry_vec [4], periphery_rgb [3])
# In natural-log OD: higher R/G/B = darker melanin; high G/B with lower R = red erythema/vascularity
CLASS_CORE_RGB = np.array([
    [0.18, 0.46, 0.52],  # AK: scaly erythematous pinkish-red
    [0.24, 0.58, 0.42],  # BCC: pearly translucent telangiectatic
    [0.95, 1.05, 1.12],  # MEL: deep dark variegated melanin
    [0.56, 0.66, 0.74],  # NEV: uniform medium brown
    [0.34, 0.68, 0.72],  # SCC: keratotic red-yellowish crusted
    [0.74, 0.62, 0.40],  # SEK: waxy yellowish-brown hyperkeratotic
], dtype=np.float64)

CLASS_BORDER_RGB = np.array([
    [0.12, 0.30, 0.34],  # AK
    [0.38, 0.52, 0.38],  # BCC: rolled pearly border
    [0.72, 0.80, 0.88],  # MEL: dark irregular spreading border
    [0.30, 0.36, 0.42],  # NEV: smooth lighter rim
    [0.28, 0.54, 0.58],  # SCC: indurated erythematous rim
    [0.64, 0.52, 0.34],  # SEK: sharp demarcated border
], dtype=np.float64)

CLASS_ASYM_STRENGTH = np.array([0.16, 0.24, 0.52, 0.06, 0.34, 0.14], dtype=np.float64)
CLASS_HALO_RGB = np.array([
    [0.06, 0.16, 0.18],  # AK: mild actinic erythema
    [0.04, 0.12, 0.10],  # BCC
    [0.14, 0.18, 0.24],  # MEL: subtle pigmented halo
    [0.02, 0.03, 0.04],  # NEV: clean skin
    [0.10, 0.26, 0.28],  # SCC: inflamed rim
    [0.02, 0.04, 0.02],  # SEK: sharp drop-off
], dtype=np.float64)


def make_region_map(H: int) -> np.ndarray:
    """Create (H, H) int64 anatomical lesion region map: 0=center, 1..4=border sectors, 5=periphery."""
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, H), indexing="ij")
    rr = np.sqrt(xx ** 2 + yy ** 2)
    reg = np.full((H, H), 5, dtype=np.int64)
    in_border = (rr > 0.36) & (rr <= 0.76)
    reg[in_border & (yy < 0) & (xx >= 0)] = 1
    reg[in_border & (yy < 0) & (xx < 0)] = 2
    reg[in_border & (yy >= 0) & (xx < 0)] = 3
    reg[in_border & (yy >= 0) & (xx >= 0)] = 4
    reg[rr <= 0.36] = 0
    return reg


def build_camera_filters(H: int, rng: np.random.Generator) -> tuple[Camera, Camera]:
    """Construct physically distinct fixed (DC-sensitive) and adapted (DC-invariant contrast) cameras."""
    reg = make_region_map(H)
    d_img = 3 * H * H

    # Fixed camera: 16 spatial-color absolute OD filters (DC-sensitive!)
    F_fix = np.zeros((16, 3, H, W := H), dtype=np.float64)
    # 0..2: center R, G, B mean OD
    for c in range(3):
        m = (reg == 0)
        F_fix[c, c, m] = 1.0 / m.sum()
    # 3..5: border (regions 1..4) R, G, B mean OD
    m_b = (reg >= 1) & (reg <= 4)
    for c in range(3):
        F_fix[3 + c, c, m_b] = 1.0 / m_b.sum()
    # 6..8: periphery R, G, B mean OD
    m_p = (reg == 5)
    for c in range(3):
        F_fix[6 + c, c, m_p] = 1.0 / m_p.sum()
    # 9..12: sector-specific pigment filters (regions 1..4)
    for s in range(4):
        ms = (reg == (1 + s))
        F_fix[9 + s, 0, ms] = 0.35 / ms.sum()
        F_fix[9 + s, 1, ms] = 0.35 / ms.sum()
        F_fix[9 + s, 2, ms] = 0.30 / ms.sum()
    # 13..15: color ratio / chromaticity filters across lesion
    m_l = (reg <= 4)
    F_fix[13, 0, m_l] = 1.2 / m_l.sum()
    F_fix[13, 1, m_l] = -0.8 / m_l.sum()
    F_fix[14, 1, m_l] = 1.1 / m_l.sum()
    F_fix[14, 2, m_l] = -0.9 / m_l.sum()
    F_fix[15, 2, m_l] = 1.0 / m_l.sum()
    F_fix[15, 0, m_l] = -0.7 / m_l.sum()

    # Small deterministic spatial ripple so all pixels have nontrivial attribution
    F_fix += rng.normal(0.0, 0.008, size=F_fix.shape)
    b_fix = np.array(
        [-0.25, -0.35, -0.35, -0.20, -0.30, -0.28, -0.02, -0.04, -0.04,
         -0.25, -0.25, -0.25, -0.25, 0.10, 0.05, 0.05],
        dtype=np.float64,
    )

    # Adapted camera: 16 strictly zero-spatial-DC center-vs-periphery and asymmetry filters!
    # Invariant to uniform dark-skin optical density shifts!
    F_adp = np.zeros((16, 3, H, W), dtype=np.float64)
    # 0..2: center minus periphery R, G, B contrast
    for c in range(3):
        F_adp[c, c, reg == 0] = 1.0 / (reg == 0).sum()
        F_adp[c, c, reg == 5] = -1.0 / (reg == 5).sum()
    # 3..5: border minus periphery R, G, B contrast
    for c in range(3):
        F_adp[3 + c, c, m_b] = 1.0 / m_b.sum()
        F_adp[3 + c, c, reg == 5] = -1.0 / (reg == 5).sum()
    # 6..8: center minus border R, G, B contrast
    for c in range(3):
        F_adp[6 + c, c, reg == 0] = 1.0 / (reg == 0).sum()
        F_adp[6 + c, c, m_b] = -1.0 / m_b.sum()
    # 9..12: signed quadrant asymmetry contrasts (Q1-Q3, Q2-Q4, Q1-Q2, Q3-Q4)
    pairs = [(1, 3), (2, 4), (1, 2), (3, 4)]
    for idx_p, (q1, q2) in enumerate(pairs):
        m1 = (reg == q1)
        m2 = (reg == q2)
        for c in range(3):
            F_adp[9 + idx_p, c, m1] = 0.5 / m1.sum()
            F_adp[9 + idx_p, c, m2] = -0.5 / m2.sum()
    # 13..15: lesion-minus-periphery chromatic contrasts
    for idx_c, (c_pos, c_neg) in enumerate([(0, 1), (1, 2), (2, 0)]):
        F_adp[13 + idx_c, c_pos, m_l] = 0.9 / m_l.sum()
        F_adp[13 + idx_c, c_pos, reg == 5] = -0.9 / (reg == 5).sum()
        F_adp[13 + idx_c, c_neg, m_l] = -0.7 / m_l.sum()
        F_adp[13 + idx_c, c_neg, reg == 5] = 0.7 / (reg == 5).sum()

    noise_a = rng.normal(0.0, 0.006, size=F_adp.shape)
    # Enforce exact zero spatial sum per channel per filter -> exact DC invariance!
    noise_a -= noise_a.mean(axis=(2, 3), keepdims=True)
    F_adp += noise_a
    # Re-enforce exact zero spatial sum per channel per filter
    F_adp -= F_adp.mean(axis=(2, 3), keepdims=True)

    b_adp = np.array(
        [-0.22, -0.32, -0.32, -0.18, -0.26, -0.24, -0.05, -0.06, -0.06,
         0.08, 0.08, 0.08, 0.08, 0.08, 0.05, 0.05],
        dtype=np.float64,
    )

    cam_fix = Camera(torch.from_numpy(F_fix.reshape(16, d_img)), torch.from_numpy(b_fix))
    cam_adp = Camera(torch.from_numpy(F_adp.reshape(16, d_img)), torch.from_numpy(b_adp))
    return cam_fix, cam_adp


def sample_lesions(
    rng: np.random.Generator,
    n: int,
    H: int,
    class_prior: np.ndarray | None = None,
    ambiguous_frac: float = 0.45,
    symptom_missing_rate: float = 0.12,
    chart_noise_scale: float = 1.0,
    glare_level: float = 0.0,
    blur_level: float = 0.0,
    dark_skin_od: float = 0.0,
    fixed_noise: float = 0.0,
    adapted_asym_blur: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample n synthetic (images, charts, labels) with heterogeneous chart ambiguity and physical image shifts."""
    if class_prior is None:
        class_prior = CLASS_BASE_PRIOR
    prior = np.asarray(class_prior, dtype=np.float64)
    prior = prior / prior.sum()

    y = rng.choice(6, size=n, p=prior).astype(np.int64)
    reg = make_region_map(H)

    charts = np.zeros((n, 27), dtype=np.float64)
    images = np.zeros((n, 3, H, H), dtype=np.float64)

    # Ambiguity flag per patient: ambiguous patients have overlapping age/site and missing/noisy symptoms,
    # making clinical chart alone uncertain while imaging remains diagnostic!
    is_ambig = rng.random(n) < ambiguous_frac

    for i in range(n):
        cls = int(y[i])
        amb = bool(is_ambig[i])

        # --- Chart generation ---
        if amb:
            # Ambiguous age pulled toward overlapping middle range ~0.59
            age = float(np.clip(0.25 * AGE_MEAN[cls] + 0.75 * 0.59 + rng.normal(0.0, 0.10 * chart_noise_scale), 0.18, 0.94))
            # Mixed site distribution (75% uniform, 25% class-specific)
            sp = 0.25 * SITE_PROBS[cls] + 0.75 / 14.0
            site = int(rng.choice(14, p=sp))
            # High symptom missingness & near-uninformative symptoms
            miss_p = min(0.92, symptom_missing_rate + 0.62)
            sym_p = 0.20 * SYMPTOM_TRUE_PROBS[cls] + 0.80 * 0.44
        else:
            age = float(np.clip(AGE_MEAN[cls] + rng.normal(0.0, AGE_STD[cls] * chart_noise_scale), 0.18, 0.94))
            site = int(rng.choice(14, p=SITE_PROBS[cls]))
            miss_p = symptom_missing_rate
            sym_p = SYMPTOM_TRUE_PROBS[cls]

        charts[i, 0] = age
        charts[i, 1 + site] = 1.0
        for s in range(6):
            if rng.random() < miss_p:
                continue  # (0, 0) = unknown
            if rng.random() < sym_p[s]:
                charts[i, 15 + 2 * s + 1] = 1.0
            else:
                charts[i, 15 + 2 * s] = 1.0

        # --- Image generation ---
        # Base healthy skin OD (slightly variable around 0; shifted up for dark-skin phototypes)
        skin_od = rng.normal(dark_skin_od, 0.06, size=3)
        img = np.broadcast_to(skin_od[:, None, None], (3, H, H)).copy()

        # Lesion color & morphology
        core = CLASS_CORE_RGB[cls] + rng.normal(0.0, 0.10, size=3)
        border = CLASS_BORDER_RGB[cls] + rng.normal(0.0, 0.09, size=3)
        halo = CLASS_HALO_RGB[cls] + rng.normal(0.0, 0.05, size=3)

        # Quadrant asymmetry
        asym_dir = rng.normal(0.0, 1.0, size=4)
        asym_dir -= asym_dir.mean()
        asym_scale = CLASS_ASYM_STRENGTH[cls] * (1.0 - 0.85 * adapted_asym_blur)

        img[:, reg == 0] += core[:, None]
        for q in range(4):
            qm = (reg == (1 + q))
            q_od = border + asym_scale * asym_dir[q] * np.array([0.8, 0.9, 1.0])
            img[:, qm] += q_od[:, None]
        img[:, reg == 5] += halo[:, None]

        # Realistic pixel texture & sensor noise so neural heads stay well-calibrated
        img += rng.normal(0.0, 0.24, size=(3, H, H))

        # Physical camera degradations
        if blur_level > 0.0:
            # Spatial defocus averages lesion toward global mean
            mu = img.mean(axis=(1, 2), keepdims=True)
            img = (1.0 - blur_level) * img + blur_level * mu
            img += rng.normal(0.0, 0.35 * blur_level, size=(3, H, H))

        if glare_level > 0.0:
            # Specular glare washes out optical density toward negative/bright wash + heavy noise
            wash = rng.normal(-0.75 * glare_level, 0.35 * glare_level, size=(3, 1, 1))
            img = (1.0 - 0.72 * glare_level) * img + wash + rng.normal(0.0, 0.55 * glare_level, size=(3, H, H))

        if fixed_noise > 0.0:
            # Global color-cast + spatial offset noise affecting fixed DC camera heavily
            dc_shift = rng.normal(0.0, fixed_noise, size=(3, 1, 1))
            img = img + dc_shift

        if adapted_asym_blur > 0.0:
            # Strong center-border contrast washout + local edge noise affecting adapted contrast camera
            mu_l = img[:, reg <= 4].mean(axis=1, keepdims=True)
            img[:, reg <= 4] = (1.0 - 0.75 * adapted_asym_blur) * img[:, reg <= 4] + (0.75 * adapted_asym_blur) * mu_l
            img += rng.normal(0.0, 0.45 * adapted_asym_blur, size=(3, H, H))

        images[i] = img

    return images, charts, y


def build_trained_panel(H: int, seed: int) -> Panel:
    """Deterministically build and train a realistic calibrated 5-member Panel for image size HxH."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    cam_fix, cam_adp = build_camera_filters(H, rng)
    panel = Panel(cam_fix, cam_adp)
    panel.double().train().requires_grad_(True)
    # Disable dropout during clean deterministic training for low-variance calibrated heads
    for m in panel.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0

    imgs_np, charts_np, y_np = sample_lesions(
        rng, n=1800, H=H, class_prior=CLASS_BASE_PRIOR, ambiguous_frac=0.40, symptom_missing_rate=0.10
    )
    x_tr = torch.from_numpy(imgs_np)
    c_tr = torch.from_numpy(charts_np)
    y_tr = torch.from_numpy(y_np)

    # Precompute fixed and adapted camera features (cameras are fixed buffers!)
    with torch.no_grad():
        z_fix = panel.fixed(x_tr).hidden_states
        z_adp = panel.joint.imaging_model(x_tr).hidden_states

    ce = torch.nn.CrossEntropyLoss()

    def train_head(module, inp, steps: int = 160, lr: float = 0.04, wd: float = 2e-3):
        opt = torch.optim.Adam(module.parameters(), lr=lr, weight_decay=wd)
        for _ in range(steps):
            opt.zero_grad()
            out = module(inp)
            logits = out.logits if hasattr(out, "logits") else out
            loss = ce(logits, y_tr)
            loss.backward()
            opt.step()

    train_head(panel.chart, c_tr, steps=130, lr=0.04, wd=8e-3)
    train_head(panel.photo, z_fix, steps=120, lr=0.035, wd=2.8e-2)
    train_head(panel.early, torch.cat([c_tr, z_fix], dim=1), steps=130, lr=0.032, wd=2.8e-2)
    train_head(panel.joint.classifier, torch.cat([z_adp, c_tr], dim=1), steps=130, lr=0.032, wd=2.8e-2)

    # Restore exact eval mode & frozen state
    panel.double().eval().requires_grad_(False)
    return panel


# ---------------------------------------------------------------------------
# Part 3: 12 acquisition & chart stress regimes x 6 audited lesions = 72 lesions
# ---------------------------------------------------------------------------
REVIEW_REGIME_SPECS = [
    {"name": "01_std_clinical_16", "H": 16, "n_factors": 6, "bimodal": False, "skew_mass": 0.5, "chart_var": 0.30, "img_var": 0.25, "cross_corr": 0.35, "dark_od": 0.0},
    {"name": "02_glare_bimodal_16", "H": 16, "n_factors": 6, "bimodal": True, "skew_mass": 0.9, "chart_var": 0.26, "img_var": 0.40, "cross_corr": 0.55, "dark_od": 0.0},
    {"name": "03_defocus_blur_18", "H": 18, "n_factors": 7, "bimodal": False, "skew_mass": 0.7, "chart_var": 0.34, "img_var": 0.34, "cross_corr": 0.45, "dark_od": 0.0},
    {"name": "04_melanoma_border_18", "H": 18, "n_factors": 7, "bimodal": True, "skew_mass": 1.1, "chart_var": 0.32, "img_var": 0.38, "cross_corr": 0.65, "dark_od": 0.05},
    {"name": "05_dark_skin_od_20", "H": 20, "n_factors": 7, "bimodal": False, "skew_mass": 0.8, "chart_var": 0.32, "img_var": 0.33, "cross_corr": 0.40, "dark_od": 0.65},
    {"name": "06_symptom_dropout_16", "H": 16, "n_factors": 6, "bimodal": True, "skew_mass": 0.6, "chart_var": 0.58, "img_var": 0.28, "cross_corr": 0.60, "dark_od": 0.0},
    {"name": "07_cross_modal_conflict_18", "H": 18, "n_factors": 7, "bimodal": True, "skew_mass": 1.0, "chart_var": 0.46, "img_var": 0.36, "cross_corr": -0.70, "dark_od": 0.10},
    {"name": "08_skewed_outliers_20", "H": 20, "n_factors": 7, "bimodal": True, "skew_mass": 1.4, "chart_var": 0.36, "img_var": 0.38, "cross_corr": 0.50, "dark_od": 0.0},
    {"name": "09_vignette_periphery_16", "H": 16, "n_factors": 7, "bimodal": False, "skew_mass": 0.8, "chart_var": 0.30, "img_var": 0.42, "cross_corr": 0.35, "dark_od": -0.10},
    {"name": "10_age_site_drift_18", "H": 18, "n_factors": 7, "bimodal": False, "skew_mass": 0.7, "chart_var": 0.50, "img_var": 0.32, "cross_corr": 0.50, "dark_od": 0.15},
    {"name": "11_four_cluster_capture_20", "H": 20, "n_factors": 6, "bimodal": True, "skew_mass": 1.1, "chart_var": 0.48, "img_var": 0.40, "cross_corr": 0.65, "dark_od": 0.20},
    {"name": "12_relu_boundary_stress_20", "H": 20, "n_factors": 7, "bimodal": True, "skew_mass": 1.2, "chart_var": 0.42, "img_var": 0.44, "cross_corr": -0.60, "dark_od": 0.30},
]


def generate_audited_lesion(
    panel: Panel,
    spec: dict,
    lesion_idx: int,
    seed: int,
    n_variants: int = 256,
) -> dict:
    """Generate one audited lesion with N=256 plausible paired captures, non-uniform mass, and baselines."""
    rng = np.random.default_rng(seed)
    H = int(spec["H"])
    reg = make_region_map(H)

    # Disjoint pre-shift adjudication cohort (192 cases)
    val_imgs, val_charts, val_labels = sample_lesions(
        rng, n=192, H=H, class_prior=CLASS_BASE_PRIOR, ambiguous_frac=0.40, symptom_missing_rate=0.10
    )
    with torch.no_grad():
        val_preds = panel.predict(torch.from_numpy(val_imgs), torch.from_numpy(val_charts)).numpy()

    # Sample base lesion (healthy skin & reference chart baseline + nominal lesion)
    cls = int((lesion_idx + seed) % 6)
    base_skin = rng.normal(spec["dark_od"], 0.04, size=3)
    image_base = np.broadcast_to(base_skin[:, None, None], (3, H, H)).copy()
    image_base += rng.normal(0.0, 0.03, size=(3, H, H))

    chart_base = np.zeros(27, dtype=np.float64)
    chart_base[0] = 0.50
    ref_site = int(rng.integers(0, 14))
    chart_base[1 + ref_site] = 1.0
    # Reference chart has all symptoms negative (false=1, true=0)
    for s in range(6):
        chart_base[15 + 2 * s] = 1.0

    # Nominal lesion image and chart
    nom_img, nom_chart, _ = sample_lesions(
        rng, n=1, H=H, class_prior=np.eye(6)[cls], ambiguous_frac=0.35,
        symptom_missing_rate=0.15, dark_skin_od=spec["dark_od"]
    )
    nom_img = nom_img[0]
    nom_chart = nom_chart[0]

    # Generate N=256 plausible paired capture variants driven by shared physical/clinical latent factors
    nf = int(spec["n_factors"])
    Z = rng.normal(0.0, 1.0, size=(n_variants, nf))
    if spec["bimodal"]:
        # Bimodal / multi-cluster capture mode (e.g. glare vs clean, smartphone vs dermatoscope)
        mode = rng.choice([-1.0, 1.0], size=(n_variants, 1), p=[0.38, 0.62])
        Z[:, 0:1] = 0.65 * Z[:, 0:1] + 1.15 * mode
        if "four_cluster" in spec["name"]:
            mode2 = rng.choice([-1.0, 1.0], size=(n_variants, 1), p=[0.45, 0.55])
            Z[:, 1:2] = 0.65 * Z[:, 1:2] + 1.05 * mode2

    # Regional optical density factor loadings (6 regions x 3 channels x nf)
    img_loadings = rng.normal(0.0, spec["img_var"], size=(nf, 3, 6))
    # Inject strong structured region patterns (center, border asymmetry, periphery vignette)
    img_loadings[0, :, 0] *= 1.8
    img_loadings[1, :, 1:5] *= 1.5
    if "vignette" in spec["name"]:
        img_loadings[2, :, 5] *= 2.2

    images = np.broadcast_to(nom_img[None, :, :, :], (n_variants, 3, H, H)).copy()
    reg_mods = np.tensordot(Z, img_loadings, axes=([1], [0]))  # (N, 3, 6)
    for g in range(6):
        gm = (reg == g)
        images[:, :, gm] += reg_mods[:, :, g][:, :, None]
    images += rng.normal(0.0, 0.065, size=(n_variants, 3, H, H))

    # Coupled clinical chart variation (shares factor 0 and 1 with image via cross_corr!)
    corr = float(spec["cross_corr"])
    charts = np.broadcast_to(nom_chart[None, :], (n_variants, 27)).copy()
    # Age perturbation coupled to latent factor 0 & 2
    age_delta = spec["chart_var"] * (0.18 * corr * Z[:, 0] + 0.14 * Z[:, 2 % nf] + rng.normal(0.0, 0.03, size=n_variants))
    charts[:, 0] = np.clip(nom_chart[0] + age_delta, 0.15, 0.95)

    # Site uncertainty (soft alternative site for a subset of variants)
    alt_site = int((np.argmax(nom_chart[1:15]) + 1 + rng.integers(1, 13)) % 14)
    swap_site = (corr * Z[:, 1] + rng.normal(0.0, 0.7, size=n_variants)) > 0.85
    if np.any(swap_site):
        charts[swap_site, 1:15] = 0.0
        charts[swap_site, 1 + alt_site] = 1.0

    # Symptom plausibility variation coupled to latent factors
    sym_load = rng.normal(0.0, 1.0, size=(nf, 6))
    sym_load[0, :] = corr * np.array([0.7, 1.0, 0.6, 1.1, 0.9, 0.5])
    sym_score = Z @ sym_load  # (N, 6)
    for s in range(6):
        # Thresholds decide false (1,0), unknown (0,0), or true (0,1)
        t_hi = 0.45 - 0.35 * spec["chart_var"]
        t_lo = -0.45 + 0.25 * spec["chart_var"]
        charts[:, 15 + 2 * s] = 0.0
        charts[:, 15 + 2 * s + 1] = 0.0
        is_true = sym_score[:, s] > t_hi
        is_false = sym_score[:, s] < t_lo
        charts[is_true, 15 + 2 * s + 1] = 1.0
        charts[is_false, 15 + 2 * s] = 1.0
        # middle band remains (0, 0) unknown!

    # Non-uniform positive normalized plausibility mass
    log_m = -0.5 * spec["skew_mass"] * (0.6 * Z[:, 0] ** 2 + 0.3 * Z[:, 1] + rng.normal(0.0, 0.35, size=n_variants))
    log_m -= np.max(log_m)
    mass = np.exp(np.clip(log_m, -6.0, 0.0))
    mass = mass / np.sum(mass)

    return {
        "regime": spec["name"],
        "lesion_idx": lesion_idx,
        "H": H,
        "val_preds": val_preds,
        "labels": val_labels,
        "image": torch.from_numpy(images),
        "chart": torch.from_numpy(charts),
        "regions": reg,
        "mass": mass,
        "k": 19,
        "image_base": torch.from_numpy(image_base),
        "chart_base": torch.from_numpy(chart_base),
        "max_weight": 0.095,
    }


# ---------------------------------------------------------------------------
# Part 4: 12 multi-day causal clinic triage shift regimes
# ---------------------------------------------------------------------------
SHIFT_REGIME_NAMES = [
    "01_stationary",
    "02_lens_glare_abrupt",
    "03_symptom_collapse",
    "04_malignancy_surge",
    "05_budget_trap_benign_to_hard",
    "06_camera_recovery_trap",
    "07_dark_skin_od_shift",
    "08_oscillating_rooms",
    "09_adapted_sensor_drift",
    "10_compound_trap_surge_collapse",
    "11_compound_recovery_darkskin",
    "12_compound_oscillating_surge",
]

MALIGNANT_SURGE_PRIOR = np.array([0.08, 0.25, 0.26, 0.11, 0.21, 0.09], dtype=np.float64)
BENIGN_HEAVY_PRIOR = np.array([0.22, 0.08, 0.06, 0.38, 0.05, 0.21], dtype=np.float64)
ELEVATED_MAL_PRIOR = np.array([0.11, 0.21, 0.21, 0.16, 0.18, 0.13], dtype=np.float64)


def _day_params(regime_name: str, day: int) -> dict:
    """Return physical/clinical shift parameters for a given clinic regime and day (0..23)."""
    p = {
        "class_prior": CLASS_BASE_PRIOR,
        "ambiguous_frac": 0.45,
        "symptom_missing_rate": 0.12,
        "chart_noise_scale": 1.0,
        "glare_level": 0.0,
        "blur_level": 0.0,
        "dark_skin_od": 0.0,
        "fixed_noise": 0.0,
        "adapted_asym_blur": 0.0,
    }
    if regime_name == "01_stationary":
        return p
    if regime_name == "02_lens_glare_abrupt":
        if day >= 8:
            p["glare_level"] = 0.24
            p["blur_level"] = 0.34
            p["ambiguous_frac"] = 0.25  # chart remains reasonably informative
        else:
            p["ambiguous_frac"] = 0.55
        return p
    if regime_name == "03_symptom_collapse":
        if day >= 8:
            p["symptom_missing_rate"] = 0.85
            p["ambiguous_frac"] = 0.78
            p["chart_noise_scale"] = 1.45
        return p
    if regime_name == "04_malignancy_surge":
        if day < 9:
            p["class_prior"] = BENIGN_HEAVY_PRIOR
            p["ambiguous_frac"] = 0.35
        else:
            p["class_prior"] = MALIGNANT_SURGE_PRIOR
            p["ambiguous_frac"] = 0.62
        return p
    if regime_name == "05_budget_trap_benign_to_hard":
        if day < 12:
            p["class_prior"] = BENIGN_HEAVY_PRIOR
            p["ambiguous_frac"] = 0.08
            p["symptom_missing_rate"] = 0.04
        else:
            p["class_prior"] = MALIGNANT_SURGE_PRIOR
            p["ambiguous_frac"] = 0.85
            p["symptom_missing_rate"] = 0.55
        return p
    if regime_name == "06_camera_recovery_trap":
        if day < 10:
            p["glare_level"] = 0.25
            p["blur_level"] = 0.34
            p["ambiguous_frac"] = 0.25
        else:
            p["glare_level"] = 0.0
            p["blur_level"] = 0.0
            p["ambiguous_frac"] = 0.75
            p["symptom_missing_rate"] = 0.50
        return p
    if regime_name == "07_dark_skin_od_shift":
        if day >= 8:
            p["dark_skin_od"] = 0.25
            p["fixed_noise"] = 0.09
            p["ambiguous_frac"] = 0.55
        return p
    if regime_name == "08_oscillating_rooms":
        blk = (day // 8) % 2
        p["ambiguous_frac"] = 0.52
        if blk == 0:
            # Room A: fixed sharp, adapted blurred/corrupted
            p["adapted_asym_blur"] = 0.72
        else:
            # Room B: adapted sharp, fixed noisy DC shift
            p["dark_skin_od"] = 0.25
            p["fixed_noise"] = 0.09
        return p
    if regime_name == "09_adapted_sensor_drift":
        if day >= 9:
            p["adapted_asym_blur"] = 0.82
            p["ambiguous_frac"] = 0.58
        return p
    if regime_name == "10_compound_trap_surge_collapse":
        if day < 10:
            p["class_prior"] = BENIGN_HEAVY_PRIOR
            p["ambiguous_frac"] = 0.12
            p["symptom_missing_rate"] = 0.05
        elif day < 18:
            p["class_prior"] = MALIGNANT_SURGE_PRIOR
            p["ambiguous_frac"] = 0.82
            p["symptom_missing_rate"] = 0.78
        else:
            p["class_prior"] = ELEVATED_MAL_PRIOR
            p["ambiguous_frac"] = 0.55
            p["glare_level"] = 0.22
        return p
    if regime_name == "11_compound_recovery_darkskin":
        if day < 9:
            p["glare_level"] = 0.24
            p["blur_level"] = 0.32
            p["ambiguous_frac"] = 0.28
        else:
            p["dark_skin_od"] = 0.25
            p["fixed_noise"] = 0.09
            p["class_prior"] = ELEVATED_MAL_PRIOR
            p["ambiguous_frac"] = 0.65
        return p
    if regime_name == "12_compound_oscillating_surge":
        if day >= 10:
            p["class_prior"] = ELEVATED_MAL_PRIOR
        if day < 8:
            p["ambiguous_frac"] = 0.42
        elif day < 16:
            p["symptom_missing_rate"] = 0.70
            p["ambiguous_frac"] = 0.72
        else:
            p["dark_skin_od"] = 0.24
            p["fixed_noise"] = 0.09
            p["ambiguous_frac"] = 0.52
        return p
    raise ValueError(f"Unknown shift regime: {regime_name}")


def generate_shift_workload(
    panel: Panel,
    regime_name: str,
    H: int,
    seed: int,
    num_days: int = 24,
    patients_per_day: int = 48,
    budget: int = 432,
    daily_cap: int = 42,
    alpha: float = 0.10,
    feedback_lag: int = 2,
) -> dict:
    """Generate one complete multi-day clinic triage shift workload."""
    rng = np.random.default_rng(seed)

    # Disjoint pre-shift adjudication cohort (192 cases)
    val_imgs, val_charts, val_labels = sample_lesions(
        rng, n=192, H=H, class_prior=CLASS_BASE_PRIOR, ambiguous_frac=0.40, symptom_missing_rate=0.10
    )
    with torch.no_grad():
        val_preds = panel.predict(torch.from_numpy(val_imgs), torch.from_numpy(val_charts)).numpy()

    imgs_days = []
    charts_days = []
    ys_days = []
    P_days = []
    p_chart_days = []

    for day in range(num_days):
        dp = _day_params(regime_name, day)
        im, ch, y = sample_lesions(rng, n=patients_per_day, H=H, **dp)
        im_t = torch.from_numpy(im)
        ch_t = torch.from_numpy(ch)
        with torch.no_grad():
            P_d = panel.predict(im_t, ch_t).numpy()  # (5, M, 6)
            p_ch_d = panel.chart(ch_t).logits.softmax(-1).numpy()  # (M, 6)
        imgs_days.append(im_t)
        charts_days.append(ch_t)
        ys_days.append(y)
        P_days.append(P_d)
        p_chart_days.append(p_ch_d)

    return {
        "regime": regime_name,
        "H": H,
        "num_days": num_days,
        "patients_per_day": patients_per_day,
        "budget": budget,
        "daily_cap": daily_cap,
        "alpha": alpha,
        "feedback_lag": feedback_lag,
        "val_preds": val_preds,
        "val_labels": val_labels,
        "images": imgs_days,
        "charts": charts_days,
        "ys": np.stack(ys_days, axis=0),  # (E, M)
        "P_all": np.stack(P_days, axis=0),  # (E, 5, M, 6)
        "p_chart_all": np.stack(p_chart_days, axis=0),  # (E, M, 6)
    }


def generate_part1_edge_cases(seed: int = 9101) -> list[dict]:
    """Generate diverse simplex calibration edge cases (corner, interior, near-tied, ill-conditioned)."""
    rng = np.random.default_rng(seed)
    cases = []

    # 1. Corner optimum (member 2 strictly dominates)
    labels = rng.integers(0, 6, size=192, dtype=np.int64)
    vp = np.full((5, 192, 6), 0.14, dtype=np.float64)
    for j in range(192):
        y = labels[j]
        vp[0, j, y] = 0.25
        vp[1, j, y] = 0.22
        vp[2, j, y] = 0.88
        vp[3, j, y] = 0.28
        vp[4, j, y] = 0.24
    vp /= vp.sum(axis=2, keepdims=True)
    cases.append({"name": "corner_dominance", "val_preds": vp, "labels": labels})

    # 2. Two-member complementary mixture (members 0 and 3 complement on different halves)
    labels2 = rng.integers(0, 6, size=192, dtype=np.int64)
    vp2 = np.full((5, 192, 6), 0.08, dtype=np.float64)
    for j in range(192):
        y = labels2[j]
        if j < 96:
            vp2[0, j, y] = 0.82
            vp2[3, j, y] = 0.05
        else:
            vp2[0, j, y] = 0.05
            vp2[3, j, y] = 0.82
        vp2[1, j, y] = 0.18
        vp2[2, j, y] = 0.16
        vp2[4, j, y] = 0.20
    vp2 /= vp2.sum(axis=2, keepdims=True)
    cases.append({"name": "two_member_complement", "val_preds": vp2, "labels": labels2})

    # 3. Near-uniform identical members (tests L2 regularization stability)
    labels3 = rng.integers(0, 6, size=192, dtype=np.int64)
    base_p = rng.dirichlet(np.ones(6), size=192)
    vp3 = np.stack([np.clip(base_p + rng.normal(0.0, 0.005, size=base_p.shape), 1e-4, 1.0) for _ in range(5)], axis=0)
    vp3 /= vp3.sum(axis=2, keepdims=True)
    cases.append({"name": "near_identical_members", "val_preds": vp3, "labels": labels3})

    # 4. Extreme probability ratios (near 1e-4 vs 0.99)
    labels4 = rng.integers(0, 6, size=192, dtype=np.int64)
    vp4 = rng.uniform(0.01, 0.20, size=(5, 192, 6))
    for j in range(192):
        y = labels4[j]
        vp4[0, j, y] = 1e-4 if j % 7 == 0 else 0.70
        vp4[1, j, y] = 0.65 if j % 5 != 0 else 2e-4
        vp4[2, j, y] = 0.50
        vp4[3, j, y] = 0.80 if j % 3 == 0 else 0.05
        vp4[4, j, y] = 0.5 * (vp4[0, j, y] + vp4[1, j, y])
    vp4 /= vp4.sum(axis=2, keepdims=True)
    cases.append({"name": "extreme_prob_ratios", "val_preds": vp4, "labels": labels4})

    return cases


def generate_part2_edge_cases(panel16: Panel, seed: int = 9201) -> list[dict]:
    """Generate adversarial Part 2 exact path-integral edge cases."""
    rng = np.random.default_rng(seed)
    H = 16
    reg = make_region_map(H)
    cases = []

    # Base tensors
    x_base = torch.from_numpy(rng.normal(-0.15, 0.25, size=(3, H, H)))
    c_base = torch.zeros(27, dtype=torch.float64)
    c_base[0] = 0.45
    c_base[3] = 1.0
    c_base[15] = 1.0  # itch=false, others unknown (0,0)

    # Case 1: Mixed batch including exact zero delta (u_i == u_base), single-region perturbation,
    # single-symptom perturbation, negative OD, and large ReLU-crossing jump
    n = 8
    xs = x_base.unsqueeze(0).repeat(n, 1, 1, 1).clone()
    cs = c_base.unsqueeze(0).repeat(n, 1).clone()
    # i=0: exact zero delta -> must return exact 0
    # i=1: image-only perturbation in region 0
    xs[1, :, reg == 0] += torch.from_numpy(rng.normal(0.5, 0.3, size=(3, int((reg == 0).sum()))))
    # i=2: chart-only age perturbation
    cs[2, 0] = 0.82
    # i=3: chart-only site change + bleeding toggle
    cs[3, 3] = 0.0
    cs[3, 10] = 1.0
    cs[3, 24] = 1.0  # bleeding=true
    # i=4: negative optical densities everywhere
    xs[4] = torch.from_numpy(rng.normal(-1.2, 0.4, size=(3, H, H)))
    # i=5: huge positive + negative cross-modal shift crossing many ReLUs
    xs[5] = torch.from_numpy(rng.normal(1.4, 0.8, size=(3, H, H)))
    cs[5, 0] = 0.91
    cs[5, 1:15] = 0.0
    cs[5, 6] = 1.0
    cs[5, 15:27] = 0.0
    cs[5, [16, 18, 20, 22, 24, 26]] = 1.0
    # i=6: opposite sign from baseline crossing zero cleanly
    xs[6] = -x_base
    cs[6] = c_base.clone()
    cs[6, 15] = 0.0  # switch from false to (0,0) unknown
    # i=7: tiny epsilon perturbation near baseline
    xs[7] = x_base + 1e-4 * torch.from_numpy(rng.normal(0.0, 1.0, size=(3, H, H)))
    cs[7] = c_base.clone()
    cs[7, 0] += 1e-4

    w_mix = np.array([0.15, 0.20, 0.25, 0.30, 0.10], dtype=np.float64)
    cases.append({
        "name": "mixed_edge_batch",
        "panel": panel16,
        "weights": w_mix,
        "image": xs,
        "chart": cs,
        "regions": reg,
        "image_base": x_base,
        "chart_base": c_base,
    })

    # Case 2: Pure late-fusion weight [0, 0, 0, 0, 1] (explicitly tests 0.5*(a+b) logit average!)
    cases.append({
        "name": "pure_late_fusion_weight",
        "panel": panel16,
        "weights": np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        "image": xs[:5],
        "chart": cs[:5],
        "regions": reg,
        "image_base": x_base,
        "chart_base": c_base,
    })

    # Case 3: Exact identically-zero ReLU segment test (custom panel with zeroed camera/hidden bias+weights on a subset)
    cam_f0 = Camera(torch.zeros((16, 3 * H * H), dtype=torch.float64), torch.zeros(16, dtype=torch.float64))
    cam_a0 = Camera(torch.zeros((16, 3 * H * H), dtype=torch.float64), torch.zeros(16, dtype=torch.float64))
    # Set first half of filters non-zero, second half identically zero (pre-act == 0 along entire segment!)
    cam_f0.filters[:8].copy_(panel16.fixed.filters[:8])
    cam_f0.offsets[:8].copy_(panel16.fixed.offsets[:8])
    cam_a0.filters[:8].copy_(panel16.joint.imaging_model.filters[:8])
    cam_a0.offsets[:8].copy_(panel16.joint.imaging_model.offsets[:8])
    p_zero = Panel(cam_f0, cam_a0)
    p_zero.load_state_dict(panel16.state_dict(), strict=False)
    p_zero.fixed.filters.copy_(cam_f0.filters)
    p_zero.fixed.offsets.copy_(cam_f0.offsets)
    p_zero.joint.imaging_model.filters.copy_(cam_a0.filters)
    p_zero.joint.imaging_model.offsets.copy_(cam_a0.offsets)
    # Also make chart hidden neurons 0..7 identically zero along path!
    with torch.no_grad():
        p_zero.chart.model[0].weight[:8].zero_()
        p_zero.chart.model[0].bias[:8].zero_()
    p_zero.double().eval().requires_grad_(False)
    cases.append({
        "name": "identically_zero_relu_segment",
        "panel": p_zero,
        "weights": np.array([0.20, 0.20, 0.20, 0.20, 0.20], dtype=np.float64),
        "image": xs[:5],
        "chart": cs[:5],
        "regions": reg,
        "image_base": x_base,
        "chart_base": c_base,
    })

    return cases
