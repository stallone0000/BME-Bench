"""Independent deterministic biomedical workload generator for BME-146.

Generates all synthetic Panels, boundary cases, Part 3 sequential review regimes
(12 regimes x 6 lesions = 72), Part 4 causal clinic shifts (12 regimes x 3 shifts = 36),
short shift checks, and determinism/causality test payloads.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from src.panel import Camera, Panel

MALIGNANT_CLASSES = (1, 2, 4)
BENIGN_CLASSES = (0, 3, 5)

PART3_REGIMES = [
    "R01_baseline_balanced",
    "R02_heavy_mass_skew",
    "R03_exposure_od_drift",
    "R04_chart_image_discordance",
    "R05_bimodal_malignancy",
    "R06_symptom_dropout_chart",
    "R07_peripheral_artifact",
    "R08_center_occlusion",
    "R09_rare_quadrant_tail",
    "R10_high_crossmodal_coupling",
    "R11_fixed_vs_adapted_split",
    "R12_combined_multistress",
]

PART4_REGIMES = [
    "S01_stable_multimodal",
    "S02_abrupt_fixed_cam_degrade",
    "S03_abrupt_adapted_cam_degrade",
    "S04_dual_cam_outage_recovery",
    "S05_recurring_cam_bursts",
    "S06_symptom_dropout_shift",
    "S07_skin_od_shift",
    "S08_prevalence_surge_malignant",
    "S09_benign_mimic_shift",
    "S10_high_discordance_calendar",
    "S11_dropout_plus_prevalence",
    "S12_cam_drift_plus_prevalence",
]

SHORT_SHIFT_SPECS = [
    ("short_zero_budget", 8, 0, 42, 2),
    ("short_zero_cap", 8, 100, 0, 2),
    ("short_full_imaging", 8, 384, 48, 2),
    ("short_lag1", 8, 120, 42, 1),
    ("short_lag5", 10, 120, 42, 5),
]


# ---------------------------------------------------------------------------
# Anatomical spatial regions and optical-density camera bank
# ---------------------------------------------------------------------------

def make_regions(size: int) -> np.ndarray:
    """Create 6-region dermoscopy map: 0=center, 1..4=four sectors, 5=periphery."""
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy)
    reg = np.full((size, size), 5, dtype=np.int64)
    ring = (rr > 0.38) & (rr <= 0.78)
    reg[rr <= 0.38] = 0
    reg[ring & (yy >= 0.0) & (xx >= 0.0)] = 1
    reg[ring & (yy >= 0.0) & (xx < 0.0)] = 2
    reg[ring & (yy < 0.0) & (xx < 0.0)] = 3
    reg[ring & (yy < 0.0) & (xx >= 0.0)] = 4
    return reg


def _region_templates(size: int) -> np.ndarray:
    """Return (6, H, W) normalized region indicator masks."""
    reg = make_regions(size)
    tpl = np.zeros((6, size, size), dtype=np.float64)
    for g in range(6):
        m = (reg == g).astype(np.float64)
        tpl[g] = m / max(1.0, float(m.sum()))
    return tpl


def _build_cameras(size: int, seed: int) -> tuple[Camera, Camera]:
    """Construct fixed (regional-mean raw OD) and adapted (zero-sum contrast + gradient) 16-filter cameras."""
    rng = np.random.default_rng(seed)
    tpl = _region_templates(size)  # (6, H, W)
    reg = make_regions(size)
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")

    # Region-wise zero-mean spatial gradient bases (strictly orthogonal to regional-mean fixed filters!)
    gx_orth = np.zeros((size, size), dtype=np.float64)
    gy_orth = np.zeros((size, size), dtype=np.float64)
    for g in range(6):
        m = (reg == g)
        if np.any(m):
            gx_orth[m] = xx[m] - xx[m].mean()
            gy_orth[m] = yy[m] - yy[m].mean()
    gx_orth /= max(1e-8, float(np.sum(np.abs(gx_orth))))
    gy_orth /= max(1e-8, float(np.sum(np.abs(gy_orth))))

    def pack(arr3hw: np.ndarray) -> np.ndarray:
        return arr3hw.reshape(-1)

    # Fixed camera: strictly linear combinations of the 6 regional means (invariant to region-zero-mean artifacts!)
    fixed_rows = []
    # 0..2: center RGB
    for c in range(3):
        f = np.zeros((3, size, size), dtype=np.float64)
        f[c] = tpl[0] * 1.4
        fixed_rows.append(pack(f))
    # 3..5: ring average RGB
    ring_avg = 0.25 * (tpl[1] + tpl[2] + tpl[3] + tpl[4])
    for c in range(3):
        f = np.zeros((3, size, size), dtype=np.float64)
        f[c] = ring_avg * 1.4
        fixed_rows.append(pack(f))
    # 6..8: periphery RGB
    for c in range(3):
        f = np.zeros((3, size, size), dtype=np.float64)
        f[c] = tpl[5] * 1.4
        fixed_rows.append(pack(f))
    # 9..10: sector asymmetry (1+2 vs 3+4) in R and G
    for c in range(2):
        f = np.zeros((3, size, size), dtype=np.float64)
        f[c] = (tpl[1] + tpl[2] - tpl[3] - tpl[4]) * 0.95
        fixed_rows.append(pack(f))
    # 11..12: sector asymmetry (1+4 vs 2+3) in R and B
    for c in (0, 2):
        f = np.zeros((3, size, size), dtype=np.float64)
        f[c] = (tpl[1] + tpl[4] - tpl[2] - tpl[3]) * 0.95
        fixed_rows.append(pack(f))
    # 13..15: center - periphery + positive bias raw OD in RGB
    for c in range(3):
        f = np.zeros((3, size, size), dtype=np.float64)
        f[c] = (tpl[0] + 0.5 * ring_avg) * 1.1
        fixed_rows.append(pack(f))

    F_fix = np.stack(fixed_rows, axis=0)
    b_fix = np.array(
        [0.45, 0.40, 0.35, 0.40, 0.35, 0.30, 0.50, 0.45, 0.40, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35],
        dtype=np.float64,
    )

    # Adapted camera: strictly zero-sum per channel (invariant to uniform skin OD shift!)
    # Includes intra-region spatial gradient filters sensitive to high-freq dipole/lens artifacts
    ad_rows = []
    # 0..2: center - periphery in RGB
    for c in range(3):
        f = np.zeros((3, size, size), dtype=np.float64)
        f[c] = (tpl[0] - tpl[5]) * 1.7 + 1.2 * gx_orth
        ad_rows.append(pack(f))
    # 3..5: periphery - center in RGB
    for c in range(3):
        f = np.zeros((3, size, size), dtype=np.float64)
        f[c] = (tpl[5] - tpl[0]) * 1.7 - 1.2 * gy_orth
        ad_rows.append(pack(f))
    # 6..8: ring - periphery in RGB
    for c in range(3):
        f = np.zeros((3, size, size), dtype=np.float64)
        f[c] = (ring_avg - tpl[5]) * 1.6 + 1.1 * (gx_orth - gy_orth)
        ad_rows.append(pack(f))
    # 9..10: center - ring chromatic contrasts
    f = np.zeros((3, size, size), dtype=np.float64)
    f[0] = (tpl[0] - tpl[5]) * 1.5
    f[1] = -(tpl[0] - tpl[5]) * 1.5
    f[2] = 1.6 * gx_orth
    ad_rows.append(pack(f))
    f = np.zeros((3, size, size), dtype=np.float64)
    f[1] = (tpl[0] - tpl[5]) * 1.5
    f[2] = -(tpl[0] - tpl[5]) * 1.5
    f[0] = 1.6 * gy_orth
    ad_rows.append(pack(f))
    # 11..12: sector asymmetry orthogonal pairs
    for sgn in (1.0, -1.0):
        f = np.zeros((3, size, size), dtype=np.float64)
        f[0] = sgn * (tpl[1] - tpl[3]) * 1.3 + 1.5 * gx_orth
        f[2] = sgn * (tpl[2] - tpl[4]) * 1.3 - 1.5 * gy_orth
        ad_rows.append(pack(f))
    # 13..15: intra-region gradient + border sharpness
    for c in range(3):
        f = np.zeros((3, size, size), dtype=np.float64)
        f[c] = (tpl[0] - ring_avg) * 1.35 + (2.4 if c != 1 else -2.4) * (gx_orth if c % 2 == 0 else gy_orth)
        ad_rows.append(pack(f))

    F_ad = np.stack(ad_rows, axis=0)
    # Enforce exact zero-sum per channel so uniform additive OD shift is strictly in nullspace of adapted camera!
    for r_idx in range(F_ad.shape[0]):
        row3 = F_ad[r_idx].reshape(3, -1)
        row3 -= row3.mean(axis=1, keepdims=True)
        F_ad[r_idx] = row3.reshape(-1)
    # Tiny zero-mean deterministic jitter
    jitter = rng.normal(0.0, 0.005 / size, size=F_ad.shape)
    for r_idx in range(F_ad.shape[0]):
        j3 = jitter[r_idx].reshape(3, -1)
        j3 -= j3.mean(axis=1, keepdims=True)
        F_ad[r_idx] += j3.reshape(-1)

    b_ad = np.full(16, 0.42, dtype=np.float64)
    return (
        Camera(torch.from_numpy(F_fix), torch.from_numpy(b_fix)),
        Camera(torch.from_numpy(F_ad), torch.from_numpy(b_ad)),
    )


# ---------------------------------------------------------------------------
# Class clinical & optical-density profiles (6 skin lesion diagnoses)
# 0=AK(B), 1=BCC(M), 2=MEL(M), 3=NV(B), 4=SCC(M), 5=SEK(B)
# ---------------------------------------------------------------------------

CLASS_AGE_MEAN = np.array([0.70, 0.68, 0.57, 0.34, 0.75, 0.65], dtype=np.float64)
CLASS_AGE_STD = np.array([0.11, 0.12, 0.14, 0.12, 0.10, 0.12], dtype=np.float64)

# 14 anatomical sites: arm, neck, face, hand, forearm, chest, nose, thigh, scalp, ear, back, foot, abdomen, lip
_SITE_LOGITS = np.array([
    [1.4, 0.4, 2.2, 2.8, 3.0, -0.5, 0.6, -1.0, 2.2, 0.8, -0.5, -1.2, -1.2, 0.2],  # 0 AK: forearm/hand/face/scalp
    [-0.4, 1.8, 3.2, -1.0, -0.4, 0.4, 3.4, -1.2, 0.8, 1.6, 0.2, -1.5, -0.8, 0.2], # 1 BCC: nose/face/neck/ear
    [1.8, -0.2, -0.4, -0.8, 0.4, 0.8, -1.2, 2.8, -0.4, -1.0, 3.0, 2.4, 0.6, -1.2],# 2 MEL: back/thigh/foot/arm
    [2.2, 0.2, -0.4, -0.4, 1.0, 1.6, -1.4, 2.4, -0.8, -1.2, 2.2, 0.4, 2.6, -1.4], # 3 NV: abdomen/thigh/arm/back
    [0.2, 0.6, 1.6, 2.4, 1.2, -0.8, 1.2, -1.2, 2.4, 3.0, -1.0, 0.2, -1.2, 3.2],   # 4 SCC: lip/ear/hand/scalp
    [0.2, 0.8, 0.6, -1.2, 0.0, 3.2, -1.0, 0.2, 0.4, -0.6, 3.0, -1.4, 2.8, -1.4],  # 5 SEK: chest/back/abdomen
], dtype=np.float64)
CLASS_SITE_PROBS = np.exp(_SITE_LOGITS) / np.exp(_SITE_LOGITS).sum(axis=1, keepdims=True)

# 6 symptoms: itch, growth, pain, change, bleeding, elevation (distinct clinical presentations)
CLASS_SYMP_TRUE = np.array([
    [0.92, 0.08, 0.12, 0.10, 0.06, 0.10],  # 0 AK: itchy, flat/scaly, non-bleeding
    [0.10, 0.90, 0.08, 0.86, 0.92, 0.92],  # 1 BCC: pearly elevated growing/bleeding, painless
    [0.08, 0.94, 0.08, 0.95, 0.14, 0.10],  # 2 MEL: rapidly changing & growing, flat early lesion
    [0.06, 0.05, 0.04, 0.05, 0.04, 0.12],  # 3 NV: quiet asymptomatic stable nevus
    [0.12, 0.92, 0.94, 0.84, 0.92, 0.90],  # 4 SCC: painful growing bleeding elevated/ulcerated
    [0.94, 0.10, 0.05, 0.08, 0.05, 0.95],  # 5 SEK: itchy waxy elevated, non-bleeding/non-changing
], dtype=np.float64)

# Regional RGB optical-density mean signatures: (6 classes, 3 channels, 6 regions)
# Regions: 0=center, 1..4=sectors, 5=periphery
CLASS_OD_SIG = np.array([
    # 0 AK: erythematous scaly center/ring, mild pigment
    [[0.45, 0.32, 0.30, 0.28, 0.34, 0.05],
     [0.62, 0.42, 0.40, 0.38, 0.44, 0.04],
     [0.20, 0.14, 0.16, 0.14, 0.12, 0.02]],
    # 1 BCC: pearly translucent center (low R, high G vascular), rolled ring border
    [[0.22, 0.55, 0.52, 0.48, 0.54, 0.06],
     [0.82, 0.60, 0.58, 0.54, 0.62, 0.05],
     [0.52, 0.36, 0.34, 0.38, 0.32, 0.04]],
    # 2 MEL: dark asymmetric melanin absorption in center & two sectors, strong R & B
    [[1.32, 0.98, 0.92, 0.28, 0.32, 0.04],
     [0.95, 0.68, 0.64, 0.20, 0.24, 0.04],
     [1.18, 0.86, 0.80, 0.22, 0.28, 0.03]],
    # 3 NV: symmetric moderate brown pigment in center & uniform ring
    [[0.88, 0.52, 0.50, 0.52, 0.50, 0.05],
     [0.66, 0.38, 0.36, 0.38, 0.36, 0.04],
     [0.44, 0.24, 0.24, 0.24, 0.24, 0.03]],
    # 4 SCC: keratinizing bright/negative-blue center with intense red/vascular irregular ring
    [[0.36, 0.78, 0.44, 0.82, 0.40, 0.06],
     [0.94, 0.86, 0.62, 0.88, 0.58, 0.05],
     [-0.18, 0.28, 0.12, 0.30, 0.10, 0.02]],
    # 5 SEK: sharply demarcated dark-yellowish/waxy uniform center, flat clean periphery
    [[1.02, 0.26, 0.24, 0.26, 0.24, 0.02],
     [0.86, 0.22, 0.20, 0.22, 0.20, 0.02],
     [0.96, 0.16, 0.16, 0.16, 0.16, 0.01]],
], dtype=np.float64)


def _sample_patients(
    rng: np.random.Generator,
    n: int,
    size: int,
    class_probs: np.ndarray,
    *,
    ambiguity_rate: float = 0.37,
    symptom_drop_rate: float = 0.06,
    od_shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    fixed_blur_noise: float = 0.0,
    adapted_corrupt: float = 0.0,
    dual_corrupt: float = 0.0,
    discordance_rate: float = 0.0,
    image_noise_scale: float = 0.36,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample (images, charts, labels) with heterogeneous chart ambiguity and optional shifts."""
    reg = make_regions(size)
    y = rng.choice(6, size=n, p=class_probs).astype(np.int64)

    # Chart-clear vs chart-ambiguous split (authentic dermatology heterogeneity)
    ambig = rng.random(n) < ambiguity_rate

    charts = np.zeros((n, 27), dtype=np.float64)
    # Age
    age_clean = rng.normal(CLASS_AGE_MEAN[y], CLASS_AGE_STD[y] * 0.45)
    age_amb = rng.normal(0.58, 0.14, size=n)
    charts[:, 0] = np.clip(np.where(ambig, age_amb, age_clean), 0.18, 0.94)

    # Site
    for i in range(n):
        if ambig[i]:
            p_site = 0.18 * CLASS_SITE_PROBS[y[i]] + 0.82 / 14.0
        else:
            p_site = CLASS_SITE_PROBS[y[i]]
        site = int(rng.choice(14, p=p_site))
        charts[i, 1 + site] = 1.0

    # Symptoms
    # Discordance models suspicious benign mimics (benign lesions presenting with worrisome
    # symptoms) or ambiguous-chart/photo conflicts, creating realistic |p_mal(chart)-p_mal(photo)| >= 0.35
    # calendar pressure without injecting unphysical stealth-malignant label flips on confident benign charts.
    is_benign = ~np.isin(y, MALIGNANT_CLASSES)
    discord_mask = (rng.random(n) < discordance_rate) & (is_benign | ambig)
    for s in range(6):
        p_true = CLASS_SYMP_TRUE[y, s].copy()
        # Ambiguous cases have heavily compressed symptom signal
        p_true = np.where(ambig, 0.14 * p_true + 0.86 * 0.48, p_true)
        # Discordant benign mimics present with suspicious malignant-like symptoms
        if np.any(discord_mask):
            opp_y = np.where(is_benign, 2, 0)
            p_true = np.where(discord_mask, CLASS_SYMP_TRUE[opp_y, s], p_true)
        is_true = rng.random(n) < p_true
        drop_p = np.where(ambig, np.clip(symptom_drop_rate + 0.42, 0.0, 0.92), symptom_drop_rate)
        known = rng.random(n) >= drop_p
        charts[known & (~is_true), 15 + 2 * s] = 1.0
        charts[known & is_true, 15 + 2 * s + 1] = 1.0

    # Optical-density images
    imgs = np.zeros((n, 3, size, size), dtype=np.float64)
    skin_base = rng.normal(0.0, 0.09, size=(n, 3))
    contrast_gain = rng.uniform(0.78, 1.24, size=(n, 1))
    reg_jitter = rng.normal(0.0, 0.24, size=(n, 3, 6))
    sig = CLASS_OD_SIG[y] * contrast_gain[:, :, None] + reg_jitter

    # Fill image pixels from regions
    for g in range(6):
        mask_g = (reg == g)
        imgs[:, :, mask_g] = sig[:, :, g : g + 1]

    # Add smooth spatial variation and pixel noise
    imgs += skin_base[:, :, None, None]
    imgs += rng.normal(0.0, image_noise_scale, size=imgs.shape)

    # Apply operational regime distortions
    # 1. Uniform skin optical density shift (hurts raw fixed camera; adapted camera is zero-sum invariant!)
    if any(abs(v) > 1e-12 for v in od_shift):
        imgs += np.asarray(od_shift, dtype=np.float64)[None, :, None, None]

    # 2. Fixed-camera-style uniform additive optical bias (lies in nullspace of adapted camera!)
    if fixed_blur_noise > 0.0:
        bias = rng.normal(0.0, fixed_blur_noise, size=(n, 3, 1, 1))
        imgs += bias

    # 3. Adapted-camera-style region-wise zero-mean spatial gradient corruption (lies in nullspace of fixed camera!)
    if adapted_corrupt > 0.0:
        coords = np.linspace(-1.0, 1.0, size, dtype=np.float64)
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        gx = np.zeros((size, size), dtype=np.float64)
        gy = np.zeros((size, size), dtype=np.float64)
        for g in range(6):
            m = (reg == g)
            if np.any(m):
                gx[m] = xx[m] - xx[m].mean()
                gy[m] = yy[m] - yy[m].mean()
        # Normalize so spatial gradient amplitude is large enough to saturate adapted gradient filters
        gx /= max(1e-8, float(np.std(gx)))
        gy /= max(1e-8, float(np.std(gy)))
        ax = rng.normal(0.0, adapted_corrupt, size=(n, 3, 1, 1))
        ay = rng.normal(0.0, adapted_corrupt, size=(n, 3, 1, 1))
        imgs += ax * gx[None, None, :, :] + ay * gy[None, None, :, :]

    # 4. Dual camera outage (both raw & contrast signal severely washed out + heavy noise)
    if dual_corrupt > 0.0:
        imgs = (1.0 - dual_corrupt) * imgs + rng.normal(0.0, 1.35 * dual_corrupt, size=imgs.shape)

    return imgs, charts, y


def _train_classifier_head(
    head: torch.nn.Module,
    x_in: torch.Tensor,
    y_in: torch.Tensor,
    seed: int,
    steps: int = 110,
    lr: float = 0.025,
    weight_decay: float = 0.035,
) -> None:
    """Fast deterministic CPU float64 training of a well-calibrated 2-layer MLP head."""
    torch.manual_seed(seed)
    head.train()
    for p in head.parameters():
        p.requires_grad_(True)
    for m in head.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        opt.zero_grad()
        out = head(x_in)
        logits = out.logits if hasattr(out, "logits") else out
        loss = F.cross_entropy(logits, y_in)
        loss.backward()
        opt.step()
    for m in head.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.5
    head.eval().requires_grad_(False)


def build_base_panel(size: int, seed: int) -> Panel:
    """Build and deterministically train a calibrated 5-member Panel for image width `size`."""
    torch.manual_seed(seed)
    fixed, adapted = _build_cameras(size, seed + 11)
    panel = Panel(fixed, adapted)

    rng = np.random.default_rng(seed + 101)
    base_prior = np.array([0.17, 0.16, 0.14, 0.23, 0.12, 0.18], dtype=np.float64)
    imgs_np, charts_np, y_np = _sample_patients(
        rng, 2200, size, base_prior, ambiguity_rate=0.40, symptom_drop_rate=0.06, image_noise_scale=0.36
    )
    imgs = torch.from_numpy(imgs_np)
    charts = torch.from_numpy(charts_np)
    y = torch.from_numpy(y_np)

    with torch.no_grad():
        z_fix = panel.fixed(imgs).hidden_states
        z_ad = panel.joint.imaging_model(imgs).hidden_states

    # Well-regularized heads so chart is calibrated on clear cases and uncertain on ambiguous cases
    _train_classifier_head(panel.chart, charts, y, seed + 201, steps=90, lr=0.025, weight_decay=0.05)
    _train_classifier_head(panel.photo, z_fix, y, seed + 202, steps=110, lr=0.025, weight_decay=0.03)
    _train_classifier_head(panel.early, torch.cat((charts, z_fix), dim=1), y, seed + 203, steps=110, lr=0.025, weight_decay=0.03)
    _train_classifier_head(panel.joint.classifier, torch.cat((z_ad, charts), dim=1), y, seed + 204, steps=110, lr=0.025, weight_decay=0.03)

    panel.double().eval().requires_grad_(False)
    return panel


def panel_to_state(panel: Panel) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy().copy() for k, v in panel.state_dict().items()}


# ---------------------------------------------------------------------------
# Family 2: Part 1 boundary adjudication cohorts
# ---------------------------------------------------------------------------

def build_part1_boundary_cases() -> list[dict]:
    rng = np.random.default_rng(14601)
    cases = []

    # 1. Nearly identical member predictions (flat simplex curvature dominated by L2)
    base_p = rng.dirichlet(np.ones(6), size=192)
    vp = np.stack([np.clip(base_p + rng.normal(0, 1e-4, base_p.shape), 1e-6, 1.0) for _ in range(5)], axis=0)
    vp /= vp.sum(axis=-1, keepdims=True)
    y = rng.integers(0, 6, size=192, dtype=np.int64)
    cases.append({"name": "p1_nearly_identical", "val_preds": vp, "labels": y})

    # 2. Extreme probability ratios (member 2 strong, others near 1e-9 on some cases)
    vp = np.full((5, 192, 6), 0.16, dtype=np.float64)
    y = rng.integers(0, 6, size=192, dtype=np.int64)
    for m in range(5):
        vp[m] = rng.dirichlet(np.full(6, 0.4), size=192)
    vp[2, np.arange(192), y] = 0.96
    vp[2] /= vp[2].sum(axis=-1, keepdims=True)
    vp[0, np.arange(192), y] = 1e-8
    vp[0] /= vp[0].sum(axis=-1, keepdims=True)
    vp = np.clip(vp, 1e-10, 1.0)
    vp /= vp.sum(axis=-1, keepdims=True)
    cases.append({"name": "p1_extreme_ratios", "val_preds": vp, "labels": y})

    # 3. Vertex boundary optimum (one single member overwhelmingly best)
    vp = np.full((5, 192, 6), 1.0 / 6.0, dtype=np.float64)
    y = rng.integers(0, 6, size=192, dtype=np.int64)
    for m in range(5):
        if m == 3:
            vp[m] = 0.002
            vp[m, np.arange(192), y] = 0.99
        else:
            vp[m] = 0.199
            vp[m, np.arange(192), y] = 0.005
    vp /= vp.sum(axis=-1, keepdims=True)
    cases.append({"name": "p1_vertex_boundary", "val_preds": vp, "labels": y})

    # 4. Two-member edge boundary optimum (members 1 and 4 complementary, 0,2,3 bad)
    vp = np.zeros((5, 192, 6), dtype=np.float64)
    y = rng.integers(0, 6, size=192, dtype=np.int64)
    for m in range(5):
        vp[m] = 0.19
        vp[m, np.arange(192), y] = 0.05
    vp[1, :96] = 0.02
    vp[1, np.arange(96), y[:96]] = 0.90
    vp[4, 96:] = 0.02
    vp[4, 96 + np.arange(96), y[96:]] = 0.90
    vp /= vp.sum(axis=-1, keepdims=True)
    cases.append({"name": "p1_edge_boundary", "val_preds": vp, "labels": y})

    # 5. Interior multimodal optimum (all 5 members complementary on disjoint subsets)
    vp = np.zeros((5, 192, 6), dtype=np.float64)
    y = rng.integers(0, 6, size=192, dtype=np.int64)
    for m in range(5):
        vp[m] = rng.dirichlet(np.full(6, 1.2), size=192)
        idx = np.arange(m, 192, 5)
        vp[m, idx] = 0.03
        vp[m, idx, y[idx]] = 0.85
    vp /= vp.sum(axis=-1, keepdims=True)
    cases.append({"name": "p1_interior_balanced", "val_preds": vp, "labels": y})

    # 6. Small adjudication cohort (M=24) with sharp probabilities
    vp = rng.dirichlet(np.full(6, 0.7), size=(5, 24))
    y = rng.integers(0, 6, size=24, dtype=np.int64)
    vp[0, np.arange(24), y] = np.maximum(vp[0, np.arange(24), y], 0.7)
    vp[3, np.arange(24), y] = np.maximum(vp[3, np.arange(24), y], 0.65)
    vp = np.clip(vp, 1e-8, 1.0)
    vp /= vp.sum(axis=-1, keepdims=True)
    cases.append({"name": "p1_small_cohort", "val_preds": vp, "labels": y})

    return cases


# ---------------------------------------------------------------------------
# Family 3: Part 2 boundary attribution cases (batches 1..8)
# ---------------------------------------------------------------------------

def build_part2_boundary_cases(base_panels: dict[int, Panel]) -> tuple[dict[str, dict[str, np.ndarray]], list[dict]]:
    rng = np.random.default_rng(14602)
    extra_states: dict[str, dict[str, np.ndarray]] = {}

    # Build an adversarial panel with identically zero / dead ReLU units and exact-zero biases
    p_adv = build_base_panel(16, seed=14699)
    with torch.no_grad():
        # Force several camera filters & hidden neurons to be identically zero or strongly negative
        p_adv.fixed.filters[0].zero_()
        p_adv.fixed.offsets[0] = 0.0
        p_adv.fixed.offsets[1] = -50.0  # permanently dead
        p_adv.joint.imaging_model.filters[0].zero_()
        p_adv.joint.imaging_model.offsets[0] = 0.0
        p_adv.chart.model[0].weight[0].zero_()
        p_adv.chart.model[0].bias[0] = 0.0
        p_adv.early.model[0].weight[0].zero_()
        p_adv.early.model[0].bias[0] = 0.0
        p_adv.joint.classifier[0].weight[0].zero_()
        p_adv.joint.classifier[0].bias[0] = 0.0
    extra_states["p2_adv16"] = panel_to_state(p_adv)

    cases = []
    # Single-member weights e_0..e_4 across sizes 16, 18, 20
    for m_idx, sz in zip(range(5), (16, 18, 20, 16, 18)):
        w = np.zeros(5, dtype=np.float64)
        w[m_idx] = 1.0
        imgs, charts, _ = _sample_patients(rng, 4, sz, np.full(6, 1.0 / 6.0))
        x_base = rng.normal(0.0, 0.25, size=(3, sz, sz))
        c_base = np.zeros(27, dtype=np.float64)
        c_base[0] = 0.50
        c_base[1] = 1.0
        cases.append({
            "name": f"p2_single_member_{m_idx}",
            "panel_key": f"base_{sz}",
            "weights": w,
            "image": imgs,
            "chart": charts,
            "regions": make_regions(sz),
            "image_base": x_base,
            "chart_base": c_base,
        })

    # Zero input differences (dx=0&dc=0, dx=0&dc!=0, dx!=0&dc=0, mixed) + identically zero neurons
    sz = 16
    x_base = rng.normal(0.1, 0.35, size=(3, sz, sz))
    c_base = np.zeros(27, dtype=np.float64)
    c_base[0] = 0.45
    c_base[3] = 1.0
    c_base[15] = 1.0
    imgs = np.stack([x_base, x_base, x_base + rng.normal(0, 0.8, x_base.shape), x_base - rng.normal(0, 0.9, x_base.shape)], axis=0)
    charts = np.tile(c_base[None, :], (4, 1))
    charts[1, 0] = 0.85
    charts[1, 3] = 0.0
    charts[1, 7] = 1.0
    charts[1, 15:27] = np.array([0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0], dtype=np.float64)
    charts[3, 0] = 0.22
    charts[3, 17:25] = np.array([1, 0, 0, 1, 0, 1, 1, 0], dtype=np.float64)
    cases.append({
        "name": "p2_zero_diff_and_dead_neurons",
        "panel_key": "p2_adv16",
        "weights": np.array([0.20, 0.15, 0.25, 0.25, 0.15], dtype=np.float64),
        "image": imgs,
        "chart": charts,
        "regions": make_regions(sz),
        "image_base": x_base,
        "chart_base": c_base,
    })

    # Opposing image and chart effects (strongly curved quadratic crossings where chart leads image!)
    sz = 20
    # Take benign image + malignant chart vs malignant image + benign chart (batch of 8)
    imgs_b, charts_b, _ = _sample_patients(rng, 4, sz, np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]), ambiguity_rate=0.0)
    imgs_m, charts_m, _ = _sample_patients(rng, 4, sz, np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), ambiguity_rate=0.0)
    imgs = np.concatenate((imgs_b, imgs_m), axis=0)
    charts = np.concatenate((charts_m, charts_b), axis=0)  # intentionally opposite!
    x_base = 0.5 * (imgs_b[0] + imgs_m[0]) - 0.35
    c_base = np.zeros(27, dtype=np.float64)
    c_base[0] = 0.50
    c_base[15:27:2] = 0.5
    cases.append({
        "name": "p2_opposing_curved_crossings",
        "panel_key": "base_20",
        "weights": np.array([0.15, 0.15, 0.30, 0.30, 0.10], dtype=np.float64),
        "image": imgs,
        "chart": charts,
        "regions": make_regions(sz),
        "image_base": x_base,
        "chart_base": c_base,
    })

    # Single-sample batch (N=1) with negative OD baseline
    sz = 18
    imgs, charts, _ = _sample_patients(rng, 1, sz, np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]))
    x_base = np.full((3, sz, sz), -0.4, dtype=np.float64)
    c_base = np.zeros(27, dtype=np.float64)
    c_base[0] = 0.30
    cases.append({
        "name": "p2_single_sample_neg_od",
        "panel_key": "base_18",
        "weights": np.array([0.10, 0.20, 0.25, 0.35, 0.10], dtype=np.float64),
        "image": imgs,
        "chart": charts,
        "regions": make_regions(sz),
        "image_base": x_base,
        "chart_base": c_base,
    })

    return extra_states, cases


# ---------------------------------------------------------------------------
# Family 4: Part 3 sequential review (12 stress regimes x 6 lesions = 72)
# ---------------------------------------------------------------------------

def _generate_lesion_variants(
    rng: np.random.Generator,
    regime: str,
    size: int,
    n_variants: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate N=256 paired captures of one audited lesion under a specific stress regime.

    Models physically structured multi-capture uncertainty of a single lesion driven by
    correlated optical-density and clinical-chart latent modes (no unphysical iid 6-coin-flip
    chart explosion), while preserving rich nonlinear 7-node sequential review structure.
    """
    reg = make_regions(size)

    # Pick a primary lesion class and a differential class across the malignant/benign boundary
    c1 = int(rng.choice(6))
    if c1 in MALIGNANT_CLASSES:
        c2 = int(rng.choice(BENIGN_CLASSES))
    else:
        c2 = int(rng.choice(MALIGNANT_CLASSES))
    others = [c for c in range(6) if c not in (c1, c2)]
    c3 = int(rng.choice(others))

    # 3 primary correlated physical latent modes for this lesion's 256 captures:
    # u0: malignancy/differential image axis, u1: optical exposure/artifact axis, u2: chart clinical axis
    u = np.clip(rng.normal(0.0, 1.0, size=(n_variants, 3)), -2.3, 2.3)

    if regime == "R10_high_crossmodal_coupling":
        u[:, 2] = np.clip(0.84 * u[:, 0] + 0.54 * u[:, 2], -2.3, 2.3)
    elif regime == "R04_chart_image_discordance":
        u[:, 2] = np.clip(-0.80 * u[:, 0] + 0.60 * u[:, 2], -2.3, 2.3)
    elif regime == "R05_bimodal_malignancy":
        bim = rng.choice([-1.0, 1.0], size=n_variants, p=[0.48, 0.52])
        u[:, 0] = np.clip(bim + rng.normal(0.0, 0.42, size=n_variants), -2.3, 2.3)
        u[:, 2] = np.clip(0.68 * bim + rng.normal(0.0, 0.52, size=n_variants), -2.3, 2.3)
    elif regime == "R09_rare_quadrant_tail":
        u[:, 2] = np.clip(0.75 * u[:, 0] + 0.66 * u[:, 2], -2.3, 2.3)
    else:
        # Moderate realistic image-chart correlation
        u[:, 2] = np.clip(0.42 * u[:, 0] + 0.91 * u[:, 2], -2.3, 2.3)

    # Secondary modulation modes for realistic multi-factor clinical & optical richness
    u3 = np.clip(rng.normal(0.0, 0.82, size=n_variants), -2.1, 2.1)
    u4 = np.clip(rng.normal(0.0, 0.78, size=n_variants), -2.0, 2.0)
    u5 = np.clip(rng.normal(0.0, 0.65, size=n_variants), -1.8, 1.8)

    # Smooth 3-way differential optical-density blend centered near lesion differential boundary
    w_a = 1.0 / (1.0 + np.exp(-0.85 * u[:, 0]))
    w_c = 0.20 + 0.10 / (1.0 + np.exp(-0.75 * u[:, 1]))
    w1 = (1.0 - w_c) * (1.0 - w_a)
    w2 = (1.0 - w_c) * w_a
    mean_sig = CLASS_OD_SIG.mean(axis=0)
    reg_od = (
        0.80 * (w1[:, None, None] * CLASS_OD_SIG[c1] + w2[:, None, None] * CLASS_OD_SIG[c2] + w_c[:, None, None] * CLASS_OD_SIG[c3])
        + 0.20 * mean_sig[None, :, :]
    )

    # Regime-specific spatial/optical perturbations (coherent physical modes)
    od_drift_scale = 0.34 if regime in ("R03_exposure_od_drift", "R12_combined_multistress") else 0.12
    reg_od += (od_drift_scale * u[:, 1])[:, None, None] * np.array([1.0, 0.85, 0.70])[None, :, None]

    # Radial contrast & sector asymmetry modes
    reg_od[:, :, 0] += (0.18 * u[:, 1] + 0.10 * u3)[:, None] * np.array([1.0, 0.6, 0.8])[None, :]
    reg_od[:, :, 1:5] += (0.14 * u3)[:, None, None] * np.array([1.0, -0.5, 0.7, -0.8])[None, None, :]

    if regime == "R07_peripheral_artifact":
        art = (0.34 * u[:, 1] + 0.16 * u3)[:, None] * np.array([1.0, 0.7, 0.9])[None, :]
        reg_od[:, :, 5] += art
        reg_od[:, :, 4] += 0.45 * art
    elif regime == "R08_center_occlusion":
        occ = np.maximum(0.0, u[:, 1]) * (-0.38) + np.minimum(0.0, u[:, 1]) * (-0.15)
        reg_od[:, :, 0] += occ[:, None] * np.array([1.0, 0.85, 0.9])[None, :]
    elif regime == "R11_fixed_vs_adapted_split":
        reg_od += (0.38 * u[:, 1])[:, None, None] * np.array([1.0, 0.9, 0.8])[None, :, None]
        reg_od[:, :, 0] -= (0.18 * u3)[:, None]

    # Gentle per-region acquisition jitter
    reg_od += np.clip(rng.normal(0.0, 0.048, size=reg_od.shape), -0.14, 0.14)
    reg_od[:, :, 2] += (0.14 * u5)[:, None] * np.array([0.8, -0.7, 0.6])[None, :]
    reg_od[:, :, 3] -= (0.14 * u5)[:, None] * np.array([0.6, 0.8, -0.7])[None, :]

    imgs = np.zeros((n_variants, 3, size, size), dtype=np.float64)
    for g in range(6):
        mask_g = (reg == g)
        imgs[:, :, mask_g] = reg_od[:, :, g : g + 1]
    imgs += rng.normal(0.0, 0.045, size=imgs.shape)

    # Charts (256, 27): smooth correlated clinical recording uncertainty
    charts = np.zeros((n_variants, 27), dtype=np.float64)
    mix_ch = 1.0 / (1.0 + np.exp(-0.95 * u[:, 2]))
    base_age = (1.0 - mix_ch) * CLASS_AGE_MEAN[c1] + mix_ch * CLASS_AGE_MEAN[c2]
    charts[:, 0] = np.clip(base_age + 0.06 * u[:, 1] + 0.04 * u4 + rng.normal(0.0, 0.015, n_variants), 0.20, 0.92)

    # Anatomical site recording uncertainty between 2 adjacent/plausible sites driven by u[:, 2]
    site_pool = rng.choice(14, size=2, replace=False, p=0.5 * (CLASS_SITE_PROBS[c1] + CLASS_SITE_PROBS[c2]))
    site_score = u[:, 2] + 0.35 * u[:, 1] + 0.30 * u5 + rng.normal(0.0, 0.28, n_variants)
    site_choice = np.where(site_score >= 0.0, site_pool[0], site_pool[1])
    charts[np.arange(n_variants), 1 + site_choice] = 1.0

    # Symptoms driven coherently by the latent clinical severity axis (avoiding 6 independent noise dimensions!)
    # Each symptom has a class-dependent threshold along u[:, 2] + small correlated offset
    drop_thresh = 0.05 if regime in ("R06_symptom_dropout_chart", "R12_combined_multistress") else -1.35
    symp_dir = np.sign(CLASS_SYMP_TRUE[c2] - CLASS_SYMP_TRUE[c1])
    symp_dir[symp_dir == 0.0] = 1.0
    symp_offsets = np.linspace(-0.75, 0.75, 6)
    for s in range(6):
        # Coherent recording completeness axis driven by u[:, 1] + moderate jitter
        known = (u[:, 1] + 0.35 * u3 + rng.normal(0.0, 0.36, n_variants)) >= drop_thresh
        # Coherent symptom endorsement driven by u[:, 2] + secondary clinical axes u4, u5
        score_s = (
            symp_dir[s] * (u[:, 2] + symp_offsets[s])
            + (0.45 if s % 2 == 0 else -0.45) * u4
            + (0.30 if s < 3 else -0.30) * u5
            + rng.normal(0.0, 0.34, n_variants)
        )
        is_true = score_s >= 0.0
        charts[known & (~is_true), 15 + 2 * s] = 1.0
        charts[known & is_true, 15 + 2 * s + 1] = 1.0

    # Lesion-specific clinical reference baselines
    image_base = np.zeros((3, size, size), dtype=np.float64)
    skin_ref = np.array([0.05, 0.04, 0.03], dtype=np.float64) + rng.normal(0.0, 0.05, size=3)
    image_base += skin_ref[:, None, None]
    chart_base = np.zeros(27, dtype=np.float64)
    chart_base[0] = 0.50
    chart_base[1 + site_pool[0]] = 1.0
    chart_base[15:27:2] = 1.0  # all-false symptom reference

    # Capture prior mass vector (strictly positive, sums to 1)
    if regime in ("R02_heavy_mass_skew", "R12_combined_multistress"):
        log_m = np.clip(0.55 * u[:, 1] + rng.normal(0.0, 0.65, size=n_variants), -2.0, 2.0)
        mass = np.exp(log_m - np.max(log_m))
    elif regime == "R09_rare_quadrant_tail":
        log_m = np.clip(0.45 * u[:, 0] + rng.normal(0.0, 0.35, size=n_variants), -1.8, 1.8)
        mass = np.exp(log_m - np.max(log_m))
    else:
        mass = rng.gamma(shape=4.5, scale=1.0, size=n_variants)
    mass = np.maximum(mass, 1e-6)
    mass = mass / np.sum(mass)

    return imgs, charts, mass, image_base, chart_base


def build_part3_workloads(base_panels: dict[int, Panel]) -> tuple[list[dict], list[dict]]:
    """Build 72 scored Part 3 lesions (12 regimes x 6 lesions) and 2 boundary reduce_panel cases."""
    rng = np.random.default_rng(14603)
    sizes = (16, 18, 20)
    base_prior = np.array([0.16, 0.17, 0.15, 0.22, 0.13, 0.17], dtype=np.float64)

    # Precompute 3 disjoint adjudication cohorts (one per base panel size, rotated/perturbed slightly per regime)
    lesions = []
    for r_idx, regime in enumerate(PART3_REGIMES):
        for l_idx in range(6):
            sz = sizes[(r_idx + l_idx) % 3]
            panel = base_panels[sz]

            # Disjoint 192-case adjudication cohort for this lesion's service calibration
            coh_od = (0.35, 0.25, 0.20) if regime == "R11_fixed_vs_adapted_split" else (0.0, 0.0, 0.0)
            coh_drop = 0.45 if regime == "R06_symptom_dropout_chart" else 0.10
            v_imgs, v_charts, v_y = _sample_patients(
                rng, 192, sz, base_prior, ambiguity_rate=0.48, symptom_drop_rate=coh_drop, od_shift=coh_od
            )
            with torch.no_grad():
                val_preds = panel.predict(torch.from_numpy(v_imgs), torch.from_numpy(v_charts)).numpy()
            val_preds = np.clip(val_preds, 1e-12, 1.0)
            val_preds /= val_preds.sum(axis=-1, keepdims=True)

            imgs, charts, mass, x_base, c_base = _generate_lesion_variants(rng, regime, sz, n_variants=256)
            lesions.append({
                "id": f"{regime}_L{l_idx}",
                "regime": regime,
                "panel_key": f"base_{sz}",
                "val_preds": val_preds,
                "labels": v_y,
                "image": imgs,
                "chart": charts,
                "regions": make_regions(sz),
                "mass": mass,
                "k": 19,
                "image_base": x_base,
                "chart_base": c_base,
                "max_weight": 0.095,
            })

    # Two boundary reduce_panel calls: (k=11, max_weight=0.10) and (k=1, max_weight=1.0)
    boundary_reduce = []
    for name, k_val, mw_val, src_idx in (
        ("reduce_boundary_k11_mw010", 11, 0.10, 0),
        ("reduce_boundary_k1_mw100", 1, 1.0, 12),
    ):
        item = lesions[src_idx]
        boundary_reduce.append({
            "name": name,
            "source_lesion_idx": src_idx,
            "k": k_val,
            "max_weight": mw_val,
        })

    return lesions, boundary_reduce


# ---------------------------------------------------------------------------
# Family 5 & 6: Part 4 causal clinic shifts (12 regimes x 3 shifts = 36)
# ---------------------------------------------------------------------------

def _day_params_for_regime(regime: str, day: int) -> dict:
    """Return DGP parameters for a given operational regime and clinic day (0..23)."""
    base_prior = np.array([0.17, 0.16, 0.14, 0.23, 0.12, 0.18], dtype=np.float64)
    p = {
        "class_probs": base_prior.copy(),
        "ambiguity_rate": 0.37,
        "symptom_drop_rate": 0.06,
        "od_shift": (0.0, 0.0, 0.0),
        "fixed_blur_noise": 0.0,
        "adapted_corrupt": 0.0,
        "dual_corrupt": 0.0,
        "discordance_rate": 0.02,
        "image_noise_scale": 0.36,
    }

    if regime == "S01_stable_multimodal":
        pass

    elif regime == "S02_abrupt_fixed_cam_degrade":
        if day >= 8:
            p["fixed_blur_noise"] = 1.20

    elif regime == "S03_abrupt_adapted_cam_degrade":
        if day >= 9:
            p["adapted_corrupt"] = 1.45

    elif regime == "S04_dual_cam_outage_recovery":
        if 7 <= day <= 13:
            p["dual_corrupt"] = 0.78
            p["ambiguity_rate"] = 0.26
        elif day >= 14:
            p["ambiguity_rate"] = 0.40

    elif regime == "S05_recurring_cam_bursts":
        # Two 6-day fixed-camera degradation episodes separated by a 6-day clean servicing window
        if (4 <= day <= 9) or (16 <= day <= 21):
            p["fixed_blur_noise"] = 1.18

    elif regime == "S06_symptom_dropout_shift":
        if day >= 9:
            p["symptom_drop_rate"] = 0.58
            p["ambiguity_rate"] = 0.40

    elif regime == "S07_skin_od_shift":
        if day >= 6:
            frac = min(1.0, (day - 5) / 6.0)
            p["od_shift"] = (1.05 * frac, 0.85 * frac, 0.70 * frac)

    elif regime == "S08_prevalence_surge_malignant":
        if day >= 9:
            p["class_probs"] = np.array([0.11, 0.24, 0.23, 0.12, 0.19, 0.11], dtype=np.float64)
            p["ambiguity_rate"] = 0.37

    elif regime == "S09_benign_mimic_shift":
        if day >= 9:
            p["class_probs"] = np.array([0.24, 0.18, 0.11, 0.08, 0.19, 0.20], dtype=np.float64)
            p["ambiguity_rate"] = 0.39
            p["image_noise_scale"] = 0.40

    elif regime == "S10_high_discordance_calendar":
        p["discordance_rate"] = 0.24 if day >= 4 else 0.14
        p["ambiguity_rate"] = 0.38

    elif regime == "S11_dropout_plus_prevalence":
        if day >= 9:
            p["symptom_drop_rate"] = 0.52
            p["class_probs"] = np.array([0.12, 0.22, 0.21, 0.13, 0.18, 0.14], dtype=np.float64)
            p["ambiguity_rate"] = 0.38

    elif regime == "S12_cam_drift_plus_prevalence":
        if day >= 7:
            p["od_shift"] = (0.80, 0.65, 0.50)
        if 8 <= day <= 14:
            p["fixed_blur_noise"] = 1.25
        if day >= 10:
            p["class_probs"] = np.array([0.12, 0.22, 0.20, 0.14, 0.18, 0.14], dtype=np.float64)
            p["ambiguity_rate"] = 0.37

    return p


def build_part4_workloads(base_panels: dict[int, Panel]) -> tuple[list[dict], list[dict]]:
    """Build 36 scored Part 4 shifts (12 regimes x 3 shifts) and 5 short shift checks."""
    rng = np.random.default_rng(14604)
    sizes = (16, 18, 20)
    lags = (1, 2, 4)
    base_prior = np.array([0.17, 0.16, 0.14, 0.23, 0.12, 0.18], dtype=np.float64)

    shifts = []
    for r_idx, regime in enumerate(PART4_REGIMES):
        # Each regime has 3 shifts: one at each width {16,18,20} and one with each lag {1,2,4}
        for s_idx in range(3):
            sz = sizes[s_idx]
            lag = lags[(s_idx + r_idx) % 3]
            panel = base_panels[sz]

            # Disjoint pre-shift adjudication cohort (192 cases from baseline operation)
            v_imgs, v_charts, v_y = _sample_patients(
                rng, 192, sz, base_prior, ambiguity_rate=0.50, symptom_drop_rate=0.10, image_noise_scale=0.28
            )
            with torch.no_grad():
                val_preds = panel.predict(torch.from_numpy(v_imgs), torch.from_numpy(v_charts)).numpy()
            val_preds = np.clip(val_preds, 1e-12, 1.0)
            val_preds /= val_preds.sum(axis=-1, keepdims=True)

            day_imgs = []
            day_charts = []
            day_labels = []
            for d in range(24):
                dp = _day_params_for_regime(regime, d)
                im, ch, yy = _sample_patients(rng, 48, sz, **dp)
                day_imgs.append(im)
                day_charts.append(ch)
                day_labels.append(yy)

            shifts.append({
                "id": f"{regime}_H{sz}_lag{lag}",
                "regime": regime,
                "panel_key": f"base_{sz}",
                "size": sz,
                "num_days": 24,
                "budget": 432,
                "daily_cap": 42,
                "alpha": 0.10,
                "feedback_lag": lag,
                "val_preds": val_preds,
                "val_labels": v_y,
                "images": np.stack(day_imgs, axis=0),   # (24, 48, 3, H, W)
                "charts": np.stack(day_charts, axis=0),  # (24, 48, 27)
                "labels": np.stack(day_labels, axis=0),  # (24, 48)
            })

    # 5 short shift checks
    short_shifts = []
    for idx, (name, num_days, budget, daily_cap, lag) in enumerate(SHORT_SHIFT_SPECS):
        sz = sizes[idx % 3]
        panel = base_panels[sz]
        v_imgs, v_charts, v_y = _sample_patients(rng, 192, sz, base_prior)
        with torch.no_grad():
            val_preds = panel.predict(torch.from_numpy(v_imgs), torch.from_numpy(v_charts)).numpy()
        val_preds = np.clip(val_preds, 1e-12, 1.0)
        val_preds /= val_preds.sum(axis=-1, keepdims=True)
        day_imgs, day_charts, day_labels = [], [], []
        for _ in range(num_days):
            im, ch, yy = _sample_patients(rng, 48, sz, base_prior)
            day_imgs.append(im)
            day_charts.append(ch)
            day_labels.append(yy)
        short_shifts.append({
            "id": name,
            "panel_key": f"base_{sz}",
            "size": sz,
            "num_days": num_days,
            "budget": budget,
            "daily_cap": daily_cap,
            "alpha": 0.10,
            "feedback_lag": lag,
            "val_preds": val_preds,
            "val_labels": v_y,
            "images": np.stack(day_imgs, axis=0),
            "charts": np.stack(day_charts, axis=0),
            "labels": np.stack(day_labels, axis=0),
        })

    return shifts, short_shifts


def build_all_workloads() -> dict:
    """Build all panels and hidden test workloads deterministically."""
    base_panels = {
        16: build_base_panel(16, seed=14616),
        18: build_base_panel(18, seed=14618),
        20: build_base_panel(20, seed=14620),
    }
    panel_states = {f"base_{sz}": panel_to_state(p) for sz, p in base_panels.items()}

    p1_cases = build_part1_boundary_cases()
    p2_extra_states, p2_cases = build_part2_boundary_cases(base_panels)
    panel_states.update(p2_extra_states)

    p3_lesions, p3_boundary = build_part3_workloads(base_panels)
    p4_shifts, p4_short = build_part4_workloads(base_panels)

    return {
        "panel_states": panel_states,
        "p1_cases": p1_cases,
        "p2_cases": p2_cases,
        "p3_lesions": p3_lesions,
        "p3_boundary": p3_boundary,
        "p4_shifts": p4_shifts,
        "p4_short": p4_short,
    }
