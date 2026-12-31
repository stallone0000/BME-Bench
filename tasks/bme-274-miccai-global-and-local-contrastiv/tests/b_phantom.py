"""Independent biophysically authentic 12-lead ECG + short-axis cine cardiac phantom generator.

Enforces exact Einthoven/Goldberger limb-lead relations on clean potentials,
physiological Bazett repolarization timing, QRS duration/morphology-size coupling,
subject-level chest attenuation / lead sensitivity variation, and 6 distinct
adversarial clinical/acquisition regimes across 12 independent sites.
"""
import math
import numpy as np
import torch

SECTOR_ANGLES = np.arange(8, dtype=np.float64) * (math.pi / 4.0)


def _limb_from_I_II(v_I, v_II):
    """Exact Einthoven & Goldberger relations from leads I and II."""
    v_III = v_II - v_I
    v_aVR = -0.5 * (v_I + v_II)
    v_aVL = v_I - 0.5 * v_II
    v_aVF = v_II - 0.5 * v_I
    return v_I, v_II, v_III, v_aVR, v_aVL, v_aVF


def _base_independent_matrix():
    """8 independent leads (I, II, V1..V6) from 3D cardiac dipole (x=left, y=inferior, z=anterior)."""
    L_I = np.array([1.0, 0.0, 0.0])
    L_II = np.array([0.5, 0.8660254, 0.0])
    V1 = np.array([-0.55, -0.08, 0.83])
    V2 = np.array([-0.20, -0.05, 0.98])
    V3 = np.array([0.22, 0.08, 0.95])
    V4 = np.array([0.60, 0.22, 0.72])
    V5 = np.array([0.85, 0.24, 0.35])
    V6 = np.array([0.95, 0.20, -0.08])
    return np.stack([L_I, L_II, V1, V2, V3, V4, V5, V6], axis=0).astype(np.float64)


def _expand_8_to_12(x8):
    """Expand (..., 8) independent leads [I, II, V1..V6] to 12 standard leads via Einthoven/Goldberger."""
    v_I = x8[..., 0]
    v_II = x8[..., 1]
    l1, l2, l3, avr, avl, avf = _limb_from_I_II(v_I, v_II)
    return np.stack(
        [l1, l2, l3, avr, avl, avf,
         x8[..., 2], x8[..., 3], x8[..., 4], x8[..., 5], x8[..., 6], x8[..., 7]],
        axis=-1,
    )


def _rotation_3d(rx, ry, rz):
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _contraction_profile(u, t_sys, relax_w):
    """Smooth LV short-axis contraction profile phi(u) in [0, 1] for u in [0, 1).
    phi(0)=0, peaks at u=t_sys, smooth early diastolic filling + atrial kick to 0 at u=1."""
    u = np.clip(u, 0.0, 1.0)
    t_sys = np.clip(t_sys, 0.24, 0.52)
    relax_w = np.clip(relax_w, 0.16, 0.36)

    r = np.clip(u / t_sys, 0.0, 1.0)
    phi_rise = 0.5 * (1.0 - np.cos(math.pi * r))

    rem = np.clip((u - t_sys) / np.maximum(1.0 - t_sys, 1e-4), 0.0, 1.0)
    k_dec = np.clip(0.58 / relax_w, 1.5, 3.8)
    e_raw = np.exp(-k_dec * (rem ** 1.40))
    e_end = np.exp(-k_dec)
    phi_fall = (e_raw - e_end) / (1.0 - e_end)
    atrial = 0.18 * (1.0 - rem) * np.exp(-0.5 * ((rem - 0.66) / 0.19) ** 2)
    phi_fall = np.clip(phi_fall + atrial, 0.0, 1.0) * (1.0 - rem ** 6)

    return np.where(u <= t_sys, phi_rise, phi_fall)


# 6 Distinct Adversarial Clinical/Physical Regimes x 2 Independent Sites = 12 Sites
SITE_SPECS = [
    # Regime 0: Baseline Multi-Phenotype Reference (50 Hz & 60 Hz, wide physiological HR spread)
    dict(
        site=0, regime="regime_0_baseline_ref",
        powerline_hz=50.0, powerline_amp=0.16, baseline_amp=0.52, baseline_hz=(0.24, 0.38), emg_std=0.013,
        aberrant_prob=0.45, max_aberrant=2, poor_lead_prob=0.35, persist_bad_prob=0.70,
        rot_deg=10.0, gain_spread=0.22, chest_att_std=0.28,
        rr_mean=216.0, rr_std=42.0, hrv_std=8.0, q_shift={}, q_scale=1.0,
    ),
    dict(
        site=1, regime="regime_0_baseline_ref",
        powerline_hz=60.0, powerline_amp=0.18, baseline_amp=0.55, baseline_hz=(0.24, 0.40), emg_std=0.014,
        aberrant_prob=0.50, max_aberrant=2, poor_lead_prob=0.38, persist_bad_prob=0.70,
        rot_deg=12.0, gain_spread=0.24, chest_att_std=0.30,
        rr_mean=210.0, rr_std=44.0, hrv_std=9.0,
        q_shift={"size": 0.15, "fac": -0.15}, q_scale=1.02,
    ),
    # Regime 1: Severe Arrhythmia, Extreme Heart-Rate Spread & 1-2 Aberrant Beats
    dict(
        site=2, regime="regime_1_arrhythmia_aberrant",
        powerline_hz=50.0, powerline_amp=0.18, baseline_amp=0.55, baseline_hz=(0.24, 0.40), emg_std=0.014,
        aberrant_prob=0.78, max_aberrant=2, poor_lead_prob=0.35, persist_bad_prob=0.65,
        rot_deg=12.0, gain_spread=0.22, chest_att_std=0.30,
        rr_mean=202.0, rr_std=48.0, hrv_std=13.0,
        q_shift={"rr": -22.0, "time": 0.25}, q_scale=1.03,
    ),
    dict(
        site=3, regime="regime_1_arrhythmia_aberrant",
        powerline_hz=60.0, powerline_amp=0.20, baseline_amp=0.58, baseline_hz=(0.25, 0.42), emg_std=0.014,
        aberrant_prob=0.80, max_aberrant=2, poor_lead_prob=0.35, persist_bad_prob=0.65,
        rot_deg=12.0, gain_spread=0.22, chest_att_std=0.30,
        rr_mean=230.0, rr_std=48.0, hrv_std=13.0,
        q_shift={"rr": 22.0, "time": -0.25}, q_scale=1.03,
    ),
    # Regime 2: Severe Acquisition Artifacts (Powerline, Curving Baseline Wander, Persistent Poor Contacts)
    dict(
        site=4, regime="regime_2_severe_artifacts",
        powerline_hz=50.0, powerline_amp=0.48, baseline_amp=0.68, baseline_hz=(0.26, 0.42), emg_std=0.017,
        aberrant_prob=0.50, max_aberrant=2, poor_lead_prob=0.55, persist_bad_prob=0.78,
        rot_deg=10.0, gain_spread=0.24, chest_att_std=0.30,
        rr_mean=214.0, rr_std=42.0, hrv_std=9.0,
        q_shift={"fac": -0.18}, q_scale=1.0,
    ),
    dict(
        site=5, regime="regime_2_severe_artifacts",
        powerline_hz=60.0, powerline_amp=0.52, baseline_amp=0.72, baseline_hz=(0.26, 0.42), emg_std=0.018,
        aberrant_prob=0.52, max_aberrant=2, poor_lead_prob=0.58, persist_bad_prob=0.78,
        rot_deg=12.0, gain_spread=0.26, chest_att_std=0.30,
        rr_mean=220.0, rr_std=42.0, hrv_std=9.0,
        q_shift={"size": 0.18}, q_scale=1.0,
    ),
    # Regime 3: Site Orientation Rotation, Strong Lead Sensitivity & Heavy Chest Attenuation
    dict(
        site=6, regime="regime_3_orientation_sensitivity",
        powerline_hz=50.0, powerline_amp=0.20, baseline_amp=0.58, baseline_hz=(0.25, 0.42), emg_std=0.014,
        aberrant_prob=0.50, max_aberrant=2, poor_lead_prob=0.42, persist_bad_prob=0.70,
        rot_deg=20.0, gain_spread=0.48, chest_att_std=0.45,
        rr_mean=214.0, rr_std=44.0, hrv_std=9.0,
        q_shift={"ecc": 0.30}, q_scale=1.03,
    ),
    dict(
        site=7, regime="regime_3_orientation_sensitivity",
        powerline_hz=60.0, powerline_amp=0.20, baseline_amp=0.58, baseline_hz=(0.25, 0.42), emg_std=0.014,
        aberrant_prob=0.50, max_aberrant=2, poor_lead_prob=0.42, persist_bad_prob=0.70,
        rot_deg=22.0, gain_spread=0.50, chest_att_std=0.48,
        rr_mean=208.0, rr_std=44.0, hrv_std=9.0,
        q_shift={"ecc": -0.30, "size": -0.20}, q_scale=1.03,
    ),
    # Regime 4: Phenotype Distribution Shift (Dilated CM / Hypertrophy Extrapolation)
    dict(
        site=8, regime="regime_4_phenotype_shift",
        powerline_hz=50.0, powerline_amp=0.20, baseline_amp=0.58, baseline_hz=(0.25, 0.42), emg_std=0.014,
        aberrant_prob=0.50, max_aberrant=2, poor_lead_prob=0.42, persist_bad_prob=0.70,
        rot_deg=14.0, gain_spread=0.26, chest_att_std=0.32,
        rr_mean=204.0, rr_std=44.0, hrv_std=9.0,
        q_shift={"size": 0.60, "fac": -0.55, "time": 0.35, "rr": -18.0}, q_scale=1.05,
    ),
    dict(
        site=9, regime="regime_4_phenotype_shift",
        powerline_hz=60.0, powerline_amp=0.20, baseline_amp=0.58, baseline_hz=(0.25, 0.42), emg_std=0.014,
        aberrant_prob=0.50, max_aberrant=2, poor_lead_prob=0.42, persist_bad_prob=0.70,
        rot_deg=14.0, gain_spread=0.26, chest_att_std=0.32,
        rr_mean=224.0, rr_std=44.0, hrv_std=9.0,
        q_shift={"size": -0.55, "fac": 0.50, "time": -0.35, "rr": 18.0}, q_scale=1.05,
    ),
    # Regime 5: Regional Dyssynchrony & Focal Ischemic Hypokinesia Shift
    dict(
        site=10, regime="regime_5_regional_dyssynchrony",
        powerline_hz=50.0, powerline_amp=0.22, baseline_amp=0.60, baseline_hz=(0.26, 0.42), emg_std=0.015,
        aberrant_prob=0.52, max_aberrant=2, poor_lead_prob=0.44, persist_bad_prob=0.75,
        rot_deg=16.0, gain_spread=0.26, chest_att_std=0.32,
        rr_mean=216.0, rr_std=44.0, hrv_std=9.0,
        q_shift={"reg_x": 0.60, "time": 0.35, "fac": -0.32}, q_scale=1.05,
    ),
    dict(
        site=11, regime="regime_5_regional_dyssynchrony",
        powerline_hz=60.0, powerline_amp=0.22, baseline_amp=0.60, baseline_hz=(0.26, 0.42), emg_std=0.015,
        aberrant_prob=0.52, max_aberrant=2, poor_lead_prob=0.44, persist_bad_prob=0.75,
        rot_deg=16.0, gain_spread=0.26, chest_att_std=0.32,
        rr_mean=210.0, rr_std=44.0, hrv_std=9.0,
        q_shift={"reg_y": 0.60, "fac": -0.35, "size": 0.32}, q_scale=1.05,
    ),
]


def beat_windows_resample(raw_seg_list, target_len=160):
    """Exact BeatWindows linear interpolation matching gating.py:
    F.interpolate(x, size=160, mode='linear', align_corners=False)."""
    out = np.empty((len(raw_seg_list), target_len, 12), dtype=np.float32)
    for idx, seg in enumerate(raw_seg_list):
        t = torch.from_numpy(seg.astype(np.float32)).transpose(0, 1).unsqueeze(0)
        res = torch.nn.functional.interpolate(t, size=target_len, mode="linear", align_corners=False)
        out[idx] = res.squeeze(0).transpose(0, 1).numpy()
    return out


def generate_site(site_idx, n_bank=512, n_query=512, master_seed=20261231):
    """Generate one independent site batch (N bank + Q query subjects)."""
    spec = SITE_SPECS[site_idx]
    rng = np.random.default_rng(master_seed + 1009 * (site_idx + 1))
    M = n_bank + n_query

    # 7-dim shared physiological latent phenotype:
    # 0: chamber size (ED mean radius) -> QRS duration/width, R-decline & S-trough latency
    # 1..2: ED elliptical shape (cos2, sin2) -> QRS frontal/precordial dipole morphology
    # 3: global emptying (FAC) -> global T/QRS repolarization amplitude ratio
    # 4: contraction timing (systolic peak phase & relaxation) -> Bazett-corrected T-wave peak timing
    # 5..6: 2D regional wall-motion abnormality (cos1, sin1: couples focal hypokinesia + focal delay)
    #       -> spatial pattern of T/QRS repolarization across independent leads
    z = rng.normal(0.0, 1.0, size=(M, 7))
    z[:, 3] = 0.88 * z[:, 3] - 0.35 * z[:, 0]
    z[:, 4] = 0.90 * z[:, 4] + 0.25 * z[:, 0] - 0.20 * z[:, 3]

    q_slice = slice(n_bank, M)
    q_shift = spec["q_shift"]
    q_scale = spec["q_scale"]
    if q_scale != 1.0:
        z[q_slice] *= q_scale
    if "size" in q_shift:
        z[q_slice, 0] += q_shift["size"]
    if "ecc" in q_shift:
        z[q_slice, 1] += q_shift["ecc"]
        z[q_slice, 2] -= 0.5 * q_shift["ecc"]
    if "fac" in q_shift:
        z[q_slice, 3] += q_shift["fac"]
    if "time" in q_shift:
        z[q_slice, 4] += q_shift["time"]
    if "reg_x" in q_shift:
        z[q_slice, 5] += q_shift["reg_x"]
        z[q_slice, 6] -= 0.35 * q_shift["reg_x"]
    if "reg_y" in q_shift:
        z[q_slice, 6] += q_shift["reg_y"]
        z[q_slice, 5] -= 0.35 * q_shift["reg_y"]

    z = np.clip(z, -2.9, 2.9)

    # Independent physiological scatter between electrical and mechanical phenotypes
    scatter_vec = np.array([0.052, 0.048, 0.048, 0.092, 0.048, 0.046, 0.046])
    z_mech = z + rng.normal(0.0, 1.0, size=z.shape) * scatter_vec[None, :]
    z_elec = z + rng.normal(0.0, 0.012, size=z.shape)

    # 2. Construct Mechanical Endocardial Radius Field R [M, 13, 8]
    th = SECTOR_ANGLES[None, :]
    c1, s1 = np.cos(th), np.sin(th)
    c2, s2 = np.cos(2.0 * th), np.sin(2.0 * th)

    E_mean = np.clip(24.0 + 3.0 * z_mech[:, 0], 14.5, 34.5)[:, None]
    E_shape = 0.72 * z_mech[:, 1:2] * c2 + 0.72 * z_mech[:, 2:3] * s2
    E = np.clip(E_mean + E_shape + rng.normal(0.0, 0.065, size=(M, 8)), 12.0, 36.5)

    F_target = np.clip(52.0 + 10.0 * z_mech[:, 3], 22.0, 76.0)
    c_global = 1.0 - np.sqrt(1.0 - F_target / 100.0)
    m_peak = (E.mean(axis=1) * c_global)[:, None]

    # Systolic peak timing & coupled diastolic relaxation
    t_sys_base = np.clip(0.382 + 0.042 * z_mech[:, 4], 0.25, 0.52)[:, None, None]
    relax_w = np.clip(0.245 + 0.022 * z_mech[:, 4], 0.17, 0.34)[:, None, None]

    # Regional wall-motion abnormality: coupled focal hypokinesia + focal tardokinesia/delay
    reg_a = 1.05 * z_mech[:, 5:6] * c1 + 1.05 * z_mech[:, 6:7] * s1
    reg_a = reg_a - reg_a.mean(axis=1, keepdims=True)
    reg_dt = -0.019 * z_mech[:, 5:6] * c1 - 0.019 * z_mech[:, 6:7] * s1
    reg_dt = reg_dt - reg_dt.mean(axis=1, keepdims=True)

    u_grid = (np.arange(13, dtype=np.float64) / 13.0)[None, :, None]
    t_sys_s = np.clip(t_sys_base + reg_dt[:, None, :], 0.23, 0.54)
    phi = _contraction_profile(u_grid, t_sys_s, relax_w)
    phi[:, 0, :] = 0.0

    amp_s = np.maximum(m_peak + reg_a, 1.0)[:, None, :]
    D = amp_s * phi
    R = E[:, None, :] - D
    R = np.clip(R, 4.5, 39.5)
    R = np.minimum(R, E[:, None, :])
    R[:, 0, :] = E

    # 3. Site-Level Lead Mixing (on 8 independent leads, expanded via exact Einthoven/Goldberger!)
    M8_base = _base_independent_matrix()  # (8, 3)
    rot_rad = math.radians(spec["rot_deg"])
    R3 = _rotation_3d(
        rng.uniform(-rot_rad, rot_rad),
        rng.uniform(-rot_rad, rot_rad),
        rng.uniform(-rot_rad, rot_rad),
    )
    M8_vcg = M8_base @ R3  # (8, 3)

    # Regional repolarization basis on the 8 independent leads (I, II, V1..V6),
    # orthogonalized to the global repolarization vector so regional asymmetry cleanly
    # redistributes spatial T-wave amplitude without confounding global FAC or flipping normal T polarity!
    lead8_th = np.array([0.0, 1.05, -1.25, -0.78, -0.32, 0.14, 0.60, 1.06])
    w_prec8 = np.array([0.65, 0.65, 1.0, 1.05, 1.1, 1.1, 1.05, 1.0])
    upright_mask = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    W_reg_raw = np.stack([w_prec8 * np.cos(lead8_th), w_prec8 * np.sin(lead8_th)], axis=1)
    # Project out mean on upright leads so regional asymmetry is strictly zero-mean on global upright T
    for col in range(2):
        W_reg_raw[:, col] -= (
            np.dot(W_reg_raw[:, col], upright_mask) / np.dot(upright_mask, upright_mask)
        ) * upright_mask
    W_reg8, _ = np.linalg.qr(W_reg_raw)
    ang_site = rng.uniform(-0.35, 0.35)
    R2 = np.array([[math.cos(ang_site), -math.sin(ang_site)], [math.sin(ang_site), math.cos(ang_site)]])
    W_reg8 = (W_reg8 @ R2) * 1.65  # (8, 2)

    # Site-level independent lead sensitivity gains (applied to the 8 leads before Einthoven,
    # plus mild contact impedance variation across electrodes)
    site_gains8 = np.exp(rng.uniform(-spec["gain_spread"], spec["gain_spread"], size=(8,)))

    # 4. Generate 5-beat Raw 250 Hz ECG per Subject
    rr_base = rng.normal(spec["rr_mean"], spec["rr_std"], size=M) - 5.0 * z_elec[:, 3]
    if "rr" in q_shift:
        rr_base[q_slice] += q_shift["rr"]
    rr_base = np.clip(rr_base, 152.0, 288.0)

    beats_out = np.empty((M, 5, 160, 12), dtype=np.float32)
    rr_out = np.empty((M, 5), dtype=np.int64)
    fs = 250.0
    pl_hz = spec["powerline_hz"]

    for i in range(M):
        ze = z_elec[i]
        rr_i = np.round(rr_base[i] + rng.normal(0.0, spec["hrv_std"], size=5)).astype(np.int64)

        aberrant_beats = []
        if rng.random() < spec["aberrant_prob"]:
            n_ab = 1 if spec["max_aberrant"] == 1 else (2 if rng.random() < 0.55 else 1)
            aberrant_beats = list(rng.choice(5, size=n_ab, replace=False))
            for b_ab in aberrant_beats:
                if rng.random() < 0.70:
                    rr_i[b_ab] = int(np.clip(rr_i[b_ab] - rng.integers(18, 38), 145, 290))
                    if b_ab + 1 < 5 and (b_ab + 1) not in aberrant_beats:
                        rr_i[b_ab + 1] = int(np.clip(rr_i[b_ab + 1] + rng.integers(10, 22), 150, 300))

        rr_i = np.clip(rr_i, 145, 300)
        rr_out[i] = rr_i

        r_idx = np.concatenate([[0], np.cumsum(rr_i)])
        total_len = int(r_idx[-1]) + 1
        t_raw = np.arange(total_len, dtype=np.float64) / fs

        # Realistic subject-level chest-wall attenuation / lead sensitivity variation!
        # Affects overall amplitude without changing QRS width, S-trough latency, or T/QRS ratio!
        chest_att = math.exp(rng.normal(0.0, spec["chest_att_std"]))
        subj_gain8 = chest_att * site_gains8 * np.exp(rng.normal(0.0, 0.015, size=8))
        ecg8_raw = np.zeros((total_len, 8), dtype=np.float64)

        # Activation morphology (QRS) -> chamber size ze[0] & ED eccentricity ze[1..2]
        # Physiological QRS widening (R std 8 ms to 36 ms -> total QRS ~70..150 ms!)
        qrs_w = np.clip(0.0190 + 0.0056 * ze[0], 0.0080, 0.038)
        s_delay = np.clip(0.035 + 0.0100 * ze[0] + 0.0030 * ze[1], 0.015, 0.068)
        s_w = np.clip(0.0175 + 0.0048 * ze[0], 0.0075, 0.035)
        q_delay = np.clip(0.025 + 0.0058 * ze[0], 0.012, 0.048)
        qrs_amp = 1.65 + 0.18 * ze[0]
        # Normalized S-depth and precordial transition modulated by ED eccentricity ze[1..2]
        s_depth_leads = np.array([
            -0.25 - 0.10 * ze[1],
            -0.20 - 0.10 * ze[2],
            -0.76 - 0.14 * ze[1] + 0.10 * ze[2],
            -0.70 - 0.12 * ze[1] - 0.12 * ze[2],
            -0.52 + 0.12 * ze[1] - 0.12 * ze[2],
            -0.36 + 0.14 * ze[1] + 0.10 * ze[2],
            -0.22 + 0.10 * ze[2],
            -0.16 - 0.08 * ze[2],
        ]) * qrs_amp
        qrs_dir = np.array([0.82 + 0.10 * ze[1], 0.56 + 0.10 * ze[2], -0.22 + 0.10 * ze[1]])
        q_dir = np.array([-0.35 + 0.12 * ze[2], -0.25 - 0.12 * ze[1], -0.45])
        p_dir = np.array([0.65, 0.72, 0.20])

        # Compute each lead's intrinsic QRS peak-to-trough scale so T/QRS ratio directly
        # encodes global FAC ze[3] and 2D regional repolarization W_reg8 @ ze[5:7]!
        r_proj8 = qrs_amp * (M8_vcg @ qrs_dir)
        lead_qrs_span = np.maximum(0.45, np.maximum(r_proj8, 0.0) - np.minimum(s_depth_leads, 0.0))

        # Repolarization (T-wave) -> global FAC ze[3], timing ze[4], regional asymmetry ze[5..6]
        # Strictly positive linear FAC scaling cleanly decouples global emptying from regional redistribution!
        t_base8 = np.array([0.56, 0.60, 0.40, 0.48, 0.54, 0.58, 0.56, 0.54])
        t_amp_leads = lead_qrs_span * (
            t_base8 * (1.0 + 0.27 * ze[3])
            + 0.25 * (W_reg8 @ ze[5:7])
        )

        for b in range(5):
            s0, s1 = int(r_idx[b]), int(r_idx[b + 1])
            L = s1 - s0
            T_rr = L / fs
            tb = np.arange(L + 1, dtype=np.float64) / fs
            tb_end = tb - T_rr

            if b in aberrant_beats:
                if rng.random() < 0.75:
                    # Aberrant PVC: wide bizarre QRS (>150 ms) + discordant inverted T-wave!
                    pvc_w = rng.uniform(0.044, 0.068)
                    pvc_amp = rng.uniform(1.8, 3.0)
                    pvc_sign = rng.choice([-1.0, 1.0])
                    pvc_dir = np.array([0.75, 0.60, rng.uniform(-0.6, 0.6)]) * pvc_sign
                    v_b = (
                        pvc_amp * np.exp(-0.5 * (tb / pvc_w) ** 2)[:, None] * pvc_dir[None, :]
                        + pvc_amp * 0.6 * np.exp(-0.5 * (tb_end / 0.020) ** 2)[:, None] * qrs_dir[None, :]
                    )
                    seg8 = v_b @ M8_vcg.T
                    # Strongly inverted discordant T-wave across lateral/limb leads
                    t_pvc = -rng.uniform(0.85, 1.45) * np.exp(-0.5 * ((tb - 0.30 * math.sqrt(T_rr)) / 0.065) ** 2)[:, None]
                    seg8 += t_pvc * np.array([[0.8, 0.9, 0.4, 0.6, 0.8, 0.9, 0.9, 0.8]])
                else:
                    # Severe motion burst beat
                    seg8 = (
                        rng.normal(0.0, 1.1, size=(L + 1, 8))
                        + 1.8 * np.sin(2.0 * math.pi * rng.uniform(1.2, 4.0) * tb)[:, None]
                    )
            else:
                # Normal sinus beat:
                # Left R-wave & S-trough (physical time from R0)
                w_r0 = qrs_amp * np.exp(-0.5 * (tb / qrs_w) ** 2)
                w_s0 = np.exp(-0.5 * ((tb - s_delay) / s_w) ** 2)
                # Right Q-wave & R-upslope (physical time before R1)
                w_q1 = 0.25 * qrs_amp * np.exp(-0.5 * ((tb_end + q_delay) / (0.85 * qrs_w)) ** 2)
                w_r1 = qrs_amp * np.exp(-0.5 * (tb_end / qrs_w) ** 2)
                # P-wave before right R-peak (centered at -155 ms, std 26 ms)
                w_p1 = (0.18 + 0.03 * ze[0]) * qrs_amp * np.exp(-0.5 * ((tb_end + 0.155) / 0.026) ** 2)

                # Physiological Bazett recovery timing: t_T_peak ~ (0.320 + 0.056 * ze[4]) * sqrt(T_rr)
                t_T_peak = np.clip((0.320 + 0.056 * ze[4]) * math.sqrt(T_rr), 0.185, 0.62 * T_rr)
                t_T_w = np.clip(0.050 + 0.005 * ze[4], 0.036, 0.068)
                t_env = np.exp(-0.5 * ((tb - t_T_peak) / t_T_w) ** 2)

                vcg_qrs_p = (
                    (w_r0 + w_r1)[:, None] * qrs_dir[None, :]
                    + w_q1[:, None] * q_dir[None, :]
                    + w_p1[:, None] * p_dir[None, :]
                )
                seg8 = vcg_qrs_p @ M8_vcg.T
                seg8 += w_s0[:, None] * s_depth_leads[None, :]
                seg8 += t_env[:, None] * t_amp_leads[None, :]

            if b == 0:
                ecg8_raw[s0:s1 + 1] = seg8
            else:
                ecg8_raw[s0] = 0.5 * (ecg8_raw[s0] + seg8[0])
                ecg8_raw[s0 + 1:s1 + 1] = seg8[1:]

        # Apply site + subject lead sensitivity on independent leads, then exact Einthoven/Goldberger!
        ecg8_raw *= subj_gain8[None, :]
        ecg_raw = _expand_8_to_12(ecg8_raw)

        # Continuous curving respiratory baseline wander (0.30-0.68 Hz -> quadratic curvature per beat!) + DC offset
        dc = rng.uniform(-spec["baseline_amp"], spec["baseline_amp"], size=(1, 12))
        f_lo, f_hi = spec["baseline_hz"]
        f_resp = rng.uniform(f_lo, f_hi)
        ph_resp = rng.uniform(0.0, 2.0 * math.pi, size=(1, 12))
        amp_resp = rng.uniform(0.45, 1.0, size=(1, 12)) * spec["baseline_amp"]
        wander = dc + amp_resp * np.sin(2.0 * math.pi * f_resp * t_raw[:, None] + ph_resp)
        ecg_raw += wander

        # 50/60 Hz powerline interference in raw 250 Hz physical time
        pl_ph = rng.uniform(0.0, 2.0 * math.pi, size=(1, 12))
        pl_amp = spec["powerline_amp"] * rng.uniform(0.6, 1.4, size=(1, 12))
        ecg_raw += pl_amp * np.sin(2.0 * math.pi * pl_hz * t_raw[:, None] + pl_ph)

        # Broadband EMG noise
        ecg_raw += rng.normal(0.0, spec["emg_std"], size=ecg_raw.shape)

        # Poor contact quality on 1-2 leads (frequently persistent across ALL 5 beats!)
        if rng.random() < spec["poor_lead_prob"]:
            n_bad = 1 if rng.random() < 0.78 else 2
            bad_leads = rng.choice(12, size=n_bad, replace=False)
            clean_pool = [bb for bb in range(5) if bb not in aberrant_beats]
            for ld in bad_leads:
                if rng.random() < spec["persist_bad_prob"]:
                    # Persistent high-impedance contact noise or signal dropout + noise across ALL 5 beats
                    if rng.random() < 0.65:
                        ecg_raw[:, ld] += rng.normal(0.0, rng.uniform(0.32, 0.65), size=total_len)
                    else:
                        ecg_raw[:, ld] = 0.10 * ecg_raw[:, ld] + rng.normal(0.0, 0.42, size=total_len)
                else:
                    # Transient electrode pop spikes on 1-2 beats
                    b_pick = rng.choice(clean_pool if clean_pool else np.arange(5), size=1, replace=False)
                    for bb in b_pick:
                        s0, s1 = int(r_idx[bb]), int(r_idx[bb + 1]) + 1
                        n_sp = rng.integers(2, 5)
                        sp_idx = rng.integers(s0, s1, size=n_sp)
                        ecg_raw[sp_idx, ld] += rng.choice([-1.0, 1.0], size=n_sp) * rng.uniform(3.0, 7.0, size=n_sp)

        segs = [ecg_raw[int(r_idx[b]):int(r_idx[b + 1]) + 1] for b in range(5)]
        beats_out[i] = beat_windows_resample(segs, target_len=160)

    return (
        torch.from_numpy(beats_out),
        torch.from_numpy(rr_out),
        torch.from_numpy(R.astype(np.float32)),
    )


def generate_boundary_probe(master_seed=20269999):
    """Small boundary/stress probe (N=16, Q=16) with extreme RR (145 & 300),
    flatline lead, and large electrode pop artifacts."""
    beats, rr, R = generate_site(4, n_bank=16, n_query=16, master_seed=master_seed)
    rr = rr.clone()
    rr[16:20, :] = 145
    rr[20:24, :] = 300
    beats = beats.clone()
    beats[24:28, :, :, 6] = 0.0
    beats[28:32, 0, 40:45, 2] += 18.0
    beats[28:32, 1, 90:95, 10] -= 15.0
    return beats, rr, R
