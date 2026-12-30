"""Independent deterministic generator for 12 retinal acquisition regimes and edge cases."""
import math
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr


REGIMES = [
    {
        "id": "R01_baseline_clean",
        "family": "baseline_multicenter",
        "sigma": (1.20, 1.55),
        "cond_range": (1.6, 2.4),
        "noise_std": 0.046,
        "tex_std": 0.023,
        "field_amp": 0.09,
        "att_depth": 0.15,
        "crescent_amp": 0.0,
        "vessel_amp": 0.45,
        "vessel_count": 5,
        "notch_prob": 0.25,
        "notch_amp": 1.0,
        "thin_rim": False,
        "reg_rms": 1.00,
        "off_rms": 0.80,
        "coef_err_local": 0.22,
        "coef_err_remote": 0.22,
        "unstruct_rms": 0.042,
        "styles": (0, 1, 2, 1, 2),
    },
    {
        "id": "R02_peripapillary_crescent",
        "family": "peripapillary_artifact",
        "sigma": (1.25, 1.60),
        "cond_range": (1.8, 2.6),
        "noise_std": 0.048,
        "tex_std": 0.024,
        "field_amp": 0.10,
        "att_depth": 0.18,
        "crescent_amp": 0.28,
        "vessel_amp": 0.50,
        "vessel_count": 6,
        "notch_prob": 0.30,
        "notch_amp": 1.1,
        "thin_rim": False,
        "reg_rms": 1.02,
        "off_rms": 0.82,
        "coef_err_local": 0.24,
        "coef_err_remote": 0.20,
        "unstruct_rms": 0.044,
        "styles": (1, 2, 0, 1, 2),
    },
    {
        "id": "R03_sector_attenuation",
        "family": "illumination_attenuation",
        "sigma": (1.30, 1.70),
        "cond_range": (1.8, 2.6),
        "noise_std": 0.050,
        "tex_std": 0.024,
        "field_amp": 0.11,
        "att_depth": 0.56,
        "crescent_amp": 0.14,
        "vessel_amp": 0.50,
        "vessel_count": 6,
        "notch_prob": 0.30,
        "notch_amp": 1.1,
        "thin_rim": False,
        "reg_rms": 1.04,
        "off_rms": 0.82,
        "coef_err_local": 0.24,
        "coef_err_remote": 0.22,
        "unstruct_rms": 0.045,
        "styles": (0, 1, 2, 0, 1),
    },
    {
        "id": "R04_vessel_spectral_mix",
        "family": "spectral_vascular_crosstalk",
        "sigma": (1.25, 1.65),
        "cond_range": (5.0, 7.2),
        "noise_std": 0.030,
        "tex_std": 0.024,
        "field_amp": 0.10,
        "att_depth": 0.20,
        "crescent_amp": 0.14,
        "vessel_amp": 0.95,
        "vessel_count": 9,
        "notch_prob": 0.30,
        "notch_amp": 1.2,
        "thin_rim": False,
        "reg_rms": 1.02,
        "off_rms": 0.80,
        "coef_err_local": 0.22,
        "coef_err_remote": 0.24,
        "unstruct_rms": 0.044,
        "styles": (1, 1, 2, 0, 2),
    },
    {
        "id": "R05_high_defocus_blur",
        "family": "optical_defocus",
        "sigma": (1.95, 2.45),
        "cond_range": (1.8, 2.6),
        "noise_std": 0.048,
        "tex_std": 0.024,
        "field_amp": 0.10,
        "att_depth": 0.20,
        "crescent_amp": 0.16,
        "vessel_amp": 0.55,
        "vessel_count": 6,
        "notch_prob": 0.25,
        "notch_amp": 1.1,
        "thin_rim": False,
        "reg_rms": 1.04,
        "off_rms": 0.82,
        "coef_err_local": 0.24,
        "coef_err_remote": 0.24,
        "unstruct_rms": 0.045,
        "styles": (2, 1, 0, 2, 1),
    },
    {
        "id": "R06_background_drift_texture",
        "family": "nonstationary_background",
        "sigma": (1.35, 1.75),
        "cond_range": (2.0, 3.0),
        "noise_std": 0.046,
        "tex_std": 0.032,
        "field_amp": 0.20,
        "att_depth": 0.24,
        "crescent_amp": 0.16,
        "vessel_amp": 0.55,
        "vessel_count": 6,
        "notch_prob": 0.30,
        "notch_amp": 1.1,
        "thin_rim": False,
        "reg_rms": 1.04,
        "off_rms": 0.82,
        "coef_err_local": 0.22,
        "coef_err_remote": 0.24,
        "unstruct_rms": 0.045,
        "styles": (0, 2, 1, 2, 0),
    },
    {
        "id": "R07_registration_distortion",
        "family": "coupled_registration_shift",
        "sigma": (1.35, 2.05),
        "cond_range": (2.0, 3.0),
        "noise_std": 0.050,
        "tex_std": 0.025,
        "field_amp": 0.12,
        "att_depth": 0.24,
        "crescent_amp": 0.18,
        "vessel_amp": 0.55,
        "vessel_count": 7,
        "notch_prob": 0.35,
        "notch_amp": 1.2,
        "thin_rim": False,
        "reg_rms": 1.24,
        "off_rms": 0.72,
        "coef_err_local": 0.26,
        "coef_err_remote": 0.26,
        "unstruct_rms": 0.046,
        "styles": (1, 0, 2, 1, 0),
    },
    {
        "id": "R08_glaucomatous_cup_notch",
        "family": "focal_pathology_thin_rim",
        "sigma": (1.25, 1.65),
        "cond_range": (1.8, 2.6),
        "noise_std": 0.048,
        "tex_std": 0.024,
        "field_amp": 0.11,
        "att_depth": 0.20,
        "crescent_amp": 0.18,
        "vessel_amp": 0.55,
        "vessel_count": 7,
        "notch_prob": 0.90,
        "notch_amp": 2.3,
        "thin_rim": True,
        "reg_rms": 1.02,
        "off_rms": 0.80,
        "coef_err_local": 0.24,
        "coef_err_remote": 0.22,
        "unstruct_rms": 0.044,
        "styles": (1, 2, 1, 0, 2),
    },
    {
        "id": "R09_sparse_points_bad_remote",
        "family": "federated_drift_sparse_labels",
        "sigma": (1.35, 1.75),
        "cond_range": (2.0, 3.0),
        "noise_std": 0.050,
        "tex_std": 0.025,
        "field_amp": 0.12,
        "att_depth": 0.24,
        "crescent_amp": 0.20,
        "vessel_amp": 0.55,
        "vessel_count": 7,
        "notch_prob": 0.35,
        "notch_amp": 1.3,
        "thin_rim": False,
        "reg_rms": 1.06,
        "off_rms": 0.82,
        "coef_err_local": 0.18,
        "coef_err_remote": 0.55,
        "unstruct_rms": 0.045,
        "styles": (0, 0, 0, 0, 0),
    },
    {
        "id": "R10_strokes_bad_local",
        "family": "federated_drift_local_bias",
        "sigma": (1.35, 1.80),
        "cond_range": (2.0, 3.0),
        "noise_std": 0.050,
        "tex_std": 0.025,
        "field_amp": 0.12,
        "att_depth": 0.24,
        "crescent_amp": 0.20,
        "vessel_amp": 0.60,
        "vessel_count": 7,
        "notch_prob": 0.40,
        "notch_amp": 1.3,
        "thin_rim": False,
        "reg_rms": 1.06,
        "off_rms": 0.82,
        "coef_err_local": 0.55,
        "coef_err_remote": 0.18,
        "unstruct_rms": 0.045,
        "styles": (1, 1, 1, 1, 1),
    },
    {
        "id": "R11_crescent_plus_attenuation",
        "family": "compound_artifact_stress",
        "sigma": (1.40, 1.85),
        "cond_range": (2.2, 3.4),
        "noise_std": 0.044,
        "tex_std": 0.025,
        "field_amp": 0.13,
        "att_depth": 0.50,
        "crescent_amp": 0.28,
        "vessel_amp": 0.65,
        "vessel_count": 8,
        "notch_prob": 0.45,
        "notch_amp": 1.4,
        "thin_rim": False,
        "reg_rms": 1.08,
        "off_rms": 0.80,
        "coef_err_local": 0.28,
        "coef_err_remote": 0.28,
        "unstruct_rms": 0.045,
        "styles": (0, 1, 2, 1, 0),
    },
    {
        "id": "R12_full_multicenter_stress",
        "family": "compound_multicenter_stress",
        "sigma": (1.50, 1.95),
        "cond_range": (3.4, 5.0),
        "noise_std": 0.034,
        "tex_std": 0.026,
        "field_amp": 0.14,
        "att_depth": 0.40,
        "crescent_amp": 0.26,
        "vessel_amp": 0.85,
        "vessel_count": 8,
        "notch_prob": 0.65,
        "notch_amp": 1.8,
        "thin_rim": True,
        "reg_rms": 1.14,
        "off_rms": 0.76,
        "coef_err_local": 0.32,
        "coef_err_remote": 0.32,
        "unstruct_rms": 0.046,
        "styles": (0, 1, 2, 0, 1),
    },
]


def _wrap_angle(dtheta):
    return (dtheta + np.pi) % (2.0 * np.pi) - np.pi


def _make_mixing(rng, cond_range):
    base = np.array(
        [
            [0.82, 0.28, 0.42],
            [0.34, 0.78, 0.48],
            [0.20, 0.36, 0.80],
        ],
        dtype=np.float64,
    )
    pert = base + rng.normal(0.0, 0.10, size=(3, 3))
    u, _, vt = np.linalg.svd(pert)
    if np.linalg.det(u) < 0:
        u[:, -1] *= -1.0
    if np.linalg.det(vt) < 0:
        vt[-1, :] *= -1.0
    cond = rng.uniform(cond_range[0], cond_range[1])
    s_mid = rng.uniform(1.0 / math.sqrt(cond), 1.0)
    s = np.array([1.0, s_mid, 1.0 / cond], dtype=np.float64)
    s = s / (np.prod(s) ** (1.0 / 3.0))
    return (u * s[None, :]) @ vt


def _sample_contours(rng, n_eyes, a_sec, cfg):
    theta = 2.0 * np.pi * np.arange(a_sec, dtype=np.float64) / a_sec
    t_out = np.empty((n_eyes, a_sec, 2), dtype=np.float64)
    for n in range(n_eyes):
        r0_disc = rng.uniform(31.0, 38.0)
        disc = np.full(a_sec, r0_disc, dtype=np.float64)
        for m, amp in [(1, 2.1), (2, 1.4), (3, 0.42), (4, 0.20)]:
            disc += rng.normal(0.0, amp * 0.65) * np.cos(m * theta) + rng.normal(0.0, amp * 0.65) * np.sin(m * theta)
        disc = np.clip(disc, 23.0, 46.5)

        if cfg["thin_rim"]:
            rim_mean = rng.uniform(5.2, 9.5)
        else:
            rim_mean = rng.uniform(9.5, 15.5)
        cup = disc - rim_mean
        for m, amp in [(1, 1.3), (2, 0.9), (3, 0.32), (4, 0.16)]:
            cup += rng.normal(0.0, amp * 0.55) * np.cos(m * theta) + rng.normal(0.0, amp * 0.55) * np.sin(m * theta)

        if rng.random() < cfg["notch_prob"]:
            n_notches = 2 if (cfg["thin_rim"] and rng.random() < 0.4) else 1
            for _ in range(n_notches):
                th_n = rng.uniform(0.0, 2.0 * np.pi)
                w_n = rng.uniform(0.18, 0.28)
                a_n = rng.uniform(0.65, 1.0) * cfg["notch_amp"]
                cup += a_n * np.exp(-0.5 * (_wrap_angle(theta - th_n) / w_n) ** 2)

        cup = np.maximum(cup, 9.5)
        excess = cup - (disc - 2.35)
        if np.any(excess > 0.0):
            cup = np.minimum(cup, disc - 2.35)
            cup = gaussian_filter1d(cup, sigma=0.7, mode="wrap")
            cup = np.minimum(cup, disc - 2.35)
        t_out[n, :, 0] = disc
        t_out[n, :, 1] = cup
    return t_out


def _sample_correlated_texture(rng, a_sec, r_len, std):
    if std <= 0.0:
        return np.zeros((a_sec, r_len), dtype=np.float64)
    raw = rng.standard_normal((a_sec, r_len))
    sm = gaussian_filter1d(raw, sigma=1.5, axis=0, mode="wrap")
    sm = gaussian_filter1d(sm, sigma=1.5, axis=1, mode="nearest")
    s = sm.std()
    if s > 1e-12:
        sm *= std / s
    return sm


def _sample_smooth_field(rng, theta, r_norm, amp):
    basis_a = np.stack(
        [
            np.ones_like(theta),
            np.cos(theta),
            np.sin(theta),
            np.cos(2.0 * theta),
            np.sin(2.0 * theta),
        ],
        axis=0,
    )
    basis_r = np.stack(
        [
            np.ones_like(r_norm),
            r_norm,
            r_norm**2 - 1.0 / 12.0,
        ],
        axis=0,
    )
    coefs = rng.normal(0.0, 1.0, size=(5, 3))
    coefs *= np.array([1.0, 0.7, 0.7, 0.4, 0.4])[:, None]
    coefs *= np.array([1.0, 1.1, 0.7])[None, :]
    field = basis_a.T @ coefs @ basis_r
    s = field.std()
    if s > 1e-12:
        field *= amp / s
    field += rng.normal(0.0, 0.25 * amp)
    return field


def _sample_vessels(rng, theta, r, r_len, count, amp):
    vessels = np.zeros((len(theta), r_len), dtype=np.float64)
    u = r / float(r_len)
    for _ in range(count):
        th0 = rng.uniform(0.0, 2.0 * np.pi)
        c1 = rng.uniform(-0.45, 0.45)
        c2 = rng.uniform(-0.22, 0.22)
        th_curve = th0 + c1 * u + c2 * np.sin(np.pi * u)
        w_rad = rng.uniform(0.035, 0.085) * (24.0 / np.maximum(r, 8.0))
        a_v = rng.uniform(0.55, 1.0) * amp
        dth = _wrap_angle(theta[:, None] - th_curve[None, :])
        vessels -= a_v * np.exp(-0.5 * (dth / w_rad[None, :]) ** 2)
    return vessels


def _sample_images(rng, t_true, mixing, sigma, cfg, r_len=64):
    n_eyes, a_sec, _ = t_true.shape
    theta = 2.0 * np.pi * np.arange(a_sec, dtype=np.float64) / a_sec
    r = np.arange(r_len, dtype=np.float64) + 0.5
    r_norm = r / float(r_len) - 0.5
    latent = np.empty((n_eyes, a_sec, r_len, 3), dtype=np.float64)

    for n in range(n_eyes):
        t0 = t_true[n, :, 0]
        t1 = t_true[n, :, 1]
        s0 = ndtr((t0[:, None] - r[None, :]) / sigma[0])
        s1 = ndtr((t1[:, None] - r[None, :]) / sigma[1])

        if cfg["crescent_amp"] > 0.0:
            th_c = rng.uniform(0.0, 2.0 * np.pi)
            p_c = rng.uniform(2.0, 3.8)
            d_c = rng.uniform(3.75, 4.25)
            w_c = rng.uniform(1.85, 2.15)
            amp_c = rng.uniform(0.75, 1.15) * cfg["crescent_amp"]
            arc = amp_c * (0.5 * (1.0 + np.cos(theta - th_c))) ** p_c
            s0 = s0 + arc[:, None] * np.exp(-0.5 * ((r[None, :] - (t0[:, None] + d_c)) / w_c) ** 2)

        s2 = _sample_vessels(rng, theta, r, r_len, cfg["vessel_count"], cfg["vessel_amp"])

        g0 = rng.uniform(0.92, 1.12)
        g_rad = 1.0 + rng.uniform(-0.16, 0.16) * r_norm + rng.uniform(-0.08, 0.08) * (r_norm**2 - 1.0 / 12.0)
        th_g = rng.uniform(0.0, 2.0 * np.pi)
        g_ang = 1.0 + rng.uniform(-0.12, 0.12) * np.cos(theta - th_g)
        th_att = rng.uniform(0.0, 2.0 * np.pi)
        w_att = rng.uniform(0.32, 0.58)
        att = rng.uniform(0.75, 1.05) * cfg["att_depth"]
        g_ang = g_ang * (1.0 - att * np.exp(-0.5 * (_wrap_angle(theta - th_att) / w_att) ** 2))
        gain = np.clip(g0 * g_ang[:, None] * g_rad[None, :], 0.34, 1.75)

        for c, sig in enumerate((s0, s1, s2)):
            field = _sample_smooth_field(rng, theta, r_norm, cfg["field_amp"])
            tex = _sample_correlated_texture(rng, a_sec, r_len, cfg["tex_std"])
            latent[n, :, :, c] = gain * sig + field + tex

    det = np.einsum("ij,narj->nari", mixing, latent)
    det += rng.normal(0.0, cfg["noise_std"], size=det.shape)
    return det


def _sample_labels(rng, t_true, style, r_len=64):
    n_eyes, a_sec, _ = t_true.shape
    r = np.arange(r_len, dtype=np.float64) + 0.5
    labels = np.full((n_eyes, a_sec, 2, r_len), -1, dtype=np.int8)
    margin = 0.24

    if style == 0:
        n_pts = int(rng.integers(14, 29))
        for _ in range(n_pts):
            n = int(rng.integers(0, n_eyes))
            a = int(rng.integers(0, a_sec))
            j = int(rng.integers(0, 2))
            tval = t_true[n, a, j]
            if rng.random() < 0.5:
                valid = np.where(r <= tval - margin)[0]
                if len(valid) > 0:
                    q = int(valid[-rng.integers(1, min(6, len(valid)) + 1)]) if rng.random() < 0.6 else int(rng.choice(valid))
                    labels[n, a, j, q] = 1
            else:
                valid = np.where(r >= tval + margin)[0]
                if len(valid) > 0:
                    q = int(valid[rng.integers(0, min(6, len(valid)))]) if rng.random() < 0.6 else int(rng.choice(valid))
                    labels[n, a, j, q] = 0
    elif style == 1:
        for n in range(n_eyes):
            if rng.random() < 0.35:
                continue
            for j in range(2):
                n_strokes = int(rng.integers(1, 4))
                for _ in range(n_strokes):
                    a0 = int(rng.integers(0, a_sec))
                    if rng.random() < 0.5:
                        tval = t_true[n, a0, j]
                        is_in = rng.random() < 0.5
                        valid = np.where(r <= tval - margin)[0] if is_in else np.where(r >= tval + margin)[0]
                        if len(valid) >= 4:
                            slen = int(rng.integers(4, min(10, len(valid)) + 1))
                            start = int(rng.integers(0, len(valid) - slen + 1))
                            labels[n, a0, j, valid[start : start + slen]] = 1 if is_in else 0
                    else:
                        alen = int(rng.integers(5, 13))
                        is_in = rng.random() < 0.5
                        gap = rng.uniform(0.5, 3.0)
                        for da in range(alen):
                            aa = (a0 + da) % a_sec
                            tval = t_true[n, aa, j]
                            target_r = tval - gap if is_in else tval + gap
                            q = int(np.clip(round(target_r - 0.5), 0, r_len - 1))
                            if is_in and r[q] <= tval - margin:
                                labels[n, aa, j, q] = 1
                            elif (not is_in) and r[q] >= tval + margin:
                                labels[n, aa, j, q] = 0
    else:
        chosen_eyes = rng.choice(n_eyes, size=int(rng.integers(2, 5)), replace=False)
        for n in chosen_eyes:
            for j in range(2):
                a_start = int(rng.integers(0, a_sec))
                a_span = int(rng.integers(24, 56))
                gap_in = rng.uniform(0.6, 2.2)
                gap_out = rng.uniform(0.6, 2.2)
                for da in range(a_span):
                    aa = (a_start + da) % a_sec
                    tval = t_true[n, aa, j]
                    in_mask = (r >= 2.0) & (r <= tval - max(gap_in, margin))
                    out_mask = (r <= r_len - 2.0) & (r >= tval + max(gap_out, margin))
                    labels[n, aa, j, in_mask] = 1
                    labels[n, aa, j, out_mask] = 0

    if not np.any(labels != -1):
        tval = t_true[0, 0, 0]
        q = int(np.where(r <= tval - margin)[0][-1])
        labels[0, 0, 0, q] = 1
    return labels


def generate_federation(regime_idx, fed_idx, context_mod, base_seed=20260401):
    cfg = REGIMES[regime_idx]
    seed = base_seed + regime_idx * 1009 + fed_idx * 137
    rng = np.random.default_rng(seed)
    n_sites = 5
    n_eyes, a_sec, r_len = 8, 96, 64
    theta = 2.0 * np.pi * np.arange(a_sec, dtype=np.float64) / a_sec

    common = rng.normal(0.0, 1.0, size=(a_sec // 4, r_len // 8))
    bank = np.empty((n_sites, a_sec // 4, r_len // 8), dtype=np.float64)
    cluster_a = rng.normal(0.0, 1.0, size=(a_sec // 4, r_len // 8))
    cluster_b = rng.normal(0.0, 1.0, size=(a_sec // 4, r_len // 8))
    for s in range(n_sites):
        base_p = cluster_a if s < 3 else cluster_b
        bank[s] = 0.70 * base_p + 0.70 * rng.normal(0.0, 1.0, size=base_p.shape)
    counts = rng.integers(8, 22, size=n_sites).astype(np.float64)

    global_theta = rng.normal(0.0, 0.16, size=(2, 13))
    global_theta[:, :5] *= 1.4
    theta_true = np.empty((n_sites, 2, 13), dtype=np.float64)
    heads = np.empty((n_sites, 2, 13), dtype=np.float64)
    for s in range(n_sites):
        site_shift = rng.normal(0.0, 0.10, size=(2, 13))
        theta_true[s] = global_theta + site_shift
        heads[s] = theta_true[s] + rng.normal(0.0, cfg["coef_err_remote"] * 0.55, size=(2, 13))

    batches = []
    for s in range(n_sites):
        style = int(cfg["styles"][s])
        mixing = _make_mixing(rng, cfg["cond_range"])
        sigma = np.array(
            [
                cfg["sigma"][0] * rng.uniform(0.92, 1.08),
                cfg["sigma"][1] * rng.uniform(0.92, 1.08),
            ],
            dtype=np.float64,
        )
        t_true = _sample_contours(rng, n_eyes, a_sec, cfg)
        image = _sample_images(rng, t_true, mixing, sigma, cfg, r_len=r_len)
        x = context_mod.features(image, common, bank[s], style)

        remote = context_mod.broadcast(common, bank, heads, counts, s)
        if cfg["coef_err_remote"] > 0.35:
            remote = remote + rng.normal(0.0, cfg["coef_err_remote"] * 0.45, size=(2, 2, 13))

        local = np.empty((2, 2, 13), dtype=np.float64)
        err_shared = rng.normal(0.0, cfg["coef_err_local"] * 0.35, size=(2, 13))
        disagree = rng.normal(0.0, 0.14, size=(2, 13))
        disagree[:, :5] *= 0.45
        disagree[1, 5:] *= 1.35
        local[0] = theta_true[s] + err_shared + 0.65 * disagree
        local[1] = theta_true[s] + err_shared - 1.15 * disagree

        off = rng.normal(0.0, cfg["off_rms"], size=(n_eyes, 1, 2))
        reg = np.empty((n_eyes, a_sec, 1), dtype=np.float64)
        reg_c = rng.normal(0.0, cfg["reg_rms"] / math.sqrt(2.0), size=(n_eyes, 4))
        for n in range(n_eyes):
            reg[n, :, 0] = (
                reg_c[n, 0] * np.sin(theta)
                + reg_c[n, 1] * np.cos(theta)
                + reg_c[n, 2] * np.sin(2.0 * theta)
                + reg_c[n, 3] * np.cos(2.0 * theta)
            )
        u_raw = rng.standard_normal((n_eyes, a_sec, 2))
        u_err = gaussian_filter1d(u_raw, sigma=2.2, axis=1, mode="wrap")
        u_err *= cfg["unstruct_rms"] / (u_err.std() + 1e-12)

        feat_pred = np.einsum("nak,jk->naj", x, theta_true[s])
        base = t_true - feat_pred - off - reg - u_err

        labels = _sample_labels(rng, t_true, style, r_len=r_len)

        case = {
            "image": image.astype(np.float64, copy=False),
            "mixing": mixing.astype(np.float64, copy=False),
            "sigma": sigma.astype(np.float64, copy=False),
            "labels": labels.astype(np.int8, copy=False),
            "x": x.astype(np.float64, copy=False),
            "base": base.astype(np.float64, copy=False),
            "local": local.astype(np.float64, copy=False),
            "remote": remote.astype(np.float64, copy=False),
        }
        batches.append((case, t_true))
    return batches


def generate_boundary_cases(context_mod, seed=991003):
    rng = np.random.default_rng(seed)
    cases = []

    a_s, r_s = 16, 32
    t_s = np.zeros((1, a_s, 2), dtype=np.float64)
    t_s[0, :, 0] = 19.0
    t_s[0, :, 1] = 10.0
    r_grid = np.arange(r_s, dtype=np.float64) + 0.5
    lat = np.zeros((1, a_s, r_s, 3), dtype=np.float64)
    lat[0, :, :, 0] = ndtr((19.0 - r_grid[None, :]) / 1.2)
    lat[0, :, :, 1] = ndtr((10.0 - r_grid[None, :]) / 1.4)
    mix = np.array([[0.9, 0.2, 0.1], [0.2, 0.85, 0.25], [0.1, 0.15, 0.9]], dtype=np.float64)
    img = np.einsum("ij,narj->nari", mix, lat)
    common_s = rng.normal(0.0, 1.0, size=(a_s // 4, r_s // 8))
    bank_s = rng.normal(0.0, 1.0, size=(2, a_s // 4, r_s // 8))
    heads_s = rng.normal(0.0, 0.1, size=(2, 2, 13))
    x_s = context_mod.features(img, common_s, bank_s[0], 0)
    lbl_s = np.full((1, a_s, 2, r_s), -1, dtype=np.int8)
    lbl_s[0, 3, 0, 17] = 1
    lbl_s[0, 3, 0, 20] = 0
    lbl_s[0, 7, 1, 8] = 1
    lbl_s[0, 7, 1, 11] = 0
    cases.append(
        (
            "small_geometry_N1_A16_R32",
            {
                "image": img,
                "mixing": mix,
                "sigma": np.array([1.2, 1.4], dtype=np.float64),
                "labels": lbl_s,
                "x": x_s,
                "base": t_s + rng.normal(0.0, 0.4, size=t_s.shape),
                "local": rng.normal(0.0, 0.15, size=(2, 2, 13)),
                "remote": context_mod.broadcast(common_s, bank_s, heads_s, [1.0, 1.0], 0),
            },
        )
    )

    fed0 = generate_federation(0, 99, context_mod, base_seed=seed + 17)
    c_l1, _ = fed0[0]
    lbl_1 = np.full_like(c_l1["labels"], -1)
    lbl_1[0, 0, 0, 10] = 1
    c_l1 = dict(c_l1)
    c_l1["labels"] = lbl_1
    c_l1["local"] = c_l1["local"] + 2.5
    c_l1["remote"] = c_l1["remote"] - 2.5
    cases.append(("single_label_L1_active_bounds", c_l1))

    c_eq, _ = fed0[1]
    c_eq = dict(c_eq)
    c_eq["base"] = np.full_like(c_eq["base"], 20.5) - np.einsum("nak,jk->naj", c_eq["x"], c_eq["remote"][0])
    c_eq["remote"] = np.stack([c_eq["remote"][0], c_eq["remote"][0]], axis=0)
    c_eq["local"] = c_eq["remote"].copy()
    lbl_eq = np.full_like(c_eq["labels"], -1)
    lbl_eq[0, 0, 0, 5] = 1
    lbl_eq[0, 0, 1, 50] = 0
    c_eq["labels"] = lbl_eq
    cases.append(("local_eq_remote_and_tie_break", c_eq))

    c_tight, t_tight = fed0[2]
    c_tight = dict(c_tight)
    lbl_t = np.full_like(c_tight["labels"], -1)
    r64 = np.arange(64, dtype=np.float64) + 0.5
    for a in range(0, 96, 6):
        t0 = t_tight[0, a, 0]
        q_in = int(np.floor(t0 - 0.55))
        q_out = int(np.ceil(t0 - 0.45))
        if 1 <= q_in < 62 and r64[q_in] <= t0 - 0.08:
            lbl_t[0, a, 0, q_in] = 1
        if 1 <= q_out < 62 and r64[q_out] >= t0 + 0.08:
            lbl_t[0, a, 0, q_out] = 0
        t1 = t_tight[0, a, 1]
        q1_in = int(np.floor(t1 - 0.55))
        if 1 <= q1_in < 60 and r64[q1_in] <= t1 - 0.08:
            lbl_t[0, a, 1, q1_in] = 1
    lbl_t[1, 10, 1, 25] = 1
    lbl_t[1, 10, 0, 28] = 0
    lbl_t[2, 5, 1, 1] = 0
    lbl_t[2, 5, 0, 61] = 1
    c_tight["labels"] = lbl_t
    cases.append(("tight_brackets_and_nesting_floor", c_tight))

    return cases
