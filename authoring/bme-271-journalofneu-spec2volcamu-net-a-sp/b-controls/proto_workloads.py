import numpy as np
from scipy.ndimage import gaussian_filter
from instrument import features, maps, volumes


POOLED_LIMITS = {
    "source": 0.250,
    "volume": 0.192,
    "structure": 0.0205,
    "active": 0.126,
    "quiet": 0.081,
}

REGIME_LIMITS = {
    "source": 0.294,
    "volume": 0.230,
    "structure": 0.0283,
    "active": 0.155,
    "quiet": 0.095,
}


REGIME_SPECS = [
    # Family 3: baseline & spectral shift
    dict(
        name="R01_nominal_multimodal",
        family="baseline_and_spectral_shift",
        shift_range=(0.15, 0.45),
        n_coh=2, coh_amp=1.0, coh_var_ratio=5.0, coh_overlap=(0.30, 0.58),
        broadband_epoch=0.9, broadband_drift=0.15,
        noise_base=0.125, noise_hetero=2.6,
        p_trans=0.012, trans_amp=(4.5, 8.5),
        p_drop=0.07,
        cal_vox_noise=0.13, cal_common=0.30, cal_p_out=0.06, cal_out_amp=(1.3, 2.3),
        hrf_spread=1.0, atlas_overlap=1.0, quiet_prob=0.22,
        coh_split_shift=False,
    ),
    dict(
        name="R02_strong_spectral_shift",
        family="baseline_and_spectral_shift",
        shift_range=(0.65, 1.00),
        n_coh=2, coh_amp=1.1, coh_var_ratio=6.0, coh_overlap=(0.30, 0.58),
        broadband_epoch=1.0, broadband_drift=0.15,
        noise_base=0.125, noise_hetero=2.6,
        p_trans=0.013, trans_amp=(4.5, 8.5),
        p_drop=0.08,
        cal_vox_noise=0.13, cal_common=0.30, cal_p_out=0.06, cal_out_amp=(1.3, 2.4),
        hrf_spread=1.0, atlas_overlap=1.0, quiet_prob=0.22,
        coh_split_shift=False,
    ),
    # Family 4: coherent emissions
    dict(
        name="R03_overlapping_coherent_emissions",
        family="coherent_emissions",
        shift_range=(0.20, 0.55),
        n_coh=4, coh_amp=1.75, coh_var_ratio=9.0, coh_overlap=(0.42, 0.68),
        broadband_epoch=1.1, broadband_drift=0.20,
        noise_base=0.122, noise_hetero=2.8,
        p_trans=0.013, trans_amp=(4.5, 9.0),
        p_drop=0.08,
        cal_vox_noise=0.13, cal_common=0.32, cal_p_out=0.06, cal_out_amp=(1.3, 2.5),
        hrf_spread=1.0, atlas_overlap=1.0, quiet_prob=0.24,
        coh_split_shift=False,
    ),
    dict(
        name="R04_high_rank_nonstationary_drift",
        family="coherent_emissions",
        shift_range=(0.25, 0.65),
        n_coh=5, coh_amp=1.60, coh_var_ratio=10.0, coh_overlap=(0.38, 0.64),
        broadband_epoch=1.2, broadband_drift=0.20,
        noise_base=0.118, noise_hetero=2.8,
        p_trans=0.013, trans_amp=(4.5, 9.0),
        p_drop=0.08,
        cal_vox_noise=0.13, cal_common=0.32, cal_p_out=0.06, cal_out_amp=(1.3, 2.5),
        hrf_spread=1.0, atlas_overlap=1.0, quiet_prob=0.22,
        coh_split_shift=False,
    ),
    # Family 5: sensor faults & transients
    dict(
        name="R05_heavy_electrode_loss",
        family="sensor_faults_and_transients",
        shift_range=(0.20, 0.55),
        n_coh=3, coh_amp=1.35, coh_var_ratio=6.5, coh_overlap=(0.35, 0.60),
        broadband_epoch=1.0, broadband_drift=0.20,
        noise_base=0.118, noise_hetero=3.4,
        p_trans=0.015, trans_amp=(4.5, 9.0),
        p_drop=0.21,
        cal_vox_noise=0.13, cal_common=0.32, cal_p_out=0.06, cal_out_amp=(1.3, 2.5),
        hrf_spread=1.0, atlas_overlap=1.0, quiet_prob=0.22,
        coh_split_shift=False,
    ),
    dict(
        name="R06_severe_transients_and_broadband",
        family="sensor_faults_and_transients",
        shift_range=(0.20, 0.55),
        n_coh=3, coh_amp=1.35, coh_var_ratio=6.5, coh_overlap=(0.35, 0.60),
        broadband_epoch=2.5, broadband_drift=0.65,
        noise_base=0.125, noise_hetero=4.5,
        p_trans=0.036, trans_amp=(6.0, 14.0),
        p_drop=0.09,
        cal_vox_noise=0.13, cal_common=0.32, cal_p_out=0.06, cal_out_amp=(1.3, 2.5),
        hrf_spread=1.0, atlas_overlap=1.0, quiet_prob=0.22,
        coh_split_shift=False,
    ),
    # Family 6: calibration corruptions
    dict(
        name="R07_calibration_regional_outliers",
        family="calibration_corruptions",
        shift_range=(0.20, 0.55),
        n_coh=3, coh_amp=1.25, coh_var_ratio=6.0, coh_overlap=(0.35, 0.60),
        broadband_epoch=1.0, broadband_drift=0.20,
        noise_base=0.122, noise_hetero=2.8,
        p_trans=0.014, trans_amp=(4.5, 9.0),
        p_drop=0.08,
        cal_vox_noise=0.14, cal_common=0.38, cal_p_out=0.16, cal_out_amp=(1.7, 3.5),
        hrf_spread=1.0, atlas_overlap=1.0, quiet_prob=0.22,
        coh_split_shift=False,
    ),
    dict(
        name="R08_calibration_common_offsets_and_noise",
        family="calibration_corruptions",
        shift_range=(0.20, 0.55),
        n_coh=3, coh_amp=1.25, coh_var_ratio=6.0, coh_overlap=(0.35, 0.60),
        broadband_epoch=1.0, broadband_drift=0.20,
        noise_base=0.122, noise_hetero=2.8,
        p_trans=0.014, trans_amp=(4.5, 9.0),
        p_drop=0.08,
        cal_vox_noise=0.28, cal_common=0.90, cal_p_out=0.08, cal_out_amp=(1.4, 2.8),
        hrf_spread=1.0, atlas_overlap=1.0, quiet_prob=0.22,
        coh_split_shift=False,
    ),
    # Family 7: hemodynamic & anatomical diversity
    dict(
        name="R09_diverse_hrf_dynamics",
        family="hemodynamic_and_anatomical_diversity",
        shift_range=(0.25, 0.65),
        n_coh=3, coh_amp=1.30, coh_var_ratio=6.5, coh_overlap=(0.35, 0.60),
        broadband_epoch=1.0, broadband_drift=0.20,
        noise_base=0.122, noise_hetero=3.0,
        p_trans=0.014, trans_amp=(4.5, 9.0),
        p_drop=0.08,
        cal_vox_noise=0.14, cal_common=0.35, cal_p_out=0.07, cal_out_amp=(1.4, 2.8),
        hrf_spread=1.45, atlas_overlap=1.0, quiet_prob=0.22,
        coh_split_shift=False,
    ),
    dict(
        name="R10_high_overlap_anatomy_and_quiet_contrast",
        family="hemodynamic_and_anatomical_diversity",
        shift_range=(0.25, 0.65),
        n_coh=3, coh_amp=1.35, coh_var_ratio=7.0, coh_overlap=(0.36, 0.62),
        broadband_epoch=1.1, broadband_drift=0.20,
        noise_base=0.122, noise_hetero=3.0,
        p_trans=0.014, trans_amp=(4.5, 9.0),
        p_drop=0.09,
        cal_vox_noise=0.15, cal_common=0.40, cal_p_out=0.08, cal_out_amp=(1.4, 2.8),
        hrf_spread=1.1, atlas_overlap=1.28, quiet_prob=0.28,
        coh_split_shift=False,
    ),
    # Family 8: combined stress
    dict(
        name="R11_combined_eeg_and_bold_stress",
        family="combined_stress",
        shift_range=(0.45, 0.95),
        n_coh=4, coh_amp=1.50, coh_var_ratio=8.0, coh_overlap=(0.38, 0.64),
        broadband_epoch=1.6, broadband_drift=0.35,
        noise_base=0.118, noise_hetero=3.5,
        p_trans=0.022, trans_amp=(5.0, 11.0),
        p_drop=0.13,
        cal_vox_noise=0.17, cal_common=0.50, cal_p_out=0.11, cal_out_amp=(1.5, 3.0),
        hrf_spread=1.2, atlas_overlap=1.12, quiet_prob=0.24,
        coh_split_shift=False,
    ),
    dict(
        name="R12_adversarial_nonstationary_shift",
        family="combined_stress",
        shift_range=(0.45, 0.95),
        n_coh=4, coh_amp=1.55, coh_var_ratio=10.0, coh_overlap=(0.40, 0.66),
        broadband_epoch=1.5, broadband_drift=0.35,
        noise_base=0.120, noise_hetero=3.5,
        p_trans=0.020, trans_amp=(5.0, 11.0),
        p_drop=0.12,
        cal_vox_noise=0.17, cal_common=0.50, cal_p_out=0.10, cal_out_amp=(1.5, 3.0),
        hrf_spread=1.2, atlas_overlap=1.12, quiet_prob=0.24,
        coh_split_shift=True,
    ),
]


def _make_geometry(rng, overlap_factor):
    z = (np.arange(6) - 2.5) * 8.0
    y = (np.arange(16) - 7.5) * 4.0
    x = (np.arange(16) - 7.5) * 4.0
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")

    rx = rng.uniform(24.5, 27.0)
    ry = rng.uniform(25.5, 28.0)
    rz = rng.uniform(18.5, 21.5)
    cx = rng.uniform(-1.5, 1.5)
    cy = rng.uniform(-1.5, 1.5)
    cz = rng.uniform(-1.0, 1.0)
    mask = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 + ((zz - cz) / rz) ** 2 <= 1.0

    base_angles = np.linspace(0, 2 * np.pi, 6, endpoint=False) + rng.uniform(-0.2, 0.2)
    shrink = 1.0 / np.sqrt(overlap_factor)
    atlas = np.zeros((6, 6, 16, 16), dtype=np.float32)
    region_angles = np.zeros(6, dtype=np.float64)
    for r in range(6):
        ang = base_angles[r] + rng.uniform(-0.18, 0.18)
        region_angles[r] = ang
        rad = rng.uniform(11.5, 16.5) * shrink
        px = cx + rad * np.cos(ang)
        py = cy + rad * np.sin(ang)
        pz = cz + rng.uniform(-9.0, 9.0) * shrink
        sx = rng.uniform(4.8, 6.8) * overlap_factor
        sy = rng.uniform(4.8, 6.8) * overlap_factor
        sz = rng.uniform(5.5, 8.0) * overlap_factor
        blob = np.exp(-0.5 * (((xx - px) / sx) ** 2 + ((yy - py) / sy) ** 2 + ((zz - pz) / sz) ** 2))
        atlas[r] = (blob * mask).astype(np.float32)
    return atlas, mask, region_angles


def _make_lead_and_spectra(rng, region_angles, shift_range, overlap_factor):
    elec_angles = np.linspace(0, 2 * np.pi, 16, endpoint=False) + rng.uniform(-0.05, 0.05, size=16)
    lead = np.zeros((16, 6), dtype=np.float64)
    for r in range(6):
        kappa = rng.uniform(2.4, 3.8) / overlap_factor
        phi = region_angles[r] + rng.uniform(-0.2, 0.2)
        col = 0.05 + 0.95 * np.exp(kappa * (np.cos(elec_angles - phi) - 1.0))
        col += rng.uniform(0.0, 0.14) * np.exp(1.5 * (np.cos(elec_angles - (phi + np.pi)) - 1.0))
        col = col / np.linalg.norm(col) * rng.uniform(2.2, 2.8)
        lead[:, r] = col

    f = np.arange(12, dtype=np.float64)
    base_centers = np.array([1.8, 3.3, 4.8, 6.4, 7.9, 9.4], dtype=np.float64)
    mu = base_centers + rng.uniform(-0.28, 0.28, size=6)
    mu = np.clip(mu, 1.2, 10.2)
    sigma = rng.uniform(1.20, 1.55, size=6)
    spectra = np.exp(-0.5 * ((f[None, :] - mu[:, None]) / sigma[:, None]) ** 2)

    lo, hi = shift_range
    signs = rng.choice([-1.0, 1.0], size=6)
    deltas = signs * rng.uniform(lo, hi, size=6)
    deltas = np.clip(deltas, -1.0, 1.0)
    spectra_actual = np.exp(-0.5 * ((f[None, :] - (mu + deltas)[:, None]) / sigma[:, None]) ** 2)

    return lead.astype(np.float32), spectra.astype(np.float32), spectra_actual, deltas


def _make_modulations(rng, N, quiet_prob):
    T = 10
    t_grid = np.arange(T, dtype=np.float64)
    A = np.zeros((N, 6, T), dtype=np.float64)
    K_sm = np.exp(-0.5 * ((t_grid[:, None] - t_grid[None, :]) / 1.8) ** 2)
    K_sm /= np.linalg.norm(K_sm, axis=1, keepdims=True)

    for n in range(N):
        shared = K_sm @ rng.normal(0.0, 0.08, size=T)
        for r in range(6):
            u = rng.random()
            if u < quiet_prob:
                bg = K_sm @ rng.normal(0.0, 0.012, size=T)
                A[n, r] = bg
            elif u < quiet_prob + 0.54:
                bg = K_sm @ rng.normal(0.0, 0.16, size=T) + 0.4 * shared
                sig = bg.copy()
                c1 = rng.uniform(4.5, 9.2) if rng.random() < 0.80 else rng.uniform(0.8, 4.5)
                w1 = rng.uniform(1.0, 1.8)
                a1 = rng.choice([-1.0, 1.0]) * rng.uniform(0.95, 1.65)
                sig += a1 * np.exp(-0.5 * ((t_grid - c1) / w1) ** 2)
                if rng.random() < 0.45:
                    c2 = rng.uniform(0.5, 9.0)
                    w2 = rng.uniform(0.9, 1.6)
                    a2 = rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.95)
                    sig += a2 * np.exp(-0.5 * ((t_grid - c2) / w2) ** 2)
                A[n, r] = sig
            else:
                bg = K_sm @ rng.normal(0.0, 0.34, size=T) + 0.5 * shared
                if rng.random() < 0.65:
                    c1 = rng.uniform(1.0, 9.0)
                    w1 = rng.uniform(1.0, 1.8)
                    a1 = rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 0.78)
                    bg += a1 * np.exp(-0.5 * ((t_grid - c1) / w1) ** 2)
                A[n, r] = bg
    return np.clip(A, -1.95, 1.95)


def _make_hrf(rng, hrf_spread):
    tau = 25.0 - 2.0 * np.arange(10, dtype=np.float64)
    W = np.zeros((6, 10), dtype=np.float64)
    for r in range(6):
        p = np.clip(rng.normal(9.5, 1.6 * hrf_spread), 6.5, 13.5)
        s1 = np.clip(rng.normal(2.5, 0.45 * hrf_spread), 1.6, 3.6)
        u = np.clip(p + rng.uniform(6.0, 9.5), 14.5, 24.5)
        s2 = np.clip(rng.normal(3.4, 0.55 * hrf_spread), 2.3, 4.8)
        c = np.clip(rng.uniform(0.16, 0.36 * hrf_spread), 0.12, 0.48)
        h = np.exp(-0.5 * ((tau - p) / s1) ** 2) - c * np.exp(-0.5 * ((tau - u) / s2) ** 2)
        gain = rng.uniform(0.78, 1.04)
        W[r] = gain * h / np.sum(np.abs(h))
    return W


def _make_coherent_emissions(rng, lead, spectra_actual, N, spec):
    E, R = lead.shape
    F = spectra_actual.shape[1]
    T = 10
    K = spec["n_coh"]

    D = np.zeros((E * F, R), dtype=np.float64)
    for r in range(R):
        D[:, r] = np.outer(lead[:, r], spectra_actual[r]).ravel()
    Q_d, _ = np.linalg.qr(D)
    B_sub = np.kron(np.eye(E), np.ones((F, 1)) / np.sqrt(F))

    atoms = np.zeros((K, E, F), dtype=np.float64)
    ov_lo, ov_hi = spec["coh_overlap"]
    f_grid = np.arange(F, dtype=np.float64)
    e_angles = np.linspace(0, 2 * np.pi, E, endpoint=False)

    prev_vecs = []
    for k in range(K):
        best = None
        for _ in range(150):
            w_lead = rng.normal(0.0, 1.0, size=R)
            u_sp = lead @ w_lead + rng.normal(0.0, 0.9, size=E)
            phi = rng.uniform(0, 2 * np.pi)
            u_sp += rng.uniform(0.5, 1.5) * np.cos(e_angles - phi)
            u_sp /= (np.linalg.norm(u_sp) + 1e-12)

            fc = rng.uniform(1.0, 10.5)
            fs = rng.uniform(1.1, 2.4)
            v_sp = np.exp(-0.5 * ((f_grid - fc) / fs) ** 2)
            if rng.random() < 0.45:
                fc2 = rng.uniform(1.0, 10.5)
                v_sp += rng.uniform(0.3, 0.8) * np.exp(-0.5 * ((f_grid - fc2) / rng.uniform(1.0, 2.0)) ** 2)
            v_sp = v_sp - 0.5 * np.mean(v_sp)
            v_sp /= (np.linalg.norm(v_sp) + 1e-12)

            P = np.outer(u_sp, v_sp)
            p_vec = P.ravel()
            p_vec /= (np.linalg.norm(p_vec) + 1e-12)

            proj_d = np.linalg.norm(Q_d.T @ p_vec)
            proj_b = np.linalg.norm(B_sub.T @ p_vec)
            if not (ov_lo <= proj_d <= ov_hi):
                continue
            if proj_b > 0.65:
                continue
            if prev_vecs and max(abs(np.dot(p_vec, pv)) for pv in prev_vecs) > 0.52:
                continue
            best = P / (np.linalg.norm(P) + 1e-12)
            prev_vecs.append(p_vec)
            break
        if best is None:
            u_sp = rng.normal(size=E)
            u_sp /= np.linalg.norm(u_sp)
            v_sp = np.exp(-0.5 * ((f_grid - rng.uniform(2, 9)) / 1.6) ** 2)
            v_sp /= np.linalg.norm(v_sp)
            best = np.outer(u_sp, v_sp)
            best /= np.linalg.norm(best)
            prev_vecs.append(best.ravel())
        atoms[k] = best * 4.5

    C = np.zeros((N, K, T), dtype=np.float64)
    n_idx = np.arange(N, dtype=np.float64)
    t_grid = np.arange(T, dtype=np.float64)
    K_t = np.exp(-0.5 * ((t_grid[:, None] - t_grid[None, :]) / 1.1) ** 2)
    K_t /= np.linalg.norm(K_t, axis=1, keepdims=True)

    for k in range(K):
        phase = rng.uniform(0, 2 * np.pi)
        freq = rng.uniform(1.0, 3.0)
        mod = 0.5 * (1.0 + np.sin(2.0 * np.pi * freq * n_idx / N + phase))
        if spec["coh_split_shift"]:
            if k % 2 == 0:
                mod = np.where(n_idx < 48, 0.25 + 0.35 * mod, 0.65 + 0.85 * mod)
            else:
                mod = np.where(n_idx < 48, 0.70 + 0.70 * mod, 0.30 + 0.45 * mod)
        var_lo = 1.0 / np.sqrt(spec["coh_var_ratio"])
        var_hi = np.sqrt(spec["coh_var_ratio"]) * 0.65
        std_n = spec["coh_amp"] * (var_lo + (var_hi - var_lo) * (mod ** 1.5))

        for n in range(N):
            env = K_t @ rng.normal(0.0, 0.35 * std_n[n], size=T)
            if rng.random() < 0.45:
                tc = rng.uniform(0.0, 9.0)
                tw = rng.uniform(0.8, 2.0)
                ba = rng.choice([-1.0, 1.0]) * rng.uniform(0.9, 2.0) * std_n[n]
                env += ba * np.exp(-0.5 * ((t_grid - tc) / tw) ** 2)
            C[n, k] = env

    return atoms, C


def generate_subject(regime_idx, subj_idx, N=144, M=48):
    spec = REGIME_SPECS[regime_idx]
    ss = np.random.SeedSequence([2026071, regime_idx + 1, subj_idx + 1])
    rng = np.random.default_rng(ss)

    atlas, mask, region_angles = _make_geometry(rng, spec["atlas_overlap"])
    basis = maps(atlas, mask)
    lead, spectra, spectra_actual, deltas = _make_lead_and_spectra(
        rng, region_angles, spec["shift_range"], spec["atlas_overlap"]
    )
    A = _make_modulations(rng, N, spec["quiet_prob"])
    R_clean = features(A.astype(np.float32), spectra).astype(np.float64)

    W = _make_hrf(rng, spec["hrf_spread"])
    B = np.einsum("nrt,rt->nr", R_clean, W)
    for r in range(6):
        mx = np.max(np.abs(B[:, r]))
        if mx > 3.7:
            scale = 3.5 / mx
            W[r] *= scale
            B[:, r] *= scale

    V_clean = volumes(B, basis.astype(np.float64))

    power = np.einsum("nrt,er,rf->neft", A, lead.astype(np.float64), spectra_actual)

    atoms, C = _make_coherent_emissions(rng, lead.astype(np.float64), spectra_actual, N, spec)
    power += np.einsum("nkt,kef->neft", C, atoms)

    b_static = rng.normal(0.0, 0.7 * spec["broadband_epoch"], size=(1, 16, 1, 1))
    b_epoch = rng.normal(0.0, spec["broadband_epoch"], size=(N, 16, 1, 1))
    t_lin = np.linspace(-1.0, 1.0, 10)[None, None, None, :]
    b_drift = rng.normal(0.0, spec["broadband_drift"], size=(N, 16, 1, 1)) * t_lin
    power += b_static + b_epoch + b_drift

    log_e = rng.uniform(-0.5 * np.log(spec["noise_hetero"]), 0.5 * np.log(spec["noise_hetero"]), size=16)
    sig_e = spec["noise_base"] * np.exp(log_e)
    sig_f = rng.uniform(0.85, 1.25, size=12)
    noise = rng.normal(0.0, 1.0, size=(N, 16, 12, 10)) * sig_e[None, :, None, None] * sig_f[None, None, :, None]
    power += noise

    t_lo, t_hi = spec["trans_amp"]
    trans_mask = rng.random((N, 16, 10)) < spec["p_trans"]
    n_idx, e_idx, t_idx = np.where(trans_mask)
    f_grid = np.arange(12, dtype=np.float64)
    for ni, ei, ti in zip(n_idx, e_idx, t_idx):
        amp = rng.choice([-1.0, 1.0]) * rng.uniform(t_lo, t_hi)
        if rng.random() < 0.5:
            fc = rng.uniform(0.0, 11.0)
            fw = rng.uniform(0.8, 2.5)
            prof = np.exp(-0.5 * ((f_grid - fc) / fw) ** 2)
        else:
            prof = rng.uniform(0.4, 1.2, size=12)
        power[ni, ei, :, ti] += amp * prof

    for n in range(N):
        drop = rng.random(16) < spec["p_drop"]
        if drop.sum() > 6:
            idx = np.where(drop)[0]
            keep = rng.choice(idx, size=drop.sum() - 6, replace=False)
            drop[keep] = False
        if drop.any():
            power[n, drop, :, :] = np.nan

    paired = V_clean[:M].copy()
    out_lo, out_hi = spec["cal_out_amp"]
    out_mask = rng.random((M, 6)) < spec["cal_p_out"]
    for m_i in range(M):
        for r_i in range(6):
            if out_mask[m_i, r_i]:
                paired[m_i] += rng.choice([-1.0, 1.0]) * rng.uniform(out_lo, out_hi) * basis[r_i]
    common = rng.normal(0.0, spec["cal_common"], size=M)
    for m_i in range(M):
        paired[m_i, mask] += common[m_i]
    for m_i in range(M):
        wn = rng.normal(0.0, 1.0, size=mask.shape)
        sn = 0.65 * gaussian_filter(wn, sigma=0.75) + 0.76 * wn
        sn = sn / (np.std(sn[mask]) + 1e-12) * spec["cal_vox_noise"]
        paired[m_i, mask] += sn[mask]
        paired[m_i, ~mask] = 0.0

    return dict(
        power=power.astype(np.float32),
        lead=lead.astype(np.float32),
        spectra=spectra.astype(np.float32),
        atlas=atlas.astype(np.float32),
        mask=mask.astype(bool),
        paired=paired.astype(np.float32),
        A_true=A.astype(np.float64),
        B_true=B.astype(np.float64),
        V_true=V_clean.astype(np.float64),
        basis=basis.astype(np.float64),
        M=M,
    )


def box_mean_3d(vol):
    Q, Z, Y, X = vol.shape
    p = np.pad(vol, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
    s = p[:, 0:Z, :, :] + p[:, 1:Z + 1, :, :] + p[:, 2:Z + 2, :, :]
    s = s[:, :, 0:Y, :] + s[:, :, 1:Y + 1, :] + s[:, :, 2:Y + 2, :]
    s = s[:, :, :, 0:X] + s[:, :, :, 1:X + 1] + s[:, :, :, 2:X + 2]
    return s / 27.0


def score_subject(A_hat, B_hat, V_hat, subj):
    M = subj["M"]
    mask = subj["mask"]

    A_t = subj["A_true"][M:].astype(np.float64)
    A_p = A_hat[M:].astype(np.float64)
    source = float(np.sqrt(np.mean((A_p - A_t) ** 2)) / np.sqrt(np.mean(A_t ** 2)))

    V_t = subj["V_true"][M:].astype(np.float64)
    V_p = V_hat.astype(np.float64)
    Vt_m = V_t[:, mask]
    Vp_m = V_p[:, mask]
    volume = float(np.sqrt(np.mean((Vp_m - Vt_m) ** 2)) / np.sqrt(np.mean(Vt_m ** 2)))

    mx = box_mean_3d(V_t)
    my = box_mean_3d(V_p)
    vx = box_mean_3d(V_t * V_t) - mx * mx
    vy = box_mean_3d(V_p * V_p) - my * my
    cxy = box_mean_3d(V_t * V_p) - mx * my
    ssim = ((2.0 * mx * my + 0.01) / (mx * mx + my * my + 0.01)) * (
        (2.0 * cxy + 0.03) / (vx + vy + 0.03)
    )
    structure = float(np.mean(1.0 - ssim[:, mask]))

    B_t = subj["B_true"][M:].astype(np.float64)
    B_p = B_hat.astype(np.float64)
    act_mask = np.abs(B_t) >= 0.5
    qui_mask = np.abs(B_t) <= 0.04
    assert act_mask.any(), "Active scoring set empty!"
    assert qui_mask.any(), "Quiet scoring set empty!"
    active = float(np.sqrt(np.mean((B_p[act_mask] - B_t[act_mask]) ** 2)))
    quiet = float(np.sqrt(np.mean(B_p[qui_mask] ** 2)))

    return dict(source=source, volume=volume, structure=structure, active=active, quiet=quiet,
                n_active=int(act_mask.sum()), n_quiet=int(qui_mask.sum()))
