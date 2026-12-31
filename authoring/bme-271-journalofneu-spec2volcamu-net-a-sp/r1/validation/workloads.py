"""Independent hidden acquisition regimes and synthetic biomedical phantom generator."""
import numpy as np
from scipy.ndimage import gaussian_filter


POOLED_LIMITS = {
    "source": 0.264,
    "volume": 0.306,
    "structure": 0.175,
    "active": 0.132,
    "quiet": 0.0465,
}

REGIME_LIMITS = {
    "source": 0.306,
    "volume": 0.347,
    "structure": 0.198,
    "active": 0.149,
    "quiet": 0.0523,
}


# Each run has new contact geometry, neural tuning and interference.
def regime(name, family, **changes):
    spec = dict(name=name, family=family, shift_range=(.25,1.1),
        n_coh=3, coh_amp=1.25, coh_var_ratio=6., coh_overlap=(.33,.62),
        broadband_epoch=1.1, broadband_drift=.25,
        noise_base=.123, noise_hetero=2.9, p_trans=.014, trans_amp=(4.5,9.),
        p_drop=.09, cal_vox_noise=.125, cal_common=.36, cal_p_out=.075,
        cal_out_amp=(1.25,2.65), hrf_spread=1., atlas_overlap=1.,
        quiet_prob=.22, coh_split_shift=False, rotation=(.35,.95),
        transfer=(.21,.39), adaptation=(.27,.52))
    spec.update(changes)
    return spec


REGIME_SPECS = [
    regime("R01_retuning","montage",shift_range=(.85,1.25),rotation=(.65,1.)),
    regime("R02_burst_overlap","montage",n_coh=4,coh_var_ratio=9.,
           coh_amp=1.5,coh_overlap=(.4,.67),coh_split_shift=True),
    regime("R03_contact","montage",p_drop=.18,noise_hetero=3.8,p_trans=.026),
    regime("R04_drainage","vascular",transfer=(.32,.41),atlas_overlap=1.19,
           hrf_spread=1.35,quiet_prob=.29),
    regime("R05_adaptation","vascular",adaptation=(.25,.38),cal_p_out=.14,
           cal_common=.86,cal_vox_noise=.16),
    regime("R06_compound","combined",n_coh=4,coh_split_shift=True,p_drop=.14,
           p_trans=.021,hrf_spread=1.25,cal_p_out=.105,atlas_overlap=1.1,
           rotation=(.7,1.),transfer=(.28,.4),adaptation=(.29,.49)),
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

    base_angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False) + rng.uniform(-0.2, 0.2)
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


def _make_lead_and_spectra(rng, region_angles, overlap_factor):
    elec_angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False) + rng.uniform(-0.05, 0.05, size=16)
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
    mu = np.clip(base_centers + rng.uniform(-0.28, 0.28, size=6), 1.2, 10.2)
    sigma = rng.uniform(1.20, 1.55, size=6)
    spectra = np.exp(-0.5 * ((f[None, :] - mu[:, None]) / sigma[:, None]) ** 2)

    return lead.astype(np.float32), spectra.astype(np.float32), mu, sigma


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
                bg = K_sm @ rng.normal(0.0, 0.14, size=T) + 0.35 * shared
                sig = bg.copy()
                c1 = rng.uniform(4.5, 9.2) if rng.random() < 0.80 else rng.uniform(0.8, 4.5)
                w1 = rng.uniform(1.0, 1.8)
                a1 = rng.choice([-1.0, 1.0]) * rng.uniform(0.75, 1.35)
                sig += a1 * np.exp(-0.5 * ((t_grid - c1) / w1) ** 2)
                if rng.random() < 0.45:
                    c2 = rng.uniform(0.5, 9.0)
                    w2 = rng.uniform(0.9, 1.6)
                    a2 = rng.choice([-1.0, 1.0]) * rng.uniform(0.38, 0.80)
                    sig += a2 * np.exp(-0.5 * ((t_grid - c2) / w2) ** 2)
                A[n, r] = sig
            else:
                bg = K_sm @ rng.normal(0.0, 0.28, size=T) + 0.4 * shared
                if rng.random() < 0.65:
                    c1 = rng.uniform(1.0, 9.0)
                    w1 = rng.uniform(1.0, 1.8)
                    a1 = rng.choice([-1.0, 1.0]) * rng.uniform(0.30, 0.68)
                    bg += a1 * np.exp(-0.5 * ((t_grid - c1) / w1) ** 2)
                A[n, r] = bg
    return np.clip(A, -1.95, 1.95)


def _make_hrf(rng, hrf_spread):
    tau = 25.0 - 2.0 * np.arange(10, dtype=np.float64)
    W = np.zeros((6, 10), dtype=np.float64)
    for r in range(6):
        p = np.clip(rng.normal(9.5, 1.5 * hrf_spread), 6.5, 13.5)
        s1 = np.clip(rng.normal(2.4, 0.42 * hrf_spread), 1.5, 3.5)
        u = np.clip(p + rng.uniform(6.5, 9.5), 14.5, 24.5)
        s2 = np.clip(rng.normal(3.5, 0.45 * hrf_spread), 2.5, 4.5)
        # Positive peak normalized to unit sum, plus a smaller negative undershoot lobe (10%-24% of peak)
        h_pos = np.exp(-0.5 * ((tau - p) / s1) ** 2)
        h_pos /= np.sum(h_pos)
        peak_h = float(np.max(h_pos))
        reb = np.clip(rng.uniform(0.08, 0.20 * min(hrf_spread, 1.25)), 0.06, 0.24)
        h_neg = (reb * peak_h) * np.exp(-0.5 * ((tau - u) / s2) ** 2)
        gain = rng.uniform(0.78, 1.22)
        W[r] = gain * (h_pos - h_neg)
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
    e_angles = np.linspace(0.0, 2.0 * np.pi, E, endpoint=False)

    prev_vecs = []
    for k in range(K):
        best = None
        for _ in range(150):
            w_lead = rng.normal(0.0, 1.0, size=R)
            u_sp = lead @ w_lead + rng.normal(0.0, 0.9, size=E)
            phi = rng.uniform(0.0, 2.0 * np.pi)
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
            v_sp = np.exp(-0.5 * ((f_grid - rng.uniform(2.0, 9.0)) / 1.6) ** 2)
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
        phase = rng.uniform(0.0, 2.0 * np.pi)
        freq = rng.uniform(1.0, 3.0)
        mod = 0.5 * (1.0 + np.sin(2.0 * np.pi * freq * n_idx / max(N, 1) + phase))
        if spec["coh_split_shift"]:
            split = N // 3
            if k % 2 == 0:
                mod = np.where(n_idx < split, 0.25 + 0.35 * mod, 0.65 + 0.85 * mod)
            else:
                mod = np.where(n_idx < split, 0.70 + 0.70 * mod, 0.30 + 0.45 * mod)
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


def generate_subject(regime_idx, subj_idx, features_fn, maps_fn, volumes_fn, N=144, M=48, seed_tag=3518163603):
    spec = REGIME_SPECS[regime_idx]
    ss = np.random.SeedSequence([seed_tag, regime_idx + 1, subj_idx + 1])
    rng = np.random.default_rng(ss)

    atlas, mask, region_angles = _make_geometry(rng, spec["atlas_overlap"])
    basis = maps_fn(atlas, mask)
    lead, spectra, mu, sigma = _make_lead_and_spectra(
        rng, region_angles, spec["atlas_overlap"]
    )
    A = _make_modulations(rng, N, spec["quiet_prob"])
    R_clean = features_fn(A.astype(np.float32), spectra).astype(np.float64)

    W = _make_hrf(rng, spec["hrf_spread"])
    # Network refractory response followed by conservative drainage between territories.
    # Randomized blocks balance history and sensitivity, avoiding accidental
    # changes in the case mix on independent panels.
    blocks = np.random.default_rng(np.random.SeedSequence([seed_tag,regime_idx+1,0]))
    band, length = divmod(blocks.permutation(18)[subj_idx % 18],6)
    history = 3 + length
    low, high = spec["adaptation"]
    fatigue = low + (band+rng.random())*(high-low)/3
    drive = np.einsum("nrt,rt->nr", R_clean, W)
    load = np.sqrt(np.mean(R_clean[:, :, :history]**2, axis=(1,2)))
    drive *= (.28 + .72 / (1 + np.exp((load-fatigue)/.035)))[:,None]
    fraction = rng.uniform(*spec["transfer"], 6)
    dest = (np.arange(6) + rng.choice([-1, 1], 6)) % 6
    transfer = np.diag(1 - fraction)
    transfer[dest, np.arange(6)] = fraction
    B = drive @ transfer.T
    scale = min(1., 3.8 / np.max(abs(B)))
    B *= scale
    assert np.allclose(B.sum(1), scale * drive.sum(1))
    V_clean = volumes_fn(B, basis.astype(np.float64))

    power = np.empty((N,16,12,10))
    for run in np.array_split(np.arange(N), 3):
        shift = rng.uniform(*spec["rotation"]) * rng.choice([-1, 1])
        field = (1-abs(shift))*lead.astype(float) + abs(shift)*np.roll(lead.astype(float),int(np.sign(shift)),axis=0)
        delta = rng.uniform(*spec["shift_range"], 6) * rng.choice([-1,1],6)
        actual = np.exp(-.5*((np.arange(12)-mu[:,None]-delta[:,None])/sigma[:,None])**2)
        atoms, C = _make_coherent_emissions(rng, field, actual, len(run), spec)
        power[run] = (np.einsum("nrt,er,rf->neft", A[run], field, actual)
                      + np.einsum("nkt,kef->neft", C, atoms))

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
        N=N,
    )
