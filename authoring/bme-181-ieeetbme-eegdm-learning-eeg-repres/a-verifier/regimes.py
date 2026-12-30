"""Hidden regime generator and exact scoring routines per CONTRACT.md."""
import numpy as np

BANDS = [(1, 4), (4, 8), (8, 13), (13, 31)]

REGIME_NAMES = ['early_transfer','late_transfer','common_excursion','opposed_excursion']
POOLED_CEILINGS = dict(voltage=2.22, detail=.816, gap=2.38, spectrum=.462, uncertainty=3.50)
REGIME_CEILINGS = dict(voltage=2.27, detail=.837, gap=2.44, spectrum=.478, uncertainty=3.59)


def make_eeg_basis(rng, K=20, band_weights=(0.20, 0.25, 0.30, 0.25), sharp_count=2):
    """Build an orthonormal (K, 200) temporal basis of physiological EEG rhythms + transients."""
    t = np.arange(200, dtype=np.float64) / 200.0
    funcs = []
    n_osc = K - sharp_count
    bw = np.array(band_weights, dtype=np.float64)
    bw = bw / bw.sum()
    counts = np.maximum(1, np.round(bw * n_osc).astype(int))
    while counts.sum() > n_osc:
        counts[np.argmax(counts)] -= 1
    while counts.sum() < n_osc:
        counts[np.argmin(counts)] += 1

    band_ranges = [(1.2, 3.8), (4.2, 7.8), (8.2, 12.8), (13.5, 29.0)]
    for (f_lo, f_hi), cnt in zip(band_ranges, counts):
        freqs = np.linspace(f_lo, f_hi, cnt + 2)[1:-1] + rng.uniform(-0.2, 0.2, size=cnt)
        freqs = np.clip(freqs, f_lo, f_hi)
        for f in freqs:
            phase = rng.uniform(0.0, 2.0 * np.pi)
            center = rng.uniform(0.15, 0.85)
            width = rng.uniform(0.25, 0.65)
            env = np.exp(-0.5 * ((t - center) / width) ** 2)
            funcs.append(env * np.cos(2.0 * np.pi * f * t + phase))

    for _ in range(sharp_count):
        center = rng.uniform(0.15, 0.85)
        w = rng.uniform(0.017, 0.038)
        dt = (t - center) / w
        if rng.random() < 0.5:
            wave = (1.0 - dt * dt) * np.exp(-0.5 * dt * dt)
        else:
            wave = dt * np.exp(-0.5 * dt * dt)
        funcs.append(wave)

    M = np.stack(funcs[:K], axis=1)
    Q, _ = np.linalg.qr(M)
    R_orth, _ = np.linalg.qr(rng.normal(size=(K, K)))
    basis = (Q @ R_orth).T
    return basis.astype(np.float64)


def make_zero_sum_B(rng, C=8, K=20, D=12):
    """Build B[C, K, D] with orthonormal (C*K, D) columns and zero electrode sum at every k."""
    ones = np.ones((C, 1), dtype=np.float64)
    Q_full, _ = np.linalg.qr(np.hstack([ones, rng.normal(size=(C, C - 1))]))
    H_C = Q_full[:, 1:]
    coords = np.zeros((C - 1, K, D), dtype=np.float64)
    for d in range(D):
        spat = rng.normal(size=(C - 1, 2))
        temp = rng.normal(size=(2, K))
        coords[:, :, d] = spat @ temp + 0.30 * rng.normal(size=(C - 1, K))
    raw = np.einsum("cr,rkd->ckd", H_C, coords)
    Q, _ = np.linalg.qr(raw.reshape(C * K, D))
    B = Q.reshape(C, K, D)
    B -= B.mean(axis=0, keepdims=True)
    Q, _ = np.linalg.qr(B.reshape(C * K, D))
    B = Q.reshape(C, K, D)
    return B.astype(np.float64)


def make_coupled_hsmm(rng, coupling_strength=0.93, short_bias=False, bimodal=False):
    """Create coupled dual-clock HSMM probability tables (start, duration, jump)."""
    jump = np.zeros((2, 4, 4, 4), dtype=np.float64)
    for clk in range(2):
        for cur in range(4):
            for opp in range(4):
                probs = np.full(4, 0.015, dtype=np.float64)
                probs[cur] = 0.0
                others = [x for x in range(4) if x != cur]
                pref = others[(cur + opp + clk * 2) % 3]
                sec = others[(cur + opp + 1) % 3]
                probs[pref] += coupling_strength * 0.85
                probs[sec] += coupling_strength * 0.15
                probs /= probs.sum()
                jump[clk, cur, opp] = probs

    duration = np.zeros((2, 4, 4, 5), dtype=np.float64)
    if short_bias:
        templates = np.array([
            [0.74, 0.16, 0.06, 0.025, 0.015],
            [0.11, 0.70, 0.12, 0.045, 0.025],
            [0.04, 0.13, 0.69, 0.10, 0.04],
            [0.02, 0.06, 0.14, 0.64, 0.14],
        ], dtype=np.float64)
    elif bimodal:
        templates = np.array([
            [0.76, 0.07, 0.04, 0.045, 0.085],
            [0.07, 0.055, 0.065, 0.16, 0.65],
            [0.09, 0.68, 0.08, 0.07, 0.08],
            [0.045, 0.065, 0.11, 0.64, 0.14],
        ], dtype=np.float64)
    else:
        templates = np.array([
            [0.73, 0.16, 0.065, 0.03, 0.015],
            [0.08, 0.70, 0.14, 0.05, 0.03],
            [0.035, 0.09, 0.70, 0.12, 0.055],
            [0.015, 0.035, 0.085, 0.20, 0.665],
        ], dtype=np.float64)

    for clk in range(2):
        for lbl in range(4):
            for opp in range(4):
                idx = (lbl + (1 if clk == 0 else 2) * opp) % 4
                p = templates[idx] + rng.uniform(0.0, 0.010, size=5)
                p /= p.sum()
                duration[clk, lbl, opp] = p

    start = rng.dirichlet(np.full(16, 2.0)).reshape(4, 4)
    return start, duration, jump


def make_priors(rng, D=12, high_var=175.0, low_var=0.25, n_active=3, power_mults=(0.78, 0.96, 1.12, 1.28)):
    """Build 4 anisotropic, mutually distinct SPD prior covariances (4, D, D)."""
    Q_global, _ = np.linalg.qr(rng.normal(size=(D, D)))
    priors = np.zeros((4, D, D), dtype=np.float64)
    for a in range(4):
        G = rng.normal(scale=0.10, size=(D, D))
        G = 0.5 * (G - G.T)
        R_small = np.linalg.solve(np.eye(D) + G, np.eye(D) - G)
        U_a = Q_global @ R_small

        eigs = np.full(D, low_var, dtype=np.float64)
        active_start = (a * n_active) % D
        active_idx = [(active_start + j) % D for j in range(n_active)]
        grad = np.geomspace(high_var * 0.45, high_var * 1.65, n_active)
        for idx_pos, val in zip(active_idx, grad):
            eigs[idx_pos] = val
        mid_idx = (active_start + n_active) % D
        eigs[mid_idx] = np.sqrt(high_var * low_var) * 1.1
        eigs *= power_mults[a]
        P_a = (U_a * eigs[None, :]) @ U_a.T
        priors[a] = 0.5 * (P_a + P_a.T)
    return priors


def make_masks(rng, C=8, erase_v1=0.35, erase_v2=0.15, drop_elec_prob=0.15, burst_len=(15, 45)):
    masks = np.ones((4, 3, C, 200), dtype=bool)
    for pat in range(4):
        for c in range(C):
            if rng.random() < 0.12:
                L = int(rng.integers(5, 18))
                s = int(rng.integers(0, 200 - L))
                masks[pat, 0, c, s:s + L] = False
        for c in range(C):
            if rng.random() < drop_elec_prob:
                masks[pat, 1, c, :] = False
            else:
                n_bursts = max(1, int(round(erase_v1 * 200 / np.mean(burst_len))))
                for _ in range(n_bursts):
                    L = int(rng.integers(burst_len[0], burst_len[1] + 1))
                    s = int(rng.integers(0, max(1, 200 - L)))
                    masks[pat, 1, c, s:s + L] = False
        for c in range(C):
            if rng.random() < drop_elec_prob * 0.5:
                masks[pat, 2, c, :] = False
            elif erase_v2 > 0:
                n_bursts = max(1, int(round(erase_v2 * 200 / 25.0)))
                for _ in range(n_bursts):
                    L = int(rng.integers(8, 28))
                    s = int(rng.integers(0, 200 - L))
                    masks[pat, 2, c, s:s + L] = False
        if not masks[pat].any():
            masks[pat, 0, 0, :50] = True
    return masks


def sample_record(rng, spec, process, t_idx, P=30):
    B = spec["B"]
    basis = spec["basis"]
    start = spec["start"]
    duration = spec["duration"]
    jump = spec["jump"]
    prior = spec["prior"]
    gain = spec["gain"]
    delay = spec["delay"]
    mix = spec["mix"]
    artifact = spec["artifact"]
    color = spec["color"]
    rho = spec["rho"]
    sigma = spec["sigma"]
    masks = spec["masks"]
    pattern = spec["pattern"]

    C, K, D = B.shape
    V = len(gain)
    R = artifact.shape[-1]

    a = np.empty(P, dtype=np.int64)
    b = np.empty(P, dtype=np.int64)
    ra = np.empty(P, dtype=np.int64)
    rb = np.empty(P, dtype=np.int64)

    ab0 = int(rng.choice(16, p=start.ravel()))
    a[0], b[0] = divmod(ab0, 4)
    ra[0] = int(rng.choice(5, p=duration[0, a[0], b[0]])) + 1
    rb[0] = int(rng.choice(5, p=duration[1, b[0], a[0]])) + 1

    for p in range(P - 1):
        oa, ob = a[p], b[p]
        if ra[p] > 1:
            a[p + 1] = oa
            ra[p + 1] = ra[p] - 1
        else:
            na = int(rng.choice(4, p=jump[0, oa, ob]))
            a[p + 1] = na
            ra[p + 1] = int(rng.choice(5, p=duration[0, na, ob])) + 1
        if rb[p] > 1:
            b[p + 1] = ob
            rb[p + 1] = rb[p] - 1
        else:
            nb = int(rng.choice(4, p=jump[1, ob, oa]))
            b[p + 1] = nb
            rb[p + 1] = int(rng.choice(5, p=duration[1, nb, oa])) + 1

    # The same neural and artifact coordinates drive both measurement paths.
    import torch
    latched = np.zeros(P,int)
    ages = np.zeros(P,int)
    polarity = np.zeros(P, int)
    states = np.empty((P,16))
    age = 0
    for p in range(P):
        if p == 0:
            polarity[p] = rng.choice(2,p=spec["relay"][a[p],b[p]])
        else:
            polarity[p] = polarity[p-1]
            latched[p] = latched[p-1]
            if min(ra[p-1],rb[p-1])==1:
                key = (a[p-1],b[p-1])
                length = age+1
                load = np.einsum('kij,kj->i',spec['monitor'][key][:length],states[p-length:p])/np.sqrt(length)
                load += np.linalg.cholesky(spec['jitter'][key])@rng.normal(size=2)
                word = load > spec['threshold'][key]
                if rng.random()<.02:
                    word = rng.integers(2,size=2)
                polarity[p] ^= int(word[0])
                latched[p] |= int(word[1])
            if rb[p-1]==1 and rng.random()<spec["flip"][a[p-1],b[p-1],b[p]]:
                polarity[p] ^= 1
        innovation = rng.normal(size=16)
        if p==0 or min(ra[p-1],rb[p-1])==1:
            states[p] = innovation
            age = 0
        else:
            T = spec["drift"][a[p],b[p],age]
            states[p] = T @ states[p-1] + np.linalg.cholesky(np.eye(16)-T@T.T) @ innovation
            age += 1
        ages[p] = age
    s = (np.linalg.cholesky(prior)[a] @ states[:,:12,None])[...,0]
    z = np.einsum("ckd,pd->pck", B, s)
    Y = z @ basis
    eps_true = rng.normal(size=z.shape)
    x = process.q_sample(torch.from_numpy(z[None]),torch.tensor([int(t_idx)]),
                         torch.from_numpy(eps_true[None]))[0].numpy()
    noise = rng.standard_normal((P,V,C,200))*sigma[None,:,:,None]
    noise[...,1:] *= np.sqrt(1-rho**2)[...,None]
    for i in range(1,200):
        noise[...,i] += rho*noise[...,i-1]
    views = np.zeros((P, V, C, 200), dtype=np.float64)
    for p in range(P):
        bp = int(b[p])
        pat = int(pattern[p])
        u = states[p,12:]
        for v in range(V):
            d_bv = int(delay[bp, v])
            shifted = np.zeros((C, 200), dtype=np.float64)
            if d_bv == 0:
                shifted[:] = Y[p]
            elif d_bv > 0:
                if d_bv < 200:
                    shifted[:, d_bv:] = Y[p, :, :200 - d_bv]
            else:
                sh = -d_bv
                if sh < 200:
                    shifted[:, :200 - sh] = Y[p, :, sh:]
            bank = spec['backup'] if latched[p] else mix
            sig_term = gain[v]*spec['settle'][latched[p],bp,ages[p],v]*(bank[bp,v]@shifted)
            art_term = np.einsum("cir,rs,s->ci", artifact[v], color[bp], u)
            raw = (1-2*polarity[p])*sig_term + art_term + noise[p,v]
            valid = masks[pat, v]
            views[p, v] = np.where(valid, raw, 0.0)

    truth = {
        "a": a, "b": b, "ra": ra, "rb": rb,
        "s": s, "z": z, "Y": Y, "eps_true": eps_true, "t": int(t_idx),
    }
    return views, x, truth


def build_regime_spec(rng, regime_idx, P=30):
    C, K, D, V, R = 8, 20, 12, 3, 4

    configs = [
        # 0: Alpha/beta coupled clocks, moderate AR(1) + ocular artifact
        dict(bw=(0.18, 0.27, 0.35, 0.20), sharp=2, hv=175.0, lv=0.25,
             rho_range=(0.55, 0.80), sig_scale=4.22, art_scale=4.5,
             delay_lim=5, mix_rot=0.55, erase=(0.30, 0.15, 0.10), t_range=(620, 638),
             coupling=0.93, short_bias=False, bimodal=False, gain=(1.0, 0.90, 1.40)),
        # 1: Interictal sharp spikes + lead swaps + delays
        dict(bw=(0.24, 0.28, 0.26, 0.22), sharp=3, hv=172.0, lv=0.25,
             rho_range=(0.45, 0.72), sig_scale=4.18, art_scale=4.2,
             delay_lim=8, mix_rot=0.70, erase=(0.32, 0.16, 0.12), t_range=(620, 638),
             coupling=0.93, short_bias=False, bimodal=False, gain=(1.0, 0.85, 0.65)),
        # 2: Heavy temporal erasure + entire electrode drops + strong positive AR(1)
        dict(bw=(0.22, 0.28, 0.30, 0.20), sharp=2, hv=178.0, lv=0.25,
             rho_range=(0.72, 0.88), sig_scale=4.05, art_scale=4.3,
             delay_lim=5, mix_rot=0.55, erase=(0.50, 0.24, 0.20), t_range=(620, 638),
             coupling=0.93, short_bias=False, bimodal=False, gain=(1.0, 0.95, 1.35)),
        # 3: Strong shared rank-4 EOG/EMG artifact
        dict(bw=(0.24, 0.28, 0.28, 0.20), sharp=2, hv=178.0, lv=0.25,
             rho_range=(0.50, 0.75), sig_scale=4.22, art_scale=10.5,
             delay_lim=5, mix_rot=0.60, erase=(0.30, 0.16, 0.10), t_range=(620, 638),
             coupling=0.93, short_bias=False, bimodal=False, gain=(1.0, 0.88, 1.50)),
        # 4: Strong negative AR(1) noise (odd/even gap sign flip) + beta focus
        dict(bw=(0.20, 0.26, 0.30, 0.24), sharp=2, hv=175.0, lv=0.25,
             rho_range=(-0.82, -0.62), sig_scale=15.0, art_scale=4.8,
             delay_lim=6, mix_rot=0.60, erase=(0.34, 0.18, 0.12), t_range=(620, 638),
             coupling=0.93, short_bias=False, bimodal=False, gain=(1.0, 0.92, 0.70)),
        # 5: Large asymmetric delays (positive & negative) + strong amplitude scaling
        dict(bw=(0.22, 0.28, 0.28, 0.22), sharp=2, hv=175.0, lv=0.25,
             rho_range=(0.45, 0.72), sig_scale=4.68, art_scale=4.6,
             delay_lim=14, mix_rot=0.60, erase=(0.30, 0.16, 0.10), t_range=(620, 638),
             coupling=0.93, short_bias=False, bimodal=False, gain=(1.0, 0.90, 1.85)),
        # 6: Simultaneous clock expiry & bimodal durations
        dict(bw=(0.22, 0.26, 0.30, 0.22), sharp=2, hv=172.0, lv=0.25,
             rho_range=(0.52, 0.78), sig_scale=4.10, art_scale=4.6,
             delay_lim=6, mix_rot=0.60, erase=(0.30, 0.16, 0.10), t_range=(620, 638),
             coupling=0.94, short_bias=False, bimodal=True, gain=(1.0, 0.85, 0.60)),
        # 7: Near-singular / bridged lead mixing matrices
        dict(bw=(0.22, 0.28, 0.28, 0.22), sharp=2, hv=178.0, lv=0.25,
             rho_range=(0.50, 0.76), sig_scale=4.15, art_scale=4.5,
             delay_lim=6, mix_rot=0.85, erase=(0.26, 0.14, 0.08), t_range=(616, 634),
             coupling=0.93, short_bias=False, bimodal=False, gain=(1.0, 0.92, 1.45)),
        # 8: Higher diffusion timestep t (noisier target x) + cleaner multi-view sources
        dict(bw=(0.24, 0.26, 0.30, 0.20), sharp=2, hv=178.0, lv=0.25,
             rho_range=(0.55, 0.80), sig_scale=4.22, art_scale=4.8,
             delay_lim=6, mix_rot=0.60, erase=(0.28, 0.14, 0.10), t_range=(640, 658),
             coupling=0.93, short_bias=False, bimodal=False, gain=(1.0, 0.90, 1.50)),
        # 9: Lower diffusion timestep t (higher Noise weight) + noisier sources
        dict(bw=(0.22, 0.28, 0.28, 0.22), sharp=2, hv=172.0, lv=0.25,
             rho_range=(0.50, 0.75), sig_scale=4.25, art_scale=4.6,
             delay_lim=6, mix_rot=0.60, erase=(0.32, 0.16, 0.10), t_range=(606, 622),
             coupling=0.93, short_bias=True, bimodal=False, gain=(1.0, 0.85, 0.65)),
        # 10: Anisotropic burst-suppression / sleep-spindle regimes
        dict(bw=(0.28, 0.24, 0.28, 0.20), sharp=2, hv=195.0, lv=0.21,
             rho_range=(0.52, 0.78), sig_scale=4.35, art_scale=4.6,
             delay_lim=6, mix_rot=0.60, erase=(0.30, 0.16, 0.10), t_range=(620, 638),
             coupling=0.93, short_bias=False, bimodal=False, gain=(1.0, 0.90, 1.35)),
        # 11: Full compound stress (mixed-sign AR(1), electrode drops, strong artifact, delays, coupled clocks)
        dict(bw=(0.22, 0.26, 0.28, 0.24), sharp=2, hv=175.0, lv=0.25,
             rho_range=(-0.82, 0.85), sig_scale=4.60, art_scale=7.5,
             delay_lim=10, mix_rot=0.70, erase=(0.38, 0.20, 0.14), t_range=(620, 638),
             coupling=0.94, short_bias=False, bimodal=True, gain=(1.0, 0.88, 1.60)),
    ]
    cfg = configs[regime_idx]
    basis = make_eeg_basis(rng, K=K, band_weights=cfg["bw"], sharp_count=cfg["sharp"])
    from model import PCAEmbedder
    # Independent calibration bank of 8 nonoverlapping seconds.
    bank = (rng.normal(size=(64,K)) @ basis).reshape(8,8,200).transpose(1,0,2).reshape(8,-1)
    _, cal, _ = PCAEmbedder(200,512,K).pca_encoder(bank)
    basis = cal.components_.copy()
    B = make_zero_sum_B(rng, C=C, K=K, D=D)
    start, duration, jump = make_coupled_hsmm(
        rng, coupling_strength=cfg["coupling"],
        short_bias=cfg["short_bias"], bimodal=cfg["bimodal"]
    )
    prior = make_priors(rng, D=D, high_var=cfg["hv"], low_var=cfg["lv"], n_active=3)
    gain = np.array(cfg["gain"], dtype=np.float64) * rng.uniform(0.95, 1.05, size=V)

    dl = cfg["delay_lim"]
    delay = rng.integers(-dl, dl + 1, size=(4, V)).astype(np.int64)
    if regime_idx != 5:
        delay[:, 0] = rng.integers(-max(1, dl // 2), max(1, dl // 2) + 1, size=4)

    mix = np.zeros((4, V, C, C), dtype=np.float64)
    for b in range(4):
        perm = np.roll(np.eye(C), shift=b * 2, axis=1)
        for v in range(V):
            M_rand = rng.normal(scale=cfg["mix_rot"] / np.sqrt(C), size=(C, C))
            M = 0.82 * perm + M_rand
            if regime_idx == 7:
                M[0] = 0.85 * M[1] + 0.25 * rng.normal(size=C)
            rn = np.linalg.norm(M, axis=1, keepdims=True)
            mix[b, v] = M / np.maximum(rn, 0.25)

    artifact = np.zeros((V, C, 200, R), dtype=np.float64)
    tt = np.arange(200, dtype=np.float64) / 200.0
    for r_idx in range(R):
        f_art = rng.uniform(1.5, 22.0)
        ph = rng.uniform(0.0, 2.0 * np.pi)
        wave = np.sin(2.0 * np.pi * f_art * tt + ph) * np.exp(-0.5 * ((tt - rng.uniform(0.2, 0.8)) / 0.45) ** 2)
        wave /= max(np.std(wave), 1e-6)
        for v in range(V):
            spat = rng.normal(size=C)
            spat /= max(np.linalg.norm(spat), 1e-6)
            artifact[v, :, :, r_idx] = spat[:, None] * wave[None, :] * cfg["art_scale"]

    color = np.zeros((4, R, R), dtype=np.float64)
    for b in range(4):
        C_b = rng.normal(scale=0.65, size=(R, R)) + 0.70 * np.eye(R)
        C_b *= (0.65 + 0.35 * b)
        color[b] = C_b

    r_lo, r_hi = cfg["rho_range"]
    if regime_idx == 11:
        signs = rng.choice([-1.0, 1.0], size=(V, C))
        rho = signs * rng.uniform(0.62, 0.82, size=(V, C))
        sigma = cfg["sig_scale"] * rng.uniform(0.85, 1.15, size=(V, C))
        sigma = np.where(rho < 0, sigma * 3.1, sigma)
    else:
        rho = rng.uniform(r_lo, r_hi, size=(V, C))
        sigma = cfg["sig_scale"] * rng.uniform(0.85, 1.15, size=(V, C))
    sigma[2] *= np.sqrt(abs(gain[2]))

    masks = make_masks(rng, C=C, erase_v1=cfg["erase"][0], erase_v2=cfg["erase"][1],
                       drop_elec_prob=cfg["erase"][2])
    pattern = rng.integers(0, 4, size=P).astype(np.int64)
    t_idx = int(rng.integers(cfg["t_range"][0], cfg["t_range"][1] + 1))

    # Randomly permute state labels so index order carries no hidden information
    pa = rng.permutation(4)
    pb = rng.permutation(4)
    start = start[np.ix_(pa, pb)]
    prior = prior[pa]
    delay = delay[pb]
    mix = mix[pb]
    color = color[pb]
    dur_new = np.empty_like(duration)
    dur_new[0] = duration[0][np.ix_(pa, pb)]
    dur_new[1] = duration[1][np.ix_(pb, pa)]
    jump_new = np.empty_like(jump)
    jump_new[0] = jump[0][np.ix_(pa, pb, pa)]
    jump_new[1] = jump[1][np.ix_(pb, pa, pb)]

    spec = {
        "B": B,
        "basis": basis,
        "start": start,
        "prior": prior,
        "duration": dur_new,
        "jump": jump_new,
        "gain": gain,
        "delay": delay,
        "mix": mix,
        "artifact": artifact,
        "color": color,
        "rho": rho,
        "sigma": sigma,
        "masks": masks,
        "pattern": pattern,
    }
    # Prolonged activity and intermittent amplifier outages.
    long = np.array([.003,.007,.020,.08,.89])
    spec["duration"] = .105*spec["duration"]+.895*long
    masks[3] = False
    pattern[:] = rng.integers(0,3,size=P)
    for i in range(2,P,5):
        pattern[i:i+2] = 3
    # Rotation in standardized burst/motion coordinates. Each new age
    # has different damping, coupling and phase advance.
    A = rng.normal(size=(4,4,4,16,16))
    rot = np.linalg.qr(A)[0]
    decay = rng.uniform(.995,.999,size=(4,4,4,1,16))
    spec["drift"] = rot*decay
    spec["sigma"] *= .64
    f = rng.uniform(.02,.12,(4,4,4))
    spec["flip"] = np.where(rng.random((4,4,4))<.35,1-f,f)
    e = rng.uniform(.15,.85,(4,4))
    spec["relay"] = np.stack([e,1-e],axis=2)
    backup = rng.normal(size=mix.shape)
    backup /= np.linalg.norm(backup,axis=-1,keepdims=True)
    load = rng.normal(size=(4,4,5,2,16))
    load[...,12:] *= 1.45
    load /= np.linalg.norm(load,axis=-1,keepdims=True)
    jitter = np.tile(np.eye(2),(4,4,1,1))
    jitter[:,:,0,1] = jitter[:,:,1,0] = rng.uniform(-.65,.65,(4,4))
    trip = rng.uniform([-.35,.75],[.35,1.45],size=(4,4,2))
    # Switched-bank recovery, asynchronous range selection across branches.
    settle = rng.uniform(.8,1.2,size=(2,4,5,3))
    settle *= np.array([.32,.62,1.08,1.32,1.42])[None,None,:,None]
    spec.update(backup=backup,monitor=load,jitter=.14*jitter,threshold=trip,settle=settle)
    spec['prior'] += 5*np.eye(12)
    return spec, t_idx + 34


def scored(rng,regime,j):
    # Balanced acquisition strata within each monitor program.
    spec,t = build_regime_spec(rng,j%12)
    probe = spec['monitor']
    if regime==0:
        spec['threshold'][...,1] -= 1.22
    if regime==1:
        spec['threshold'][...,1] += .68
    if regime in (2,3):
        sign = 1 if regime==2 else -1
        probe[...,1,:] = .6*probe[...,1,:] + sign*.8*probe[...,0,:]
        spec['jitter'][...,0,1] = spec['jitter'][...,1,0] = sign*.10
        spec['threshold'][...,1] -= .3
    return spec,t-42


def decode_volts(z, basis):
    """Inverse using calibrated components with fixed amplitude and intercept."""
    from sklearn.decomposition import IncrementalPCA
    from sklearn.preprocessing import StandardScaler
    from model import PCAEmbedder
    P,C,K = z.shape
    pca = IncrementalPCA(n_components=K)
    pca.components_ = basis
    pca.mean_ = np.zeros(200)
    scaler = StandardScaler()
    scaler.mean_ = np.zeros(P*C)
    scaler.scale_ = np.full(P*C,10.)
    eeg = PCAEmbedder(200,512,K).inv_pca_decoder(
        z.reshape(P*C,K),pca,scaler,200*P,C)
    return eeg.reshape(C,P,200).transpose(1,0,2)


def score_record(spec, truth, Z, eps, S, L, H):
    """Compute the five per-record quantities from pre-reversed Z and outputs."""
    B = spec["B"]
    basis = spec["basis"]
    P, C, K = Z.shape
    D = B.shape[-1]
    F = B.reshape(C * K, D)
    m = Z.reshape(P, C * K) @ F
    W = decode_volts(Z,basis)
    W_true = decode_volts(truth["z"],basis)

    voltage = float(np.mean((W - W_true) ** 2))
    dW = W[:, :, 1:] - W[:, :, :-1]
    dY = W_true[:, :, 1:] - W_true[:, :, :-1]
    detail = float(np.mean((dW - dY) ** 2))
    gap = float(np.mean((W[spec["pattern"]==3] - W_true[spec["pattern"]==3]) ** 2))

    FW = np.fft.rfft(W, axis=-1)
    FY = np.fft.rfft(W_true, axis=-1)
    PW = (FW.real ** 2 + FW.imag ** 2) / 20000.0
    PY = (FY.real ** 2 + FY.imag ** 2) / 20000.0
    spec_diffs = []
    for lo, hi in BANDS:
        bw_w = np.sum(PW[:, :, lo:hi], axis=-1)
        bw_y = np.sum(PY[:, :, lo:hi], axis=-1)
        spec_diffs.append((np.log1p(bw_w) - np.log1p(bw_y)) ** 2)
    spectrum = float(np.mean(spec_diffs))

    s_true = truth["s"]
    unc_sum = 0.0
    for p in range(P - 1):
        G = np.block([[S[p], L[p]], [L[p].T, S[p + 1]]])
        evals, evecs = np.linalg.eigh(G, UPLO="L")
        diff_pair = np.concatenate([m[p] - s_true[p], m[p + 1] - s_true[p + 1]])
        e = evecs.T @ diff_pair
        w = np.sqrt(evals + 0.01)
        unc_sum += float(np.mean(w + (e * e + 0.01) / w))
    uncertainty = unc_sum / (P - 1)

    return {
        "voltage": voltage,
        "detail": detail,
        "gap": gap,
        "spectrum": spectrum,
        "uncertainty": uncertainty,
    }
