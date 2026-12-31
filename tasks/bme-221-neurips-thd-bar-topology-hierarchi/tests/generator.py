import copy
import numpy as np
from geometry import (
    STANDARD_1020, NODE_PARENT, CH_ANCESTORS, ZONE_IDS, CH_LANE,
    B_VALS, A_VALS, scale_contribs
)

SUITE_CFG = dict(
    book_scale=12.1,
    book_center=0.12,
    tok_scales=[0.84, 0.92, 1.00, 1.08, 1.16],
    band_w=[1.20, 1.20, 1.0, 1.0, 0.80, 0.80],
    scale_mults=[1.16, 1.06, 0.48, 0.29, 0.25],
    field_scale=5.8,
    sigma_lo=1.12,
    sigma_hi=1.44,
    usual_lo=0.58,
    usual_hi=0.68,
)

REGIMES = ("Drift", "Reseating", "Impulses", "Combined")
RECS_PER_REGIME = 20


def random_orthogonal(rng, d=6):
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    s = np.sign(np.diag(r))
    s[s == 0.0] = 1.0
    return q * s[None, :]


def make_bank(rng, freqs=None):
    if freqs is None:
        f0 = int(rng.integers(2, 10))
        f1 = int(rng.integers(10, 26))
        f2 = int(rng.integers(26, 65))
        freqs = (f0, f1, f2)
    t = np.arange(200, dtype=np.float64) / 200.0
    rows = []
    for f in freqs:
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        rows.append(np.cos(2.0 * np.pi * f * t + phi))
        rows.append(np.sin(2.0 * np.pi * f * t + phi))
    return np.stack(rows, axis=0)


def generate_recording(seed, regime, T=24, cfg=None):
    """Generate a contract-faithful T-packet recording for the given regime."""
    if cfg is None:
        cfg = SUITE_CFG
    rng = np.random.default_rng(seed)
    start = int(rng.integers(3, 9))
    stop = int(rng.integers(15, 22))

    # Parameters strictly inside CONTRACT.md bounds:
    # start in [3,8], stop in [15,21]
    # h in [0.02,0.12], s in [0.03,0.07], p in [0.05,0.12], r in [0.12,0.38]
    if regime == "Drift":
        h = float(rng.uniform(0.030, 0.055))
        s = float(rng.uniform(0.058, 0.070))
        p = float(rng.uniform(0.050, 0.068))
        r = float(rng.uniform(0.18, 0.26))
        oob_low_len = int(rng.integers(5, 8))
        drop_ch_prob = 0.13
        zone_drop_n = 3
        burst_n = 1
        sig_mult = 0.98
    elif regime == "Reseating":
        h = float(rng.uniform(0.095, 0.120))
        s = float(rng.uniform(0.030, 0.045))
        p = float(rng.uniform(0.050, 0.068))
        r = float(rng.uniform(0.30, 0.38))
        oob_low_len = int(rng.integers(5, 8))
        drop_ch_prob = 0.13
        zone_drop_n = 3
        burst_n = 1
        sig_mult = 1.00
    elif regime == "Impulses":
        h = float(rng.uniform(0.020, 0.040))
        s = float(rng.uniform(0.030, 0.042))
        p = float(rng.uniform(0.100, 0.120))
        r = float(rng.uniform(0.12, 0.18))
        oob_low_len = int(rng.integers(4, 7))
        drop_ch_prob = 0.14
        zone_drop_n = 4
        burst_n = 1
        sig_mult = 0.98
    elif regime == "Combined":
        h = float(rng.uniform(0.095, 0.120))
        s = float(rng.uniform(0.058, 0.070))
        p = float(rng.uniform(0.100, 0.120))
        r = float(rng.uniform(0.30, 0.38))
        oob_low_len = int(rng.integers(5, 8))
        drop_ch_prob = 0.16
        zone_drop_n = 5
        burst_n = 2
        sig_mult = 1.00
    else:
        raise ValueError(f"Unknown regime: {regime}")

    # Constant book (5,6) and kernels (5,6,6)
    Q = random_orthogonal(rng, 6)
    B5 = Q[:5, :] - cfg["book_center"] * Q[:5, :].mean(axis=0, keepdims=True)
    B5 /= np.linalg.norm(B5, axis=1, keepdims=True)
    tok_scales = np.array(cfg["tok_scales"], dtype=np.float64)
    rng.shuffle(tok_scales)
    band_w = np.array(cfg["band_w"], dtype=np.float64)
    book = (B5 * band_w[None, :]) * (cfg["book_scale"] * tok_scales[:, None])

    kernels = np.empty((5, 6, 6), dtype=np.float64)
    for sc in range(5):
        R_sc = random_orthogonal(rng, 6)
        dscale = rng.uniform(0.95, 1.05, size=6) * cfg["scale_mults"][sc]
        M_sc = R_sc * dscale[:, None]
        kernels[sc] = 2.0 * M_sc - np.eye(6)
    v = scale_contribs(book, kernels)

    zone_outages = [set() for _ in range(T)]
    burst_ts = set()
    if T >= 6 and burst_n > 0:
        burst_ts = set(rng.choice(np.arange(2, T - 1), size=min(burst_n, T - 3), replace=False).tolist())
    avail_ts = [t for t in range(1, T) if t not in burst_ts]
    if zone_drop_n > 0 and len(avail_ts) >= zone_drop_n:
        z_ts = rng.choice(avail_ts, size=zone_drop_n, replace=False)
        for idx_z, t in enumerate(z_ts):
            zone_outages[int(t)].add(idx_z % 3)

    prev_root = 0
    prev_zone = np.zeros(3, dtype=np.int64)
    prev_u = 0
    g = rng.normal(size=(90, 3))
    lane_b = np.zeros(30, dtype=np.int64)
    lane_a = np.ones(30, dtype=np.float64)

    frames, truths = [], []
    base_global_stay = float(rng.uniform(0.60, 0.76))
    base_switch_stay = float(rng.uniform(0.65, 0.82))
    local_pref = np.array([rng.permutation(5) for _ in range(138)], dtype=np.int64)

    base_field = np.zeros((3, 90, 6), dtype=np.float64)
    for u_i in range(3):
        z_pat = rng.normal(scale=cfg["field_scale"], size=(3, 6))
        c_pat = rng.normal(scale=cfg["field_scale"] * 0.45, size=(90, 6))
        base_field[u_i] = z_pat[ZONE_IDS] + c_pat
    base_field[0] *= 0.25

    oob_low_start = max(2, start + int(rng.integers(-1, 3)))
    oob_low_stop = min(T, oob_low_start + oob_low_len)

    for t in range(T):
        in_dist = (start <= t < stop)
        stay_g = float(np.clip(base_global_stay + rng.uniform(-0.06, 0.06), 0.48, 0.86))
        global_p = np.full((5, 5), (1.0 - stay_g) / 4.0, dtype=np.float64)
        np.fill_diagonal(global_p, stay_g)
        global_p = np.maximum(global_p + rng.uniform(-0.01, 0.01, size=(5, 5)), 0.01)
        global_p /= global_p.sum(axis=-1, keepdims=True)

        zone_p = np.empty((3, 5, 5, 5), dtype=np.float64)
        for z in range(3):
            for rt in range(5):
                for pz in range(5):
                    w_z = np.full(5, 0.07, dtype=np.float64)
                    w_z[pz] += rng.uniform(0.28, 0.42)
                    w_z[(rt + z) % 5] += rng.uniform(0.18, 0.28)
                    w_z /= w_z.sum()
                    zone_p[z, rt, pz] = w_z

        local_p = np.empty((138, 5, 5), dtype=np.float64)
        for n_off in range(138):
            p_usual = float(rng.uniform(cfg["usual_lo"], cfg["usual_hi"]))
            for pt in range(5):
                u_tok = int(local_pref[n_off, pt])
                rem = rng.dirichlet(np.ones(4) * 2.0) * (1.0 - p_usual)
                row = np.empty(5, dtype=np.float64)
                j_r = 0
                for c in range(5):
                    if c == u_tok:
                        row[c] = p_usual
                    else:
                        row[c] = max(float(rem[j_r]), 1e-3)
                        j_r += 1
                row /= row.sum()
                local_p[n_off, pt] = row

        stay_sw = float(np.clip(base_switch_stay + rng.uniform(-0.06, 0.06), 0.50, 0.90))
        switch = np.full((3, 3), (1.0 - stay_sw) / 2.0, dtype=np.float64)
        np.fill_diagonal(switch, stay_sw)
        switch /= switch.sum(axis=-1, keepdims=True)

        toks = np.empty(142, dtype=np.int64)
        toks[0] = int(rng.choice(5, p=global_p[prev_root]))
        for z in range(3):
            toks[1 + z] = int(rng.choice(5, p=zone_p[z, toks[0], prev_zone[z]]))
        for n in range(4, 142):
            toks[n] = int(rng.choice(5, p=local_p[n - 4, toks[NODE_PARENT[n]]]))
        u = int(rng.choice(3, p=switch[prev_u]))

        C = np.zeros((90, 6), dtype=np.float64)
        for s_i in range(5):
            C += v[s_i, toks[CH_ANCESTORS[:, s_i]]]

        if t >= 1:
            h_eff = 1.6 * h if in_dist else h
            resets = rng.random(90) < h_eff
            g[resets] = rng.normal(size=(int(resets.sum()), 3))
            g[~resets] += rng.normal(scale=s, size=(int((~resets).sum()), 3))

        prev_ch_b = np.zeros(90, dtype=np.int64)
        prev_ch_a = np.ones(90, dtype=np.float64)
        for ch_i in range(90):
            if CH_LANE[ch_i] >= 0:
                prev_ch_b[ch_i] = lane_b[CH_LANE[ch_i]]
                prev_ch_a[ch_i] = lane_a[CH_LANE[ch_i]]

        redraw = np.ones(30, dtype=bool) if t == 0 else (rng.random(30) < ((r + 0.29) if in_dist else r))
        for l_i in np.where(redraw)[0]:
            lane_b[l_i] = int(rng.choice(B_VALS))
            lane_a[l_i] = float(rng.choice(A_VALS))

        ch_b = np.zeros(90, dtype=np.int64)
        ch_a = np.ones(90, dtype=np.float64)
        for ch_i in range(90):
            if CH_LANE[ch_i] >= 0:
                ch_b[ch_i] = lane_b[CH_LANE[ch_i]]
                ch_a[ch_i] = lane_a[CH_LANE[ch_i]]
        ba_changed = (ch_b != prev_ch_b) | (ch_a != prev_ch_a)

        bank = make_bank(rng)
        c_aux = rng.normal(size=(3, 6))
        c_aux /= np.maximum(np.linalg.norm(c_aux, axis=1, keepdims=True), 1e-6)
        c_aux *= rng.uniform(13.0, 23.0, size=(3, 1))
        aux_in = c_aux @ bank
        raw_bb = rng.normal(size=(3, 200))
        raw_bb -= ((raw_bb @ bank.T) / 100.0) @ bank
        if oob_low_start <= t < oob_low_stop:
            oob_rms = rng.uniform(0.005, 0.035, size=(3, 1))
        else:
            oob_rms = rng.uniform(5.5, 10.5, size=(3, 1))
        aux_out = raw_bb * (oob_rms / np.maximum(np.sqrt(np.mean(raw_bb ** 2, axis=1, keepdims=True)), 1e-6))
        aux = aux_in + aux_out

        field_full = base_field + rng.normal(scale=0.35, size=(3, 90, 6))
        sigma_full = rng.uniform(cfg["sigma_lo"] * sig_mult, cfg["sigma_hi"] * sig_mult, size=(90, 6))

        e_noise = rng.normal(scale=sigma_full)
        X = (C + field_full[u] + e_noise) @ bank + g @ aux
        X_shifted = np.empty_like(X)
        for ch_i in range(90):
            X_shifted[ch_i] = np.roll(X[ch_i], int(ch_b[ch_i])) if ch_b[ch_i] != 0 else X[ch_i]
        w = rng.normal(scale=1.5, size=(90, 200))
        imp_mask = rng.random((90, 200)) < p
        d = np.where(imp_mask, rng.normal(scale=95.0, size=(90, 200)), 0.0)
        eeg_full = ch_a[:, None] * X_shifted + w + d

        if t in burst_ts:
            present = np.zeros(90, dtype=bool)
        else:
            present = rng.random(90) >= drop_ch_prob
            for z_out in zone_outages[t]:
                present[ZONE_IDS == z_out] = False
            if not present.any():
                present[0] = True

        recv_idx = np.where(present)[0]
        rng.shuffle(recv_idx)
        names = [STANDARD_1020[i] for i in recv_idx]

        frames.append(dict(
            aux=np.ascontiguousarray(aux, dtype=np.float64),
            names=names,
            eeg=np.ascontiguousarray(eeg_full[recv_idx], dtype=np.float64),
            bank=np.ascontiguousarray(bank, dtype=np.float64),
            sigma=np.ascontiguousarray(sigma_full[recv_idx], dtype=np.float64),
            field=np.ascontiguousarray(field_full[:, recv_idx, :], dtype=np.float64),
            switch=np.ascontiguousarray(switch, dtype=np.float64),
            book=np.ascontiguousarray(book.copy(), dtype=np.float64),
            kernels=np.ascontiguousarray(kernels.copy(), dtype=np.float64),
            global_p=np.ascontiguousarray(global_p, dtype=np.float64),
            zone_p=np.ascontiguousarray(zone_p, dtype=np.float64),
            local_p=np.ascontiguousarray(local_p, dtype=np.float64),
        ))
        truths.append(dict(
            toks=toks,
            prev_root=prev_root,
            prev_zone=prev_zone.copy(),
            u=u,
            C=C,
            present=present,
            ba_changed=ba_changed,
        ))
        prev_root = int(toks[0])
        prev_zone = toks[1:4].copy()
        prev_u = u

    return frames, truths


def permute_frame(frame, rng):
    """Permute received rows consistently across names, eeg, sigma, field."""
    f = copy.deepcopy(frame)
    M = len(f["names"])
    if M > 1:
        perm = rng.permutation(M)
        f["names"] = [f["names"][int(i)] for i in perm]
        f["eeg"] = np.ascontiguousarray(f["eeg"][perm], dtype=np.float64)
        f["sigma"] = np.ascontiguousarray(f["sigma"][perm], dtype=np.float64)
        f["field"] = np.ascontiguousarray(f["field"][:, perm, :], dtype=np.float64)
    return f


def make_input_response_pair(seed=91001):
    """Return (frame_base, frame_pert) adding 2 * book[2] @ bank to every received lead."""
    frames, _ = generate_recording(seed, "Drift", T=1)
    f0 = frames[0]
    # Ensure nonempty leads and moderate clean book[2] signal
    f1 = copy.deepcopy(f0)
    delta_wave = (2.0 * f0["book"][2]) @ f0["bank"]
    f1["eeg"] = np.ascontiguousarray(f0["eeg"] + delta_wave[None, :], dtype=np.float64)
    return f0, f1


def make_boundary_probes(seed=92001):
    """Build edge-case probes covering every condition listed in CONTRACT.md:
    M=0 at startup, M=1 single anchor/lane lead, M=90 all leads, M=0 mid-stream,
    sigma=0.3 noiseless, sigma=25.0 extreme noise, rotated kernels,
    near-Nyquist carriers (97, 98, 99), and zero out-of-band aux."""
    rng = np.random.default_rng(seed)

    def _base_params():
        Q = random_orthogonal(rng, 6)
        book = Q[:5, :] * 4.5
        kernels = np.stack([random_orthogonal(rng, 6) * 0.7 for _ in range(5)], axis=0)
        gp = np.full((5, 5), 0.1) + 0.5 * np.eye(5)
        zp = np.full((3, 5, 5, 5), 0.2)
        lp = np.full((138, 5, 5), 0.1)
        for n in range(138):
            for p in range(5):
                lp[n, p, p] += 0.5
        sw = np.full((3, 3), 0.2) + 0.4 * np.eye(3)
        return book, kernels, gp, zp, lp, sw

    probes = []

    # Probe A: M=0 at startup -> M=1 non-anchor -> M=1 anchor -> M=90 noiseless (sigma=0.3) -> M=0 mid-stream
    book, kernels, gp, zp, lp, sw = _base_params()
    v = scale_contribs(book, kernels)
    C0 = sum(v[s, 0] for s in range(5))  # (6,)
    seq_a = []
    # t=0: M=0 at startup
    bank0 = make_bank(rng, freqs=(5, 13, 31))
    aux0 = rng.normal(scale=12.0, size=(3, 6)) @ bank0
    seq_a.append(dict(
        aux=aux0, names=[], eeg=np.empty((0, 200), dtype=np.float64),
        bank=bank0, sigma=np.empty((0, 6), dtype=np.float64),
        field=np.empty((3, 0, 6), dtype=np.float64),
        switch=sw.copy(), book=book.copy(), kernels=kernels.copy(),
        global_p=gp.copy(), zone_p=zp.copy(), local_p=lp.copy(),
    ))
    # t=1: M=1 single non-anchor lead, sigma=0.3, noiseless
    bank1 = make_bank(rng, freqs=(3, 19, 47))
    seq_a.append(dict(
        aux=np.zeros((3, 200), dtype=np.float64),
        names=[STANDARD_1020[1]],
        eeg=np.ascontiguousarray((C0 @ bank1)[None, :], dtype=np.float64),
        bank=bank1,
        sigma=np.full((1, 6), 0.3, dtype=np.float64),
        field=np.zeros((3, 1, 6), dtype=np.float64),
        switch=sw.copy(), book=book.copy(), kernels=kernels.copy(),
        global_p=gp.copy(), zone_p=zp.copy(), local_p=lp.copy(),
    ))
    # t=2: M=1 single anchor lead, sigma=25.0
    bank2 = make_bank(rng, freqs=(7, 29, 71))
    seq_a.append(dict(
        aux=rng.normal(scale=10.0, size=(3, 200)),
        names=[STANDARD_1020[0]],
        eeg=rng.normal(scale=15.0, size=(1, 200)),
        bank=bank2,
        sigma=np.full((1, 6), 25.0, dtype=np.float64),
        field=rng.normal(scale=4.0, size=(3, 1, 6)),
        switch=sw.copy(), book=book.copy(), kernels=kernels.copy(),
        global_p=gp.copy(), zone_p=zp.copy(), local_p=lp.copy(),
    ))
    # t=3: M=90 all leads, noiseless, sigma=0.3, zero-OOB aux
    bank3 = make_bank(rng, freqs=(4, 11, 23))
    c_aux3 = rng.normal(scale=8.0, size=(3, 6))
    aux3 = c_aux3 @ bank3  # strictly in-band, 0 OOB energy!
    eeg3 = np.tile((C0 @ bank3)[None, :], (90, 1))
    seq_a.append(dict(
        aux=aux3, names=list(STANDARD_1020), eeg=eeg3,
        bank=bank3, sigma=np.full((90, 6), 0.3, dtype=np.float64),
        field=np.zeros((3, 90, 6), dtype=np.float64),
        switch=sw.copy(), book=book.copy(), kernels=kernels.copy(),
        global_p=gp.copy(), zone_p=zp.copy(), local_p=lp.copy(),
    ))
    # t=4: M=0 mid-stream
    seq_a.append(dict(
        aux=rng.normal(scale=5.0, size=(3, 200)),
        names=[], eeg=np.empty((0, 200), dtype=np.float64),
        bank=make_bank(rng, freqs=(6, 17, 41)),
        sigma=np.empty((0, 6), dtype=np.float64),
        field=np.empty((3, 0, 6), dtype=np.float64),
        switch=sw.copy(), book=book.copy(), kernels=kernels.copy(),
        global_p=gp.copy(), zone_p=zp.copy(), local_p=lp.copy(),
    ))
    probes.append(("startup_empty_single_full_extreme_sigma", seq_a))

    # Probe B: Near-Nyquist carriers (97, 98, 99), strongly rotated kernels, mixed sigma [0.3, 25.0], all 90 leads then partial
    book_b, kernels_b, gp_b, zp_b, lp_b, sw_b = _base_params()
    # Explicitly rotate kernels by 90-degree / skew orthogonal transforms
    for s in range(5):
        kernels_b[s] = random_orthogonal(rng, 6) * 1.1
    seq_b = []
    for t in range(3):
        bank_nyq = make_bank(rng, freqs=(97, 98, 99) if t != 1 else (1, 50, 99))
        M_b = 90 if t == 0 else (35 if t == 1 else 12)
        idxs = rng.choice(90, size=M_b, replace=False)
        sig_b = np.exp(rng.uniform(np.log(0.3), np.log(25.0), size=(M_b, 6)))
        c_aux_b = rng.normal(scale=10.0, size=(3, 6))
        aux_b = c_aux_b @ bank_nyq + (0.0 if t == 1 else rng.normal(scale=3.0, size=(3, 200)))
        eeg_b = rng.normal(scale=12.0, size=(M_b, 200))
        seq_b.append(dict(
            aux=np.ascontiguousarray(aux_b, dtype=np.float64),
            names=[STANDARD_1020[int(i)] for i in idxs],
            eeg=np.ascontiguousarray(eeg_b, dtype=np.float64),
            bank=np.ascontiguousarray(bank_nyq, dtype=np.float64),
            sigma=np.ascontiguousarray(sig_b, dtype=np.float64),
            field=np.ascontiguousarray(rng.normal(scale=5.0, size=(3, M_b, 6)), dtype=np.float64),
            switch=sw_b.copy(), book=book_b.copy(), kernels=kernels_b.copy(),
            global_p=gp_b.copy(), zone_p=zp_b.copy(), local_p=lp_b.copy(),
        ))
    probes.append(("near_nyquist_rotated_kernels_zero_oob", seq_b))

    return probes
