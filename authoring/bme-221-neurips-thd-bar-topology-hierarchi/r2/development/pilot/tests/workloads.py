"""Deterministic hidden workload and adversarial probe generator."""

import numpy as np
from ref_model import (
    STANDARD_1020,
    PARENTS,
    ELEC_ANC,
    ZONE_CHANS,
    compute_contribs,
)

CEILINGS = {
    "Pooled":    {"W": 18.46, "L": 2.07,  "A": 8.22, "I": 0.55,  "F": 0.218, "O": 0.425},
    "Drift":     {"W": 17.55, "L": 2.10,  "A": 8.30, "I": 0.56,  "F": 0.227, "O": 0.38},
    "Reseating": {"W": 17.65, "L": 2.145, "A": 8.35, "I": 0.566, "F": 0.217, "O": 0.38},
    "Impulses":  {"W": 16.60, "L": 1.96,  "A": 7.57, "I": 0.524, "F": 0.198, "O": 0.498},
    "Combined":  {"W": 22.88, "L": 2.21,  "A": 8.86, "I": 0.598, "F": 0.253, "O": 0.45},
}

REGIMES = ("Drift", "Reseating", "Impulses", "Combined")
RECORDINGS_PER_REGIME = 16
PACKETS_PER_RECORDING = 24

SCORED_PARAMS = {
    "book_norm": (10.5, 13.0),
    "book_mean": 7.2,
    "scale_gains": [1.35, 1.24, 0.96, 0.37, 0.30],
    "field_scale": 4.5,
    "sigma_range": (1.26, 2.08),
    "global_stay": {
        "Drift": (0.66, 0.76),
        "Reseating": (0.66, 0.76),
        "Impulses": (0.56, 0.68),
        "Combined": (0.62, 0.72),
    },
    "zone_stay": {
        "Drift": (0.74, 0.80),
        "Reseating": (0.74, 0.80),
        "Impulses": (0.67, 0.75),
        "Combined": (0.70, 0.78),
    },
    "zone_root": {
        "Drift": (0.07, 0.13),
        "Reseating": (0.07, 0.13),
        "Impulses": (0.09, 0.15),
        "Combined": (0.08, 0.14),
    },
    "zone_bg": {
        "Drift": 0.021,
        "Reseating": 0.021,
        "Impulses": 0.028,
        "Combined": 0.024,
    },
    "local_main_coarse": (0.52, 0.62),
    "local_main_fine": (0.50, 0.60),
    "h_range": {
        "Drift": (0.02, 0.035),
        "Reseating": (0.095, 0.12),
        "Impulses": (0.02, 0.035),
        "Combined": (0.09, 0.12),
    },
    "s_range": {
        "Drift": (0.058, 0.07),
        "Reseating": (0.03, 0.042),
        "Impulses": (0.03, 0.042),
        "Combined": (0.058, 0.07),
    },
    "p_range": {
        "Drift": (0.05, 0.065),
        "Reseating": (0.05, 0.065),
        "Impulses": (0.105, 0.12),
        "Combined": (0.095, 0.12),
    },
    "low_oob_count": {
        "Drift": 14,
        "Reseating": 12,
        "Impulses": 10,
        "Combined": 14,
    },
    "iso_drop_rate": {
        "Drift": 0.10,
        "Reseating": 0.10,
        "Impulses": 0.06,
        "Combined": 0.12,
    },
}


def make_bank(rng, freqs=None):
    if freqs is None:
        f0 = int(rng.integers(3, 8))
        f1 = int(rng.integers(8, 16))
        f2 = int(rng.integers(18, 45))
        freqs = (f0, f1, f2)
    t = np.arange(200, dtype=np.float64) / 200.0
    rows = []
    for f in freqs:
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        ang = 2.0 * np.pi * f * t + phi
        rows.append(np.cos(ang))
        rows.append(np.sin(ang))
    return np.stack(rows, axis=0)


def _make_zone_p(rng, stay_range, root_range, bg):
    zp = np.zeros((3, 5, 5, 5), dtype=np.float64)
    for k in range(3):
        perm = rng.permutation(5)
        stay = float(rng.uniform(*stay_range))
        rpull = float(rng.uniform(*root_range))
        for r in range(5):
            r_tgt = int(perm[r])
            for pz in range(5):
                row = np.full(5, bg, dtype=np.float64)
                row[pz] += stay
                row[r_tgt] += rpull
                row *= rng.uniform(0.93, 1.07, size=5)
                row /= row.sum()
                zp[k, r, pz] = row
    return zp


def _make_local_p(rng, main_coarse, main_fine):
    lp = np.zeros((138, 5, 5), dtype=np.float64)
    for idx in range(138):
        v = idx + 4
        mr = main_coarse if v < 16 else main_fine
        for par in range(5):
            mp = float(rng.uniform(*mr))
            row = np.full(5, (1.0 - mp) / 4.0, dtype=np.float64)
            usual = (par + (idx % 5)) % 5 if rng.random() < 0.4 else par
            row[usual] = mp
            alt = (usual + 1 + int(rng.integers(0, 4))) % 5
            shift = min(0.05, row[alt] * 0.55)
            row[alt] += shift
            for j in range(5):
                if j != usual and j != alt:
                    row[j] = max(0.01, row[j] - shift / 3.0)
            row /= row.sum()
            if int(np.argmax(row)) != usual:
                row[usual] = float(np.max(row)) + 0.05
                row /= row.sum()
            lp[idx, par] = row
    return lp


def _make_book_kernels(rng, book_norm, book_mean, scale_gains, rotated=False):
    spread = rng.normal(0.0, 1.0, size=(5, 6))
    spread -= spread.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(spread, axis=1, keepdims=True)
    spread = spread / np.maximum(norms, 1e-6) * rng.uniform(book_norm[0], book_norm[1], size=(5, 1))
    mean_dir = rng.normal(0.0, 1.0, size=(1, 6))
    mean_dir = mean_dir / np.linalg.norm(mean_dir) * book_mean
    book = spread + mean_dir

    kernels = np.zeros((5, 6, 6), dtype=np.float64)
    for s in range(5):
        Q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
        if rotated:
            # Pure large rotation / reflection / asymmetric kernel
            M_s = scale_gains[s] * Q
            kernels[s] = 2.0 * M_s - np.eye(6)
        else:
            ang = float(rng.uniform(0.20, 0.70))
            M_s = scale_gains[s] * (np.cos(ang) * np.eye(6) + np.sin(ang) * Q)
            kernels[s] = 2.0 * M_s - np.eye(6)
    return book, kernels


def generate_scored_recording(seed, regime):
    rng = np.random.default_rng(seed)
    p = SCORED_PARAMS
    T = PACKETS_PER_RECORDING

    book, kernels = _make_book_kernels(rng, p["book_norm"], p["book_mean"], p["scale_gains"])
    Q = np.linalg.qr(rng.normal(size=(6,6)))[0]
    book = 13.2*(Q[:5] - Q[:5].mean(0)) + 7.2*Q[5]
    contribs = compute_contribs(book, kernels)

    h = float(rng.uniform(*p["h_range"][regime]))
    s_drift = float(rng.uniform(*p["s_range"][regime]))
    p_imp = float(rng.uniform(*p["p_range"][regime]))

    pickup_base = np.zeros((3, 90, 6), dtype=np.float64)
    fs = p["field_scale"]
    for u in range(3):
        if u == 0:
            pickup_base[u] = rng.normal(0.0, fs * 0.2, size=(90, 6))
        else:
            z_vec = rng.normal(0.0, fs, size=(3, 6))
            for k in range(3):
                for c in ZONE_CHANS[k]:
                    pickup_base[u, c] = z_vec[k] + rng.normal(0.0, fs * 0.35, size=6)

    prev_root = 0
    prev_zones = [0, 0, 0]
    prev_u = 0
    g = rng.normal(0.0, 1.0, size=(90, 3))

    zone_out = np.zeros((T, 3), dtype=bool)
    if regime in ("Drift", "Reseating"):
        ts = sorted(rng.choice(np.arange(2, 23), size=6, replace=False).tolist())
        z0 = int(rng.integers(0, 3))
        for j, tt in enumerate(ts):
            zone_out[tt, (z0 + j) % 3] = True
    elif regime == "Impulses":
        t1 = int(rng.integers(3, 11))
        z1 = int(rng.integers(0, 3))
        zone_out[t1, z1] = True
        t_m0 = int(rng.integers(14, 21))
        zone_out[t_m0, :] = True
    else:
        t1 = int(rng.integers(2, 7))
        z1 = int(rng.integers(0, 3))
        zone_out[t1:t1 + 2, z1] = True
        t2 = int(rng.integers(9, 13))
        zone_out[t2, (z1 + 1) % 3] = True
        t3 = int(rng.integers(14, 18))
        zone_out[t3, (z1 + 2) % 3] = True
        t_m0 = int(rng.integers(19, 23))
        zone_out[t_m0, :] = True

    low_oob = np.zeros(T, dtype=bool)
    n_low = p["low_oob_count"][regime]
    if n_low > 0:
        b1 = n_low // 2
        b2 = n_low - b1
        s1 = int(rng.integers(2, 8))
        s2 = int(rng.integers(12, T - b2))
        low_oob[s1:s1 + b1] = True
        low_oob[s2:s2 + b2] = True

    # Interleaved ADCs losing range and circular-buffer header sync.
    idx = np.arange(90)
    lane = np.where(idx % 5 == 0, 9, (idx // 5 + 2*(idx % 5)) % 9)
    slip = np.zeros(10, dtype=int)
    scale = np.ones(10)
    # A stressed interval changes both header and electrode hazards.
    start = int(rng.integers(3, 9))
    stop = int(rng.integers(15, 22))
    hazard = rng.uniform(.12, .27) if regime in ("Drift","Impulses") else rng.uniform(.25,.38)
    frames = []
    truth = []
    for t in range(T):
        stress = start <= t < stop
        renew = rng.random(9) < (1 if not t else hazard + .29*stress)
        old_s, old_a = slip.copy(), scale.copy()
        targets = np.flatnonzero(renew)
        slip[targets] = rng.integers(-3,4,len(targets))
        scale[targets] = rng.choice([.72,1.,1.39],len(targets))
        changed = ((slip != old_s) | (scale != old_a))[lane]
        if t > 0:
            resets = rng.random(90) < h*(1 + .6*stress)
            g_new = g + rng.normal(0.0, s_drift, size=(90, 3))
            g_new[resets] = rng.normal(0.0, 1.0, size=(int(resets.sum()), 3))
            g = g_new

        bank = make_bank(rng)
        aux_in = rng.normal(size=(3, 6))
        aux_in /= np.linalg.norm(aux_in, axis=1, keepdims=True)
        aux_in *= rng.uniform(12.0, 24.0, size=(3, 1))
        raw_oob = rng.normal(size=(3, 200))
        raw_oob = raw_oob - ((raw_oob @ bank.T) / 100.0) @ bank
        raw_oob /= np.sqrt(np.mean(raw_oob ** 2, axis=1, keepdims=True))
        if low_oob[t]:
            oob_std = rng.uniform(0.002, 0.035, size=(3, 1))
        else:
            oob_std = rng.uniform(3.0, 8.5, size=(3, 1))
        aux = aux_in @ bank + oob_std * raw_oob

        g_stay = float(rng.uniform(*p["global_stay"][regime]))
        global_p = np.full((5, 5), (1.0 - g_stay) / 4.0, dtype=np.float64)
        np.fill_diagonal(global_p, g_stay)
        global_p *= rng.uniform(0.9, 1.1, size=(5, 5))
        global_p /= global_p.sum(axis=-1, keepdims=True)

        zone_p = _make_zone_p(
            rng,
            p["zone_stay"][regime],
            p["zone_root"][regime],
            p["zone_bg"][regime],
        )
        local_p = _make_local_p(rng, p["local_main_coarse"], p["local_main_fine"])
        sw_stay = float(rng.uniform(0.65, 0.85))
        switch = np.full((3, 3), (1.0 - sw_stay) / 2.0, dtype=np.float64)
        np.fill_diagonal(switch, sw_stay)

        nodes = np.zeros(142, dtype=np.int64)
        nodes[0] = int(rng.choice(5, p=global_p[prev_root]))
        for k in range(3):
            nodes[1 + k] = int(rng.choice(5, p=zone_p[k, nodes[0], prev_zones[k]]))
        for v in range(4, 142):
            nodes[v] = int(rng.choice(5, p=local_p[v - 4, nodes[PARENTS[v]]]))
        u = int(rng.choice(3, p=switch[prev_u]))

        C = np.zeros((90, 6), dtype=np.float64)
        for s in range(5):
            C += contribs[s, nodes[ELEC_ANC[:, s]]]

        present = np.ones(90, dtype=bool)
        for k in range(3):
            if zone_out[t, k]:
                present[ZONE_CHANS[k]] = False
        iso_drop = rng.random(90) < p["iso_drop_rate"][regime]
        present[iso_drop] = False
        for k in range(3):
            if not zone_out[t, k] and not present[ZONE_CHANS[k]].any():
                present[ZONE_CHANS[k][int(rng.integers(0, len(ZONE_CHANS[k])))]] = True

        pres_idx = np.where(present)[0]
        rng.shuffle(pres_idx)
        names = [STANDARD_1020[c] for c in pres_idx]
        M = len(pres_idx)

        sigma_full = rng.uniform(*p["sigma_range"], size=(90, 6))
        field_full = pickup_base * rng.uniform(0.85, 1.15, size=(3, 1, 1))
        sigma = sigma_full[pres_idx]
        field = field_full[:, pres_idx, :]

        if M > 0:
            e = rng.normal(0.0, sigma)
            coeff_obs = C[pres_idx] + field[u] + e
            w = rng.normal(0.0, 1.5, size=(M, 200))
            imp_mask = rng.random((M, 200)) < p_imp
            d = np.where(imp_mask, rng.normal(0.0, 95.0, size=(M, 200)), 0.0)
            signal = coeff_obs @ bank + g[pres_idx] @ aux
            bus = lane[pres_idx]
            read_at = (np.arange(200) - slip[bus,None]) % 200
            eeg = scale[bus,None]*np.take_along_axis(signal,read_at,axis=1) + w + d
        else:
            eeg = np.zeros((0, 200), dtype=np.float64)

        frames.append({
            "aux": aux,
            "names": names,
            "eeg": eeg,
            "bank": bank,
            "sigma": sigma,
            "field": field,
            "switch": switch,
            "book": book,
            "kernels": kernels,
            "global_p": global_p,
            "zone_p": zone_p,
            "local_p": local_p,
        })
        truth.append({
            "changed": changed,
            "nodes": nodes,
            "u": u,
            "C": C,
            "pres_idx": pres_idx,
            "zone_out": zone_out[t].copy(),
            "prev_root": prev_root,
            "prev_zones": list(prev_zones),
        })
        prev_root = int(nodes[0])
        prev_zones = [int(nodes[1]), int(nodes[2]), int(nodes[3])]
        prev_u = u

    return frames, truth, {"h": h, "s": s_drift, "p": p_imp}


def make_probe_frame(
    rng,
    book,
    kernels,
    M=45,
    freqs=None,
    sigma_lo=1.0,
    sigma_hi=3.0,
    noiseless=False,
    zero_oob=False,
    heavy_perturb=False,
):
    bank = make_bank(rng, freqs=freqs)
    aux_in = rng.normal(size=(3, 6))
    aux_in /= np.linalg.norm(aux_in, axis=1, keepdims=True)
    aux_in *= rng.uniform(12.0, 24.0, size=(3, 1))
    if zero_oob:
        aux = aux_in @ bank
    else:
        raw_oob = rng.normal(size=(3, 200))
        raw_oob = raw_oob - ((raw_oob @ bank.T) / 100.0) @ bank
        raw_oob /= np.sqrt(np.mean(raw_oob ** 2, axis=1, keepdims=True))
        aux = aux_in @ bank + rng.uniform(3.0, 8.0, size=(3, 1)) * raw_oob

    global_p = np.full((5, 5), 0.06, dtype=np.float64)
    np.fill_diagonal(global_p, 0.76)
    zone_p = _make_zone_p(rng, (0.70, 0.78), (0.08, 0.14), 0.025)
    local_p = _make_local_p(rng, (0.52, 0.62), (0.50, 0.60))
    switch = np.array([[0.7, 0.15, 0.15], [0.15, 0.7, 0.15], [0.15, 0.15, 0.7]], dtype=np.float64)

    contribs = compute_contribs(book, kernels)
    nodes = rng.integers(0, 5, size=142)
    C = np.zeros((90, 6), dtype=np.float64)
    for s in range(5):
        C += contribs[s, nodes[ELEC_ANC[:, s]]]

    if M == 0:
        pres_idx = np.array([], dtype=np.int64)
    else:
        pres_idx = rng.choice(90, size=M, replace=False)
    names = [STANDARD_1020[c] for c in pres_idx]

    if M > 0:
        sigma = rng.uniform(sigma_lo, sigma_hi, size=(M, 6))
        if sigma_lo <= 0.35 and sigma_hi >= 24.0:
            # Ensure exact endpoints 0.3 and 25.0 appear
            sigma[0, 0] = 0.3
            sigma[-1, -1] = 25.0
        field = rng.normal(0.0, 3.0, size=(3, M, 6))
        u = int(rng.integers(0, 3))
        if noiseless:
            eeg = (C[pres_idx] + field[u]) @ bank
        else:
            g = rng.normal(0.0, 1.0, size=(M, 3))
            e = rng.normal(0.0, sigma)
            w = rng.normal(0.0, 1.5, size=(M, 200))
            p_imp = 0.15 if heavy_perturb else 0.08
            d = np.where(rng.random((M, 200)) < p_imp, rng.normal(0.0, 95.0, size=(M, 200)), 0.0)
            eeg = (C[pres_idx] + field[u] + e) @ bank + g @ aux + w + d
    else:
        sigma = np.zeros((0, 6), dtype=np.float64)
        field = np.zeros((3, 0, 6), dtype=np.float64)
        eeg = np.zeros((0, 200), dtype=np.float64)

    return {
        "aux": aux,
        "names": names,
        "eeg": eeg,
        "bank": bank,
        "sigma": sigma,
        "field": field,
        "switch": switch,
        "book": book,
        "kernels": kernels,
        "global_p": global_p,
        "zone_p": zone_p,
        "local_p": local_p,
    }


def permute_frame(frame, perm):
    fr = dict(frame)
    fr["names"] = [frame["names"][i] for i in perm]
    fr["eeg"] = frame["eeg"][perm].copy()
    fr["sigma"] = frame["sigma"][perm].copy()
    fr["field"] = frame["field"][:, perm, :].copy()
    return fr


def build_edge_probes(seed=910001):
    """Build adversarial functional probes covering every edge case in CONTRACT.md."""
    rng = np.random.default_rng(seed)
    probes = []

    # 1. M=0 at startup, followed by M=1, M=40, M=0 mid-stream, M=90
    b1, k1 = _make_book_kernels(rng, (6.0, 9.0), 4.0, [0.9, 0.8, 0.7, 0.4, 0.3])
    probes.append((
        "startup_m0_then_recovery",
        [
            make_probe_frame(rng, b1, k1, M=0),
            make_probe_frame(rng, b1, k1, M=1),
            make_probe_frame(rng, b1, k1, M=40),
            make_probe_frame(rng, b1, k1, M=0),
            make_probe_frame(rng, b1, k1, M=90),
        ],
    ))

    # 2. Single lead M=1 at startup and throughout
    b2, k2 = _make_book_kernels(rng, (6.0, 9.0), 4.0, [0.9, 0.8, 0.7, 0.4, 0.3])
    probes.append((
        "single_lead_stream",
        [make_probe_frame(rng, b2, k2, M=1) for _ in range(3)],
    ))

    # 3. All leads M=90 noiseless
    b3, k3 = _make_book_kernels(rng, (6.0, 9.0), 4.0, [0.9, 0.8, 0.7, 0.4, 0.3])
    probes.append((
        "all_leads_noiseless",
        [make_probe_frame(rng, b3, k3, M=90, noiseless=True) for _ in range(3)],
    ))

    # 4. Extreme sigma 0.3 to 25.0 uV (anisotropic)
    b4, k4 = _make_book_kernels(rng, (6.0, 9.0), 4.0, [0.9, 0.8, 0.7, 0.4, 0.3])
    probes.append((
        "extreme_sigma_0p3_to_25",
        [
            make_probe_frame(rng, b4, k4, M=60, sigma_lo=0.3, sigma_hi=25.0),
            make_probe_frame(rng, b4, k4, M=60, sigma_lo=0.3, sigma_hi=0.35),
            make_probe_frame(rng, b4, k4, M=60, sigma_lo=24.0, sigma_hi=25.0),
        ],
    ))

    # 5. Rotated orthogonal kernels
    b5, k5 = _make_book_kernels(rng, (6.0, 9.0), 4.0, [0.9, 0.8, 0.7, 0.4, 0.3], rotated=True)
    probes.append((
        "rotated_kernels",
        [make_probe_frame(rng, b5, k5, M=55) for _ in range(3)],
    ))

    # 6. Near-Nyquist carriers (95, 97, 99) Hz and (1, 49, 99) Hz
    b6, k6 = _make_book_kernels(rng, (6.0, 9.0), 4.0, [0.9, 0.8, 0.7, 0.4, 0.3])
    probes.append((
        "near_nyquist_carriers",
        [
            make_probe_frame(rng, b6, k6, M=50, freqs=(95, 97, 99)),
            make_probe_frame(rng, b6, k6, M=50, freqs=(1, 49, 99)),
            make_probe_frame(rng, b6, k6, M=50, freqs=(96, 98, 99)),
        ],
    ))

    # 7. Zero-OOB aux + heavy impulsive perturbation
    b7, k7 = _make_book_kernels(rng, (6.0, 9.0), 4.0, [0.9, 0.8, 0.7, 0.4, 0.3])
    probes.append((
        "zero_oob_heavy_perturb",
        [make_probe_frame(rng, b7, k7, M=65, zero_oob=True, heavy_perturb=True) for _ in range(3)],
    ))

    return probes
