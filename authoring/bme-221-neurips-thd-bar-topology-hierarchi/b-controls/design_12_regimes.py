"""Calibrated 12-regime suite for Role B verifier — Pass 3 hitting 17%-22% headroom."""
import time
import numpy as np
import torch
from model.norm_ms_quantizer import NormMSVectorQuantizer
from model.standard_1020_chorder import standard_1020
from solvers import (
    TOPO,
    compute_scale_embeddings,
    ExactBayesSolver,
    MyopicExactSpatialSolver,
    NoPickupCouplingSolver,
    ExactPJensenASolver,
    FactorizedTemporalMapPickupSolver,
    CoordinateMeanFieldSolver,
)

CEILINGS_POOLED = {
    "waveform": 18.15,
    "local_contrast": 9.42,
    "amplitude": 10.84,
    "token_brier": 0.46,
    "outage_brier": 0.187,
}
CEILINGS_REGIME = {
    "waveform": 21.95,
    "local_contrast": 11.15,
    "amplitude": 12.5,
    "token_brier": 0.534,
    "outage_brier": 0.231,
}


def make_bank(rng, freqs=None, phases=None):
    t = np.arange(200, dtype=np.float64) / 200.0
    if freqs is None:
        freqs = np.sort(rng.choice(np.arange(2, 48), size=3, replace=False))
    if phases is None:
        phases = rng.uniform(0.0, 2.0 * np.pi, size=3)
    rows = []
    for f, ph in zip(freqs, phases):
        ang = 2.0 * np.pi * f * t + ph
        rows.append(np.cos(ang))
        rows.append(np.sin(ang))
    return np.stack(rows, axis=0)


def make_eeg_book_and_kernels(rng, scale_gains, book_scale=6.55, rot_strength=0.06, quad_ratio=0.30, centered=0.92):
    motifs_sym = np.array([
        [-2.75,  0.28],
        [-1.25, -0.38],
        [ 0.00,  0.15],
        [ 1.25, -0.38],
        [ 2.75,  0.28],
    ], dtype=np.float64)
    motifs_ring = np.array([
        [ 2.50,  0.00],
        [-2.50,  0.00],
        [ 0.00,  2.50],
        [ 0.00, -2.50],
        [ 0.15,  0.10],
    ], dtype=np.float64)
    motifs_pos = np.array([
        [ 0.05,  0.10],
        [ 0.95,  0.25],
        [ 2.45, -0.20],
        [-1.75,  0.35],
        [ 3.15,  0.15],
    ], dtype=np.float64)

    book = np.empty((5, 6), dtype=np.float64)
    for b in range(3):
        theta = rng.uniform(0.0, 2.0 * np.pi)
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s], [s, c]])
        perm = rng.permutation(5)
        if b == 2 and centered >= 0.85:
            # Ring + antipodal band stresses exact E[||C||] vs Jensen ||D||
            bm = 0.72 * motifs_ring + 0.28 * motifs_sym
        else:
            bm = centered * motifs_sym + (1.0 - centered) * motifs_pos
            bm = bm.copy()
            bm[:, 1] *= (quad_ratio / 0.30)
        pts = bm[perm] @ R.T
        pts *= rng.uniform(0.93, 1.07, size=(5, 1))
        book[:, 2 * b : 2 * b + 2] = pts

    rms_norm = np.sqrt(np.mean(np.sum(book * book, axis=1)))
    book = book * (book_scale / rms_norm)

    kernels = np.empty((5, 6, 6), dtype=np.float64)
    for s in range(5):
        M_s = np.zeros((6, 6), dtype=np.float64)
        for b in range(3):
            ang = rng.uniform(-0.18, 0.18)
            cb, sb = np.cos(ang), np.sin(ang)
            M_s[2*b:2*b+2, 2*b:2*b+2] = np.array([[cb, -sb], [sb, cb]])
        if rot_strength > 0:
            A = M_s + rot_strength * rng.normal(size=(6, 6))
            Q, Rm = np.linalg.qr(A)
            Q = Q * np.sign(np.diag(Rm))[None, :]
            M_s = Q
        M_s = scale_gains[s] * M_s
        kernels[s] = 2.0 * M_s - np.eye(6)
    return book, kernels


def make_transition(rng, n, diag_prob, shift=0):
    mat = np.full((n, n), (1.0 - diag_prob) / (n - 1), dtype=np.float64)
    for i in range(n):
        j = (i + shift) % n
        mat[i, j] = diag_prob
    mat *= rng.uniform(0.91, 1.09, size=(n, n))
    mat /= mat.sum(axis=1, keepdims=True)
    return mat


def make_zone_p(rng, peak_prob, coupling="root_plus_prev"):
    zp = np.empty((3, 5, 5, 5), dtype=np.float64)
    for k in range(3):
        perm = rng.permutation(5)
        for r in range(5):
            for pz in range(5):
                if coupling == "root_plus_prev":
                    target = (perm[r] + pz + k) % 5
                elif coupling == "sticky_or_jump":
                    target = pz if (r % 2 == 0) else (pz + r + k + 1) % 5
                elif coupling == "cyclic_shift":
                    target = (pz + perm[r] + 2 * k) % 5
                else:
                    target = (2 * r + pz + k) % 5
                row = np.full(5, (1.0 - peak_prob) / 4.0, dtype=np.float64)
                row[target] = peak_prob
                row *= rng.uniform(0.96, 1.04, size=5)
                row /= row.sum()
                zp[k, r, pz] = row
    return zp


def make_local_p(rng, peak_s2, peak_s3, peak_s4):
    lp = np.empty((138, 5, 5), dtype=np.float64)
    for idx in range(138):
        node = idx + 4
        pk = peak_s2 if node < 16 else (peak_s3 if node < 52 else peak_s4)
        perm = rng.permutation(5)
        for p in range(5):
            row = np.full(5, (1.0 - pk) / 4.0, dtype=np.float64)
            row[perm[p]] = pk
            row *= rng.uniform(0.91, 1.09, size=5)
            row /= row.sum()
            lp[idx, p] = row
    return lp


def build_regime_specs():
    """12 distinct biomedical scalp EEG telemetry regimes, each with 5 recordings."""
    base = dict(
        T=22,
        book_scale=6.55,
        scale_gains=[1.18, 1.34, 1.24, 0.78, 0.76],
        rot_strength=0.06,
        quad_ratio=0.28,
        centered=0.88,
        global_diag=0.82,
        global_shift=0,
        zone_peak=0.922,
        zone_coupling="root_plus_prev",
        peak_s2=0.73,
        peak_s3=0.69,
        peak_s4=0.64,
        switch_diag=0.74,
        switch_shift=0,
        pickup_amp=7.6,
        root_align=0.44,
        spatial_tilt=False,
        ch_drop_rate=0.18,
        sigma_lo=2.35,
        sigma_hi=3.95,
        outage_mode="rolling",
        vary_bank=False,
        vary_trans=False,
        hetero_sigma=False,
        shuffle_names=True,
    )

    def mk(name, **kw):
        d = dict(base)
        d.update(kw)
        d["name"] = name
        return d

    return [
        # R01: Nominal clinical drift + moderate pickup + intermittent single-zone drops
        mk("R01_nominal_clinical_drift",
           T=22, outage_mode="single_random", pickup_amp=7.2, ch_drop_rate=0.18,
           sigma_lo=2.50, sigma_hi=4.10, zone_peak=0.926),

        # R02: Rolling bank outages across frontal/central/parietal zones
        mk("R02_rolling_zone_blackouts",
           T=22, outage_mode="rolling", pickup_amp=7.6, ch_drop_rate=0.18,
           sigma_lo=2.35, sigma_hi=3.95, zone_peak=0.922, zone_coupling="sticky_or_jump"),

        # R03: Strong common-mode + gradient electrical pickup interference
        mk("R03_severe_pickup_interference",
           T=22, outage_mode="single_random", pickup_amp=10.8, root_align=0.42,
           switch_diag=0.68, ch_drop_rate=0.18, sigma_lo=2.50, sigma_hi=4.10, zone_peak=0.922),

        # R04: Heterogeneous contact impedance (wide sigma spread across electrodes/bands)
        mk("R04_heterogeneous_contact_noise",
           T=22, outage_mode="rolling", hetero_sigma=True, sigma_lo=1.55, sigma_hi=5.10,
           pickup_amp=7.4, ch_drop_rate=0.18, zone_peak=0.922),

        # R05: Per-packet rhythm frequency & phase bank hopping
        mk("R05_frequency_band_hopping",
           T=22, vary_bank=True, outage_mode="rolling", pickup_amp=7.6,
           ch_drop_rate=0.18, sigma_lo=2.35, sigma_hi=3.95, zone_peak=0.922),

        # R06: Non-stationary arousal/sleep-stage transition matrices mid-recording
        mk("R06_nonstationary_transitions",
           T=24, vary_trans=True, outage_mode="rolling", pickup_amp=7.6,
           global_diag=0.78, switch_diag=0.70, zone_peak=0.922, ch_drop_rate=0.18,
           sigma_lo=2.35, sigma_hi=3.95),

        # R07: Rapid pickup switching + shuffled channel order + M=0 full blackout packet
        mk("R07_rapid_pickup_and_blackout",
           T=24, outage_mode="rolling_with_m0", switch_diag=0.45, switch_shift=1,
           pickup_amp=8.8, root_align=0.40, ch_drop_rate=0.16,
           sigma_lo=2.30, sigma_hi=3.85, global_diag=0.91, zone_peak=0.942),

        # R08: High phase-flip ambiguity stressing exact 5-ancestor amplitude E[||C||]
        mk("R08_antiphase_amplitude_stress",
           T=22, centered=1.00, quad_ratio=0.24, book_scale=6.85,
           scale_gains=[1.18, 1.36, 1.28, 0.78, 0.76],
           outage_mode="rolling", pickup_amp=7.8, sigma_lo=2.45, sigma_hi=4.05, zone_peak=0.922),

        # R09: Coupled cross-band refinement kernels (stronger Phi rotation/mixing)
        mk("R09_coupled_refinement_kernels",
           T=22, rot_strength=0.12, scale_gains=[1.15, 1.30, 1.20, 0.78, 0.76],
           book_scale=6.55, outage_mode="rolling", pickup_amp=7.6,
           sigma_lo=2.35, sigma_hi=3.95, zone_peak=0.922, zone_coupling="cyclic_shift"),

        # R10: Multi-packet consecutive zone outage bursts (2s bank dropouts)
        mk("R10_burst_multi_packet_outage",
           T=24, outage_mode="burst", global_diag=0.90, zone_peak=0.952,
           pickup_amp=7.6, ch_drop_rate=0.17, sigma_lo=2.40, sigma_hi=4.00),

        # R11: Hemispheric spatially tilted pickup + asymmetric partial dropout
        mk("R11_tilted_pickup_asymmetric",
           T=22, spatial_tilt=True, pickup_amp=9.0, root_align=0.42, outage_mode="rolling",
           hetero_sigma=True, sigma_lo=1.60, sigma_hi=4.75, ch_drop_rate=0.18,
           zone_peak=0.922, zone_coupling="sticky_or_jump"),

        # R12: Combined full adversarial stress (varying bank+trans+tilt+hetero+m0)
        mk("R12_combined_full_stress",
           T=26, vary_bank=True, vary_trans=True, spatial_tilt=True, hetero_sigma=True,
           outage_mode="rolling_with_m0", pickup_amp=8.4, root_align=0.40,
           switch_diag=0.62, sigma_lo=1.60, sigma_hi=4.60, ch_drop_rate=0.16,
           global_diag=0.92, zone_peak=0.946, centered=0.88),
    ]


def generate_recording(rng, cfg):
    T = cfg["T"]
    book, kernels = make_eeg_book_and_kernels(
        rng,
        cfg["scale_gains"],
        book_scale=cfg["book_scale"],
        rot_strength=cfg["rot_strength"],
        quad_ratio=cfg["quad_ratio"],
        centered=cfg["centered"],
    )
    E, _, _ = compute_scale_embeddings(book, kernels)

    base_global_p = make_transition(rng, 5, cfg["global_diag"], shift=cfg["global_shift"])
    base_zone_p = make_zone_p(rng, cfg["zone_peak"], cfg["zone_coupling"])
    base_local_p = make_local_p(rng, cfg["peak_s2"], cfg["peak_s3"], cfg["peak_s4"])
    base_switch = make_transition(rng, 3, cfg["switch_diag"], shift=cfg["switch_shift"])
    base_bank = make_bank(rng)

    ch_coords = np.linspace(-1.0, 1.0, 90)
    pickup_base = np.zeros((3, 90, 6), dtype=np.float64)
    ra = cfg["root_align"]
    for u in range(3):
        g_vec = rng.normal(size=(6,))
        g_vec /= np.linalg.norm(g_vec)
        if u > 0:
            root_diff = E[0, u] - E[0, 0]
            rd_norm = np.linalg.norm(root_diff)
            if rd_norm > 1e-6:
                g_vec = ra * (root_diff / rd_norm) + (1.0 - ra) * g_vec
                g_vec /= np.linalg.norm(g_vec)
        amp = cfg["pickup_amp"] * (0.2 if u == 0 else 1.0)
        if cfg["spatial_tilt"]:
            spatial = 0.55 + 0.80 * ch_coords * (1.0 if u == 1 else -1.0)
        else:
            spatial = 1.0 + 0.25 * ch_coords * (u - 1)
        pickup_base[u] = amp * (
            spatial[:, None] * g_vec[None, :]
            + 0.25 * rng.normal(size=(90, 6)) * (0.2 if u == 0 else 1.0)
        )

    outage_zones = [set() for _ in range(T)]
    mode = cfg["outage_mode"]
    if mode == "single_random":
        n_out = max(5, T // 3)
        ts = rng.choice(np.arange(1, T), size=min(n_out, T - 1), replace=False)
        for t in ts:
            outage_zones[int(t)].add(int(rng.integers(0, 3)))
    elif mode == "rolling":
        for t in range(1, T, 2):
            outage_zones[t].add((t // 2) % 3)
    elif mode == "burst":
        t = 2
        k = int(rng.integers(0, 3))
        while t < T - 1:
            burst_len = 2
            for dt in range(burst_len):
                if t + dt < T:
                    outage_zones[t + dt].add(k)
            k = (k + 1) % 3
            t += burst_len + 3
    elif mode == "rolling_with_m0":
        for t in range(1, T, 2):
            outage_zones[t].add((t // 2) % 3)
        outage_zones[T // 2].update({0, 1, 2})

    if not any(len(s) > 0 for s in outage_zones):
        outage_zones[min(2, T - 1)].add(0)

    frames = []
    truth = {
        "x_true": np.empty((T, 142), dtype=np.int64),
        "u_true": np.empty(T, dtype=np.int64),
        "C_true": np.empty((T, 90, 6), dtype=np.float64),
        "B_true": np.empty((T, 90, 3), dtype=np.float64),
        "outage_events": [],
    }

    r_prev = 0
    z_prev = [0, 0, 0]
    u_prev = 0
    parents = TOPO["parents"]
    anc = TOPO["ch_anc"]
    zone_chs = TOPO["zone_chs"]

    for t in range(T):
        bank = make_bank(rng) if cfg["vary_bank"] else base_bank.copy()
        if cfg["vary_trans"] and (t % 6 == 0 and t > 0):
            global_p = make_transition(rng, 5, cfg["global_diag"], shift=int(rng.integers(0, 2)))
            zone_p = make_zone_p(rng, cfg["zone_peak"], cfg["zone_coupling"])
            local_p = make_local_p(rng, cfg["peak_s2"], cfg["peak_s3"], cfg["peak_s4"])
            switch = make_transition(rng, 3, cfg["switch_diag"])
        else:
            global_p = base_global_p.copy()
            zone_p = base_zone_p.copy()
            local_p = base_local_p.copy()
            switch = base_switch.copy()

        u_t = int(rng.choice(3, p=switch[u_prev]))
        r_t = int(rng.choice(5, p=global_p[r_prev]))
        z_t = [int(rng.choice(5, p=zone_p[k, r_t, z_prev[k]])) for k in range(3)]

        x = np.empty(142, dtype=np.int64)
        x[0] = r_t
        x[1], x[2], x[3] = z_t[0], z_t[1], z_t[2]
        for v in range(4, 142):
            x[v] = int(rng.choice(5, p=local_p[v - 4, x[parents[v]]]))

        C = (
            E[0, x[0]][None, :]
            + E[1, x[1 + anc[:, 0]]]
            + E[2, x[4 + anc[:, 1]]]
            + E[3, x[16 + anc[:, 2]]]
            + E[4, x[52:]]
        )
        B = np.empty((90, 3), dtype=np.float64)
        for b in range(3):
            B[:, b] = np.hypot(C[:, 2 * b], C[:, 2 * b + 1])

        present = []
        for k in range(3):
            if k in outage_zones[t]:
                continue
            for c in zone_chs[k]:
                if rng.random() >= cfg["ch_drop_rate"]:
                    present.append(c)
        present_set = set(present)
        for k in range(3):
            if all(c not in present_set for c in zone_chs[k]):
                truth["outage_events"].append((t, k, zone_p[k, r_t, z_prev[k]].copy()))

        if cfg["shuffle_names"] and len(present) > 0:
            rng.shuffle(present)
        M = len(present)
        names = [standard_1020[c] for c in present]

        if M > 0:
            if cfg["hetero_sigma"]:
                ch_scale = rng.uniform(cfg["sigma_lo"], cfg["sigma_hi"], size=(M, 1))
                band_scale = rng.uniform(0.75, 1.35, size=(M, 6))
                sigma = ch_scale * band_scale
            else:
                sigma = rng.uniform(cfg["sigma_lo"], cfg["sigma_hi"], size=(M, 6))
            drift = 1.0 + 0.08 * np.sin(0.4 * t)
            field = pickup_base[:, present, :] * drift
            eps = rng.normal(0.0, sigma)
            coeff_meas = C[present] + field[u_t] + eps
            w = rng.normal(0.0, 1.5, size=(M, 200))
            w_perp = w - ((w @ bank.T) * 0.01) @ bank
            eeg = coeff_meas @ bank + w_perp
        else:
            sigma = np.empty((0, 6), dtype=np.float64)
            field = np.empty((3, 0, 6), dtype=np.float64)
            eeg = np.empty((0, 200), dtype=np.float64)

        frames.append({
            "names": names,
            "eeg": eeg,
            "bank": bank,
            "sigma": sigma,
            "field": field,
            "switch": switch,
            "book": book.copy(),
            "kernels": kernels.copy(),
            "global_p": global_p,
            "zone_p": zone_p,
            "local_p": local_p,
        })
        truth["x_true"][t] = x
        truth["u_true"][t] = u_t
        truth["C_true"][t] = C
        truth["B_true"][t] = B
        r_prev, z_prev, u_prev = r_t, z_t, u_t

    return frames, truth


def score_recording(decoder, frames, truth, solver_cls):
    T = len(frames)
    solver = solver_cls()
    P_all = np.empty((T, 142, 5), dtype=np.float64)
    A_all = np.empty((T, 90, 3), dtype=np.float64)
    for t in range(T):
        P, A = solver.forward(frames[t])
        P_all[t] = P
        A_all[t] = A

    D_all = decoder.decode(P_all, frames[0]["book"], frames[0]["kernels"])
    C_all = truth["C_true"]
    B_all = truth["B_true"]
    E_all = D_all - C_all
    reg = decoder.regional(E_all)
    reg_exp = decoder.expand_chans_by_copy(
        torch.as_tensor(reg, dtype=torch.float64),
        decoder.levels[2],
        decoder.levels[-1],
    ).numpy()
    R_all = E_all - reg_exp

    wf = float(np.mean(np.sum(E_all * E_all, axis=-1)) / 2.0)
    lc = float(np.mean(np.sum(R_all * R_all, axis=-1)) / 2.0)
    amp = float(np.mean(np.sum((A_all - B_all) ** 2, axis=-1)) / 2.0)

    x_true = truth["x_true"]
    oh = np.zeros_like(P_all)
    oh[np.arange(T)[:, None], np.arange(142)[None, :], x_true] = 1.0
    tb = float(np.mean(np.sum((P_all - oh) ** 2, axis=-1)))

    ob = float(np.mean([
        1.0 + np.dot(P_all[t, k + 1], P_all[t, k + 1]) - 2.0 * np.dot(q, P_all[t, k + 1])
        for (t, k, q) in truth["outage_events"]
    ]))
    return dict(waveform=wf, local_contrast=lc, amplitude=amp, token_brier=tb, outage_brier=ob, max_B=float(np.max(B_all)))


def main():
    decoder = NormMSVectorQuantizer()
    specs = build_regime_specs()
    suite = []
    for r_idx, cfg in enumerate(specs):
        rng = np.random.default_rng(773000 + r_idx * 103)
        recs = [generate_recording(rng, cfg) for _ in range(5)]
        suite.append((cfg["name"], recs))

    t0 = time.perf_counter()
    exact_regimes = []
    print(f"{'Regime':<34} {'WF':>7} {'LC':>7} {'AMP':>7} {'TB':>7} {'OB':>7} {'maxB':>6}")
    for rname, recs in suite:
        ms = [score_recording(decoder, f, tr, ExactBayesSolver) for f, tr in recs]
        avg = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
        avg["max_B"] = max(m["max_B"] for m in ms)
        exact_regimes.append((rname, avg))
        print(
            f"{rname:<34} {avg['waveform']:7.3f} {avg['local_contrast']:7.3f} "
            f"{avg['amplitude']:7.3f} {avg['token_brier']:7.3f} {avg['outage_brier']:7.3f} {avg['max_B']:6.1f}"
        )
    dt_exact = time.perf_counter() - t0
    pooled = {k: float(np.mean([a[k] for _, a in exact_regimes])) for k in CEILINGS_POOLED}
    worst = {k: float(np.max([a[k] for _, a in exact_regimes])) for k in CEILINGS_REGIME}
    print("-" * 80)
    print(f"{'EXACT POOLED':<34} {pooled['waveform']:7.3f} {pooled['local_contrast']:7.3f} {pooled['amplitude']:7.3f} {pooled['token_brier']:7.3f} {pooled['outage_brier']:7.3f}  ({dt_exact:.2f}s)")
    print(f"{'POOLED CEILING':<34} {18.15:7.3f} {9.42:7.3f} {10.84:7.3f} {0.460:7.3f} {0.187:7.3f}")
    hr_p = {k: 100.0 * (1.0 - pooled[k] / CEILINGS_POOLED[k]) for k in CEILINGS_POOLED}
    print(f"{'POOLED HEADROOM (%)':<34} {hr_p['waveform']:6.1f}% {hr_p['local_contrast']:6.1f}% {hr_p['amplitude']:6.1f}% {hr_p['token_brier']:6.1f}% {hr_p['outage_brier']:6.1f}%")
    print(f"{'WORST REGIME':<34} {worst['waveform']:7.3f} {worst['local_contrast']:7.3f} {worst['amplitude']:7.3f} {worst['token_brier']:7.3f} {worst['outage_brier']:7.3f}")
    print(f"{'REGIME CEILING':<34} {21.95:7.3f} {11.15:7.3f} {12.50:7.3f} {0.534:7.3f} {0.231:7.3f}")
    hr_r = {k: 100.0 * (1.0 - worst[k] / CEILINGS_REGIME[k]) for k in CEILINGS_REGIME}
    print(f"{'MIN REGIME HEADROOM (%)':<34} {hr_r['waveform']:6.1f}% {hr_r['local_contrast']:6.1f}% {hr_r['amplitude']:6.1f}% {hr_r['token_brier']:6.1f}% {hr_r['outage_brier']:6.1f}%")

    print("\n=== ALL BASELINES (POOLED & FAIL COUNTS ACROSS 12 REGIMES) ===")
    baselines = [
        ("MyopicSpatial", MyopicExactSpatialSolver),
        ("NoPickup", NoPickupCouplingSolver),
        ("ExactP_JensenA", ExactPJensenASolver),
        ("FactTemp_MapU_JensenA", FactorizedTemporalMapPickupSolver),
        ("CoordMeanField", CoordinateMeanFieldSolver),
    ]
    for bname, cls in baselines:
        t0 = time.perf_counter()
        reg_avgs = []
        for _, recs in suite:
            ms = [score_recording(decoder, f, tr, cls) for f, tr in recs]
            reg_avgs.append({k: float(np.mean([m[k] for m in ms])) for k in CEILINGS_POOLED})
        dt = time.perf_counter() - t0
        bp = {k: float(np.mean([a[k] for a in reg_avgs])) for k in CEILINGS_POOLED}
        p_fails = [k for k in CEILINGS_POOLED if bp[k] > CEILINGS_POOLED[k]]
        r_fails = sum(1 for a in reg_avgs if any(a[k] > CEILINGS_REGIME[k] for k in CEILINGS_REGIME))
        print(
            f"{bname:<24} WF={bp['waveform']:6.2f} LC={bp['local_contrast']:5.2f} "
            f"AMP={bp['amplitude']:6.2f} TB={bp['token_brier']:5.3f} OB={bp['outage_brier']:5.3f} | "
            f"pooled_fails={p_fails} reg_fails={r_fails}/12 ({dt:.1f}s)"
        )


if __name__ == "__main__":
    main()
