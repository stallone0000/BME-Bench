"""Independent hidden workload generator for calibration streams and 12 adversarial clinical deployments."""
import math
import numpy as np
from ref_core import replay_paths, simulate_deployment, ExactFilter, verify_packet_contract


AXIS_NAMES = ("Lead", "Target", "Energy", "Charge", "Joint", "Forecast")

# Exact 78 numerical ceilings from CONTRACT.md
CONTRACT_CEILINGS = {
    "P->E":   (0.121706, 0.248479, 0.037632, 0.109162, 1.245433, 0.105562),
    "E->P":   (0.118628, 0.328391, 0.052875, 0.097789, 1.278066, 0.095005),
    "PE->B":  (0.124398, 0.467136, 0.044952, 0.051640, 0.658368, 0.092379),
    "B->E":   (0.176927, 0.255897, 0.026563, 0.100468, 1.136924, 0.107379),
    "BE->P":  (0.152807, 0.274116, 0.031260, 0.050666, 0.571491, 0.066278),
    "E->B":   (0.109721, 0.426396, 0.089987, 0.110664, 1.542554, 0.143377),
    "PE->E":  (0.094682, 0.307658, 0.027608, 0.080967, 0.825115, 0.092884),
    "B->B":   (0.189838, 0.481130, 0.104463, 0.132995, 1.872323, 0.118804),
    "PBE->P": (0.103050, 0.231657, 0.022213, 0.054353, 0.631945, 0.101821),
    "PBE->B": (0.134623, 0.323112, 0.069850, 0.102821, 1.334193, 0.090571),
    "P->P":   (0.109812, 0.353423, 0.057349, 0.134309, 1.578952, 0.124170),
    "PBE->E": (0.096468, 0.268451, 0.018002, 0.060816, 0.714443, 0.100992),
}
POOLED_CEILINGS = (0.125233, 0.324047, 0.047616, 0.088789, 1.094072, 0.101256)

# Six distinct adversarial clinical/physical scored regimes (2 routes each)
ROUTE_FAMILIES = {
    "P->E":   "regime_cross_modal_shunt_coupled",
    "E->P":   "regime_cross_modal_shunt_coupled",
    "PE->B":  "regime_hypertensive_pressure_synthesis",
    "E->B":   "regime_hypertensive_pressure_synthesis",
    "B->E":   "regime_burst_correlated_multilead",
    "BE->P":  "regime_burst_correlated_multilead",
    "PE->E":  "regime_gap_restoration_dropout",
    "B->B":   "regime_gap_restoration_dropout",
    "PBE->P": "regime_multimodal_trilead_drift",
    "PBE->B": "regime_multimodal_trilead_drift",
    "P->P":   "regime_erasure_heavy_low_snr",
    "PBE->E": "regime_erasure_heavy_low_snr",
}

ROUTE_SPECS = [
    ("P->E",   [0],       2, (5, 2, 2, 2, 2, 5, 2), 17301, None,               "tight"),
    ("E->P",   [2],       0, (5, 2, 2, 2, 2, 5, 2), 17302, None,               "tight"),
    ("PE->B",  [0, 2],    1, (4, 2, 2, 2, 2, 6, 2), 17303, None,               "pressure"),
    ("B->E",   [1],       2, (5, 2, 2, 2, 3, 5, 2), 17304, None,               "cascade"),
    ("BE->P",  [1, 2],    0, (4, 2, 2, 2, 2, 6, 2), 17305, None,               "cascade"),
    ("E->B",   [2],       1, (6, 2, 2, 3, 2, 5, 2), 17306, None,               "pressure"),
    ("PE->E",  [0, 2],    2, (5, 2, 2, 2, 2, 5, 2), 17307, [(8, 22), (30, 44)],"tight"),
    ("B->B",   [1],       1, (6, 3, 2, 2, 2, 6, 3), 17308, [(18, 46)],         "tight"),
    ("PBE->P", [0, 1, 2], 0, (4, 2, 2, 2, 3, 6, 2), 17309, [(22, 48)],         "aging"),
    ("PBE->B", [0, 1, 2], 1, (6, 2, 2, 3, 2, 6, 3), 17310, [(16, 44)],         "aging"),
    ("P->P",   [0],       0, (6, 2, 2, 3, 2, 6, 3), 17311, [(20, 48)],         "drought"),
    ("PBE->E", [0, 1, 2], 2, (4, 2, 2, 2, 3, 6, 2), 17312, [(8, 26)],          "drought"),
]

ROUTE_DIALS = {
    "P->E": dict(
        spread=1.7924428959916276, sigma_y=0.5732628493860178, burst_mult=2.5, corr_rho=0.52,
        link_flip=0.023317988820556777, link_erase=0.06062677093344761, probe_std=0.75,
        cardio_stay=0.9083565271962076, tap_lo=0.26, tap_hi=0.42, pickup_scale=0.26, retry_max=0.36,
        burst_base=0.07056441439468367, hz_scale=0.38592643556387896, sens_scale=1.0,
        gate_fill=0.3691719495712903, y_blend=0.4637337671982848, y_var=0.1062263131140242,
        style_skew=0.2522376847974717,
    ),
    "E->P": dict(
        spread=1.7061773968011587, sigma_y=0.6484421378070816, burst_mult=2.5, corr_rho=0.52,
        link_flip=0.004323915586751501, link_erase=0.011242180525553903, probe_std=0.75,
        cardio_stay=0.7725159735035101, tap_lo=0.26, tap_hi=0.42, pickup_scale=0.26, retry_max=0.36,
        burst_base=0.09851224954845357, hz_scale=0.5189560931588929, sens_scale=1.0,
        gate_fill=0.38813333677011397, y_blend=0.43453560582039935, y_var=0.1698527631908077,
        style_skew=0.16167731566900675,
    ),
    "PE->B": dict(
        spread=1.95, sigma_y=1.4, burst_mult=2.5, corr_rho=0.52,
        link_flip=0.001, link_erase=0.003, probe_std=0.75,
        cardio_stay=0.9002059443548137, tap_lo=0.26, tap_hi=0.42, pickup_scale=0.26, retry_max=0.36,
        burst_base=0.052099129106402735, hz_scale=0.29243986006356937, sens_scale=1.0,
        gate_fill=0.3134375158640989, y_blend=0.4339106754892581, y_var=0.22197208795803366,
        style_skew=0.24680396290320916,
    ),
    "B->E": dict(
        spread=1.084171963860766, sigma_y=0.40151030675680244, burst_mult=2.5, corr_rho=0.52,
        link_flip=0.024667827323796312, link_erase=0.06413635104187042, probe_std=0.258476497894234,
        cardio_stay=0.8000755666648542, tap_lo=0.26, tap_hi=0.42, pickup_scale=0.26, retry_max=0.36,
        burst_base=0.08983394103270591, hz_scale=0.4747843606424628, sens_scale=1.0,
        gate_fill=0.36, y_blend=0.44282393781589746, y_var=0.15242697436135855,
        style_skew=0.18005037777656957,
    ),
    "BE->P": dict(
        spread=1.95, sigma_y=0.9400449462380538, burst_mult=2.5, corr_rho=0.52,
        link_flip=0.001955022362192483, link_erase=0.0061220285369210144, probe_std=0.519635729347172,
        cardio_stay=0.9360084108938018, tap_lo=0.26, tap_hi=0.42, pickup_scale=0.26, retry_max=0.36,
        burst_base=0.08865925198316403, hz_scale=0.45985543345992014, sens_scale=1.0,
        gate_fill=0.3533419433298952, y_blend=0.4741121173519729, y_var=0.09204179167576826,
        style_skew=0.3140386786199188,
    ),
    "E->B": dict(
        spread=1.6441104135781954, sigma_y=0.6440970520458726, burst_mult=2.5, corr_rho=0.52,
        link_flip=0.0010494969372514032, link_erase=0.0027286920368536486, probe_std=0.75,
        cardio_stay=0.7363832928515088, tap_lo=0.26, tap_hi=0.42, pickup_scale=0.26, retry_max=0.36,
        burst_base=0.0563173595796249, hz_scale=0.29947957192690916, sens_scale=1.0,
        gate_fill=0.2824638300728223, y_blend=0.4491131147583266, y_var=0.13759242335736502,
        style_skew=0.145509570737448,
    ),
    "PE->E": dict(
        spread=1.95, sigma_y=0.930360722692438, burst_mult=2.5, corr_rho=0.52,
        link_flip=0.006573992177601258, link_erase=0.017092379661763267, probe_std=0.75,
        cardio_stay=0.9117426863096577, tap_lo=0.26, tap_hi=0.42, pickup_scale=0.26, retry_max=0.36,
        burst_base=0.059797684265916085, hz_scale=0.38462780822896403, sens_scale=1.0,
        gate_fill=0.3042238464355651, y_blend=0.0, y_var=0.3615435672518644,
        style_skew=0.25449512420643844,
    ),
    "B->B": dict(
        spread=1.7435757331563375, sigma_y=0.911402845747183, burst_mult=2.5, corr_rho=0.52,
        link_flip=0.030017596825242417, link_erase=0.07804575174563028, probe_std=0.75,
        cardio_stay=0.7658686276116957, tap_lo=0.26, tap_hi=0.42, pickup_scale=0.26, retry_max=0.36,
        burst_base=0.04, hz_scale=0.28, sens_scale=1.0,
        gate_fill=0.30156917163159125, y_blend=0.0, y_var=0.4632134240206223,
        style_skew=0.16438011578511377,
    ),
    "PBE->P": dict(
        spread=1.603511660301885, sigma_y=0.6978625771245015, burst_mult=2.5, corr_rho=0.52,
        link_flip=0.0015132331804587002, link_erase=0.004445765250804423, probe_std=0.2193228219214803,
        cardio_stay=0.922741281705848, tap_lo=0.26, tap_hi=0.42, pickup_scale=0.26, retry_max=0.36,
        burst_base=0.18675029738653628, hz_scale=0.9027836463467411, sens_scale=1.0,
        gate_fill=0.6209274375122911, y_blend=0.0, y_var=0.27995113008090694,
        style_skew=0.2639084569095142,
    ),
    "PBE->B": dict(
        spread=1.85, sigma_y=0.9332817203020706, burst_mult=2.5, corr_rho=0.52,
        link_flip=0.004144408511461516, link_erase=0.010775462129799941, probe_std=0.40021357459499407,
        cardio_stay=0.8173636827187305, tap_lo=0.26, tap_hi=0.42, pickup_scale=0.26, retry_max=0.36,
        burst_base=0.061483266692266496, hz_scale=0.3315161997227875, sens_scale=1.0,
        gate_fill=0.3035974083778159, y_blend=0.0, y_var=0.28808287482392536,
        style_skew=0.19157578847915366,
    ),
    "P->P": dict(
        spread=1.95, sigma_y=1.20, burst_mult=2.5, corr_rho=0.52,
        link_flip=0.0145, link_erase=0.038, probe_std=0.75,
        cardio_stay=0.94, tap_lo=0.26, tap_hi=0.42, pickup_scale=0.26, retry_max=0.36,
        burst_base=0.04142976565193529, hz_scale=0.2589360353245956, sens_scale=1.0,
        gate_fill=0.28775380530931227, y_blend=0.0, y_var=0.4055195904892541,
        style_skew=0.28152837046889284,
    ),
    "PBE->E": dict(
        spread=0.9846274347558754, sigma_y=0.4428023600639209, burst_mult=2.5, corr_rho=0.52,
        link_flip=0.0026816603184036114, link_erase=0.006972316827849391, probe_std=0.3556091351649795,
        cardio_stay=0.7108517111227735, tap_lo=0.26, tap_hi=0.42, pickup_scale=0.26, retry_max=0.36,
        burst_base=0.10657642935020345, hz_scale=0.5418249758667626, sens_scale=1.0,
        gate_fill=0.4059151815011657, y_blend=0.0, y_var=0.40053828646421297,
        style_skew=0.12315917378266729,
    ),
}


def make_phantom_beats(K, rng, spread=1.0):
    """Synthesize K physiologically coherent (P, B, E) beat waveforms triggered at sample 14."""
    n = np.arange(64, dtype=np.float64)
    beats = np.zeros((K, 3, 64), dtype=np.float64)
    for k in range(K):
        frac = (k / max(1, K - 1)) - 0.5
        s = spread
        r_pos = 14.0 + s * rng.uniform(-0.35, 0.35)
        r_amp = 1.12 + s * (0.45 * frac + rng.uniform(-0.08, 0.08))
        r_w = 1.65 + s * (0.45 * ((k % 3) - 1) / 2.0 + rng.uniform(-0.08, 0.08))
        q_amp = -0.16 + s * rng.uniform(-0.08, 0.08)
        s_amp = -0.24 + s * rng.uniform(-0.10, 0.10)
        p_pos = r_pos - (7.6 + s * rng.uniform(-1.0, 1.0))
        p_amp = 0.15 + s * rng.uniform(-0.06, 0.06)
        t_pos = r_pos + 18.0 + s * (5.5 * frac + rng.uniform(-0.8, 0.8))
        t_amp = 0.30 + s * (0.18 * (((k + 1) % 3) - 1))
        t_w = 5.0 + s * rng.uniform(-0.8, 0.8)
        e_base = -0.02 + s * rng.uniform(-0.04, 0.04)

        ecg = (
            e_base
            + p_amp * np.exp(-((n - p_pos) / 2.4) ** 2)
            + q_amp * np.exp(-((n - (r_pos - 2.6)) / 1.1) ** 2)
            + r_amp * np.exp(-((n - r_pos) / max(0.8, r_w)) ** 2)
            + s_amp * np.exp(-((n - (r_pos + 2.8)) / 1.3) ** 2)
            + t_amp * np.exp(-((n - t_pos) / max(2.5, t_w)) ** 2)
        )

        dias_mmhg = 82.0 + s * (16.0 * frac + rng.uniform(-2.5, 2.5))
        pp_mmhg = 50.0 + s * (22.0 * ((((k * 2 + 1) % K) / max(1, K - 1)) - 0.5) + rng.uniform(-2.5, 2.5))
        abp_foot = 23.5 + s * (-2.2 * frac + rng.uniform(-0.4, 0.4))
        abp_sys = abp_foot + 4.0 + s * rng.uniform(-0.7, 0.7)
        abp_dic = abp_sys + 11.2 + s * rng.uniform(-1.5, 1.5)
        up = 1.0 / (1.0 + np.exp(-(n - (abp_foot + 1.2)) / 0.85))
        sys_env = np.exp(-np.maximum(0.0, n - abp_sys) / (14.5 + s * rng.uniform(-2.0, 2.0)))
        sys_peak = np.exp(-((n - abp_sys) / (4.0 + s * rng.uniform(-0.6, 0.6))) ** 2)
        dic_wave = (0.26 + s * rng.uniform(-0.07, 0.07)) * np.exp(-((n - abp_dic) / 5.0) ** 2)
        pre_decay = 0.10 * np.exp(-n / 18.0) * (1.0 - up)
        abp_unit = np.clip(up * (0.58 * sys_peak + 0.42 * sys_env + dic_wave) + pre_decay, 0.0, 1.3)
        abp_unit /= max(1e-6, abp_unit.max())
        abp_mmhg = np.clip(dias_mmhg + pp_mmhg * abp_unit, 45.0, 195.0)
        abp = (abp_mmhg - 95.0) / 32.0

        ppg_base = -0.47 + s * (0.16 * frac + rng.uniform(-0.03, 0.03))
        ppg_amp = 1.08 + s * (0.38 * ((((k + 2) % K) / max(1, K - 1)) - 0.5) + rng.uniform(-0.04, 0.04))
        ppg_foot = abp_foot + 3.4 + s * rng.uniform(-0.7, 0.7)
        ppg_peak = ppg_foot + 6.4 + s * rng.uniform(-0.9, 0.9)
        ppg_dic = ppg_peak + 12.0 + s * rng.uniform(-1.5, 1.5)
        p_up = 1.0 / (1.0 + np.exp(-(n - (ppg_foot + 1.8)) / 1.3))
        p_sys = np.exp(-((n - ppg_peak) / (5.2 + s * rng.uniform(-0.7, 0.7))) ** 2)
        p_dec = np.exp(-np.maximum(0.0, n - ppg_peak) / (15.0 + s * rng.uniform(-2.0, 2.0)))
        p_dic = (0.30 + s * rng.uniform(-0.08, 0.08)) * np.exp(-((n - ppg_dic) / 5.8) ** 2)
        ppg_u = p_up * (0.65 * p_sys + 0.35 * p_dec + p_dic)
        ppg_u /= max(1e-6, ppg_u.max())
        ppg = ppg_base + ppg_amp * ppg_u

        beats[k, 0] = ppg
        beats[k, 1] = abp
        beats[k, 2] = ecg
    return beats


def ensure_gate_margins(gates, sens, F, Q, min_margin=0.05):
    gates = gates.copy()
    rng_fix = np.random.default_rng(173999)
    for p in range(4):
        for j in range(4):
            found = False
            for attempt in range(80):
                l1 = float(np.sum(np.abs(gates[p, j])))
                req = max(min_margin, 30.0 * 3e-5 * float(np.max(sens[p])) * l1)
                proj = np.abs(np.einsum("n,krn->kr", gates[p, j], F))
                vals = sens[p, :, None, None] * proj[None, :, :]
                bad = False
                for m in range(1, Q):
                    if np.any(np.abs(vals - m) < req):
                        bad = True
                        break
                if not bad:
                    found = True
                    break
                if attempt < 40:
                    gates[p, j] *= 1.031
                else:
                    # Slight deterministic nudge to separate simultaneous boundary collisions
                    gates[p, j] = gates[p, j] * 0.985 + rng_fix.normal(0.0, 0.04, 64)
            if not found:
                # Fine scale search within +-4% to guarantee >= 6x contract margin without shifting calibration
                best_cand = gates[p, j]
                best_ratio = 0.0
                for scale in np.linspace(0.96, 1.04, 401):
                    cand = gates[p, j] * scale
                    l1 = float(np.sum(np.abs(cand)))
                    eps = 3e-5 * float(np.max(sens[p])) * l1
                    proj = np.abs(np.einsum("n,krn->kr", cand, F))
                    vals = sens[p, :, None, None] * proj[None, :, :]
                    ratio = min(float(np.min(np.abs(vals - m))) for m in range(1, Q)) / max(1e-12, eps)
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_cand = cand
                gates[p, j] = best_cand
    return gates


def build_scored_route(diffmodel, alpha, spec, dials):
    rname, chs, tgt, dims, seed, gap_spec, srv_mode = spec
    rng = np.random.default_rng(seed)
    K, R, G, D, H, Q, W = dims
    C = len(chs)
    N = 16 * C
    rest = tgt in chs

    beats = make_phantom_beats(K, rng, spread=dials["spread"])
    gap = np.zeros(64, dtype=bool)
    if rest and gap_spec:
        for s, e in gap_spec:
            gap[s:e] = True

    atlas = beats[:, chs, :].copy()
    if rest:
        atlas[:, chs.index(tgt), gap] = 0.0

    raw_p = rng.standard_normal((R, 64))
    kern = np.exp(-0.5 * (np.arange(-3, 4) / 1.4) ** 2)
    kern /= np.linalg.norm(kern)
    probe = np.stack([np.convolve(raw_p[r], kern, mode="same") for r in range(R)])
    n = np.arange(64, dtype=np.float64)
    for r in range(R):
        sign = 1.0 if r == 0 else (-1.0 if r == 1 else 0.3)
        probe[r] = probe[r] + sign * 0.55 * np.sin(2 * math.pi * n / 64.0 + 0.4 * r)
    probe = (probe * dials["probe_std"]).astype(np.float32)

    dummy_pkt = dict(target=tgt, channels=np.array(chs, dtype=np.int64), atlas=atlas, gap=gap, probe=probe)
    paths, F = replay_paths(diffmodel, alpha, dummy_pkt)

    F_mean = F.mean(axis=1)
    Y = beats[:, tgt, :].copy()
    if not rest:
        yb = dials["y_blend"]
        Y = (1.0 - yb) * Y + yb * F_mean
        if dials["y_var"] > 0:
            for k in range(K):
                ph = rng.uniform(0, 2 * math.pi)
                bump = np.sin(2 * math.pi * n / 64.0 + ph) * 0.65 + np.cos(4 * math.pi * n / 64.0 + ph) * 0.35
                bump /= np.sqrt(np.mean(bump**2))
                Y[k] += dials["y_var"] * bump
    else:
        if dials["y_var"] > 0:
            for k in range(K):
                ph = rng.uniform(0, 2 * math.pi)
                bump = np.sin(2 * math.pi * n / 32.0 + ph) * 0.65 + np.cos(2 * math.pi * n / 64.0 + ph) * 0.35
                bg = bump[gap]
                bg /= max(1e-6, np.sqrt(np.mean(bg**2)))
                Y[k, gap] = F_mean[k, gap] + dials["y_var"] * bg

    init = rng.uniform(0.7, 1.3, K)
    init /= init.sum()

    cardio = np.zeros((4, K, K), dtype=np.float64)
    cs = dials["cardio_stay"]
    for p in range(4):
        for k0 in range(K):
            off = rng.uniform(0.4, 1.4, K)
            off[k0] = 0.0
            off /= off.sum()
            row = (1.0 - cs) * off
            row[k0] = cs
            cardio[p, k0] = row

    entry = rng.uniform(0.7, 1.3, D)
    entry /= entry.sum()

    hazard = np.zeros((4, D, H), dtype=np.float64)
    hz_s = dials["hz_scale"]
    for p in range(4):
        for d in range(D):
            for h in range(H - 1):
                hazard[p, d, h] = np.clip(hz_s * (0.20 + 0.14 * h) * rng.uniform(0.85, 1.15), 0.06, 0.85)
            hazard[p, d, H - 1] = 1.0

    change = np.zeros((4, D, D), dtype=np.float64)
    for p in range(4):
        for d in range(D):
            w = rng.uniform(0.5, 1.5, D)
            w[d] = 0.0
            change[p, d] = w / w.sum()

    prior = rng.uniform(0.75, 1.25, G)
    prior /= prior.sum()

    switch = np.zeros((4, D, G, G), dtype=np.float64)
    for p in range(4):
        for d in range(D):
            for g0 in range(G):
                if G == 1:
                    switch[p, d, g0, 0] = 1.0
                else:
                    stay_g = rng.uniform(0.25, 0.45)
                    row = np.full(G, (1.0 - stay_g) / (G - 1))
                    row[g0] = stay_g
                    switch[p, d, g0] = row

    gain = np.zeros((G, D, C), dtype=np.float64)
    delay = np.zeros((G, D, C), dtype=np.int64)
    for g in range(G):
        for d in range(D):
            for c in range(C):
                g_fac = 0.72 + 0.72 * g
                d_fac = 1.0 - 0.30 * d
                gain[g, d, c] = g_fac * d_fac * rng.uniform(0.96, 1.04)
                delay[g, d, c] = int(-3 + 3 * d - 2 * g + (c % 2))

    tap = rng.uniform(dials["tap_lo"], dials["tap_hi"], (4, D))

    index = np.zeros((4, C, 16), dtype=np.int64)
    base_grid = np.linspace(3, 57, 16)
    for p in range(4):
        for c in range(C):
            shift = ((p + c) % 4) - 1
            index[p, c] = np.clip(np.round(base_grid + shift).astype(np.int64), 0, 62)

    burstprob = np.zeros((4, D), dtype=np.float64)
    for p in range(4):
        for d in range(D):
            burstprob[p, d] = np.clip(dials["burst_base"] * (0.75 + 0.40 * d) * (0.92 + 0.05 * p), 0.04, 0.50)

    retry = np.zeros((4, W + 1), dtype=np.float64)
    for p in range(4):
        for z in range(W + 1):
            frac_z = z / max(1, W)
            retry[p, z] = min(0.55, dials["retry_max"] * (frac_z ** 1.2) * (0.94 + 0.02 * p))

    pickup = np.zeros((4, W + 1, N), dtype=np.float64)
    for p in range(4):
        pat = rng.normal(0.0, 1.0, N)
        pat /= max(1e-6, np.sqrt(np.mean(pat**2)))
        for z in range(1, W + 1):
            pickup[p, z] = dials["pickup_scale"] * (z / W) * (pat + 0.25 * rng.normal(0, 1, N))

    cov = np.zeros((4, 2, N, N), dtype=np.float64)
    idx_n = np.arange(N)
    for p in range(4):
        for u in range(2):
            sig = dials["sigma_y"] * (1.0 if u == 0 else dials["burst_mult"])
            rho = min(0.82, dials["corr_rho"] * (0.75 if u == 0 else 1.15))
            base_corr = rho ** np.abs(idx_n[:, None] - idx_n[None, :])
            if C > 1:
                ch_id = idx_n // 16
                same_ch = (ch_id[:, None] == ch_id[None, :]).astype(np.float64)
                pos_in = idx_n % 16
                cross = (0.35 if u == 1 else 0.18) * (0.75 ** np.abs(pos_in[:, None] - pos_in[None, :]))
                corr = same_ch * base_corr + (1.0 - same_ch) * cross
            else:
                corr = base_corr
            vals, vecs = np.linalg.eigh(corr)
            vals = np.maximum(vals, 0.15)
            corr = (vecs * vals) @ vecs.T
            d_inv = 1.0 / np.sqrt(np.diag(corr))
            corr = corr * d_inv[:, None] * d_inv[None, :]
            cov[p, u] = (sig**2) * corr

    sk = dials["style_skew"]
    if R == 2:
        style = np.array([0.5 + sk, 0.5 - sk], dtype=np.float64)
    else:
        style = np.array([0.38 + sk, 0.34, 0.28 - sk], dtype=np.float64)
    style = np.clip(style, 0.12, 0.88)
    style /= style.sum()

    gates = np.zeros((4, 4, 64), dtype=np.float64)
    F_mean_k = F.mean(axis=1)
    r_diff = (F[:, 0, :] - F[:, -1, :]).mean(axis=0)
    g_mean = F_mean_k.mean(axis=0)
    if float(np.linalg.norm(g_mean)) > 1e-6:
        r_diff = r_diff - (float(r_diff @ g_mean) / float(g_mean @ g_mean)) * g_mean
    rd_norm = float(np.linalg.norm(r_diff))
    if rd_norm > 1e-6:
        r_diff = r_diff / rd_norm

    for p in range(4):
        for j in range(4):
            center = 8 + 15 * j + ((p * 5) % 9) - 4
            w = np.exp(-0.5 * ((n - center) / 6.0) ** 2) * np.cos(0.22 * (n - center) + 0.8 * p)
            w += 0.40 * rng.normal(0, 1, 64) * np.exp(-0.5 * ((n - (63 - center)) / 9.0) ** 2)
            w /= max(1e-6, float(np.linalg.norm(w)))
            if R > 1 and j == 1:
                w = 0.20 * w + 0.98 * r_diff * (1.0 if p % 2 == 0 else -1.0)
                w /= max(1e-6, float(np.linalg.norm(w)))
            elif R > 1 and j == 3:
                w = 0.35 * w + 0.90 * r_diff * (-1.0 if p % 2 == 0 else 1.0)
                w /= max(1e-6, float(np.linalg.norm(w)))
            mean_proj = float(np.mean(np.abs(np.einsum("n,krn->kr", w, F))))
            w = w / max(1e-4, mean_proj) * (dials["gate_fill"] * Q)
            gates[p, j] = w

    sensitivity = np.zeros((4, D), dtype=np.float64)
    for p in range(4):
        for d in range(D):
            sensitivity[p, d] = dials["sens_scale"] * (0.92 + 0.16 * d / max(1, D - 1)) * (0.95 + 0.03 * p)

    gates = ensure_gate_margins(gates, sensitivity, F, Q, min_margin=0.05)

    dump = np.zeros((4, D), dtype=np.int64)
    for p in range(4):
        for d in range(D):
            dump[p, d] = min(Q - 1, max(1, 1 + ((d + p) % max(1, Q - 2))))

    link = np.zeros((4, 2, 2, 3), dtype=np.float64)
    lf = dials["link_flip"]
    le = dials["link_erase"]
    for p in range(4):
        for u in range(2):
            er = min(0.55, le * (1.0 if u == 0 else 1.75) * (0.94 + 0.04 * p))
            fl = min(0.32, lf * (1.0 if u == 0 else 1.90) * (0.95 + 0.04 * p))
            for b in range(2):
                fl_b = fl * (1.0 if b == 0 else 1.10)
                er_b = er * (1.0 if b == 0 else 0.94)
                cor = max(0.05, 1.0 - fl_b - er_b)
                s = cor + fl_b + er_b
                link[p, u, b, b] = cor / s
                link[p, u, b, 1 - b] = fl_b / s
                link[p, u, b, 2] = er_b / s

    service = np.zeros((4, G, D, 2), dtype=np.int64)
    for p in range(4):
        for g in range(G):
            for d in range(D):
                if srv_mode == "tight":
                    service[p, g, d, 0] = 2 if (g == 0 or p % 2 == 0) else 1
                    service[p, g, d, 1] = 1 if (d == 0 and p % 2 == 0) else 0
                elif srv_mode == "pressure":
                    service[p, g, d, 0] = 2 if (g == 0 or d == 0) else 1
                    service[p, g, d, 1] = 1 if (g == 0 and d == 0) else 0
                elif srv_mode == "cascade":
                    service[p, g, d, 0] = 2 if (d == 0 or p % 2 == 0) else 1
                    service[p, g, d, 1] = 0
                elif srv_mode == "aging":
                    service[p, g, d, 0] = 2 if (d < 2 or p % 2 == 0) else 1
                    service[p, g, d, 1] = 1 if (g == 0 and d == 0) else 0
                elif srv_mode == "drought":
                    service[p, g, d, 0] = 1 if (p == 3 and g == 1) else (3 if (g == 0 and d == 0) else 2)
                    service[p, g, d, 1] = 1 if (g == 0 and p % 2 == 0) else 0

    packet = dict(
        target=int(tgt), channels=np.array(chs, dtype=np.int64),
        atlas=atlas, gap=gap, probe=probe,
        init=init, cardio=cardio, entry=entry, hazard=hazard, change=change,
        prior=prior, switch=switch, gain=gain, delay=delay, tap=tap, index=index,
        burstprob=burstprob, cov=cov, style=style, capacity=int(Q), alarm=int(W),
        gates=gates, sensitivity=sensitivity, link=link, dump=dump, service=service,
        pickup=pickup, retry=retry,
    )
    verify_packet_contract(packet, F)
    sim = simulate_deployment(packet, F, B=1024, T=16, seed=seed + 9000)
    return dict(
        name=rname,
        family=ROUTE_FAMILIES[rname],
        packet=packet,
        ref_paths=paths,
        F=F,
        Y=Y,
        sim=sim,
        ceilings=CONTRACT_CEILINGS[rname],
    )


def _make_small_cal_packet(diffmodel, alpha, name, chs, tgt, dims, seed, gap_spec=None, equal_atlas=False):
    rng = np.random.default_rng(seed)
    K, R, G, D, H, Q, W = dims
    C = len(chs)
    N = 16 * C
    rest = tgt in chs

    beats = make_phantom_beats(K, rng, spread=1.15)
    if equal_atlas and K >= 2:
        # Make candidate 0 and 1 identical in observed atlas to test "Keep equal-looking candidates distinct"
        beats[1] = beats[0].copy()

    gap = np.zeros(64, dtype=bool)
    if rest and gap_spec:
        for s, e in gap_spec:
            gap[s:e] = True
    atlas = beats[:, chs, :].copy()
    if rest:
        atlas[:, chs.index(tgt), gap] = 0.0

    probe = rng.normal(0.0, 0.42, (R, 64)).astype(np.float32)
    dummy_pkt = dict(target=tgt, channels=np.array(chs, dtype=np.int64), atlas=atlas, gap=gap, probe=probe)
    paths, F = replay_paths(diffmodel, alpha, dummy_pkt)

    def rprob(shape):
        x = rng.uniform(0.25, 1.0, shape)
        return x / x.sum(axis=-1, keepdims=True)

    init = rprob((K,))
    cardio = rprob((4, K, K))
    entry = rprob((D,))
    hazard = rng.uniform(0.25, 0.65, (4, D, H))
    hazard[:, :, H - 1] = 1.0
    change = np.zeros((4, D, D), dtype=np.float64)
    for p in range(4):
        for d in range(D):
            w = rng.uniform(0.3, 1.0, D)
            w[d] = 0.0
            change[p, d] = w / w.sum()
    prior = rprob((G,))
    switch = rprob((4, D, G, G))
    gain = rng.uniform(0.55, 1.45, (G, D, C))
    delay = rng.integers(-5, 6, (G, D, C), dtype=np.int64)
    tap = rng.uniform(0.18, 0.48, (4, D))
    index = rng.integers(0, 63, (4, C, 16), dtype=np.int64)
    # Force exact boundary endpoints 0 and 62 in index to stress aperture boundary indexing
    index[0, 0, 0] = 0
    index[0, 0, -1] = 62
    burstprob = rng.uniform(0.12, 0.36, (4, D))
    retry = np.zeros((4, W + 1), dtype=np.float64)
    for p in range(4):
        for z in range(W + 1):
            retry[p, z] = 0.40 * (z / max(1, W))
    pickup = rng.normal(0.0, 0.30, (4, W + 1, N))
    pickup[:, 0, :] = 0.0

    cov = np.zeros((4, 2, N, N), dtype=np.float64)
    for p in range(4):
        for u in range(2):
            A = rng.normal(0.0, 0.14 if u == 0 else 0.36, (N, N))
            cov[p, u] = A @ A.T + (0.06 if u == 0 else 0.22) * np.eye(N)

    style = rprob((R,))
    gates = rng.normal(0.0, 0.85, (4, 4, 64))
    sensitivity = rng.uniform(0.75, 1.65, (4, D))
    gates = ensure_gate_margins(gates, sensitivity, F, Q, min_margin=0.06)

    dump = rng.integers(0, Q, (4, D), dtype=np.int64)
    if Q >= 2 and D >= 2:
        dump[0, 0] = 0
        dump[0, 1] = Q - 1

    link = np.zeros((4, 2, 2, 3), dtype=np.float64)
    for p in range(4):
        for u in range(2):
            for b in range(2):
                fl = 0.08 if u == 0 else 0.20
                er = 0.18 if u == 0 else 0.34
                cor = 1.0 - fl - er
                link[p, u, b, b] = cor
                link[p, u, b, 1 - b] = fl
                link[p, u, b, 2] = er

    service = rng.integers(0, 3, (4, G, D, 2), dtype=np.int64)
    service[:, :, :, 0] = np.maximum(1, service[:, :, :, 0])
    if W >= 4:
        service[0, 0, 0, 0] = 4

    packet = dict(
        target=int(tgt), channels=np.array(chs, dtype=np.int64),
        atlas=atlas, gap=gap, probe=probe,
        init=init, cardio=cardio, entry=entry, hazard=hazard, change=change,
        prior=prior, switch=switch, gain=gain, delay=delay, tap=tap, index=index,
        burstprob=burstprob, cov=cov, style=style, capacity=int(Q), alarm=int(W),
        gates=gates, sensitivity=sensitivity, link=link, dump=dump, service=service,
        pickup=pickup, retry=retry,
    )
    verify_packet_contract(packet, F)
    return packet, paths, F


def _run_exact_cal(packet, F, y_all, sym_all):
    T, B = y_all.shape[0], y_all.shape[1]
    K = packet["atlas"].shape[0]
    R = packet["probe"].shape[0]
    Q = int(packet["capacity"])
    ef = ExactFilter(packet, F)
    em = np.zeros((T, B, K, R, Q), dtype=np.float64)
    er = np.zeros((T, B, 6), dtype=np.float64)
    for t in range(T):
        em[t], er[t] = ef.step(y_all[t], sym_all[t])
    return em, er


def build_calibration_streams(diffmodel, alpha):
    """Build 6 small adversarial calibration streams (B<=4, K<=3, R<=2, T<=6), including repetition & perm/prefix."""
    streams = []

    # 1. Translation with full coupling (shunt, late bit, tap, pickup, retry, switch, reserve)
    p1, paths1, F1 = _make_small_cal_packet(
        diffmodel, alpha, "cal_01_translation_shunt_latebit",
        chs=[0], tgt=2, dims=(3, 2, 2, 2, 2, 5, 2), seed=90101,
    )
    s1 = simulate_deployment(p1, F1, B=4, T=6, seed=91101)
    m1, r1 = _run_exact_cal(p1, F1, s1["y"], s1["symbols"])
    streams.append(dict(
        name="cal_01_translation_shunt_latebit",
        packet=p1, ref_paths=paths1, F=F1,
        y=s1["y"], symbols=s1["symbols"],
        exact_mass=m1, exact_risk=r1,
        check_generate=True,
    ))

    # 2. Restoration + pressure [25, 230] mmHg + split gap + D=3 + W=3
    p2, paths2, F2 = _make_small_cal_packet(
        diffmodel, alpha, "cal_02_restoration_gap_pressure",
        chs=[0, 1, 2], tgt=1, dims=(3, 2, 2, 3, 2, 6, 3), seed=90102,
        gap_spec=[(0, 8), (22, 38), (58, 64)],
    )
    s2 = simulate_deployment(p2, F2, B=3, T=6, seed=91102)
    m2, r2 = _run_exact_cal(p2, F2, s2["y"], s2["symbols"])
    streams.append(dict(
        name="cal_02_restoration_gap_pressure",
        packet=p2, ref_paths=paths2, F=F2,
        y=s2["y"], symbols=s2["symbols"],
        exact_mass=m2, exact_risk=r2,
        check_generate=True,
    ))

    # 3. Minimal boundary Q=2, W=1, H=1, G=1, R=1 (forced exit every beat, binary charge, immediate reserve)
    p3, paths3, F3 = _make_small_cal_packet(
        diffmodel, alpha, "cal_03_boundary_q2_w1_h1",
        chs=[1], tgt=2, dims=(2, 1, 1, 2, 1, 2, 1), seed=90103,
    )
    s3 = simulate_deployment(p3, F3, B=4, T=6, seed=91103)
    m3, r3 = _run_exact_cal(p3, F3, s3["y"], s3["symbols"])
    streams.append(dict(
        name="cal_03_boundary_q2_w1_h1",
        packet=p3, ref_paths=paths3, F=F3,
        y=s3["y"], symbols=s3["symbols"],
        exact_mass=m3, exact_risk=r3,
        check_generate=False,
    ))

    # 4. Maximal boundary Q=7, W=4, H=3, D=3, G=2, C=3 + equal-looking atlas candidates
    p4, paths4, F4 = _make_small_cal_packet(
        diffmodel, alpha, "cal_04_boundary_q7_w4_h3_equal_atlas",
        chs=[0, 1, 2], tgt=0, dims=(3, 2, 2, 3, 3, 7, 4), seed=90104,
        gap_spec=[(14, 34)], equal_atlas=True,
    )
    s4 = simulate_deployment(p4, F4, B=2, T=6, seed=91104)
    m4, r4 = _run_exact_cal(p4, F4, s4["y"], s4["symbols"])
    streams.append(dict(
        name="cal_04_boundary_q7_w4_h3_equal_atlas",
        packet=p4, ref_paths=paths4, F=F4,
        y=s4["y"], symbols=s4["symbols"],
        exact_mass=m4, exact_risk=r4,
        check_generate=False,
    ))

    # 5. Episode permutation + causal prefix divergence of cal_01:
    #    t=0..2 equals cal_01 permuted by perm=[2, 0, 3, 1]; t=3..5 diverges drastically!
    perm = np.array([2, 0, 3, 1], dtype=np.int64)
    y5 = s1["y"][:, perm, :].copy()
    sym5 = s1["symbols"][:, perm, :].copy()
    rng_div = np.random.default_rng(99905)
    y5[3:] = rng_div.normal(0.0, 2.2, y5[3:].shape)
    sym5[3:] = rng_div.integers(0, 3, sym5[3:].shape, dtype=np.int64)
    m5, r5 = _run_exact_cal(p1, F1, y5, sym5)
    streams.append(dict(
        name="cal_05_perm_and_prefix_of_cal_01",
        packet=p1, ref_paths=paths1, F=F1,
        y=y5, symbols=sym5,
        exact_mass=m5, exact_risk=r5,
        check_generate=False,
        perm_of_cal01=perm,
        prefix_len=3,
    ))

    # 6. Exact repetition of cal_01 after running cal_02..cal_05 (state reset & determinism check)
    streams.append(dict(
        name="cal_06_repeat_reset_of_cal_01",
        packet=p1, ref_paths=paths1, F=F1,
        y=s1["y"], symbols=s1["symbols"],
        exact_mass=m1, exact_risk=r1,
        check_generate=False,
        repeat_of_cal01=True,
    ))

    return streams


def build_scored_deployments(diffmodel, alpha):
    """Build all 12 scored deployments (B=1024, T=16) covering all 12 CONTRACT.md routes."""
    out = []
    for spec in ROUTE_SPECS:
        rname = spec[0]
        out.append(build_scored_route(diffmodel, alpha, spec, ROUTE_DIALS[rname]))
    return out
