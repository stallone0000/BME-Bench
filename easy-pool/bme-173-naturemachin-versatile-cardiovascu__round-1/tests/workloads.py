"""Independent adversarial calibration streams and 12-route synthetic physiological deployments."""
import numpy as np
from reference import (
    ROUTES,
    ExactReferenceFilter,
    simulate_stream,
    verify_deposit_margin,
)


def enforce_deposit_margin(F, gates, sensitivity, Q, rng, eps=6e-5):
    gates = gates.copy()
    for p in range(4):
        for j in range(4):
            g0 = gates[p, j].copy()
            found = False
            for trial in range(120):
                if trial == 0:
                    g_try = g0
                elif trial < 60:
                    sc = 1.0 + ((trial + 1) // 2) * 0.004 * (1 if trial % 2 == 0 else -1)
                    g_try = g0 * sc
                else:
                    g_try = g0 * rng.uniform(0.85, 1.15) + rng.standard_normal(64) * (0.04 * np.std(g0))
                l1 = float(np.sum(np.abs(g_try)))
                proj = np.abs(np.einsum("n,krn->kr", g_try, F))
                ok = True
                for d in range(sensitivity.shape[1]):
                    sens = float(sensitivity[p, d])
                    val = sens * proj
                    dv = sens * eps * l1 + 1e-9
                    lo = np.minimum(Q - 1, np.floor(np.maximum(0.0, val - dv)))
                    hi = np.minimum(Q - 1, np.floor(val + dv))
                    if np.any(lo != hi):
                        ok = False
                        break
                if ok:
                    gates[p, j] = g_try
                    found = True
                    break
            if not found:
                for _ in range(250):
                    g_try = g0 * rng.uniform(0.7, 1.3) + rng.standard_normal(64) * (0.08 * np.std(g0))
                    l1 = float(np.sum(np.abs(g_try)))
                    proj = np.abs(np.einsum("n,krn->kr", g_try, F))
                    ok = True
                    for d in range(sensitivity.shape[1]):
                        sens = float(sensitivity[p, d])
                        val = sens * proj
                        dv = sens * 3.5e-5 * l1 + 1e-9
                        lo = np.minimum(Q - 1, np.floor(np.maximum(0.0, val - dv)))
                        hi = np.minimum(Q - 1, np.floor(val + dv))
                        if np.any(lo != hi):
                            ok = False
                            break
                    if ok:
                        gates[p, j] = g_try
                        break
    return gates


def synth_diverse_phantom(rng, ref_dm, chs, tgt, K, ecg_div=1.0, ppg_div=1.0, abp_div=1.0, rest_gap=None):
    """Synthesize K physiological (PPG, ABP, ECG) triplets at 64 Hz with R-peak trigger at sample 14."""
    n = np.arange(64, dtype=np.float64)
    ecg_base = np.zeros((K, 64), dtype=np.float64)
    for k in range(K):
        hr_s = 1.0 + ecg_div * rng.uniform(-0.18, 0.18)
        r_pos = 14.0 + ecg_div * rng.uniform(-1.3, 1.3)
        r_amp = 0.90 + ecg_div * rng.uniform(-0.55, 0.85)
        r_w = 1.25 + ecg_div * rng.uniform(-0.25, 0.65)
        p_amp = 0.10 + ecg_div * rng.uniform(-0.08, 0.12)
        p_pos = 7.2 + ecg_div * rng.uniform(-1.8, 1.8)
        q_amp = -0.10 + ecg_div * rng.uniform(-0.16, 0.08)
        s_amp = -0.20 + ecg_div * rng.uniform(-0.28, 0.16)
        t_pos = 31.0 * hr_s + ecg_div * rng.uniform(-4.5, 4.5)
        t_amp = 0.22 + ecg_div * rng.uniform(-0.42, 0.42)
        t_w = 4.6 + ecg_div * rng.uniform(-1.2, 2.2)
        st = ecg_div * rng.uniform(-0.16, 0.16)
        base_dc = ecg_div * rng.uniform(-0.08, 0.08)
        ecg_base[k] = (
            base_dc
            + p_amp * np.exp(-0.5 * ((n - p_pos) / 2.3) ** 2)
            + q_amp * np.exp(-0.5 * ((n - (r_pos - 1.7)) / 0.85) ** 2)
            + r_amp * np.exp(-0.5 * ((n - r_pos) / r_w) ** 2)
            + s_amp * np.exp(-0.5 * ((n - (r_pos + 1.8)) / 0.95) ** 2)
            + st * np.exp(-0.5 * ((n - 22.0) / 4.8) ** 2)
            + t_amp * np.exp(-0.5 * ((n - t_pos) / t_w) ** 2)
        )

    pr_k = rng.standard_normal((K, 64)).astype(np.float32) * 0.9
    ppg = np.zeros((K, 64), dtype=np.float64)
    abp = np.zeros((K, 64), dtype=np.float64)
    for k in range(K):
        _, fp = ref_dm.replay(0, [2], ecg_base[k:k + 1, None, :], np.zeros(64, bool), pr_k[k:k + 1])
        _, fb = ref_dm.replay(1, [2], ecg_base[k:k + 1, None, :], np.zeros(64, bool), pr_k[k:k + 1])
        p_shift = int(round(ppg_div * rng.uniform(-2.0, 2.0)))
        fp_s = np.roll(fp[0, 0], p_shift)
        ppg[k] = (
            fp_s * (1.0 + ppg_div * rng.uniform(-0.28, 0.34))
            + ppg_div * rng.uniform(-0.18, 0.18)
            + ppg_div * rng.uniform(-0.14, 0.14) * np.exp(-0.5 * ((n - 34.0) / 11.0) ** 2)
        )
        b_shift = int(round(abp_div * rng.uniform(-2.0, 2.0)))
        fb_s = np.roll(fb[0, 0], b_shift)
        abp[k] = (
            fb_s * (1.0 + abp_div * rng.uniform(-0.28, 0.34))
            + abp_div * rng.uniform(-0.22, 0.24)
            + abp_div * rng.uniform(-0.14, 0.14) * np.exp(-0.5 * ((n - 28.0) / 10.0) ** 2)
        )
        abp[k] = np.clip(abp[k], (45.0 - 95.0) / 32.0, (200.0 - 95.0) / 32.0)

    beats = np.stack([ppg, abp, ecg_base], axis=1)
    atlas = beats[:, list(chs), :].copy()
    gap = np.zeros(64, dtype=bool)
    if rest_gap is not None:
        gap[rest_gap[0]:rest_gap[1]] = True
        atlas[:, list(chs).index(tgt), gap] = 0.0
    return beats, atlas, gap


def make_route_packet(rng, chs, tgt, atlas, gap, probe, F, Y_orig, p):
    K, C, _ = atlas.shape
    R = probe.shape[0]
    G, D, H, Q = p["G"], p["D"], p["H"], p["Q"]
    N = 16 * C

    init = rng.dirichlet(np.full(K, 4.0))
    stay_k = p["cardio_stay"]
    cardio = np.zeros((4, K, K), dtype=np.float64)
    for ph in range(4):
        for k0 in range(K):
            off = rng.dirichlet(np.full(K, 2.2))
            row = (1.0 - stay_k) * off
            row[k0] += stay_k
            cardio[ph, k0] = row / row.sum()

    entry = rng.dirichlet(np.full(D, 4.0))
    hazard = np.zeros((4, D, H), dtype=np.float64)
    hz0 = p.get("hz0", 0.08)
    for ph in range(4):
        for d in range(D):
            if H == 3:
                hazard[ph, d, 0] = np.clip(hz0 * rng.uniform(0.75, 1.25), 0.03, 0.40)
                hazard[ph, d, 1] = np.clip(hz0 * 3.0 * rng.uniform(0.80, 1.20), 0.14, 0.72)
                hazard[ph, d, 2] = 1.0
            elif H == 2:
                hazard[ph, d, 0] = np.clip(hz0 * 2.5, 0.08, 0.65)
                hazard[ph, d, 1] = 1.0
            else:
                hazard[ph, d, 0] = 1.0

    change = np.zeros((4, D, D), dtype=np.float64)
    for ph in range(4):
        for d in range(D):
            v = rng.uniform(0.3, 1.0, D)
            v[d] = 0.0
            change[ph, d] = v / v.sum()

    prior = rng.dirichlet(np.full(G, 4.0))
    switch = np.zeros((4, D, G, G), dtype=np.float64)
    for ph in range(4):
        for d in range(D):
            if G == 2:
                sw_p = 0.78 if (d + ph) % 2 == 0 else 0.22
                switch[ph, d] = [[sw_p, 1.0 - sw_p], [1.0 - sw_p, sw_p]]
            else:
                switch[ph, d] = 1.0

    gain = np.zeros((G, D, C), dtype=np.float64)
    delay = np.zeros((G, D, C), dtype=np.int64)
    base_gains = [1.10, 0.74, 0.46][:D]
    for g in range(G):
        for d in range(D):
            for c in range(C):
                g_mul = 1.0 if g == 0 else rng.uniform(0.75, 1.28)
                gain[g, d, c] = base_gains[d] * g_mul * rng.uniform(0.93, 1.07)
                delay[g, d, c] = int(rng.integers(-3, 4)) if d > 0 else int(rng.integers(-1, 2))

    tap_b = p["tap"]
    tap = np.clip(rng.uniform(tap_b * 0.85, tap_b * 1.15, (4, D)), 0.20, 0.55)

    index = np.zeros((4, C, 16), dtype=np.int64)
    for ph in range(4):
        for c in range(C):
            base_ix = np.linspace(2 + ph, 58 + (ph % 4), 16).round().astype(np.int64)
            index[ph, c] = np.clip(base_ix, 0, 62)

    bp_s = p["burst"]
    burstprob = np.zeros((4, D), dtype=np.float64)
    for ph in range(4):
        for d in range(D):
            mult = [0.45, 1.0, 1.55][d] if D == 3 else [0.6, 1.4][d]
            burstprob[ph, d] = np.clip(bp_s * mult * rng.uniform(0.85, 1.15), 0.05, 0.65)

    sig0 = p["sigma0"]
    sig1 = sig0 * p.get("burst_mul", 2.8)
    cov = np.zeros((4, 2, N, N), dtype=np.float64)
    t_idx = np.arange(N)
    for ph in range(4):
        for u, sg in ((0, sig0), (1, sig1)):
            rho = 0.42 if u == 0 else 0.74
            pos_in_c = t_idx % 16
            ch_id = t_idx // 16
            dist = np.abs(pos_in_c[:, None] - pos_in_c[None, :])
            same_c = ch_id[:, None] == ch_id[None, :]
            corr = np.where(same_c, rho ** dist, (0.26 if u == 0 else 0.54) * (0.85 ** dist))
            M = rng.standard_normal((N, 4)) * (0.12 if u == 0 else 0.25)
            mat = (sg ** 2) * (corr + 0.15 * (M @ M.T) / 4.0 + 0.05 * np.eye(N))
            cov[ph, u] = 0.5 * (mat + mat.T)

    style = rng.dirichlet(np.full(R, 4.5))

    gates = np.zeros((4, 4, 64), dtype=np.float64)
    n_ax = np.arange(64, dtype=np.float64)
    for ph in range(4):
        for j in range(4):
            center = [13.0, 25.0, 35.0, 47.0][j] + (ph - 1.5) * 2.5
            win = np.exp(-0.5 * ((n_ax - center) / 6.5) ** 2)
            sgn = np.cos(0.24 * (n_ax - center) + 0.8 * j + 0.5 * ph)
            gvec = win * sgn
            proj_med = float(np.median(np.abs(F @ gvec))) + 1e-4
            gates[ph, j] = gvec / proj_med

    sens_q = p["sens_q"]
    dc = p["d_contrast"]
    sensitivity = np.zeros((4, D), dtype=np.float64)
    for ph in range(4):
        pmul = [1.18, 0.85, 1.24, 0.78][ph]
        for d in range(D):
            sensitivity[ph, d] = sens_q * Q * pmul * dc[d]

    gates = enforce_deposit_margin(F, gates, sensitivity, Q, rng, eps=6e-5)
    assert verify_deposit_margin(F, gates, sensitivity, Q, eps=3e-5)

    err0, era0 = p["link_err0"], p["link_era0"]
    err1, era1 = p["link_err1"], p["link_era1"]
    link = np.zeros((4, 2, 2, 3), dtype=np.float64)
    for ph in range(4):
        for u, er, ea in ((0, err0, era0), (1, err1, era1)):
            c_p = max(0.05, 1.0 - er - ea)
            link[ph, u, 0] = [c_p, er, ea]
            link[ph, u, 1] = [er, c_p, ea]
            link[ph, u] /= link[ph, u].sum(axis=-1, keepdims=True)

    F_mean = F.mean(axis=1)
    Y_clean = F_mean + p["y_blend"] * (Y_orig - F_mean)
    tj = p["target_jitter"]
    if tj > 0.0:
        freq = np.linspace(0, 2 * np.pi, 64)
        for k in range(K):
            ph_j = rng.uniform(0, 2 * np.pi, 4)
            amps = rng.standard_normal(4) * np.array([1.0, 0.7, 0.45, 0.25])
            s = sum(amps[m] * np.sin((m + 1) * freq + ph_j[m]) for m in range(4))
            s = s / (np.sqrt(np.mean(s * s)) + 1e-8) * tj
            Y_clean[k] += s
    if tgt == 1:
        Y_clean = np.clip(Y_clean, (40.0 - 95.0) / 32.0, (205.0 - 95.0) / 32.0)

    pkt = dict(
        target=int(tgt),
        channels=np.array(chs, dtype=np.int64),
        atlas=atlas,
        gap=gap,
        probe=probe,
        init=init,
        cardio=cardio,
        entry=entry,
        hazard=hazard,
        change=change,
        prior=prior,
        switch=switch,
        gain=gain,
        delay=delay,
        tap=tap,
        index=index,
        burstprob=burstprob,
        cov=cov,
        style=style,
        capacity=int(Q),
        alarm=int(p["alarm"]),
        gates=gates,
        sensitivity=sensitivity,
        link=link,
    )
    return pkt, Y_clean


# Locked calibrated configurations for all 12 independent synthetic adversarial routes
DEPLOYMENT_CONFIGS = {
    "P->E": {
        "seed": 9200,
        "spec": {"K": 8, "R": 3, "Q": 7, "alarm": 3, "ecg_div": 1.15, "ppg_div": 0.9, "abp_div": 1.0, "probe_std": 1.4},
        "params": {
            "G": 2, "D": 3, "H": 3, "Q": 7, "alarm": 3,
            "sigma0": 0.06850204370498428, "tap": 0.4, "burst": 0.22, "burst_mul": 2.9,
            "cardio_stay": 0.005, "sens_q": 0.35391302749706116,
            "d_contrast": [1.284778321771384, 0.934907812166541, 0.6338564434367924],
            "link_err0": 0.15857854618814826, "link_era0": 0.3171570923762965,
            "link_err1": 0.24, "link_era1": 0.42, "y_blend": 0.55, "target_jitter": 0.10614183982561572,
        },
    },
    "E->P": {
        "seed": 9261,
        "spec": {"K": 8, "R": 3, "Q": 6, "alarm": 2, "ecg_div": 1.55, "ppg_div": 0.55, "abp_div": 1.0, "probe_std": 0.22},
        "params": {
            "G": 2, "D": 3, "H": 3, "Q": 6, "alarm": 2,
            "sigma0": 0.13458824700547548, "tap": 0.4, "burst": 0.1936, "burst_mul": 2.9,
            "cardio_stay": 0.005, "sens_q": 0.5468743803596592,
            "d_contrast": [1.7015764, 0.9035104039174606, 0.5834390125000002],
            "link_err0": 0.05541863266647, "link_era0": 0.11083726533294,
            "link_err1": 0.2208, "link_era1": 0.3864, "y_blend": 0.14449724152065307, "target_jitter": 0.0,
        },
    },
    "PE->B": {
        "seed": 9322,
        "spec": {"K": 7, "R": 2, "Q": 5, "alarm": 2, "ecg_div": 0.8, "ppg_div": 0.72, "abp_div": 0.36, "probe_std": 0.22},
        "params": {
            "G": 2, "D": 3, "H": 3, "Q": 5, "alarm": 2,
            "sigma0": 0.5199699102097606, "tap": 0.4, "burst": 0.1, "burst_mul": 2.9,
            "cardio_stay": 0.19837390469448307, "sens_q": 0.6184092341966582,
            "d_contrast": [1.460903017480192, 0.7263388333711362, 0.7263388333711362],
            "link_err0": 0.008058470439482475, "link_era0": 0.01611694087896495,
            "link_err1": 0.12, "link_era1": 0.22, "y_blend": 0.0, "target_jitter": 0.0,
        },
    },
    "B->E": {
        "seed": 9383,
        "spec": {"K": 8, "R": 3, "Q": 6, "alarm": 3, "ecg_div": 1.15, "ppg_div": 1.0, "abp_div": 1.25, "probe_std": 1.45},
        "params": {
            "G": 2, "D": 3, "H": 3, "Q": 6, "alarm": 3,
            "sigma0": 0.24845033676550465, "tap": 0.4, "burst": 0.12, "burst_mul": 2.9,
            "cardio_stay": 0.005, "sens_q": 0.4022810029117853,
            "d_contrast": [1.4457073600000006, 0.8981240320000001, 0.3887441920000002],
            "link_err0": 0.00357251304503863, "link_era0": 0.00714502609007726,
            "link_err1": 0.14552520032256003, "link_era1": 0.26, "y_blend": 0.55, "target_jitter": 0.17947931489075708,
        },
    },
    "BE->P": {
        "seed": 9444,
        "spec": {"K": 8, "R": 3, "Q": 4, "alarm": 2, "ecg_div": 1.15, "ppg_div": 1.05, "abp_div": 1.1, "probe_std": 1.35},
        "params": {
            "G": 2, "D": 3, "H": 3, "Q": 4, "alarm": 2,
            "sigma0": 0.59143749774591, "tap": 0.4, "burst": 0.1, "burst_mul": 2.9,
            "cardio_stay": 0.7237400689253572, "sens_q": 0.26264755437169696,
            "d_contrast": [1.0517959134435657, 0.9913673477594057, 0.9395714343158401],
            "link_err0": 0.001, "link_era0": 0.002,
            "link_err1": 0.12, "link_era1": 0.22, "y_blend": 0.45, "target_jitter": 0.0,
        },
    },
    "E->B": {
        "seed": 9505,
        "spec": {"K": 7, "R": 3, "Q": 5, "alarm": 2, "ecg_div": 1.55, "ppg_div": 1.0, "abp_div": 1.05, "probe_std": 1.5},
        "params": {
            "G": 2, "D": 3, "H": 3, "Q": 5, "alarm": 2,
            "sigma0": 3.5, "tap": 0.4, "burst": 0.12, "burst_mul": 2.9,
            "cardio_stay": 0.8379882333115254, "sens_q": 0.19659044842595988,
            "d_contrast": [1.0241312280587351, 0.996782502925502, 0.9758687719412646],
            "link_err0": 0.0031820199746716814, "link_era0": 0.006364039949343363,
            "link_err1": 0.14, "link_era1": 0.24, "y_blend": 0.35, "target_jitter": 0.1529194393255368,
        },
    },
    "PE->E": {
        "seed": 9566,
        "spec": {"K": 8, "R": 3, "Q": 7, "alarm": 3, "ecg_div": 1.0, "ppg_div": 0.9, "abp_div": 1.0, "probe_std": 0.8, "gap_range": [12, 42]},
        "params": {
            "G": 2, "D": 3, "H": 3, "Q": 7, "alarm": 3,
            "sigma0": 0.15225324918461908, "tap": 0.4, "burst": 0.22, "burst_mul": 2.9,
            "cardio_stay": 0.005, "sens_q": 0.2944468087777418,
            "d_contrast": [1.266097906, 0.93613650256, 0.6274629316000001],
            "link_err0": 0.09476668305616118, "link_era0": 0.18953336611232235,
            "link_err1": 0.24, "link_era1": 0.42, "y_blend": 0.55, "target_jitter": 0.15970313213991846,
        },
    },
    "B->B": {
        "seed": 9627,
        "spec": {"K": 8, "R": 3, "Q": 5, "alarm": 2, "ecg_div": 1.0, "ppg_div": 1.0, "abp_div": 0.95, "probe_std": 0.78, "gap_range": [16, 46]},
        "params": {
            "G": 2, "D": 3, "H": 3, "Q": 5, "alarm": 2,
            "sigma0": 0.11483760003267164, "tap": 0.4, "burst": 0.12, "burst_mul": 2.9,
            "cardio_stay": 0.5044506056094642, "sens_q": 0.92,
            "d_contrast": [2.6, 0.05, 0.05],
            "link_err0": 0.06766275281012618, "link_era0": 0.16915688202531556,
            "link_err1": 0.14, "link_era1": 0.24, "y_blend": 0.3299302964161909, "target_jitter": 0.09621214653531279,
        },
    },
    "PBE->P": {
        "seed": 9688,
        "spec": {"K": 8, "R": 3, "Q": 5, "alarm": 2, "ecg_div": 1.0, "ppg_div": 1.0, "abp_div": 1.0, "probe_std": 1.15, "gap_range": [16, 46]},
        "params": {
            "G": 2, "D": 3, "H": 3, "Q": 5, "alarm": 2,
            "sigma0": 0.17392131945167577, "tap": 0.4, "burst": 0.19712000000000002, "burst_mul": 2.9,
            "cardio_stay": 0.005, "sens_q": 0.92,
            "d_contrast": [2.6, 0.05, 0.05],
            "link_err0": 0.191158382869124, "link_era0": 0.382316765738248,
            "link_err1": 0.216, "link_era1": 0.378, "y_blend": 0.45, "target_jitter": 0.09438750893776389,
        },
    },
    "PBE->B": {
        "seed": 9749,
        "spec": {"K": 8, "R": 3, "Q": 7, "alarm": 2, "ecg_div": 1.0, "ppg_div": 1.0, "abp_div": 1.0, "probe_std": 0.75, "gap_range": [16, 46]},
        "params": {
            "G": 2, "D": 3, "H": 3, "Q": 7, "alarm": 2,
            "sigma0": 0.32577957199579954, "tap": 0.4, "burst": 0.12, "burst_mul": 2.9,
            "cardio_stay": 0.005, "sens_q": 0.38,
            "d_contrast": [1.3450252509999996, 0.9233277220000001, 0.5246318764000002],
            "link_err0": 0.002, "link_era0": 0.005,
            "link_err1": 0.12, "link_era1": 0.22, "y_blend": 0.05888804256231634, "target_jitter": 0.0,
        },
    },
    "P->P": {
        "seed": 9810,
        "spec": {"K": 8, "R": 3, "Q": 6, "alarm": 2, "ecg_div": 1.0, "ppg_div": 1.3, "abp_div": 1.0, "probe_std": 1.55, "gap_range": [20, 44]},
        "params": {
            "G": 2, "D": 3, "H": 3, "Q": 6, "alarm": 2,
            "sigma0": 2.13736814393097, "tap": 0.4, "burst": 0.14, "burst_mul": 2.9,
            "cardio_stay": 0.92, "sens_q": 0.62,
            "d_contrast": [1.55, 0.9, 0.35],
            "link_err0": 0.006, "link_era0": 0.012,
            "link_err1": 0.15, "link_era1": 0.28, "y_blend": 0.45, "target_jitter": 0.15278586719943277,
        },
    },
    "PBE->E": {
        "seed": 9871,
        "spec": {"K": 8, "R": 3, "Q": 6, "alarm": 3, "ecg_div": 1.05, "ppg_div": 1.0, "abp_div": 1.0, "probe_std": 1.0, "gap_range": [10, 38]},
        "params": {
            "G": 2, "D": 3, "H": 3, "Q": 6, "alarm": 3,
            "sigma0": 0.2053850766155934, "tap": 0.4, "burst": 0.1936, "burst_mul": 2.9,
            "cardio_stay": 0.005, "sens_q": 0.41265196723920144,
            "d_contrast": [1.141690369744, 0.96779764324, 0.8067858594399999],
            "link_err0": 0.07047330158906062, "link_era0": 0.14094660317812124,
            "link_err1": 0.2208, "link_era1": 0.3864, "y_blend": 0.55, "target_jitter": 0.12956090359119227,
        },
    },
}


def build_deployment_case(name, chs, tgt, ref_dm, B=1024, T=16):
    cfg = DEPLOYMENT_CONFIGS[name]
    seed = cfg["seed"]
    spec = cfg["spec"]
    p = cfg["params"]
    rng = np.random.default_rng(seed)
    rest_gap = spec.get("gap_range") if tgt in chs else None
    beats, atlas, gap = synth_diverse_phantom(
        rng, ref_dm, chs, tgt, spec["K"],
        ecg_div=spec["ecg_div"],
        ppg_div=spec["ppg_div"],
        abp_div=spec["abp_div"],
        rest_gap=rest_gap,
    )
    probe = rng.standard_normal((spec["R"], 64)).astype(np.float32) * spec["probe_std"]
    ref_paths, F = ref_dm.replay(tgt, chs, atlas, gap, probe)
    Y_orig = beats[:, tgt, :].copy()
    pkt, Y_clean = make_route_packet(np.random.default_rng(seed + 1), chs, tgt, atlas, gap, probe, F, Y_orig, p)
    Y_seq, S_seq, truth = simulate_stream(np.random.default_rng(seed + 2), pkt, F, B=B, T=T)
    return dict(
        name=name,
        chs=list(chs),
        tgt=int(tgt),
        restore=bool(tgt in chs),
        packet=pkt,
        ref_paths=ref_paths,
        F=F,
        Y_clean=Y_clean,
        Y_seq=Y_seq,
        S_seq=S_seq,
        truth=truth,
    )


def build_calibration_suite(ref_dm):
    """Build 6 adversarial small calibration streams (B<=4, K<=3, R<=2, T<=6) strictly within CONTRACT.md."""
    streams = []

    def _run_ref(pkt, F, Y_seq, S_seq):
        flt = ExactReferenceFilter(pkt, F)
        ref_m, ref_r = [], []
        for t in range(len(Y_seq)):
            m, r = flt.step(Y_seq[t], S_seq[t])
            ref_m.append(m)
            ref_r.append(r)
        return ref_m, ref_r

    # 1. cal_coupled_trans: P->E, B=4, K=3, R=2, G=2, D=3, H=3, Q=5, T=6 (full coupled dynamics)
    seed1 = 41001
    rng1 = np.random.default_rng(seed1)
    beats1, atlas1, gap1 = synth_diverse_phantom(rng1, ref_dm, [0], 2, K=3, ecg_div=1.1, ppg_div=1.1)
    probe1 = rng1.standard_normal((2, 64)).astype(np.float32) * 0.9
    rp1, F1 = ref_dm.replay(2, [0], atlas1, gap1, probe1)
    p1 = dict(
        G=2, D=3, H=3, Q=5, alarm=2, sigma0=0.35, tap=0.42, burst=0.28, burst_mul=2.8,
        cardio_stay=0.35, sens_q=0.52, d_contrast=[1.5, 0.9, 0.35],
        link_err0=0.06, link_era0=0.12, link_err1=0.25, link_era1=0.42, y_blend=0.5, target_jitter=0.0,
    )
    pkt1, _ = make_route_packet(np.random.default_rng(seed1 + 1), [0], 2, atlas1, gap1, probe1, F1, beats1[:, 2, :], p1)
    Y1, S1, _ = simulate_stream(np.random.default_rng(seed1 + 2), pkt1, F1, B=4, T=6)
    rm1, rr1 = _run_ref(pkt1, F1, Y1, S1)
    streams.append(dict(
        name="cal_coupled_trans",
        packet=pkt1, ref_paths=rp1, F=F1, Y_seq=Y1, S_seq=S1, ref_mass=rm1, ref_risk=rr1,
        check_generate=True,
    ))

    # 2. cal_rest_pressure: PBE->B, B=3, K=3, R=2, G=2, D=2, H=3, Q=6, T=6 (restoration gap, C=3, extreme index 0/62, negative/pos delay, pressure bounds)
    seed2 = 41002
    rng2 = np.random.default_rng(seed2)
    beats2, atlas2, gap2 = synth_diverse_phantom(rng2, ref_dm, [0, 1, 2], 1, K=3, rest_gap=(16, 44))
    probe2 = rng2.standard_normal((2, 64)).astype(np.float32) * 0.7
    rp2, F2 = ref_dm.replay(1, [0, 1, 2], atlas2, gap2, probe2)
    p2 = dict(
        G=2, D=2, H=3, Q=6, alarm=3, sigma0=0.38, tap=0.38, burst=0.24, burst_mul=2.6,
        cardio_stay=0.40, sens_q=0.55, d_contrast=[1.45, 0.55],
        link_err0=0.05, link_era0=0.10, link_err1=0.22, link_era1=0.40, y_blend=0.5, target_jitter=0.0,
    )
    pkt2, _ = make_route_packet(np.random.default_rng(seed2 + 1), [0, 1, 2], 1, atlas2, gap2, probe2, F2, beats2[:, 1, :], p2)
    # Exercise extreme exposure endpoints 0 and 62, and negative/positive delays
    pkt2["index"][:, :, 0] = 0
    pkt2["index"][:, :, 15] = 62
    pkt2["delay"][0, 0, :] = [-4, 0, 4]
    pkt2["delay"][1, 1, :] = [5, -5, 2]
    Y2, S2, _ = simulate_stream(np.random.default_rng(seed2 + 2), pkt2, F2, B=3, T=6)
    rm2, rr2 = _run_ref(pkt2, F2, Y2, S2)
    streams.append(dict(
        name="cal_rest_pressure",
        packet=pkt2, ref_paths=rp2, F=F2, Y_seq=Y2, S_seq=S2, ref_mass=rm2, ref_risk=rr2,
    ))

    # 3. cal_equal_candidates: E->P, B=4, K=3, R=2, G=1, D=2, H=2, Q=4, T=6 (atlas[0]==atlas[1] identical!)
    seed3 = 41003
    rng3 = np.random.default_rng(seed3)
    beats3, atlas3, gap3 = synth_diverse_phantom(rng3, ref_dm, [2], 0, K=3)
    # Force candidate 0 and candidate 1 to have IDENTICAL atlas waveforms ("Keep equal-looking candidates distinct")
    atlas3[1] = atlas3[0].copy()
    probe3 = rng3.standard_normal((2, 64)).astype(np.float32) * 0.85
    rp3, F3 = ref_dm.replay(0, [2], atlas3, gap3, probe3)
    p3 = dict(
        G=1, D=2, H=2, Q=4, alarm=1, sigma0=0.30, tap=0.35, burst=0.25, burst_mul=2.5,
        cardio_stay=0.30, sens_q=0.45, d_contrast=[1.4, 0.5],
        link_err0=0.05, link_era0=0.10, link_err1=0.22, link_era1=0.40, y_blend=0.5, target_jitter=0.0,
    )
    pkt3, _ = make_route_packet(np.random.default_rng(seed3 + 1), [2], 0, atlas3, gap3, probe3, F3, beats3[:, 0, :], p3)
    # Asymmetric init & cardio distinguish candidate 0 from candidate 1 even with identical atlas!
    pkt3["init"] = np.array([0.60, 0.15, 0.25], dtype=np.float64)
    pkt3["cardio"][:, 0, :] = [0.70, 0.10, 0.20]
    pkt3["cardio"][:, 1, :] = [0.10, 0.65, 0.25]
    pkt3["cardio"][:, 2, :] = [0.20, 0.30, 0.50]
    Y3, S3, _ = simulate_stream(np.random.default_rng(seed3 + 2), pkt3, F3, B=4, T=6)
    rm3, rr3 = _run_ref(pkt3, F3, Y3, S3)
    streams.append(dict(
        name="cal_equal_candidates",
        packet=pkt3, ref_paths=rp3, F=F3, Y_seq=Y3, S_seq=S3, ref_mass=rm3, ref_risk=rr3,
    ))

    # 4. cal_edge_charge_erasure: B->B, B=2, K=2, R=2, G=2, D=3, H=2, Q=2, T=6 (Q=2 min, alarm=4 max, forced erasure & bit-flip frames)
    seed4 = 41004
    rng4 = np.random.default_rng(seed4)
    beats4, atlas4, gap4 = synth_diverse_phantom(rng4, ref_dm, [1], 1, K=2, rest_gap=(18, 42))
    probe4 = rng4.standard_normal((2, 64)).astype(np.float32) * 0.8
    rp4, F4 = ref_dm.replay(1, [1], atlas4, gap4, probe4)
    p4 = dict(
        G=2, D=3, H=2, Q=2, alarm=4, sigma0=0.32, tap=0.45, burst=0.30, burst_mul=3.0,
        cardio_stay=0.40, sens_q=0.75, d_contrast=[1.5, 0.9, 0.4],
        link_err0=0.08, link_era0=0.14, link_err1=0.25, link_era1=0.45, y_blend=0.5, target_jitter=0.0,
    )
    pkt4, _ = make_route_packet(np.random.default_rng(seed4 + 1), [1], 1, atlas4, gap4, probe4, F4, beats4[:, 1, :], p4)
    Y4, S4, _ = simulate_stream(np.random.default_rng(seed4 + 2), pkt4, F4, B=2, T=6)
    # Inject adversarial all-erasure frame at t=2 and flipped symbols at t=4
    S4[2] = np.full((2, 4), 2, dtype=np.int64)
    S4[4] = np.array([[1, 0, 1, 0], [0, 1, 2, 1]], dtype=np.int64)
    rm4, rr4 = _run_ref(pkt4, F4, Y4, S4)
    streams.append(dict(
        name="cal_edge_charge_erasure",
        packet=pkt4, ref_paths=rp4, F=F4, Y_seq=Y4, S_seq=S4, ref_mass=rm4, ref_risk=rr4,
    ))

    # 5. cal_isolation_and_prefix: Permuted rows of cal_coupled_trans + episode 3 modified ONLY from t>=3
    # Tests: (a) unchanged row order, (b) zero cross-episode leakage, (c) causal zero-lookahead prefix invariance!
    perm = [2, 0, 1, 3]
    rng5 = np.random.default_rng(41005)
    Y5 = [y[perm].copy() for y in Y1]
    S5 = [s[perm].copy() for s in S1]
    # Perturb ONLY row 3 starting at t=3 (rows 0,1,2 remain exact permutations of cal_coupled_trans rows 2,0,1;
    # and row 3 stays identical to cal_coupled_trans row 3 for t=0,1,2 then diverges at t=3,4,5!)
    for t in range(3, 6):
        Y5[t][3] += rng5.standard_normal(Y5[t][3].shape) * 1.5
        S5[t][3] = np.array([2, 1, 0, 2], dtype=np.int64)
    rm5, rr5 = _run_ref(pkt1, F1, Y5, S5)
    streams.append(dict(
        name="cal_isolation_and_prefix",
        packet=pkt1, ref_paths=rp1, F=F1, Y_seq=Y5, S_seq=S5, ref_mass=rm5, ref_risk=rr5,
        perm_of="cal_coupled_trans", perm=perm,
    ))

    # 6. cal_reset_determinism: Exact replay of cal_coupled_trans after intervening streams -> bit-exact reset check!
    streams.append(dict(
        name="cal_reset_determinism",
        packet=pkt1, ref_paths=rp1, F=F1, Y_seq=Y1, S_seq=S1, ref_mass=rm1, ref_risk=rr1,
        repeat_of="cal_coupled_trans",
    ))

    return streams
