"""Deterministic hidden workload generator: 3 boundary batches + 6 scored adversarial regimes."""
import numpy as np
from reference import B_BITS, B_SUM, ref_atlas


def _sample_bijection(rng, routing):
    N = routing.shape[0]
    valid = routing > 0.0
    dp = [dict() for _ in range(N + 1)]
    dp[N][0] = 1.0
    for n in range(N - 1, -1, -1):
        cols = np.flatnonzero(valid[n])
        for mask, val in dp[n + 1].items():
            for q in cols:
                bit = 1 << int(q)
                if not (mask & bit):
                    dp[n][mask | bit] = dp[n].get(mask | bit, 0.0) + val * float(routing[n, q])
    full = (1 << N) - 1
    rem = full
    pi = np.zeros(N, dtype=np.int64)
    for n in range(N):
        cols = [int(q) for q in np.flatnonzero(valid[n]) if (rem & (1 << int(q)))]
        ws = np.array([routing[n, q] * dp[n + 1].get(rem ^ (1 << q), 0.0) for q in cols], dtype=np.float64)
        ws /= ws.sum()
        q_pick = int(rng.choice(cols, p=ws))
        pi[n] = q_pick
        rem ^= 1 << q_pick
    return pi


def _forward_simulate(rng, X, prior, initial, step, switch, accept, mix, panel, gain, background, signal, Q, target_final_r=None):
    N, _, _, _ = X.shape
    T, K = panel.shape
    abund = np.expm1(X)
    y = np.zeros((N, T, K), dtype=np.int64)
    pulse_phys = np.zeros((N, T, 2), dtype=np.int64)
    meter_true = np.zeros((N, T), dtype=np.int64)

    for n in range(N):
        while True:
            s = [int(rng.choice(22, p=prior[n, c])) for c in range(3)]
            m = int(rng.choice(3, p=initial))
            r = 0
            yn = np.zeros((T, K), dtype=np.int64)
            pn = np.zeros((T, 2), dtype=np.int64)
            mn = np.zeros(T, dtype=np.int64)
            for t in range(T):
                sv = [step[t, c, s[c]].reshape(11, 2).sum(axis=0) for c in range(3)]
                w_b = np.zeros(8, dtype=np.float64)
                for b in range(8):
                    if r + B_SUM[b] <= Q:
                        v0, v1, v2 = B_BITS[b]
                        w_b[b] = accept[t, r, m, b] * sv[0][v0] * sv[1][v1] * sv[2][v2]
                w_b /= w_b.sum()
                b_draw = int(rng.choice(8, p=w_b))
                v_draw = B_BITS[b_draw]
                d = []
                for c in range(3):
                    pd = step[t, c, s[c], v_draw[c]::2].copy()
                    pd /= pd.sum()
                    pc = int(rng.choice(11, p=pd))
                    d.append(2 * pc + int(v_draw[c]))
                j = int(rng.choice(3, p=switch[t, m]))
                h = s[m] % 2
                sig = signal[t, r, m, j, h, b_draw]
                pn[t, 0] = rng.poisson(sig[0])
                pn[t, 1] = rng.poisson(sig[1])
                g = panel[t]
                mu_y = background[t] + gain[t] * (
                    mix[t, j, 0] * abund[n, 0, d[0] // 2, g]
                    + mix[t, j, 1] * abund[n, 1, d[1] // 2, g]
                    + mix[t, j, 2] * abund[n, 2, d[2] // 2, g]
                )
                yn[t] = rng.poisson(mu_y)
                r += int(B_SUM[b_draw])
                mn[t] = r
                s, m = d, j
            if target_final_r is None or r == target_final_r:
                y[n] = yn
                pulse_phys[n] = pn
                meter_true[n] = mn
                break
    return y, pulse_phys, meter_true


def _gen_bijection_regime(model, clock):
    """Regime 0: 8-well Sinkhorn-killer ring + two 2-well MAP-killer pairs."""
    rng = np.random.default_rng(4409)
    N, T, K, Q = 12, 6, 6, 6
    R = Q + 1

    start = np.zeros((N, 3, 24), dtype=np.float32)
    finish = np.zeros((N, 3, 24), dtype=np.float32)
    for blk in [range(0, 8), range(8, 10), range(10, 12)]:
        s0 = rng.uniform(0.05, 0.35, (3, 24)).astype(np.float32)
        f0 = rng.uniform(0.05, 0.35, (3, 24)).astype(np.float32)
        for c in range(3):
            idx = (np.arange(6) + c * 8) % 24
            s0[c, idx] = rng.uniform(0.05, 0.2, 6)
            f0[c, idx] = rng.uniform(2.1, 3.0, 6)
        for n in blk:
            start[n] = s0
            finish[n] = f0
    X = ref_atlas(model, clock, start, finish)

    prior = np.zeros((N, 3, 22), dtype=np.float64)
    pw = np.exp(-0.5 * ((np.arange(11) - 1.5) / 1.0) ** 2)
    pv = pw[:, None] * np.array([[0.5, 0.5]])
    prior[:] = (pv / pv.sum()).ravel()
    initial = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)

    step = np.zeros((T, 3, 22, 22), dtype=np.float64)
    for t in range(T):
        for c in range(3):
            for s in range(22):
                p_old = s // 2
                for v_new, pv_w in [(0, 0.5), (1, 0.5)]:
                    pp = np.zeros(11, dtype=np.float64)
                    if v_new == 1:
                        pp[min(10, p_old + 2)] += 0.85
                        pp[min(10, p_old + 1)] += 0.13
                    else:
                        pp[p_old] += 0.85
                        pp[max(0, p_old - 1)] += 0.13
                    pp += 0.002
                    pp /= pp.sum()
                    step[t, c, s, v_new::2] = pv_w * pp

    switch = np.full((T, 3, 3), 0.25, dtype=np.float64)
    for t in range(T):
        for m in range(3):
            switch[t, m, m] = 0.50

    accept = np.ones((T, R, 3, 8), dtype=np.float64)
    for t in range(T):
        for r in range(R):
            for m in range(3):
                for b in range(8):
                    a = int(B_SUM[b])
                    accept[t, r, m, b] = 16.0 if a == 1 else (1.5 if a == 0 else (0.5 if a == 2 else 0.05))

    mix = np.full((T, 3, 3), 0.12, dtype=np.float64)
    for t in range(T):
        for j in range(3):
            mix[t, j, j] = 0.76

    panel = np.array([rng.choice(24, size=K, replace=False) for _ in range(T)], dtype=np.int64)
    gain = np.full((T, K), 0.04, dtype=np.float64)
    background = np.full((T, K), 2.5, dtype=np.float64)

    signal = np.zeros((T, R, 3, 3, 2, 8, 2), dtype=np.float64)
    for t in range(T):
        for r in range(R):
            for m in range(3):
                for j in range(3):
                    for h in range(2):
                        for b in range(8):
                            v0, v1, v2 = B_BITS[b]
                            j_base = [(42.0, 1.0), (16.0, 16.0), (1.0, 42.0)][j]
                            signal[t, r, m, j, h, b, 0] = j_base[0] + 15.0 * v0 + 6.0 * v1 + 1.5 * h
                            signal[t, r, m, j, h, b, 1] = j_base[1] + 15.0 * v2 + 6.0 * v1 + 1.5 * (1 - h)

    routing = np.zeros((N, N), dtype=np.float64)
    for n in range(8):
        routing[n, n] = 0.60
        routing[n, (n + 1) % 8] = 0.40
    routing[8, 8] = 0.52
    routing[8, 9] = 0.48
    routing[9, 8] = 0.48
    routing[9, 9] = 0.52
    routing[10, 10] = 0.515
    routing[10, 11] = 0.485
    routing[11, 10] = 0.485
    routing[11, 11] = 0.515

    window = np.ones(T, dtype=np.int64)
    pi = np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, 8, 10, 11], dtype=np.int64)
    y, pulse_phys, meter_true = _forward_simulate(
        rng, X, prior, initial, step, switch, accept, mix, panel, gain, background, signal, Q, target_final_r=4
    )
    pulse = np.zeros_like(pulse_phys)
    for t in range(T):
        for n in range(N):
            pulse[pi[n], t] = pulse_phys[n, t]
    meter = np.full((N, T), -1, dtype=np.int64)
    meter[:, -1] = meter_true[:, -1]

    return dict(
        start=start, finish=finish, prior=prior, initial=initial,
        step=step, switch=switch, accept=accept, mix=mix,
        panel=panel, gain=gain, background=background, y=y,
        meter=meter, signal=signal, pulse=pulse, window=window, routing=routing,
    ), X


def _gen_standard_regime(model, clock, spec):
    rng = np.random.default_rng(spec["seed"])
    N, T, K, Q = spec["N"], spec["T"], spec["K"], spec["Q"]
    R = Q + 1

    start = rng.uniform(0.05, 0.35, (N, 3, 24)).astype(np.float32)
    finish = rng.uniform(0.05, 0.35, (N, 3, 24)).astype(np.float32)
    for n in range(N):
        for c in range(3):
            idx_up = (np.arange(6) + c * 8 + n) % 24
            idx_dn = (np.arange(4) + c * 8 + 4 + n) % 24
            start[n, c, idx_up] = rng.uniform(0.05, 0.25, 6)
            finish[n, c, idx_up] = rng.uniform(2.0, 3.1, 6)
            start[n, c, idx_dn] = rng.uniform(1.9, 2.9, 4)
            finish[n, c, idx_dn] = rng.uniform(0.05, 0.25, 4)
        if spec.get("shared_genes", False):
            for g in range(12):
                for c in range(3):
                    if (g + c) % 2 == 0:
                        start[n, c, g] = rng.uniform(0.05, 0.2)
                        finish[n, c, g] = rng.uniform(2.3, 3.1)
                    else:
                        start[n, c, g] = rng.uniform(2.2, 3.0)
                        finish[n, c, g] = rng.uniform(0.05, 0.2)

    X = ref_atlas(model, clock, start, finish)

    prior = np.zeros((N, 3, 22), dtype=np.float64)
    for n in range(N):
        for c in range(3):
            pw = np.exp(-0.5 * ((np.arange(11) - spec.get("init_phase", 2.0)) / spec.get("init_std", 1.5)) ** 2)
            vw = np.array([1.0 - spec.get("init_act", 0.5), spec.get("init_act", 0.5)])
            pv = pw[:, None] * vw[None, :]
            pv *= rng.uniform(0.8, 1.2, pv.shape)
            prior[n, c] = (pv / pv.sum()).ravel()
    initial = np.array(spec.get("initial", [0.36, 0.34, 0.30]), dtype=np.float64)
    initial /= initial.sum()

    step = np.zeros((T, 3, 22, 22), dtype=np.float64)
    step_mode = spec.get("step_mode", "coupled")
    for t in range(T):
        for c in range(3):
            for s in range(22):
                p_old, v_old = s // 2, s % 2
                if step_mode == "strong_Z":
                    pa = 0.94 if ((p_old + c) % 2 == 0) else 0.06
                    for v_new, pv_w in [(0, 1.0 - pa), (1, pa)]:
                        p_probs = np.zeros(11, dtype=np.float64)
                        if v_new == 1:
                            for dp, w in [(1, 0.45), (2, 0.45), (0, 0.10)]:
                                p_probs[int(np.clip(p_old + dp, 0, 10))] += w
                        else:
                            for dp, w in [(0, 0.55), (-1, 0.35), (1, 0.10)]:
                                p_probs[int(np.clip(p_old + dp, 0, 10))] += w
                        p_probs += 0.002
                        p_probs /= p_probs.sum()
                        step[t, c, s, v_new::2] = pv_w * p_probs
                elif step_mode == "reversals":
                    pa = 0.65 if v_old == 0 else 0.35
                    for v_new, pv_w in [(0, 1.0 - pa), (1, pa)]:
                        p_probs = np.zeros(11, dtype=np.float64)
                        if v_new == 1:
                            for dp, w in [(2, 0.55), (1, 0.30), (-2, 0.15)]:
                                p_probs[int(np.clip(p_old + dp, 0, 10))] += w
                        else:
                            for dp, w in [(-2, 0.40), (-1, 0.40), (0, 0.20)]:
                                p_probs[int(np.clip(p_old + dp, 0, 10))] += w
                        p_probs += 0.003
                        p_probs /= p_probs.sum()
                        step[t, c, s, v_new::2] = pv_w * p_probs
                elif step_mode == "persistent":
                    pa = 0.72 if v_old == 1 else 0.28
                    for v_new, pv_w in [(0, 1.0 - pa), (1, pa)]:
                        p_probs = np.zeros(11, dtype=np.float64)
                        if v_new == 1:
                            for dp, w in [(1, 0.75), (2, 0.20), (0, 0.05)]:
                                p_probs[int(np.clip(p_old + dp, 0, 10))] += w
                        else:
                            for dp, w in [(0, 0.80), (1, 0.12), (-1, 0.08)]:
                                p_probs[int(np.clip(p_old + dp, 0, 10))] += w
                        p_probs += 0.002
                        p_probs /= p_probs.sum()
                        step[t, c, s, v_new::2] = pv_w * p_probs
                else:
                    pa = 0.62 if (p_old < 6) else 0.38
                    for v_new, pv_w in [(0, 1.0 - pa), (1, pa)]:
                        p_probs = np.zeros(11, dtype=np.float64)
                        if v_new == 1:
                            for dp, w in [(2, 0.55), (1, 0.38), (0, 0.07)]:
                                p_probs[int(np.clip(p_old + dp, 0, 10))] += w
                        else:
                            for dp, w in [(0, 0.55), (-1, 0.35), (1, 0.10)]:
                                p_probs[int(np.clip(p_old + dp, 0, 10))] += w
                        p_probs += 0.002
                        p_probs /= p_probs.sum()
                        step[t, c, s, v_new::2] = pv_w * p_probs

    switch = np.zeros((T, 3, 3), dtype=np.float64)
    sw_stay = spec.get("sw_stay", 0.50)
    for t in range(T):
        for m in range(3):
            row = np.full(3, (1.0 - sw_stay) / 2.0, dtype=np.float64)
            row[m] = sw_stay
            row *= rng.uniform(0.9, 1.1, 3)
            switch[t, m] = row / row.sum()

    accept = np.ones((T, R, 3, 8), dtype=np.float64)
    acc_mode = spec.get("accept_mode", "xor")
    for t in range(T):
        for r in range(R):
            for m in range(3):
                for b in range(8):
                    a = int(B_SUM[b])
                    if acc_mode == "z_crunch":
                        if r >= Q - 2:
                            w = 40.0 if a == 0 else (2.5 if a == 1 else 0.08)
                        else:
                            w = 18.0 if a == 1 else (0.25 if a == 0 else (0.4 if a == 2 else 0.05))
                    elif acc_mode == "xor":
                        w = 15.0 if a == 1 else (1.0 if a == 0 else (0.6 if a == 2 else 0.1))
                    elif acc_mode == "parity":
                        w = 12.0 if (a % 2 == (m + t) % 2) else 0.2
                    else:
                        w = 3.0 if a == 1 else (1.2 if a == 2 else (1.0 if a == 0 else 0.3))
                    accept[t, r, m, b] = w * rng.uniform(0.9, 1.1)

    mix = np.zeros((T, 3, 3), dtype=np.float64)
    mix_dom = spec.get("mix_dom", 0.72)
    for t in range(T):
        for j in range(3):
            if spec.get("mix_blend", False):
                row = np.roll(np.array([0.46, 0.34, 0.20]), j)
            else:
                row = np.full(3, (1.0 - mix_dom) / 2.0, dtype=np.float64)
                row[j] = mix_dom
            row *= rng.uniform(0.92, 1.08, 3)
            mix[t, j] = row / row.sum()

    panel = np.zeros((T, K), dtype=np.int64)
    for t in range(T):
        if K == 24:
            panel[t] = np.arange(24, dtype=np.int64)
        else:
            panel[t] = rng.choice(24, size=K, replace=False)
    gain = np.full((T, K), spec.get("gain", 2.2), dtype=np.float64) * rng.uniform(0.85, 1.15, (T, K))
    background = np.full((T, K), spec.get("bg", 0.5), dtype=np.float64) * rng.uniform(0.85, 1.15, (T, K))

    window = np.array(spec["window"], dtype=np.int64)
    if spec.get("late_reveal", False):
        for t in range(T):
            if t < T - 3:
                gain[t] *= 0.08
                background[t] *= 4.0
            else:
                gain[t] *= 3.5
                background[t] *= 0.3

    signal = np.zeros((T, R, 3, 3, 2, 8, 2), dtype=np.float64)
    sig_mode = spec.get("sig_mode", "standard")
    for t in range(T):
        for r in range(R):
            r_frac = r / max(1, Q)
            for m in range(3):
                for j in range(3):
                    for h in range(2):
                        for b in range(8):
                            v0, v1, v2 = B_BITS[b]
                            xor01 = v0 ^ v1
                            xor12 = v1 ^ v2
                            if sig_mode == "residue_heavy":
                                c0 = 1.0 + 16.0 * h + 8.0 * (j == 0) + 4.0 * (j == 1) + 5.0 * v0 + 2.5 * xor01 + 3.0 * r_frac
                                c1 = 1.0 + 16.0 * (1 - h) + 8.0 * (j == 2) + 4.0 * (j == 1) + 5.0 * v2 + 2.5 * xor12 + 3.0 * (1.0 - r_frac)
                            elif sig_mode == "xor_pulse":
                                c0 = 0.8 + 14.0 * xor01 + 6.0 * (j == 0) + 3.0 * (j == 1) + 5.0 * h + 3.0 * r_frac
                                c1 = 0.8 + 14.0 * xor12 + 6.0 * (j == 2) + 3.0 * (j == 1) + 5.0 * (1 - h) + 3.0 * (1.0 - r_frac)
                            elif sig_mode == "late_reveal":
                                if t < T - 3:
                                    c0 = 4.0 + 0.4 * (j == 0) + 0.3 * v0
                                    c1 = 4.0 + 0.4 * (j == 2) + 0.3 * v2
                                else:
                                    c0 = 0.8 + 14.0 * (j == 0) + 5.0 * (j == 1) + 9.0 * v0 + 7.0 * h + 4.0 * r_frac
                                    c1 = 0.8 + 14.0 * (j == 2) + 5.0 * (j == 1) + 9.0 * v2 + 7.0 * (1 - h) + 4.0 * (1.0 - r_frac)
                            else:
                                c0 = 0.8 + 9.0 * (j == 0) + 3.5 * (j == 1) + 7.0 * v0 + 4.0 * xor01 + 6.0 * h + 3.5 * r_frac
                                c1 = 0.8 + 9.0 * (j == 2) + 3.5 * (j == 1) + 7.0 * v2 + 4.0 * xor12 + 6.0 * (1 - h) + 3.5 * (1.0 - r_frac)
                            signal[t, r, m, j, h, b, 0] = max(0.3, c0 * rng.uniform(0.95, 1.05))
                            signal[t, r, m, j, h, b, 1] = max(0.3, c1 * rng.uniform(0.95, 1.05))

    routing = np.zeros((N, N), dtype=np.float64)
    deg = spec.get("routing_deg", 3)
    rw = spec.get("routing_weights", [0.40, 0.35, 0.25, 0.15])
    for n in range(N):
        for d in range(deg):
            routing[n, (n + d) % N] = rw[d]
        routing[n] /= routing[n].sum()

    pi = _sample_bijection(rng, routing)
    y, pulse_phys, meter_true = _forward_simulate(
        rng, X, prior, initial, step, switch, accept, mix, panel, gain, background, signal, Q
    )
    pulse = pulse_phys.copy()
    for t in range(T):
        if window[t] == 1:
            for n in range(N):
                pulse[pi[n], t] = pulse_phys[n, t]

    meter = np.full((N, T), -1, dtype=np.int64)
    meter[:, -1] = meter_true[:, -1]
    for mt in spec.get("extra_meters", []):
        meter[:, mt] = meter_true[:, mt]

    return dict(
        start=start, finish=finish, prior=prior, initial=initial,
        step=step, switch=switch, accept=accept, mix=mix,
        panel=panel, gain=gain, background=background, y=y,
        meter=meter, signal=signal, pulse=pulse, window=window, routing=routing,
    ), X


SCORED_SPECS = [
    dict(name="handover_bijection_ambiguity", special="bijection"),
    dict(
        name="supply_crunch_Z_normalization", seed=3102,
        N=8, T=9, K=6, Q=5,
        window=[0, 0, 0, 1, 1, 1, 0, 0, 0],
        routing_deg=3, routing_weights=[0.42, 0.33, 0.25],
        extra_meters=[4], step_mode="strong_Z", accept_mode="z_crunch",
        sig_mode="standard", gain=2.2, bg=0.5, sw_stay=0.50, mix_dom=0.68,
    ),
    dict(
        name="residue_carryover_switching", seed=3103,
        N=8, T=8, K=5, Q=7,
        window=[0, 1, 1, 1, 0, 0, 0, 0],
        routing_deg=3, routing_weights=[0.40, 0.35, 0.25],
        step_mode="coupled", accept_mode="parity",
        sig_mode="residue_heavy", gain=2.2, bg=0.6, sw_stay=0.35, mix_dom=0.76,
    ),
    dict(
        name="pooled_xor_reversals", seed=3104,
        N=9, T=9, K=12, Q=8,
        window=[0, 0, 0, 0, 1, 1, 1, 0, 0],
        routing_deg=3, routing_weights=[0.40, 0.35, 0.25],
        shared_genes=True, step_mode="reversals", accept_mode="xor",
        sig_mode="xor_pulse", mix_blend=True, gain=3.2, bg=0.4, sw_stay=0.45,
    ),
    dict(
        name="backward_smoothing_horizon", seed=3105,
        N=8, T=10, K=6, Q=8,
        window=[0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
        routing_deg=3, routing_weights=[0.38, 0.34, 0.28],
        late_reveal=True, extra_meters=[7],
        step_mode="persistent", accept_mode="moderate",
        sig_mode="late_reveal", gain=2.6, bg=0.5, sw_stay=0.84, mix_dom=0.75,
    ),
    dict(
        name="full_scale_coupled_plate", seed=3106,
        N=12, T=10, K=24, Q=10,
        window=[0, 0, 0, 1, 1, 1, 1, 0, 0, 0],
        routing_deg=4, routing_weights=[0.33, 0.27, 0.22, 0.18],
        extra_meters=[5], step_mode="strong_Z", accept_mode="z_crunch",
        sig_mode="xor_pulse", gain=0.95, bg=0.7, sw_stay=0.50, mix_dom=0.60,
    ),
]


def build_edge_batches(model, clock):
    """Three unscored boundary & interface batches covering extreme valid shapes and zeros."""
    edges = []

    # Edge 1: Minimal N=1, T=1, K=1, Q=1, zero observations, window=[0]
    r1 = np.random.default_rng(701)
    s1 = r1.uniform(0.1, 1.8, (1, 3, 24)).astype(np.float32)
    f1 = r1.uniform(0.1, 1.8, (1, 3, 24)).astype(np.float32)
    X1 = ref_atlas(model, clock, s1, f1)
    b1 = dict(
        start=s1, finish=f1,
        prior=np.full((1, 3, 22), 1.0 / 22.0, dtype=np.float64),
        initial=np.array([0.5, 0.3, 0.2], dtype=np.float64),
        step=np.full((1, 3, 22, 22), 1.0 / 22.0, dtype=np.float64),
        switch=np.array([[[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]]], dtype=np.float64),
        accept=np.ones((1, 2, 3, 8), dtype=np.float64),
        mix=np.array([[[0.7, 0.15, 0.15], [0.15, 0.7, 0.15], [0.15, 0.15, 0.7]]], dtype=np.float64),
        panel=np.array([[17]], dtype=np.int64),
        gain=np.array([[1.5]], dtype=np.float64),
        background=np.array([[0.4]], dtype=np.float64),
        y=np.array([[[0]]], dtype=np.int64),
        meter=np.array([[1]], dtype=np.int64),
        signal=np.full((1, 2, 3, 3, 2, 8, 2), 1.2, dtype=np.float64),
        pulse=np.array([[[0, 0]]], dtype=np.int64),
        window=np.array([0], dtype=np.int64),
        routing=np.array([[1.0]], dtype=np.float64),
    )
    edges.append(("edge_minimal_single_well", b1, X1))

    # Edge 2: N=3, T=3, K=1, Q=3, full handover window=[1,1,1], forced non-identity cyclic bijection + zero counts + meter=0 and Q
    r2 = np.random.default_rng(702)
    s2 = r2.uniform(0.05, 2.2, (3, 3, 24)).astype(np.float32)
    f2 = r2.uniform(0.05, 2.2, (3, 3, 24)).astype(np.float32)
    X2 = ref_atlas(model, clock, s2, f2)
    step2 = np.full((3, 3, 22, 22), 1.0 / 22.0, dtype=np.float64)
    routing2 = np.array([
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ], dtype=np.float64)
    b2 = dict(
        start=s2, finish=f2,
        prior=np.full((3, 3, 22), 1.0 / 22.0, dtype=np.float64),
        initial=np.array([0.2, 0.5, 0.3], dtype=np.float64),
        step=step2,
        switch=np.tile(np.array([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5]]), (3, 1, 1)),
        accept=r2.uniform(0.4, 2.0, (3, 4, 3, 8)),
        mix=np.tile(np.array([[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]]), (3, 1, 1)),
        panel=np.array([[0], [11], [23]], dtype=np.int64),
        gain=np.full((3, 1), 1.8, dtype=np.float64),
        background=np.full((3, 1), 0.3, dtype=np.float64),
        y=np.zeros((3, 3, 1), dtype=np.int64),
        meter=np.array([[0, -1, 3], [0, 1, 2], [-1, 0, 0]], dtype=np.int64),
        signal=r2.uniform(0.5, 5.0, (3, 4, 3, 3, 2, 8, 2)),
        pulse=np.zeros((3, 3, 2), dtype=np.int64),
        window=np.array([1, 1, 1], dtype=np.int64),
        routing=routing2,
    )
    edges.append(("edge_full_handover_forced_cycle", b2, X2))

    # Edge 3: N=2, T=4, K=24, Q=2, window=[0,0,0,0] (no handover), all visits metered, phase reversals
    r3 = np.random.default_rng(703)
    s3 = r3.uniform(0.05, 2.4, (2, 3, 24)).astype(np.float32)
    f3 = r3.uniform(0.05, 2.4, (2, 3, 24)).astype(np.float32)
    X3 = ref_atlas(model, clock, s3, f3)
    step3 = np.zeros((4, 3, 22, 22), dtype=np.float64)
    for t in range(4):
        for c in range(3):
            for s in range(22):
                p = s // 2
                for dp, w in [(-2, 0.2), (-1, 0.3), (0, 0.3), (1, 0.2)]:
                    pn = int(np.clip(p + dp, 0, 10))
                    step3[t, c, s, 2 * pn] += 0.6 * w
                    step3[t, c, s, 2 * pn + 1] += 0.4 * w
    b3 = dict(
        start=s3, finish=f3,
        prior=np.full((2, 3, 22), 1.0 / 22.0, dtype=np.float64),
        initial=np.array([0.4, 0.4, 0.2], dtype=np.float64),
        step=step3,
        switch=np.tile(np.array([[0.4, 0.3, 0.3], [0.3, 0.4, 0.3], [0.3, 0.3, 0.4]]), (4, 1, 1)),
        accept=r3.uniform(0.5, 1.8, (4, 3, 3, 8)),
        mix=np.tile(np.array([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5]]), (4, 1, 1)),
        panel=np.tile(np.arange(24, dtype=np.int64), (4, 1)),
        gain=r3.uniform(0.8, 1.5, (4, 24)),
        background=r3.uniform(0.3, 0.9, (4, 24)),
        y=r3.integers(0, 4, (2, 4, 24), dtype=np.int64),
        meter=np.array([[0, 1, 1, 2], [0, 0, 0, 0]], dtype=np.int64),
        signal=r3.uniform(0.5, 4.0, (4, 3, 3, 3, 2, 8, 2)),
        pulse=r3.integers(0, 5, (2, 4, 2), dtype=np.int64),
        window=np.zeros(4, dtype=np.int64),
        routing=np.array([[0.6, 0.4], [0.4, 0.6]], dtype=np.float64),
    )
    edges.append(("edge_no_handover_reversals", b3, X3))

    return edges


def build_scored_batches(model, clock):
    """Six equal-weight adversarial regimes covering all coupled mechanisms."""
    out = []
    for spec in SCORED_SPECS:
        if spec.get("special") == "bijection":
            batch, X = _gen_bijection_regime(model, clock)
        else:
            batch, X = _gen_standard_regime(model, clock, spec)
        out.append((spec["name"], batch, X))
    return out
