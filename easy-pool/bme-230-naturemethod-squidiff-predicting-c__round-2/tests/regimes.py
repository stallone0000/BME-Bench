"""Deterministic hidden workload generators: 3 boundary batches, 6 scored regimes, 1 immutability batch."""
import numpy as np

POPCOUNT = np.array([bin(b).count("1") for b in range(8)], dtype=np.int64)


def _make_anchors(rng, N):
    start = rng.uniform(0.05, 0.55, size=(N, 3, 24)).astype(np.float32)
    finish = rng.uniform(1.9, 3.2, size=(N, 3, 24)).astype(np.float32)
    for n in range(N):
        for c in range(3):
            flip = rng.random(24) < 0.48
            start[n, c, flip], finish[n, c, flip] = (
                finish[n, c, flip].copy(),
                start[n, c, flip].copy(),
            )
    return start, finish


def _make_coupled_step(rng, T, rev_strength=0.45):
    step = np.zeros((T, 3, 22, 22), dtype=np.float64)
    for t in range(T):
        for c in range(3):
            for s in range(22):
                ps = s // 2
                for d in range(22):
                    pd, vd = d // 2, d & 1
                    dp = pd - ps
                    if vd == 1:
                        if ps >= 9 and pd == 10:
                            w = 4.2
                        elif dp == 2:
                            w = 4.0
                        elif dp == 3:
                            w = 1.6
                        elif dp == 1:
                            w = 0.6
                        else:
                            w = 0.015
                    else:
                        if dp == 0:
                            w = 3.8
                        elif dp == -1:
                            w = rev_strength * 3.0
                        elif dp == -2:
                            w = rev_strength * 0.9
                        else:
                            w = 0.015
                    step[t, c, s, d] = w * rng.uniform(0.88, 1.12)
                step[t, c, s] /= step[t, c, s].sum()
    return step


def _make_signal(rng, T, R, Q, base=2.6, res_s=0.65, mode_s=0.55, act_s=0.55):
    sig = np.zeros((T, R, 3, 3, 2, 8, 2), dtype=np.float64)
    for t in range(T):
        tp = 0.15 * np.sin(t + 0.7)
        for r in range(R):
            for m in range(3):
                for j in range(3):
                    for h in range(2):
                        for b in range(8):
                            ab = POPCOUNT[b]
                            c0 = base * np.exp(
                                act_s * (ab - 1.1)
                                + mode_s * (j - 1)
                                + res_s * (2 * h - 1)
                                + 0.10 * (r - 0.4 * Q)
                                + tp
                            )
                            c1 = base * np.exp(
                                mode_s * (1 - j)
                                + 0.35 * (m - 1)
                                - res_s * (2 * h - 1)
                                + 0.32 * (((b >> 2) & 1) - (b & 1))
                                - tp
                            )
                            sig[t, r, m, j, h, b, 0] = np.clip(c0 * rng.uniform(0.95, 1.05), 0.15, 55.0)
                            sig[t, r, m, j, h, b, 1] = np.clip(c1 * rng.uniform(0.95, 1.05), 0.15, 55.0)
    return sig


def _check_contract_types(batch):
    f32_keys = {"start", "finish"}
    i64_keys = {"panel", "y", "meter", "pulse", "window", "cut", "balance", "order"}
    f64_keys = {
        "prior", "initial", "step", "flow", "switch", "accept", "mix",
        "gain", "background", "signal", "routing", "reset", "seal",
    }
    assert set(batch.keys()) == (f32_keys | i64_keys | f64_keys)
    for k in f32_keys:
        batch[k] = np.ascontiguousarray(batch[k], dtype=np.float32)
    for k in i64_keys:
        batch[k] = np.ascontiguousarray(batch[k], dtype=np.int64)
    for k in f64_keys:
        batch[k] = np.ascontiguousarray(batch[k], dtype=np.float64)
    return batch


def build_boundary_batches():
    """Three unscored boundary batches testing minimal dims, end-cut unregistered, and full panel cut=0."""
    batches = []

    # 1. Minimal dimensions: N=1, T=1, K=1, Q=1, C=0, window=[0], zero spend & zero counts
    rng = np.random.default_rng(31001)
    start, finish = _make_anchors(rng, 1)
    prior = np.full((1, 3, 22), 1.0 / 22.0)
    initial = np.array([0.2, 0.5, 0.3])
    step = _make_coupled_step(rng, 1, rev_strength=0.3)
    order = np.array([[2, 0, 1]], dtype=np.int64)
    flow = rng.uniform(0.4, 2.0, size=(1, 3, 22, 22, 22))
    switch = np.array([[[0.6, 0.2, 0.2], [0.1, 0.7, 0.2], [0.3, 0.3, 0.4]]])
    accept = rng.uniform(0.5, 2.0, size=(1, 2, 3, 8))
    mix = np.array([[[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]]])
    panel = np.array([[17]], dtype=np.int64)
    gain = np.array([[1.4]])
    bg = np.array([[0.6]])
    y = np.array([[[0]]], dtype=np.int64)
    meter = np.array([[0]], dtype=np.int64)
    signal = rng.uniform(0.4, 3.0, size=(1, 2, 3, 3, 2, 8, 2))
    pulse = np.array([[[0, 0]]], dtype=np.int64)
    batches.append(("boundary_minimal_1x1", _check_contract_types(dict(
        start=start, finish=finish, prior=prior, initial=initial, step=step, order=order,
        flow=flow, switch=switch, accept=accept, mix=mix, panel=panel, gain=gain, background=bg,
        y=y, meter=meter, signal=signal, pulse=pulse, window=np.array([0], dtype=np.int64),
        routing=np.array([[1.5]]), reset=np.array([[0.8]]), cut=np.array([0], dtype=np.int64),
        balance=np.array([0], dtype=np.int64), seal=np.array([[[0.9, 0.2]]]),
    ))))

    # 2. All-registered window=[0,0,0] + C=T-1 + sparse zeros in prior/step (with Z_t > 0 guaranteed)
    rng = np.random.default_rng(31002)
    N, T, K, Q, cut = 4, 3, 2, 4, 2
    R = Q + 1
    start, finish = _make_anchors(rng, N)
    prior = np.zeros((N, 3, 22))
    prior[:, :, [0, 1, 4, 5, 10, 11]] = np.array([0.25, 0.25, 0.15, 0.15, 0.10, 0.10])
    initial = np.array([0.0, 0.6, 0.4])
    step = np.zeros((T, 3, 22, 22))
    active_cols = [0, 1, 4, 5, 10, 11, 16, 17, 20]  # includes v=0 so Z_t > 0 for every (s, m, r)!
    for t in range(T):
        for c in range(3):
            for s in range(22):
                w = rng.uniform(0.3, 1.5, size=len(active_cols))
                step[t, c, s, active_cols] = w / w.sum()
    order = np.array([[0, 1, 2], [2, 1, 0], [1, 2, 0]], dtype=np.int64)
    flow = rng.uniform(0.4, 2.5, size=(T, 3, 22, 22, 22))
    switch = np.array([
        [[0.5, 0.5, 0.0], [0.2, 0.6, 0.2], [0.0, 0.4, 0.6]],
        [[0.4, 0.3, 0.3], [0.3, 0.4, 0.3], [0.3, 0.3, 0.4]],
        [[0.7, 0.2, 0.1], [0.1, 0.7, 0.2], [0.2, 0.1, 0.7]],
    ])
    accept = rng.uniform(0.4, 2.2, size=(T, R, 3, 8))
    mix = np.tile(np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]), (T, 1, 1))
    panel = np.array([[0, 23], [5, 12], [9, 18]], dtype=np.int64)
    gain = rng.uniform(0.8, 2.0, size=(T, K))
    bg = rng.uniform(0.4, 1.2, size=(T, K))
    y = rng.integers(0, 5, size=(N, T, K), dtype=np.int64)
    meter = np.array([[-1, 1, 2], [-1, -1, 3], [0, -1, 2], [-1, 2, 4]], dtype=np.int64)
    signal = _make_signal(rng, T, R, Q, base=2.2)
    pulse = rng.integers(0, 6, size=(N, T, 2), dtype=np.int64)
    routing = np.zeros((N, N))
    reset = np.zeros((N, N))
    for n in range(N):
        for off in (0, 1, 2):
            routing[n, (n + off) % N] = rng.uniform(0.5, 1.5)
            reset[n, (n + off + 1) % N] = rng.uniform(0.5, 1.5)
    seal = rng.uniform(0.05, 1.0, size=(N, N, R))
    batches.append(("boundary_registered_end_cut", _check_contract_types(dict(
        start=start, finish=finish, prior=prior, initial=initial, step=step, order=order,
        flow=flow, switch=switch, accept=accept, mix=mix, panel=panel, gain=gain, background=bg,
        y=y, meter=meter, signal=signal, pulse=pulse, window=np.zeros(T, dtype=np.int64),
        routing=routing, reset=reset, cut=np.array([cut], dtype=np.int64),
        balance=np.array([int(meter[:, cut].sum())], dtype=np.int64), seal=seal,
    ))))

    # 3. Cut=0 with T=4, full K=24 panel, max Q=10, alternating window, intermediate meters, degree-4 routing/reset
    rng = np.random.default_rng(31003)
    N, T, K, Q, cut = 4, 4, 24, 10, 0
    R = Q + 1
    start, finish = _make_anchors(rng, N)
    prior = rng.uniform(0.1, 1.0, size=(N, 3, 22))
    prior /= prior.sum(axis=-1, keepdims=True)
    initial = np.array([0.4, 0.3, 0.3])
    step = _make_coupled_step(rng, T, rev_strength=0.6)
    order = np.array([[2, 1, 0], [0, 2, 1], [1, 0, 2], [0, 1, 2]], dtype=np.int64)
    flow = rng.uniform(0.4, 2.5, size=(T, 3, 22, 22, 22))
    switch = np.tile(np.array([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5]]), (T, 1, 1))
    accept = rng.uniform(0.4, 2.2, size=(T, R, 3, 8))
    mix = np.tile(np.array([[0.7, 0.2, 0.1], [0.15, 0.7, 0.15], [0.1, 0.2, 0.7]]), (T, 1, 1))
    panel = np.array([rng.permutation(24) for _ in range(T)], dtype=np.int64)
    gain = rng.uniform(0.5, 1.8, size=(T, K))
    bg = rng.uniform(0.3, 1.0, size=(T, K))
    y = rng.integers(0, 8, size=(N, T, K), dtype=np.int64)
    meter = np.array([[-1, 3, -1, 6], [2, -1, 5, 8], [-1, -1, 4, 7], [-1, 2, -1, 5]], dtype=np.int64)
    signal = _make_signal(rng, T, R, Q, base=2.5)
    pulse = rng.integers(0, 7, size=(N, T, 2), dtype=np.int64)
    routing = rng.uniform(0.3, 1.7, size=(N, N))
    reset = rng.uniform(0.3, 1.7, size=(N, N))
    seal = rng.uniform(0.05, 1.0, size=(N, N, R))
    batches.append(("boundary_cut_zero_full_panel", _check_contract_types(dict(
        start=start, finish=finish, prior=prior, initial=initial, step=step, order=order,
        flow=flow, switch=switch, accept=accept, mix=mix, panel=panel, gain=gain, background=bg,
        y=y, meter=meter, signal=signal, pulse=pulse, window=np.array([1, 0, 1, 0], dtype=np.int64),
        routing=routing, reset=reset, cut=np.array([cut], dtype=np.int64),
        balance=np.array([5], dtype=np.int64), seal=seal,
    ))))

    return batches


def build_immutability_batch():
    """Unscored plate for direct clock.resolve(profiles, batch) input immutability verification."""
    rng = np.random.default_rng(32001)
    N, T, K, Q, cut = 3, 3, 4, 4, 1
    R = Q + 1
    start, finish = _make_anchors(rng, N)
    prior = rng.uniform(0.2, 1.0, size=(N, 3, 22))
    prior /= prior.sum(axis=-1, keepdims=True)
    initial = np.array([0.3, 0.4, 0.3])
    step = _make_coupled_step(rng, T, rev_strength=0.4)
    order = np.array([[0, 1, 2], [2, 0, 1], [1, 2, 0]], dtype=np.int64)
    flow = rng.uniform(0.5, 2.0, size=(T, 3, 22, 22, 22))
    switch = np.tile(np.array([[0.5, 0.25, 0.25], [0.25, 0.5, 0.25], [0.25, 0.25, 0.5]]), (T, 1, 1))
    accept = rng.uniform(0.5, 2.0, size=(T, R, 3, 8))
    mix = np.tile(np.array([[0.75, 0.15, 0.10], [0.10, 0.75, 0.15], [0.15, 0.10, 0.75]]), (T, 1, 1))
    panel = np.array([rng.choice(24, size=K, replace=False) for _ in range(T)], dtype=np.int64)
    gain = rng.uniform(0.6, 1.5, size=(T, K))
    bg = rng.uniform(0.4, 1.0, size=(T, K))
    y = rng.integers(0, 5, size=(N, T, K), dtype=np.int64)
    meter = np.array([[-1, -1, 3], [-1, 2, 4], [-1, -1, 2]], dtype=np.int64)
    signal = _make_signal(rng, T, R, Q, base=2.2)
    pulse = rng.integers(0, 6, size=(N, T, 2), dtype=np.int64)
    routing = rng.uniform(0.4, 1.6, size=(N, N))
    reset = rng.uniform(0.4, 1.6, size=(N, N))
    seal = rng.uniform(0.1, 1.0, size=(N, N, R))
    return "immutability_direct_resolve", _check_contract_types(dict(
        start=start, finish=finish, prior=prior, initial=initial, step=step, order=order,
        flow=flow, switch=switch, accept=accept, mix=mix, panel=panel, gain=gain, background=bg,
        y=y, meter=meter, signal=signal, pulse=pulse, window=np.array([1, 0, 1], dtype=np.int64),
        routing=routing, reset=reset, cut=np.array([cut], dtype=np.int64),
        balance=np.array([4], dtype=np.int64), seal=seal,
    ))


def build_scored_regimes():
    """Six equal-weight adversarial hidden scored regimes."""
    regimes = []
    u_p = np.arange(22) // 2
    u_v = np.arange(22) & 1

    # ---- Regime 1: cartridge_modular_balance (N=6, T=6, K=3, Q=6, C=2) ----
    # Cyclic coupled (pi, rho) shift lock + modular balance trap + bimodal burst spend.
    rng = np.random.default_rng(51001)
    N, T, K, Q, cut = 6, 6, 3, 6, 2
    R = Q + 1
    start, finish = _make_anchors(rng, N)
    prior = np.zeros((N, 3, 22))
    prior[:, :, :4] = np.array([0.45, 0.45, 0.05, 0.05])
    initial = np.array([0.35, 0.33, 0.32])
    step = _make_coupled_step(rng, T, rev_strength=0.35)
    order = np.array([[0, 1, 2], [2, 1, 0], [1, 2, 0], [2, 0, 1], [0, 2, 1], [1, 0, 2]], dtype=np.int64)
    flow = np.broadcast_to(np.where(u_v[:, None, None] == u_v[None, None, :], 2.3, 0.42)[None, None], (T, 3, 22, 22, 22)).copy()
    switch = np.tile(np.array([[0.48, 0.26, 0.26], [0.26, 0.48, 0.26], [0.26, 0.26, 0.48]]), (T, 1, 1))
    accept = np.ones((T, R, 3, 8))
    for b in range(8):
        accept[:, :, :, b] = 3.2 if POPCOUNT[b] in (0, 2) else 0.22
    mix = np.zeros((T, 3, 3))
    for j in range(3):
        mix[:, j, :] = 0.07
        mix[:, j, j] = 0.86
    panel = np.array([rng.choice(24, size=K, replace=False) for _ in range(T)], dtype=np.int64)
    gain = rng.uniform(0.32, 0.62, size=(T, K))
    bg = rng.uniform(0.8, 1.4, size=(T, K))
    signal = _make_signal(rng, T, R, Q, base=2.5, res_s=0.55, mode_s=0.52, act_s=0.52)
    routing = np.zeros((N, N))
    reset = np.zeros((N, N))
    for n in range(N):
        for off in (0, 1, 2):
            routing[n, (n + off) % N] = 1.0
        for off in (1, 2, 3):
            reset[n, (n + off) % N] = 1.0
    seal = np.full((N, N, R), 1e-6, dtype=np.float64)
    for a in range(N):
        b1, b2 = (a + 1) % N, (a + 2) % N
        if a < 5:
            seal[a, b1, 0] = 1.0
            seal[a, b2, 4] = 1.0
        else:
            seal[a, b1, 2] = 1.0
            seal[a, b1, 0] = 0.08
            seal[a, b2, 2] = 1.0
            seal[a, b2, 4] = 0.08
    meter = np.full((N, T), -1, dtype=np.int64)
    meter[:, T - 1] = 4
    y = rng.integers(0, 4, size=(N, T, K), dtype=np.int64)
    pulse = np.zeros((N, T, 2), dtype=np.int64)
    for row in range(N):
        for t in range(T):
            pulse[row, t] = [8, 1] if (row + t) % 2 == 0 else [1, 8]
    regimes.append(("R1_cartridge_modular_balance", _check_contract_types(dict(
        start=start, finish=finish, prior=prior, initial=initial, step=step, order=order,
        flow=flow, switch=switch, accept=accept, mix=mix, panel=panel, gain=gain, background=bg,
        y=y, meter=meter, signal=signal, pulse=pulse, window=np.ones(T, dtype=np.int64),
        routing=routing, reset=reset, cut=np.array([cut], dtype=np.int64),
        balance=np.array([8], dtype=np.int64), seal=seal,
    ))))

    # ---- Regime 2: overlapping_blocks_cofactor (N=8, T=7, K=4, Q=7, C=3) ----
    # Shifted overlapping cyclic degree-3/4 cartridge coupling, interleaved window, frustrated ring balance!
    rng = np.random.default_rng(52002)
    N, T, K, Q, cut = 8, 7, 4, 7, 3
    R = Q + 1
    start, finish = _make_anchors(rng, N)
    prior = np.zeros((N, 3, 22))
    prior[:, :, :4] = np.array([0.40, 0.38, 0.12, 0.10])
    initial = np.array([0.30, 0.40, 0.30])
    step = _make_coupled_step(rng, T, rev_strength=0.45)
    order = np.array([[0, 1, 2], [2, 1, 0], [1, 2, 0], [0, 2, 1], [2, 0, 1], [1, 0, 2], [2, 1, 0]], dtype=np.int64)
    flow = np.broadcast_to(np.where(u_v[:, None, None] == u_v[None, None, :], 2.25, 0.44)[None, None], (T, 3, 22, 22, 22)).copy()
    switch = np.tile(np.array([[0.45, 0.30, 0.25], [0.25, 0.45, 0.30], [0.30, 0.25, 0.45]]), (T, 1, 1))
    accept = np.ones((T, R, 3, 8))
    for b in range(8):
        accept[:, :, :, b] = 3.2 if POPCOUNT[b] in (0, 2) else 0.22
    mix = np.zeros((T, 3, 3))
    for j in range(3):
        mix[:, j, :] = 0.07
        mix[:, j, j] = 0.86
    panel = np.array([rng.choice(24, size=K, replace=False) for _ in range(T)], dtype=np.int64)
    gain = rng.uniform(0.30, 0.58, size=(T, K))
    bg = rng.uniform(0.75, 1.35, size=(T, K))
    signal = _make_signal(rng, T, R, Q, base=2.45, res_s=0.60, mode_s=0.54, act_s=0.52)
    routing = np.zeros((N, N))
    reset = np.zeros((N, N))
    for n in range(N):
        for off in (0, 1, 2):
            routing[n, (n + off) % N] = 1.0
        for off in (1, 2, 3):
            reset[n, (n + off) % N] = 1.0
    seal = np.full((N, N, R), 1e-6, dtype=np.float64)
    for a in range(N):
        b1, b2 = (a + 1) % N, (a + 2) % N
        if a < 7:
            seal[a, b1, 0] = 1.0
            seal[a, b2, 4] = 1.0
        else:
            seal[a, b1, 2] = 1.0
            seal[a, b1, 0] = 0.08
            seal[a, b2, 2] = 1.0
            seal[a, b2, 4] = 0.08
    meter = np.full((N, T), -1, dtype=np.int64)
    meter[:, T - 1] = np.array([4, 5, 4, 5, 4, 5, 4, 5], dtype=np.int64)
    y = rng.integers(0, 4, size=(N, T, K), dtype=np.int64)
    pulse = np.zeros((N, T, 2), dtype=np.int64)
    for row in range(N):
        for t in range(T):
            pulse[row, t] = [8, 1] if (row + t) % 2 == 0 else [1, 8]
    regimes.append(("R2_overlapping_blocks_cofactor", _check_contract_types(dict(
        start=start, finish=finish, prior=prior, initial=initial, step=step, order=order,
        flow=flow, switch=switch, accept=accept, mix=mix, panel=panel, gain=gain, background=bg,
        y=y, meter=meter, signal=signal, pulse=pulse,
        window=np.array([1, 0, 1, 1, 1, 0, 1], dtype=np.int64),
        routing=routing, reset=reset, cut=np.array([cut], dtype=np.int64),
        balance=np.array([12], dtype=np.int64), seal=seal,
    ))))

    # ---- Regime 3: reversing_flow_uptake (N=6, T=8, K=4, Q=8, C=3) ----
    # Severe flow reversals, strong non-factorized upstream->downstream flow, phase reversals, capacity uptake!
    rng = np.random.default_rng(53003)
    N, T, K, Q, cut = 6, 8, 4, 8, 3
    R = Q + 1
    start, finish = _make_anchors(rng, N)
    prior = np.zeros((N, 3, 22))
    for n in range(N):
        for c in range(3):
            p0 = rng.integers(1, 5)
            w = np.exp(-0.9 * np.abs(np.arange(11) - p0))
            pr = (w[:, None] * np.array([0.52, 0.48])[None, :]).reshape(22)
            prior[n, c] = pr / pr.sum()
    initial = np.array([0.33, 0.34, 0.33])
    step = _make_coupled_step(rng, T, rev_strength=0.95)
    order = np.array([[0, 1, 2], [2, 1, 0], [1, 2, 0], [2, 0, 1], [0, 2, 1], [1, 0, 2], [2, 1, 0], [0, 1, 2]], dtype=np.int64)
    flow = np.ones((T, 3, 22, 22, 22))
    for t in range(T):
        for c in range(3):
            sign = 1.0 if ((t + c) % 2 == 0) else -1.0
            same_v = (u_v[:, None, None] == u_v[None, None, :])
            v_fac = np.where(same_v, np.exp(1.25 * sign), np.exp(-1.15 * sign))
            p_diff = np.abs(u_p[:, None, None] - u_p[None, None, :])
            p_fac = np.exp(-0.35 * np.minimum(p_diff, 5))
            flow[t, c] = np.clip(v_fac * p_fac, 0.02, 40.0)
    switch = np.tile(np.array([[0.42, 0.29, 0.29], [0.29, 0.42, 0.29], [0.29, 0.29, 0.42]]), (T, 1, 1))
    accept = np.ones((T, R, 3, 8))
    for t in range(T):
        for r in range(R):
            for m in range(3):
                for b in range(8):
                    ab = POPCOUNT[b]
                    bit_m = (b >> (2 - m)) & 1
                    accept[t, r, m, b] = np.exp(0.95 * bit_m + (0.9 if ab in (0, 2) else -0.7))
    mix = np.zeros((T, 3, 3))
    for j in range(3):
        mix[:, j, :] = 0.09
        mix[:, j, j] = 0.82
    panel = np.array([rng.choice(24, size=K, replace=False) for _ in range(T)], dtype=np.int64)
    gain = rng.uniform(0.35, 0.70, size=(T, K))
    bg = rng.uniform(0.7, 1.3, size=(T, K))
    signal = _make_signal(rng, T, R, Q, base=2.5, res_s=0.75, mode_s=0.55, act_s=0.55)
    routing = np.zeros((N, N))
    reset = np.zeros((N, N))
    for n in range(N):
        for off in (0, 1, 2):
            routing[n, (n + off) % N] = 1.0
        for off in (1, 2, 3):
            reset[n, (n + off) % N] = 1.0
    seal = np.full((N, N, R), 1e-6, dtype=np.float64)
    for a in range(N):
        b1, b2 = (a + 1) % N, (a + 2) % N
        if a < 5:
            seal[a, b1, 1] = 1.0
            seal[a, b2, 5] = 1.0
        else:
            seal[a, b1, 3] = 1.0
            seal[a, b1, 1] = 0.09
            seal[a, b2, 3] = 1.0
            seal[a, b2, 5] = 0.09
    meter = np.full((N, T), -1, dtype=np.int64)
    meter[:, T - 1] = np.array([6, 6, 7, 6, 7, 6], dtype=np.int64)
    y = rng.integers(0, 4, size=(N, T, K), dtype=np.int64)
    pulse = np.zeros((N, T, 2), dtype=np.int64)
    for row in range(N):
        for t in range(T):
            pulse[row, t] = [8, 1] if (row + t) % 2 == 0 else [1, 8]
    regimes.append(("R3_reversing_flow_uptake", _check_contract_types(dict(
        start=start, finish=finish, prior=prior, initial=initial, step=step, order=order,
        flow=flow, switch=switch, accept=accept, mix=mix, panel=panel, gain=gain, background=bg,
        y=y, meter=meter, signal=signal, pulse=pulse,
        window=np.array([1, 1, 0, 1, 1, 1, 0, 1], dtype=np.int64),
        routing=routing, reset=reset, cut=np.array([cut], dtype=np.int64),
        balance=np.array([14], dtype=np.int64), seal=seal,
    ))))

    # ---- Regime 4: valve_residue_demixing (N=8, T=6, K=4, Q=6, C=2) ----
    # Extreme residue h = s_m mod 2 signal flip + sharp mode-dependent mix + frustrated ring swap!
    rng = np.random.default_rng(54004)
    N, T, K, Q, cut = 8, 6, 4, 6, 2
    R = Q + 1
    start, finish = _make_anchors(rng, N)
    prior = np.zeros((N, 3, 22))
    prior[:, :, :4] = np.array([0.46, 0.46, 0.04, 0.04])
    initial = np.array([0.34, 0.33, 0.33])
    step = _make_coupled_step(rng, T, rev_strength=0.40)
    order = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0], [0, 2, 1], [1, 0, 2]], dtype=np.int64)
    flow = np.broadcast_to(np.where(u_v[:, None, None] == u_v[None, None, :], 2.15, 0.46)[None, None], (T, 3, 22, 22, 22)).copy()
    switch = np.tile(np.array([[0.32, 0.34, 0.34], [0.34, 0.32, 0.34], [0.34, 0.34, 0.32]]), (T, 1, 1))
    accept = np.ones((T, R, 3, 8))
    for b in range(8):
        accept[:, :, :, b] = 3.1 if POPCOUNT[b] in (0, 2) else 0.24
    mix = np.zeros((T, 3, 3))
    for j in range(3):
        mix[:, j, :] = 0.04
        mix[:, j, j] = 0.92
    panel = np.array([rng.choice(24, size=K, replace=False) for _ in range(T)], dtype=np.int64)
    gain = rng.uniform(0.42, 0.78, size=(T, K))
    bg = rng.uniform(0.6, 1.2, size=(T, K))
    signal = _make_signal(rng, T, R, Q, base=2.6, res_s=1.45, mode_s=0.65, act_s=0.48)
    routing = np.zeros((N, N))
    reset = np.zeros((N, N))
    for n in range(N):
        for off in (0, 1, 2):
            routing[n, (n + off) % N] = 1.0
        for off in (1, 2, 3):
            reset[n, (n + off) % N] = 1.0
    seal = np.full((N, N, R), 1e-6, dtype=np.float64)
    for a in range(N):
        b1, b2 = (a + 1) % N, (a + 2) % N
        if a < 7:
            seal[a, b1, 0] = 1.0
            seal[a, b2, 4] = 1.0
        else:
            seal[a, b1, 2] = 1.0
            seal[a, b1, 0] = 0.08
            seal[a, b2, 2] = 1.0
            seal[a, b2, 4] = 0.08
    meter = np.full((N, T), -1, dtype=np.int64)
    meter[:, T - 1] = np.array([4, 5, 4, 5, 4, 5, 4, 5], dtype=np.int64)
    y = rng.integers(0, 5, size=(N, T, K), dtype=np.int64)
    pulse = np.zeros((N, T, 2), dtype=np.int64)
    for row in range(N):
        for t in range(T):
            pulse[row, t] = [10, 1] if (row + t) % 2 == 0 else [1, 10]
    regimes.append(("R4_valve_residue_demixing", _check_contract_types(dict(
        start=start, finish=finish, prior=prior, initial=initial, step=step, order=order,
        flow=flow, switch=switch, accept=accept, mix=mix, panel=panel, gain=gain, background=bg,
        y=y, meter=meter, signal=signal, pulse=pulse, window=np.ones(T, dtype=np.int64),
        routing=routing, reset=reset, cut=np.array([cut], dtype=np.int64),
        balance=np.array([12], dtype=np.int64), seal=seal,
    ))))

    # ---- Regime 5: end_cut_blind_continuity (N=8, T=6, K=3, Q=6, C=5 == T-1) ----
    # Second cartridge has ZERO pulse visits; reset + seal + meter[T-1] disambiguates pi across shifted 4x4 blocks!
    rng = np.random.default_rng(55005)
    N, T, K, Q, cut = 8, 6, 3, 6, 5
    R = Q + 1
    start, finish = _make_anchors(rng, N)
    prior = np.zeros((N, 3, 22))
    prior[:, :, 0] = 0.5
    prior[:, :, 1] = 0.5
    initial = np.array([0.33, 0.34, 0.33])
    step = _make_coupled_step(rng, T, rev_strength=0.4)
    order = np.array([[0, 1, 2], [2, 1, 0], [1, 2, 0], [2, 0, 1], [0, 2, 1], [1, 0, 2]], dtype=np.int64)
    flow = np.broadcast_to(np.where(u_v[:, None, None] == u_v[None, None, :], 2.0, 0.5)[None, None], (T, 3, 22, 22, 22)).copy()
    switch = np.tile(np.array([[0.45, 0.28, 0.27], [0.27, 0.45, 0.28], [0.28, 0.27, 0.45]]), (T, 1, 1))
    accept = np.ones((T, R, 3, 8))
    mix = np.zeros((T, 3, 3))
    for j in range(3):
        mix[:, j, :] = 0.08
        mix[:, j, j] = 0.84
    panel = np.array([rng.choice(24, size=K, replace=False) for _ in range(T)], dtype=np.int64)
    gain = rng.uniform(0.30, 0.55, size=(T, K))
    bg = rng.uniform(0.8, 1.4, size=(T, K))
    signal = _make_signal(rng, T, R, Q, base=2.6, res_s=0.65, mode_s=0.58, act_s=0.52)
    routing = np.zeros((N, N))
    reset = np.zeros((N, N))
    for b0 in (0, 4):
        for r in range(b0, b0 + 4):
            for c in range(b0, b0 + 4):
                routing[r, c] = 1.0
    for b0 in (2, 6):
        idxs = [(b0 + k) % N for k in range(4)]
        for r in idxs:
            for c in idxs:
                reset[r, c] = 1.0
    meter = np.full((N, T), -1, dtype=np.int64)
    meter[:, T - 1] = np.array([3, 4, 3, 4, 3, 4, 3, 4], dtype=np.int64)
    seal = np.full((N, N, R), 1e-6, dtype=np.float64)
    for a in range(N):
        seal[a, (a + 2) % N, 4] = 1.0
        seal[a, (a + 3) % N, 3] = 1.0
        seal[a, (a + 1) % N, 3] = 0.08
        seal[a, (a + 1) % N, 4] = 0.08
    y = rng.integers(0, 4, size=(N, T, K), dtype=np.int64)
    pulse = np.zeros((N, T, 2), dtype=np.int64)
    for row in range(N):
        for t in range(T):
            pulse[row, t] = [8, 1] if (row + t) % 2 == 0 else [1, 8]
    regimes.append(("R5_end_cut_blind_continuity", _check_contract_types(dict(
        start=start, finish=finish, prior=prior, initial=initial, step=step, order=order,
        flow=flow, switch=switch, accept=accept, mix=mix, panel=panel, gain=gain, background=bg,
        y=y, meter=meter, signal=signal, pulse=pulse, window=np.ones(T, dtype=np.int64),
        routing=routing, reset=reset, cut=np.array([cut], dtype=np.int64),
        balance=np.array([int(meter[:, T - 1].sum())], dtype=np.int64), seal=seal,
    ))))

    # ---- Regime 6: full_12well_10visit_stress (N=12, T=10, K=12, Q=10, C=4) ----
    # Full max scale (N=12, T=10, Q=10), three shifted 4x4 overlapping blocks (degree 4!),
    # cyclic shift + modular balance across all 12 wells, reversing order, interleaved window!
    rng = np.random.default_rng(56006)
    N, T, K, Q, cut = 12, 10, 12, 10, 4
    R = Q + 1
    start, finish = _make_anchors(rng, N)
    prior = np.zeros((N, 3, 22))
    prior[:, :, :4] = np.array([0.46, 0.46, 0.04, 0.04])
    initial = np.array([0.34, 0.33, 0.33])
    step = _make_coupled_step(rng, T, rev_strength=0.45)
    perms = [[0, 1, 2], [2, 1, 0], [1, 2, 0], [2, 0, 1], [0, 2, 1], [1, 0, 2]]
    order = np.array([perms[t % 6] for t in range(T)], dtype=np.int64)
    flow = np.broadcast_to(np.where(u_v[:, None, None] == u_v[None, None, :], 2.15, 0.46)[None, None], (T, 3, 22, 22, 22)).copy()
    switch = np.tile(np.array([[0.46, 0.27, 0.27], [0.27, 0.46, 0.27], [0.27, 0.27, 0.46]]), (T, 1, 1))
    accept = np.ones((T, R, 3, 8))
    for b in range(8):
        accept[:, :, :, b] = 3.2 if POPCOUNT[b] in (0, 2, 3) else 0.25
    mix = np.zeros((T, 3, 3))
    for j in range(3):
        mix[:, j, :] = 0.07
        mix[:, j, j] = 0.86
    panel = np.array([rng.choice(24, size=K, replace=False) for _ in range(T)], dtype=np.int64)
    gain = rng.uniform(0.18, 0.34, size=(T, K))
    bg = rng.uniform(0.9, 1.5, size=(T, K))
    signal = _make_signal(rng, T, R, Q, base=2.4, res_s=0.65, mode_s=0.52, act_s=0.48)
    routing = np.zeros((N, N))
    reset = np.zeros((N, N))
    for b0 in (0, 4, 8):
        for r in range(b0, b0 + 4):
            for c in range(b0, b0 + 4):
                routing[r, c] = 1.0
    for b0 in (2, 6, 10):
        idxs = [(b0 + k) % N for k in range(4)]
        for r in idxs:
            for c in idxs:
                reset[r, c] = 1.0
    seal = np.full((N, N, R), 1e-6, dtype=np.float64)
    for a in range(N):
        b1, b2 = (a + 1) % N, (a + 2) % N
        if a < 11:
            seal[a, b1, 0] = 1.0
            seal[a, b2, 4] = 1.0
        else:
            seal[a, b1, 2] = 1.0
            seal[a, b1, 0] = 0.08
            seal[a, b2, 2] = 1.0
            seal[a, b2, 4] = 0.08
    meter = np.full((N, T), -1, dtype=np.int64)
    meter[:, T - 1] = np.array([6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7], dtype=np.int64)
    y = rng.integers(0, 4, size=(N, T, K), dtype=np.int64)
    pulse = np.zeros((N, T, 2), dtype=np.int64)
    for row in range(N):
        for t in range(T):
            pulse[row, t] = [8, 1] if (row + t) % 2 == 0 else [1, 8]
    regimes.append(("R6_full_12well_10visit_stress", _check_contract_types(dict(
        start=start, finish=finish, prior=prior, initial=initial, step=step, order=order,
        flow=flow, switch=switch, accept=accept, mix=mix, panel=panel, gain=gain, background=bg,
        y=y, meter=meter, signal=signal, pulse=pulse,
        window=np.array([1, 0, 1, 1, 1, 1, 1, 0, 1, 1], dtype=np.int64),
        routing=routing, reset=reset, cut=np.array([cut], dtype=np.int64),
        balance=np.array([20], dtype=np.int64), seal=seal,
    ))))

    return regimes
