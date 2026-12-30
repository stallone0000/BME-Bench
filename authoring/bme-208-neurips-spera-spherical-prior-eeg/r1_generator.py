# Site count, neural modes, leads, gap, RC retention, cable scale,
# ocular scale, lead noise, montage, excluded sites, slip scale, fault RMS.
REGIMES = {
    "mobile": (16, 5, 6, 5, .89, .9, .65, .16, "alt_chain", 2, .12, .94),
    "frontal": (18, 6, 6, 4, .94, .6, 1.35, .18, "split_hub", 3, .07, .98),
    "sparse": (20, 6, 5, 5, .92, .8, .75, .14, "random", 8, .09, 1.1),
    "traction": (14, 5, 6, 4, .85, 1.6, .85, .17, "random", 0, .16, 1.25),
}
PER_GROUP = 40
SEED = 471938
L, P = 10, 2
B = 200 * P // L


def stream(rng, name, ref_config, ref_spatial):
    C, K, M, g, alpha, scale, eyes, noise, style, excluded, slip, sd = REGIMES[name]
    N = K + 2
    xyz = sample_scalp_coords(rng, C)
    poles = sample_poles(rng, K)
    coeff = np.array([0., .32, .28, .24, .19, .16, .12, .08, .06]) * rng.uniform(.7, 1.3, 9)
    G = reference_lead_field(ref_config, ref_spatial, coeff, xyz, poles)
    freq = np.r_[rng.uniform(2, 31, K), rng.uniform(.6, 3, 2)]
    if name == "frontal":
        freq[:3] = rng.uniform(1.5, 6, 3)
    decay = np.r_[rng.uniform(.979, .997, K), rng.uniform(.982, .996, 2)]
    rot = decay * np.exp(1j * np.pi * freq / 100)
    innov = np.sqrt(1 - decay**2)
    z = rng.normal(size=N) + 1j * rng.normal(size=N)
    sites = rng.permutation(C)
    allowed = sites[excluded:]
    target = rng.uniform(size=(C, P)) < .5
    target[sites[:max(2, excluded)]] = True
    if name == "frontal":
        target[xyz[:, 1] > .4] = True
    coupling = rng.normal(size=(C, 2))
    gain = rng.normal(size=2)
    head = np.zeros(C)
    tilt = 0.
    fault, offset = C, 0
    for b in range(B):
        jolt = rng.random() < .19
        tilt = .86 * tilt + rng.normal() * slip * (1. if jolt else .24)
        c, s = np.cos(tilt), np.sin(tilt)
        cap = xyz @ np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
        live = reference_lead_field(ref_config, ref_spatial, coeff, cap, poles)
        ocular = make_ocular_maps(rng, cap)
        D = make_tree_leads(rng, C, M, allowed, style)
        used = np.flatnonzero(np.any(D, axis=0))
        amp = rng.uniform(.75, 1.25, N) * np.r_[np.full(K, K**-.5), eyes, eyes]
        sigma = noise * rng.uniform(.7, 1.3, M)
        p, r = (.82 if jolt else .47), rng.uniform(.65, .94)
        stay, lock, eta = (.12, .33, .6) if jolt else (.58, .86, .99)
        retain = b and (fault == C or fault in used) and rng.random() < stay
        if not retain:
            fault = int(rng.choice(used)) if rng.random() < p else C
        if not retain or rng.random() >= lock:
            offset = int(rng.integers(g + 1))
        if b:
            gain = eta * gain + np.sqrt(1 - eta**2) * rng.normal(size=2)
        acceleration = np.cumsum(rng.normal(size=(L, 2)), axis=0) / np.sqrt(L)
        drive = coupling[:, None] * acceleration * scale * (2. if jolt else 1.)
        X = np.empty((C, L))
        raw = np.empty((M, L))
        for i in range(L):
            if b or i:
                z = rot * z + innov * (rng.normal(size=N) + 1j * rng.normal(size=N))
            modes = amp * z.real
            X[:, i] = G @ modes[:K]
            v = live @ modes[:K] + ocular @ modes[K:] + drive[:, i] @ gain
            if fault < C:
                a = sd * rng.normal() if i == 0 else r * a + sd * np.sqrt(1-r*r) * rng.normal()
                v[fault] += a
            raw[:, i] = D @ (v - head) + sigma * rng.normal(size=M)
            head = alpha * head + (1-alpha) * v
        y = raw.copy()
        y[M//2:, :L-g] = raw[M//2:, offset:offset+L-g]
        y[M//2:, L-g:] = 0.
        packet = dict(xyz=xyz, poles=poles, coeff=coeff, ocular=ocular, cap=cap,
                      freq=freq, decay=decay, amp=amp[None], leads=D[None],
                      sigma=sigma[None], fault=np.array([p, sd, r]), gap=np.array([g]),
                      y=y[None], target=target, index=np.array([b]), drive=drive,
                      dynamics=np.array([alpha, eta, stay, lock]))
        # No views into the simulator. Only already acquired samples cross this boundary.
        yield {k: v.copy() for k, v in packet.items()}, (G, X, offset, fault)


