from pathlib import Path
p=Path('tests/verify.py')
s=p.read_text()
s=s.replace('N: int = 320','N: int = 384').replace('rng = np.random.default_rng(spec["seed"])','rng = np.random.default_rng(spec["seed"] + 35203)')
s=s.replace('    e_true = rng.normal', '''    # An RSVP controller moves both repeating items on a counterbalanced wheel.
    # Preserve the target marginal even for sparse and nonstationary schedules.
    states = np.argwhere(~np.eye(J, dtype=bool))
    first, second = states.T
    joint = np.empty((R - 1, len(states), len(states)))
    for r in range(R - 1):
        wheel = rng.permutation(J)
        dest = rng.permutation(J)
        delta = (wheel[second] - wheel[first]) % J
        offset = (dest[second] - dest[first]) % J
        preferred = delta[:, None] == offset
        sync = spec.get("sync", .94)
        joint[r] = transition[r, first[:, None], first] * (
            (1 - sync)/(J - 1) + sync * preferred)

    # Biphasic centro-parietal attention component with a late positive peak.
    topo = np.exp(-((row_y - .36)**2 + .2*col_x**2)/.22)
    wave = np.exp(-.5*((t_erp-.355)/.067)**2) - .5*np.exp(-.5*((t_erp-.21)/.046)**2)
    attention = np.outer(topo, wave)
    attention *= spec.get("cue", .72)*spec["snr"]/np.linalg.norm(attention)
    polarity = rng.choice([-1., 1.], (R, J))
    decay = np.exp(-isi/(fs*spec.get("tau", .36)))
    depth = spec.get("depth", .48)
    rng = np.random.default_rng(spec["seed"] + 932030)
    e_true = rng.normal''')
s=s[:s.index('    Z_true =')] + '''    foil = rng.normal(size=(N, D))
    labels = np.empty((N, R), dtype=int)
    labels[:, 0] = rng.choice(len(states), p=initial[first]/(J-1), size=N)
    for r in range(R - 1):
        prob = joint[r, labels[:, r]]
        labels[:, r+1] = (rng.random((N, 1)) >= prob.cumsum(1)).sum(1)
    Z_true = first[labels]
    F_true = second[labels]
''' + s[s.index('    rho = float(spec'):]
s=s[:s.index('        for n in range(N):\n            z = Z_true')] + '''        rows = np.arange(N)
        x[rows, Z_true[:, r]] = alpha * e_true + scatter*rng.normal(size=(N,D))
        x[rows, F_true[:, r]] = alpha * foil + scatter*rng.normal(size=(N,D))
        evoked = np.zeros((N, C, T), dtype=np.float64)
        history = np.zeros((N, D))
        for j in range(J):
            t0 = 40 + j * isi
            drive = polarity[r,j]*x[:, j]
            wave = (drive - depth*history) @ h.reshape(D,-1)
            history = decay*history + drive
            burst = wave.reshape(N,C,200)
            burst[Z_true[:, r] == j] += attention
            evoked[:, :, t0 : t0 + 200] += burst
''' + s[s.index('        evoked *= gain'):]
s=s.replace('np.einsum("nk,kct->nct", u, nuisance[r])','(u @ nuisance[r].reshape(K,-1)).reshape(N,C,T)')
s=s.replace('        transition=transition,','''        transition=transition, pair_transition=joint, attention=attention,
        polarity=polarity, decay=float(decay), depth=depth, seen=R,''')
s=s.replace('def snapshot_payload', '''def prefix(p):
    # Give the decoder private copies. Even ndarray bases contain no future samples.
    early = {k: v.copy() if isinstance(v,np.ndarray) else v for k,v in p.items()}
    early["seen"] = 4
    early["eeg"][4:] = 0
    early["gain"][4:] = 0
    return early


def snapshot_payload''')
p.write_text(s)
