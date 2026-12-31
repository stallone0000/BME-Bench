def eval_case_losses(case, miss_ref, K, field, weights, reserve):
    # Separate reference for microscopic burden from single-bit omissions.
    d = np.max(np.einsum("sgrb,b->sgr", case["organ"], weights), axis=0)
    functional = (d * reserve).sum(axis=1) / (12 * K)
    bath = np.dot(case["bath"], weights) / K
    m = miss_ref.mean(axis=0)
    p = np.array([m[255 ^ (128 >> j)] for j in range(8)])
    _, valid, _, _ = diag_feasible_summary(case["scans"], miss_ref, case["tau"])
    ref = min(p[JOINT_BITS[f] == 0].sum() for f in valid if f.bit_count() <= K)
    dose = np.einsum("sjb,b->sj", case["target"], weights).reshape(3,8,3)
    survival = np.maximum(0., 1. - dose.min(axis=(0,2)))**2
    return np.r_[functional, bath, p @ survival / max(ref, 1e-10)]


# (name, offset, spread, diagnostic quality, setup, cross-dose, interference,
#  projection noise, contaminated fraction, dropout, cord load)
REGIME_SPECS = [
    ("lateral_drift", 41, "lat", "clean", .055,.042, .82,.020,.14,.08,.38),
    ("midline_dropout", 83, "midline", "missing", .063,.054, .74,.025,.11,.22,.42),
    ("chain_streaks", 129, "chain", "noisy", .06,.085, .86,.016,.19,.08,.41),
    ("tail_discordance", 160, "bimodal", "discordant", .06,.045, .68,.026,.16,.13,.45),
    ("offset_washout", 239, "lat", "missing", .095,.054, .90,.014,.13,.13,.43),
    ("cord_interference", 301, "midline", "noisy", .055,.055, .78,.022,.16,.12,.57),
]


def acquisition(rng, f, interference, noise, corruption, missing):
    # Blood-pool retention is a different spatial map. Relative contribution
    # falls over the dynamic scan. Different frames have different views.
    pool = 1 + interference * (1 - f) + rng.normal(0, .11, f.shape)
    pool = pool.clip(.06)
    pool /= pool.mean(axis=1, keepdims=True)
    frames, bins = 8, 56
    rho = np.linspace(2.5, .35, frames) * rng.uniform(.91, 1.09, frames)
    a = np.zeros((frames, bins, 36))
    idx = rng.random(a.shape).argsort(axis=2)[:, :, :5]
    np.put_along_axis(a, idx, rng.uniform(.06, 1, idx.shape), axis=2)
    a *= rng.uniform(.55, 1.55, (frames,bins,1)) / a.sum(axis=-1,keepdims=True)
    gain = rng.uniform(.62, 1.65, (frames,1))
    gain[frames//2:] *= rng.choice([.76,1.32])
    offset = rng.uniform(-.45,.55,(frames,1))
    z = f.ravel() + rho[:,None] * pool.ravel()
    y = gain * np.einsum("frj,fj->fr", a, z) + offset
    y += rng.normal(size=y.shape) * noise
    # Random bad bins and contiguous streaks, with no reliability flag.
    for row in y:
        bad = rng.random(bins) < corruption
        start = rng.integers(bins-5)
        bad[start:start+3] = True
        row[bad] += rng.laplace(0, 2.4, bad.sum())
    ok = (rng.random(y.shape) >= missing).astype(float)
    return dict(view=a, wash=rho, signal=y*ok, live=ok)


def generate_regime_phantom(rng, spec, idx):
    _, _, spread, quality, setup, cross, interference, noise, corruption, missing, load = spec
    # Equal representation of small and large elective volumes.
    k = 3 + idx % 2
    while True:
        theta, scans, cal, tau, miss = _gen_spread_and_scans(
            rng, int(rng.integers(12, 29)), spread, quality, 1.025)
        pos, valid, K, q = diag_feasible_summary(scans, miss, tau)
        if K == k and pos.bit_count() < K and np.min(abs(q-tau)) > 1e-7:
            break
    # Sector paths can traverse either of two lobes per organ. Each library
    # contains conformal fields, adjacent-level apertures, and oblique fields.
    patches = np.array([rng.permutation(12) for _ in range(3)]).reshape(3,3,4)
    f = np.empty((3,12))
    for g in range(3):
        vals = np.array([.21, 1.72, 1.07])[:, None] * rng.uniform(.76,1.24,(3,4))
        f[g,patches[g]] = vals / vals.mean(axis=1,keepdims=True) * np.array([.21,1.72,1.07])[:,None]
    images = acquisition(rng, f, interference, noise, corruption, missing)
    # Symmetric route set, independently shuffled so column indices do not
    # identify the relative uptake of either lobe.
    paths = JOINT_BITS[:8,-3:]
    pairs = np.array([0,1,2,4,5,6])
    level = np.r_[np.tile(np.arange(8),8), np.tile(pairs,8),rng.integers(0,8,32)]
    route = np.r_[np.repeat(paths,8,0),np.repeat(paths,6,0),rng.integers(0,3,(32,3))]
    B = len(level)
    shared = (np.arange(B)>=64) & (np.arange(B)<112)
    oblique = np.arange(B)>=112
    incidence = np.eye(8)[level]
    incidence[shared,level[shared]+1] = 1
    near = np.eye(8,k=1)+np.eye(8,k=-1)
    near[3,4]=near[4,3]=0
    core = incidence + (1-incidence)*(incidence @ near)*rng.uniform(.3,1,(B,8))*cross
    nominal = core.T.repeat(3,axis=0)*rng.uniform(.976,1.024,(24,B))
    slope = rng.uniform(-setup,setup,(24,B))
    slope[:,oblique] *= 3
    target = np.stack([nominal,nominal*(1+slope),nominal*(1-slope)])
    # Trade paths with different scatter, traversal length and cord proximity.
    cost = rng.uniform(.85,1.28,B)
    mult = (1 + .66*shared) * np.where(oblique,.78,1.)
    bath = cost * mult
    cord0 = rng.uniform(.52,.97,(4,B))*load*mult/k
    cord0[:,oblique] *= 2.7
    cord = cord0 * rng.uniform(.91,1.12,(3,4,B))
    scale = rng.uniform(.68,1.32,(3,1,B)) / cost**.84 * mult
    organ0 = rng.uniform(.0038,.0056,(3,12,B))
    for g in range(3):
        organ0[g,patches[g,route[:,g]],np.arange(B)[:,None]] = rng.uniform(.077,.105,(B,4))
    organ = organ0 * scale * rng.uniform(.92,1.09,(3,3,12,B))
    order = rng.permutation(B)
    case = dict(theta=theta, scans=scans, cal=cal, tau=tau, target=target[:,:,order],
                organ=organ[:,:,:,order], cord=cord[:,:,order], bath=bath[order],
                volume=.011*k, **images)
    return case, f


