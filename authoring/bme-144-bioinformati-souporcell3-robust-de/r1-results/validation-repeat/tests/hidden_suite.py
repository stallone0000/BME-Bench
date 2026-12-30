"""Independent serial capture experiments."""
import numpy as np

EPS = .009
LANES = 4


def design(name, seed, k, n, w, rho, rate, pedigree, imbalance, ct, strength,
           disc_cov, prior, minor, burst, overlap, novel):
    return dict(name=name, family=name, seed=seed, k=k, n=n, m=k*40, l=2*w,
                rho=rho, rate=rate, prior=prior, minor=minor, burst=burst,
                pedigree=pedigree, imbalance=imbalance, het_spread="mild",
                n_ct=ct, ct_strength=strength, disc_cov=disc_cov,
                disc_depth_p=(.38,.30,.19,.13), overlap=overlap, novel=novel)


EXPERIMENTS = [
    design("Skew",       8101,20,1760,560,.07,.11,"light",    "severe",   2,.30,.137,.28,.22,.42,30,52),
    design("Sibships",   8201,18,1620,544,.06,.00,"sibships", "moderate", 2,.25,.135,.28,.23,.41,31,55),
    design("Coincidence",8301,18,1870,544,.07,.20,"light",    "moderate", 2,.20,.134,.32,.20,.38,31,55),
    design("Expression", 8401,16,1500,512,.06,.11,"none",     "severe",   5,.74,.137,.28,.23,.40,29,51),
    design("Background", 8501,18,1800,560,.13,.12,"light",    "moderate", 3,.28,.140,.27,.24,.54,37,64),
    design("Compound",   8601,24,2300,608,.09,.14,"heavy",    "severe",   4,.50,.142,.28,.23,.44,36,63),
]


def _make_pedigree_genotypes(rng, k, l, freq, pedigree_type="none", perm=None):
    """Outbred Mendelian pedigrees preserving exact marginal Binomial(2, freq) per donor."""
    haps = np.zeros((k, 2, l), dtype=np.uint8)

    def founder():
        return (rng.random((2, l)) < freq[None, :]).astype(np.uint8)

    def child(p1, p2):
        c1 = rng.integers(0, 2, size=l)
        c2 = rng.integers(0, 2, size=l)
        idx = np.arange(l)
        return np.stack([p1[c1, idx], p2[c2, idx]], axis=0)

    if pedigree_type == "none":
        for d in range(k):
            haps[d] = founder()
    elif pedigree_type == "light":
        idx = 0
        for _ in range(2):
            if idx + 1 < k:
                p1, p2 = founder(), founder()
                haps[idx] = p1
                haps[idx + 1] = child(p1, p2)
                idx += 2
        if idx + 1 < k:
            p1, p2 = founder(), founder()
            haps[idx] = child(p1, p2)
            haps[idx + 1] = child(p1, p2)
            idx += 2
        while idx < k:
            haps[idx] = founder()
            idx += 1
    elif pedigree_type == "heavy":
        idx = 0
        while idx + 4 <= k and idx < int(0.8 * k):
            p1, p2 = founder(), founder()
            haps[idx] = p1
            haps[idx + 1] = p2
            haps[idx + 2] = child(p1, p2)
            haps[idx + 3] = child(p1, p2)
            idx += 4
            if idx < k and idx < int(0.8 * k):
                haps[idx] = child(p1, p2)
                idx += 1
        while idx < k:
            haps[idx] = founder()
            idx += 1
    elif pedigree_type == "sibships":
        idx = 0
        while idx + 3 <= k and idx < int(0.85 * k):
            p1, p2 = founder(), founder()
            for _ in range(3):
                haps[idx] = child(p1, p2)
                idx += 1
        while idx < k:
            haps[idx] = founder()
            idx += 1
    else:
        raise ValueError(f"Unknown pedigree type: {pedigree_type}")

    if perm is None:
        perm = rng.permutation(k)
    haps = haps[perm]
    return haps[:, 0, :] + haps[:, 1, :]


def _obs_alt_prob(p_cell, ambient, rho):
    p_pre = (1.0 - rho) * p_cell + rho * ambient
    return EPS + (1.0 - 2.0 * EPS) * p_pre


def _gen_coverage(rng, n_cells, l, mean_cov, depth_probs, n_cell_types=1, ct_strength=0.0):
    """Generate (n_cells, l) depth matrix in {0..4}, strictly independent of donor/doublet."""
    cell_scale = rng.lognormal(mean=-0.05, sigma=0.30, size=(n_cells, 1))
    locus_scale = rng.gamma(shape=3.5, scale=1.0 / 3.5, size=(1, l))
    if n_cell_types > 1 and ct_strength > 0.0:
        ct = rng.integers(0, n_cell_types, size=n_cells)
        lmod = rng.integers(0, n_cell_types + 1, size=l)
        mult = np.ones((n_cell_types, l), dtype=np.float64)
        for t in range(n_cell_types):
            in_mod = (lmod == t)
            other_mod = (lmod < n_cell_types) & (lmod != t)
            mult[t, in_mod] = 1.0 + ct_strength * (n_cell_types - 1)
            mult[t, other_mod] = max(0.10, 1.0 - ct_strength)
        mult /= mult.mean()
        ct_factor = mult[ct]
    else:
        ct_factor = 1.0

    p_cov = mean_cov * cell_scale * locus_scale * ct_factor
    p_cov = np.clip(p_cov, 0.0, 0.85)
    cur_mean = float(p_cov.mean())
    if cur_mean > 0.0:
        p_cov = np.clip(p_cov * (mean_cov / cur_mean), 0.0, 0.90)
    covered = rng.random((n_cells, l)) < p_cov
    min_cov = min(12, l)
    counts = covered.sum(axis=1)
    low = np.where(counts < min_cov)[0]
    for i in low:
        pick = rng.choice(l, size=min_cov, replace=False)
        covered[i, pick] = True

    depths = np.zeros((n_cells, l), dtype=np.uint8)
    n_cov = int(covered.sum())
    d_vals = rng.choice(np.array([1, 2, 3, 4], dtype=np.uint8), size=n_cov, p=depth_probs)
    depths[covered] = d_vals
    return depths


def generate_experiment(cfg):
    """Deterministically generate the discovery panel matching CONTRACT.md."""
    rng = np.random.default_rng(cfg["seed"])
    k, n, l = cfg["k"], cfg["n"], cfg["l"]

    freq = rng.uniform(0.12, 0.88, size=l).astype(np.float64)
    if cfg["het_spread"] == "mild":
        het = np.clip(rng.normal(0.5, 0.08, size=l), 0.26, 0.74).astype(np.float64)
    else:
        het = rng.uniform(0.18, 0.82, size=l).astype(np.float64)

    order = rng.permutation(k)
    geno = _make_pedigree_genotypes(rng, k, l, freq, cfg["pedigree"], order)
    expr = np.where(geno == 0, 0.0, np.where(geno == 2, 1.0, het[None, :]))

    # Discovery singlet counts & doublet sampling
    n_dub = int(round(n * cfg["rate"]))
    n_sing = n - n_dub
    if cfg["imbalance"] == "severe":
        n_rare = max(4, int(round(0.32 * k)))
        rare_counts = rng.integers(26, 40, size=n_rare)
        rem = n_sing - int(rare_counts.sum()) - 45*(k-n_rare)
        ab_counts = 45 + rng.multinomial(rem, rng.dirichlet(np.full(k-n_rare, 3.0)))
        sing_counts = np.concatenate([rare_counts, ab_counts])
        rng.shuffle(sing_counts)
        weights = sing_counts / sing_counts.sum()
    else:
        alpha = 8.0 if cfg["imbalance"] == "balanced" else 2.5
        weights = rng.dirichlet(np.full(k, alpha))
        min_s = int(cfg.get("min_sing", 30))
        base = np.full(k, min_s, dtype=int)
        rem = n_sing - int(base.sum())
        extra = rng.multinomial(rem, weights)
        sing_counts = base + extra
        weights = sing_counts / sing_counts.sum()

    ambient = np.clip(0.85 * (weights[:, None] * expr).sum(axis=0) + 0.15 * freq, 0.02, 0.98).astype(np.float64)

    disc_is_dub = np.zeros(n, dtype=bool)
    disc_d1 = np.zeros(n, dtype=np.int64)
    disc_d2 = np.full(n, -1, dtype=np.int64)
    pos = 0
    for d in range(k):
        c = int(sing_counts[d])
        disc_d1[pos:pos + c] = d
        pos += c
    for i in range(n_sing, n):
        disc_is_dub[i] = True
        a = int(rng.choice(k, p=weights))
        w2 = weights.copy()
        w2[a] = 0.0
        w2 /= w2.sum()
        b = int(rng.choice(k, p=w2))
        disc_d1[i], disc_d2[i] = (a, b) if a < b else (b, a)

    perm_d = rng.permutation(n)
    disc_is_dub = disc_is_dub[perm_d]
    disc_d1 = disc_d1[perm_d]
    disc_d2 = disc_d2[perm_d]

    disc_depths = _gen_coverage(
        rng, n, l, cfg["disc_cov"], cfg["disc_depth_p"],
        cfg["n_ct"], cfg["ct_strength"],
    )
    disc_alt = np.zeros((n, l), dtype=np.uint8)
    disc_ref = np.zeros((n, l), dtype=np.uint8)
    rho = float(cfg["rho"])
    for i in range(n):
        cols = np.nonzero(disc_depths[i])[0]
        if disc_is_dub[i]:
            p_cell = 0.5 * (expr[disc_d1[i], cols] + expr[disc_d2[i], cols])
        else:
            p_cell = expr[disc_d1[i], cols]
        p_obs = _obs_alt_prob(p_cell, ambient[cols], rho)
        d_i = disc_depths[i, cols]
        a_i = rng.binomial(d_i, p_obs).astype(np.uint8)
        disc_alt[i, cols] = a_i
        disc_ref[i, cols] = d_i - a_i

    return dict(cfg=cfg, k=k, freq=freq, het=het, ambient=ambient, rho=rho,
                rate=cfg["rate"], disc_alt=disc_alt, disc_ref=disc_ref,
                disc_is_dub=disc_is_dub, disc_d1=disc_d1, geno=geno,
                rng=rng, weights=weights, order=order)


def next_panel(exp, epoch):
    """Advance by one block, generating only the present observations."""
    cfg, rng, k = exp["cfg"], exp["rng"], exp["k"]
    m, w = cfg["m"], cfg["l"]//2
    f = rng.uniform(.12, .88, w)
    g = _make_pedigree_genotypes(rng, k, w, f, cfg["pedigree"], exp["order"])
    h = rng.uniform(.045, .17, w)
    h = np.where(rng.random(w) < .5, h, 1-h)
    soup = np.clip(.85*(exp["weights"] @ (g*.5)) + .15*f, .02, .98)
    for key, new in (("het", h), ("freq", f), ("geno", g), ("ambient", soup)):
        exp[key] = np.concatenate((exp[key][...,w:], new), axis=-1)
    # Lane chemistry and expression vary independently of donor and loading.
    factor = (1.08, .91, 1.03, .98)[epoch]
    burst = cfg["burst"] + (.05, -.06, .06, -.05)[epoch]
    minor = cfg["minor"] + (.015, -.01, -.015, .01)[epoch]
    prior = cfg["prior"] + (-.02, .03, -.03, .02)[epoch]
    depths = [_gen_coverage(rng, m, w, cfg[panel]*factor*(1.12 if panel=="overlap" else 1.05)/w, (.32,.29,.22,.17),
                            cfg["n_ct"], cfg["ct_strength"]*.54)
              for panel in ("overlap","novel")]
    depth = np.hstack(depths)
    dub = rng.permutation(m) < round(m*prior)
    first = rng.integers(k, size=m)
    second = (first+rng.integers(1,k,size=m)) % k
    types = rng.integers(2, size=(2,m))
    row, col = np.nonzero(depth)
    d = depth[row,col]

    def expression(donor, state):
        copies = exp["geno"][donor[row],col]
        z = exp["het"][col]
        return np.where(copies == 1, np.where(state[row], 1-z, z), copies*.5)

    major = expression(first, types[0])
    minor_expr = expression(second, types[1])
    x = major + minor*dub[row]*(minor_expr-major)
    prob = _obs_alt_prob(x, exp["ambient"][col], cfg["rho"]+.04)
    alt = np.zeros_like(depth)
    alt[row,col] = np.where(rng.random(len(d)) < burst, d*(rng.random(len(d)) < prob),
                            rng.binomial(d,prob))
    exp.update(read_is_dub=dub, read_d1=first, read_d2=second,
               true_dosage=exp["geno"]*.5)
    return dict(alt=alt, ref=depth-alt, k=k, freq=exp["freq"], het=exp["het"],
                ambient=exp["ambient"], rho=cfg["rho"], rate=cfg["rate"],
                burst=burst, minor=minor, prior=prior)


def generate_small_contract_fixture(seed, rate=0.0):
    cfg = design("small",seed,6,180,80,.06,rate,"none","balanced",1,0.,.18,.25,.28,.3,14,18)
    cfg.update(m=120, min_sing=15)
    return generate_experiment(cfg)


EXPERIMENTS = [dict(design_row, name=f"{design_row['family']}_{rep+1}",
                    seed=design_row["seed"]+1000*rep)
               for design_row in EXPERIMENTS for rep in range(3)]

for config in EXPERIMENTS:
    config["seed"] += 73000
