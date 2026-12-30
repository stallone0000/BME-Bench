"""Independent hidden biomedical benchmark generator strictly derived from CONTRACT.md."""
import numpy as np

EPS = 0.009

# 12 independent adversarial biomedical experiments across 6 distinct regime families.
EXPERIMENTS = [
    # Family 1: Severe donor imbalance & rare-donor collapse
    dict(
        name="F1_imbal_20", family="F1_imbalance", seed=7101,
        k=20, n=1700, m=2400, l=1200,
        rho=0.06, rate=0.09, prior=0.25, minor=0.23, burst=0.38,
        pedigree="none", imbalance="severe", het_spread="mild",
        n_ct=2, ct_strength=0.25,
        disc_cov=0.125, disc_depth_p=(0.38, 0.30, 0.19, 0.13),
        read_cov=0.100, read_depth_p=(0.36, 0.30, 0.20, 0.14),
    ),
    dict(
        name="F1_imbal_28", family="F1_imbalance", seed=7102,
        k=28, n=2500, m=3200, l=1350,
        rho=0.07, rate=0.11, prior=0.26, minor=0.22, burst=0.40,
        pedigree="light", imbalance="severe", het_spread="mild",
        n_ct=3, ct_strength=0.30,
        disc_cov=0.122, disc_depth_p=(0.38, 0.30, 0.19, 0.13),
        read_cov=0.096, read_depth_p=(0.34, 0.30, 0.21, 0.15),
    ),
    # Family 2: Familial pedigrees & dense genotype sharing (includes rate=0.0 boundary)
    dict(
        name="F2_rel_zero_rate", family="F2_relatedness", seed=7201,
        k=22, n=1650, m=2500, l=1200,
        rho=0.05, rate=0.0, prior=0.24, minor=0.24, burst=0.34,
        pedigree="heavy", imbalance="moderate", het_spread="mild",
        n_ct=2, ct_strength=0.20,
        disc_cov=0.124, disc_depth_p=(0.40, 0.30, 0.18, 0.12),
        read_cov=0.104, read_depth_p=(0.38, 0.29, 0.20, 0.13),
    ),
    dict(
        name="F2_rel_sibs", family="F2_relatedness", seed=7202,
        k=26, n=2150, m=3000, l=1300,
        rho=0.08, rate=0.10, prior=0.27, minor=0.23, burst=0.40,
        pedigree="sibships", imbalance="moderate", het_spread="mild",
        n_ct=3, ct_strength=0.25,
        disc_cov=0.122, disc_depth_p=(0.40, 0.30, 0.18, 0.12),
        read_cov=0.102, read_depth_p=(0.35, 0.30, 0.21, 0.14),
    ),
    # Family 3: Heavy discovery doublets & strongly asymmetric readout minor share
    dict(
        name="F3_dub_asym_18", family="F3_doublets_asymmetric", seed=7301,
        k=18, n=1800, m=2600, l=1150,
        rho=0.07, rate=0.18, prior=0.32, minor=0.19, burst=0.40,
        pedigree="light", imbalance="moderate", het_spread="mild",
        n_ct=2, ct_strength=0.20,
        disc_cov=0.125, disc_depth_p=(0.38, 0.30, 0.19, 0.13),
        read_cov=0.110, read_depth_p=(0.34, 0.30, 0.21, 0.15),
    ),
    dict(
        name="F3_dub_asym_24", family="F3_doublets_asymmetric", seed=7302,
        k=24, n=2350, m=3200, l=1250,
        rho=0.08, rate=0.21, prior=0.33, minor=0.19, burst=0.42,
        pedigree="light", imbalance="moderate", het_spread="strong",
        n_ct=2, ct_strength=0.25,
        disc_cov=0.124, disc_depth_p=(0.38, 0.30, 0.19, 0.13),
        read_cov=0.112, read_depth_p=(0.33, 0.30, 0.22, 0.15),
    ),
    # Family 4: Cell-type modular expression & sparsity
    dict(
        name="F4_ct_sparse_16", family="F4_celltype_sparse", seed=7401,
        k=16, n=1450, m=2200, l=1100,
        rho=0.06, rate=0.10, prior=0.22, minor=0.25, burst=0.36,
        pedigree="none", imbalance="moderate", het_spread="mild",
        n_ct=5, ct_strength=0.75,
        disc_cov=0.120, disc_depth_p=(0.42, 0.29, 0.17, 0.12),
        read_cov=0.100, read_depth_p=(0.40, 0.29, 0.19, 0.12),
    ),
    dict(
        name="F4_ct_sparse_24", family="F4_celltype_sparse", seed=7402,
        k=24, n=2100, m=2800, l=1300,
        rho=0.07, rate=0.12, prior=0.24, minor=0.24, burst=0.38,
        pedigree="light", imbalance="severe", het_spread="mild",
        n_ct=6, ct_strength=0.78,
        disc_cov=0.120, disc_depth_p=(0.42, 0.29, 0.17, 0.12),
        read_cov=0.098, read_depth_p=(0.38, 0.29, 0.20, 0.13),
    ),
    # Family 5: High ambient RNA, strong allelic bias & heavy readout bursting
    dict(
        name="F5_amb_burst_18", family="F5_ambient_burst", seed=7501,
        k=18, n=1700, m=2400, l=1150,
        rho=0.13, rate=0.10, prior=0.25, minor=0.23, burst=0.60,
        pedigree="none", imbalance="moderate", het_spread="strong",
        n_ct=2, ct_strength=0.20,
        disc_cov=0.128, disc_depth_p=(0.36, 0.30, 0.20, 0.14),
        read_cov=0.110, read_depth_p=(0.22, 0.29, 0.27, 0.22),
    ),
    dict(
        name="F5_amb_burst_22", family="F5_ambient_burst", seed=7502,
        k=22, n=2100, m=2800, l=1250,
        rho=0.15, rate=0.12, prior=0.27, minor=0.22, burst=0.66,
        pedigree="light", imbalance="moderate", het_spread="strong",
        n_ct=3, ct_strength=0.30,
        disc_cov=0.128, disc_depth_p=(0.36, 0.30, 0.20, 0.14),
        read_cov=0.110, read_depth_p=(0.20, 0.28, 0.28, 0.24),
    ),
    # Family 6: Large-K compound stress combining all biomedical hazards
    dict(
        name="F6_large_30", family="F6_compound_large_k", seed=7601,
        k=30, n=2650, m=3500, l=1400,
        rho=0.10, rate=0.14, prior=0.27, minor=0.22, burst=0.48,
        pedigree="light", imbalance="severe", het_spread="strong",
        n_ct=4, ct_strength=0.55,
        disc_cov=0.126, disc_depth_p=(0.36, 0.30, 0.20, 0.14),
        read_cov=0.104, read_depth_p=(0.28, 0.29, 0.24, 0.19),
    ),
    dict(
        name="F6_large_32", family="F6_compound_large_k", seed=7602,
        k=32, n=2900, m=3800, l=1480,
        rho=0.11, rate=0.15, prior=0.28, minor=0.22, burst=0.52,
        pedigree="heavy", imbalance="severe", het_spread="strong",
        n_ct=4, ct_strength=0.55,
        disc_cov=0.126, disc_depth_p=(0.36, 0.30, 0.20, 0.14),
        read_cov=0.106, read_depth_p=(0.26, 0.29, 0.25, 0.20),
    ),
]


def _make_pedigree_genotypes(rng, k, l, freq, pedigree_type="none"):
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
    """Deterministically generate one complete two-capture experiment matching CONTRACT.md."""
    rng = np.random.default_rng(cfg["seed"])
    k, n, m, l = int(cfg["k"]), int(cfg["n"]), int(cfg["m"]), int(cfg["l"])

    freq = rng.uniform(0.12, 0.88, size=l).astype(np.float64)
    if cfg["het_spread"] == "mild":
        het = np.clip(rng.normal(0.5, 0.08, size=l), 0.26, 0.74).astype(np.float64)
    else:
        het = rng.uniform(0.18, 0.82, size=l).astype(np.float64)

    geno = _make_pedigree_genotypes(rng, k, l, freq, cfg["pedigree"])
    expr = np.where(geno == 0, 0.0, np.where(geno == 2, 1.0, het[None, :]))

    # Discovery singlet counts & doublet sampling
    n_dub = int(round(n * cfg["rate"]))
    n_sing = n - n_dub
    if cfg["imbalance"] == "severe":
        n_rare = max(4, int(round(0.32 * k)))
        rare_counts = rng.integers(26, 40, size=n_rare)
        rem = n_sing - int(rare_counts.sum())
        ab_w = rng.dirichlet(np.full(k - n_rare, 3.0))
        ab_counts = np.maximum(45, np.round(ab_w * rem).astype(int))
        diff = rem - int(ab_counts.sum())
        ab_counts[int(np.argmax(ab_counts))] += diff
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

    # Readout capture: uniform singlets and uniform unordered distinct pairs
    m_dub = max(1, int(round(m * cfg["prior"])))
    m_sing = m - m_dub
    read_is_dub = np.zeros(m, dtype=bool)
    read_d1 = np.zeros(m, dtype=np.int64)
    read_d2 = np.full(m, -1, dtype=np.int64)
    read_d1[:m_sing] = rng.integers(0, k, size=m_sing)
    pairs = [(a, b) for a in range(k) for b in range(a + 1, k)]
    p_idx = rng.integers(0, len(pairs), size=m_dub)
    for idx_i, pi in enumerate(p_idx):
        i = m_sing + idx_i
        read_is_dub[i] = True
        read_d1[i], read_d2[i] = pairs[int(pi)]

    perm_r = rng.permutation(m)
    read_is_dub = read_is_dub[perm_r]
    read_d1 = read_d1[perm_r]
    read_d2 = read_d2[perm_r]

    read_depths = _gen_coverage(
        rng, m, l, cfg["read_cov"], cfg["read_depth_p"],
        cfg["n_ct"], cfg["ct_strength"] * 0.5,
    )
    read_alt = np.zeros((m, l), dtype=np.uint8)
    read_ref = np.zeros((m, l), dtype=np.uint8)
    rho_r = rho + 0.04
    minor = float(cfg["minor"])
    burst = float(cfg["burst"])
    for i in range(m):
        cols = np.nonzero(read_depths[i])[0]
        if read_is_dub[i]:
            wa, wb = (minor, 1.0 - minor) if rng.random() < 0.5 else (1.0 - minor, minor)
            p_cell = wa * expr[read_d1[i], cols] + wb * expr[read_d2[i], cols]
        else:
            p_cell = expr[read_d1[i], cols]
        p_obs = _obs_alt_prob(p_cell, ambient[cols], rho_r)
        d_i = read_depths[i, cols]
        is_b = rng.random(len(cols)) < burst
        a_i = rng.binomial(d_i, p_obs).astype(np.uint8)
        if is_b.any():
            b_draw = (rng.random(int(is_b.sum())) < p_obs[is_b]).astype(np.uint8)
            a_i[is_b] = d_i[is_b] * b_draw
        read_alt[i, cols] = a_i
        read_ref[i, cols] = d_i - a_i

    return dict(
        cfg=cfg,
        k=k,
        freq=freq,
        het=het,
        ambient=ambient,
        rho=rho,
        rate=float(cfg["rate"]),
        burst=burst,
        minor=minor,
        prior=float(cfg["prior"]),
        true_dosage=(geno.astype(np.float64) / 2.0),
        disc_alt=disc_alt,
        disc_ref=disc_ref,
        disc_is_dub=disc_is_dub,
        disc_d1=disc_d1,
        disc_d2=disc_d2,
        read_alt=read_alt,
        read_ref=read_ref,
        read_is_dub=read_is_dub,
        read_d1=read_d1,
        read_d2=read_d2,
    )


def generate_small_contract_fixture(seed, rate=0.0):
    """Small valid fixture for standalone module isolation and determinism checks."""
    cfg = dict(
        name=f"standalone_rate_{rate}", family="integrity_and_isolation", seed=seed,
        k=6, n=180, m=120, l=160,
        rho=0.06, rate=rate, prior=0.25, minor=0.28, burst=0.30,
        pedigree="none", imbalance="balanced", het_spread="mild",
        n_ct=1, ct_strength=0.0, min_sing=15,
        disc_cov=0.18, disc_depth_p=(0.45, 0.30, 0.15, 0.10),
        read_cov=0.18, read_depth_p=(0.40, 0.30, 0.20, 0.10),
    )
    return generate_experiment(cfg)
