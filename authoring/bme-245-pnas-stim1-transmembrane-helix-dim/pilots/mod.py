from pathlib import Path
p=Path('tests/workload.py')
s=p.read_text()
s=s[:s.index('N_PAIRS =')]+'''N_PAIRS = 3200
REGIME_NAMES = (
    "regime_01_pull_split_enrichment",
    "regime_02_push_split_depletion",
    "regime_03_pull_split_depletion",
    "regime_04_push_split_enrichment",
    "regime_05_torsional_filter",
    "regime_06_approach_filter",
)
N_REGIMES = len(REGIME_NAMES)
WINDOWS_PER_REGIME = 144
TOTAL_WINDOWS = N_REGIMES * WINDOWS_PER_REGIME

'''+s[s.index('# 37'):]
s=s.replace('_MASTER_SEED = 2026123045','_MASTER_SEED = 176503981').replace('    regime_idx: int,','    assay: int,').replace('    n_pairs: int = N_PAIRS,','    n_pairs: int = N_PAIRS,\n    regime_idx: int = 0,')
s=s[:s.index('    k_true =')]+'''    # Only short runs see a residual signed bias from a distance/phase
    # restraint. A negative quadratic coefficient represents overcompensation.
    x = 2*r-1
    sign = (1, -1, 1, -1, 1, -1)[assay]
    az = rng.uniform(-np.pi, np.pi)
    linear = sign * rng.uniform(.65, 1.35)
    bend = rng.choice([-1,1]) * rng.uniform(.50, 1.10)
    coupling = rng.uniform(.65, 1.25)
    umbrella = x * (linear + bend*x + coupling*np.cos(phi-az))
    k_local = directed_rates(F + umbrella, Dr, Dp)

    # A subset of source/direction records has incomplete jump logging.
    # The loss pattern moves independently of free energy.
    offset = rng.uniform(-np.pi,np.pi)
    zone = (np.cos(phi-offset) if assay%2 else sign*x)
    loss = rng.random(k_local.shape) < (.095 + .07*zone[...,None])
    capture = np.where(loss, rng.uniform(.04, .32, size=k_local.shape), 1.)
    counts = rng.poisson(exp_t[...,None] * k_local * capture).astype(np.int64)

'''+s[s.index('    r_int ='):]
s=s.replace('    p_flat = p_true.ravel()\n    nB = rng.binomial(2, p_flat[chosen - m])','''    # Retained launch pairs are sampled conditional on site. Split and
    # nonsplit paths have different, unknown archive inclusion probabilities.
    sgn = (1,-1,-1,1,1,-1)[assay]
    alpha = rng.uniform(-np.pi,np.pi)
    slope = rng.choice([-1,1])*rng.uniform(.35,.85)
    skew = rng.uniform(.35,.85)
    if assay == 4:
        skew += .65
    if assay == 5:
        slope *= 2
    log_enrich = sgn*rng.uniform(.7,1.45) + slope*x + skew*np.cos(phi-alpha)
    q = p_true.ravel()[chosen-m]
    enrich = np.exp(log_enrich.ravel()[chosen])
    w0, w1, w2 = (1-q)**2, 2*q*(1-q)*enrich, q*q
    draw = rng.random(n_pairs)*(w0+w1+w2)
    nB = (draw >= w0).astype(int) + (draw >= w0+w1)''')
s=s.replace('12 regimes x 32 windows = 384 windows','balanced assay regimes').replace('generate_window(g, w_rng)','generate_window(g, w_rng, regime_idx=int(raw_idx % 12))').replace('generate_window(8, np.random.default_rng(s1),','generate_window(4, np.random.default_rng(s1), regime_idx=8,').replace('generate_window(11, np.random.default_rng(s2),','generate_window(5, np.random.default_rng(s2), regime_idx=11,')
p.write_text(s)
p=Path('tests/grade.py')
s=p.read_text().replace('384_windows','864_windows')
s=s.replace('            "memory_budget_3gib",','            "restart_budget",\n            "memory_budget_3gib",',1)
s=s.replace('        if not hard_ok or preds is None:', '''        # Reserve a small bank of independent starting snapshots everywhere.
        # Previously shot sites have extra copies. A probability cap bounds
        # the expected number of assignments per available configuration.
        excess = float('inf')
        if hard_ok:
            visits = np.stack([np.bincount(row-M_EVAL, minlength=(N_EVAL-2)*M_EVAL)
                               for row in ds["ids"]])
            stock = visits + 4
            cap = 2.5*stock/stock.sum(axis=1,keepdims=True)
            excess = float(np.max(preds[:,2].reshape(cap.shape)-cap))
        add_case("integrity_and_anti_bypass", "restart_budget", excess <= 1e-10,
                 f"max per-site probability excess={excess:.6g}")

        if not hard_ok or preds is None:''')
p.write_text(s)
