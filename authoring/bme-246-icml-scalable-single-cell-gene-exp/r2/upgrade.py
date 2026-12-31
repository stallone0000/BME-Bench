from pathlib import Path
import sys
t=Path(sys.argv[1])
s=(Path('easy-pool')/(t.name+'__round-1')/'tests/verify.py').read_text()
def swap(a,b,body):
    global s
    i=s.index(a)
    s=s[:i]+body+s[s.index(b,i):]
swap('REGIMES =','MAX_RSS_MIB =','''REGIMES = ("Sparse index", "Clock bursts", "Spectral shift", "Fragmented tissue")
CEILINGS = {r: (.1,.1,.1,.16,180.,240.) for r in (*REGIMES, "Pooled")}
FIELDS_PER_REGIME = 144
''')
s=s.replace('71924600','43127193').replace('3072.0','2048.0').replace('"split"', '"discordant"')
s=s.replace('    tag_lambda=1.8,','    tag_lambda=1.8,\n    contrast=0.65,\n    flush=0.22,')
s=s.replace('size=(C, L), p=depth_probs)','size=(C, L//2), p=depth_probs).repeat(2, axis=1)')
swap('    comp =','    if n_unmeasured == 1:', '''    # Two consecutive paired cycles share depth, buffer and readout packet.
    H = L // 2
    cells = pairs.reshape(C, H, 4)
    bath = rng.integers(2, size=(C, H))
    for h in range(1,H):
        bath[:,h] = bath[:,h-1] ^ (rng.random(C) < flush)
    signature = rng.normal(0., contrast, G)
    signature -= signature.mean()
    signed = np.empty(N)
    signed[cells] = (1-2*bath)[...,None]
    comp = (1.0 - f_true[:, None]) * P[k_true] + f_true[:, None] * ambient
    mu = depth[:, None] * e * m[cell_lot] * np.exp(signed[:,None]*signature) * comp
    X = rng.poisson(rng.gamma(theta, mu/theta))
    polarity = rng.integers(2, size=(C,1))
    reverse = bath ^ polarity
    for attempt in range(128):
        # Bits in tag order (lane, clock) x band.
        bits = rng.integers(2, size=(C,H,2,2))
        burst = np.zeros((C,2,2), dtype=bool)
        for h in range(1,H):
            burst ^= rng.random(burst.shape) < flip_burst_prob
            bits[:,h] = bits[:,h-1] ^ (rng.random(burst.shape) <
                                        np.where(burst,flip_burst_rate,flip_base))
        s = bits[:,:,0] + 2*bits[:,:,1]
        discord = (reverse == 1) & (s[:,:,0] != s[:,:,1])
        if not require_populations or discord.any():
            break
    if require_populations and not discord.any():
        raise RuntimeError("empty discordant population")
    counts = np.empty_like(X)
    b0_cols, b1_cols = (np.flatnonzero(band == b) for b in range(2))
    for b, cols in enumerate((b0_cols,b1_cols)):
        source = np.take_along_axis(cells, np.arange(4) ^ s[:,:,b,None], axis=2)
        counts[cells.ravel()[:,None],cols] = X[source.ravel()[:,None],cols]
        assert np.array_equal(counts[cells][:,:,:,cols].sum(2), X[cells][:,:,:,cols].sum(2))

''')
swap('    tags = np.empty','    assay = {','''    indicated = (bits ^ reverse[:,:,None,None]).reshape(C,L,2,2)
    tags = rng.poisson(tag_lambda * np.where(indicated[...,None] == np.arange(2), .84, .16))

''')
s=s.replace('"s": s,','"s": s,\n        "reverse": reverse,')
swap('    shapes =','    return make_synthetic_field(panel_mod','''    C, L = [(12,32),(15,28),(12,36),(12,40)][field_idx % 4]
    kwargs = dict(
        lin_stay=rng.uniform(.88,.93), resp_stay=rng.uniform(.86,.92),
        amb_mean_logit=rng.uniform(-1.2,-.7), amb_std_logit=.95,
        amb_like_active=rng.uniform(.55,.85), amb_rho=.93, amb_jump=.055,
        depth_levels=(53.,93.,157.), exposure=rng.uniform(9.,28.),
        sigma_m=rng.uniform(.42,.62), contrast=rng.uniform(.53,.79),
        n_unmeasured=int(rng.integers(20,33)), flush=rng.uniform(.14,.34),
        tag_lambda=rng.uniform(1.2,2.3), flip_base=.085, flip_burst_prob=.09,
        flip_burst_rate=.36,
    )
    if regime_name == "Sparse index":
        kwargs.update(tag_lambda=rng.uniform(.34,.72), flip_base=.055, flip_burst_rate=.22)
    elif regime_name == "Clock bursts":
        kwargs.update(flip_base=.22, flip_burst_rate=.48, flip_burst_prob=.20,
                      tag_lambda=rng.uniform(.9,1.6), n_unmeasured=int(rng.integers(30,39)))
    elif regime_name == "Spectral shift":
        kwargs.update(sigma_m=rng.uniform(.72,.95), contrast=rng.uniform(.85,1.08),
                      depth_probs=(.51,.32,.17), flush=rng.uniform(.24,.44))
    elif regime_name == "Fragmented tissue":
        kwargs.update(short_isl=.035,lin_stay=.85,resp_stay=.84,resp_pi=np.array([.60,.20,.20]),
                      depth_levels=(72.,125.,192.), tag_lambda=rng.uniform(1.6,2.7))
    else:
        raise ValueError(regime_name)
''')
swap('    split_mask =','    bnd_mask =','''    discord = (truth["reverse"] == 1) & (s[:,:,0] != s[:,:,1])
    discordant = float(J[pairs.reshape(-1,4)[discord.ravel()]].mean())

''')
s=s.replace('ambient, split, boundary','ambient, discordant, boundary').replace('72/72','{FIELDS_PER_REGIME}/{FIELDS_PER_REGIME}').replace('"all_72_fields_valid"','"all_fields_valid"').replace('5-10: Six private scored regimes (72 fields each)','5-8: Four private scored regimes').replace('Family 11:', 'Family 9:')
(t/'tests/verify.py').write_text(s)
