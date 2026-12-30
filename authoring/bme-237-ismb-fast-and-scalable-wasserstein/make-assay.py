from pathlib import Path
p=Path('tests/generator.py')
s=p.read_text().replace('Independent deterministic hidden','Round 2 synthetic acquisition')
s=s[:s.index('REGIMES =')]+'''SEED = 734593
REGIMES = ["Capture shift", "Optical jump", "Crowded wells", "Sparse reference"]
METRICS = ["Miss", "Mean", "Local", "Dose", "Flux", "Excess"]
CEILINGS = dict.fromkeys(REGIMES, [0.02]*6)
POOL_CEILINGS = [0.02]*6

'''+s[s.index('def norm_cdf'):]
s=s.replace('edge, mix):','edge, mix, weights):').replace('s_even = s_field[:, 0::2, :]','s_even = s_field[:, 0::2, :]').replace('.mean(axis=2)', '.__mul__(weights[:,None,:,None]).sum(axis=2)')
s=s[:s.index('    if regime == "Broad')]+'''    if regime == "Crowded wells":
        mix_blend = 0.33
        carry_base *= 1.95
    elif regime == "Sparse reference":
        sigma_lo, sigma_hi = 0.21, 0.26
    elif regime not in REGIMES:
        raise ValueError(regime)

'''+s[s.index('    sigma = rng.uniform'):]
s=s.replace('s_end[-1, g, -1]', '3.0')
s=s.replace('    packets = []','''    # A new fluidics state can displace both channels and change capture.
    # It persists between resets. Each lane has its own switching times.
    ranks = q.argsort(1).argsort(1)
    spatial = np.cos(np.pi*(ranks[...,None]+.5)/N*np.arange(1,4))
    scale = np.array([.085,.075,.34,.22,.13])
    if regime == 'Capture shift':
        scale[2:] *= 1.65
    if regime == 'Optical jump':
        scale[:2] *= 1.85
    state = rng.normal(size=(G,5))
    packets = []''')
s=s.replace('        H_t = compute_P_all(s_read[t], q, rx_b, rv, sigma, edge, mix)','''        reset = rng.random((G,1)) < (.82 if regime == 'Optical jump' else .46)
        rho = np.where(reset,0.,.92)
        state = rho*state + np.sqrt(1-rho**2)*rng.normal(size=state.shape)
        drift = state*scale
        log_weight = (spatial @ drift[:,2:,None])[...,0]
        weights = np.exp(log_weight)
        weights /= weights.sum(1,keepdims=True)
        displaced = edge - drift[:,:2,None]
        H_t = compute_P_all(s_read[t], q, rx_b, rv, sigma, displaced, mix, weights)
        # Blank aliquot measured in a dedicated, clean lane.
        cuts = (displaced[:,:,:,None]-np.stack([q,rx_b],1)[:,:,None,:])/sigma[:,:,None,None]
        cdf = (norm_cdf(cuts)*weights[:,None,None,:]).sum(-1)
        blank = np.diff(cdf,axis=-1,prepend=0.,append=1.).clip(0)
        blank /= blank.sum(-1,keepdims=True)
        depth = 135 if regime == "Sparse reference" else 460
        reference = np.array([[rng.multinomial(rng.integers(depth,2*depth), prob) for prob in row]
                              for row in blank])''')
s=s.replace('            counts=counts,','            counts=counts,\n            reference=reference,')
s=s[:s.index('    """Return deterministic')]+'''    rng = np.random.default_rng(SEED)
    entries = [(i,regime,int(rng.integers(2**52))) for i,regime in enumerate(REGIMES*5)]
    rng.shuffle(entries)
    return entries
'''
s=s.replace('norm_cdf(z0).__mul__(weights[:,None,:,None])','(norm_cdf(z0)*weights[:,None,:,None])').replace('norm_cdf(z1).__mul__(weights[:,None,:,None])','(norm_cdf(z1)*weights[:,None,:,None])')
p.write_text(s)
p=Path('tests/grader.py')
s=p.read_text().replace('Independent blind adversarial','Round 2 development').replace('    compute_P_all,','    SEED,').replace('2026123011, "Balanced"','SEED+1, REGIMES[0]').replace('2026123029, "High residue"','SEED+2, REGIMES[-1]').replace('24 plate','20 plate').replace('24-plate','20-plate').replace('3 plates x','5 plates x').replace('1680 gate','2800 gate').replace('(15, 112, 6)','(25, 112, 6)')
s=s.replace('        # Cell: RMS','        # Miss: one-sided RMS').replace('np.mean(e ** 2','np.mean(np.minimum(e, 0.) ** 2')
s=s[:s.index('        # Detector:')]+'''        errs[t, :, 5] = np.sqrt(np.mean(np.maximum(e, 0.) ** 2, axis=(1, 2)))
'''+s[s.index('        e_prev = e'):]
s=s.replace('            stderr=subprocess.PIPE,\n            cwd=str(stage_root)','            stderr=None,\n            cwd=str(stage_root)').replace('            stderr_txt = proc.stderr.read().decode(errors="replace")','            stderr_txt = ""')
p.write_text(s)
