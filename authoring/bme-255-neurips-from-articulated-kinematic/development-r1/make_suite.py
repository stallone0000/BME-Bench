from pathlib import Path
p=Path('tests/suite_gen.py')
s=p.read_text()
a=s.index('REGIME_NAMES')
b=s.index('def _smooth_signal')
s=s[:a]+'''REGIME_NAMES = [
    "R01_rapid_transport",
    "R02_fine_closure",
    "R03_scope_queue",
    "R04_cable_coupling",
    "R05_partial_tracking",
    "R06_combined_reindexing",
]
CLIPS_PER_REGIME = 72
CLIP_LEN = 76
MASTER_SEED = 31729061


'''+s[b:]
s=s.replace('12-regime','six-regime').replace('("R02_rapid_transport", "R12_combined_adversarial_stress")','(0,5)').replace('("R03_fine_jaw_closure", "R04_jaw_label_swaps", "R09_occluded_jaws_and_shaft")','(1,3,5)')
a=s.index('def generate_clip')
b=s.index('def generate_regime_clips')
s=s[:a]+'''def generate_clip(rng, regime, T=CLIP_LEN):
    k = REGIME_NAMES.index(regime)
    full = _generate_trajectory(rng, T, k)
    Q = full[6:6+T].copy()
    f = float(rng.uniform(530,625))
    baseline = float(rng.uniform(5.4,7.0))
    sigma = float(rng.uniform(.65,.95))
    rapid = k in (0,5)
    occluded = k in (4,5)
    stressed = k in (3,5)
    # Mis-paired captures before localization, with independent noise on
    # repeated exposures. Bursts can overlap partial or total occlusions.
    delay = np.zeros((T,2),dtype=int)
    for j in range(4 if k in (2,5) else 2):
        width = int(rng.integers(6,13))
        first = int(rng.integers(j*T//4, (j+1)*T//4-width+1))
        cam = rng.integers(2)
        delay[first:first+width,cam] = rng.integers(1,4)
    both = ref_ops.stereo(full,f,baseline)
    px = both[np.arange(T)[:,None]+6-delay,np.arange(2)]
    px += rng.normal(0,sigma,size=px.shape)
    missing = rng.random(px.shape[:-1]) < (.14 if occluded else .06)
    for i,j in _choose_intervals(rng,T,1,6,10,margin=4):
        missing[i:j] = True
    for i,j in _choose_intervals(rng,T,1,10,19):
        missing[i:j,:,3:5] = True
    if occluded:
        for i,j in _choose_intervals(rng,T,1,12,22):
            missing[i:j,rng.integers(2)] = True
    bad = rng.random(missing.shape) < (.05 if k in (2,5) else .025)
    px[bad] += rng.normal(0,19,(bad.sum(),2))
    for i,j in _choose_intervals(rng,T,2,8,18):
        px[i:j,rng.integers(2),rng.integers(9)] += rng.normal(0,9,size=2)
    px[missing] = np.nan
    for cam in range(2):
        for i,j in _choose_intervals(rng,T,2 if k in (1,5) else 1,14,38):
            px[i:j,cam,3:5] = px[i:j,cam,4:2:-1].copy()

    # Independent acquisition clocks and a compliant distal transmission.
    # The nine elements of the coupling matrix are latent per instrument.
    wrist, tool = rng.integers(-3,4,size=2)
    enc = full[3-wrist:9+T-wrist].copy()
    end = full[3-tool:9+T-tool,6:]
    mix = rng.normal(size=(3,3)) * (.095 if stressed else .06)
    mix = np.clip(mix,-.21,.21)
    enc[:,6:] = end + (end-end[0]) @ mix.T
    scale = np.array([1,1,1.25,.055,.055,.055,.065,.065,.065])
    drift = rng.normal(0,.017*scale,enc.shape).cumsum(axis=0)
    enc += drift + rng.normal(0,.004*scale,enc.shape)
    enc += rng.normal(0,[1.25]*3+[.032]*6)
    for i in rng.choice(np.arange(9,T-2),size=3 if k==5 else 2,replace=False):
        jump = rng.uniform(.38,1.35,9)*rng.choice([-1,1],9)*scale
        jump[rng.choice(9,size=2,replace=False)] = 0
        enc[i:] += jump
    assert ref_ops.check_state_array(Q,T)[0]
    return Q, px, enc, f, baseline, sigma, dict(wrist=wrist,tool=tool,mix=mix,delay=delay)


'''+s[b:]
s=s.replace('    rapid = k in (0,5)\n','')
s=s.replace('Q, px, enc, f, bl, sig, _ = generate_clip(rng, "R01_nominal_manipulation", T=10)','''Q = _generate_trajectory(rng,10,0)[6:16]
    f, bl, sig = 560., 6., .8
    px = ref_ops.stereo(Q,f,bl) + rng.normal(0,sig,(10,2,9,2))
    enc = np.pad(Q,((3,3),(0,0)),mode="edge")''')
s=s.replace('Q, px, enc, f, bl, sig, _ = generate_clip(rng, "R01_nominal_manipulation", T=26)','''full = _generate_trajectory(rng,26,1)
    Q, enc = full[6:32], full[3:35]
    px = ref_ops.stereo(Q,f,bl) + rng.normal(0,sig,(26,2,9,2))''')
p.write_text(s)
