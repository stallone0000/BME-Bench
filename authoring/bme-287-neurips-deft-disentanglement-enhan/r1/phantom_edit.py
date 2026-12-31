from pathlib import Path
p=Path('tests/phantom_b.py')
s=p.read_text()
s='"""Motor EEG with contact telemetry, changing bridges and reference noise."""\n'+s[s.index("from __future__"):]
s=s.replace('CAL_TRIALS = 48','CAL_TRIALS = 80').replace('QUERY_TRIALS = 288','QUERY_TRIALS = 320')
s=s[:s.index('COHORT_SPECS:')]+'''    pairs: int
    reference: float
    motion: float


def suite(seed=391853):
    # Three independently instrumented sessions per stress stratum.
    settings = {
        "wet": (.55,.61,0.,-.07,.35,.53,1.,.58,False,.27,.17,12.,12.,.20,1.8,.065,.12,6,5.,.26),
        "motion": (.54,.60,0.,-.06,.36,.50,.98,.60,False,.36,.26,12.,13.,.19,1.75,.092,.25,4,7.,.56),
        "overlap": (.60,.67,0.,-.06,.35,.52,1.,.55,False,.25,.16,20.,19.,.29,1.65,.055,.08,4,9.,.30),
        "rapid": (.56,.63,.20,-.16,.37,.60,1.1,.74,True,.30,.21,15.,14.,.23,2.,.075,.15,4,6.,.35),
    }
    return [CohortSpec(3*i+j, f"{name}_{j}", name, seed+3*i+j, *args)
            for i,(name,args) in enumerate(settings.items()) for j in range(3)]


COHORT_SPECS = suite()
# RMS-orthonormal signed quadratures of four test carriers
H = np.array([[1.]])
for _ in range(3):
    H = np.block([[H,H],[H,-H]])
ROW, COL = np.divmod(np.arange(16),4)
PILOT = 2.25 * H[(ROW+2*COL)%5] @ _make_band_basis(np.array([31,37,43,49])) / np.sqrt(8.)
EDGES = np.argwhere(np.triu(abs(ROW[:,None]-ROW)+abs(COL[:,None]-COL)==1))


def contacts(rng, spec, n):
    # Random partial matchings. Conductive gel migration changes the layout.
    matrices = np.broadcast_to(np.eye(16),(n,2,16,16)).copy()
    for trial in matrices:
        for block in trial:
            left = spec.pairs
            for i,j in rng.permutation(EDGES):
                if block[i,i] == block[j,j] == 1:
                    h = rng.uniform(.13,.36)
                    block[i,i] = block[j,j] = 1-h
                    block[i,j] = block[j,i] = h
                    left -= 1
                    if not left:
                        break
    switch = rng.integers(4,13,(n,1,1,1))
    active = np.arange(16)[None,:,None,None] >= switch
    return np.where(active, matrices[:,1:2], matrices[:,:1]), active[...,0]


'''+s[s.index('def _generate_maps'):]
s=s.replace('authoritative individual','pre-contact individual')
s=s.replace('    y_clean = elec_low @ BASIS_LOW + elec_high @ BASIS_HIGH','''    # Unknown session filter program shared with the calibration subjects.
    hardware = np.random.default_rng(spec.seed * 10)
    profile = hardware.uniform(-.19,.19,(4,2))
    cuts = [0,hardware.integers(3,6),hardware.integers(7,10),hardware.integers(11,14),16]
    f = np.exp(np.repeat(profile,np.diff(cuts),axis=0)).T[:,:,None,None]
    bridge, switched = contacts(rng,spec,n_trials)
    y_clean = bridge @ ((elec_low*f[0]) @ BASIS_LOW + (elec_high*f[1]) @ BASIS_HIGH + PILOT)''')
s=s.replace('    log_g = log_g - np.mean(log_g, axis=2, keepdims=True)','''    log_g += rng.normal(0,.14,(n_trials,1,1))
    log_g += switched*rng.normal(0,.22,u0.shape)
    log_g += rng.normal(0,.055,log_g.shape)
    log_g += (np.arange(16)[None,:,None]>=rng.integers(3,14,(n_trials,1,1))) * rng.normal(0,.18,(n_trials,1,1))
    log_g = np.clip(log_g,-1.,1.)''')
s=s.replace('    eeg += rng.normal(0.0, spec.noise_sigma, size=eeg.shape)','''    # Post-gain reference pickup and isolated electrode motion escape
    # broadband quality flags. Neither is present on the test carriers.
    for basis in [BASIS_LOW,BASIS_HIGH]:
        eeg += spec.reference * _sample_unit_band_coeffs(rng,(n_trials,16,1)) @ basis
    ii,ww = np.where(rng.random((n_trials,16)) < spec.motion)
    ee = rng.integers(16,size=len(ii))
    for basis in [BASIS_LOW,BASIS_HIGH]:
        bursts = _sample_unit_band_coeffs(rng,(len(ii),)) * rng.uniform(4,22,(len(ii),1))
        eeg[ii,ww,ee] += bursts @ basis
    eeg += rng.normal(0.0, spec.noise_sigma, size=eeg.shape)''')
p.write_text(s)
