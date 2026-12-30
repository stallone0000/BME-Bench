from pathlib import Path
a=Path(__file__).resolve().parent
root=a.parents[1]
t=root/'tasks'/a.name
src=root/'easy-pool'/(a.name+'__round-1')
s=(src/'tests/grade.py').read_text()
s=s.replace('Independent hidden verifier','Instrument verifier').replace('FULL_TIMEOUT_SEC = 420.0','FULL_TIMEOUT_SEC = 720.0')
s=s.replace('PAIRS_PER_REGIME = 12','BASE_SEED = 28017071\nPAIRS_PER_REGIME = 24')
s=s.replace('seed = 1940000','seed = BASE_SEED').replace('== 4\n        ][0]', '== 3\n        ][0]')
s=s.replace('6 x 12 = 72','4 x 24 = 96').replace('72 samples, 420s','96 samples, 720s').replace('all 72','all 96').replace('ALL 72','ALL 96').replace('all_72','all_96').replace('}/72','}/96').replace('Evaluate 6 local','Evaluate 4 local')
p=s.index('    # 0: Balanced')
q=s.index('    # 1: Heavy')
s=s[:p]+s[q:]
p=s.index('    # 4: Abrupt')
q=s.index('    # 5: Severe')
s=s[:p]+s[q:]
s=s.replace('readout_defects_low_snr','monitor_dropout_and_readout_defects').replace('w_spike_rate=0.015, w_block_count=2','w_spike_rate=0.023, w_block_count=3').replace('g_steps=2, g_step_amp=0.08','g_steps=3, g_step_amp=0.12')
s=s.replace('def forward_simulate(A, E, G, basis, white, dark, times, d, psf, back_psf, retention, turn):','def forward_simulate(A, E, G, basis, white, dark, times, d, psf, back_psf, retention, turn, cal, stretch, drift):')
p=s.index('    t0 = times[0]')
q=s.index('    F0 = np.zeros',p)
s=s[:p]+'''    sweeps = []
    y = np.arange(H)[:,None]
    x = np.arange(W)[None,:]
    for n in range(2):
        dose = times[n] ** cal["power"]
        oxygen = A[...,2] * (E[...,2]/A[...,2])**dose
        tissue = A.copy()
        tissue[...,2] = oxygen
        tissue[...,3] += A[...,2] - oxygen
        image = np.exp(-tissue @ basis.T)
        aligned = np.empty_like(image)
        for arm, bands in enumerate((slice(0,46), slice(46,100))):
            row = y + arm * cal["offset"][n]
            coord = np.clip(row + n*(d + stretch*(2*row/(H-1)-1)),0,H-1)
            lo = np.floor(coord).astype(int)
            hi = np.minimum(lo+1,H-1)
            f = (coord-lo)[...,None]
            aligned[...,bands] = (1-f)*image[lo,x,bands] + f*image[hi,x,bands]
        sweeps.append(aligned)
    U0,U1 = sweeps
''' +s[q:]
p=s.index('    F1 *= white')
q=s.index('    return ideal',p)
s=s[:p]+'''    F1 *= white[H:] * G[None,:,:] * np.exp(drift[:,None]*cal["filter"])
    ideal = np.empty_like(white)
    C = np.zeros((H,K))
    Z = np.zeros((H,1))
    rho = cal["lag"]
    for n,flux in enumerate((F0,F1)):
        if n:
            C *= turn
            Z *= cal["survival"]
        rows = slice(n*H,(n+1)*H)
        for x in (range(W) if not n else reversed(range(W))):
            F = flux[:,x,:]
            C = retention*C + (1-retention)*(F + Z*cal["glow"])
            m = F[:,:46].mean(axis=1,keepdims=True)
            Z = rho*Z + (1-rho)*m/(1+m/400.)
            ideal[rows,x,:] = dark[rows,0,:] + C
''' +s[q:]
p=s.index('    ideal = forward_simulate')
q=s.index('    sd = cfg',p)
s=s[:p]+'''    # Split optics, compliant mounting, return filter, delayed cross-band light.
    stretch = make_piecewise_series(rng,W,1.6 if regime_idx==1 else 1.12,.045,1,.65)
    stretch = np.clip(stretch+rng.uniform(-.65,.65),-2.6,2.6)
    drift = make_piecewise_series(rng,W,.052,.007,2,.043)
    drift = np.clip(drift+rng.uniform(-.03,.03),-.13,.13)
    offset = np.array([make_piecewise_series(rng,W,.32,.008,0,0)
                       +rng.choice([-1,1])*rng.uniform(.48,1.06) for _ in range(2)])
    filt = basis[:,2]-basis[:,3]+.24*np.sin(9*u+rng.uniform(0,6))
    filt /= np.max(abs(filt))
    glow = (.32 if regime_idx==0 else .21)*(.1+np.exp(-((u-rng.uniform(.56,.68))/.17)**2))
    cal = dict(power=np.array(rng.uniform(.72,1.54)),offset=offset,
               filter=filt,pilot=drift+rng.normal(0,.018,W),pilot_sd=np.array(.018),
               strain=stretch+rng.normal(0,.38,W),strain_sd=np.array(.38),
               glow=glow,lag=np.array(rng.uniform(.70,.92)),survival=np.array(rng.uniform(.5,.95)))
    ideal = forward_simulate(A, E, G, basis, white.astype(np.float64), dark_3d, times,
                             d, psf, back_psf, retention, turn, cal, stretch, drift)

''' +s[q:]
s=s.replace('"optics": {\n','"optics": {\n            **cal,\n')
s=s.replace('        # 5. Load', '''        for name, starter, cls, meth in (
            ("DataPath.py", STARTER_DATAPATH_SRC, "DataPath", "estimate_gain"),
            ("run_parameter_images.py", STARTER_RUN_PARAM_SRC, "ParameterImages", "recover"),
        ):
            ok, msg = check_ast_contract(WORKSPACE / name, starter, cls, meth)
            record("integrity", "post_ast_"+cls, ok, msg)

        # 5. Load''')
# Avoid blocking on chatty solvers
s=s.replace('    proc = subprocess.Popen(','''    out, err = tempfile.TemporaryFile(), tempfile.TemporaryFile()
    proc = subprocess.Popen(''').replace('stdout=subprocess.PIPE','stdout=out').replace('stderr=subprocess.PIPE','stderr=err')
p=s.index('        if proc.stdout:')
q=s.index('    elapsed =',p)
s=s[:p]+'''        def tail(f):
            with f:
                f.seek(max(0, f.tell()-2000))
                return f.read().decode("utf-8",errors="replace")
        stdout_txt, stderr_txt = tail(out), tail(err)
        proc.returncode = exit_code

'''+s[q:]
dest=t/'tests/grade.py'
dest.unlink()
dest.write_text(s)
