from pathlib import Path
r0=Path(__file__).resolve().parents[1]/'r0-history'
s=(r0/'regimes.py').read_text()
s=s.replace('def build_regime_instance(ref_patch_embed, spec, batch_size: int = 3):','def build_epoch(ref_patch_embed, spec, template, drift, batch_size=1):')
s=s.replace('f64.reshape(B, C, N_SAMPLES).astype(np.float32)','f64.reshape(B, C, N_SAMPLES)')
s=s.replace('    F_arr = smooth_second_stream(X)','''    u = smooth_second_stream(X).reshape(19,4,200)
    pad = np.pad(u, ((0,0),(0,0),(1,1)), mode="edge")
    velocity = (pad[:,:,2:] - pad[:,:,:-2]) / 2
    curvature = pad[:,:,2:] + pad[:,:,:-2] - 2*u
    skew, load = drift[...,None]
    analog = u + skew*velocity + load*(curvature - 0.45*u)
    F_arr = np.ascontiguousarray((analog.reshape(X.shape) - template).astype(np.float32))''')
s=s[:s.index('        "R":')] + '''    }


# Four streams, each cycling three cap workloads under a distinct drive profile.
PROFILES = [
    ((0, 1, 10), (36, 40, 32), .135, .120),
    ((2, 3, 6), (40, 40, 44), .200, .085),
    ((4, 5, 7), (32, 36, 40), .090, .175),
    ((8, 9, 11), (40, 32, 36), .165, .145),
]
EPOCHS = 12
SEED = 176912


def stream(inst, profile, seed=SEED):
    types, widths, skew, load = PROFILES[profile]
    rng = np.random.default_rng([seed,profile])
    template = np.zeros((1,19,800))
    drift = None
    for e in range(EPOCHS):
        rid, family, desc, _, noise, p, style, _ = REGIME_SPECS[types[e%3]]
        epoch_seed = int(rng.integers(2**32))
        spec = (rid, family, desc, widths, noise, p, style, epoch_seed)
        # Re-seat the cap intermittently, with independent contact changes within runs.
        fresh = rng.uniform([-skew,0],[skew,load],size=(19,4,2)).transpose(2,0,1)
        if e%4 == 0:
            drift = fresh
        else:
            drift = np.where(rng.random((19,1)) < .18, fresh, .7*drift + .3*fresh)
        epoch = build_epoch(inst.patch_embed, spec, template, drift)
        x = epoch['X'].astype(np.float64)
        avg = x.mean(axis=1,keepdims=True)
        m = np.fft.rfft(x-avg,axis=-1)
        m[...,:16] = 0
        m[...,65:] = 0
        template = .62*template + .19*np.fft.irfft(m,n=800,axis=-1)
        yield epoch
'''
Path('tests/regimes.py').write_text(s)
