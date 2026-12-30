from pathlib import Path
p=Path('tests/phantoms.py')
s=p.read_text()
s='''"""Hidden paired push-broom acquisition and oxygen-exchange phantoms."""
'''+s[s.index('from pathlib'):s.index('REGIMES =')]+'''def regime(name, **overrides):
    cfg = dict(ref=.014, w_out=.055, step_amp=.19, jitter=.014,
               psf="nominal", sd_scale=1.7, imp=.009, blocks=3,
               vessels=5, patches=2, persistence=.33, track=.32)
    return name, {**cfg, **overrides}


REGIMES = [
    regime("R01_turnaround", persistence=.47, step_amp=.32),
    regime("R02_tracking_slip", track=.53, slip=True, imp=.014),
    regime("R03_monitor_dropout", strip_fault=True, ref=.018, w_out=.115, jitter=.022),
    regime("R04_dispersion", psf="strong_chromatic", steep=True, vessels=7),
    regime("R05_diffusion", hetero=True, patches=4, blocks=5, target_bands=True),
    regime("R06_combined", psf="coupled", strip_fault=True, ref=.016,
           w_out=.08, step_amp=.3, imp=.022, slip=True, persistence=.39,
           track=.41, edge_mask=True, target_bands=True, blocks=4),
]


'''+s[s.index('def _make_basis'):]
s=s.replace('int(rng.integers(44, 63))','int(rng.integers(32, 37))',1).replace('int(rng.integers(44, 63))','int(rng.integers(36, 41))')
s=s.replace('return f / (np.std(f) + 1e-8)','return (f - f.mean()) / (np.std(f) + 1e-8)')
s=s.replace('if rng.random() < 0.5:', 'if rng.random() < 0.5:')
i=s.index('    if cfg.get("pale")')
s=s[:i]+s[s.index('    log_G =',i):]
i=s.index('    base_p0 =')
s=s[:i]+'''    base_p0, base_p1, base_ht, base_s, base_p4 = .28, .34, .36, .75, .42
'''+s[s.index('    p0 =',i):]
s=s.replace('lo_c = 0.015 if cfg.get("pale") else 0.03','lo_c = .03').replace('lo_ht = 0.115 if cfg.get("pale") else 0.13','lo_ht = .16')
i=s.index('    psf = _make_psf')
s=s[:i]+'''    # Deoxygenation at constant total haemoglobin, with spatially
    # heterogeneous oxygen consumption and focal high-extraction regions.
    consumption = .135 + .046 * _smooth_field(rng, H, W, 4.)
    consumption += .58 * _add_patches(rng, H, W, 3) + .19*v
    transfer = np.minimum(P[..., 2] * .90,
                          (P[..., 2]+P[..., 3]) * consumption.clip(.01, .44))
    exchange = transfer[..., None] * np.array([0., 0., -1., 1., 0.])
    endpoints = np.concatenate([P, P+exchange])
    times = np.array([.03 + .35*t, .97 - .35*t])
    # The physical displacement is continuous in pixels. The tracker
    # is independent of the spectrometer and can lose contact briefly.
    shift = 1.25*np.sin(2*np.pi*t+rng.uniform(0, 2*np.pi))
    shift += .45*np.sin(5*np.pi*t+rng.uniform(0, 2*np.pi))
    shift += rng.normal(0., .055, W)
    if cfg.get("slip"):
        shift[W//2:] += rng.choice([-1., 1.]) * .95
    track = shift + rng.normal(0., cfg["track"], W)
    drop = int(rng.integers(5, W-6))
    track[drop:drop+4] += rng.choice([-1., 1.])*1.2

    psf = _make_psf(rng, W, cfg["psf"])
    back_psf = _make_psf(rng, W, "asymmetric_field")[:, ::-1, ::-1].copy()
    planes = []
    for n, kernel in enumerate((psf, back_psf)):
        tissue = P + times[n, :, None]*exchange
        image = np.exp(-tissue @ basis.T)
        if n:
            u = np.clip(yy + shift, 0., H-1.)
            i = np.floor(u).astype(int)
            image += (u-i)[..., None]*(image[np.minimum(i+1,H-1), xx]-image[i, xx]) + (image[i, xx]-image)
        planes.append(_apply_psf_forward(kernel, image))
    R_blur = np.concatenate(planes)
    R_true = np.exp(-endpoints @ basis.T)

'''+s[s.index('    dark_2d =',i):]
s=s.replace('    w_level = 680.0 if cfg.get("dark_t") else (860.0 if cfg.get("pale") else 780.0)','    w_level = 830.')
s=s.replace('    if cfg.get("hetero"):', '''    white = np.concatenate([white, white*(.97+.12*Z)]).astype(np.float32)
    dark_2d = np.tile(dark_2d, (2, 1))
    if cfg.get("hetero"):''')
i=s.index('    ideal =')
s=s[:i]+'''    retention = cfg["persistence"] * (.82 + .32 * Z)
    turn = float(rng.uniform(.08, .24))
    drive = white*G_true*R_blur
    integrated = np.empty_like(drive)
    state = np.zeros((H, 100))
    for n in range(2):
        if n:
            state *= turn
        for x in (range(W) if not n else reversed(range(W))):
            rows = slice(n*H, n*H+H)
            state = retention*state + (1-retention)*drive[rows, x]
            integrated[rows, x] = state
    ideal = dark_2d[:, None, :] + integrated
'''+s[s.index('    noisy =',i):]
i=s.index('        if cfg.get("big_blocks")')
s=s[:i]+'''        bh, bw, bk = rng.integers([5, 5, 10], [10, 10, 20])
'''+s[s.index('        y_lo =',i):]
s=s.replace('        noisy[y0', '        y0 += H*(b_i%2)\n        noisy[y0')
s=s.replace('            psf=psf,','''            psf=psf, back_psf=back_psf, times=times,
            retention=retention, turn=np.array(turn),
            track=track, track_sd=np.array(cfg["track"]),''').replace('        P_true=P,','        P_true=endpoints,')
s=s.replace('            image += (u-i)[..., None]*(image[np.minimum(i+1,H-1), xx]-image[i, xx]) + (image[i, xx]-image)','            image = image[i, xx] + (u-i)[..., None]*(image[np.minimum(i+1,H-1), xx]-image[i, xx])')
p.write_text(s)
