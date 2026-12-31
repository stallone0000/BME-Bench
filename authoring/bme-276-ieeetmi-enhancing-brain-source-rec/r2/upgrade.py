from pathlib import Path
p=Path('tests/b_grader.py')
s=p.read_text().replace('MASTER_SEED = 2026041701','MASTER_SEED = 39164072')
s=s.replace('    t_split = int(cfg', '''    # A synchronous background patch persists within each stimulation train.
    # Its polarity and burst timing are hidden. Noise is referred to the
    # evoked response alone, as in a controlled signal injection study.
    trains = B // 32
    bg_center = rng.choice(N, trains, replace=False)
    bg_width = _stratified_uniform(rng, 12., 26., trains)
    bg_dir = rng.normal(size=(trains, 3))
    bg_dir /= np.linalg.norm(bg_dir, axis=1, keepdims=True)
    h = np.exp(-D2[bg_center] / (2 * bg_width[:, None]**2))
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    background = np.einsum("mic,ti,tc->tm", L, h, bg_dir)
    background /= background.std(1, keepdims=True)
    envelope = np.zeros((trains, 32))
    for row in envelope:
        on = rng.choice(32, 20, replace=False)
        row[on] = _stratified_uniform(rng, 1.1, 1.9, 20) * rng.choice([-1.,1.], 20)
    active = envelope.ravel() != 0
    V = V + (s * envelope.ravel())[:, None] * background.repeat(32, axis=0)

    t_split = int(cfg''')
s=s.replace('        "L": L,','        "active": active,\n        "L": L,').replace('                    "L": sess','                    "active": sess["active"],\n                    "L": sess')
s=s.replace('evaluate_session(X, Y, L, xyz)','evaluate_session(X, Y, L, xyz, active)').replace('truth["L"], truth["xyz"])','truth["L"], truth["xyz"], truth["active"])')
s=s[:s.index('    dot = np.sum')] + s[s.index('    peak = np.abs'):]
s=s.replace('"Direction"', '"Quiet"').replace('"Field"', '"Burst"').replace('float(dire.mean())','float(fld[~active].mean())').replace('float(fld.mean())','float(fld[active].mean())')
p.write_text(s)
