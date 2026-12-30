from pathlib import Path
a = Path(__file__).resolve().parent
p = a.parents[1]/'tasks'/a.name/'solution/adapter.py'
for f in [p, a/'a-controls/strong_competent_baseline.py']:
    s=f.read_text()
    assert 'def refine_faults' not in s
    i=s.index('@threadpool_limits.wrap')
    s=s[:i]+'''def refine_faults(p, order, a, design, tuning):
    # The initial impulse detector assumes smooth response tails. Motion
    # at segment boundaries can instead introduce abrupt signal changes.
    # Test in scanner coordinates after subtracting the fitted tissue model.
    b = a.linearize(design.forward(0, tuning), False)
    y = a.m.y - a.observe(b)
    q = a.m.q
    diag = np.maximum((q*q).sum(0), .01)
    guess = np.zeros_like(y)
    natural = np.argsort(order)
    for _ in range(16):
        z = guess + .55*(q.T @ a.prec(y-q @ guess))/diag[:,None]
        raw = (z/a.invstd)[:, natural].reshape(len(y), -1, 24)
        rms = np.sqrt(np.mean(raw*raw, axis=2))
        gain = np.maximum(0, 1-.12/(rms+1e-9))
        guess = z*np.repeat(gain, 24, axis=1)[:, order]
    mask = np.repeat(rms > .45, 24, axis=1)
    a.m = Missing(p, a.raw, order, q, mask)


'''+s[i:]
    s=s.replace('    w = fit(Localizer(p, order), runs, [22, 22, 26, 28, 28])','''    loc = Localizer(p, order)
    w = fit(loc, runs, [22, 22, 26, 28, 28])
    if len(order) >= 24:
        refine_faults(p, order, runs[0], loc, w)
        w = fit(loc, runs, [22, 22, 26, 28, 28])''')
    f.write_text(s)
