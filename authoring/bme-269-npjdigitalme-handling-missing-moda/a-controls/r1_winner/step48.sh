python3 - <<'PY'
p='survival.py'
s=open(p).read()
s=s.replace('    seeds = np.column_stack((main[:, :4], axes[:, :5], features[:, :3]))','''    seeds = np.column_stack((main[:, :4], axes[:, :5], features[:, :3]))
    starts = [seed > np.median(seed) for seed in seeds.T]
    for seed in (main[:, 0], axes[:, 0], (features**2).sum(axis=1)):
        lower, upper = np.quantile(seed, [0.2, 0.8])
        starts.extend((seed < lower, seed > upper))''')
s=s.replace('    for seed in seeds.T:\n        membership = (seed > np.median(seed)).astype(float)','    for start in starts:\n        membership = start.astype(float)') 
s=s.replace('    loading = eigenvector[:, -rank:] * np.sqrt(np.maximum(eigenvalue[-rank:] - floor, 0)) if rank else eigenvector[:, :0]','''    split = len(eigenvalue) - rank
    loading = eigenvector[:, split:] * np.sqrt(np.maximum(eigenvalue[split:] - floor, 0))''')
s=s.replace('    candidates = _panel_starts(design, identity, panel)\n    _, fitted = max((_fit_panel(design, identity, panel, *candidate) for candidate in candidates), key=lambda result: result[0])','''    candidates = _panel_starts(design, identity, panel)
    solutions = (_fit_panel(design, identity, panel, *candidate) for candidate in candidates)
    _, fitted = max(solutions, key=lambda result: result[0])''')
open(p,'w').write(s)
PY
