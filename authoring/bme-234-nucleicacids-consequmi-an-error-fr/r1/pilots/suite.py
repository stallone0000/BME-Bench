from pathlib import Path
p=Path('hidden_suite.py')
s=p.read_text()
s=s[:s.index('# Ten')] + '''# Directional enrichment, crop width, depth checkpoints and resample multiplicity.
NANOPORE_REGIMES = [
    ("early_forward", 1, 155, [1,2,3,5,9,15], 12),
    ("early_reverse", -1, 180, [1,2,4,6,10,15], 12),
    ("late_forward", 1, 195, [1,3,6,9,12,15], 12),
    ("late_reverse", -1, 170, [1,4,7,10,13,15], 12),
]
COUNT = 100


''' + s[s.index('def _make_readonly'):]
s=s[:s.index('def _strict_depths')] + s[s.index('def build_strand'):]
s=s[:s.index('def build_nanopore_panel')] + '''def balanced_paths(rng, r, d):
    rows = []
    base = np.arange(r)
    for _ in range(d):
        tail = rng.permutation(r)
        while np.any(tail == base):
            tail = rng.permutation(r)
        for i,j in enumerate(tail):
            mid = rng.permutation(base[(base != i) & (base != j)])
            rows.append([i,*mid,j])
    return rng.permutation(rows)


def build_nanopore_panel(tiles, seed=20261231):
    rng = np.random.default_rng(seed)
    suite = []
    for q,(name,sign,width,ds,d) in enumerate(NANOPORE_REGIMES):
        r = ds[-1]+1
        for w in range(COUNT):
            tile = [0,1,2,3,5,6,7,13,14,15][w%10]
            x,p = tiles[f"x{tile}"],tiles[f"p{tile}"]
            start = rng.integers(800-width+1)
            cols = (p[:,0]>=start) & (p[:,0]<start+width)
            pos = p[cols].copy()
            pos[:,0] -= start
            # Sample spanning reads without replacement under strand enrichment.
            forward = ((x[:,0]>=4)&(x[:,0]<=7)) | (x[:,0]==9)
            weights = np.exp(sign*1.6*forward)
            use = rng.choice(len(x),r,replace=False,p=weights/weights.sum())
            args = _make_readonly(x[use][:,cols],pos,balanced_paths(rng,r,d),ds)
            suite.append(dict(regime_idx=q,regime_name=name,window_idx=w,k=3*r,
                              **dict(zip(("obs","pos","paths","depths"),args))))
    return suite
'''
p.write_text(s)
