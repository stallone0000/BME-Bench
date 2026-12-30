from pathlib import Path
p=Path('hidden_suite.py')
s=p.read_text()
s=s[:s.index('# Directional')] + '''# Strand enrichment at acquisition and in the interior arrival order.
NANOPORE_REGIMES = [
    ("forward_persistent",  1,  1, 170),
    ("forward_reversal",    1, -1, 170),
    ("reverse_persistent", -1, -1, 170),
    ("reverse_reversal",   -1,  1, 170),
]
SCHEDULES = [(1,2,4,6,10,17),(1,3,5,8,13,17),(1,2,3,6,11,17),(1,3,6,10,14,17)]
''' +s[s.index('COUNT ='):]
s=s.replace('def balanced_paths(rng, r, d):','def balanced_paths(rng, r, d, speed=None):').replace('    for _ in range(d):','''    used = np.eye(r,dtype=bool)
    for _ in range(d):''').replace('        while np.any(tail == base):\n            tail = rng.permutation(r)','''        if speed is None:
            while np.any(tail == base):
                tail = rng.permutation(r)
        else:
            from scipy.optimize import linear_sum_assignment
            _,tail = linear_sum_assignment(rng.random((r,r)) + 100*used)
            assert not used[base,tail].any()
            used[base,tail] = True''').replace('            rows.append','''            if speed is not None:
                mid = mid[np.argsort(rng.exponential(size=r-2)/speed[mid])]
            rows.append''').replace('name,sign,width,ds,d','name,sign,drift,width').replace('r = ds[-1]+1','r,d = 18,8').replace('            args = _make_readonly(x[use][:,cols],pos,balanced_paths(rng,r,d),ds)','''            ds = SCHEDULES[(w//10+w%10)%4]
            speed = np.exp(drift*.85*forward[use])
            args = _make_readonly(x[use][:,cols],pos,balanced_paths(rng,r,d,speed),ds)''').replace('sign*1.6','sign*1.')
p.write_text(s)
