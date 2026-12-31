from pathlib import Path
import sys
t=Path(sys.argv[1])
v=t/'tests/workloads.py'
s=v.read_text().replace('(idx // 5 + 2*(idx % 5)) % 9','(4*(idx // 5) + idx % 5 - 1) % 36').replace('== 0, 9,','== 0, 36,').replace('slip = np.zeros(10','slip = np.zeros(37').replace('scale = np.ones(10)','scale = np.ones(37)').replace('rng.random(9) <','rng.random(36) <')
# vectorize calibration grid
i=s.index('    lp = np.zeros')
j=s.index('    return lp',i)
s=s[:i]+'''    v,par = np.indices((138,5))
    mp = np.vstack((rng.uniform(*main_coarse,size=(12,5)),
                    rng.uniform(*main_fine,size=(126,5))))
    usual = np.where(rng.random(v.shape)<.4, (par+v)%5,par)
    alt = (usual+rng.integers(1,5,size=v.shape))%5
    delta = np.minimum(.05,.55*(1-mp)/4.)
    lp = np.repeat(((1-mp)/4.-delta/3.)[...,None],5,axis=-1)
    lp[v,par,usual] = mp
    lp[v,par,alt] += 4*delta/3.
    lp /= lp.sum(axis=2,keepdims=True)
'''+s[j:]
s=s.replace('        for v in range(4, 142):\n            nodes[v] = int(rng.choice(5, p=local_p[v - 4, nodes[PARENTS[v]]]))','''        for lo,hi in ((4,16),(16,52),(52,142)):
            prob = local_p[np.arange(lo-4,hi-4),nodes[PARENTS[lo:hi]]]
            nodes[lo:hi] = (rng.random((hi-lo,1))>prob.cumsum(1)).sum(1)''')
v.write_text(s)
v=t/'solution/encoder.inc'
s=v.read_text().replace('if len(rows) < 16:', 'if len(rows) < 6:').replace('(ix//5 + 2*(ix%5))%9','(4*(ix//5) + ix%5 - 1)%36').replace('group = np.eye(9)','group = np.eye(36)').replace('(9,7,3)','(36,7,3)').replace('np.arange(9),lag','np.arange(36),lag').replace('(9,21)','(36,21)').replace('(.72','(.72')
v.write_text(s)
