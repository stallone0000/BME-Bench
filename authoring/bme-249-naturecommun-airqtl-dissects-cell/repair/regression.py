"""Numerical regression, including partial gene blocks and one surviving cell."""
import sys
sys.path.insert(0, '/workspace')
import numpy as np
import original, kinship
rng = np.random.default_rng(90125)
for m in [36,255,256,257,513,2560,4096]:
    n = rng.integers(2,33,32)
    n[:2] = 2
    q = rng.normal(size=n.sum())
    y = rng.normal(size=(m,n.sum())).astype('f4')
    y[:,0] = 30
    y[:,2:4] = 40
    before = original._summarize(y,n,q)
    after = kinship._summarize(y,n,q)
    assert after[1][0] == .8
    print(m, 'max differences', *(abs(x-z).max() for x,z in zip(before,after)))
    for x,z in zip(before,after):
        np.testing.assert_allclose(x,z,atol=1e-12,rtol=1e-12)
