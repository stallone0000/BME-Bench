import sys
sys.path.insert(0, '/tests')
import grade
from local.features import front_end
from local.clustering import Session
import numpy as np
r = np.random.default_rng(44)
def dp(p,t):
    a = list(range(len(t)+1))
    for i,x in enumerate(p):
        b = [i+1]
        for j,y in enumerate(t):
            b.append(min(b[-1]+1, a[j+1]+1, a[j]+int(x!=y)))
        a = b
    return a[-1]
for i in range(100):
    p,t = (r.integers(2,size=n,dtype=np.uint8) for n in ([400,400] if i<5 else r.integers(1,80,2)))
    assert dp(p,t)==grade.distance(p,t)
raw = r.normal(size=(4000,16))
u = front_end().extract_features(raw)
e = front_end()
v = np.concatenate([e.extract_features(batch) for batch in np.split(raw,400)])
print('100 exact DP comparisons passed. Max per-frame vs whole-trial error', np.abs(u-v).max())
assert np.allclose(u,v,atol=1e-12,rtol=0)
m = Session()
m._fit_from_original = lambda v:v
ctx = m.fit(u)
assert np.array_equal(ctx[:,16:],u) and np.array_equal(ctx[5:,:16],u[:-5]) and not ctx[:5,:16].any()
print('stack, padding and frame clock passed')
