"""Exercise both stages when both states contain the maximum number of cells."""
import resource,sys
sys.path.insert(0, '/workspace')
import numpy as np
import bridge
rng = np.random.default_rng(335)
m, d = 2560,104
n = np.full(2*d,32)
g = rng.integers(0,3,(m,6,d),dtype=np.int8)
y = rng.standard_normal((m,n.sum()), dtype=np.float32)
q = rng.normal(size=n.sum())
b = bridge.evaluate(y,g,n,q,private=True)
print(y.shape, b.shape)
for who in [resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN]:
    peak = resource.getrusage(who).ru_maxrss/1024
    print('parent' if who==0 else 'worker',peak)
    assert peak <= 384
