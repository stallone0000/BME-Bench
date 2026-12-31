"""Call only the in-tree audit entry points."""
import sys
import numpy as np

sys.path.insert(0, "/workspace")
import fairness_posthoc as engine

def load(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)

pilot,target = map(load,sys.argv[1:3])
p = engine.link(pilot,target)
out = engine.run_single(target,p)
assert isinstance(out,dict)
assert set(out)=={'outcome','exposure','routing','language'}
for value in [p,*out.values()]:
    assert isinstance(value,np.ndarray) and value.dtype == np.float64
np.savez(sys.argv[3],weights=p,**out)
