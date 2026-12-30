"""One shape and interface check. No scoring."""
import numpy as np
from pipeline import evaluate

s = (12,14,10)
grid = np.indices(s)
brain = np.sum((grid - np.array([6,7,5])[:,None,None,None])**2,axis=0)<18
pre = np.stack([brain*.6,brain*.4]).astype('f')
labels = np.zeros(s,'u1')
labels[5:7,6:8,4:6] = 3
out = evaluate(pre,pre.copy(),np.full(3,4.),np.r_[np.eye(3).ravel(),np.zeros(3)],
               np.array([22.,26.,18.]),labels,labels.copy(),brain,(labels>0).astype('f'))
assert out['f'].shape == out['g'].shape == s+(3,)
assert out['plans'].shape == (2,)+s and out['coverage'].shape == (2,2)
assert out['mass'].shape == (2,)+s and out['volume_coverage'].shape == (2,2)
assert all(np.isfinite(x).all() for x in out.values())
print('Interface OK')
