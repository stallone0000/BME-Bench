import numpy as np
from decode import FusionGenerator, FusionDataset, decode, load

t = np.arange(320)
s = np.sin(2*np.pi*t/48)
record = {}
for tag, u in [('e', np.diff(s, prepend=s[0])), ('r', s[::2])]:
    basis = np.column_stack((np.tile([1.,2.,1.],4), np.ones(12), np.repeat([-1.,1.],6)))
    if tag=='e':
        basis[:,0] *= np.tile([1.,-1.],6)
    record[tag+'_basis'] = basis
    record[tag+'_value'] = u[:,None]*basis[:,0]
    record[tag+'_sd'] = np.full((u.size,12),.1)
    record[tag+'_valid'] = np.ones((u.size,12),bool)
e, r, d = FusionGenerator.condition(FusionDataset.demix(record))
e, r, d = (np.asarray(a,dtype=float) for a in (e,r,d))
assert e.shape==r.shape==(320,) and d.shape==(5,)
assert np.isfinite(d).all() and np.isfinite(decode(load(),e,r)).all()
print('Interface OK')
