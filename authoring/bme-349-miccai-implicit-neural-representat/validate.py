import numpy as np
from phantom import generate, PROFILES
from field import Motion, D, MODES
import torch
torch.manual_seed(0)
torch.set_num_threads(1)
rng = np.random.default_rng(6473)
net = Motion()
max_diff = 0
max_deriv = 0
max_extent = 0
for i in range(12):
    case, (tracks,probes,E) = generate([75912,i],i)
    assert np.allclose(tracks[0],case['points'])
    assert np.isfinite(case['images']).all()
    assert np.all(np.isfinite(case['anchors'][:,:,0]).sum(1)==48)
    assert np.min(np.linalg.eigvalsh(2*E+np.eye(2)))>0
    max_extent = max(max_extent,np.max(abs(tracks)))
    z = rng.normal(size=(6,D))*.04
    x = probes
    def evaluate(x):
        th = np.arctan2(x[:,1],x[:,0])
        q = (2*np.linalg.norm(x,axis=1)-sum(case['radii']))/np.ptp(case['radii'])
        a,b,c = np.array(MODES).T
        return (z.reshape(6,2,-1) @ np.sin(th*a[:,None] + q*b[:,None] + c[:,None])).transpose(0,2,1)
    d,e,f = net.render(x,z,case['radii'],case['times'])
    max_diff = max(max_diff,abs(d-evaluate(x)).max())
    numeric = np.eye(2)+np.stack([(evaluate(x+w)-evaluate(x-w))/2.e-4 for w in 1.e-4*np.eye(2)],-1)
    max_deriv = max(max_deriv,abs(f-numeric).max())
assert max_diff<1.e-12 and max_deriv<1.e-8 and max_extent<47.5
print('max displacement discrepancy, max F discrepancy, max coordinate',max_diff,max_deriv,max_extent)
