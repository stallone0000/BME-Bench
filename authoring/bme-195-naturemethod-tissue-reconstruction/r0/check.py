import sys
sys.path[:0]=['/workspace','/tests']
import numpy as np
import torch
from grade import metrics
from models.engine import Section
from phantoms import REGIMES,phantom
from scipy.spatial.distance import pdist
seen = 0
for i,name in enumerate(REGIMES):
    d,c,z=phantom(826143,name,0)
    assert len(d['anchor'])+len(z)==len(d['x'])
    assert (abs(z)<1).all()
    for b in c:
        assert np.array_equal(b['count'],b['count'].T) and not b['count'].diagonal().any()
    assert metrics([z]*8,z,z)==[0.]*5
    # Translation leaves geometry, contact and length unchanged.
    delta=np.array([.03,.04])
    assert np.allclose(metrics([z+delta]*8,z+delta,z),[.05,0.,.05,0.,0.])
    times = []
    def step(t,pos):
        times.append(t)
        return z
    model=Section(d,step)
    trace,end=model.run()
    assert times==list(range(8,0,-1))
    origin=d['anchor'].mean(0)
    a=model.noise_model._alphas_bar.numpy().ravel()
    noise=torch.randn(1,len(z),2,dtype=torch.float64,generator=torch.Generator().manual_seed(int(d['seed']))).numpy()[0]
    state=noise-noise.mean(0)
    for t in times:
        s=t-1
        ratio=a[t]/a[s]
        w=(1-a[s]**2)/(1-a[t]**2)
        state=ratio*w*state + a[s]*(1-ratio**2*w)*(z-origin)
    assert np.max(abs(state+origin-end))<2e-7
    seen+=len(z)
print('Reference transition, interface timing, capture symmetry, identity and translated metric checks passed for', seen, 'query cells across',len(REGIMES),'regimes.')
# All-distance tie: lower indices first after exclusion of self.
z=np.zeros((10,2))
assert metrics([z]*8,z,z)==[0.]*5
labels=np.arange(10,dtype=float)
x=np.column_stack((labels,np.zeros_like(labels)))
a=metrics([z]*8,x,z)
assert abs(a[3]-.0625)<1e-10
print('Equal-distance tie check passed.')
