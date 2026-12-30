"""Independent small-support checks against explicit joint enumeration."""
import numpy as np
from model.norm_ms_quantizer import NormMSVectorQuantizer, advance
from smoke import sample
rng = np.random.default_rng(958)

def prob(shape):
    x = rng.uniform(.1,1,shape)
    return x/x.sum(-1,keepdims=True)

f = sample()
f.update(global_p=prob((5,5)),zone_p=prob((3,5,5,5)),local_p=prob((138,5,5)),
         switch=prob((3,3)),book=rng.normal(size=(5,6)),kernels=rng.normal(size=(5,6,6)))
init = rng.uniform(size=(3,5,5,5,5))
init /= init.sum()
o = np.indices(init.shape).reshape(5,-1)
def check_joint(f,previous):
    transition = f['switch'][o[0,:,None],o[0]]*f['global_p'][o[1,:,None],o[1]]
    for k in range(3):
        transition *= f['zone_p'][k,o[1],o[2+k,:,None],o[2+k]]
    return previous.ravel() @ transition
assert np.allclose(np.exp(advance(init,f)).ravel(),check_joint(f,init),atol=1e-13,rtol=0)
# Pick a single observed path down the left side. Marginalize all its codes
# and pickup explicitly. All unobserved descendant distributions sum to one.
f.update(names=['AF9'],field=rng.normal(size=(3,1,6)),sigma=np.ones((1,6)),
         eeg=rng.normal(size=(1,200)))
m=NormMSVectorQuantizer()
p,a=m(f)
h,*path=np.indices((3,5,5,5,5,5)).reshape(6,-1)
nodes=[0,1,4,16,52]
w = f['switch'][0,h]*f['global_p'][0,path[0]]*f['zone_p'][0,path[0],0,path[1]]
x = 0
for s,(z,n) in enumerate(zip(path,nodes)):
    b=f['book'][z]
    x = x + (b+ b @ f['kernels'][s].T)/2
    if n>=4:
        w *= f['local_p'][n-4,path[s-1],z]
y = (x+f['field'][h,0]) @ f['bank']
w *= np.exp(-((y-f['eeg'])**2).sum(1)/200)
w /= w.sum()
for n,z in zip(nodes,path):
    np.testing.assert_allclose(np.bincount(z,w),p[n],atol=1e-12,rtol=0)
np.testing.assert_allclose(w@np.linalg.norm(x.reshape(-1,3,2),axis=-1),a[0],atol=1e-12,rtol=0)
print('exact joint transition and single-sensor enumeration agree')
