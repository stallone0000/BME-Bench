import sys
sys.path[:0]=['/workspace','/tests']
import numpy as np
from phantom import make,scan
from volume import Volume
import torch
from inverse import system
from windows import WindowBlock
from standalone import solve
from classical import recover

torch.set_num_threads(1)
class Capture(Volume):
    def forward_decoder(self,y,p):
        self.obs=y.numpy()
        return self.patchify(y[:2,None].contiguous())
gate=WindowBlock.survival
for i in range(3):
    args=(12396,4+i,i)
    p,gt,l,mask,raw=make(*args)
    v=Capture(p['shape'])
    result=v(p).numpy()
    assert np.array_equal(result,v.obs[:2],equal_nan=True)
    assert np.array_equal(mask,np.isnan(v.obs).all(axis=0))
    assert np.allclose(solve(p),recover(v.obs,p))
    # Independent forward synthesis from random coefficients versus packed rows.
    X,Y,counts,col=system(v.obs,p)
    k=len(p['maps'])
    t=int(p['shape'][-1])
    rng=np.random.default_rng(i)
    vec=rng.normal(size=t*k+3*len(p['coil'])*len(p['drift']))
    b=vec[:t*k].reshape(t,k)
    fields=np.stack([np.einsum('kdhw,tk->dhwt',p['maps'][s],b[:,s]) for s in (slice(0,8),slice(8,None))])
    drift=np.einsum('eij,idhw,jt->edhwt',vec[t*k:].reshape(3,3,4),p['coil'],p['drift'])
    represented=(X@vec[col][:,:,None])[:,:,0]
    measured=(scan(fields,p)+drift)/p['sd'][:,None,None,None,None]
    err=0
    for x,c,g in zip(represented,counts,range(3*t)):
        e,r=divmod(g,t)
        exp=measured[e,...,r][np.isfinite(v.obs[e,...,r])]
        assert len(exp)==c
        err=max(err,np.max(np.abs(x[:c]-exp),initial=0))
    assert err<1.e-10
    WindowBlock.survival=lambda self,h:torch.ones(h.shape[:2])
    ungated=make(*args)[0]
    WindowBlock.survival=gate
    print(i,'forward max error',err,'kept with/without gate',*[np.isfinite(obj['tokens']).sum()//8 for obj in (p,ungated)])
