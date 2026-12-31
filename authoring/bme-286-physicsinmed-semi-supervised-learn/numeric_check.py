"""Independent dose arithmetic, scoring and batch checks, run inside the image."""
import sys
sys.path.insert(0,'/tests')
import numpy as np
from scipy.integrate import quad
from phantom import case,kinetics,Q,L,U,V,SITES
from grade import measure

# Replay the draw order for one subject but integrate concentrations numerically.
seed = 48129
rng = np.random.default_rng(seed)
c,y = kinetics(np.random.default_rng(seed),1,0.,0.)
b = rng.normal(0,.24)
k = rng.normal(0,.34)
blood=.72*np.exp(.38*k)
av = np.exp(b+rng.normal(0,[.26,.32,.30,.34,.35,.44])+k*np.array([-.2,.7,-.1,-.2,-.2,.9]))
transfer=np.array([5,11,7,3.8,12,18])*av
elim=np.array([.025,.039,.031,.05,.038,.14])*np.exp(.40*k)*av**(-.26)
rng.normal(0,.025)
noise = np.exp(rng.normal(0,.035,6))
for j in range(6):
    def tissue(t,a,d,half):
        return transfer[j]*2**(-t/half)*quad(lambda s: np.exp(-s*a-(t-s)*d),0,t)[0]
    signal=tissue(2,blood,elim[j],1.13)
    assert np.isclose(signal,c[0,j],rtol=1e-9)
    integral=quad(lambda t:tissue(t,.93*blood,elim[j]*[.9,1.07,.93,1.1,.92,.84][j],159.5),0,480)[0]
    assert np.isclose(y[0,j],integral*74e6*3600*0.133*1.60218e-13*noise[j],rtol=1e-9)
batch,inv,labs,y = case(seed,0)
assert len(inv)==400 and len(inv[::17])==24
ct=batch['ct'][inv]
assert all((ct[L:L+U]==ct[L+j*U:L+(j+1)*U]).all() for j in range(1,V+1))
assert (ct[-2*Q:-Q]==ct[-Q:]).all()
for b in np.split(batch['mask'],4): assert len(np.unique(b,axis=0))==100
p=np.stack([y*.9,y*1.2])
assert np.allclose(measure(p,y),[15,15,20/3,30,0])
assert np.allclose(measure(np.stack([y,y]),y),0)
print("Independent integration, matching, probe dimensions and score identities passed")
