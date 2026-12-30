from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

# trace, first, length, cutoff, excursion, modes, terminal flexibility,
# occupancy tilt, restraint intensity, rare-state separation, budget
REGIMES = [
    ('5C2N_1',0,47, 7.5,.65, 6,.25,.30,.8, .0,28),
    ('1D4T',0,56, 8.0,.85, 5,.55,.45,1.,.6,28),
    ('1A2K',15,52, 8.5,.72, 7,.12,.70,1.4,.8,28),
    ('1JBU',0,54, 7.8,.92, 5,.72,.50,.9,1.5,28),
    ('3BCI_ds',0,25, 8.2,.53, 6,.18,.25,1.3,1.,21),
    ('1D4T',48,56, 9.0,1., 7,.36,.66,.8,.3,28),
    ('1A2K',65,58, 7.7,.88, 6,.62,.90,1.6,1.2,28),
    ('5C2N_1',0,47, 8.4,1., 5,.24,.55,1.8,1.6,28),
    ('1JBU',0,54, 8.6,.6, 7,.10,.42,1.2,.5,28),
    ('1D4T',23,60, 7.6,.75, 6,.76,.76,1.5,1.8,28),
    ('3BCI_ds',0,25, 7.6,.78, 5,.38,.52,1.,.7,21),
    ('1A2K',0,54, 9.0,.97, 7,.47,.64,1.5,.9,23),
]
REPEATS = 16

def sample(regime, draw, seed):
    rng = np.random.default_rng([seed, regime, draw])
    name,start,n,cutoff,amp,m,tail,tilt,strength,split,k = REGIMES[regime]
    ref = np.loadtxt(Path(__file__).with_name(name+'.xyz'))[start:start+n]
    ref -= ref.mean(axis=0)
    f = 180
    d = cdist(ref,ref)
    links = np.exp(-(d/7.)**2)
    modes = np.linalg.eigh(np.diag(links.sum(1))-links)[1][:,1:m+1]
    s = np.linspace(-1,1,n)
    flex = 1 + tail * (2*s**4 + np.exp(-((s-.23)/.16)**2))
    conf = 1/flex**2
    field = modes.T[:,:,None] * rng.normal(size=(m,1,3)) * flex[:,None]
    field /= np.sqrt(np.mean((field**2).sum(2),1))[:,None,None]
    z = rng.normal(size=(3,60,m))
    z[:,:,0] += split * np.array([-1.,.1,1.])[:,None]
    z[:,:,1] += np.sin(np.linspace(0,7,60))[None,:] * (.5+tail)
    z = z.reshape(f,m)
    x = ref + amp * (np.einsum('fm,mij->fij', z, field)/np.sqrt(m)
                     + .046*rng.normal(size=(f,n,3)))
    # Symmetric local bond projections, no constraints across ends.
    target = np.linalg.norm(np.diff(ref,axis=0),axis=1)
    for _ in range(12):
        delta = np.diff(x,axis=1)
        adj = .48*delta*(1-target/np.linalg.norm(delta,axis=2))[...,None]
        x[:,:-1] += adj
        x[:,1:] -= adj
    base = np.exp(tilt*np.clip(rng.normal(size=f)+.25*z[:,1],-2.,2.))
    base /= base.sum()
    a,b = np.where(np.triu((d > 6.) & (d < 15.),4))
    dist = np.linalg.norm(x[:,a]-x[:,b],axis=-1)
    ids = rng.choice(np.argsort(dist.std(0))[-min(50,len(a)):],(3,3),replace=False)
    stretch = (dist[:,ids]-d[a[ids],b[ids]]) * rng.choice([-1,1],size=(3,3))
    pen = np.maximum(0, stretch+.3)**2
    bias = np.vstack([np.ones(f),np.exp(-strength*np.minimum(pen.mean(2).T,4))])
    x = x @ Rotation.random(f,random_state=rng).as_matrix() + rng.normal(0,20,(f,1,3))
    return dict(reference=ref,confidence=conf,coordinates=x.reshape(3,60,n,3),
                cutoff=cutoff,base=base,bias=bias,k=k)
