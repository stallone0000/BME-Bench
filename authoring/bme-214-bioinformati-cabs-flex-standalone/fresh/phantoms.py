from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

SEED = 496783492
REPEATS = 64
# trace, start, residues, cutoff, amplitude, modes, flex, tilt, strength, split, panel
TRACES = [
    (4,0,47, 7.5,.65,6,.25,.30,1.8,.0,24),
    (1,0,56, 8.0,.85,5,.55,.45,2.2,.6,23),
    (0,15,52,8.5,.72,7,.12,.70,2.4,.8,27),
    (2,0,54, 7.8,.92,5,.72,.50,1.7,1.5,24),
    (3,0,25, 8.2,.53,6,.18,.25,2.5,1.,20),
    (1,48,56,9.0,1.,7,.36,.66,1.9,.3,26),
    (0,65,58,7.7,.88,6,.62,.90,2.6,1.2,25),
    (4,0,47, 8.4,1.,5,.24,.55,2.8,1.6,23),
]

# Modes of sample preparation across the same backbone bank
# amplitude, mode count delta, flexibility, population tilt, affinity, separation
REGIMES = [
    (1., 0, 1., 1., 1., 1.),
    (1.03, 0, .60, 1., 1., 1.),
    (.95, 1, 1., 1., .95, 1.),
    (1., 0, 1., 1.5, 1.08, 1.),
    (1., 0, .85, 1., 1.05, .35),
    (.96, 0, 1.25, .75, 1., 1.),
    (.97, 0, 1., .9, 1.1, 1.15),
    (1.05, 0, 1., .85, .95, .85),
]


def sample(regime, draw, seed):
    rng = np.random.default_rng([seed, regime, draw])
    name,start,n,cutoff,amp,m,tail,tilt,strength,split,k = TRACES[draw % len(TRACES)]
    da,dm,dt,dw,db,ds = REGIMES[regime]
    amp,m,tail,tilt,strength,split = amp*da,m+dm,tail*dt,tilt*dw,strength*db,split*ds
    ref = np.loadtxt(Path(__file__).with_name(f'trace{name}.xyz'))[start:start+n]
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
    ids = rng.choice(np.argsort(dist.std(0))[-min(50,len(a)):],(4,3),replace=False)
    stretch = (dist[:,ids]-d[a[ids],b[ids]]) * rng.choice([-1,1],size=(4,3))
    pen = np.maximum(0, stretch+.45)**2
    bias = np.vstack([np.ones(f),np.exp(-strength*np.minimum(pen.mean(2).T,3))])
    bias = bias[rng.permutation(len(bias))]
    x = x @ Rotation.random(f,random_state=rng).as_matrix() + rng.normal(0,20,(f,1,3))
    return dict(reference=ref,confidence=conf,coordinates=x.reshape(3,60,n,3),
                cutoff=cutoff,base=base,bias=bias,k=k)
