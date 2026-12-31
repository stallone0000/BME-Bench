import numpy as np

# transport, axial motion, roll, jaw frequency, pixel noise, dropout,
# outliers, blackout length, encoder walk, slip count, swaps, baseline
PROFILES = [
 (1.4,.8,.7,.9,.60,.19,.05,5,1.,1,0,6),
 (.7,1.6,1.,.8,.62,.12,.06,6,1.,2,0,5),
 (.7,.7,1.6,1.1,.64,.16,.06,5,1.,2,1,6),
 (.5,.6,.8,1.6,.60,.19,.07,6,1.,2,2,7),
 (1.,1.,1.,1.,.95,.18,.06,4,1.,2,1,6),
 (1.,.8,.8,1.3,.65,.34,.06,7,1.,1,1,6),
 (1.,1.,.8,1.,.66,.16,.17,5,1.,2,1,6),
 (.9,1.,1.,1.,.62,.20,.06,12,1.,1,1,6),
 (1.,.9,1.,1.,.62,.18,.05,5,1.65,2,1,6),
 (1.,1.,.9,1.,.65,.16,.05,5,1.,5,1,6),
 (.6,.7,1.4,1.4,.68,.22,.07,6,1.,2,3,6),
 (1.1,1.2,1.,1.2,.75,.22,.08,7,1.2,2,1,4),
]


def scene(core, rng, profile, T=76):
    speed, axial, roll, grip, sigma, drop, dirt, gap, drift, slips, swaps, b = profile
    n = T + 12
    t = np.arange(n)[:,None]
    # A mix of continuous transport, small corrections, and transient closure.
    def wave(freq):
        return np.sin(t*rng.uniform(.65,1.25,9)*freq+rng.uniform(-np.pi,np.pi,9))
    s = np.array([8*speed,6*speed,6*axial,.36*roll,.29,.40,.36,.15,.15])
    base = rng.uniform(-1,1,9)*[4,3,6,.27,.16,.65,.15,.05,.05]
    base += [0,0,87,0,0,0,0,.31,.31]
    w = np.array([1.]*7+[grip,grip])
    x = wave(.082*w) + .25*wave(.183*w) + .044*wave(.37*w)
    x[:,8] = .8*x[:,7] + .35*x[:,8]
    for _ in range(3):
        center = rng.uniform(10,n-10)
        burst = np.exp(-.5*((t-center)/rng.uniform(2.3,5.5))**2)
        gain = rng.uniform(-.30,.30,9)
        gain[7:] = rng.uniform(-.9,.2)
        x += burst * gain
    q = x*s + base
    q[:,7:] = .33 + .31*np.tanh((q[:,7:]-.33)/.27)
    truth = q[6:-6].copy()
    f = float(rng.integers(510,611))
    pix = core.stereo(truth,f,b)
    valid = ((pix>=0)&(pix<[640,480])).all(-1)
    pix += rng.normal(size=pix.shape)*sigma
    pix += (rng.random(valid.shape)<dirt)[...,None]*rng.normal(size=pix.shape)*14
    pix[~valid | (rng.random(valid.shape)<drop)] = np.nan
    for _ in range(swaps):
        k = rng.integers(0,T-12)
        block = pix[k:k+rng.integers(5,13)]
        block[:,:,3:5] = block[:,:,4:2:-1].copy()
    k = rng.integers(8,T-gap-6)
    pix[k:k+gap] = np.nan
    k = rng.integers(0,T-18)
    pix[k:k+18,1] = np.nan
    k = rng.integers(0,T-12)
    pix[k:k+12,:,3:5] = np.nan
    lag = rng.integers(-3,4)
    enc = q[3-lag:3-lag+T+6].copy()
    scale = np.array([1.,1.,1.6,.05,.05,.05,.05,.05,.05])
    bias = rng.normal(size=9)*scale*.75
    walk = rng.normal(size=enc.shape)*scale*.028*drift
    for j in rng.choice(np.arange(6,T),slips,replace=False):
        walk[j] += rng.normal(size=9)*scale*.31
    enc += bias + walk.cumsum(axis=0) + rng.normal(size=enc.shape)*scale*.008
    return (pix,enc,f,float(b),sigma), truth, lag
import action_utils as core
for i,p in enumerate(PROFILES):
    errs=[]
    for k in range(16):
        inputs,q,L = scene(core,np.random.default_rng([125084,i,k]),p)
        pix,e,f,b,s=inputs
        sync=core.synchronize(pix,e,f,b)
        lag=np.where(e[:,0]==sync[0,0])[0][0]-3
        x=core.reconstruct(*inputs)
        errs.append([lag-L,np.mean(abs(x[:,2]-q[:,2])),np.mean(abs(x[:,6:]-q[:,6:])),np.std(x[:,0]-q[:,0]),np.std(np.diff(x[:,2]-q[:,2]))])
    a=np.array(errs)
    print(i,a[:,0].astype(int), 'mean',a.mean(0).round(4),'max',a.max(0).round(4))
