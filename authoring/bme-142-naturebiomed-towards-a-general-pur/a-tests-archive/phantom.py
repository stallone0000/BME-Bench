"""Deterministic calibration, acquisition and masked volume phantoms."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
import torch
from windows import WindowBlock
from volume import Volume

# TR, excursion, echo retention, dropout frequency, gap, physiological frequency, TE set, noise
profiles = [
    (.72,.31,.21,.20,2,.20,0,.17),
    (.80,.88,.21,.23,1,.27,1,.16),
    (.85,.42,.18,.26,2,.34,2,.15),
    (1.0,.64,.23,.29,2,.24,0,.16),
    (.76,.72,.19,.18,3,.32,1,.16),
    (.90,.45,.22,.23,3,.39,2,.15),
    (.78,.92,.24,.28,2,.28,0,.18),
    (.82,.38,.17,.21,1,.31,1,.17),
    (.95,.62,.25,.31,2,.21,2,.15),
    (.75,.80,.19,.25,2,.43,0,.19),
    (.88,.58,.23,.22,3,.33,1,.18),
    (.80,.98,.24,.29,2,.24,2,.16),
]


def spatial(rng, shape, m, n):
    xyz = np.indices(shape).reshape(3,-1).T
    seeds = xyz[rng.choice(len(xyz), 10, replace=False)]
    labels = ((xyz[:,None]-seeds)**2).sum(-1).argmin(1).reshape(shape)+1
    def field(k, blur):
        x = gaussian_filter(rng.normal(size=(k,*shape)), (0,blur,blur,.75*blur))
        x += rng.normal(size=(k,11))[:,labels]*.09
        return x/np.sqrt(np.mean(x*x,axis=(1,2,3),keepdims=True))
    bold = field(m,1.15)
    s0 = field(n,1.55) + .65*bold[:n]
    return np.concatenate([bold*.74/np.sqrt(m),s0*.82/np.sqrt(n)]), labels


def latent(rng, t, tr, resp, m, n, delta):
    dt = np.arange(t)*tr
    onsets = np.arange(-8,dt[-1],4.3) + rng.uniform(-1,1)
    drive = rng.normal(size=(len(onsets),4))
    phase = 2*np.pi*resp*dt + .48*np.sin(dt*.45)
    belt = np.array([np.sin(phase),np.cos(phase),np.sin(2*phase),np.cos(2*phase)]).T
    design = []
    for j in range(m+n):
        if j < m:
            u = np.maximum(dt[:,None]-onsets,0)/(rng.uniform(.72,1.25))
            h = (u/5)**5*np.exp(5-u)-.18*(u/13)**13*np.exp(13-u)
            f = h@drive
        else:
            f = np.column_stack((belt[:,:2],delta[:,j%3],belt[:,j%2+2]))
        f = f - f.mean(0)
        design.append(.36*f/np.maximum(f.std(0),.05))
    tau = np.r_[rng.uniform(1.35,2.55,m),rng.uniform(.5,1.2,n)]
    amp = np.r_[rng.uniform(.50,.82,m),rng.uniform(.42,.75,n)]
    diff = dt[:,None]-dt
    cov = np.exp(-.5*(diff/tau[:,None,None])**2) + 1.e-4*np.eye(t)
    x = (np.linalg.cholesky(cov)@rng.normal(size=(m+n,t,1)))[:,:,0]*amp[:,None]
    x += np.einsum('mtq,mq->mt',design,rng.normal(size=(m+n,4)))
    return x, dict(tau=tau,amp=amp,design=np.array(design))


def scan(fields, packet):
    d,h,w,t = packet['shape']
    xyz = np.indices((d,h,w),dtype=float)
    out = np.empty((2,d,h,w,t))
    f = packet['timing']
    for i,shift in enumerate(packet['delta']):
        for j,vol in enumerate(fields):
            # Timing belongs to the scanner slice, including through-plane pulls.
            coord = xyz + shift[:,None,None,None]
            left = map_coordinates(vol[...,i],coord,order=1,mode='nearest')
            right = map_coordinates(vol[...,min(i+1,t-1)],coord,order=1,mode='nearest')
            out[j,...,i] = left*(1-f)+right*f
    return out[1]+packet['te'][:,None,None,None,None]/30*out[0]


def make(seed, regime, trial):
    rng = np.random.default_rng([seed,regime,trial])
    tr,motion,keep,fail,gap,resp,echo,noise = profiles[regime]
    d,h,w,t = 8+2*(trial%2),8,6,40+trial%3
    m,n = 8,5
    size = d,h,w
    maps,labels = spatial(rng,size,m,n)
    delta = gaussian_filter(rng.normal(size=(t,3)),(.95,0))
    delta[t//2:] += rng.normal(size=3)*.5
    delta = motion*np.tanh(delta*1.5)
    # Protocol-specific motion transients, in addition to the baseline jump.
    q = np.linspace(0,1,t)
    if regime == 1:
        delta[:,2] += .6*(q>.75)
    elif regime == 2:
        delta[:,0] += .5*np.sin(2*np.pi*resp*tr*np.arange(t))
    elif regime == 3:
        delta[:,1] += np.clip(4*q-2,-.5,.5)
    elif regime == 4:
        delta[::5,0] -= .65
    elif regime == 5:
        delta[:,2] += .5*np.cos(11*q*q)
    elif regime == 6:
        delta[t//3:t//3+4] += .55
    elif regime == 7:
        delta[:,0] += np.where(q>.4, .75*np.exp(-8*(q-.4)),0.)
    elif regime == 8:
        delta[1::2,1] -= .42
    elif regime == 9:
        delta[:,0] += .57*(q>.65)
        delta[:,1] -= .57*(q>.7)
    elif regime == 10:
        delta[:,0] += .6*np.sin(15*q)
        delta[:,2] += .6*np.cos(15*q)
    elif regime == 11:
        delta[:,2] *= np.sign(.6-q)

    timing = (np.argsort(np.arange(w)%2,kind='stable')+.5)/w
    if trial%2:
        timing = timing[::-1].copy()
    te = np.array([[11.,30.,49.],[14.,29.,44.],[10.,26.,42.]][echo])
    sd = noise*np.array([.85,1.,1.4])
    x,prior = latent(rng,t,tr,resp,m,n,delta)
    truth = np.stack([(maps[s].reshape(len(x[s]),-1).T@x[s]).reshape(*size,t)
                      for s in (slice(None,m),slice(m,None))])
    p = dict(shape=np.array([*size,t]),maps=maps,split=np.array(m),
             te=te,tr=np.array(tr),sd=sd,timing=timing,delta=delta,**prior)
    raw = scan(truth,p)
    # Residual receiver drift is fixed in the scanner, not in anatomy.
    a,b,c = np.meshgrid(*[np.linspace(-1,1,r) for r in size],indexing='ij')
    coil = np.stack([np.ones(size), a+.3*c, b-.2*c])
    drift = .27*np.stack([np.ones(t),2*q-1,np.cos(2*np.pi*q),np.sin(2*np.pi*q)])
    p.update(coil=coil,drift=drift)
    offset = np.einsum('eij,idhw,jt->edhwt',rng.normal(size=(3,3,4)),coil,drift,optimize=True)
    y = raw + offset + sd[:,None,None,None,None]*rng.normal(size=raw.shape)
    # Echo train failures. Transient gain loss, correlated ghosts and broad noise.
    prob = np.full((3,t),fail)
    if regime in (1,4,10):
        prob[regime%3] *= 1.6
        prob[(regime+1)%3] *= .4
    if regime in (3,6,9):
        prob *= np.where((q>.25)&(q<.7),1.5,.6)
    for e,i in zip(*np.where(rng.random((3,t))<prob)):
        ghost = np.roll(raw[e,...,i],h//2,axis=1)
        y[e,...,i] *= rng.uniform(.08,.6)
        y[e,...,i] += rng.normal(0,.95) + rng.normal(0,rng.uniform(.64,1.25),size)
        if regime in (2,5,7,8,11):
            y[e,...,i] += rng.choice([-.72,.72])*ghost
    # Isolated spikes remain even in otherwise intact readouts.
    spike = rng.random(y.shape)<.022
    y[spike] += rng.normal(0,3,spike.sum())
    volume = Volume(p['shape'])
    patches = volume.patchify(torch.from_numpy(y[:,None]))
    offsets = np.array([(0,0,0,0),(1,1,1,2),(0,1,0,1)])
    observed, tokens = [], []
    start = rng.integers(5,t-6)
    for k,offset in enumerate(offsets):
        block = WindowBlock(shift_size=tuple(map(int,offset)))
        win,dims = block.forward_part1(patches[k:k+1])
        chance = block.survival(win).numpy()
        # Fixed expected transmission budget; soft thinning by redundancy.
        good = rng.random(chance.shape)<keep*chance**6
        body = torch.ones_like(patches[k:k+1,...,:1])
        body[...,start:start+gap,:] = 0
        if regime%3 == 1:
            body[:,:,1:3,:,8:15,:] = 0
        if regime%3 == 2:
            body[:,:,:,0,::2,:] = 0
        eligible = block.forward_part1(body)[0][...,0].numpy()>0
        good &= eligible
        tokens.append(np.where(good[...,None],win.numpy(),np.nan))
        flag = block.restore(torch.tensor(good[...,None]),dims,patches.shape[1:5])
        observed.append(volume.unpatch(flag.expand(*flag.shape[:-1],8))[0,0].numpy())
    p.update(tokens=np.array(tokens),shift=offsets)
    return p,truth,labels,~np.any(observed,axis=0),raw
